"""
Galformer: A Transformer with Generative Decoding and a Hybrid Loss Function
for Multi-Step Stock Market Index Prediction.

Portage PyTorch fidele au code officiel TensorFlow:
https://github.com/AnswerXuan/Galformer-Improved-Transformer-for-Time-Series-Prediction

Paper: Ji et al., Scientific Reports, October 2024
https://doi.org/10.1038/s41598-024-72045-3

Differences notables avec un Transformer classique:
    - BatchNorm au lieu de LayerNorm
    - HeNormal initialization + L2 regularization
    - Donnees en differences 1er ordre (stationnarite)
    - Decodeur generatif: 1 seul pas en entree -> N pas en sortie
    - Hybrid Loss: MSE + (1 - trend_acc) * 10^floor(log10(|MSE|))
"""

import math
from math import floor
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error, r2_score
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Configuration (identique a la classe G du code officiel)
# ---------------------------------------------------------------------------

class GalformerConfig:
    """Hyperparametres du papier."""
    batch_size: int = 64
    src_len: int = 20          # Longueur sequence encoder (20 jours)
    dec_len: int = 1           # Longueur sequence decoder (1 jour = dernier jour)
    tgt_len: int = 3           # Nombre de jours a predire
    d_model: int = 512         # Dimension du modele
    dense_dim: int = 2048      # Dimension du feed-forward
    num_features: int = 1      # Nombre de features (Adj Close en diff)
    num_heads: int = 8         # Nombre de tetes d'attention
    num_layers: int = 6        # Nombre de couches encoder/decoder
    dropout_rate: float = 0.1
    epochs: int = 200
    learning_rate: float = 0.003
    weight_decay: float = 1e-4  # L2 regularization


# ---------------------------------------------------------------------------
# Positional Encoding (sin/cos classique)
# PE(t, 2s)   = sin(t / 10000^(2s/d))
# PE(t, 2s+1) = cos(t / 10000^(2s/d))
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        return x + self.pe[:, :x.size(1)]


# ---------------------------------------------------------------------------
# Feed-Forward Network
# Dense(d_ff, relu, HeNormal) -> BatchNorm -> Dense(d_model, HeNormal) -> BatchNorm
# (fidele au code officiel qui utilise BatchNorm au lieu de LayerNorm)
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_ff, d_model)  # d_model -> d_ff done via sequential below
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.BatchNorm1d(d_ff, momentum=0.02, eps=5e-4),
            nn.Linear(d_ff, d_model),
            nn.BatchNorm1d(d_model, momentum=0.05, eps=5e-4),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        b, s, d = x.shape
        # BatchNorm1d attend (batch, features), on reshape
        out = x.reshape(b * s, d)
        out = self.net(out)
        out = out.reshape(b, s, d)
        return self.dropout(out)


# ---------------------------------------------------------------------------
# Multi-Head Attention
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # HeNormal initialization (comme le code officiel)
        for linear in [self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.kaiming_normal_(linear.weight, nonlinearity="linear")

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = query.size(0)

        Q = self.W_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.n_heads * self.d_k)
        return self.W_o(context)


# ---------------------------------------------------------------------------
# Encoder Layer
# Attention -> BatchNorm(residual) -> FFN -> BatchNorm(residual)
# ---------------------------------------------------------------------------

class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.bn1 = nn.BatchNorm1d(d_model, momentum=0.05, eps=1e-4)
        self.bn2 = nn.BatchNorm1d(d_model, momentum=0.05, eps=1e-4)
        self.dropout = nn.Dropout(dropout)

    def _apply_bn(self, bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
        """Applique BatchNorm1d sur (batch, seq_len, d_model)."""
        b, s, d = x.shape
        return bn(x.reshape(b * s, d)).reshape(b, s, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(x, x, x)
        x = self._apply_bn(self.bn1, x + attn_out)
        ffn_out = self.ffn(x)
        x = self._apply_bn(self.bn2, x + ffn_out)
        return x


# ---------------------------------------------------------------------------
# Decoder Layer (Generatif)
# Self-Attn -> BN -> Cross-Attn -> BN -> FFN -> BN
# Pas de masque causal (toutes les entrees sont des donnees connues)
# ---------------------------------------------------------------------------

class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.bn1 = nn.BatchNorm1d(d_model, momentum=0.05, eps=1e-5)
        self.bn2 = nn.BatchNorm1d(d_model, momentum=0.05, eps=1e-5)
        self.bn3 = nn.BatchNorm1d(d_model, momentum=0.05, eps=1e-5)
        self.dropout = nn.Dropout(dropout)

    def _apply_bn(self, bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        return bn(x.reshape(b * s, d)).reshape(b, s, d)

    def forward(self, x: torch.Tensor, enc_output: torch.Tensor) -> torch.Tensor:
        # Self-attention (sans masque causal)
        attn1 = self.self_attn(x, x, x)
        x = self._apply_bn(self.bn1, x + attn1)
        # Cross-attention sur la sortie de l'encoder
        attn2 = self.cross_attn(x, enc_output, enc_output)
        x = self._apply_bn(self.bn2, attn1 + attn2)  # residual sur attn1 (comme le code officiel)
        # Feed-forward
        ffn_out = self.ffn(x)
        x = self._apply_bn(self.bn3, x + ffn_out)
        return x


# ---------------------------------------------------------------------------
# Galformer — Modele complet
# ---------------------------------------------------------------------------

class Galformer(nn.Module):
    """
    Galformer: Transformer a decodage generatif.

    Flux de donnees:
        1. Encoder recoit 20 jours de diff(Adj Close) normalises
        2. Decoder recoit le dernier jour (1 pas)
        3. Linear map -> transpose -> Dense(tgt_len) -> transpose
           produit les N predictions en une seule passe
    """

    def __init__(self, cfg: GalformerConfig | None = None):
        super().__init__()
        if cfg is None:
            cfg = GalformerConfig()
        self.cfg = cfg

        # --- Encoder ---
        self.enc_linear_input = nn.Sequential(
            nn.Linear(cfg.num_features, cfg.d_model),
            nn.ReLU(),
        )
        self.enc_pos = PositionalEncoding(cfg.d_model, max_len=cfg.src_len)
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(cfg.d_model, cfg.num_heads, cfg.dense_dim, cfg.dropout_rate)
            for _ in range(cfg.num_layers)
        ])

        # --- Decoder generatif ---
        self.dec_linear_input = nn.Sequential(
            nn.Linear(cfg.num_features, cfg.d_model),
            nn.ReLU(),
        )
        self.dec_pos = PositionalEncoding(cfg.d_model, max_len=cfg.dec_len)
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(cfg.d_model, cfg.num_heads, cfg.dense_dim, cfg.dropout_rate)
            for _ in range(cfg.num_layers)
        ])

        # --- Sortie (linear_map du code officiel) ---
        # dec_output -> Dense(d_ff, relu) -> BN -> Dense(1) -> transpose -> Dense(tgt_len) -> transpose
        self.linear_map = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.dense_dim),
            nn.ReLU(),
            nn.Linear(cfg.dense_dim, 1),
        )
        self.output_dense = nn.Linear(cfg.dec_len, cfg.tgt_len)

        self._init_weights()

    def _init_weights(self):
        """HeNormal initialization (comme le code officiel)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.uniform_(m.bias, 0.001, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, src_len, num_features) — sequence historique normalisee
               Par defaut: (batch, 20, 1) = 20 jours de diff(Adj Close)

        Returns:
            (batch, tgt_len, 1) — predictions pour les N prochains jours
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1)  # (batch, src_len) -> (batch, src_len, 1)

        # Entree encoder: tous les jours
        enc_input = x[:, :self.cfg.src_len, :]
        # Entree decoder: dernier(s) jour(s) de la fenetre
        dec_input = x[:, -self.cfg.dec_len:, :]

        # --- Encoder ---
        enc_out = self.enc_linear_input(enc_input)
        enc_out = self.enc_pos(enc_out)
        for layer in self.encoder_layers:
            enc_out = layer(enc_out)

        # --- Decoder ---
        dec_out = self.dec_linear_input(dec_input)
        dec_out = self.dec_pos(dec_out)
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out)

        # --- Projection de sortie ---
        # dec_out: (batch, dec_len, d_model) -> linear_map -> (batch, dec_len, 1)
        out = self.linear_map(dec_out)
        # Transpose trick: (batch, dec_len, 1) -> (batch, 1, dec_len) -> Dense -> (batch, 1, tgt_len) -> (batch, tgt_len, 1)
        out = out.transpose(1, 2)                    # (batch, 1, dec_len)
        out = self.output_dense(out)                  # (batch, 1, tgt_len)
        out = out.transpose(1, 2)                     # (batch, tgt_len, 1)
        return out


# ---------------------------------------------------------------------------
# Hybrid Loss Function — up_down_accuracy (code officiel)
#
# Comment ca marche:
#   1. accu = real * pred   (si meme signe -> positif)
#   2. accu = relu(accu)    (garde les positifs = predictions correctes)
#   3. accu = sign(accu)    (1 si correct, 0 sinon)
#   4. accu = mean(accu)    (pourcentage de tendances correctes)
#   5. loss = (1-accu) * 10^floor(log10(|MSE|)) + MSE
# ---------------------------------------------------------------------------

class GalformerHybridLoss(nn.Module):
    """
    Loss hybride du papier Galformer (Eq. 7).

    Combine:
    - MSE pour la precision numerique
    - Trend accuracy pour la precision directionnelle

    La trend accuracy verifie si la prediction et la valeur reelle
    ont le meme signe (les deux en hausse ou les deux en baisse),
    car les donnees sont en differences de 1er ordre.
    """

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: (batch, tgt_len, 1) ou (batch, tgt_len)
            targets:     meme shape

        Returns:
            loss scalaire
        """
        predictions = predictions.reshape(-1)
        targets = targets.reshape(-1)

        # MSE
        mse = torch.mean((predictions - targets) ** 2)

        # Trend accuracy: meme signe = prediction correcte
        accu = targets * predictions
        accu = F.relu(accu)
        accu = torch.sign(accu)
        accu = torch.mean(accu)

        # Auto-scaling: aligner (1-accu) sur l'ordre de grandeur du MSE
        mse_val = mse.detach().item()
        if abs(mse_val) > 0:
            scale = 10 ** floor(math.log(abs(mse_val), 10))
        else:
            scale = 1.0

        loss = mse + (1.0 - accu) * scale
        return loss


# ---------------------------------------------------------------------------
# Data Pipeline
# Reproduit exactement le preprocessing du code officiel:
#   1. Charger le CSV (Open, High, Low, Close, Adj Close, Volume)
#   2. Calculer diff(1) sur Adj Close (stationnarite)
#   3. Split train/valid/test (80/10/10)
#   4. StandardScaler fit sur train, transform sur valid/test
#   5. Creer les fenetres glissantes
# ---------------------------------------------------------------------------

class GalformerDataPipeline:
    """Pipeline de donnees fidele au code officiel."""

    def __init__(
        self,
        cfg: GalformerConfig | None = None,
        train_ratio: float = 0.8,
        valid_ratio: float = 0.1,
    ):
        if cfg is None:
            cfg = GalformerConfig()
        self.cfg = cfg
        self.train_ratio = train_ratio
        self.valid_ratio = valid_ratio
        self.scaler = StandardScaler()
        self.adj_close_prices = None  # Prix originaux pour denormaliser

    def load_csv(self, filepath: str) -> dict:
        """
        Charge et prepare les donnees depuis un CSV.

        Le CSV doit contenir les colonnes:
        Date, Open, High, Low, Close, Adj Close, Volume

        Returns:
            dict avec les cles 'train', 'valid', 'test' contenant
            chacune (X, y) en tenseurs PyTorch
        """
        df = pd.read_csv(filepath)
        df = df.sort_values("Date")

        # Sauvegarder les prix originaux pour denormalisation
        self.adj_close_prices = df["Adj Close"].values.copy()

        # Difference de 1er ordre sur Adj Close (stationnarite)
        adj_close = df["Adj Close"].values
        adj_close_diff = np.diff(adj_close)  # diff(1)

        # Reshape pour StandardScaler
        data = adj_close_diff.reshape(-1, 1)

        # Split
        n = len(data)
        row1 = round(self.train_ratio * n)
        row2 = round((self.train_ratio + self.valid_ratio) * n)

        train = data[:row1]
        valid = data[row1:row2]
        test = data[row2:]

        # Normalisation: fit sur train uniquement
        train_scaled = self.scaler.fit_transform(train)
        valid_scaled = self.scaler.transform(valid)
        test_scaled = self.scaler.transform(test)

        # Creer les fenetres glissantes
        result = {}
        for name, d in [("train", train_scaled), ("valid", valid_scaled), ("test", test_scaled)]:
            X, y = self._create_sequences(d.flatten())
            result[name] = (
                torch.tensor(X, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32),
            )

        return result

    def _create_sequences(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cree les paires (X, y) avec fenetre glissante."""
        seq_len = self.cfg.src_len
        tgt_len = self.cfg.tgt_len
        X, y = [], []
        for i in range(0, len(data) - seq_len - tgt_len + 1, tgt_len):
            X.append(data[i:i + seq_len])
            y.append(data[i + seq_len:i + seq_len + tgt_len])
        X = np.array(X).reshape(-1, seq_len, 1)
        y = np.array(y).reshape(-1, tgt_len, 1)
        return X, y

    def denormalize(self, normalized: np.ndarray) -> np.ndarray:
        """Inverse la normalisation StandardScaler."""
        shape = normalized.shape
        flat = normalized.reshape(-1, 1)
        return self.scaler.inverse_transform(flat).reshape(shape)

    def diff_to_prices(self, diff_values: np.ndarray, start_idx: int) -> np.ndarray:
        """
        Reconvertit les differences en prix reels.
        diff_to_prices(diff) = cumsum(diff) + prix_precedent
        """
        base_price = self.adj_close_prices[start_idx]
        return np.cumsum(diff_values) + base_price


# ---------------------------------------------------------------------------
# Metriques d'evaluation (identiques au code officiel)
# ---------------------------------------------------------------------------

def calculate_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict:
    """Calcule MAPE, RMSE, MAE, R2."""
    mape = mean_absolute_percentage_error(targets, predictions)
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))
    mae = np.mean(np.abs(predictions - targets))
    r2 = r2_score(targets, predictions)
    return {"MAPE": mape, "RMSE": rmse, "MAE": mae, "R2": r2}


def calculate_trend_accuracy(pred_diff: np.ndarray, real_diff: np.ndarray) -> float:
    """
    Calcule la precision de tendance (%).
    Meme logique que le code officiel:
    mean(sign(relu(real * pred))) * 100
    """
    accu = pred_diff * real_diff
    accu = np.maximum(accu, 0)
    accu = np.sign(accu)
    return float(np.mean(accu) * 100)


# ---------------------------------------------------------------------------
# Boucle d'entrainement
# ---------------------------------------------------------------------------

def train_galformer(
    model: Galformer,
    criterion: GalformerHybridLoss,
    optimizer: torch.optim.Optimizer,
    train_data: tuple[torch.Tensor, torch.Tensor],
    valid_data: tuple[torch.Tensor, torch.Tensor],
    cfg: GalformerConfig | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:
    """
    Entraine le modele Galformer.

    Returns:
        dict avec historique des losses
    """
    if cfg is None:
        cfg = GalformerConfig()

    model = model.to(device)

    X_train, y_train = train_data
    X_valid, y_valid = valid_data

    train_ds = TensorDataset(X_train, y_train)
    valid_ds = TensorDataset(X_valid, y_valid)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=cfg.batch_size)

    history = {"train_loss": [], "valid_loss": []}

    for epoch in range(cfg.epochs):
        # --- Train ---
        model.train()
        train_loss = 0.0
        n_batches = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        train_loss /= max(n_batches, 1)

        # --- Validation ---
        model.eval()
        valid_loss = 0.0
        n_batches = 0
        with torch.no_grad():
            for X_batch, y_batch in valid_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                valid_loss += loss.item()
                n_batches += 1
        valid_loss /= max(n_batches, 1)

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1}/{cfg.epochs} - Train Loss: {train_loss:.6f} - Valid Loss: {valid_loss:.6f}")

    return history


# ---------------------------------------------------------------------------
# Factory: creer modele + loss + optimizer
# ---------------------------------------------------------------------------

def create_galformer(
    cfg: GalformerConfig | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> tuple[Galformer, GalformerHybridLoss, torch.optim.Adam]:
    """
    Cree une instance Galformer avec les hyperparametres du papier.

    Returns:
        (model, criterion, optimizer)
    """
    if cfg is None:
        cfg = GalformerConfig()

    model = Galformer(cfg).to(device)
    criterion = GalformerHybridLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=cfg.weight_decay,
    )

    return model, criterion, optimizer


# ---------------------------------------------------------------------------
# Exemple d'utilisation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    cfg = GalformerConfig()

    # --- Creer le modele ---
    model, criterion, optimizer = create_galformer(cfg, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Galformer parametres: {n_params:,}")

    # --- Demo avec donnees synthetiques ---
    # (Remplacer par un vrai CSV pour un usage reel)
    print("\n--- Demo avec donnees synthetiques ---")
    np.random.seed(42)
    fake_prices = np.cumsum(np.random.randn(600) * 0.5) + 100
    fake_diff = np.diff(fake_prices)

    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(fake_diff.reshape(-1, 1)).flatten()

    # Creer sequences
    X_all, y_all = [], []
    for i in range(0, len(data_scaled) - cfg.src_len - cfg.tgt_len + 1, cfg.tgt_len):
        X_all.append(data_scaled[i:i + cfg.src_len])
        y_all.append(data_scaled[i + cfg.src_len:i + cfg.src_len + cfg.tgt_len])

    X_all = np.array(X_all).reshape(-1, cfg.src_len, 1)
    y_all = np.array(y_all).reshape(-1, cfg.tgt_len, 1)

    # Split
    n = len(X_all)
    n_train = int(0.8 * n)
    n_valid = int(0.1 * n)

    X_train = torch.tensor(X_all[:n_train], dtype=torch.float32)
    y_train = torch.tensor(y_all[:n_train], dtype=torch.float32)
    X_valid = torch.tensor(X_all[n_train:n_train + n_valid], dtype=torch.float32)
    y_valid = torch.tensor(y_all[n_train:n_train + n_valid], dtype=torch.float32)
    X_test = torch.tensor(X_all[n_train + n_valid:], dtype=torch.float32)
    y_test = torch.tensor(y_all[n_train + n_valid:], dtype=torch.float32)

    print(f"Train: {X_train.shape}, Valid: {X_valid.shape}, Test: {X_test.shape}")

    # --- Entrainement (5 epochs pour la demo) ---
    cfg_demo = GalformerConfig()
    cfg_demo.epochs = 5
    history = train_galformer(
        model, criterion, optimizer,
        (X_train, y_train), (X_valid, y_valid),
        cfg=cfg_demo, device=device,
    )

    # --- Prediction ---
    model.eval()
    with torch.no_grad():
        X_test_dev = X_test.to(device)
        predictions = model(X_test_dev).cpu().numpy()

    pred_flat = predictions.flatten()
    real_flat = y_test.numpy().flatten()

    # Denormaliser
    pred_denorm = scaler.inverse_transform(pred_flat.reshape(-1, 1)).flatten()
    real_denorm = scaler.inverse_transform(real_flat.reshape(-1, 1)).flatten()

    # Metriques
    metrics = calculate_metrics(pred_denorm, real_denorm)
    trend_acc = calculate_trend_accuracy(pred_denorm, real_denorm)
    print(f"\nMetriques: {metrics}")
    print(f"Trend accuracy: {trend_acc:.1f}%")
