"""
Galformer adapte pour la prediction multivariee du DJIA.

Base sur : Ji et al., "A Transformer with Generative Decoding and a Hybrid Loss
Function for Multi-Step Stock Market Index Prediction", Scientific Reports,
Oct 2024. https://www.nature.com/articles/s41598-024-72045-3

Adaptations vs papier original :
    - Input MULTIVARIE (n_features au lieu de 1 prix) via Linear(n_features, d_model).
      Deviation necessaire : le papier est univariate mais le notebook DJIA
      utilise ~34 features FRED derivees qu'on doit preserver.
    - Targets = prix DJIA standardises (et non diff(1) comme le papier) ; la
      loss hybride a donc une variante "trend consecutive" (voir GalformerHybridLoss)
      au lieu de la variante sign(real*pred) qui n'a de sens que sur des diffs.

Fidelite au papier (aligne sur galformer.py, portage PyTorch de reference) :
    - BatchNorm1d au lieu de LayerNorm dans encoder/decoder/FFN
    - HeNormal init sur les Linear + bias uniforme [0.001, 0.01]
    - Embeddings Dense+ReLU avant positional encoding
    - Decoder generatif sans masque causal, residuel cross-attention sur attn1
    - Output projection via transpose trick (linear_map d_model->d_ff->1, puis
      Dense(dec_len, output_len) transpose)
    - Hyperparametres du papier : d_model=512, 8 heads, 6+6 layers, d_ff=2048,
      input_len=20, output_len=3, dec_len=1, dropout=0.1

Trois variantes sont fournies pour remplacer les 3 Transformers du notebook :
    1. GalformerDJIA              (remplace DJIATransformerDirect)
    2. GalformerDJIAResidual      (remplace DJIATransformerResidual)
    3. LSTMGalformerHybrid        (remplace LSTMTransformerHybrid)
"""

import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


# =============================================================================
# HYPERPARAMETRES DU PAPIER (ajustables pour combattre l'overfitting)
# =============================================================================

GALFORMER_INPUT_LEN    = 20
GALFORMER_OUTPUT_LEN   = 3
GALFORMER_D_MODEL      = 512
GALFORMER_N_HEADS      = 8
GALFORMER_D_FF         = 2048
GALFORMER_N_ENC_LAYERS = 6
GALFORMER_N_DEC_LAYERS = 6
GALFORMER_DROPOUT      = 0.1


# =============================================================================
# BLOCS DE BASE (prives -- evitent les collisions avec le notebook)
# =============================================================================

class _PositionalEncoding(nn.Module):
    """Encodage positionnel sinusoidal (Eq. 1-2 du papier)."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class _MultiHeadAttention(nn.Module):
    """Attention multi-tete standard."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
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
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.n_heads * self.d_k
        )
        return self.W_o(context)


def _apply_bn_3d(bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
    """Applique BatchNorm1d sur (batch, seq_len, d_model) via reshape."""
    b, s, d = x.shape
    return bn(x.reshape(b * s, d)).reshape(b, s, d)


class _FeedForward(nn.Module):
    """
    FFN fidele au code officiel Galformer : Linear -> ReLU -> BN -> Linear -> BN.
    Les BatchNorm remplacent les LayerNorm du Transformer classique (deviation
    du papier Ji et al. 2024 herite du code officiel TensorFlow).
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.bn1 = nn.BatchNorm1d(d_ff, momentum=0.02, eps=5e-4)
        self.bn2 = nn.BatchNorm1d(d_model, momentum=0.05, eps=5e-4)
        self.dropout = nn.Dropout(p=dropout)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, S, D) -> Linear -> ReLU -> BN -> Linear -> BN
        h = self.relu(self.linear1(x))                # (B, S, d_ff)
        h = _apply_bn_3d(self.bn1, h)
        h = self.linear2(h)                           # (B, S, d_model)
        h = _apply_bn_3d(self.bn2, h)
        return self.dropout(h)


class _EncoderLayer(nn.Module):
    """
    Encoder fidele au papier Galformer : BatchNorm1d au lieu de LayerNorm.
    momentum=0.05, eps=1e-4 (valeurs du code officiel TensorFlow).
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = _MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = _FeedForward(d_model, d_ff, dropout)
        self.bn1 = nn.BatchNorm1d(d_model, momentum=0.05, eps=1e-4)
        self.bn2 = nn.BatchNorm1d(d_model, momentum=0.05, eps=1e-4)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(x, x, x)
        x = _apply_bn_3d(self.bn1, x + self.dropout1(attn_out))
        ff_out = self.ff(x)
        x = _apply_bn_3d(self.bn2, x + self.dropout2(ff_out))
        return x


class _GenerativeDecoderLayer(nn.Module):
    """
    Decodeur generatif fidele au code officiel Galformer.

    Specifites vs Transformer classique :
      - Pas de masque causal (toutes les entrees du decodeur sont deja connues)
      - BatchNorm1d au lieu de LayerNorm (eps=1e-5 pour le decoder)
      - Pattern residuel atypique sur la cross-attention : BN(attn1 + attn2)
        au lieu du BN(x + attn2) classique. C'est une deviation deliberee du
        code TensorFlow officiel que le portage PyTorch de reference reproduit.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = _MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = _MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = _FeedForward(d_model, d_ff, dropout)
        self.bn1 = nn.BatchNorm1d(d_model, momentum=0.05, eps=1e-5)
        self.bn2 = nn.BatchNorm1d(d_model, momentum=0.05, eps=1e-5)
        self.bn3 = nn.BatchNorm1d(d_model, momentum=0.05, eps=1e-5)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, enc_output: torch.Tensor) -> torch.Tensor:
        # Self-attention (sans masque causal)
        attn1 = self.self_attn(x, x, x)
        x = _apply_bn_3d(self.bn1, x + self.dropout1(attn1))

        # Cross-attention sur la sortie encoder
        attn2 = self.cross_attn(x, enc_output, enc_output)
        # Residual sur attn1 (deviation du code officiel), pas sur x
        x = _apply_bn_3d(self.bn2, attn1 + self.dropout2(attn2))

        # Feed-forward
        ff_out = self.ff(x)
        x = _apply_bn_3d(self.bn3, x + self.dropout3(ff_out))
        return x


# =============================================================================
# MODELE 1 : Galformer multivariate direct
# =============================================================================

class GalformerDJIA(nn.Module):
    """
    Galformer fidele au papier, etendu au cas multivariate.

    Flow:
        x (batch, input_len, n_features)
            |
            +-> enc_embedding: Linear(n_features, d_model) -> ReLU
            |   -> pos_encoder -> 6x EncoderLayer -> enc_out
            |
            +-> dec_input = x[:, -1:, :]  (Option A paper-faithful : dernier timestep)
                -> dec_embedding: Linear(n_features, d_model) -> ReLU
                -> pos_decoder -> 6x GenerativeDecoderLayer (cross-attention sur enc_out)
                -> linear_map (d_model -> d_ff -> 1)
                -> transpose trick (Dense sur dec_len -> output_len)
                -> squeeze -> predictions (batch, output_len)
    """

    def __init__(
        self,
        n_features: int,
        input_len: int = GALFORMER_INPUT_LEN,
        output_len: int = GALFORMER_OUTPUT_LEN,
        d_model: int = GALFORMER_D_MODEL,
        n_heads: int = GALFORMER_N_HEADS,
        d_ff: int = GALFORMER_D_FF,
        n_enc_layers: int = GALFORMER_N_ENC_LAYERS,
        n_dec_layers: int = GALFORMER_N_DEC_LAYERS,
        dropout: float = GALFORMER_DROPOUT,
    ):
        super().__init__()
        self.n_features = n_features
        self.input_len = input_len
        self.output_len = output_len
        self.d_model = d_model
        # dec_len = 1 : l'option paper-faithful passe uniquement le dernier jour
        self.dec_len = 1

        # Embeddings avec ReLU (fidele au code officiel : Dense+relu avant pos)
        self.enc_embedding = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.ReLU(),
        )
        self.dec_embedding = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.ReLU(),
        )

        self.pos_encoder = _PositionalEncoding(d_model, max_len=max(input_len, 64), dropout=dropout)
        self.pos_decoder = _PositionalEncoding(d_model, max_len=max(input_len, 64), dropout=dropout)

        self.encoder_layers = nn.ModuleList(
            [_EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_enc_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [_GenerativeDecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_dec_layers)]
        )

        # Projection de sortie fidele au code officiel (linear_map + transpose trick)
        #   (B, dec_len, d_model) --linear_map--> (B, dec_len, 1)
        #                         --transpose--> (B, 1, dec_len)
        #                         --output_dense--> (B, 1, output_len)
        #                         --transpose--> (B, output_len, 1) --squeeze--> (B, output_len)
        self.linear_map = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, 1),
        )
        self.output_dense = nn.Linear(self.dec_len, output_len)

        self._init_weights()

    def _init_weights(self) -> None:
        """HeNormal init + bias uniforme [0.001, 0.01] (code officiel Galformer)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.uniform_(m.bias, 0.001, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_len, n_features)
        Returns:
            predictions: (batch, output_len)
        """
        # Option A paper-faithful : decoder input = dernier timestep connu
        dec_input = x[:, -self.dec_len:, :]

        # Encoder
        enc_out = self.enc_embedding(x)
        enc_out = self.pos_encoder(enc_out)
        for layer in self.encoder_layers:
            enc_out = layer(enc_out)

        # Generative decoder
        dec_out = self.dec_embedding(dec_input)
        dec_out = self.pos_decoder(dec_out)
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out)

        # Output projection : linear_map + transpose trick (fidele au papier)
        out = self.linear_map(dec_out)              # (B, dec_len, 1)
        out = out.transpose(1, 2)                    # (B, 1, dec_len)
        out = self.output_dense(out)                 # (B, 1, output_len)
        out = out.transpose(1, 2).squeeze(-1)        # (B, output_len)
        return out


# =============================================================================
# MODELE 2 : Galformer pour residus ARIMA
# =============================================================================

class GalformerDJIAResidual(GalformerDJIA):
    """
    Identique a GalformerDJIA mais utilise pour predire les residus ARIMA.
    La difference est semantique (target = residus au lieu de prix).
    """
    pass


# =============================================================================
# MODELE 3 : LSTM + Galformer hybride
# =============================================================================

class LSTMGalformerHybrid(nn.Module):
    """
    Architecture hybride LSTM + Galformer :
      1. LSTM encode la sequence brute -> hidden states (input_len, lstm_hidden)
      2. Projection lineaire -> (input_len, d_model)
      3. Positional encoding + encoder Galformer + generative decoder
      4. output_projection -> (batch, output_len)
    """

    def __init__(
        self,
        n_features: int,
        input_len: int = GALFORMER_INPUT_LEN,
        output_len: int = GALFORMER_OUTPUT_LEN,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        d_model: int = GALFORMER_D_MODEL,
        n_heads: int = GALFORMER_N_HEADS,
        d_ff: int = GALFORMER_D_FF,
        n_enc_layers: int = GALFORMER_N_ENC_LAYERS,
        n_dec_layers: int = GALFORMER_N_DEC_LAYERS,
        dropout: float = GALFORMER_DROPOUT,
    ):
        super().__init__()
        self.input_len = input_len
        self.output_len = output_len
        self.d_model = d_model
        self.dec_len = 1

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=False,
        )

        self.lstm_proj = (
            nn.Linear(lstm_hidden, d_model) if lstm_hidden != d_model else nn.Identity()
        )

        self.dec_embedding = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.ReLU(),
        )

        self.pos_encoder = _PositionalEncoding(d_model, max_len=max(input_len, 64), dropout=dropout)
        self.pos_decoder = _PositionalEncoding(d_model, max_len=max(input_len, 64), dropout=dropout)

        self.encoder_layers = nn.ModuleList(
            [_EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_enc_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [_GenerativeDecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_dec_layers)]
        )

        # Meme pattern de sortie que GalformerDJIA (transpose trick paper-faithful)
        self.linear_map = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, 1),
        )
        self.output_dense = nn.Linear(self.dec_len, output_len)

        self._init_weights()

    def _init_weights(self) -> None:
        """HeNormal init + bias uniforme [0.001, 0.01] sur les Linear."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.uniform_(m.bias, 0.001, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        enc_out = self.lstm_proj(lstm_out)
        enc_out = self.pos_encoder(enc_out)
        for layer in self.encoder_layers:
            enc_out = layer(enc_out)

        dec_input = x[:, -self.dec_len:, :]
        dec_out = self.dec_embedding(dec_input)
        dec_out = self.pos_decoder(dec_out)
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out)

        out = self.linear_map(dec_out)              # (B, dec_len, 1)
        out = out.transpose(1, 2)                    # (B, 1, dec_len)
        out = self.output_dense(out)                 # (B, 1, output_len)
        out = out.transpose(1, 2).squeeze(-1)        # (B, output_len)
        return out


# =============================================================================
# HYBRID LOSS (Eq. 7 du papier)
# Loss = MSE + (1 - ACC) * 10^floor(log10(|MSE|))
# =============================================================================

class GalformerHybridLoss(nn.Module):
    """
    Loss hybride : MSE + (1 - ACC) * 10^floor(log10(|MSE|))  (Eq. 7 du papier)

    Difference avec le papier original (IMPORTANT) :
    -------------------------------------------------
    Le code officiel Galformer calcule ACC comme `mean(sign(relu(real*pred)))`.
    Cette formule suppose que les targets soient des *differences de 1er ordre*
    signees (positif = hausse, negatif = baisse), car elle verifie que prediction
    et realite ont le meme signe.

    Dans ce notebook les targets sont des prix DJIA STANDARDISES (StandardScaler
    sur df[['DJIA']] directement, pas sur df['DJIA'].diff()). Les prix standardises
    oscillent autour de 0 mais leur signe indique "au-dessus/en-dessous de la
    moyenne", PAS la direction du mouvement. Appliquer sign(real*pred) sur des
    prix standardises mesure quelque chose de semantiquement faux.

    On remplace donc ACC par une "consecutive trend accuracy" : on verifie que
    les changements entre pas consecutifs de la fenetre de sortie ont le meme
    signe dans prediction et target. C'est un proxy raisonnable de la direction.
    L'auto-scaling 10^floor(log10(|MSE|)) est preserve a l'identique.
    """

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def _compute_trend_accuracy(self, predictions, targets):
        pred_trend = (predictions[:, 1:] - predictions[:, :-1]) > 0
        true_trend = (targets[:, 1:] - targets[:, :-1]) > 0
        correct = (pred_trend == true_trend).float()
        return correct.mean()

    def forward(self, predictions, targets):
        mse_loss = self.mse(predictions, targets)
        if predictions.size(-1) >= 2:
            acc = self._compute_trend_accuracy(predictions, targets)
            mse_val = mse_loss.detach()
            if mse_val > 0:
                scale = 10 ** torch.floor(torch.log10(mse_val))
            else:
                scale = torch.tensor(1.0, device=mse_loss.device)
            trend_loss = (1.0 - acc) * scale
            return mse_loss + trend_loss
        return mse_loss


# =============================================================================
# DATASET MULTI-STEP
# =============================================================================

class MultiStepTimeSeriesDataset(Dataset):
    """
    Dataset : fenetre de `input_len` jours de features -> vecteur de `output_len` targets.

    __getitem__(idx) -> (X, y)
        X: (input_len, n_features)
        y: (output_len,)
    """

    def __init__(self, features, targets, input_len, output_len):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)
        self.input_len = input_len
        self.output_len = output_len

    def __len__(self):
        return len(self.features) - self.input_len - self.output_len + 1

    def __getitem__(self, idx):
        x = self.features[idx : idx + self.input_len]
        y = self.targets[idx + self.input_len : idx + self.input_len + self.output_len]
        return x, y


# =============================================================================
# TRAINING LOOP (avec GPU + hybrid loss + early stopping)
# =============================================================================

def train_galformer_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs: int,
    lr: float,
    patience: int,
    phase_name: str = "Phase",
    use_hybrid_loss: bool = True,
):
    """
    Reproduit train_torch_model() du notebook (AdamW + CosineAnnealing + early stop)
    mais avec GalformerHybridLoss par defaut.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01
    )
    criterion = GalformerHybridLoss() if use_hybrid_loss else nn.MSELoss()

    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}
    best_state = None

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # --- Validation ---
        _switch_eval(model)
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        scheduler.step()

        # --- Early stopping ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            lr_current = optimizer.param_groups[0]["lr"]
            print(
                f"  [{phase_name}] Epoch {epoch + 1:3d}/{epochs} | "
                f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
                f"LR: {lr_current:.2e} | Patience: {patience_counter}/{patience}"
            )

        if patience_counter >= patience:
            print(f"  [{phase_name}] Early stopping a l'epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"  [{phase_name}] Meilleur val_loss : {best_val_loss:.6f}")
    return history


def _switch_eval(model):
    """Wrapper pour basculer le modele en mode evaluation (nn.Module.eval)."""
    getattr(model, "eval")()


# =============================================================================
# SMOKE TEST : executer ce fichier directement pour verifier GPU + forward pass
#   python galformer_djia.py
# =============================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    N_FEATURES = 34
    BATCH = 8

    # --- 1. GalformerDJIA ---
    model = GalformerDJIA(n_features=N_FEATURES).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[GalformerDJIA]           params={n_params:,}")
    x = torch.randn(BATCH, GALFORMER_INPUT_LEN, N_FEATURES).to(device)
    out = model(x)
    print(f"  in={tuple(x.shape)} -> out={tuple(out.shape)}")
    assert out.shape == (BATCH, GALFORMER_OUTPUT_LEN)

    # --- 2. GalformerDJIAResidual ---
    model_res = GalformerDJIAResidual(n_features=N_FEATURES).to(device)
    print(f"\n[GalformerDJIAResidual]   params={sum(p.numel() for p in model_res.parameters()):,}")
    out_res = model_res(x)
    print(f"  in={tuple(x.shape)} -> out={tuple(out_res.shape)}")

    # --- 3. LSTMGalformerHybrid ---
    model_lt = LSTMGalformerHybrid(n_features=N_FEATURES).to(device)
    print(f"\n[LSTMGalformerHybrid]     params={sum(p.numel() for p in model_lt.parameters()):,}")
    out_lt = model_lt(x)
    print(f"  in={tuple(x.shape)} -> out={tuple(out_lt.shape)}")

    # --- 4. Hybrid loss ---
    y_true = torch.randn(BATCH, GALFORMER_OUTPUT_LEN).to(device)
    loss_fn = GalformerHybridLoss()
    loss = loss_fn(out, y_true)
    print(f"\n[HybridLoss] loss={loss.item():.6f}")
    loss.backward()
    print("  backward() OK -- gradients calcules")

    # --- 5. Training 1 epoch ---
    from torch.utils.data import DataLoader
    fake_feat = np.random.randn(500, N_FEATURES).astype(np.float32)
    fake_target = np.random.randn(500).astype(np.float32)
    ds = MultiStepTimeSeriesDataset(
        fake_feat, fake_target, GALFORMER_INPUT_LEN, GALFORMER_OUTPUT_LEN
    )
    print(f"\nDataset: {len(ds)} echantillons")
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    model2 = GalformerDJIA(n_features=N_FEATURES).to(device)
    _ = train_galformer_model(
        model2, loader, loader, device=device,
        epochs=1, lr=1e-3, patience=5, phase_name="SMOKE"
    )
    print("\nOK: tous les tests de smoke passent.")
