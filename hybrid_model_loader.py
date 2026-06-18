"""
Chargeur du modele hybride ARIMA+Transformer exporte depuis le notebook.
=======================================================================

Usage:
    from hybrid_model_loader import HybridModel

    model = HybridModel("hybrid_model_export")

    # Prediction sur N jours futurs
    df = model.predict(n_days=252)

    # Prediction avec nouvelles donnees FRED
    df = model.predict(n_days=126, refresh_data=True)

    # Acces aux composants
    model.arima          # modele ARIMA (pmdarima)
    model.transformer    # modele Transformer (PyTorch)
    model.metadata       # dict avec config, feature_cols, etc.
"""

import os
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from fredapi import Fred
from pmdarima import auto_arima
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =====================================================================
# ARCHITECTURE (identique au notebook)
# =====================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class DJIATransformer(nn.Module):
    def __init__(self, n_features, d_model=64, n_heads=4,
                 n_layers=3, d_ff=128, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        x = self.head(x)
        return x.squeeze(-1)


# =====================================================================
# FEATURE ENGINEERING (identique au notebook)
# =====================================================================

def add_features(df):
    """Ajoute les features derivees du DJIA et des series macro."""
    df = df.copy()

    df['DJIA_ret_1d']  = np.log(df['DJIA'] / df['DJIA'].shift(1))
    df['DJIA_ret_5d']  = np.log(df['DJIA'] / df['DJIA'].shift(5))
    df['DJIA_ret_21d'] = np.log(df['DJIA'] / df['DJIA'].shift(21))

    df['DJIA_MA20']  = df['DJIA'].rolling(20).mean()
    df['DJIA_MA50']  = df['DJIA'].rolling(50).mean()
    df['DJIA_MA200'] = df['DJIA'].rolling(200).mean()

    df['DJIA_ratio_MA20'] = df['DJIA'] / df['DJIA_MA20']
    df['DJIA_ratio_MA50'] = df['DJIA'] / df['DJIA_MA50']

    df['DJIA_vol_20d'] = df['DJIA_ret_1d'].rolling(20).std() * np.sqrt(252)

    delta = df['DJIA'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['DJIA_RSI'] = 100 - (100 / (1 + rs))

    for col in ['SP500', 'NASDAQCOM']:
        if col in df.columns:
            df[f'{col}_ret_1d'] = np.log(df[col] / df[col].shift(1))

    if 'BAMLC0A0CM' in df.columns:
        df['credit_spread_chg'] = df['BAMLC0A0CM'].diff()

    if 'VIXCLS' in df.columns:
        df['VIX_chg'] = df['VIXCLS'].diff()
        df['VIX_ret'] = np.log(df['VIXCLS'] / df['VIXCLS'].shift(1))

    if 'CPIAUCSL' in df.columns:
        df['CPI_mom'] = df['CPIAUCSL'].pct_change()

    if 'PAYEMS' in df.columns:
        df['PAYEMS_chg'] = df['PAYEMS'].diff()

    if 'DCOILWTICO' in df.columns:
        df['OIL_ret'] = np.log(df['DCOILWTICO'] / df['DCOILWTICO'].shift(1))

    if 'DTWEXBGS' in df.columns:
        df['USD_ret'] = np.log(df['DTWEXBGS'] / df['DTWEXBGS'].shift(1))

    df = df.dropna()
    return df


# =====================================================================
# CLASSE PRINCIPALE
# =====================================================================

class HybridModel:
    """
    Charge et utilise le modele hybride ARIMA+Transformer exporte.

    Parametres
    ----------
    export_dir : str
        Chemin vers le dossier d'export (contient transformer.pt,
        arima_model.pkl, scalers.pkl, metadata.json).
    fred_api_key : str, optional
        Cle API FRED. Necessaire uniquement si refresh_data=True.
    """

    def __init__(self, export_dir, fred_api_key=None):
        self.export_dir = export_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Charger metadata
        with open(os.path.join(export_dir, 'metadata.json'), 'r') as f:
            self.metadata = json.load(f)

        # Charger ARIMA
        with open(os.path.join(export_dir, 'arima_model.pkl'), 'rb') as f:
            self.arima = pickle.load(f)

        # Charger scalers
        with open(os.path.join(export_dir, 'scalers.pkl'), 'rb') as f:
            scalers = pickle.load(f)
            self.scaler_features = scalers['scaler_features']
            self.scaler_residuals = scalers['scaler_residuals']

        # Charger Transformer
        checkpoint = torch.load(
            os.path.join(export_dir, 'transformer.pt'),
            map_location=self.device,
            weights_only=False
        )
        self.transformer = DJIATransformer(
            n_features=checkpoint['n_features'],
            d_model=checkpoint['d_model'],
            n_heads=checkpoint['n_heads'],
            n_layers=checkpoint['n_layers'],
            d_ff=checkpoint['d_ff'],
            dropout=checkpoint['dropout'],
        ).to(self.device)
        self.transformer.load_state_dict(checkpoint['model_state_dict'])
        self.transformer.eval()

        self.feature_cols = checkpoint['feature_cols']
        self.lookback = checkpoint['lookback']
        self.fred_api_key = fred_api_key or os.environ.get("FRED_API_KEY", "")

        # Charger les predictions pre-calculees si disponibles
        pred_path = os.path.join(export_dir, 'predictions.csv')
        if os.path.exists(pred_path):
            self._cached_predictions = pd.read_csv(pred_path, index_col=0, parse_dates=True)
        else:
            self._cached_predictions = None

        print(f"Modele hybride charge depuis {export_dir}/")
        print(f"  ARIMA        : {tuple(self.metadata['arima_order'])}")
        print(f"  Transformer  : {checkpoint['n_features']} features, lookback={self.lookback}")
        print(f"  Derniere date: {self.metadata['last_date']}")
        print(f"  Derniere val : {self.metadata['last_value']:,.2f} $")
        print(f"  Device       : {self.device}")

    # -----------------------------------------------------------------
    # Prediction avec donnees en cache (sans API)
    # -----------------------------------------------------------------

    def get_cached_predictions(self):
        """Retourne les predictions pre-calculees depuis le notebook."""
        if self._cached_predictions is None:
            raise FileNotFoundError("Pas de predictions.csv dans le dossier d'export.")
        return self._cached_predictions.copy()

    # -----------------------------------------------------------------
    # Prediction future (ARIMA seul, sans features fraiches)
    # -----------------------------------------------------------------

    def predict_arima(self, n_days=252):
        """
        Prediction ARIMA seule sur n_days jours de trading.
        Ne necessite pas de donnees fraiches.

        Retourne un DataFrame avec colonnes:
            Prediction_ARIMA, Borne_Inferieure_95, Borne_Superieure_95
        """
        result = self.arima.predict(n_periods=n_days, return_conf_int=True, alpha=0.05)
        values = np.asarray(result[0]).flatten()
        conf = np.asarray(result[1])

        # Interpoler les NaN eventuels
        values = self._interpolate(values)
        for col in range(conf.shape[1]):
            conf[:, col] = self._interpolate(conf[:, col])

        last_date = pd.Timestamp(self.metadata['last_date'])
        dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n_days)

        return pd.DataFrame({
            'Prediction_ARIMA': values,
            'Borne_Inferieure_95': conf[:, 0],
            'Borne_Superieure_95': conf[:, 1],
        }, index=dates)

    # -----------------------------------------------------------------
    # Prediction hybride complete (ARIMA + Transformer)
    # -----------------------------------------------------------------

    def predict(self, n_days=252, refresh_data=False, df_features=None):
        """
        Prediction hybride sur n_days jours futurs.

        Parametres
        ----------
        n_days : int
            Nombre de jours de trading a predire.
        refresh_data : bool
            Si True, telecharge les dernieres donnees FRED pour alimenter
            le Transformer avec des features a jour.
        df_features : DataFrame, optional
            DataFrame de features pre-calcule (alternative a refresh_data).
            Doit contenir les colonnes listees dans metadata['feature_cols'].

        Retourne
        --------
        DataFrame avec colonnes:
            Prediction_ARIMA, Prediction_Hybride, Correction_Transformer,
            Borne_Inferieure_95, Borne_Superieure_95, Variation_Hybride,
            Pct_Variation
        """
        # ARIMA forecast
        arima_df = self.predict_arima(n_days)
        future_dates = arima_df.index
        arima_values = arima_df['Prediction_ARIMA'].values

        # Obtenir les features pour le Transformer
        if df_features is not None:
            feat_scaled = self.scaler_features.transform(df_features[self.feature_cols].values)
        elif refresh_data:
            feat_scaled = self._fetch_fresh_features()
        elif self._cached_predictions is not None:
            # Utiliser les predictions en cache directement
            cached = self._cached_predictions.copy()
            if n_days <= len(cached):
                cached = cached.iloc[:n_days]
            return cached
        else:
            raise ValueError(
                "Pas de features disponibles. Utilisez refresh_data=True "
                "ou fournissez df_features."
            )

        # Prediction Transformer (rolling)
        hybrid_values, corrections = self._predict_transformer_rolling(
            arima_values, feat_scaled, n_days
        )

        last_val = self.metadata['last_value']
        forecast_df = pd.DataFrame({
            'Prediction_ARIMA': arima_values,
            'Prediction_Hybride': hybrid_values,
            'Correction_Transformer': corrections,
            'Borne_Inferieure_95': arima_df['Borne_Inferieure_95'].values,
            'Borne_Superieure_95': arima_df['Borne_Superieure_95'].values,
        }, index=future_dates)
        forecast_df.index.name = 'Date'
        forecast_df['Variation_Hybride'] = forecast_df['Prediction_Hybride'] - last_val
        forecast_df['Pct_Variation'] = (forecast_df['Variation_Hybride'] / last_val) * 100

        return forecast_df

    # -----------------------------------------------------------------
    # One-step-ahead sur une periode historique (backtesting)
    # -----------------------------------------------------------------

    def predict_eval(self, df_full, eval_index, arima_forecast_series):
        """
        Prediction hybride one-step-ahead pour du backtesting.

        Parametres
        ----------
        df_full : DataFrame
            Donnees completes (train + eval) avec les feature_cols.
        eval_index : DatetimeIndex
            Dates sur lesquelles evaluer.
        arima_forecast_series : Series
            Previsions ARIMA indexees par date.

        Retourne
        --------
        (hybrid_preds: Series, corrections: Series)
        """
        self.transformer.eval()
        hybrid_preds = []
        corrections = []

        full_features = df_full[self.feature_cols].values
        full_scaled = self.scaler_features.transform(full_features)
        full_dates = df_full.index

        with torch.no_grad():
            for date in eval_index:
                pos = full_dates.get_loc(date)

                if pos < self.lookback:
                    hybrid_preds.append(arima_forecast_series.loc[date])
                    corrections.append(0.0)
                    continue

                window = full_scaled[pos - self.lookback:pos]
                x = torch.FloatTensor(window).unsqueeze(0).to(self.device)
                res_scaled = self.transformer(x).item()
                res_actual = self.scaler_residuals.inverse_transform([[res_scaled]])[0, 0]

                arima_val = arima_forecast_series.loc[date]
                hybrid_preds.append(arima_val + res_actual)
                corrections.append(res_actual)

        return (pd.Series(hybrid_preds, index=eval_index),
                pd.Series(corrections, index=eval_index))

    # -----------------------------------------------------------------
    # Mise a jour ARIMA avec nouvelles donnees
    # -----------------------------------------------------------------

    def update_arima(self, new_values):
        """
        Met a jour le modele ARIMA avec de nouvelles observations.

        Parametres
        ----------
        new_values : array-like
            Nouvelles valeurs du DJIA a ajouter.
        """
        self.arima.update(new_values)
        if hasattr(new_values, '__len__'):
            self.metadata['last_value'] = float(new_values[-1])
        else:
            self.metadata['last_value'] = float(new_values)
        print(f"ARIMA mis a jour avec {len(new_values) if hasattr(new_values, '__len__') else 1} nouvelles observations.")

    # -----------------------------------------------------------------
    # Sauvegarde apres mise a jour
    # -----------------------------------------------------------------

    def save(self, export_dir=None):
        """Sauvegarde l'etat actuel du modele (utile apres update_arima)."""
        out = export_dir or self.export_dir
        os.makedirs(out, exist_ok=True)

        with open(os.path.join(out, 'arima_model.pkl'), 'wb') as f:
            pickle.dump(self.arima, f)

        with open(os.path.join(out, 'metadata.json'), 'w') as f:
            json.dump(self.metadata, f, indent=2)

        torch.save({
            'model_state_dict': self.transformer.state_dict(),
            'n_features': self.metadata['n_features'],
            'd_model': self.metadata['d_model'],
            'n_heads': self.metadata['n_heads'],
            'n_layers': self.metadata['n_layers'],
            'd_ff': self.metadata['d_ff'],
            'dropout': self.metadata['dropout'],
            'lookback': self.lookback,
            'feature_cols': self.feature_cols,
            'arima_order': tuple(self.metadata['arima_order']),
        }, os.path.join(out, 'transformer.pt'))

        with open(os.path.join(out, 'scalers.pkl'), 'wb') as f:
            pickle.dump({
                'scaler_features': self.scaler_features,
                'scaler_residuals': self.scaler_residuals,
            }, f)

        print(f"Modele sauvegarde dans {out}/")

    # -----------------------------------------------------------------
    # Methodes internes
    # -----------------------------------------------------------------

    def _predict_transformer_rolling(self, arima_values, feat_scaled, n_days):
        """Prediction rolling du Transformer sur l'horizon futur."""
        self.transformer.eval()
        hybrid = []
        corrections = []

        with torch.no_grad():
            for i in range(n_days):
                if i == 0:
                    window = feat_scaled[-self.lookback:]
                else:
                    window = feat_scaled[-(self.lookback - min(i, self.lookback)):]
                    if len(window) < self.lookback:
                        pad = np.tile(window[-1:], (self.lookback - len(window), 1))
                        window = np.vstack([pad, window])

                x = torch.FloatTensor(window[-self.lookback:]).unsqueeze(0).to(self.device)
                res_scaled = self.transformer(x).item()
                res_actual = self.scaler_residuals.inverse_transform([[res_scaled]])[0, 0]

                hybrid.append(arima_values[i] + res_actual)
                corrections.append(res_actual)

        return hybrid, corrections

    def _fetch_fresh_features(self):
        """Telecharge les dernieres donnees FRED et calcule les features."""
        fred = Fred(api_key=self.fred_api_key)
        raw = {}
        for sid in self.metadata['fred_series']:
            try:
                raw[sid] = fred.get_series(sid, observation_start=self.metadata['data_start'])
            except Exception:
                pass

        df = pd.DataFrame(raw)
        df.index = pd.to_datetime(df.index)
        df = df.ffill().bfill()
        df = df[df['DJIA'].notna()].copy()
        df = add_features(df)

        return self.scaler_features.transform(df[self.feature_cols].values)

    @staticmethod
    def _interpolate(values):
        """Interpole les NaN par interpolation lineaire."""
        if np.isnan(values).any():
            valid = np.where(~np.isnan(values))[0]
            if len(valid) > 0:
                values = np.interp(np.arange(len(values)), valid, values[valid])
        return values

    def __repr__(self):
        return (
            f"HybridModel(arima={tuple(self.metadata['arima_order'])}, "
            f"transformer={self.metadata['n_features']}feat, "
            f"lookback={self.lookback}, "
            f"last={self.metadata['last_date']})"
        )
