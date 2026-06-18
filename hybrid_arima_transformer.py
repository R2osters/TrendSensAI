"""
Modele Hybride ARIMA + Transformer -- Prediction DJIA
=====================================================
Combine ARIMA (tendance lineaire) et un Transformer (correction non-lineaire)
a partir de ~22 series macroeconomiques FRED.

Usage:
    python hybrid_arima_transformer.py
"""

import warnings
warnings.filterwarnings('ignore')

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from fredapi import Fred
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from pmdarima import auto_arima
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

plt.style.use('seaborn-v0_8-whitegrid')

# =====================================================================
# CONFIGURATION
# =====================================================================

FRED_API_KEY  = os.environ.get("FRED_API_KEY", "")

DATA_START    = '2015-01-01'
CUTOFF_TRAIN  = '2020-01-01'
CUTOFF_EVAL   = '2025-01-01'
N_FUTURE      = 252

LOOKBACK      = 60
D_MODEL       = 64
N_HEADS       = 4
N_LAYERS      = 3
D_FF          = 128
DROPOUT       = 0.1
BATCH_SIZE    = 32
EPOCHS_P1     = 100
EPOCHS_P2     = 50
LR_P1         = 1e-3
LR_P2         = 5e-4
PATIENCE      = 15

FRED_SERIES = {
    'DJIA':        'Dow Jones Industrial Average',
    'SP500':       'S&P 500',
    'NASDAQCOM':   'NASDAQ Composite',
    'VIXCLS':      'CBOE Volatility Index (VIX)',
    'DGS10':       'Treasury Yield 10Y',
    'DGS2':        'Treasury Yield 2Y',
    'T10Y2Y':      'Treasury Spread 10Y-2Y',
    'DFF':         'Federal Funds Rate',
    'DCOILWTICO':  'Crude Oil WTI',
    'DTWEXBGS':    'Trade Weighted US Dollar Index',
    'BAMLC0A0CM':  'Corporate Bond Spread',
    'ICSA':        'Initial Jobless Claims',
    'CPIAUCSL':    'Consumer Price Index (CPI)',
    'UNRATE':      'Unemployment Rate',
    'PAYEMS':      'Nonfarm Payrolls',
    'INDPRO':      'Industrial Production Index',
    'UMCSENT':     'Consumer Sentiment (UMich)',
    'RSAFS':       'Retail Sales',
    'PCE':         'Personal Consumption Expenditures',
    'M2SL':        'M2 Money Supply',
    'HOUST':       'Housing Starts',
    'PERMIT':      'Building Permits',
    'GDPC1':       'Real GDP',
    'CP':          'Corporate Profits',
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =====================================================================
# COLLECTE DES DONNEES
# =====================================================================

def collect_fred_data(api_key, series_dict, start_date):
    """Collecte les series depuis l'API FRED."""
    fred = Fred(api_key=api_key)
    raw_data = {}
    failed = []

    for series_id, description in series_dict.items():
        try:
            s = fred.get_series(series_id, observation_start=start_date)
            raw_data[series_id] = s
            print(f"  + {series_id:15s} | {len(s):5d} obs | {description}")
        except Exception as e:
            failed.append(series_id)
            print(f"  x {series_id:15s} | ERREUR : {e}")

    print(f"\nSeries collectees : {len(raw_data)}/{len(series_dict)}")
    if failed:
        print(f"Series echouees   : {failed}")

    df_raw = pd.DataFrame(raw_data)
    df_raw.index = pd.to_datetime(df_raw.index)
    df_raw.index.name = 'Date'
    return df_raw


def preprocess_data(df_raw):
    """Nettoyage et forward/backward fill."""
    df = df_raw.ffill()
    df = df[df['DJIA'].notna()].copy()
    df = df.bfill()
    print(f"DataFrame apres nettoyage : {df.shape}")
    print(f"Valeurs manquantes restantes : {df.isna().sum().sum()}")
    return df


def add_features(df):
    """Feature engineering sur le DJIA et les series macro."""
    # Rendements logarithmiques
    df['DJIA_ret_1d']  = np.log(df['DJIA'] / df['DJIA'].shift(1))
    df['DJIA_ret_5d']  = np.log(df['DJIA'] / df['DJIA'].shift(5))
    df['DJIA_ret_21d'] = np.log(df['DJIA'] / df['DJIA'].shift(21))

    # Moyennes mobiles
    df['DJIA_MA20']  = df['DJIA'].rolling(20).mean()
    df['DJIA_MA50']  = df['DJIA'].rolling(50).mean()
    df['DJIA_MA200'] = df['DJIA'].rolling(200).mean()

    # Ratio cours / moyennes mobiles
    df['DJIA_ratio_MA20'] = df['DJIA'] / df['DJIA_MA20']
    df['DJIA_ratio_MA50'] = df['DJIA'] / df['DJIA_MA50']

    # Volatilite realisee
    df['DJIA_vol_20d'] = df['DJIA_ret_1d'].rolling(20).std() * np.sqrt(252)

    # RSI 14 jours
    delta = df['DJIA'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df['DJIA_RSI'] = 100 - (100 / (1 + rs))

    # Rendements des autres indices
    for col in ['SP500', 'NASDAQCOM']:
        if col in df.columns:
            df[f'{col}_ret_1d'] = np.log(df[col] / df[col].shift(1))

    # Spread de credit (variation)
    if 'BAMLC0A0CM' in df.columns:
        df['credit_spread_chg'] = df['BAMLC0A0CM'].diff()

    # VIX variation
    if 'VIXCLS' in df.columns:
        df['VIX_chg'] = df['VIXCLS'].diff()
        df['VIX_ret'] = np.log(df['VIXCLS'] / df['VIXCLS'].shift(1))

    # Variation mensuelle du CPI
    if 'CPIAUCSL' in df.columns:
        df['CPI_mom'] = df['CPIAUCSL'].pct_change()

    # Variation des payrolls
    if 'PAYEMS' in df.columns:
        df['PAYEMS_chg'] = df['PAYEMS'].diff()

    # Petrole -- rendement
    if 'DCOILWTICO' in df.columns:
        df['OIL_ret'] = np.log(df['DCOILWTICO'] / df['DCOILWTICO'].shift(1))

    # Dollar -- rendement
    if 'DTWEXBGS' in df.columns:
        df['USD_ret'] = np.log(df['DTWEXBGS'] / df['DTWEXBGS'].shift(1))

    df = df.dropna()
    print(f"DataFrame final avec features : {df.shape}")
    return df


# =====================================================================
# ARCHITECTURE TRANSFORMER
# =====================================================================

class TimeSeriesDataset(Dataset):
    """Dataset pour le Transformer. Entree: fenetre de LOOKBACK jours, Sortie: residu ARIMA."""

    def __init__(self, features, targets, lookback=LOOKBACK):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)
        self.lookback = lookback

    def __len__(self):
        return len(self.features) - self.lookback

    def __getitem__(self, idx):
        x = self.features[idx:idx + self.lookback]
        y = self.targets[idx + self.lookback]
        return x, y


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
    """
    Transformer encoder pour predire les residus ARIMA.
    Input projection -> Positional Encoding -> Transformer Encoder ->
    Global Average Pooling -> Dense layers -> Output (1 valeur)
    """

    def __init__(self, n_features, d_model=D_MODEL, n_heads=N_HEADS,
                 n_layers=N_LAYERS, d_ff=D_FF, dropout=DROPOUT):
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
# ENTRAINEMENT
# =====================================================================

def train_model(model, train_loader, val_loader, epochs, lr, patience, phase_name="Phase 1"):
    """Boucle d'entrainement avec early stopping et cosine annealing."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': []}
    best_state = None

    for epoch in range(epochs):
        # Train
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        scheduler.step()

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            lr_current = optimizer.param_groups[0]['lr']
            print(f"  [{phase_name}] Epoch {epoch+1:3d}/{epochs} | "
                  f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
                  f"LR: {lr_current:.2e} | Patience: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print(f"  [{phase_name}] Early stopping a l'epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"  [{phase_name}] Meilleur val_loss : {best_val_loss:.6f}")
    return history


# =====================================================================
# PREDICTION HYBRIDE
# =====================================================================

def predict_hybrid_eval(model, scaler_feat, scaler_res, arima_forecast,
                        df_full, feature_cols, eval_index, lookback=LOOKBACK):
    """
    Prediction hybride one-step-ahead sur une periode d'evaluation.
    Pour chaque jour :
      1. Prend les LOOKBACK jours de features reelles precedents
      2. Le Transformer predit le residu ARIMA
      3. Prediction hybride = ARIMA + residu Transformer
    """
    model.eval()
    hybrid_preds = []
    transformer_corrections = []

    full_features = df_full[feature_cols].values
    full_features_scaled = scaler_feat.transform(full_features)
    full_dates = df_full.index

    with torch.no_grad():
        for date in eval_index:
            pos = full_dates.get_loc(date)

            if pos < lookback:
                hybrid_preds.append(arima_forecast.loc[date])
                transformer_corrections.append(0.0)
                continue

            window = full_features_scaled[pos - lookback:pos]
            x = torch.FloatTensor(window).unsqueeze(0).to(device)
            res_scaled = model(x).item()
            res_actual = scaler_res.inverse_transform([[res_scaled]])[0, 0]

            arima_val = arima_forecast.loc[date]
            hybrid_val = arima_val + res_actual

            hybrid_preds.append(hybrid_val)
            transformer_corrections.append(res_actual)

    return (pd.Series(hybrid_preds, index=eval_index),
            pd.Series(transformer_corrections, index=eval_index))


def predict_future(model, scaler_feat, scaler_res, arima_forecast_values,
                   all_feat_scaled, future_dates, lookback=LOOKBACK):
    """Prediction hybride rolling sur l'horizon futur (sans nouvelles features)."""
    model.eval()
    hybrid_future = []
    transformer_corrections = []
    future_arima_values = np.asarray(arima_forecast_values).flatten()

    with torch.no_grad():
        for i in range(len(future_dates)):
            if i == 0:
                window = all_feat_scaled[-lookback:]
            else:
                window = all_feat_scaled[-(lookback - min(i, lookback)):]
                if len(window) < lookback:
                    pad = np.tile(window[-1:], (lookback - len(window), 1))
                    window = np.vstack([pad, window])

            x = torch.FloatTensor(window[-lookback:]).unsqueeze(0).to(device)
            res_scaled = model(x).item()
            res_actual = scaler_res.inverse_transform([[res_scaled]])[0, 0]

            arima_val = future_arima_values[i]
            hybrid_val = arima_val + res_actual

            hybrid_future.append(hybrid_val)
            transformer_corrections.append(res_actual)

    return hybrid_future, transformer_corrections


def interpolate_nan(values):
    """Interpole lineairement les NaN dans un array."""
    n_nan = np.isnan(values).sum()
    if n_nan > 0:
        print(f"  {n_nan} NaN detectes -- interpolation lineaire")
        valid_idx = np.where(~np.isnan(values))[0]
        if len(valid_idx) > 0:
            values = np.interp(np.arange(len(values)), valid_idx, values[valid_idx])
    return values


def interpolate_conf_int(conf_int):
    """Interpole les NaN dans une matrice d'intervalles de confiance."""
    for col in range(conf_int.shape[1]):
        v = conf_int[:, col]
        vi = np.where(~np.isnan(v))[0]
        if len(vi) > 0 and np.isnan(v).any():
            conf_int[:, col] = np.interp(np.arange(len(v)), vi, v[vi])
    return conf_int


# =====================================================================
# METRIQUES
# =====================================================================

def compute_metrics(actual, predicted, name=""):
    """Calcule MAE, RMSE, MAPE, R2, MSE."""
    actual_arr = np.asarray(actual).flatten()
    pred_arr = np.asarray(predicted).flatten()
    return {
        'name': name,
        'MAE':  mean_absolute_error(actual_arr, pred_arr),
        'RMSE': np.sqrt(mean_squared_error(actual_arr, pred_arr)),
        'MAPE': np.mean(np.abs((actual_arr - pred_arr) / actual_arr)) * 100,
        'R2':   r2_score(actual_arr, pred_arr),
        'MSE':  mean_squared_error(actual_arr, pred_arr),
    }


def print_metrics_comparison(metrics_arima, metrics_hybrid, title=""):
    """Affiche un tableau comparatif des metriques."""
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)
    print(f"{'Metrique':>10s} | {'ARIMA seul':>15s} | {'Hybride':>15s} | {'Amelioration':>15s}")
    print("-" * 70)
    for metric in ['MAE', 'RMSE', 'MAPE', 'R2']:
        v_a = metrics_arima[metric]
        v_h = metrics_hybrid[metric]
        if metric == 'R2':
            imp = v_h - v_a
            print(f"{'R2':>10s} | {v_a:>15.4f} | {v_h:>15.4f} | {imp:>+15.4f}")
        else:
            imp = (v_a - v_h) / abs(v_a) * 100 if v_a != 0 else 0
            fmt = '.2f' if metric != 'MAPE' else '.4f'
            print(f"{metric:>10s} | {v_a:>15{fmt}} | {v_h:>15{fmt}} | {imp:>+14.1f}%")
    print("=" * 70)


# =====================================================================
# SAUVEGARDE
# =====================================================================

def save_results(forecast_df, model, n_features, feature_cols, final_order,
                 scaler_features, scaler_residuals, final_metrics):
    """Sauvegarde predictions, modele, scalers et metriques."""
    output_csv = 'predictions_hybrid_arima_transformer.csv'
    forecast_df.to_csv(output_csv)
    print(f"Predictions sauvegardees : {output_csv}")

    model_save_path = 'transformer_djia_model.pt'
    torch.save({
        'model_state_dict': model.state_dict(),
        'n_features': n_features,
        'd_model': D_MODEL,
        'n_heads': N_HEADS,
        'n_layers': N_LAYERS,
        'd_ff': D_FF,
        'dropout': DROPOUT,
        'lookback': LOOKBACK,
        'feature_cols': feature_cols,
        'arima_order': final_order,
    }, model_save_path)
    print(f"Modele Transformer sauvegarde : {model_save_path}")

    with open('scalers_hybrid.pkl', 'wb') as f:
        pickle.dump({
            'scaler_features': scaler_features,
            'scaler_residuals': scaler_residuals,
        }, f)
    print("Scalers sauvegardes : scalers_hybrid.pkl")

    metrics_out = pd.DataFrame([
        {'Metric': k, 'Value': v} for k, v in final_metrics.items() if k != 'name'
    ])
    metrics_out.to_csv('model_metrics_hybrid.csv', index=False)
    print("Metriques sauvegardees : model_metrics_hybrid.csv")


# =====================================================================
# PIPELINE PRINCIPAL
# =====================================================================

def prepare_transformer_data(df_slice, feature_cols, arima_residuals,
                             scaler_features, scaler_residuals,
                             fit_scalers=True, val_ratio=0.2):
    """Prepare les DataLoaders pour le Transformer."""
    features = df_slice[feature_cols].values

    if fit_scalers:
        scaler_features.fit(features)
        scaler_residuals.fit(arima_residuals.values.reshape(-1, 1))

    feat_scaled = scaler_features.transform(features)

    res_aligned = pd.Series(0.0, index=df_slice.index)
    common_idx = arima_residuals.index.intersection(df_slice.index)
    res_aligned.loc[common_idx] = arima_residuals.loc[common_idx].values
    targets_scaled = scaler_residuals.transform(res_aligned.values.reshape(-1, 1)).flatten()

    dataset = TimeSeriesDataset(feat_scaled, targets_scaled, lookback=LOOKBACK)
    n_train = int(len(dataset) * (1 - val_ratio))
    n_val = len(dataset) - n_train

    train_subset, val_subset = torch.utils.data.random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"  Echantillons train : {n_train}, val : {n_val}")
    return train_loader, val_loader, feat_scaled


def run_arima(series, trace=False):
    """Entraine un ARIMA via auto_arima et retourne le modele."""
    model_arima = auto_arima(
        series.values,
        seasonal=False,
        stepwise=True,
        max_p=5, max_q=5, max_d=2,
        suppress_warnings=True,
        trace=trace,
        error_action='ignore',
        information_criterion='aic'
    )
    print(f"  Ordre ARIMA : {model_arima.order} | AIC : {model_arima.aic():.2f}")
    return model_arima


def arima_forecast(model_arima, n_periods):
    """Genere les previsions ARIMA avec intervalles de confiance."""
    result = model_arima.predict(n_periods=n_periods, return_conf_int=True, alpha=0.05)
    values = interpolate_nan(np.asarray(result[0]).flatten())
    conf = interpolate_conf_int(np.asarray(result[1]))
    return values, conf


def arima_residuals_insample(model_arima, series):
    """Calcule les residus in-sample de l'ARIMA."""
    fitted_raw = model_arima.predict_in_sample()
    fitted_vals = np.asarray(fitted_raw).flatten()
    n_fitted = len(fitted_vals)
    residuals = pd.Series(
        series.iloc[-n_fitted:].values - fitted_vals,
        index=series.index[-n_fitted:]
    )
    return residuals


def main():
    print("=" * 70)
    print("  MODELE HYBRIDE ARIMA + TRANSFORMER -- PREDICTION DJIA")
    print("=" * 70)

    # -----------------------------------------------------------------
    # 1. Collecte et preparation des donnees
    # -----------------------------------------------------------------
    print("\n[1/8] Collecte des donnees FRED...")
    df_raw = collect_fred_data(FRED_API_KEY, FRED_SERIES, DATA_START)

    print("\n[2/8] Pretraitement...")
    df = preprocess_data(df_raw)
    df = add_features(df)

    feature_cols = [c for c in df.columns if c != 'DJIA']
    print(f"\nFeatures pour le Transformer : {len(feature_cols)}")

    # Division temporelle
    train_df = df[df.index < CUTOFF_TRAIN].copy()
    eval_df  = df[(df.index >= CUTOFF_TRAIN) & (df.index < CUTOFF_EVAL)].copy()
    test_df  = df[df.index >= CUTOFF_EVAL].copy()

    print(f"\nDivision : Train={len(train_df)}, Eval={len(eval_df)}, Test={len(test_df)}")

    # -----------------------------------------------------------------
    # 2. Phase 1 : ARIMA sur train (2015-2020)
    # -----------------------------------------------------------------
    print("\n[3/8] Phase 1 -- ARIMA sur 2015-2020...")
    train_djia = train_df['DJIA']
    model_arima_p1 = run_arima(train_djia, trace=True)
    residuals_train = arima_residuals_insample(model_arima_p1, train_djia)
    print(f"  Residus -- Moy : {residuals_train.mean():.2f}, Std : {residuals_train.std():.2f}")

    # Previsions ARIMA sur eval (2020-2025)
    arima_eval_values, arima_eval_conf = arima_forecast(model_arima_p1, len(eval_df))
    arima_forecast_eval = pd.Series(arima_eval_values, index=eval_df.index)

    # -----------------------------------------------------------------
    # 3. Phase 1 : Transformer sur train
    # -----------------------------------------------------------------
    print("\n[4/8] Phase 1 -- Entrainement du Transformer...")
    scaler_features = StandardScaler()
    scaler_residuals = StandardScaler()

    train_loader, val_loader, train_feat_scaled = prepare_transformer_data(
        train_df, feature_cols, residuals_train,
        scaler_features, scaler_residuals,
        fit_scalers=True, val_ratio=0.2
    )

    n_features = len(feature_cols)
    model = DJIATransformer(n_features=n_features).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Transformer : {n_params:,} parametres entrainables")

    history_p1 = train_model(model, train_loader, val_loader,
                             epochs=EPOCHS_P1, lr=LR_P1, patience=PATIENCE,
                             phase_name="Phase 1")

    # -----------------------------------------------------------------
    # 4. Phase 1 : Evaluation hybride (2020-2025)
    # -----------------------------------------------------------------
    print("\n[5/8] Phase 1 -- Evaluation hybride (2020-2025)...")
    df_train_eval = pd.concat([train_df, eval_df])
    hybrid_eval, corrections_eval = predict_hybrid_eval(
        model, scaler_features, scaler_residuals,
        arima_forecast_eval, df_train_eval, feature_cols, eval_df.index
    )

    actual_eval = eval_df['DJIA']
    m_arima_p1 = compute_metrics(actual_eval, arima_forecast_eval, "ARIMA seul")
    m_hybrid_p1 = compute_metrics(actual_eval, hybrid_eval, "Hybride")
    print_metrics_comparison(m_arima_p1, m_hybrid_p1, "PHASE 1 -- ARIMA vs Hybride (2020-2025)")

    # -----------------------------------------------------------------
    # 5. Phase 2 : Re-entrainement sur train+eval (2015-2025)
    # -----------------------------------------------------------------
    print("\n[6/8] Phase 2 -- Re-entrainement ARIMA (2015-2025)...")
    full_train_djia = pd.concat([train_df['DJIA'], eval_df['DJIA']])
    model_arima_p2 = run_arima(full_train_djia)
    residuals_full = arima_residuals_insample(model_arima_p2, full_train_djia)

    scaler_features_p2 = StandardScaler()
    scaler_residuals_p2 = StandardScaler()

    train_loader_p2, val_loader_p2, _ = prepare_transformer_data(
        df_train_eval, feature_cols, residuals_full,
        scaler_features_p2, scaler_residuals_p2,
        fit_scalers=True, val_ratio=0.15
    )

    print("  Fine-tuning du Transformer...")
    history_p2 = train_model(model, train_loader_p2, val_loader_p2,
                             epochs=EPOCHS_P2, lr=LR_P2, patience=PATIENCE,
                             phase_name="Phase 2")

    # Evaluation Phase 2 sur test (2025+)
    metrics_test = None
    if len(test_df) > 0:
        print("\n  Evaluation sur test (2025+)...")
        arima_test_values, arima_test_conf = arima_forecast(model_arima_p2, len(test_df))
        arima_forecast_test = pd.Series(arima_test_values, index=test_df.index)

        df_all = pd.concat([train_df, eval_df, test_df])
        hybrid_test, corrections_test = predict_hybrid_eval(
            model, scaler_features_p2, scaler_residuals_p2,
            arima_forecast_test, df_all, feature_cols, test_df.index
        )

        m_arima_t = compute_metrics(test_df['DJIA'], arima_test_values, "ARIMA seul")
        m_hybrid_t = compute_metrics(test_df['DJIA'], hybrid_test, "Hybride")
        metrics_test = {'arima': m_arima_t, 'hybrid': m_hybrid_t}
        print_metrics_comparison(m_arima_t, m_hybrid_t, "PHASE 2 -- Test (2025+)")

    # -----------------------------------------------------------------
    # 6. Entrainement final sur toutes les donnees
    # -----------------------------------------------------------------
    print("\n[7/8] Entrainement final (toutes les donnees)...")
    all_djia = df['DJIA']
    model_arima_final = run_arima(all_djia)
    final_order = model_arima_final.order
    residuals_final = arima_residuals_insample(model_arima_final, all_djia)

    scaler_features_final = StandardScaler()
    scaler_residuals_final = StandardScaler()

    train_loader_f, val_loader_f, all_feat_scaled = prepare_transformer_data(
        df, feature_cols, residuals_final,
        scaler_features_final, scaler_residuals_final,
        fit_scalers=True, val_ratio=0.1
    )

    history_final = train_model(model, train_loader_f, val_loader_f,
                                epochs=EPOCHS_P2, lr=LR_P2 * 0.5, patience=PATIENCE,
                                phase_name="Final")

    # -----------------------------------------------------------------
    # 7. Predictions futures (252 jours)
    # -----------------------------------------------------------------
    print(f"\n[8/8] Prediction de {N_FUTURE} jours futurs...")
    future_arima_values, future_conf_int = arima_forecast(model_arima_final, N_FUTURE)

    last_date = all_djia.index[-1]
    last_val = float(all_djia.iloc[-1])
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=N_FUTURE)

    hybrid_future, transformer_corrections = predict_future(
        model, scaler_features_final, scaler_residuals_final,
        future_arima_values, all_feat_scaled, future_dates
    )

    # Construction du DataFrame de resultats
    forecast_df = pd.DataFrame({
        'Prediction_ARIMA': future_arima_values,
        'Prediction_Hybride': hybrid_future,
        'Correction_Transformer': transformer_corrections,
        'Borne_Inferieure_95': future_conf_int[:, 0],
        'Borne_Superieure_95': future_conf_int[:, 1],
    }, index=future_dates)
    forecast_df.index.name = 'Date'
    forecast_df['Variation_Hybride'] = forecast_df['Prediction_Hybride'] - last_val
    forecast_df['Pct_Variation'] = (forecast_df['Variation_Hybride'] / last_val) * 100

    # -----------------------------------------------------------------
    # 8. Affichage et sauvegarde
    # -----------------------------------------------------------------
    final_metrics = metrics_test['hybrid'] if metrics_test else m_hybrid_p1

    save_results(forecast_df, model, n_features, feature_cols, final_order,
                 scaler_features_final, scaler_residuals_final, final_metrics)

    # Tableau des jalons
    milestones = [('1 semaine', 5), ('1 mois', 21), ('3 mois', 63),
                  ('6 mois', 126), ('1 an', 252)]

    print("\n" + "=" * 80)
    print(f"PREDICTIONS DJIA -- Modele Hybride ARIMA{final_order}+Transformer")
    print(f"Derniere valeur connue : {last_val:,.2f} $ ({last_date.strftime('%d/%m/%Y')})")
    print("=" * 80)
    print(f"\n{'Horizon':>12s} | {'Date':>12s} | {'Prediction':>12s} | {'Variation':>12s} | {'% Var.':>10s}")
    print("-" * 70)

    for label, n in milestones:
        if n <= len(forecast_df):
            row = forecast_df.iloc[n - 1]
            val = row['Prediction_Hybride']
            var = val - last_val
            pct = (var / last_val) * 100
            sign = '+' if var >= 0 else ''
            print(f"{label:>12s} | {row.name.strftime('%d/%m/%Y'):>12s} | {val:>10,.0f} $ | "
                  f"{sign}{var:>10,.0f} $ | {sign}{pct:>8.2f}%")

    print("=" * 80)

    # Predictions mensuelles
    print("\n" + "=" * 90)
    print("PREDICTIONS MENSUELLES DETAILLEES")
    print("=" * 90)
    monthly = forecast_df.resample('ME').last()
    print(f"\n{'Mois':>20s} | {'Hybride':>12s} | {'ARIMA':>12s} | {'Correction':>12s} | {'% Var.':>10s}")
    print("-" * 80)
    for idx, row in monthly.iterrows():
        pct = ((row['Prediction_Hybride'] - last_val) / last_val) * 100
        sign = '+' if pct >= 0 else ''
        print(f"{idx.strftime('%B %Y'):>20s} | {row['Prediction_Hybride']:>10,.0f} $ | "
              f"{row['Prediction_ARIMA']:>10,.0f} $ | {row['Correction_Transformer']:>+10,.0f} $ | "
              f"{sign}{pct:>8.2f}%")
    print("=" * 90)

    # Resume final
    print("\n" + "=" * 70)
    print("  ENTRAINEMENT TERMINE -- MODELE HYBRIDE ARIMA + TRANSFORMER")
    print("=" * 70)
    print(f"\n  Modele ARIMA       : {final_order}")
    print(f"  Transformer        : {n_params:,} parametres")
    print(f"  Features utilisees : {len(feature_cols)} series FRED + indicateurs derives")
    print(f"  Lookback           : {LOOKBACK} jours")
    print(f"  Predictions        : {N_FUTURE} jours de trading")
    print(f"\n  Phase 1 (Eval 2020-2025) :")
    print(f"    ARIMA seul  -- RMSE: {m_arima_p1['RMSE']:,.2f} $ | R2: {m_arima_p1['R2']:.4f}")
    print(f"    Hybride     -- RMSE: {m_hybrid_p1['RMSE']:,.2f} $ | R2: {m_hybrid_p1['R2']:.4f}")
    if metrics_test:
        print(f"\n  Phase 2 (Test 2025+) :")
        print(f"    ARIMA seul  -- RMSE: {metrics_test['arima']['RMSE']:,.2f} $ | R2: {metrics_test['arima']['R2']:.4f}")
        print(f"    Hybride     -- RMSE: {metrics_test['hybrid']['RMSE']:,.2f} $ | R2: {metrics_test['hybrid']['R2']:.4f}")
    print(f"\n  Derniere valeur connue : {last_val:,.2f} $")
    print(f"  Prediction 1 an       : {hybrid_future[-1]:,.2f} $ ({((hybrid_future[-1]-last_val)/last_val)*100:+.2f}%)")
    print("=" * 70)

    return forecast_df, model, model_arima_final


if __name__ == '__main__':
    forecast_df, transformer_model, arima_model = main()
