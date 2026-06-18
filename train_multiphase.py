"""
train_multiphase.py — Multi-phase LSTM training for DJIA prediction

Phase 1: Train on 2015-01-01 -> 2017-12-12, eval on 2017-12-12 -> 2020-12-12
Phase 2: Fine-tune on 2020-12-12 -> 2022-12-12, eval on 2022-12-12 -> today
Phase 3: Generate 252 business-day predictions from last available date

Outputs:
    djia_lstm_model_final.keras   — final model after Phase 2
    best_djia_model.keras         — best checkpoint from Phase 2
    predictions_djia_from_2025.csv — 252-day future predictions
    model_metrics.csv             — Phase 2 evaluation metrics
    phase1_eval_results.csv       — Phase 1 evaluation details
    phase2_eval_results.csv       — Phase 2 evaluation details
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
FRED_API_KEY    = os.environ.get("FRED_API_KEY", "")
LOOKBACK        = 60
N_FUTURE        = 252
DATA_START      = '2015-01-01'

# Phase boundaries
PHASE1_TRAIN_END = '2017-12-12'
PHASE1_EVAL_END  = '2020-12-12'
PHASE2_TRAIN_END = '2022-12-12'

# Output paths
MODEL_FINAL     = 'djia_lstm_model_final.keras'
MODEL_BEST      = 'best_djia_model.keras'
PRED_CSV        = 'predictions_djia_from_2025.csv'
METRICS_CSV     = 'model_metrics.csv'


# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA FROM FRED
# ─────────────────────────────────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    from fredapi import Fred
    print("[DATA] Fetching DJIA from FRED API...")
    fred = Fred(api_key=FRED_API_KEY)
    s = fred.get_series('DJIA', observation_start=DATA_START)
    df = s.to_frame(name='DJIA')
    df.index = pd.to_datetime(df.index)
    df = df.dropna()
    print(f"[DATA] Loaded {len(df)} rows: {df.index[0].date()} -> {df.index[-1].date()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# BUILD MODEL
# ─────────────────────────────────────────────────────────────────────────────
def build_model():
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout

    model = Sequential([
        LSTM(100, return_sequences=True, input_shape=(LOOKBACK, 1)),
        Dropout(0.2),
        LSTM(100, return_sequences=True),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25, activation='relu'),
        Dense(1),
    ])
    return model


# ─────────────────────────────────────────────────────────────────────────────
# CREATE SEQUENCES
# ─────────────────────────────────────────────────────────────────────────────
def create_sequences(scaled_data, lookback=LOOKBACK):
    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i - lookback:i, 0])
        y.append(scaled_data[i, 0])
    return np.array(X), np.array(y)


# ─────────────────────────────────────────────────────────────────────────────
# ONE-STEP-AHEAD EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_one_step(model, df_eval, scaler, phase_name):
    """
    One-step-ahead evaluation: for each day in df_eval,
    use the actual previous LOOKBACK days to predict the next value.
    """
    scaled_all = scaler.transform(df_eval[['DJIA']].values)

    actuals = []
    predictions = []

    for i in range(LOOKBACK, len(scaled_all)):
        seq = scaled_all[i - LOOKBACK:i].reshape(1, LOOKBACK, 1)
        pred_scaled = model.predict(seq, verbose=0)
        pred_val = scaler.inverse_transform(pred_scaled)[0, 0]
        actual_val = df_eval['DJIA'].iloc[i]
        predictions.append(pred_val)
        actuals.append(actual_val)

    actuals = np.array(actuals)
    predictions = np.array(predictions)

    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mae = mean_absolute_error(actuals, predictions)
    mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100
    r2 = r2_score(actuals, predictions)
    mse = mean_squared_error(actuals, predictions)

    print(f"\n{'='*60}")
    print(f"  {phase_name} EVALUATION")
    print(f"{'='*60}")
    print(f"  RMSE : {rmse:,.2f} $")
    print(f"  MAE  : {mae:,.2f} $")
    print(f"  MAPE : {mape:.4f} %")
    print(f"  R2   : {r2:.6f}")
    print(f"  MSE  : {mse:,.2f}")
    print(f"{'='*60}\n")

    # Save eval results
    dates = df_eval.index[LOOKBACK:]
    eval_df = pd.DataFrame({
        'Date': dates,
        'Actual': actuals,
        'Predicted': predictions,
        'Error': predictions - actuals,
    })

    metrics = {'RMSE': rmse, 'MAE': mae, 'MAPE': mape, 'R2': r2, 'MSE': mse}
    return eval_df, metrics


# ─────────────────────────────────────────────────────────────────────────────
# GENERATE FUTURE PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
def generate_future(model, df_hist, scaler):
    scaled = scaler.transform(df_hist[['DJIA']].values)
    seq = scaled[-LOOKBACK:].copy()

    preds = []
    for _ in range(N_FUTURE):
        nxt = model.predict(seq.reshape(1, LOOKBACK, 1), verbose=0)
        preds.append(float(nxt[0, 0]))
        seq = np.append(seq[1:], nxt[0, 0]).reshape(-1, 1)

    preds_inv = scaler.inverse_transform(
        np.array(preds).reshape(-1, 1)
    ).flatten()

    dates = pd.bdate_range(
        start=df_hist.index[-1] + pd.Timedelta(days=1),
        periods=N_FUTURE,
    )
    return pd.DataFrame({'Date': dates, 'Predicted_DJIA': preds_inv})


# =============================================================================
# MAIN
# =============================================================================
def main():
    import tensorflow as tf

    # ── Load all data ────────────────────────────────────────────────────
    df = load_data()

    # ── Scaler: fit on ALL data ──────────────────────────────────────────
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(df[['DJIA']].values)

    # ── Split data by phases ─────────────────────────────────────────────
    # Phase 1 train: DATA_START -> 2017-12-12
    # Phase 1 eval needs lookback before eval start, so we use all data up to 2020-12-12
    # Phase 2 train: 2020-12-12 -> 2022-12-12
    # Phase 2 eval: 2022-12-12 -> end

    p1_train_end = pd.Timestamp(PHASE1_TRAIN_END)
    p1_eval_end  = pd.Timestamp(PHASE1_EVAL_END)
    p2_train_end = pd.Timestamp(PHASE2_TRAIN_END)

    df_p1_train = df[df.index <= p1_train_end]
    # For eval, we need LOOKBACK days before eval start + eval period
    df_p1_eval  = df[(df.index > p1_train_end - pd.Timedelta(days=120)) &
                     (df.index <= p1_eval_end)]
    df_p2_train = df[(df.index > p1_eval_end - pd.Timedelta(days=120)) &
                     (df.index <= p2_train_end)]
    df_p2_eval  = df[(df.index > p2_train_end - pd.Timedelta(days=120))]

    print(f"\n[SPLIT] Phase 1 train: {len(df_p1_train)} rows "
          f"({df_p1_train.index[0].date()} -> {df_p1_train.index[-1].date()})")
    print(f"[SPLIT] Phase 1 eval : {len(df_p1_eval)} rows "
          f"({df_p1_eval.index[0].date()} -> {df_p1_eval.index[-1].date()})")
    print(f"[SPLIT] Phase 2 train: {len(df_p2_train)} rows "
          f"({df_p2_train.index[0].date()} -> {df_p2_train.index[-1].date()})")
    print(f"[SPLIT] Phase 2 eval : {len(df_p2_eval)} rows "
          f"({df_p2_eval.index[0].date()} -> {df_p2_eval.index[-1].date()})")

    # ======================================================================
    # PHASE 1: Initial Training
    # ======================================================================
    print("\n" + "#" * 60)
    print("  PHASE 1: INITIAL TRAINING (2015 -> 2017-12-12)")
    print("#" * 60)

    scaled_p1 = scaler.transform(df_p1_train[['DJIA']].values)
    X_p1, y_p1 = create_sequences(scaled_p1)
    X_p1 = X_p1.reshape(-1, LOOKBACK, 1)

    print(f"[PHASE1] Training samples: {len(X_p1)}")

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='mean_squared_error')

    callbacks_p1 = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=20, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6),
    ]

    history_p1 = model.fit(
        X_p1, y_p1,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        callbacks=callbacks_p1,
        verbose=1,
    )

    print(f"[PHASE1] Training done — {len(history_p1.history['loss'])} epochs")
    print(f"[PHASE1] Final loss: {history_p1.history['loss'][-1]:.6f} | "
          f"Val loss: {history_p1.history['val_loss'][-1]:.6f}")

    # Phase 1 evaluation
    eval_p1, metrics_p1 = evaluate_one_step(model, df_p1_eval, scaler, "PHASE 1")
    eval_p1.to_csv('phase1_eval_results.csv', index=False)
    print("[PHASE1] Saved phase1_eval_results.csv")

    # ======================================================================
    # PHASE 2: Fine-tuning
    # ======================================================================
    print("\n" + "#" * 60)
    print("  PHASE 2: FINE-TUNING (2020-12-12 -> 2022-12-12)")
    print("#" * 60)

    scaled_p2 = scaler.transform(df_p2_train[['DJIA']].values)
    X_p2, y_p2 = create_sequences(scaled_p2)
    X_p2 = X_p2.reshape(-1, LOOKBACK, 1)

    print(f"[PHASE2] Fine-tuning samples: {len(X_p2)}")

    # Reduce learning rate for fine-tuning
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
                  loss='mean_squared_error')

    callbacks_p2 = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=15, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=6, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_BEST, monitor='val_loss', save_best_only=True, verbose=1),
    ]

    history_p2 = model.fit(
        X_p2, y_p2,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=callbacks_p2,
        verbose=1,
    )

    print(f"[PHASE2] Fine-tuning done — {len(history_p2.history['loss'])} epochs")
    print(f"[PHASE2] Final loss: {history_p2.history['loss'][-1]:.6f} | "
          f"Val loss: {history_p2.history['val_loss'][-1]:.6f}")

    # Phase 2 evaluation
    eval_p2, metrics_p2 = evaluate_one_step(model, df_p2_eval, scaler, "PHASE 2")
    eval_p2.to_csv('phase2_eval_results.csv', index=False)
    print("[PHASE2] Saved phase2_eval_results.csv")

    # Save final model
    model.save(MODEL_FINAL)
    print(f"[MODEL] Saved {MODEL_FINAL}")

    # Save metrics (Phase 2 = final metrics)
    metrics_df = pd.DataFrame([
        {'Metric': k, 'Value': v} for k, v in metrics_p2.items()
    ])
    metrics_df.to_csv(METRICS_CSV, index=False)
    print(f"[METRICS] Saved {METRICS_CSV}")

    # ======================================================================
    # PHASE 3: Future Predictions
    # ======================================================================
    print("\n" + "#" * 60)
    print("  PHASE 3: GENERATING FUTURE PREDICTIONS (252 days)")
    print("#" * 60)

    pred_df = generate_future(model, df, scaler)
    pred_df.to_csv(PRED_CSV, index=False)
    print(f"[PRED] Saved {PRED_CSV}: {len(pred_df)} rows")
    print(f"[PRED] Range: {pred_df['Date'].iloc[0].date()} -> {pred_df['Date'].iloc[-1].date()}")
    print(f"[PRED] First value: {pred_df['Predicted_DJIA'].iloc[0]:,.0f} $")
    print(f"[PRED] Last value:  {pred_df['Predicted_DJIA'].iloc[-1]:,.0f} $")

    # ── Final summary ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Phase 1 RMSE: {metrics_p1['RMSE']:,.2f} $ | R2: {metrics_p1['R2']:.4f}")
    print(f"  Phase 2 RMSE: {metrics_p2['RMSE']:,.2f} $ | R2: {metrics_p2['R2']:.4f}")
    print(f"  Future predictions: {len(pred_df)} days")
    print(f"\n  Files produced:")
    print(f"    {MODEL_FINAL}")
    print(f"    {MODEL_BEST}")
    print(f"    {PRED_CSV}")
    print(f"    {METRICS_CSV}")
    print(f"    phase1_eval_results.csv")
    print(f"    phase2_eval_results.csv")
    print("=" * 60)


if __name__ == '__main__':
    main()
