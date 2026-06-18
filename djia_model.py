"""
djia_model.py — Modèle LSTM DJIA complet
Isole depuis djia_lstm_prediction.ipynb

Fonctions exposées pour dow.py :
    predict_next_day()  → (date_str, valeur, variation, pct, fig_plotly)
    predict_full_year() → (fig_plotly, metrics_html, summary_html)
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────────────────────
FRED_API_KEY    = os.environ.get("FRED_API_KEY", "")
LOOKBACK        = 60
N_FUTURE        = 252
DATA_START      = '2015-01-01'
MODEL_PATH      = 'djia_lstm_model_final.keras'
CHECKPOINT_PATH = 'best_djia_model.keras'
PRED_CSV        = 'predictions_djia_from_2025.csv'
PRED_CSV_2024   = 'predictions_djia_from_2024.csv'
METRICS_CSV     = 'model_metrics.csv'


# ─────────────────────────────────────────────────────────────────────────────
# DONNÉES FRED
# ─────────────────────────────────────────────────────────────────────────────
def _load_hist() -> pd.DataFrame:
    """Récupère les données DJIA depuis l'API FRED."""
    from fredapi import Fred
    fred = Fred(api_key=FRED_API_KEY)
    s = fred.get_series('DJIA', observation_start=DATA_START)
    df = s.to_frame(name='DJIA')
    df.index = pd.to_datetime(df.index)
    return df.dropna()


# ─────────────────────────────────────────────────────────────────────────────
# CHARGEMENT DES PRÉDICTIONS CSV
# ─────────────────────────────────────────────────────────────────────────────
def _load_pred_csv() -> pd.DataFrame | None:
    """Charge les prédictions pré-calculées depuis le CSV."""
    for path in [PRED_CSV, PRED_CSV_2024]:
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                date_col = next(
                    (c for c in df.columns if 'date' in c.lower() or 'unnamed' in c.lower()),
                    df.columns[0],
                )
                df = df.set_index(date_col)
                df.index = pd.to_datetime(df.index, errors='coerce')
                df = df[df.index.notna()]
                val_col = next(
                    (c for c in df.columns
                     if any(k in c.lower() for k in ['pred', 'djia', 'forecast'])),
                    df.columns[0],
                )
                out = df[[val_col]].rename(columns={val_col: 'Prediction'})
                out.index.name = 'Date'
                out = out[out['Prediction'].notna()]
                if len(out) > 0:
                    return out
            except Exception:
                continue
    return None


# ─────────────────────────────────────────────────────────────────────────────
# GÉNÉRATION À LA VOLÉE (si aucun CSV)
# ─────────────────────────────────────────────────────────────────────────────
def _generate_predictions(df_hist: pd.DataFrame) -> pd.DataFrame:
    """Charge le modèle Keras et génère N_FUTURE jours de prédictions."""
    import tensorflow as tf

    model_path = MODEL_PATH if os.path.exists(MODEL_PATH) else CHECKPOINT_PATH
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Aucun modèle .keras trouvé. "
            "Lancez d'abord le notebook djia_lstm_prediction.ipynb."
        )

    model = tf.keras.models.load_model(model_path)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(df_hist[['DJIA']].values)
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
    out = pd.DataFrame({'Prediction': preds_inv}, index=dates)
    out.index.name = 'Date'
    return out


def _get_data():
    """Retourne (df_hist, pred_df) — charge ou génère les prédictions."""
    df_hist = _load_hist()
    pred_df = _load_pred_csv()
    if pred_df is None:
        pred_df = _generate_predictions(df_hist)
    return df_hist, pred_df


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRIQUES
# ─────────────────────────────────────────────────────────────────────────────
def _load_metrics() -> dict:
    if not os.path.exists(METRICS_CSV):
        return {}
    try:
        df = pd.read_csv(METRICS_CSV)
        if 'Metric' in df.columns and 'Value' in df.columns:
            return {str(k).upper().strip(): float(v)
                    for k, v in zip(df['Metric'], df['Value'])}
    except Exception:
        pass
    return {}


# ═════════════════════════════════════════════════════════════════════════════
# FONCTIONS PUBLIQUES  (appelées depuis dow.py)
# ═════════════════════════════════════════════════════════════════════════════

def _theme(light=False):
    """Retourne un dict de couleurs selon le thème."""
    if light:
        return dict(
            paper_bg='rgba(0,0,0,0)',
            plot_bg='rgba(245,246,250,0.7)',
            grid='rgba(0,0,0,0.06)',
            line_border='#d4d7e0',
            tick='#9498ae',
            text_primary='#1a1d2e',
            text_secondary='#5c6178',
            text_muted='#9498ae',
            hist_line='#8a8faa',
            teal='#009e7e',
            red='#d93545',
            gold='#c4891a',
            gold_fill='rgba(196,137,26,0.08)',
            legend_bg='rgba(255,255,255,0.88)',
            annotation_bg='rgba(255,255,255,0.92)',
            marker_border='#ffffff',
        )
    return dict(
        paper_bg='rgba(0,0,0,0)',
        plot_bg='rgba(13,18,36,0.6)',
        grid='rgba(255,255,255,0.03)',
        line_border='#1a2038',
        tick='#3e4562',
        text_primary='#e8eaf0',
        text_secondary='#7a8099',
        text_muted='#3e4562',
        hist_line='#7a8099',
        teal='#00d4aa',
        red='#ff4757',
        gold='#f0a833',
        gold_fill='rgba(240,168,51,0.07)',
        legend_bg='rgba(8,12,24,0.85)',
        annotation_bg='rgba(8,12,24,0.90)',
        marker_border='#080c18',
    )


def predict_next_day(light=False) -> tuple:
    """
    Prédiction pour le prochain jour ouvrable.

    Retourne : (date_str, valeur, variation, pct, fig_plotly)
    """
    df_hist, pred_df = _get_data()
    t = _theme(light)

    today = pd.Timestamp.today().normalize()
    # Strictly after today to get the NEXT day prediction
    future = pred_df[pred_df.index > today]
    if len(future) == 0:
        # Fallback: take the last available prediction
        future = pred_df.tail(1)

    row       = future.iloc[0]
    next_date = row.name
    next_val  = float(row['Prediction'])
    last_val  = float(df_hist['DJIA'].iloc[-1])
    variation = next_val - last_val
    pct       = (variation / last_val) * 100

    # ── Graphique focalisé J+1 ────────────────────────────────────────────
    cutoff = df_hist.index[-1] - pd.DateOffset(days=45)
    recent = df_hist[df_hist.index >= cutoff]
    color  = t['teal'] if variation >= 0 else t['red']

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=recent.index, y=recent['DJIA'],
        mode='lines', name='Historique (45j)',
        line=dict(color=t['hist_line'], width=1.8),
        hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:,.0f} $</b><extra>Historique</extra>',
    ))
    fig.add_trace(go.Scatter(
        x=[df_hist.index[-1], next_date],
        y=[last_val, next_val],
        mode='lines', showlegend=False, hoverinfo='skip',
        line=dict(color=color, width=1.5, dash='dot'),
    ))
    fig.add_trace(go.Scatter(
        x=[next_date], y=[next_val],
        mode='markers+text', name='Prediction J+1',
        marker=dict(color=color, size=14, symbol='diamond',
                    line=dict(color=t['marker_border'], width=2)),
        text=[f'{next_val:,.0f} $'], textposition='top center',
        textfont=dict(family='DM Mono, monospace', size=12, color=color),
        hovertemplate=f'{next_date.strftime("%d/%m/%Y")}<br><b>{next_val:,.0f} $</b><extra></extra>',
    ))

    sign = '+' if variation >= 0 else ''
    fig.add_annotation(
        x=next_date, y=next_val,
        text=f'{sign}{pct:.2f}%', showarrow=False, yshift=42,
        font=dict(family='DM Mono, monospace', size=13, color=color),
        bgcolor=t['annotation_bg'], bordercolor=color,
        borderwidth=1, borderpad=6,
    )

    fig.update_layout(
        paper_bgcolor=t['paper_bg'],
        plot_bgcolor=t['plot_bg'],
        font=dict(family='DM Mono, monospace', color=t['text_secondary'], size=11),
        title=dict(
            text=f'<b>DJIA</b> — Prediction J+1 · {next_date.strftime("%d/%m/%Y")}',
            font=dict(family='Syne, sans-serif', size=15, color=t['text_primary']),
            x=0.02,
        ),
        legend=dict(bgcolor=t['legend_bg'], bordercolor=t['line_border'], borderwidth=1,
                    font=dict(size=10, color=t['text_secondary']), x=0.01, y=0.99),
        xaxis=dict(gridcolor=t['grid'], linecolor=t['line_border'],
                   tickfont=dict(color=t['tick'], size=10), showgrid=True),
        yaxis=dict(gridcolor=t['grid'], linecolor=t['line_border'],
                   tickfont=dict(color=t['tick'], size=10), tickformat=',.0f', showgrid=True),
        hovermode='x unified', height=380, margin=dict(l=10, r=20, t=55, b=15),
    )

    return next_date.strftime('%d/%m/%Y'), next_val, variation, pct, fig


def predict_full_year(light=False) -> tuple:
    """
    Prédiction 12 mois complète.

    Retourne : (fig_plotly, metrics_html, summary_html)
    """
    df_hist, pred_df = _get_data()
    t = _theme(light)

    # ── Graphique 12 mois ─────────────────────────────────────────────────
    cutoff    = df_hist.index[-1] - pd.DateOffset(months=6)
    hist      = df_hist[df_hist.index >= cutoff]
    last_date = df_hist.index[-1]
    last_val  = float(df_hist['DJIA'].iloc[-1])

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hist.index, y=hist['DJIA'],
        mode='lines', name='Historique DJIA',
        line=dict(color=t['hist_line'], width=1.8),
        hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:,.0f} $</b><extra>Historique</extra>',
    ))
    fig.add_trace(go.Scatter(
        x=[last_date, pred_df.index[0]],
        y=[last_val, pred_df['Prediction'].iloc[0]],
        mode='lines', showlegend=False, hoverinfo='skip',
        line=dict(color=t['gold'], width=1, dash='dot'),
    ))

    upper = pred_df['Prediction'] * 1.03
    lower = pred_df['Prediction'] * 0.97
    fig.add_trace(go.Scatter(
        x=list(pred_df.index) + list(pred_df.index[::-1]),
        y=list(upper) + list(lower[::-1]),
        fill='toself', fillcolor=t['gold_fill'],
        line=dict(color='rgba(0,0,0,0)'),
        name='Intervalle +/-3%', hoverinfo='skip',
    ))

    fig.add_trace(go.Scatter(
        x=pred_df.index, y=pred_df['Prediction'],
        mode='lines', name='Prediction LSTM',
        line=dict(color=t['gold'], width=2.2),
        hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:,.0f} $</b><extra>Prediction</extra>',
    ))

    ms_days   = [5, 21, 63, 126, 252]
    ms_labels = ['1 sem.', '1 mois', '3 mois', '6 mois', '1 an']
    mx, my, mt = [], [], []
    for n, lbl in zip(ms_days, ms_labels):
        if n <= len(pred_df):
            r = pred_df.iloc[n - 1]
            mx.append(r.name); my.append(r['Prediction']); mt.append(lbl)

    fig.add_trace(go.Scatter(
        x=mx, y=my, mode='markers+text', name='Jalons',
        marker=dict(color=t['teal'], size=9, symbol='diamond',
                    line=dict(color=t['marker_border'], width=1.5)),
        text=mt, textposition='top center',
        textfont=dict(family='DM Mono, monospace', size=10, color=t['teal']),
        hovertemplate='<b>%{text}</b><br>%{x|%d/%m/%Y}<br>%{y:,.0f} $<extra></extra>',
    ))

    fig.update_layout(
        paper_bgcolor=t['paper_bg'],
        plot_bgcolor=t['plot_bg'],
        font=dict(family='DM Mono, monospace', color=t['text_secondary'], size=11),
        title=dict(text='<b>DJIA</b> — Prediction LSTM · 12 mois',
                   font=dict(family='Syne, sans-serif', size=15, color=t['text_primary']), x=0.02),
        legend=dict(bgcolor=t['legend_bg'], bordercolor=t['line_border'], borderwidth=1,
                    font=dict(size=10, color=t['text_secondary']), x=0.01, y=0.99),
        xaxis=dict(gridcolor=t['grid'], linecolor=t['line_border'],
                   tickfont=dict(color=t['tick'], size=10), showgrid=True),
        yaxis=dict(gridcolor=t['grid'], linecolor=t['line_border'],
                   tickfont=dict(color=t['tick'], size=10), tickformat=',.0f', showgrid=True),
        hovermode='x unified', height=430, margin=dict(l=10, r=20, t=55, b=15),
    )

    # ── Métriques HTML ────────────────────────────────────────────────────
    metrics = _load_metrics()
    metrics_html = ''
    items = [
        ('RMSE', 'RMSE', '{:.2f}', ' $'),
        ('MAE',  'MAE',  '{:.2f}', ' $'),
        ('MAPE', 'MAPE', '{:.2f}', ' %'),
        ('R2',   'R2',   '{:.4f}', ''),
    ]
    cards = ''
    for key, label, fmt, unit in items:
        val = metrics.get(key)
        if val is not None:
            cards += f'''
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{fmt.format(float(val))}{unit}</div>
            </div>'''
    if cards:
        metrics_html = f'<div class="metrics-grid">{cards}</div>'

    # ── Tableau de synthèse HTML ──────────────────────────────────────────
    milestones = [('1 semaine', 5), ('1 mois', 21), ('3 mois', 63),
                  ('6 mois', 126), ('1 an', 252)]
    rows_html = ''
    for label, n in milestones:
        if n <= len(pred_df):
            r   = pred_df.iloc[n - 1]
            val = float(r['Prediction'])
            var = val - last_val
            pct = (var / last_val) * 100
            c   = t['teal'] if var >= 0 else t['red']
            s   = '+' if var >= 0 else ''
            rows_html += f'''
            <tr>
                <td class="tbl-horizon">{label}</td>
                <td class="tbl-date">{r.name.strftime("%d/%m/%Y")}</td>
                <td class="tbl-value">{val:,.0f} $</td>
                <td class="tbl-var" style="color:{c}">{s}{var:,.0f}</td>
                <td class="tbl-pct" style="color:{c};font-weight:600">{s}{pct:.2f}%</td>
            </tr>'''

    summary_html = f'''
    <table class="pred-table">
        <thead><tr>
            <th>Horizon</th><th>Date</th>
            <th>Valeur predite</th><th>Variation</th><th>% Var.</th>
        </tr></thead>
        <tbody>{rows_html}</tbody>
    </table>'''

    return fig, metrics_html, summary_html
