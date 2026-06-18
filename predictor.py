"""
predictor.py — Couche intermédiaire entre djia_model.py et dow.py

Responsabilités :
  - Détection des requêtes DJIA
  - Chargement des prédictions CSV (ou génération via djia_model)
  - Prédiction du jour suivant (J+1)
  - Construction des graphiques Plotly dark-theme
  - Rendu HTML des métriques et du tableau de synthèse
  - Point d'entrée run_prediction() appelé depuis dow.py
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Constantes dupliquées pour éviter l'import lourd au démarrage
PRED_2025_PATH  = 'predictions_djia_from_2025.csv'
PRED_2024_PATH  = 'predictions_djia_from_2024.csv'
METRICS_PATH    = 'model_metrics.csv'
MODEL_PATH      = 'djia_lstm_model_final.keras'
CHECKPOINT_PATH = 'best_djia_model.keras'
LOOKBACK        = 60


def _djia_model():
    """Import paresseux de djia_model (TensorFlow chargé uniquement à l'appel)."""
    import djia_model as _m
    return _m


def load_djia_data():
    """Proxy vers djia_model.load_djia_data()."""
    return _djia_model().load_djia_data()

# ─────────────────────────────────────────────────────────────────────────────
# DÉTECTION DE REQUÊTE DJIA
# ─────────────────────────────────────────────────────────────────────────────
_DJIA_KEYWORDS = [
    'dow jones', 'djia', 'dow', 'wall street', 'indice américain',
    'indice boursier', 'prédiction', 'prévision', 'évolution', 'tendance',
    'cours', 'bourse', 'action', 'performance', 'hausse', 'baisse',
    'marché', 'forecast', 'predict', 'market', 'jones', 'industrial',
    'average', 'croissance', 'analyse', 'investissement',
]


def detect_djia_query(text: str) -> bool:
    """Retourne True si la question concerne le Dow Jones / DJIA."""
    t = text.lower()
    return any(kw in t for kw in _DJIA_KEYWORDS)


# ─────────────────────────────────────────────────────────────────────────────
# CHARGEMENT DES PRÉDICTIONS PRÉ-CALCULÉES (CSV)
# ─────────────────────────────────────────────────────────────────────────────
def _parse_pred_csv(path: str) -> pd.DataFrame | None:
    """Lit un CSV de prédictions et retourne un DataFrame normalisé."""
    try:
        raw      = pd.read_csv(path)
        date_col = next(
            (c for c in raw.columns
             if any(k in c.lower() for k in ['date', 'index', 'unnamed: 0'])),
            None,
        )
        raw = raw.set_index(date_col) if date_col else raw.set_index(raw.columns[0])
        raw.index = pd.to_datetime(raw.index, errors='coerce')
        raw       = raw[raw.index.notna()]
        val_col   = next(
            (c for c in raw.columns
             if any(k in c.lower() for k in
                    ['pred', 'djia', 'value', 'close', 'price', 'forecast', 'future'])),
            raw.columns[0],
        )
        df = raw[[val_col]].rename(columns={val_col: 'Prediction'})
        df.index.name = 'Date'
        return df[df['Prediction'].notna()]
    except Exception:
        return None


def load_predictions() -> pd.DataFrame | None:
    """Charge les prédictions depuis les CSV générés par djia_model."""
    for path in [PRED_2025_PATH, PRED_2024_PATH]:
        if os.path.exists(path):
            df = _parse_pred_csv(path)
            if df is not None and len(df) > 0:
                return df
    return None


# ─────────────────────────────────────────────────────────────────────────────
# GÉNÉRATION À LA VOLÉE (si aucun CSV disponible)
# ─────────────────────────────────────────────────────────────────────────────
def generate_fresh_predictions(df_hist: pd.DataFrame) -> pd.DataFrame:
    """
    Charge le modèle LSTM sauvegardé et génère les prédictions futures.
    Utilise generate_future_predictions() de djia_model.
    """
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler

    model_path = MODEL_PATH if os.path.exists(MODEL_PATH) else CHECKPOINT_PATH
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Aucun modèle entraîné trouvé.\n"
            "Lancez d'abord le notebook djia_lstm_prediction.ipynb "
            "ou appelez djia_model.load_or_train()."
        )

    model  = tf.keras.models.load_model(model_path)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(df_hist[['DJIA']].values)
    scaled = scaler.transform(df_hist[['DJIA']].values)

    pred_df = generate_future_predictions(
        model, scaler,
        last_sequence=scaled[-LOOKBACK:],
        last_date=df_hist.index[-1],
    )
    # Normaliser la colonne pour compatibilité avec _parse_pred_csv
    pred_df = pred_df.set_index('Date')
    pred_df = pred_df.rename(columns={'Predicted_DJIA': 'Prediction'})
    return pred_df


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRIQUES
# ─────────────────────────────────────────────────────────────────────────────
def load_metrics() -> dict:
    """Charge les métriques du modèle depuis model_metrics.csv."""
    if not os.path.exists(METRICS_PATH):
        return {}
    try:
        df = pd.read_csv(METRICS_PATH)
        if 'Metric' in df.columns and 'Value' in df.columns:
            return {str(k).upper().strip(): float(v)
                    for k, v in zip(df['Metric'], df['Value'])}
        if len(df) == 1:
            return {k.upper().strip(): float(v) for k, v in df.iloc[0].items()}
    except Exception:
        pass
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# TABLEAU DE SYNTHÈSE DES JALONS
# ─────────────────────────────────────────────────────────────────────────────
def build_summary(df_hist: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    """Retourne un DataFrame avec les prédictions aux jalons clés."""
    last_val   = df_hist['DJIA'].iloc[-1]
    milestones = [
        ('1 semaine',  5),
        ('1 mois',    21),
        ('3 mois',    63),
        ('6 mois',   126),
        ('1 an',     252),
    ]
    rows = []
    for label, n in milestones:
        if n <= len(pred_df):
            row = pred_df.iloc[n - 1]
            val = row['Prediction']
            var = val - last_val
            pct = (var / last_val) * 100
            rows.append({
                'Horizon':        label,
                'Date':           row.name.strftime('%d/%m/%Y') if hasattr(row.name, 'strftime') else str(row.name),
                'Valeur prédite': f'{val:,.0f} pts',
                'Variation':      f"{'+' if var >= 0 else ''}{var:,.0f}",
                '% Var.':         f"{'+' if pct >= 0 else ''}{pct:.2f}%",
                '_positive':      var >= 0,
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# GRAPHIQUE PLOTLY 12 MOIS
# ─────────────────────────────────────────────────────────────────────────────
def build_chart(df_hist: pd.DataFrame, pred_df: pd.DataFrame) -> go.Figure:
    """Graphique interactif dark-theme DJIA + prédictions 12 mois."""
    cutoff    = df_hist.index[-1] - pd.DateOffset(months=6)
    hist      = df_hist[df_hist.index >= cutoff]
    last_date = df_hist.index[-1]
    last_val  = df_hist['DJIA'].iloc[-1]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hist.index, y=hist['DJIA'],
        mode='lines', name='Historique DJIA',
        line=dict(color='#7a8099', width=1.8),
        hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:,.0f} pts</b><extra>Historique</extra>',
    ))

    fig.add_trace(go.Scatter(
        x=[last_date, pred_df.index[0]],
        y=[last_val,  pred_df['Prediction'].iloc[0]],
        mode='lines',
        line=dict(color='#f0a833', width=1, dash='dot'),
        showlegend=False, hoverinfo='skip',
    ))

    upper = pred_df['Prediction'] * 1.03
    lower = pred_df['Prediction'] * 0.97
    fig.add_trace(go.Scatter(
        x=list(pred_df.index) + list(pred_df.index[::-1]),
        y=list(upper) + list(lower[::-1]),
        fill='toself', fillcolor='rgba(240, 168, 51, 0.07)',
        line=dict(color='rgba(0,0,0,0)'),
        name='Intervalle ±3 %', hoverinfo='skip',
    ))

    fig.add_trace(go.Scatter(
        x=pred_df.index, y=pred_df['Prediction'],
        mode='lines', name='Prédiction LSTM',
        line=dict(color='#f0a833', width=2.2),
        hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:,.0f} pts</b><extra>Prédiction</extra>',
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
        marker=dict(color='#00d4aa', size=9, symbol='diamond',
                    line=dict(color='#080c18', width=1.5)),
        text=mt, textposition='top center',
        textfont=dict(family='DM Mono, monospace', size=10, color='#00d4aa'),
        hovertemplate='<b>%{text}</b><br>%{x|%d/%m/%Y}<br>%{y:,.0f} pts<extra></extra>',
    ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13, 18, 36, 0.6)',
        font=dict(family='DM Mono, monospace', color='#7a8099', size=11),
        title=dict(text='<b>DJIA</b> — Prédiction LSTM · 12 mois',
                   font=dict(family='Syne, sans-serif', size=15, color='#e8eaf0'), x=0.02),
        legend=dict(bgcolor='rgba(8, 12, 24, 0.85)', bordercolor='#1a2038',
                    borderwidth=1, font=dict(family='DM Mono, monospace', size=10, color='#7a8099'),
                    x=0.01, y=0.99, xanchor='left', yanchor='top'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.03)', linecolor='#1a2038',
                   tickfont=dict(color='#3e4562', size=10), showgrid=True),
        yaxis=dict(gridcolor='rgba(255,255,255,0.03)', linecolor='#1a2038',
                   tickfont=dict(color='#3e4562', size=10), tickformat=',.0f', showgrid=True),
        hovermode='x unified', height=430,
        margin=dict(l=10, r=20, t=55, b=15),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# GRAPHIQUE FOCALISÉ J+1
# ─────────────────────────────────────────────────────────────────────────────
def build_next_day_chart(df_hist: pd.DataFrame,
                          next_date: pd.Timestamp,
                          next_val: float,
                          last_val: float,
                          variation: float,
                          pct: float) -> go.Figure:
    """Graphique des 45 derniers jours + point de prédiction J+1."""
    cutoff      = df_hist.index[-1] - pd.DateOffset(days=45)
    hist_recent = df_hist[df_hist.index >= cutoff]
    pt_color    = '#00d4aa' if variation >= 0 else '#ff4757'

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hist_recent.index, y=hist_recent['DJIA'],
        mode='lines', name='Historique (45 j)',
        line=dict(color='#7a8099', width=1.8),
        hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:,.0f} pts</b><extra>Historique</extra>',
    ))

    fig.add_trace(go.Scatter(
        x=[df_hist.index[-1], next_date],
        y=[last_val, next_val],
        mode='lines',
        line=dict(color=pt_color, width=1.5, dash='dot'),
        showlegend=False, hoverinfo='skip',
    ))

    fig.add_trace(go.Scatter(
        x=[next_date], y=[next_val],
        mode='markers+text', name='Prédiction J+1',
        marker=dict(color=pt_color, size=14, symbol='diamond',
                    line=dict(color='#080c18', width=2)),
        text=[f'{next_val:,.0f} pts'], textposition='top center',
        textfont=dict(family='DM Mono, monospace', size=12, color=pt_color),
        hovertemplate=(
            f'{next_date.strftime("%d/%m/%Y")}'
            f'<br><b>{next_val:,.0f} pts</b>'
            '<extra>Prédiction J+1</extra>'
        ),
    ))

    sign = '+' if variation >= 0 else ''
    fig.add_annotation(
        x=next_date, y=next_val,
        text=f'{sign}{pct:.2f}%',
        showarrow=False, yshift=42,
        font=dict(family='DM Mono, monospace', size=13, color=pt_color),
        bgcolor='rgba(8,12,24,0.90)', bordercolor=pt_color,
        borderwidth=1, borderpad=6,
    )

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(13, 18, 36, 0.6)',
        font=dict(family='DM Mono, monospace', color='#7a8099', size=11),
        title=dict(
            text=f'<b>DJIA</b> — Prédiction J+1 · {next_date.strftime("%d/%m/%Y")}',
            font=dict(family='Syne, sans-serif', size=15, color='#e8eaf0'), x=0.02,
        ),
        legend=dict(bgcolor='rgba(8, 12, 24, 0.85)', bordercolor='#1a2038',
                    borderwidth=1, font=dict(family='DM Mono, monospace', size=10, color='#7a8099'),
                    x=0.01, y=0.99, xanchor='left', yanchor='top'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.03)', linecolor='#1a2038',
                   tickfont=dict(color='#3e4562', size=10), showgrid=True),
        yaxis=dict(gridcolor='rgba(255,255,255,0.03)', linecolor='#1a2038',
                   tickfont=dict(color='#3e4562', size=10), tickformat=',.0f', showgrid=True),
        hovermode='x unified', height=380,
        margin=dict(l=10, r=20, t=55, b=15),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# RENDU HTML — MÉTRIQUES
# ─────────────────────────────────────────────────────────────────────────────
def render_metrics_html(metrics: dict) -> str:
    """Génère le HTML de la grille de métriques du modèle."""
    if not metrics:
        return ''
    items = [
        ('RMSE', 'RMSE', '{:.2f}', ' pts'),
        ('MAE',  'MAE',  '{:.2f}', ' pts'),
        ('MAPE', 'MAPE', '{:.2f}', ' %'),
        ('R2',   'R²',   '{:.4f}', ''),
        ('MSE',  'MSE',  '{:.0f}', ''),
    ]
    cards = ''
    for key, label, fmt, unit in items:
        val = metrics.get(key) or metrics.get(key + '_SCORE')
        if val is None:
            val = next((v for k, v in metrics.items() if k.startswith(key)), None)
        if val is not None:
            try:
                val_str = fmt.format(float(val)) + unit
            except (ValueError, TypeError):
                val_str = str(val)
            cards += f'''
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val_str}</div>
            </div>'''
    return f'<div class="metrics-grid">{cards}</div>' if cards else ''


# ─────────────────────────────────────────────────────────────────────────────
# RENDU HTML — TABLEAU DE SYNTHÈSE
# ─────────────────────────────────────────────────────────────────────────────
def render_summary_html(summary: pd.DataFrame) -> str:
    """Génère le HTML du tableau de prédictions aux jalons."""
    rows_html = ''
    for _, row in summary.iterrows():
        positive  = row.get('_positive', True)
        color     = '#00d4aa' if positive else '#ff4757'
        rows_html += f'''
        <tr>
            <td class="tbl-horizon">{row["Horizon"]}</td>
            <td class="tbl-date">{row["Date"]}</td>
            <td class="tbl-value">{row["Valeur prédite"]}</td>
            <td class="tbl-var" style="color:{color}">{row["Variation"]}</td>
            <td class="tbl-pct" style="color:{color};font-weight:600">{row["% Var."]}</td>
        </tr>'''
    return f'''
    <table class="pred-table">
        <thead>
            <tr>
                <th>Horizon</th><th>Date</th>
                <th>Valeur prédite</th><th>Variation</th><th>% Var.</th>
            </tr>
        </thead>
        <tbody>{rows_html}</tbody>
    </table>'''


# ─────────────────────────────────────────────────────────────────────────────
# PRÉDICTION JOUR SUIVANT (J+1)
# ─────────────────────────────────────────────────────────────────────────────
def predict_next_day() -> tuple:
    """
    Retourne la prédiction LSTM pour le prochain jour ouvrable.

    Si les CSV existent → lecture directe.
    Sinon → appel de load_or_train() pour régénérer.

    Retourne : (date_str, valeur, variation, pct, fig)
    """
    df_hist = load_djia_data()
    pred_df = load_predictions()

    if pred_df is None:
        _, _, _, future_df_2024, _ = load_or_train()
        pred_df = future_df_2024.set_index('Date').rename(
            columns={'Predicted_DJIA': 'Prediction'}
        )

    today  = pd.Timestamp.today().normalize()
    future = pred_df[pred_df.index > today]
    if len(future) == 0:
        future = pred_df

    next_row  = future.iloc[0]
    next_date = next_row.name
    next_val  = float(next_row['Prediction'])
    last_val  = float(df_hist['DJIA'].iloc[-1])
    variation = next_val - last_val
    pct       = (variation / last_val) * 100

    fig = build_next_day_chart(df_hist, next_date, next_val,
                                last_val, variation, pct)

    return next_date.strftime('%d/%m/%Y'), next_val, variation, pct, fig


# ─────────────────────────────────────────────────────────────────────────────
# POINT D'ENTRÉE PRINCIPAL (vue 12 mois)
# ─────────────────────────────────────────────────────────────────────────────
def run_prediction() -> tuple:
    """
    Appelé depuis dow.py pour la vue complète 12 mois.
    Retourne : (fig, metrics_dict, summary_df)
    """
    df_hist = load_djia_data()
    pred_df = load_predictions()

    if pred_df is None:
        pred_df = generate_fresh_predictions(df_hist)

    fig     = build_chart(df_hist, pred_df)
    metrics = load_metrics()
    summary = build_summary(df_hist, pred_df)

    return fig, metrics, summary
