import streamlit as st
import json
import os
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="TrendSensAI",
    page_icon="logo.jpeg",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load external CSS
def load_css():
    try:
        with open("app_style.css", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.error("File app_style.css not found")

load_css()

# ── DATA HELPERS ──────────────────────────────────────────────────────────────
FRED_API_KEY = os.environ.get("FRED_API_KEY", "")
HYBRID_PRED_CSV = 'predictions_hybrid_arima_transformer.csv'

@st.cache_data(ttl=3600)
def _load_djia_hist():
    from fredapi import Fred
    fred = Fred(api_key=FRED_API_KEY)
    s = fred.get_series('DJIA', observation_start='2015-01-01')
    df = s.to_frame(name='DJIA')
    df.index = pd.to_datetime(df.index)
    return df.dropna()

@st.cache_data(ttl=3600)
def _load_hybrid_predictions():
    return pd.read_csv(HYBRID_PRED_CSV, index_col=0, parse_dates=True)

# ── FRESHNESS BADGE ──────────────────────────────────────────────────────────
REFRESH_STATUS_FILE = 'refresh_status.json'
SENTIMENT_JSON_PATH = os.path.join('data', 'reddit_sentiment', 'reddit_sentiment_latest.json')

def _freshness_age_hours(path):
    try:
        return (time.time() - os.path.getmtime(path)) / 3600.0
    except OSError:
        return None

def _freshness_label(age_h):
    if age_h is None:
        return 'absent', '#ff4757'
    if age_h < 24:
        return f'a jour ({age_h:.0f}h)', '#00d4aa'
    if age_h < 48:
        return f'{age_h/24:.0f}j', '#f0a833'
    return f'{age_h/24:.0f}j (obsolete)', '#ff4757'

def _render_freshness_badge():
    pred_age = _freshness_age_hours(HYBRID_PRED_CSV)
    sent_age = _freshness_age_hours(SENTIMENT_JSON_PATH)
    pred_txt, pred_col = _freshness_label(pred_age)
    sent_txt, sent_col = _freshness_label(sent_age)
    status_note = ''
    if os.path.exists(REFRESH_STATUS_FILE):
        try:
            with open(REFRESH_STATUS_FILE, 'r', encoding='utf-8') as f:
                st_data = json.load(f)
            p = st_data.get('predictions', {}).get('status', '')
            s = st_data.get('sentiment', {}).get('status', '')
            if p == 'running' or s == 'running':
                status_note = ' &nbsp;·&nbsp; <span style="color:#f0a833">refresh en cours</span>'
            elif p == 'error' or s == 'error':
                status_note = ' &nbsp;·&nbsp; <span style="color:#ff4757">dernier refresh en erreur</span>'
        except (OSError, json.JSONDecodeError):
            pass
    st.markdown(
        f'''<div style="text-align:right; padding:4px 16px; font-size:11px;
             font-family:monospace; opacity:0.75;">
             Modele : <span style="color:{pred_col}">{pred_txt}</span>
             &nbsp;·&nbsp;
             Sentiment : <span style="color:{sent_col}">{sent_txt}</span>{status_note}
        </div>''',
        unsafe_allow_html=True,
    )

def _theme(light=False):
    """Palette v2 — cyan dominant + purple ARIMA + gold accent."""
    if light:
        return dict(
            paper_bg='rgba(0,0,0,0)', plot_bg='rgba(245,247,252,0.7)',
            grid='rgba(0,0,0,0.06)', line_border='#d4d7e0',
            tick='#9aa5c0', text_primary='#0c1020', text_secondary='#485068',
            text_muted='#9aa5c0', hist_line='#8a8faa',
            cyan='#0080ff', purple='#5a4bd4',
            teal='#008f76', red='#d63250', gold='#c4891a',
            gold_fill='rgba(196,137,26,0.08)',
            cyan_fill='rgba(0,128,255,0.06)',
            legend_bg='rgba(255,255,255,0.88)',
            annotation_bg='rgba(255,255,255,0.92)', marker_border='#ffffff',
            blue='#5a4bd4',
        )
    return dict(
        paper_bg='rgba(0,0,0,0)', plot_bg='rgba(8,13,26,0.45)',
        grid='rgba(255,255,255,0.03)', line_border='rgba(255,255,255,0.055)',
        tick='#263040', text_primary='#dde8f5', text_secondary='#5a6e8f',
        text_muted='#263040', hist_line='#5a6e8f',
        cyan='#00e5ff', purple='#836fff',
        teal='#00c9a7', red='#ff4d6a', gold='#f0a833',
        gold_fill='rgba(240,168,51,0.07)',
        cyan_fill='rgba(0,229,255,0.08)',
        legend_bg='rgba(2,5,9,0.88)',
        annotation_bg='rgba(2,5,9,0.92)', marker_border='#020509',
        blue='#836fff',
    )

# Session state init
if 'messages' not in st.session_state:
    st.session_state.messages = []

# ── THEME ──────────────────────────────────────────────────────────────────
if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'

def _toggle_theme():
    st.session_state.theme = 'light' if st.session_state.theme == 'dark' else 'dark'

is_light = st.session_state.theme == 'light'
theme_icon = '\u2600\uFE0F' if not is_light else '\u263E'

# Inject light-theme CSS overrides when active (v2 tokens)
if is_light:
    st.markdown('''<style>
    .stApp {
        --bg-primary: #f0f3fa !important;
        --bg-secondary: #e8ecf5 !important;
        --bg-card: #ffffff !important;
        --bg-s2: #f5f7fc !important;
        --bg-s3: #eceef8 !important;
        --accent-cyan: #0080ff !important;
        --accent-cyan-dim: rgba(0, 128, 255, 0.08) !important;
        --accent-cyan-soft: rgba(0, 128, 255, 0.04) !important;
        --accent-purple: #5a4bd4 !important;
        --accent-purple-dim: rgba(90, 75, 212, 0.10) !important;
        --accent-gold: #c4891a !important;
        --accent-gold-dim: rgba(196, 137, 26, 0.10) !important;
        --accent-teal: #008f76 !important;
        --accent-teal-dim: rgba(0, 143, 118, 0.10) !important;
        --accent-red: #d63250 !important;
        --accent-red-dim: rgba(214, 50, 80, 0.10) !important;
        --text-primary: #0c1020 !important;
        --text-secondary: #485068 !important;
        --text-muted: #9aa5c0 !important;
        --border-subtle: rgba(0, 0, 0, 0.07) !important;
        --border-strong: rgba(0, 0, 0, 0.13) !important;
        --grid-line: rgba(0, 0, 0, 0.025) !important;
        --plot-bg: rgba(245,247,252,0.7) !important;
        --plot-grid: rgba(0,0,0,0.06) !important;
        --plot-tick: #9aa5c0 !important;
        --card-inline-bg: rgba(255,255,255,0.85) !important;
        --annotation-bg: rgba(255,255,255,0.92) !important;
        --glass-bg: rgba(255,255,255,0.88) !important;
        --glass-border: rgba(0,0,0,0.07) !important;
        --ticker-bg: rgba(240, 243, 250, 0.92) !important;
        --header-bg: rgba(240, 243, 250, 0.92) !important;
        --sidebar-bg: #f0f3fa !important;
    }
    </style>''', unsafe_allow_html=True)

# ── LANDING PAGE GATE ───────────────────────────────────────────────────────
# Première page vue avant le dashboard. Reproduit la LandingPage du mockup
# `TrendSenseAI Dashboard v2.html` (logo animé, titre Trend/Sens/AI, CTA,
# stats row, ticker bas). Affichée tant que `landing_done == False` ;
# le bouton CTA bascule le flag et `st.rerun()` recharge le dashboard.
if 'landing_done' not in st.session_state:
    st.session_state.landing_done = False

def _enter_dashboard():
    st.session_state.landing_done = True

if not st.session_state.landing_done:
    # Précharge des stats (mêmes valeurs que la KPI grid du dashboard)
    @st.cache_data(ttl=3600)
    def _land_stats():
        out = {'cours': '—', 'pred_pct': '—', 'precision': '—'}
        try:
            df = _load_djia_hist()
            out['cours'] = f"{float(df['DJIA'].iloc[-1]):,.0f}".replace(',', ' ')
        except Exception:
            pass
        try:
            df = _load_djia_hist()
            last = float(df['DJIA'].iloc[-1])
            pred_df = _load_hybrid_predictions()
            future = pred_df[pred_df.index > pd.Timestamp.today().normalize()]
            if len(future) == 0:
                future = pred_df.tail(1)
            v = float(future.iloc[0]['Prediction_Hybride'])
            out['pred_pct'] = f"{(v - last) / last * 100:+.2f}%"
        except Exception:
            pass
        try:
            m = pd.read_csv('model_metrics_hybrid.csv')
            mape = float(m[m['Metric'] == 'MAPE']['Value'].iloc[0])
            out['precision'] = f"{max(0.0, 100.0 - mape):.0f}%"
        except Exception:
            pass
        return out

    _ls = _land_stats()

    st.markdown('''<style>
    /* Hide Streamlit chrome during landing */
    header[data-testid="stHeader"], footer { display: none !important; }
    .block-container {
        padding: 0 !important; max-width: 100% !important;
        margin: 0 !important;
    }
    [data-testid="stMain"] > div:first-child { padding: 0 !important; }
    [data-testid="stToolbar"] { display: none !important; }

    /* Landing container */
    .land-page {
        position: fixed; inset: 0;
        display: flex; flex-direction: column;
        align-items: center; justify-content: center;
        background: var(--bg-primary, #020509);
        overflow: hidden; z-index: 9990;
    }
    .land-orb {
        position: absolute; border-radius: 50%; pointer-events: none;
        animation: orbFloatLand 10s ease-in-out infinite;
    }
    .land-orb-1 {
        width: 700px; height: 700px;
        background: radial-gradient(circle, rgba(0,229,255,.05), transparent 65%);
        top: -150px; right: -150px;
    }
    .land-orb-2 {
        width: 500px; height: 500px;
        background: radial-gradient(circle, rgba(131,111,255,.06), transparent 65%);
        bottom: -100px; left: -80px;
        animation: orbFloatLand2 13s ease-in-out infinite;
    }
    .land-orb-3 {
        width: 300px; height: 300px;
        background: radial-gradient(circle, rgba(240,168,51,.04), transparent 65%);
        top: 35%; left: 42%;
    }
    .land-scan {
        position: absolute; top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, transparent 0%,
            rgba(0,229,255,.12) 40%, rgba(0,229,255,.25) 50%,
            rgba(0,229,255,.12) 60%, transparent 100%);
        animation: scanlineLand 6s linear infinite;
        pointer-events: none;
    }
    .land-content {
        position: relative; z-index: 2;
        display: flex; flex-direction: column; align-items: center;
        text-align: center; padding: 0 24px; max-width: 680px;
    }
    .land-logo-wrap {
        margin-bottom: 32px;
        animation: scaleInLand .8s cubic-bezier(.4,0,.2,1) both;
    }
    .land-eyebrow {
        font-family: 'DM Mono', monospace;
        font-size: 10px; letter-spacing: .22em;
        color: var(--text-secondary, #5a6e8f);
        text-transform: uppercase; margin-bottom: 14px;
        animation: fadeUpLand .7s ease .15s both;
    }
    .land-title {
        font-family: 'Syne', sans-serif; font-weight: 800;
        font-size: 62px; line-height: .95; letter-spacing: -.025em;
        margin: 0 0 20px 0;
        animation: fadeUpLand .7s ease .25s both;
    }
    .land-title .lt-trend { color: var(--text-primary, #dde8f5); }
    .land-title .lt-sens {
        background: linear-gradient(90deg, var(--accent-cyan, #00e5ff), var(--accent-purple, #836fff));
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .land-title .lt-ai {
        color: var(--accent-gold, #f0a833);
        text-shadow: 0 0 30px rgba(240,168,51,.3);
    }
    .land-desc {
        font-family: 'Inter', sans-serif;
        font-size: 15px; color: var(--text-secondary, #5a6e8f);
        line-height: 1.68; margin: 0 auto 40px auto; max-width: 420px;
        animation: fadeUpLand .7s ease .35s both;
    }
    .land-stats {
        display: flex; gap: 48px;
        margin-top: 40px; padding-top: 32px;
        border-top: 1px solid var(--border-subtle, rgba(255,255,255,.055));
        animation: fadeUpLand .7s ease .55s both;
    }
    .land-stat-v {
        font-family: 'Syne', sans-serif; font-weight: 700;
        font-size: 24px; color: var(--accent-cyan, #00e5ff);
        margin-bottom: 4px; letter-spacing: -.01em;
    }
    .land-stat-l {
        font-family: 'DM Mono', monospace;
        font-size: 9px; letter-spacing: .12em;
        color: var(--text-secondary, #5a6e8f);
        text-transform: uppercase;
    }
    .land-ticker {
        position: absolute; bottom: 0; left: 0; right: 0; height: 30px;
        background: rgba(8,13,26,.85); backdrop-filter: blur(8px);
        border-top: 1px solid var(--border-subtle, rgba(255,255,255,.055));
        overflow: hidden; display: flex; align-items: center;
    }
    .land-ticker-track {
        display: flex; animation: tickerLand 32s linear infinite; white-space: nowrap;
    }
    .land-ti {
        font-family: 'DM Mono', monospace;
        font-size: 9px; padding: 0 22px;
        display: flex; align-items: center; gap: 6px; letter-spacing: .06em;
    }
    .land-ti.up { color: var(--accent-teal, #00c9a7); }
    .land-ti.dn { color: var(--accent-red, #ff4d6a); }
    .land-ti-l { color: var(--text-secondary, #5a6e8f); margin-right: 3px; }
    .land-ti-v { color: var(--text-primary, #dde8f5); }
    .land-ti-sep { color: var(--text-muted, #263040); margin: 0 10px; }

    /* CTA button (Streamlit) styled as gradient */
    .st-key-land_cta_row {
        position: fixed !important;
        top: calc(50% + 80px) !important;
        left: 50% !important;
        transform: translateX(-50%) !important;
        z-index: 9995 !important;
        animation: fadeUpLand .7s ease .45s both;
        width: auto !important; background: transparent !important;
    }
    .st-key-land_cta_row [data-testid="stHorizontalBlock"] { gap: 0 !important; }
    .st-key-land_cta_row [data-testid="stColumn"] {
        flex: 0 0 auto !important; width: auto !important; padding: 0 !important;
    }
    .st-key-land_cta_row button {
        padding: 15px 36px !important;
        border-radius: 9px !important;
        background: linear-gradient(135deg, #00e5ff, #836fff) !important;
        border: none !important;
        color: #020509 !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 700 !important;
        font-size: 14px !important;
        letter-spacing: .03em !important;
        cursor: pointer !important;
        transition: transform .2s, box-shadow .2s !important;
        position: relative !important;
        text-transform: none !important;
    }
    .st-key-land_cta_row button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 0 30px rgba(0,229,255,.4),
                    0 0 80px rgba(131,111,255,.2),
                    0 20px 40px rgba(0,0,0,.3) !important;
    }
    .st-key-land_cta_row button:active { transform: translateY(-1px) !important; }

    /* Keyframes */
    @keyframes scaleInLand {
        from { opacity: 0; transform: scale(.92); }
        to   { opacity: 1; transform: scale(1); }
    }
    @keyframes fadeUpLand {
        from { opacity: 0; transform: translateY(20px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes scanlineLand {
        0%   { transform: translateY(-100%); }
        100% { transform: translateY(100vh); }
    }
    @keyframes orbFloatLand {
        0%, 100% { transform: translate(0, 0) scale(1); }
        50%      { transform: translate(20px, -15px) scale(1.04); }
    }
    @keyframes orbFloatLand2 {
        0%, 100% { transform: translate(0, 0); }
        50%      { transform: translate(-15px, 20px) scale(1.06); }
    }
    @keyframes tickerLand {
        from { transform: translateX(0); }
        to   { transform: translateX(-50%); }
    }
    @keyframes logoSpinLand {
        0%   { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }

    @media (max-width: 768px) {
        .land-title { font-size: 38px; }
        .land-stats { gap: 24px; flex-wrap: wrap; justify-content: center; }
    }
    @media (max-width: 480px) {
        .land-title { font-size: 28px; }
        .land-stats { display: none; }
        .land-ticker { display: none; }
    }
    </style>''', unsafe_allow_html=True)

    _ticker_html = ''.join([
        f'<span class="land-ti {cls}">'
        f'<span class="land-ti-l">{lab}</span>'
        f'<span class="land-ti-v">{val}</span>'
        f'<span>{chg}</span>'
        f'<span class="land-ti-sep">│</span></span>'
        for (lab, val, chg, cls) in [
            ('DOW', '39,412', '+0.42%', 'up'),
            ('NASDAQ', '17,805', '-0.18%', 'dn'),
            ('S&P 500', '5,304', '+0.31%', 'up'),
            ('VIX', '18.74', '-0.82%', 'dn'),
            ('GOLD', '2,341.20', '+0.44%', 'up'),
            ('OIL', '82.45', '-0.19%', 'dn'),
            ('BTC', '64,210', '+1.2%', 'up'),
        ] * 2
    ])

    st.markdown(f'''
    <div class="land-page">
        <div class="land-scan"></div>
        <div class="land-orb land-orb-1"></div>
        <div class="land-orb land-orb-2"></div>
        <div class="land-orb land-orb-3"></div>

        <div class="land-content">
            <div class="land-logo-wrap">
                <svg width="90" height="90" viewBox="0 0 80 80" fill="none">
                    <defs>
                        <linearGradient id="ll1" x1="0" y1="0" x2="1" y2="1">
                            <stop offset="0%" stop-color="#00e5ff"/>
                            <stop offset="100%" stop-color="#836fff"/>
                        </linearGradient>
                        <linearGradient id="ll2" x1="0" y1="0" x2="1" y2="0">
                            <stop offset="0%" stop-color="#00e5ff" stop-opacity=".8"/>
                            <stop offset="100%" stop-color="#f0a833"/>
                        </linearGradient>
                        <filter id="lglow">
                            <feGaussianBlur stdDeviation="2.5" result="b"/>
                            <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
                        </filter>
                    </defs>
                    <path style="animation:logoSpinLand 24s linear infinite;transform-origin:40px 40px;"
                          d="M40 5 L72 23 L72 57 L40 75 L8 57 L8 23 Z"
                          stroke="url(#ll1)" stroke-width="1.2" fill="rgba(0,229,255,.04)"/>
                    <path style="animation:logoSpinLand 24s linear infinite reverse;transform-origin:40px 40px;"
                          d="M40 12 L67 27 L67 53 L40 68 L13 53 L13 27 Z"
                          stroke="rgba(131,111,255,.25)" stroke-width=".7" fill="none"/>
                    <polyline filter="url(#lglow)"
                              points="18,50 28,50 33,33 40,55 47,25 55,43 63,43"
                              stroke="url(#ll2)" stroke-width="2.8"
                              stroke-linecap="round" stroke-linejoin="round" fill="none"/>
                    <circle cx="63" cy="43" r="4" fill="#f0a833" filter="url(#lglow)"/>
                    <line x1="63" y1="43" x2="73" y2="34"
                          stroke="#f0a833" stroke-width="1.5" stroke-dasharray="2,2" opacity=".5"/>
                </svg>
            </div>
            <div class="land-eyebrow">Predictive Market Intelligence</div>
            <h1 class="land-title">
                <span class="lt-trend">Trend</span><span class="lt-sens">Sens</span><span class="lt-ai">AI</span>
            </h1>
            <p class="land-desc">
                Prédictions de marché par modèle hybride ARIMA + Transformer —
                Sentiment Reddit agrégé — Analyse Claude en temps réel.
            </p>
            <div class="land-stats">
                <div>
                    <div class="land-stat-v">{_ls['cours']}</div>
                    <div class="land-stat-l">Cours actuel</div>
                </div>
                <div>
                    <div class="land-stat-v">{_ls['pred_pct']}</div>
                    <div class="land-stat-l">Prédit demain</div>
                </div>
                <div>
                    <div class="land-stat-v">{_ls['precision']}</div>
                    <div class="land-stat-l">Précision modèle</div>
                </div>
                <div>
                    <div class="land-stat-v">J+1 → 1A</div>
                    <div class="land-stat-l">Horizon</div>
                </div>
            </div>
        </div>

        <div class="land-ticker">
            <div class="land-ticker-track">{_ticker_html}</div>
        </div>
    </div>
    ''', unsafe_allow_html=True)

    with st.container(key='land_cta_row'):
        _lc1, _lc2 = st.columns([20, 1])
        with _lc2:
            st.button("Accéder à l'analyse  →", key='land_cta', on_click=_enter_dashboard)

    st.stop()

# ── TICKER BAR ──────────────────────────────────────────────────────────────
st.markdown('''
<div class="ticker-bar">
    <div class="ticker-content">
        <span class="ticker-item up">DOW JONES &nbsp;+0.42%&nbsp;▲</span>
        <span class="ticker-sep">│</span>
        <span class="ticker-item down">NASDAQ &nbsp;−0.18%&nbsp;▼</span>
        <span class="ticker-sep">│</span>
        <span class="ticker-item up">S&amp;P 500 &nbsp;+0.31%&nbsp;▲</span>
        <span class="ticker-sep">│</span>
        <span class="ticker-item up">DJIA &nbsp;39,412</span>
        <span class="ticker-sep">│</span>
        <span class="ticker-item down">VIX &nbsp;18.74&nbsp;▼</span>
        <span class="ticker-sep">│</span>
        <span class="ticker-item up">DOW JONES &nbsp;+0.42%&nbsp;▲</span>
        <span class="ticker-sep">│</span>
        <span class="ticker-item down">NASDAQ &nbsp;−0.18%&nbsp;▼</span>
        <span class="ticker-sep">│</span>
        <span class="ticker-item up">S&amp;P 500 &nbsp;+0.31%&nbsp;▲</span>
        <span class="ticker-sep">│</span>
        <span class="ticker-item up">DJIA &nbsp;39,412</span>
        <span class="ticker-sep">│</span>
        <span class="ticker-item down">VIX &nbsp;18.74&nbsp;▼</span>
    </div>
</div>
''', unsafe_allow_html=True)

# ── BOOT KPI DATA (always-on, cache 1h) ─────────────────────────────────────
@st.cache_data(ttl=3600)
def _load_kpi_data():
    """Précharge les valeurs des 4 KPI cards de la topbar."""
    out = {}
    try:
        df = _load_djia_hist()
        last = float(df['DJIA'].iloc[-1])
        prev = float(df['DJIA'].iloc[-2])
        out['last_value'] = last
        out['change'] = last - prev
        out['change_pct'] = (last - prev) / prev * 100 if prev else 0
    except Exception:
        pass
    try:
        pred_df = _load_hybrid_predictions()
        last = out.get('last_value')
        if last:
            future = pred_df[pred_df.index > pd.Timestamp.today().normalize()]
            if len(future) == 0:
                future = pred_df.tail(1)
            v = float(future.iloc[0]['Prediction_Hybride'])
            out['pred_value'] = v
            out['pred_pct'] = (v - last) / last * 100
    except Exception:
        pass
    try:
        with open(SENTIMENT_JSON_PATH, 'r', encoding='utf-8') as f:
            sj = json.load(f)
        d = sj.get('sentiment', {}).get('direction', 'NEUTRE')
        out['sentiment_dir'] = {'HAUSSIER': 'BULLISH', 'BAISSIER': 'BEARISH',
                                'NEUTRE': 'NEUTRAL'}.get(d, 'NEUTRAL')
        out['sentiment_score'] = sj.get('sentiment', {}).get('calibrated_score', 0)
        out['sentiment_posts'] = sj.get('meta', {}).get('n_posts', 0)
    except Exception:
        pass
    try:
        m = pd.read_csv('model_metrics_hybrid.csv')
        mape = float(m[m['Metric'] == 'MAPE']['Value'].iloc[0])
        out['precision'] = max(0.0, 100.0 - mape)
    except Exception:
        pass
    return out

_kpi = _load_kpi_data()

# ── V2 TOPBAR ───────────────────────────────────────────────────────────────
def _dot_class(age):
    if age is None:  return 'dot-red'
    if age < 24:     return 'dot-teal'
    if age < 48:     return 'dot-gold'
    return 'dot-red'
def _dot_text(age, label):
    if age is None: return f'{label} · OFF'
    if age < 1:     return f'{label} · {age*60:.0f}MIN'
    if age < 24:    return f'{label} · {age:.0f}H'
    return f'{label} · {age/24:.0f}J'

_pred_age = _freshness_age_hours(HYBRID_PRED_CSV)
_sent_age = _freshness_age_hours(SENTIMENT_JSON_PATH)

st.markdown(f'''
<div class="v2-topbar">
    <div class="v2-tb-brand">◆ TrendSensAI</div>
    <div class="v2-tb-title">Dashboard · DJIA</div>
    <div class="v2-tb-sep"></div>
    <div class="v2-tb-fresh">
        <span class="v2-tb-dot {_dot_class(_pred_age)}"></span>{_dot_text(_pred_age, 'MODÈLE')}
        <span style="margin:0 6px;color:var(--text-muted);">·</span>
        <span class="v2-tb-dot {_dot_class(_sent_age)}"></span>{_dot_text(_sent_age, 'SENTIMENT')}
    </div>
</div>
''', unsafe_allow_html=True)

# Theme toggle — bouton 32×32 ancré dans le coin haut-droit du topbar
# via position:absolute, calé sur .block-container (rendue position:relative).
# Plus stable qu'un margin-top négatif : ne dépend ni de l'ordre des éléments
# ni d'un sélecteur :first-of-type fragile.
st.markdown('''<style>
.block-container { position: relative !important; }
.st-key-theme_toggle_row {
    position: absolute !important;
    top: 42px !important;          /* 30px ticker + ~12px = milieu du topbar 56px */
    right: clamp(0.6rem, 1.6vw, 1.6rem) !important;
    z-index: 50 !important;
    margin: 0 !important; padding: 0 !important;
    width: auto !important; background: transparent !important;
}
.st-key-theme_toggle_row [data-testid="stHorizontalBlock"] {
    margin: 0 !important; gap: 0 !important;
}
.st-key-theme_toggle_row [data-testid="stColumn"] {
    flex: 0 0 auto !important; width: auto !important; padding: 0 !important;
}
.st-key-theme_toggle_row [data-testid="stColumn"]:first-child { display: none !important; }
.st-key-theme_toggle_row button {
    width: 32px !important; height: 32px !important; min-height: 0 !important;
    padding: 0 !important; border-radius: 6px !important;
    border: 1px solid var(--border-subtle) !important;
    background: var(--bg-s2) !important;
    color: var(--text-secondary) !important;
    font-size: 0.95rem !important; letter-spacing: 0 !important;
    text-transform: none !important; line-height: 1 !important;
    display: flex !important; align-items: center !important; justify-content: center !important;
    transition: all 0.2s ease !important;
    margin: 0 !important;
}
.st-key-theme_toggle_row button:hover {
    border-color: rgba(0, 229, 255, 0.4) !important;
    color: var(--accent-cyan) !important;
    box-shadow: 0 0 12px rgba(0, 229, 255, 0.15) !important;
    transform: translateY(-1px) !important;
}
</style>''', unsafe_allow_html=True)
with st.container(key='theme_toggle_row'):
    _tcol1, _tcol2 = st.columns([20, 1])
    with _tcol2:
        st.button(theme_icon, key='theme_toggle', on_click=_toggle_theme)

# ── KPI GRID — 4 cartes always-on ───────────────────────────────────────────
def _fmt_num(v, fmt='{:,.0f}'):
    return fmt.format(v) if v is not None else '—'

_lv = _kpi.get('last_value')
_chg = _kpi.get('change') or 0.0
_chg_pct = _kpi.get('change_pct') or 0.0
_pv = _kpi.get('pred_value')
_pp = _kpi.get('pred_pct') or 0.0
_sd = _kpi.get('sentiment_dir', 'NEUTRAL')
_ss = _kpi.get('sentiment_score') or 0.0
_sp = _kpi.get('sentiment_posts', 0)
_pr = _kpi.get('precision')

_chg_cls = 'pos' if _chg_pct >= 0 else 'neg'
_chg_arrow = '▲' if _chg_pct >= 0 else '▼'
_pp_cls = 'pos' if _pp >= 0 else 'neg'
_pp_arrow = '▲' if _pp >= 0 else '▼'
_sent_color = ('var(--accent-teal)' if _sd == 'BULLISH'
               else 'var(--accent-red)' if _sd == 'BEARISH'
               else 'var(--accent-gold)')

st.markdown(f'''
<div class="v2-kpi-grid">
    <div class="v2-kpi v2-e0 bt-c glow-c">
        <div class="v2-kpi-l">Cours actuel · DJIA</div>
        <div class="v2-kpi-v">{_fmt_num(_lv)}</div>
        <div class="v2-kpi-s {_chg_cls}">{_chg_arrow} {_chg:+,.0f} ({_chg_pct:+.2f}%)</div>
    </div>
    <div class="v2-kpi v2-e1 bt-g glow-g">
        <div class="v2-kpi-l">Prédiction J+1</div>
        <div class="v2-kpi-v">{_fmt_num(_pv)}</div>
        <div class="v2-kpi-s {_pp_cls}">{_pp_arrow} {_pp:+.2f}% · Hybride</div>
    </div>
    <div class="v2-kpi v2-e2 bt-p glow-p">
        <div class="v2-kpi-l">Sentiment Reddit</div>
        <div class="v2-kpi-v" style="font-size:1.15rem;color:{_sent_color};">{_sd}</div>
        <div class="v2-kpi-s neu">{_ss:+.2f} · {_sp} posts</div>
    </div>
    <div class="v2-kpi v2-e3 bt-t glow-c">
        <div class="v2-kpi-l">Précision modèle</div>
        <div class="v2-kpi-v">{_fmt_num(_pr, '{:.1f}%')}</div>
        <div class="v2-kpi-s neu">100 − MAPE · ARIMA+TR</div>
    </div>
</div>
''', unsafe_allow_html=True)

# ── HIDDEN HERO (kept for fallback / SEO) ───────────────────────────────────
# Le hero v1 est masqué par CSS (.hero-section { display:none }) mais conservé
# dans le DOM pour la compatibilité descendante. Suppression possible plus tard.

# ── QUERY BAR — input + button (v2 layout, full-width) ──────────────────────
_qb_in, _qb_btn = st.columns([4, 1])
with _qb_in:
    user_input = st.text_input(
        "",
        placeholder="Posez votre question sur le Dow Jones…",
        label_visibility="collapsed",
        key="user_input"
    )
with _qb_btn:
    submit = st.button("⟶  ANALYZE", use_container_width=True)

# ── DETECTION KEYWORDS ───────────────────────────────────────────────────────
_DJIA_KEYWORDS = [
    'dow jones', 'djia', 'dow', 'wall street', 'index',
    'prediction', 'forecast', 'trend', 'evolution',
    'stock', 'market', 'performance', 'bull', 'bear',
    'growth', 'analysis', 'investment', 'jones',
    'predict', 'average', 'industrial',
]

# ── PROCESSING ────────────────────────────────────────────────────────────────
if submit:
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        st.markdown('<div class="response-card">', unsafe_allow_html=True)

        # Input header
        st.markdown('''
        <div class="card-section-label">
            <span class="card-tag input-tag">INPUT</span>
            <span>Your query</span>
        </div>
        ''', unsafe_allow_html=True)

        st.markdown(f'''
        <div class="user-question">
            <span class="prompt-symbol">›</span>
            <span class="question-text">{user_input}</span>
        </div>
        ''', unsafe_allow_html=True)

        # Spinner
        with st.spinner("Analyzing Dow Jones data..."):
            time.sleep(1.5)

        # Output header
        st.markdown('''
        <div class="card-section-label" style="margin-top:1.8rem;">
            <span class="card-tag output-tag">OUTPUT</span>
            <span>AI Prediction</span>
        </div>
        ''', unsafe_allow_html=True)

        # ── Detection & model call ───────────────────────────────────────
        query_lower = user_input.lower()
        is_djia = any(kw in query_lower for kw in _DJIA_KEYWORDS)

        if is_djia:
            try:
                # ── Load all data before columns ──────────────────────────
                df_hist = _load_djia_hist()
                pred_df = _load_hybrid_predictions()
                t = _theme(is_light)

                last_val = float(df_hist['DJIA'].iloc[-1])
                last_date = df_hist.index[-1]
                today = pd.Timestamp.today().normalize()

                # Next day prediction
                future = pred_df[pred_df.index > today]
                if len(future) == 0:
                    future = pred_df.tail(1)
                row = future.iloc[0]
                next_date = row.name
                val = float(row['Prediction_Hybride'])
                variation = val - last_val
                pct = (variation / last_val) * 100
                date_str = next_date.strftime('%d/%m/%Y')

                sign      = '+' if variation >= 0 else ''
                val_color = t['teal'] if variation >= 0 else t['red']
                arrow     = '▲' if variation >= 0 else '▼'

                # Load sentiment
                sentiment_data = None
                _sentiment_path = os.path.join('data', 'reddit_sentiment', 'reddit_sentiment_latest.json')
                try:
                    with open(_sentiment_path, 'r', encoding='utf-8') as _sf:
                        sentiment_data = json.load(_sf)
                except Exception:
                    pass

                # Build market_data for Claude
                _milestones = {}
                for _label, _n in [('1 semaine', 5), ('1 mois', 21),
                                   ('3 mois', 63), ('6 mois', 126), ('1 an', 252)]:
                    if _n <= len(pred_df):
                        _mv = float(pred_df.iloc[_n - 1]['Prediction_Hybride'])
                        _milestones[_label] = {
                            'value': _mv,
                            'pct': ((_mv - last_val) / last_val) * 100,
                        }
                market_data = {
                    'last_value': last_val,
                    'last_date': last_date.strftime('%d/%m/%Y'),
                    'next_day_value': val,
                    'next_day_date': date_str,
                    'next_day_pct': pct,
                    'milestones': _milestones,
                }
                if sentiment_data:
                    _s_data = sentiment_data.get('sentiment', {})
                    market_data['sentiment'] = {
                        'direction': _s_data.get('direction', 'NEUTRE'),
                        'calibrated_score': _s_data.get('calibrated_score', 0),
                        'raw_score': _s_data.get('raw_score', 0),
                        'concordant_with_djia': _s_data.get('concordant_with_djia', False),
                        'n_posts': sentiment_data.get('meta', {}).get('n_posts', 0),
                        'by_subreddit': sentiment_data.get('by_subreddit', {}),
                        'top_companies': {
                            k: v['score'] for k, v in sentiment_data.get('by_category', {}).items()
                            if k not in ('DJIA', 'MARKET') and v.get('count', 0) >= 2
                        },
                    }

                # ══════════════════════════════════════════════════════════
                # V2 LAYOUT — Row 1 : Sentiment | Prediction | Advisor
                #             Row 2 : Companies (full-width)
                # ══════════════════════════════════════════════════════════
                col_sent, col_pred, col_adv = st.columns([1, 1.6, 1], gap="medium")

                # ═══════════════ ROW 1 LEFT — SENTIMENT (gauge + subs) ════
                with col_sent:
                    st.markdown('<div class="sentiment-marker"></div>', unsafe_allow_html=True)
                    st.markdown('''
                    <div class="card-section-label" style="margin-top:0.6rem;">
                        <span class="card-tag v2-ctag-g">SENTIMENT</span>
                        <span>Reddit Sentiment</span>
                    </div>
                    ''', unsafe_allow_html=True)

                    if sentiment_data:
                        _s = sentiment_data.get('sentiment', {})
                        _s_dir = _s.get('direction', 'NEUTRE')
                        _s_score = _s.get('calibrated_score', 0)
                        _s_conc = _s.get('concordant_with_djia', False)
                        _s_posts = sentiment_data.get('meta', {}).get('n_posts', 0)
                        _s_subs = sentiment_data.get('meta', {}).get('n_subreddits', 0)
                        _djia_5d = sentiment_data.get('djia_5d_return', 0)

                        if _s_dir == 'HAUSSIER':
                            _s_label = 'BULLISH'
                        elif _s_dir == 'BAISSIER':
                            _s_label = 'BEARISH'
                        else:
                            _s_label = 'NEUTRAL'
                        _conc_text = 'Concordant' if _s_conc else 'Divergent'

                        # Gauge — palette v2 (cyan/gold/red)
                        fig_gauge = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=_s_score,
                            number={'suffix': '', 'font': {'size': 24, 'color': t['text_primary']}},
                            title={'text': (
                                f"<b>{_s_label}</b><br>"
                                f"<span style='font-size:9px;color:{t['text_secondary']}'>"
                                f"{_s_posts} posts · {_s_subs} subs<br>"
                                f"{_conc_text} ({_djia_5d*100:+.2f}%/5d)</span>"
                            ), 'font': {'size': 13, 'color': t['text_primary']}},
                            gauge={
                                'axis': {'range': [-1, 1], 'tickvals': [-1, 0, 1],
                                         'tickfont': {'color': t['text_secondary'], 'size': 8}},
                                'bar': {'color': t['text_primary'], 'thickness': 0.25},
                                'bgcolor': t['plot_bg'], 'borderwidth': 0,
                                'steps': [
                                    {'range': [-1, -0.33], 'color': 'rgba(255,77,106,0.33)' if not is_light else 'rgba(214,50,80,0.33)'},
                                    {'range': [-0.33, 0.33], 'color': 'rgba(240,168,51,0.33)' if not is_light else 'rgba(196,137,26,0.33)'},
                                    {'range': [0.33, 1], 'color': 'rgba(0,201,167,0.33)' if not is_light else 'rgba(0,143,118,0.33)'},
                                ],
                                'threshold': {'line': {'color': t['text_primary'], 'width': 3}, 'thickness': 0.8, 'value': _s_score},
                            },
                        ))
                        fig_gauge.update_layout(
                            paper_bgcolor=t['paper_bg'], plot_bgcolor=t['paper_bg'],
                            height=210, margin=dict(l=10, r=10, t=60, b=0),
                            font={'family': 'DM Mono, monospace'},
                        )
                        st.plotly_chart(fig_gauge, use_container_width=True)

                        # Subreddit bars
                        _by_sub = sentiment_data.get('by_subreddit', {})
                        if _by_sub:
                            _sorted_sub = sorted(_by_sub.items(), key=lambda x: x[1])
                            _sub_names = [f"r/{s[0]}" for s in _sorted_sub]
                            _sub_scores = [s[1] for s in _sorted_sub]
                            _sub_colors = [t['teal'] if s > 0.05 else (t['red'] if s < -0.05 else t['gold']) for s in _sub_scores]

                            fig_sub = go.Figure(go.Bar(
                                x=_sub_scores, y=_sub_names, orientation='h',
                                marker_color=_sub_colors, marker_line_width=0,
                                text=[f"{s:+.3f}" for s in _sub_scores],
                                textposition='outside', textfont={'color': t['text_secondary'], 'size': 9},
                            ))
                            fig_sub.add_vline(x=0, line_color=t['text_secondary'], line_width=1, opacity=0.3)
                            fig_sub.update_layout(
                                title={'text': 'By Subreddit', 'font': {'size': 11, 'color': t['text_primary']}},
                                xaxis={'range': [-0.5, 0.5], 'gridcolor': t['grid'],
                                       'tickfont': {'color': t['text_secondary'], 'size': 8}, 'showticklabels': False},
                                yaxis={'tickfont': {'color': t['text_primary'], 'size': 9}},
                                paper_bgcolor=t['paper_bg'], plot_bgcolor=t['plot_bg'],
                                height=max(160, 32 * len(_sub_names) + 50),
                                margin=dict(l=80, r=40, t=28, b=10),
                                font={'family': 'DM Mono, monospace'},
                            )
                            st.plotly_chart(fig_sub, use_container_width=True)

                        # Companies — placé sous subreddits, format compact
                        _by_cat = sentiment_data.get('by_category', {})
                        _companies = {k: v for k, v in _by_cat.items()
                                      if k not in ('DJIA', 'MARKET') and v.get('count', 0) >= 1}
                        if _companies:
                            _sorted_comp = sorted(_companies.items(), key=lambda x: x[1]['score'])
                            _comp_tickers = [c[0] for c in _sorted_comp]
                            _comp_scores = [c[1]['score'] for c in _sorted_comp]
                            _comp_colors = [t['teal'] if s > 0.05 else (t['red'] if s < -0.05 else t['gold']) for s in _comp_scores]

                            fig_comp = go.Figure(go.Bar(
                                x=_comp_scores, y=_comp_tickers, orientation='h',
                                marker_color=_comp_colors, marker_line_width=0,
                                text=[f"{s:+.2f}" for s in _comp_scores],
                                textposition='outside', textfont={'color': t['text_secondary'], 'size': 8},
                            ))
                            fig_comp.add_vline(x=0, line_color=t['text_secondary'], line_width=1, opacity=0.3)
                            fig_comp.update_layout(
                                title={'text': 'By Company', 'font': {'size': 11, 'color': t['text_primary']}},
                                xaxis={'range': [-1.1, 1.1], 'gridcolor': t['grid'],
                                       'tickfont': {'color': t['text_secondary'], 'size': 7}, 'showticklabels': False},
                                yaxis={'tickfont': {'color': t['text_primary'], 'size': 9}},
                                paper_bgcolor=t['paper_bg'], plot_bgcolor=t['plot_bg'],
                                height=max(180, 18 * len(_comp_tickers) + 50),
                                margin=dict(l=42, r=40, t=28, b=10),
                                font={'family': 'DM Mono, monospace'},
                            )
                            st.plotly_chart(fig_comp, use_container_width=True)
                    else:
                        st.info("Sentiment data unavailable.")

                # ═══════════════ ROW 1 CENTER — PREDICTION ════════════════
                with col_pred:
                    st.markdown('<div class="prediction-marker"></div>', unsafe_allow_html=True)
                    st.markdown('''
                    <div class="card-section-label" style="margin-top:0.6rem;">
                        <span class="card-tag output-tag">PREDICTION</span>
                        <span>Hybrid ARIMA+Transformer</span>
                    </div>
                    ''', unsafe_allow_html=True)

                    # Numeric card
                    st.markdown(f'''
                    <div style="
                        background:var(--card-inline-bg);
                        border:1px solid {val_color}44;
                        border-left:3px solid {val_color};
                        border-radius:8px;
                        padding:1rem 1.2rem;
                        margin-bottom:0.8rem;
                        display:flex;align-items:center;gap:1rem;
                    ">
                        <div>
                            <div style="font-family:'DM Mono',monospace;font-size:0.6rem;
                                        color:var(--text-muted);letter-spacing:.12em;margin-bottom:.2rem;">
                                NEXT DAY — {date_str}
                            </div>
                            <div style="font-family:'Syne',sans-serif;font-size:1.6rem;
                                        font-weight:700;color:var(--text-primary);letter-spacing:.02em;">
                                {val:,.0f} <span style="font-size:0.85rem;color:var(--text-muted);">$</span>
                            </div>
                        </div>
                        <div style="margin-left:auto;text-align:right;">
                            <div style="font-family:'DM Mono',monospace;font-size:1.1rem;
                                        font-weight:700;color:{val_color};">
                                {sign}{pct:.2f}% {arrow}
                            </div>
                            <div style="font-family:'DM Mono',monospace;font-size:0.7rem;
                                        color:var(--text-muted);">
                                {sign}{variation:,.0f} $
                            </div>
                        </div>
                    </div>
                    ''', unsafe_allow_html=True)

                    # Next day chart
                    cutoff = last_date - pd.DateOffset(days=45)
                    recent = df_hist[df_hist.index >= cutoff]
                    color_next = t['teal'] if variation >= 0 else t['red']

                    fig_next = go.Figure()
                    fig_next.add_trace(go.Scatter(
                        x=recent.index, y=recent['DJIA'],
                        mode='lines', name='Historique (45j)',
                        line=dict(color=t['hist_line'], width=1.8),
                        hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:,.0f} $</b><extra>Historique</extra>',
                    ))
                    fig_next.add_trace(go.Scatter(
                        x=[last_date, next_date], y=[last_val, val],
                        mode='lines', showlegend=False, hoverinfo='skip',
                        line=dict(color=color_next, width=1.5, dash='dot'),
                    ))
                    fig_next.add_trace(go.Scatter(
                        x=[next_date], y=[val],
                        mode='markers+text', name='J+1 Hybride',
                        marker=dict(color=color_next, size=12, symbol='diamond',
                                    line=dict(color=t['marker_border'], width=2)),
                        text=[f'{val:,.0f} $'], textposition='top center',
                        textfont=dict(family='DM Mono, monospace', size=11, color=color_next),
                        hovertemplate=f'{date_str}<br><b>{val:,.0f} $</b><extra></extra>',
                    ))
                    fig_next.add_annotation(
                        x=next_date, y=val,
                        text=f'{sign}{pct:.2f}%', showarrow=False, yshift=38,
                        font=dict(family='DM Mono, monospace', size=12, color=color_next),
                        bgcolor=t['annotation_bg'], bordercolor=color_next,
                        borderwidth=1, borderpad=5,
                    )
                    fig_next.update_layout(
                        paper_bgcolor=t['paper_bg'], plot_bgcolor=t['plot_bg'],
                        font=dict(family='DM Mono, monospace', color=t['text_secondary'], size=10),
                        title=dict(
                            text=f'<b>DJIA</b> — Prediction J+1 · {date_str}',
                            font=dict(family='Syne, sans-serif', size=13, color=t['text_primary']), x=0.02),
                        legend=dict(bgcolor=t['legend_bg'], bordercolor=t['line_border'], borderwidth=1,
                                    font=dict(size=9, color=t['text_secondary']), x=0.01, y=0.99),
                        xaxis=dict(gridcolor=t['grid'], linecolor=t['line_border'],
                                   tickfont=dict(color=t['tick'], size=9), showgrid=True),
                        yaxis=dict(gridcolor=t['grid'], linecolor=t['line_border'],
                                   tickfont=dict(color=t['tick'], size=9), tickformat=',.0f', showgrid=True),
                        hovermode='x unified', height=340, margin=dict(l=10, r=15, t=45, b=10),
                    )
                    st.plotly_chart(fig_next, use_container_width=True)

                    # 12-month forecast
                    with st.expander("12-month forecast"):
                        cutoff_full = last_date - pd.DateOffset(months=6)
                        hist_full = df_hist[df_hist.index >= cutoff_full]

                        fig_full = go.Figure()
                        fig_full.add_trace(go.Scatter(
                            x=hist_full.index, y=hist_full['DJIA'],
                            mode='lines', name='Historique',
                            line=dict(color=t['hist_line'], width=1.8),
                            hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:,.0f} $</b><extra>Historique</extra>',
                        ))
                        fig_full.add_trace(go.Scatter(
                            x=[last_date, pred_df.index[0]],
                            y=[last_val, pred_df['Prediction_Hybride'].iloc[0]],
                            mode='lines', showlegend=False, hoverinfo='skip',
                            line=dict(color=t['gold'], width=1, dash='dot'),
                        ))
                        fig_full.add_trace(go.Scatter(
                            x=list(pred_df.index) + list(pred_df.index[::-1]),
                            y=list(pred_df['Borne_Superieure_95']) + list(pred_df['Borne_Inferieure_95'][::-1]),
                            fill='toself', fillcolor=t['gold_fill'],
                            line=dict(color='rgba(0,0,0,0)'),
                            name='IC 95%', hoverinfo='skip',
                        ))
                        fig_full.add_trace(go.Scatter(
                            x=pred_df.index, y=pred_df['Prediction_ARIMA'],
                            mode='lines', name='ARIMA',
                            line=dict(color=t['blue'], width=1.2, dash='dash'),
                            hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:,.0f} $</b><extra>ARIMA</extra>',
                        ))
                        fig_full.add_trace(go.Scatter(
                            x=pred_df.index, y=pred_df['Prediction_Hybride'],
                            mode='lines', name='Hybride',
                            line=dict(color=t['gold'], width=2.2),
                            hovertemplate='%{x|%d/%m/%Y}<br><b>%{y:,.0f} $</b><extra>Hybride</extra>',
                        ))
                        ms_days = [5, 21, 63, 126, 252]
                        ms_labels = ['1s', '1m', '3m', '6m', '1a']
                        mx, my, mt = [], [], []
                        for n, lbl in zip(ms_days, ms_labels):
                            if n <= len(pred_df):
                                r = pred_df.iloc[n - 1]
                                mx.append(r.name); my.append(r['Prediction_Hybride']); mt.append(lbl)
                        fig_full.add_trace(go.Scatter(
                            x=mx, y=my, mode='markers+text', name='Jalons',
                            marker=dict(color=t['teal'], size=8, symbol='diamond',
                                        line=dict(color=t['marker_border'], width=1.5)),
                            text=mt, textposition='top center',
                            textfont=dict(family='DM Mono, monospace', size=9, color=t['teal']),
                            hovertemplate='<b>%{text}</b><br>%{x|%d/%m/%Y}<br>%{y:,.0f} $<extra></extra>',
                        ))
                        fig_full.update_layout(
                            paper_bgcolor=t['paper_bg'], plot_bgcolor=t['plot_bg'],
                            font=dict(family='DM Mono, monospace', color=t['text_secondary'], size=10),
                            title=dict(text='<b>DJIA</b> — 12 mois ARIMA+Transformer',
                                       font=dict(family='Syne, sans-serif', size=13, color=t['text_primary']), x=0.02),
                            legend=dict(bgcolor=t['legend_bg'], bordercolor=t['line_border'], borderwidth=1,
                                        font=dict(size=9, color=t['text_secondary']), x=0.01, y=0.99),
                            xaxis=dict(gridcolor=t['grid'], linecolor=t['line_border'],
                                       tickfont=dict(color=t['tick'], size=9), showgrid=True),
                            yaxis=dict(gridcolor=t['grid'], linecolor=t['line_border'],
                                       tickfont=dict(color=t['tick'], size=9), tickformat=',.0f', showgrid=True),
                            hovermode='x unified', height=380, margin=dict(l=10, r=15, t=45, b=10),
                        )
                        st.plotly_chart(fig_full, use_container_width=True)

                        # Milestones table
                        milestones = [('1 sem.', 5), ('1 mois', 21), ('3 mois', 63),
                                      ('6 mois', 126), ('1 an', 252)]
                        rows_html = ''
                        for label, n in milestones:
                            if n <= len(pred_df):
                                r = pred_df.iloc[n - 1]
                                mv = float(r['Prediction_Hybride'])
                                var_h = mv - last_val
                                pct_h = (var_h / last_val) * 100
                                c = t['teal'] if var_h >= 0 else t['red']
                                s = '+' if var_h >= 0 else ''
                                rows_html += f'''
                                <tr>
                                    <td style="padding:4px 6px;font-family:'DM Mono',monospace;font-size:0.7rem;color:{t['text_primary']}">{label}</td>
                                    <td style="padding:4px 6px;font-family:'DM Mono',monospace;font-size:0.7rem;color:{t['text_primary']}">{mv:,.0f} $</td>
                                    <td style="padding:4px 6px;font-family:'DM Mono',monospace;font-size:0.7rem;color:{c}">{s}{pct_h:.2f}%</td>
                                </tr>'''
                        if rows_html:
                            st.markdown(f'''
                            <table style="width:100%;border-collapse:collapse;margin-top:0.5rem;">
                                <thead>
                                    <tr style="border-bottom:1px solid {t['line_border']};">
                                        <th style="padding:4px 6px;text-align:left;font-family:'DM Mono',monospace;font-size:0.6rem;color:{t['text_muted']};letter-spacing:.1em;">HORIZON</th>
                                        <th style="padding:4px 6px;text-align:left;font-family:'DM Mono',monospace;font-size:0.6rem;color:{t['text_muted']};letter-spacing:.1em;">VALEUR</th>
                                        <th style="padding:4px 6px;text-align:left;font-family:'DM Mono',monospace;font-size:0.6rem;color:{t['text_muted']};letter-spacing:.1em;">VAR.</th>
                                    </tr>
                                </thead>
                                <tbody>{rows_html}</tbody>
                            </table>
                            ''', unsafe_allow_html=True)

                # ═══════════════ ROW 1 RIGHT — CLAUDE ADVISOR ═════════════
                with col_adv:
                    st.markdown('<div class="advisor-marker"></div>', unsafe_allow_html=True)
                    st.markdown('''
                    <div class="card-section-label" style="margin-top:0.6rem;">
                        <span class="card-tag v2-ctag-p">ADVISOR</span>
                        <span>AI Analysis</span>
                    </div>
                    ''', unsafe_allow_html=True)

                    with st.spinner("Claude AI is analyzing..."):
                        try:
                            from claude_advisor import get_investment_advice
                            advice = get_investment_advice(user_input, market_data)
                            advisor_text_color = 'var(--text-secondary)' if is_light else '#c8cad0'
                            st.markdown(f'''
                            <div style="
                                background:var(--card-inline-bg);
                                border:1px solid rgba(131,111,255,0.25);
                                border-left:3px solid var(--accent-purple);
                                border-radius:10px;
                                padding:1.1rem 1.3rem;
                                margin-top:0.6rem;
                                position:relative;
                                overflow:hidden;
                            ">
                                <div style="position:absolute;top:-30px;right:-30px;width:140px;height:140px;
                                            border-radius:50%;background:radial-gradient(circle,
                                            rgba(131,111,255,0.06),transparent 70%);pointer-events:none;"></div>
                                <div style="display:flex;justify-content:space-between;align-items:center;
                                            margin-bottom:0.7rem;">
                                    <span style="font-family:'DM Mono',monospace;font-size:0.58rem;
                                                color:var(--accent-purple);letter-spacing:.14em;">
                                        CLAUDE AI — ADVISOR
                                    </span>
                                    <span class="pulse-dot" style="background:var(--accent-purple);
                                                box-shadow:0 0 8px var(--accent-purple);"></span>
                                </div>
                                <div style="font-family:'Inter',sans-serif;font-size:0.84rem;
                                            color:{advisor_text_color};line-height:1.7;
                                            white-space:pre-wrap;">{advice}</div>
                            </div>
                            ''', unsafe_allow_html=True)
                        except Exception as ai_err:
                            st.warning(f"Claude AI unavailable: {ai_err}")

            except Exception as e:
                st.error(f"Error loading prediction: {e}")
        else:
            st.info("Ask a question about the Dow Jones, DJIA, or the markets "
                    "to get a prediction.")

        st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.warning("Please enter a question before submitting.")

# ── HISTORY ───────────────────────────────────────────────────────────────────
if len(st.session_state.messages) > 0:
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    label = f"History — {len(st.session_state.messages)} {'queries' if len(st.session_state.messages) > 1 else 'query'}"
    with st.expander(label):
        for i, msg in enumerate(reversed(st.session_state.messages)):
            num = len(st.session_state.messages) - i
            st.markdown(f'''
            <div class="history-item">
                <span class="history-num">{num:02d}</span>
                <span class="history-content">{msg["content"]}</span>
            </div>
            ''', unsafe_allow_html=True)
            if i < len(st.session_state.messages) - 1:
                st.markdown('<div class="history-rule"></div>', unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown('''
<div class="footer">
    <div class="footer-brand">TrendSensAI</div>
    <div class="footer-legal">Predictions powered by artificial intelligence</div>
    <div class="footer-disclaimer">Predictions do not constitute financial advice</div>
</div>
''', unsafe_allow_html=True)
