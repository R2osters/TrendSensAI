# TrendSensAI

Application web **Streamlit** qui répond à une question en langage naturel sur le
**Dow Jones (DJIA)** en combinant trois lectures du marché :

- 📈 **Prédiction IA** du prochain jour de bourse (ARIMA / LSTM / Transformer / hybride)
- 💬 **Sentiment Reddit** agrégé via un modèle **FinBERT** fine-tuné
- 🧠 **Commentaire d'analyste** généré par **Claude** (Anthropic)

> ⚠️ Projet pédagogique. Les prédictions **ne constituent pas un conseil financier**.

## Stack

Streamlit · Plotly · PyTorch · Transformers (FinBERT) · statsmodels / pmdarima (ARIMA) ·
TensorFlow/Keras (LSTM) · API FRED · Apify (Reddit) · Anthropic (Claude)

## Démarrage

```bash
pip install -r requirements.txt

# Renseigner les clés API (voir .env.example) en variables d'environnement :
#   FRED_API_KEY, APIFY_API_TOKEN, ANTHROPIC_API_KEY

python launch_trendsensai.py        # ou, sous Windows, double-cliquer run.bat
```

L'application s'ouvre sur http://localhost:8501.

## Remarques

- Les **poids du modèle FinBERT fine-tuné** (~5 Go) et les **données brutes** ne sont pas
  inclus dans ce dépôt (limites de taille GitHub). Les petits modèles de prédiction
  (`*.keras`, `*.pt`, `*.pkl`) sont fournis.
- Pour le contexte technique complet et l'état d'avancement, voir **[AGENTS.md](AGENTS.md)**
  et **[DESIGN_BRIEF_CURRENT.md](DESIGN_BRIEF_CURRENT.md)**.
