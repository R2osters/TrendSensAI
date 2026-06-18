# AGENTS.md — Point de reprise pour les agents (TrendSensAI)

> But de ce document : permettre à n'importe quel agent (ou développeur) de
> **savoir immédiatement où on en est et où reprendre**, sans relire tout le code.
> Mets-le à jour à la fin de chaque session de travail significative.

## 1. Ce qu'est le projet (en une phrase)

Application web **Streamlit mono-page** qui répond à une question en langage
naturel sur le **Dow Jones (DJIA)** en affichant simultanément : la **prédiction IA**
du prochain jour de bourse, le **sentiment Reddit** agrégé (FinBERT) et un
**commentaire d'analyste** généré par Claude. Ce n'est pas un outil de trading
(disclaimer explicite : les prédictions ne constituent pas un conseil financier).

## 2. Comment lancer

```bash
# Renseigner d'abord les clés (voir .env.example) comme variables d'environnement
python launch_trendsensai.py        # vérifie la fraîcheur des données, refresh si > 24h, puis lance Streamlit
# ou, sous Windows : double-cliquer run.bat
```

L'app s'ouvre sur http://localhost:8501 (fichier Streamlit : `dow.py`).

## 3. Architecture (4 couches)

1. **Données** — `djia_scraper.py` (Reddit via Apify), API **FRED** pour le DJIA / macro.
   Rafraîchissement automatique par `auto_refresh.py` (régénère prédictions +
   `reddit_sentiment_latest.json` si plus vieux que 24h).
2. **Prédiction** — ARIMA, LSTM (`best_djia_model.keras`, `djia_lstm_model_final.keras`),
   Transformer (`transformer_djia_model.pt`) et hybride ARIMA+Transformer
   (`hybrid_arima_transformer.py`, `hybrid_model_loader.py`, `galformer*.py`,
   `scalers_hybrid.pkl`). Orchestration : `predictor.py`, `prediction_model.py`, `djia_model.py`.
3. **Sentiment** — FinBERT fine-tuné (`sentiment_model.py`, `sentiment_model_loader.py`,
   `sentiment_pipeline.py`, `sentiment_data.py`). ⚠️ Les **poids fine-tunés
   (`models/finbert_djia_finetuned/`, ~5 Go)** ne sont PAS dans le dépôt (limite GitHub).
4. **Conseiller** — `claude_advisor.py` appelle Claude (Anthropic) pour le commentaire d'analyste.

## 4. Clés / secrets

L'app lit 3 clés via variables d'environnement (cf. `.env.example`) :
`FRED_API_KEY`, `APIFY_API_TOKEN`, `ANTHROPIC_API_KEY`.
**Aucune clé n'est commitée** — elles ont été retirées du code avant publication.

## 5. Ce qui N'EST PAS dans le dépôt (et pourquoi)

- `models/` (~5,4 Go de checkpoints FinBERT) et `data/` (reddit.db, CSV/PNG de recherche) — trop volumineux / non essentiels.
- Notebooks `.ipynb`, scripts `generate_*.py`, fichiers `.docx`/`.pptx` du **mémoire** — hors périmètre code.
- Fichiers `*.bak`, caches, logs.

## 6. État actuel & pistes de reprise

- L'app est **fonctionnelle** de bout en bout (prédiction + sentiment + conseiller).
- Détails de l'UI existante dans `DESIGN_BRIEF_CURRENT.md`.
- ⚠️ Le **bandeau ticker** en haut (`dow.py`, ~lignes 158-180) est **codé en dur**,
  ce n'est pas un vrai flux temps réel → candidat naturel pour une prochaine itération.
- CSS principal : `app_style.css` (~887 lignes), injecté via `st.markdown(unsafe_allow_html=True)`.

## 7. Carte des fichiers clés

| Fichier | Rôle |
|---------|------|
| `launch_trendsensai.py` / `run.bat` | Point d'entrée unique (refresh + lancement Streamlit) |
| `dow.py` | Application Streamlit (UI mono-page) |
| `auto_refresh.py` | Régénération automatique des artefacts si périmés |
| `predictor.py` / `prediction_model.py` / `djia_model.py` | Couche prédiction |
| `hybrid_*` / `galformer*` | Modèle hybride ARIMA+Transformer |
| `sentiment_*` | Couche sentiment Reddit (FinBERT) |
| `claude_advisor.py` | Commentaire d'analyste (Claude) |
| `DESIGN_BRIEF_CURRENT.md` | État détaillé de l'UI / contexte design |
