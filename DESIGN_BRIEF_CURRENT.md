# TrendSensAI — Brief de design (état actuel)

> **But de ce document :** servir de base de contexte à Claude pour imaginer un nouveau design.
> Tout ce qui est ici décrit l'**existant** (avril 2026). Le nouveau design n'a aucune obligation de conserver ces choix — au contraire, ce document doit aider à comprendre **ce que l'app fait** avant de repenser **comment elle le montre**.

---

## 1. Ce qu'est TrendSensAI (en une phrase)

Une application web (Streamlit, mono-page) qui répond à une question en langage naturel sur le **Dow Jones (DJIA)** en affichant trois éléments simultanément : la **prédiction IA** du prochain jour de bourse, le **sentiment Reddit** agrégé, et un **commentaire d'analyste** généré par Claude.

### Public cible
- Étudiants/curieux en finance qui veulent une lecture rapide du marché US.
- Pas un outil de trading — il y a un disclaimer explicite "predictions do not constitute financial advice".

### Pile technique côté UI
- **Streamlit** comme framework (mono-page, `dow.py`)
- **Plotly** pour tous les graphiques
- **CSS custom** injecté via `st.markdown(unsafe_allow_html=True)` (`app_style.css`, 887 lignes)
- Pas de framework JS / pas de routing — tout est rendu serveur

---

## 2. Anatomie de la page (de haut en bas)

### 2.1 Ticker bar (fixé en haut)
Un bandeau défilant horizontal de 30px de haut en `position: fixed`, fond opaque flou (backdrop-filter blur 20px), qui fait défiler en boucle :
> `DOW JONES +0.42% ▲ │ NASDAQ −0.18% ▼ │ S&P 500 +0.31% ▲ │ DJIA 39,412 │ VIX 18.74 ▼ │ …`

⚠️ **Important :** ces valeurs sont actuellement **codées en dur** dans le HTML (`dow.py:158-180`). Ce n'est pas un vrai flux temps réel.

### 2.2 Badge de fraîcheur
Petit texte mono aligné à droite, sous le ticker :
> `Modele : a jour (3h)  ·  Sentiment : a jour (2h)`

Lit l'âge de `predictions_hybrid_arima_transformer.csv` et `data/reddit_sentiment/reddit_sentiment_latest.json`. Couleur = teal (<24h), gold (<48h), rouge (obsolète/absent).

### 2.3 Toggle thème (☀ / ☾)
Petit bouton rond en haut à droite qui bascule dark ↔ light. Le thème est stocké dans `st.session_state.theme`.

### 2.4 Hero section (centrée)
- Pastille `● SYSTEM ONLINE` (point teal qui pulse)
- Titre énorme `TrendSens` + `AI` en dégradé doré (font Syne 800, ~5.8rem)
- Sous-titre : `Dow Jones predictive analysis`
- Séparateur décoratif `─── ◆ ───`

### 2.5 Champ de saisie (centré, étroit)
Un seul `text_input` style "terminal" + un bouton **`⟶ ANALYZE`** en dessous.
Placeholder : *"e.g.: What will the Dow Jones look like this week?"*

### 2.6 Détection de pertinence
Liste de mots-clés (`_DJIA_KEYWORDS` ligne 257) : `dow jones, djia, dow, wall street, prediction, forecast, market, …`
- Si la question contient au moins un de ces mots → on lance la pipeline complète.
- Sinon → message d'info "Ask a question about the Dow Jones…".

### 2.7 Carte de réponse (animée à l'apparition)
Glass card avec bordure top en dégradé animé (gold → teal → purple). Contient :

#### a) Bloc INPUT — rappel de la question
Tag jaune `INPUT`, puis la question utilisateur préfixée par `›`.

#### b) Bloc OUTPUT — dashboard 3 colonnes
Layout `st.columns([1, 1.6, 1])` — la colonne centrale est plus large.

| Colonne | Tag | Bordure top | Contenu |
|---|---|---|---|
| Gauche | `SENTIMENT` | gold | Reddit Sentiment |
| Centre | `PREDICTION` | teal | Hybrid ARIMA+Transformer |
| Droite | `ADVISOR` | purple | AI Analysis (Claude) |

##### Colonne SENTIMENT (gauche)
1. **Jauge Plotly** semi-circulaire (-1 à +1) avec 3 zones colorées (rouge/gold/teal).
   - Titre dynamique : `BULLISH` / `BEARISH` / `NEUTRAL`
   - Sous-titre : `127 posts · 4 subs · Concordant (+1.23%/5d)`
2. **Barres horizontales par entreprise** (`By Company`) — tickers DJIA mentionnés sur Reddit, triés par score, colorés selon polarité.
3. **Barres horizontales par subreddit** (`By Subreddit`) — `r/wallstreetbets`, `r/stocks`, etc.

##### Colonne PREDICTION (centre)
1. **Carte numérique** "NEXT DAY — 25/04/2026" :
   - Valeur prédite : `42,318 $` (Syne 700, ~1.6rem)
   - Variation : `+0.78% ▲` (mono, couleur teal/red selon signe)
   - Variation absolue : `+328 $`
2. **Graphique J+1** : 45 jours d'historique en ligne grise + le point prédit J+1 en diamant teal/red, relié par une ligne pointillée, avec annotation `+0.78%` au-dessus.
3. **Expander "12-month forecast"** :
   - Graphique 12 mois : historique 6 mois + 2 courbes de prédiction (ARIMA dashed bleu, Hybride ligne dorée pleine), bande IC 95% en aplat doré transparent, jalons (1s/1m/3m/6m/1a) en diamants teal.
   - Tableau récap : `HORIZON | VALEUR | VAR.` pour chaque jalon.

##### Colonne ADVISOR (droite)
- Carte avec bordure gauche violette `CLAUDE AI — ADVISOR`
- Texte généré par `claude_advisor.get_investment_advice(query, market_data)`
- Police Inter, ~0.85rem, line-height 1.65, `white-space: pre-wrap`
- Reçoit en contexte : valeur courante, prédiction J+1, jalons (1s/1m/3m/6m/1a), bloc sentiment complet.

### 2.8 Historique
Expander en bas qui empile les questions précédentes (numérotées `01`, `02`, …) — stocké en session uniquement.

### 2.9 Footer
Marque dégradée `TrendSensAI` + ligne légale + disclaimer financier.

---

## 3. Système de design actuel

### 3.1 Palette — mode sombre (défaut)

| Rôle | Hex | Usage |
|---|---|---|
| `--bg-primary` | `#080c18` | Fond global (presque noir bleuté) |
| `--bg-secondary` | `#0d1224` | Fond cartes |
| `--bg-card` | `#0f1628` | Cartes pleines |
| `--accent-gold` | `#f0a833` | Action principale, marque |
| `--accent-teal` | `#00d4aa` | Hausse, OK, sentiment positif |
| `--accent-red` | `#ff4757` | Baisse, erreur |
| `--accent-purple` | `#6c5ce7` | Bloc Claude/Advisor |
| `--text-primary` | `#e8eaf0` | Texte principal |
| `--text-secondary` | `#7a8099` | Labels, sous-titres |
| `--text-muted` | `#3e4562` | Tags, axes graphes |
| `--border-subtle` | `#1a2038` | Séparateurs |

### 3.2 Palette — mode jour
Même structure, valeurs adoucies : fonds `#f4f5f8` / `#ebedf2` / `#fff`, accents passés en `#c4891a` (gold), `#009e7e` (teal), `#d93545` (red), texte `#1a1d2e`.

### 3.3 Typographie
| Famille | Rôle | Tailles typiques |
|---|---|---|
| **Syne** (700–800) | Titres, valeurs marquantes | 5.8rem (hero) → 1.6rem (carte) |
| **DM Mono** (400–500) | Données, tags, labels, axes Plotly | 0.6rem → 1.1rem |
| **Inter** (300–500) | Texte de paragraphe, advisor | 0.85rem → 0.93rem |

Tracking marqué (`letter-spacing: 0.1–0.2em`) sur tous les labels mono — esthétique "terminal".

### 3.4 Effets et motifs récurrents
- **Glassmorphism** : `background: rgba(15,22,40,0.55); backdrop-filter: blur(16px); border: 1px solid rgba(255,255,255,0.06)` — partout (cartes, input, expanders).
- **Grille de fond** : deux gradients linéaires perpendiculaires créent un quadrillage de 56×56px en très basse opacité.
- **Halos radiaux** : 3 ellipses gold/teal/purple en très basse opacité (0.025–0.04) en coins de la page.
- **Bordure top dégradée animée** sur la response-card (gold → teal → purple, 4s loop).
- **Pulse-dot** : point teal qui pulse en `box-shadow` toutes les 2.2s.
- **Hover lift** : `translateY(-2px)` + `box-shadow: 0 8px 40px rgba(0,0,0,0.2)` sur les cartes colonnes.
- **Bordure top colorée** par colonne (gold/teal/purple) pour catégoriser les 3 blocs.

### 3.5 Layout
- `block-container` : max-width `1600px`, padding fluide `clamp(1.5rem, 3vw, 3rem)`.
- Trois breakpoints responsive : 480px (mobile, ticker masqué), 768px (tablette), 1920px (grand écran, max-width passe à 1800px).
- Layout principal `st.columns([1, 1.6, 1])` pour le dashboard.

---

## 4. Données affichées

### 4.1 Source `predictions_hybrid_arima_transformer.csv`
Colonnes : `Prediction_ARIMA`, `Prediction_Hybride`, `Borne_Inferieure_95`, `Borne_Superieure_95`. Index = dates futures. Régénéré quotidiennement par `auto_refresh.py`.

### 4.2 Source `data/reddit_sentiment/reddit_sentiment_latest.json`
Structure :
```
{
  "sentiment": { "direction": "HAUSSIER|BAISSIER|NEUTRE",
                 "calibrated_score": -1..1,
                 "concordant_with_djia": bool },
  "by_subreddit": { "wallstreetbets": 0.12, "stocks": -0.04, ... },
  "by_category": { "AAPL": {"score":..., "count":...}, ... },
  "meta": { "n_posts": int, "n_subreddits": int },
  "djia_5d_return": float
}
```

### 4.3 Source FRED API (live)
Série `DJIA` depuis 2015-01-01, mise en cache 1h via `@st.cache_data(ttl=3600)`.

---

## 5. Forces et faiblesses du design actuel

### Ce qui marche
- **Identité forte** : palette + typo donnent un côté "terminal pro" reconnaissable.
- **Hiérarchie claire** dans la response-card : INPUT → 3 panneaux thématiques → couleurs distinctes.
- **Dark/light cohérent** via variables CSS unifiées.
- **Données denses** mais lisibles (gauge + barres + ligne + nombre clé).

### Ce qui peut être repensé
1. **Le ticker bar est fake** (valeurs hardcodées) — soit l'enlever, soit le brancher.
2. **Hero gigantesque** — prend la moitié du premier écran avant qu'on ait cliqué sur quoi que ce soit. Pas de teaser de la valeur.
3. **Pas de "vide initial"** — avant de poser une question, l'écran est presque vide. Pourrait montrer la prédiction du jour par défaut.
4. **Le Claude Advisor est noyé** — bordure violette + bloc texte sec. La synthèse en langage naturel mériterait peut-être d'être l'élément central plutôt qu'une 3ᵉ colonne secondaire.
5. **Le sentiment Reddit empile 3 graphes** dans une colonne étroite — visuellement chargé, peu lisible sur mobile.
6. **L'interaction est binaire** : on tape → on a la réponse. Pas d'état intermédiaire (suggestions, exemples cliquables, filtres).
7. **Surcharge décorative** : grille de fond + halos + bordure animée + glow sur input + glassmorphism partout — chaque élément seul est ok, l'addition fatigue.
8. **Le format "réponse" est figé** — quel que soit le type de question, on a toujours les mêmes 3 colonnes. Pas d'adaptation au type d'intent.
9. **L'historique est en bas, dans un expander fermé** — peu visible, peu utile.
10. **Pas de mobile-first** — le 3-colonnes s'écrase mal en dessous de 768px (les graphes deviennent illisibles).

---

## 6. Brief pour le re-design

### Contraintes à respecter
- ✅ Reste sur Streamlit + Plotly (pas de réécriture en React).
- ✅ Conserve les **données affichées** (prédiction J+1, jalons 1s→1a, sentiment Reddit, advisor Claude, IC 95%).
- ✅ Garde dark/light themes.
- ✅ Garde les disclaimers légaux ("not financial advice").

### Libertés totales
- 🎨 Palette, typographie, layout, motifs visuels.
- 🧩 Hiérarchie des composants : qui est central, qui est secondaire.
- 🚪 État initial de la page (chargement, suggestions, prédiction du jour par défaut…).
- 💬 Format de réponse (3-colonnes, narratif, onglets, accordéon, story-telling…).
- 📱 Stratégie responsive.

### Questions à se poser pour le nouveau design
1. Quelle est la **première information** que l'utilisateur voit au chargement ? (probablement pas un titre géant)
2. Le **Claude Advisor** doit-il rester en 3ᵉ colonne ou être l'élément narratif principal qui orchestre les chiffres ?
3. Le **sentiment Reddit** doit-il être un dashboard séparé ou un signal intégré dans la prédiction (ex: "le marché Reddit est haussier mais le modèle prédit une baisse → divergence à surveiller") ?
4. Faut-il une notion de **scénarios** (optimiste/médian/pessimiste avec l'IC 95%) plutôt qu'un point unique ?
5. Comment exposer la **fraîcheur des données** sans le mini-badge actuel quasi invisible ?
6. Est-ce que l'app doit ressembler à un **terminal pro**, à un **rapport de recherche**, à une **conversation**, ou à un **journal financier** ?
