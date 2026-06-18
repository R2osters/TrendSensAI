"""
sentiment_data.py — Collecte & préparation des données sentimentales

Gère le chargement des datasets Hugging Face, le nettoyage des tweets,
et la définition des composantes du DJIA pour le filtrage.

Fonctions exposées :
    load_hf_dataset()       — charge un dataset HF en DataFrame
    get_djia_companies()    — retourne les 30 tickers du DJIA
    clean_tweet()           — nettoie un tweet pour l'analyse
    filter_djia_relevant()  — filtre les textes pertinents au DJIA
"""

import re
import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Les 30 composantes du Dow Jones Industrial Average (février 2025)
# ─────────────────────────────────────────────────────────────────────────────
DJIA_COMPONENTS = {
    "AAPL": "Apple",
    "AMGN": "Amgen",
    "AXP": "American Express",
    "BA": "Boeing",
    "CAT": "Caterpillar",
    "CRM": "Salesforce",
    "CSCO": "Cisco",
    "CVX": "Chevron",
    "DIS": "Disney",
    "DOW": "Dow Inc",
    "GS": "Goldman Sachs",
    "HD": "Home Depot",
    "HON": "Honeywell",
    "IBM": "IBM",
    "INTC": "Intel",
    "JNJ": "Johnson & Johnson",
    "JPM": "JPMorgan Chase",
    "KO": "Coca-Cola",
    "MCD": "McDonald's",
    "MMM": "3M",
    "MRK": "Merck",
    "MSFT": "Microsoft",
    "NKE": "Nike",
    "PG": "Procter & Gamble",
    "TRV": "Travelers",
    "UNH": "UnitedHealth",
    "V": "Visa",
    "VZ": "Verizon",
    "WBA": "Walgreens",
    "WMT": "Walmart",
}

# Mots-clés pour détecter la pertinence DJIA
DJIA_KEYWORDS = [
    "dow jones", "djia", "dow industrial", "wall street",
    "stock market", "bull market", "bear market",
    "federal reserve", "fed rate", "interest rate",
    "inflation", "cpi", "gdp", "unemployment",
    "earnings", "revenue", "ipo", "merger",
    "recession", "rally", "correction", "crash",
    "s&p 500", "nasdaq", "nyse",
    "tariff", "trade war", "sanctions",
]

# Ajouter tous les tickers et noms de sociétés
DJIA_KEYWORDS.extend([t.lower() for t in DJIA_COMPONENTS.keys()])
DJIA_KEYWORDS.extend([n.lower() for n in DJIA_COMPONENTS.values()])


# ─────────────────────────────────────────────────────────────────────────────
# Chargement de datasets Hugging Face
# ─────────────────────────────────────────────────────────────────────────────
def load_hf_dataset(
    dataset_name: str = "zeroshot/twitter-financial-news-sentiment",
    split: str = "train",
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Charge un dataset Hugging Face et retourne un DataFrame standardisé.

    Parameters
    ----------
    dataset_name : str
        Nom du dataset sur Hugging Face
    split : str
        Split à charger ('train', 'test', 'validation')
    max_rows : int, optional
        Nombre max de lignes à charger

    Returns
    -------
    pd.DataFrame
        Colonnes: ['text', 'label', 'label_name']
    """
    from datasets import load_dataset

    logger.info(f"Chargement du dataset: {dataset_name} (split={split})")

    try:
        ds = load_dataset(dataset_name, split=split)
    except Exception as e:
        logger.error(f"Erreur lors du chargement de {dataset_name}: {e}")
        raise

    df = ds.to_pandas()

    if max_rows:
        df = df.head(max_rows)

    # Standardiser les colonnes
    df = _standardize_columns(df, dataset_name)

    logger.info(f"Dataset chargé: {len(df)} lignes")
    return df


def _standardize_columns(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Standardise les noms de colonnes selon le dataset source."""

    # Identifier la colonne texte
    text_col = None
    for candidate in ["text", "tweet", "content", "body", "sentence"]:
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        text_col = df.columns[0]

    # Identifier la colonne label
    label_col = None
    for candidate in ["label", "sentiment", "sentiment_label", "class"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        label_col = df.columns[1] if len(df.columns) > 1 else None

    result = pd.DataFrame({"text": df[text_col]})

    if label_col is not None:
        result["label"] = df[label_col]

        # Mapper les labels numériques en noms
        label_map = _get_label_map(dataset_name, df[label_col])
        result["label_name"] = result["label"].map(label_map)
    else:
        result["label"] = -1
        result["label_name"] = "unknown"

    return result


def _get_label_map(dataset_name: str, labels: pd.Series) -> dict:
    """Retourne le mapping label → nom selon le dataset."""

    if "twitter-financial-news" in dataset_name:
        # zeroshot/twitter-financial-news-sentiment: 0=Bearish, 1=Bullish, 2=Neutral
        return {0: "negative", 1: "positive", 2: "neutral"}

    if "financial-tweets-sentiment" in dataset_name:
        # TimKoornstra: peut avoir des labels textuels ou numériques
        unique = labels.unique()
        if all(isinstance(v, str) for v in unique):
            mapping = {}
            for v in unique:
                v_lower = str(v).lower()
                if "bull" in v_lower or "pos" in v_lower:
                    mapping[v] = "positive"
                elif "bear" in v_lower or "neg" in v_lower:
                    mapping[v] = "negative"
                else:
                    mapping[v] = "neutral"
            return mapping
        return {0: "negative", 1: "neutral", 2: "positive"}

    # Mapping générique
    unique = labels.unique()
    if set(unique).issubset({0, 1, 2}):
        return {0: "negative", 1: "neutral", 2: "positive"}

    return {v: str(v) for v in unique}


# ─────────────────────────────────────────────────────────────────────────────
# Nettoyage de texte
# ─────────────────────────────────────────────────────────────────────────────
def clean_tweet(text: str) -> str:
    """
    Nettoie un tweet/post pour l'analyse sentimentale.

    Transformations :
    - Suppression des URLs
    - Suppression des mentions @user
    - Normalisation des hashtags (#DJIA → DJIA)
    - Suppression des caractères spéciaux excessifs
    - Normalisation des espaces
    """
    if not text or not isinstance(text, str):
        return ""

    # URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Mentions Twitter (garder le nom sans @)
    text = re.sub(r"@(\w+)", r"\1", text)

    # Tickers financiers ($AAPL → AAPL)
    text = re.sub(r"\$([A-Za-z]+)", r"\1", text)

    # Hashtags (#stocks → stocks)
    text = re.sub(r"#(\w+)", r"\1", text)

    # RT (retweet)
    text = re.sub(r"^RT\s+", "", text)

    # Emojis et caractères Unicode spéciaux
    text = re.sub(
        r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
        r"\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF"
        r"\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF"
        r"\U00002702-\U000027B0\U0000FE00-\U0000FE0F\U0001F1E0-\U0001F1FF]+",
        " ", text
    )

    # Multiples espaces → un seul
    text = re.sub(r"\s+", " ", text).strip()

    return text


def filter_djia_relevant(texts: list[str], threshold: int = 1) -> list[tuple[str, bool]]:
    """
    Filtre les textes pertinents pour le DJIA.

    Parameters
    ----------
    texts : list[str]
        Textes à filtrer
    threshold : int
        Nombre minimum de mots-clés requis pour être considéré pertinent

    Returns
    -------
    list[tuple[str, bool]]
        Liste de (texte, est_pertinent)
    """
    results = []
    for text in texts:
        text_lower = text.lower()
        keyword_count = sum(1 for kw in DJIA_KEYWORDS if kw in text_lower)
        results.append((text, keyword_count >= threshold))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Utilitaires
# ─────────────────────────────────────────────────────────────────────────────
def get_djia_companies() -> dict:
    """Retourne les 30 composantes du DJIA : {ticker: nom}."""
    return DJIA_COMPONENTS.copy()


def get_djia_tickers() -> list[str]:
    """Retourne la liste des 30 tickers du DJIA."""
    return list(DJIA_COMPONENTS.keys())


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("📊 Test du module sentiment_data.py\n")

    # Test nettoyage
    raw = "RT @marketwatch: $AAPL surges 5% after #earnings beat! 🚀🚀 https://t.co/abc123"
    cleaned = clean_tweet(raw)
    print(f"  Brut   : {raw}")
    print(f"  Nettoyé: {cleaned}")

    # Test de pertinence
    test_texts = [
        "Apple shares rise after strong iPhone sales",
        "My cat is sleeping on the couch today",
        "DJIA drops 200 points amid inflation fears",
        "Just had a great lunch",
        "JPMorgan reports record earnings for Q4",
    ]
    relevance = filter_djia_relevant(test_texts)
    print(f"\n  Pertinence DJIA :")
    for text, is_rel in relevance:
        emoji = "✅" if is_rel else "❌"
        print(f"    {emoji} {text[:60]}")

    # Test chargement dataset
    print(f"\n  📥 Chargement du dataset HF...")
    try:
        df = load_hf_dataset(
            "zeroshot/twitter-financial-news-sentiment",
            max_rows=100,
        )
        print(f"  ✅ {len(df)} lignes chargées")
        print(f"  Colonnes: {list(df.columns)}")
        print(f"  Labels: {df['label_name'].value_counts().to_dict()}")
        print(f"\n  Exemple :")
        print(f"  {df.iloc[0]['text'][:100]}...")
        print(f"  Label: {df.iloc[0]['label_name']}")
    except Exception as e:
        print(f"  ❌ Erreur: {e}")
