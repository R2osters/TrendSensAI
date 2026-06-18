"""
TrendSens AI - DJIA News & Sentiment Scraper
Collecte les tweets/posts StockTwits et les news financières
pouvant impacter le prix du Dow Jones Industrial Average (DJIA).
"""

import json
import os
from datetime import datetime
from apify_client import ApifyClient

# ─── Configuration ───────────────────────────────────────────────
API_TOKEN = os.environ.get("APIFY_API_TOKEN", "")

# Tickers pertinents pour suivre le DJIA :
# - DIA  : SPDR Dow Jones Industrial Average ETF (le plus suivi sur StockTwits)
# - DJIA : Parfois utilisé directement
# - DJI  : Autre symbole courant pour le Dow Jones
TICKERS = ["DIA", "DJIA", "DJI"]

# ─── Initialisation du client Apify ─────────────────────────────
client = ApifyClient(API_TOKEN)


def scrape_stocktwits(tickers: list) -> list:
    """
    Utilise l'acteur StockTwits pour récupérer les posts/news
    liés aux tickers spécifiés.
    """
    print(f"🔍 Lancement du scraping StockTwits pour les tickers : {tickers}")
    print("⏳ Veuillez patienter, l'acteur Apify s'exécute...")

    run_input = {"tickers": tickers}

    try:
        run = client.actor("saswave/stocktwits-stock-ticker-news-scraper").call(
            run_input=run_input
        )
    except Exception as e:
        print(f"❌ Erreur lors de l'exécution de l'acteur : {e}")
        return []

    dataset_id = run.get("defaultDatasetId")
    if not dataset_id:
        print("❌ Aucun dataset retourné par l'acteur.")
        return []

    print(f"✅ Scraping terminé !")
    print(f"💾 Dataset : https://console.apify.com/storage/datasets/{dataset_id}")

    # Récupérer tous les résultats
    results = []
    for item in client.dataset(dataset_id).iterate_items():
        results.append(item)

    return results


def filter_relevant_info(items: list) -> list:
    """
    Filtre et structure les informations pertinentes pour l'analyse
    de l'impact sur le prix du DJIA.
    """
    filtered = []

    # Mots-clés qui indiquent un impact potentiel sur le DJIA
    impact_keywords = [
        "dow", "djia", "dow jones", "industrial average",
        "fed", "federal reserve", "interest rate", "taux",
        "inflation", "cpi", "ppi", "gdp", "pib",
        "employment", "jobs", "unemployment", "nonfarm",
        "earnings", "revenue", "profit", "loss",
        "bull", "bear", "rally", "crash", "correction",
        "trade war", "tariff", "sanctions",
        "recession", "growth", "economy",
        "s&p", "nasdaq", "market", "wall street",
        "buy", "sell", "long", "short",
        "breakout", "support", "resistance",
        "all-time high", "ath", "record",
    ]

    for item in items:
        # Extraire le texte du post/news (adapter selon la structure)
        text = ""
        if isinstance(item, dict):
            text = item.get("body", "") or item.get("text", "") or item.get("title", "") or ""
            text = str(text)

        text_lower = text.lower()

        # Vérifier si le contenu est pertinent
        is_relevant = any(kw in text_lower for kw in impact_keywords)

        entry = {
            "source": "StockTwits",
            "ticker": item.get("ticker", "N/A") if isinstance(item, dict) else "N/A",
            "text": text[:500] if text else "N/A",
            "sentiment": item.get("sentiment", "N/A") if isinstance(item, dict) else "N/A",
            "timestamp": item.get("created_at", "") or item.get("date", "") if isinstance(item, dict) else "",
            "is_relevant_to_djia": is_relevant,
            "raw_data_keys": list(item.keys()) if isinstance(item, dict) else [],
        }
        filtered.append(entry)

    return filtered


def display_results(filtered_items: list):
    """Affiche les résultats de manière lisible."""
    total = len(filtered_items)
    relevant = [i for i in filtered_items if i.get("is_relevant_to_djia")]

    print("\n" + "=" * 70)
    print(f"📊 RÉSULTATS - TrendSens AI DJIA Scraper")
    print(f"=" * 70)
    print(f"📈 Total de posts/news collectés  : {total}")
    print(f"🎯 Posts pertinents pour le DJIA   : {len(relevant)}")
    print(f"📅 Date de collecte               : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    if total == 0:
        print("\n⚠️  Aucune donnée collectée. Vérifiez votre clé API et les tickers.")
        return

    # Afficher d'abord les raw_data_keys du premier item pour comprendre la structure
    if filtered_items:
        print(f"\n🔑 Clés disponibles dans les données : {filtered_items[0]['raw_data_keys']}")

    # Afficher tous les posts (pertinents en premier)
    print(f"\n{'─' * 70}")
    print("🎯 POSTS PERTINENTS POUR LE DJIA :")
    print(f"{'─' * 70}")

    if relevant:
        for i, item in enumerate(relevant[:20], 1):
            print(f"\n  [{i}] 🏷️  Ticker: {item['ticker']}")
            print(f"      📝 {item['text'][:200]}...")
            print(f"      💭 Sentiment: {item['sentiment']}")
            print(f"      📅 Date: {item['timestamp']}")
    else:
        print("  Aucun post spécifiquement pertinent trouvé.")

    print(f"\n{'─' * 70}")
    print("📋 TOUS LES POSTS COLLECTÉS (aperçu) :")
    print(f"{'─' * 70}")

    for i, item in enumerate(filtered_items[:10], 1):
        relevance = "🎯" if item.get("is_relevant_to_djia") else "  "
        print(f"\n  {relevance} [{i}] Ticker: {item['ticker']}")
        print(f"         {item['text'][:150]}")


def save_results(filtered_items: list, filename: str = "djia_scraped_data.json"):
    """Sauvegarde les résultats dans un fichier JSON."""
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(filtered_items, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n💾 Données sauvegardées dans : {output_path}")


# ─── Exécution principale ────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 TrendSens AI - DJIA Data Collector")
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 1. Scraper StockTwits
    raw_results = scrape_stocktwits(TICKERS)

    # 2. Afficher les données brutes du premier résultat pour debug
    if raw_results:
        print(f"\n🔬 DEBUG - Premier résultat brut :")
        print(json.dumps(raw_results[0], indent=2, default=str)[:1000])

    # 3. Filtrer les informations pertinentes
    filtered = filter_relevant_info(raw_results)

    # 4. Afficher les résultats
    display_results(filtered)

    # 5. Sauvegarder les résultats
    save_results(filtered)

    print("\n✅ Collecte terminée !")
