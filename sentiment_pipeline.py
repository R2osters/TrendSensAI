"""
sentiment_pipeline.py — Pipeline complet d'analyse sentimentale DJIA

Orchestre la collecte, l'analyse et l'agrégation des scores de sentiment.
Produit un fichier CSV (sentiment_scores.csv) prêt pour l'intégration LSTM.

Classes exposées :
    SentimentPipeline  — pipeline end-to-end
"""

import os
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from sentiment_model import DJIASentimentAnalyzer, get_analyzer
from sentiment_data import (
    load_hf_dataset,
    clean_tweet,
    filter_djia_relevant,
    get_djia_companies,
    DJIA_KEYWORDS,
)

logger = logging.getLogger(__name__)

# Chemin de sortie par défaut
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_CSV = os.path.join(BASE_DIR, "sentiment_scores.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline principal
# ─────────────────────────────────────────────────────────────────────────────
class SentimentPipeline:
    """
    Pipeline complet : données → nettoyage → analyse FinBERT → scores agrégés.

    Cette pipeline charge un dataset de tweets financiers, filtre ceux liés
    au DJIA, analyse le sentiment via FinBERT, puis agrège les résultats.

    Usage:
        pipeline = SentimentPipeline()
        results_df = pipeline.run()               # Analyse complète
        demo = pipeline.demo_analysis()            # Démonstration rapide
        pipeline.save_scores(results_df, "out.csv")  # Sauvegarde
    """

    def __init__(self, analyzer: Optional[DJIASentimentAnalyzer] = None):
        """
        Parameters
        ----------
        analyzer : DJIASentimentAnalyzer, optional
            Instance de l'analyseur. Si None, crée un singleton.
        """
        self.analyzer = analyzer or get_analyzer()

    # ── Exécution complète ───────────────────────────────────────────────────
    def run(
        self,
        dataset_name: str = "zeroshot/twitter-financial-news-sentiment",
        split: str = "train",
        max_rows: Optional[int] = None,
        filter_relevant: bool = True,
        output_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Exécute la pipeline complète d'analyse sentimentale.

        Parameters
        ----------
        dataset_name : str
            Dataset Hugging Face à charger
        split : str
            Split du dataset
        max_rows : int, optional
            Nombre max de lignes
        filter_relevant : bool
            Si True, filtre les textes pertinents DJIA uniquement
        output_path : str, optional
            Chemin de sauvegarde CSV (défaut: sentiment_scores.csv)

        Returns
        -------
        pd.DataFrame
            Colonnes: ['text', 'original_label', 'finbert_label',
                       'confidence', 'sentiment_score', 'is_djia_relevant']
        """
        print("=" * 70)
        print("🚀 TrendSens AI — Pipeline d'Analyse Sentimentale")
        print("=" * 70)

        # 1. Charger le dataset
        print(f"\n📥 Chargement du dataset : {dataset_name}")
        df = load_hf_dataset(dataset_name, split=split, max_rows=max_rows)
        print(f"   ✅ {len(df)} textes chargés")

        # 2. Nettoyer les textes
        print(f"\n🧹 Nettoyage des textes...")
        df["text_clean"] = df["text"].apply(clean_tweet)
        df = df[df["text_clean"].str.len() > 10]  # Filtrer les textes trop courts
        print(f"   ✅ {len(df)} textes après nettoyage")

        # 3. Filtrer la pertinence DJIA
        if filter_relevant:
            print(f"\n🎯 Filtrage des textes pertinents DJIA...")
            relevance = filter_djia_relevant(df["text_clean"].tolist())
            df["is_djia_relevant"] = [r[1] for r in relevance]
            n_relevant = df["is_djia_relevant"].sum()
            print(f"   ✅ {n_relevant}/{len(df)} textes pertinents au DJIA")
        else:
            df["is_djia_relevant"] = True

        # 4. Analyser le sentiment avec FinBERT
        print(f"\n🤖 Analyse sentimentale FinBERT...")
        texts_to_analyze = df["text_clean"].tolist()
        results = self.analyzer.analyze_batch(texts_to_analyze)

        df["finbert_label"] = [r["label"] for r in results]
        df["confidence"] = [r["score"] for r in results]
        df["sentiment_score"] = [r["sentiment_score"] for r in results]
        df["prob_positive"] = [r["probabilities"]["positive"] for r in results]
        df["prob_negative"] = [r["probabilities"]["negative"] for r in results]
        df["prob_neutral"] = [r["probabilities"]["neutral"] for r in results]

        print(f"   ✅ {len(df)} textes analysés")

        # 5. Statistiques
        self._print_stats(df)

        # 6. Sauvegarder
        save_path = output_path or OUTPUT_CSV
        self.save_scores(df, save_path)

        return df

    # ── Démonstration rapide ─────────────────────────────────────────────────
    def demo_analysis(self) -> dict:
        """
        Démonstration rapide avec des phrases financières prédéfinies.
        Utile pour vérifier que le modèle fonctionne correctement.
        """
        demo_texts = [
            # Positifs attendus
            "Dow Jones surges 800 points as tech stocks rally on AI optimism",
            "Apple reports record-breaking revenue, exceeding Wall Street expectations",
            "Federal Reserve signals rate cuts ahead, boosting investor confidence",
            "JPMorgan Chase posts 25% profit growth in Q4 2024",
            "Boeing secures $20 billion defense contract, shares soar",

            # Négatifs attendus
            "Market crashes as unemployment surges to 6%, recession fears grow",
            "Trade war escalates: new tariffs on Chinese goods hit Dow components",
            "Goldman Sachs warns of impending market correction",
            "DJIA plunges 1000 points in worst day since pandemic",
            "Inflation hits 5-year high, Fed under pressure to raise rates",

            # Neutres attendus
            "Federal Reserve holds rates steady as expected, markets wait",
            "Dow Jones opens flat ahead of key economic data release",
            "Quarterly earnings season kicks off with mixed results",
            "Analysts divided on market direction for 2025",
            "Trading volume remains average as investors await FOMC minutes",
        ]

        print("=" * 70)
        print("🧪 DÉMONSTRATION — Analyse Sentimentale FinBERT")
        print("=" * 70)

        results = self.analyzer.analyze_batch(demo_texts)

        categories = {
            "🟢 POSITIFS attendus": (demo_texts[:5], results[:5]),
            "🔴 NÉGATIFS attendus": (demo_texts[5:10], results[5:10]),
            "⚪ NEUTRES attendus": (demo_texts[10:], results[10:]),
        }

        for cat_name, (texts, res) in categories.items():
            print(f"\n{cat_name}:")
            print("─" * 65)
            for text, r in zip(texts, res):
                emoji = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}[r["label"]]
                print(f"  {emoji} [{r['label']:>8}] (score: {r['sentiment_score']:+.3f}, "
                      f"conf: {r['score']:.2f})")
                print(f"     {text[:75]}")

        # Agrégation globale
        agg = DJIASentimentAnalyzer.compute_aggregate_score(results)

        print(f"\n{'=' * 70}")
        print(f"📊 SCORE AGRÉGÉ GLOBAL")
        print(f"   Score moyen    : {agg['mean_score']:+.4f}")
        print(f"   Score pondéré  : {agg['weighted_score']:+.4f}")
        print(f"   Répartition    : 🟢 {agg['positive_ratio']:.0%}  "
              f"🔴 {agg['negative_ratio']:.0%}  "
              f"⚪ {agg['neutral_ratio']:.0%}")

        return {
            "texts": demo_texts,
            "results": results,
            "aggregate": agg,
        }

    # ── Sauvegarde CSV ───────────────────────────────────────────────────────
    @staticmethod
    def save_scores(df: pd.DataFrame, path: str = OUTPUT_CSV):
        """Sauvegarde les scores de sentiment en CSV."""
        cols = [
            "text_clean", "finbert_label", "confidence",
            "sentiment_score", "prob_positive", "prob_negative",
            "prob_neutral", "is_djia_relevant",
        ]
        # Ne garder que les colonnes qui existent
        cols = [c for c in cols if c in df.columns]

        # Ajouter la colonne label originale si elle existe
        if "label_name" in df.columns:
            cols = ["label_name"] + cols

        df[cols].to_csv(path, index=False, encoding="utf-8")
        print(f"\n💾 Scores sauvegardés dans : {path}")

    # ── Helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _print_stats(df: pd.DataFrame):
        """Affiche des statistiques sur les résultats."""
        total = len(df)
        relevant = df["is_djia_relevant"].sum() if "is_djia_relevant" in df.columns else total

        print(f"\n{'─' * 70}")
        print(f"📊 STATISTIQUES")
        print(f"{'─' * 70}")
        print(f"   Total analysé        : {total}")
        print(f"   Pertinents DJIA      : {relevant}")

        label_dist = df["finbert_label"].value_counts()
        print(f"\n   Distribution FinBERT :")
        for label, count in label_dist.items():
            emoji = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}.get(label, "  ")
            pct = count / total * 100
            bar = "█" * int(pct / 2)
            print(f"     {emoji} {label:>8} : {count:>5} ({pct:5.1f}%) {bar}")

        mean_score = df["sentiment_score"].mean()
        std_score = df["sentiment_score"].std()
        print(f"\n   Score de sentiment :")
        print(f"     Moyenne : {mean_score:+.4f}")
        print(f"     Écart   : {std_score:.4f}")

        # Comparaison avec les labels originaux si disponibles
        if "label_name" in df.columns and df["label_name"].iloc[0] != "unknown":
            match = (df["finbert_label"] == df["label_name"]).mean()
            print(f"\n   📐 Concordance FinBERT vs labels originaux : {match:.1%}")


# ─────────────────────────────────────────────────────────────────────────────
# Point d'entrée
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    pipeline = SentimentPipeline()

    # Démonstration rapide avec des phrases prédéfinies
    print("\n" + "=" * 70)
    print(" PHASE 1 : Démonstration avec des phrases prédéfinies")
    print("=" * 70)
    demo = pipeline.demo_analysis()

    # Analyse du dataset Hugging Face (100 premiers tweets)
    print("\n\n" + "=" * 70)
    print(" PHASE 2 : Analyse du dataset twitter-financial-news-sentiment")
    print("=" * 70)
    try:
        df = pipeline.run(
            dataset_name="zeroshot/twitter-financial-news-sentiment",
            max_rows=200,
            filter_relevant=False,  # Garder tout pour le premier test
        )
        print(f"\n✅ Pipeline terminée. {len(df)} textes analysés.")
    except Exception as e:
        print(f"\n⚠️  Erreur dataset HF (connexion?) : {e}")
        print("   La démo avec les phrases prédéfinies a fonctionné.")

    print("\n✅ Toutes les phases sont terminées !")
