"""
sentiment_model.py — Analyse sentimentale financière via FinBERT

Module principal qui encapsule le pipeline FinBERT (ProsusAI/finbert)
pour l'analyse de sentiment de textes financiers liés au DJIA.

Classes exposées :
    DJIASentimentAnalyzer  — wrapper autour du modèle FinBERT
"""

import logging
from functools import lru_cache
from typing import Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
MODEL_NAME = "ProsusAI/finbert"
LABELS = ["positive", "negative", "neutral"]
MAX_LENGTH = 512          # Longueur max en tokens
BATCH_SIZE = 32           # Taille de batch pour l'inférence

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Classe principale
# ─────────────────────────────────────────────────────────────────────────────
class DJIASentimentAnalyzer:
    """
    Analyseur de sentiment financier basé sur FinBERT.

    Usage:
        analyzer = DJIASentimentAnalyzer()
        result = analyzer.analyze("The Dow Jones hit an all-time high today")
        # → {'label': 'positive', 'score': 0.94, 'probabilities': {...}}
    """

    def __init__(self, model_name: str = MODEL_NAME, device: Optional[str] = None):
        """
        Initialise le modèle FinBERT.

        Parameters
        ----------
        model_name : str
            Nom du modèle Hugging Face (défaut: ProsusAI/finbert)
        device : str, optional
            'cuda', 'cpu', ou None (auto-detect)
        """
        self.model_name = model_name

        # Auto-detect GPU
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Chargement de FinBERT ({model_name}) sur {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        logger.info("FinBERT chargé avec succès.")

    # ── Analyse d'un texte unique ────────────────────────────────────────────
    def analyze(self, text: str) -> dict:
        """
        Analyse le sentiment d'un texte financier.

        Parameters
        ----------
        text : str
            Texte à analyser (tweet, titre de news, etc.)

        Returns
        -------
        dict
            {
                'label': 'positive' | 'negative' | 'neutral',
                'score': float,          # confiance du label dominant (0-1)
                'probabilities': {       # probabilités softmax pour chaque classe
                    'positive': float,
                    'negative': float,
                    'neutral': float
                },
                'sentiment_score': float  # score pondéré entre -1.0 et +1.0
            }
        """
        if not text or not text.strip():
            return self._empty_result()

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

        probs_np = probs.cpu().numpy()[0]
        label_idx = int(np.argmax(probs_np))
        label = LABELS[label_idx]

        probabilities = {LABELS[i]: float(probs_np[i]) for i in range(len(LABELS))}

        # Score pondéré : positive contribue +1, negative contribue -1
        sentiment_score = float(probabilities["positive"] - probabilities["negative"])

        return {
            "label": label,
            "score": float(probs_np[label_idx]),
            "probabilities": probabilities,
            "sentiment_score": sentiment_score,
        }

    # ── Analyse par lots ─────────────────────────────────────────────────────
    def analyze_batch(self, texts: list[str], batch_size: int = BATCH_SIZE) -> list[dict]:
        """
        Analyse le sentiment d'une liste de textes.

        Parameters
        ----------
        texts : list[str]
            Liste de textes à analyser
        batch_size : int
            Taille des mini-batches

        Returns
        -------
        list[dict]
            Liste de résultats (même format que analyze())
        """
        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            # Filtrer les textes vides
            valid = [(j, t) for j, t in enumerate(batch) if t and t.strip()]
            if not valid:
                results.extend([self._empty_result()] * len(batch))
                continue

            indices, valid_texts = zip(*valid)

            inputs = self.tokenizer(
                list(valid_texts),
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

            probs_np = probs.cpu().numpy()

            # Remettre les résultats dans l'ordre original
            batch_results = [self._empty_result()] * len(batch)
            for k, idx in enumerate(indices):
                label_idx = int(np.argmax(probs_np[k]))
                probabilities = {LABELS[l]: float(probs_np[k][l]) for l in range(len(LABELS))}
                batch_results[idx] = {
                    "label": LABELS[label_idx],
                    "score": float(probs_np[k][label_idx]),
                    "probabilities": probabilities,
                    "sentiment_score": float(
                        probabilities["positive"] - probabilities["negative"]
                    ),
                }

            results.extend(batch_results)

        return results

    # ── Score agrégé ─────────────────────────────────────────────────────────
    @staticmethod
    def compute_aggregate_score(results: list[dict]) -> dict:
        """
        Calcule un score de sentiment agrégé à partir de plusieurs analyses.

        Parameters
        ----------
        results : list[dict]
            Résultats de analyze() ou analyze_batch()

        Returns
        -------
        dict
            {
                'mean_score': float,      # score moyen (-1.0 à +1.0)
                'weighted_score': float,  # pondéré par la confiance
                'positive_ratio': float,  # % de textes positifs
                'negative_ratio': float,  # % de textes négatifs
                'neutral_ratio': float,   # % de textes neutres
                'total_count': int,
                'label_counts': dict
            }
        """
        if not results:
            return {
                "mean_score": 0.0,
                "weighted_score": 0.0,
                "positive_ratio": 0.0,
                "negative_ratio": 0.0,
                "neutral_ratio": 0.0,
                "total_count": 0,
                "label_counts": {"positive": 0, "negative": 0, "neutral": 0},
            }

        scores = [r["sentiment_score"] for r in results]
        confidences = [r["score"] for r in results]
        labels = [r["label"] for r in results]

        total = len(results)
        label_counts = {
            "positive": labels.count("positive"),
            "negative": labels.count("negative"),
            "neutral": labels.count("neutral"),
        }

        # Score pondéré par la confiance
        weighted = sum(s * c for s, c in zip(scores, confidences))
        total_conf = sum(confidences)
        weighted_score = weighted / total_conf if total_conf > 0 else 0.0

        return {
            "mean_score": float(np.mean(scores)),
            "weighted_score": float(weighted_score),
            "positive_ratio": label_counts["positive"] / total,
            "negative_ratio": label_counts["negative"] / total,
            "neutral_ratio": label_counts["neutral"] / total,
            "total_count": total,
            "label_counts": label_counts,
        }

    # ── Helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _empty_result() -> dict:
        return {
            "label": "neutral",
            "score": 0.0,
            "probabilities": {"positive": 0.0, "negative": 0.0, "neutral": 1.0},
            "sentiment_score": 0.0,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Singleton (chargement unique du modèle)
# ─────────────────────────────────────────────────────────────────────────────
_analyzer_instance: Optional[DJIASentimentAnalyzer] = None


def get_analyzer() -> DJIASentimentAnalyzer:
    """Retourne une instance singleton du DJIASentimentAnalyzer."""
    global _analyzer_instance
    if _analyzer_instance is None:
        _analyzer_instance = DJIASentimentAnalyzer()
    return _analyzer_instance


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🔄 Chargement de FinBERT...")
    analyzer = DJIASentimentAnalyzer()

    test_texts = [
        "The Dow Jones Industrial Average surged 500 points today on strong earnings",
        "Markets crashed as recession fears intensify amid rising unemployment",
        "Federal Reserve holds interest rates steady, markets remain cautious",
        "Apple reports record quarterly revenue, beating analyst expectations",
        "Trade war escalates as new tariffs are announced on major imports",
        "Goldman Sachs upgrades DJIA outlook to bullish for 2025",
        "Unemployment claims rise sharply, casting doubt on economic recovery",
        "Boeing secures major contract worth $10 billion with international airline",
        "Market volatility increases amid geopolitical tensions in the Middle East",
        "JPMorgan announces strong Q4 results with 15% profit growth",
    ]

    print(f"\n📊 Analyse de {len(test_texts)} textes financiers :\n")
    print(f"{'─' * 90}")

    results = analyzer.analyze_batch(test_texts)

    for text, result in zip(test_texts, results):
        emoji = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}[result["label"]]
        print(f"  {emoji} [{result['label']:>8}] (conf: {result['score']:.2f}, "
              f"score: {result['sentiment_score']:+.3f})")
        print(f"     → {text[:80]}...")
        print()

    # Agrégation
    agg = DJIASentimentAnalyzer.compute_aggregate_score(results)
    print(f"{'─' * 90}")
    print(f"📈 SCORE AGRÉGÉ")
    print(f"   Score moyen    : {agg['mean_score']:+.3f}")
    print(f"   Score pondéré  : {agg['weighted_score']:+.3f}")
    print(f"   Positifs       : {agg['positive_ratio']:.0%}")
    print(f"   Négatifs       : {agg['negative_ratio']:.0%}")
    print(f"   Neutres        : {agg['neutral_ratio']:.0%}")
    print(f"   Total analysés : {agg['total_count']}")
