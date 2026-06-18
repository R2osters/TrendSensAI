"""
train_sentiment.py — Fine-tuning de FinBERT sur des données financières

Script pour fine-tuner FinBERT sur le dataset twitter-financial-news-sentiment
afin d'améliorer les performances sur les tweets liés au DJIA.

Usage :
    python train_sentiment.py                   # Entraînement par défaut
    python train_sentiment.py --epochs 5        # 5 époques
    python train_sentiment.py --eval-only       # Évaluation seulement
"""

import os
import argparse
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sentiment_data import load_hf_dataset, clean_tweet

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "ProsusAI/finbert"
SAVE_DIR = os.path.join(BASE_DIR, "models", "finbert-djia")
MAX_LENGTH = 128
LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
LABEL_NAMES = ["negative", "neutral", "positive"]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset PyTorch
# ─────────────────────────────────────────────────────────────────────────────
class FinancialTweetDataset(Dataset):
    """Dataset PyTorch pour les tweets financiers."""

    def __init__(self, texts: list, labels: list, tokenizer, max_length: int = MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label": torch.tensor(label, dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Chargement et préparation des données
# ─────────────────────────────────────────────────────────────────────────────
def prepare_data(max_rows=None):
    """
    Charge et prépare les données pour l'entraînement.
    Split : 80% train, 10% val, 10% test.
    """
    print("📥 Chargement du dataset...")
    df = load_hf_dataset(
        "zeroshot/twitter-financial-news-sentiment",
        split="train",
        max_rows=max_rows,
    )

    # Nettoyage
    df["text_clean"] = df["text"].apply(clean_tweet)
    df = df[df["text_clean"].str.len() > 5].reset_index(drop=True)

    # Mapper les labels
    df["label_id"] = df["label_name"].map(LABEL_MAP)
    df = df[df["label_id"].notna()].reset_index(drop=True)
    df["label_id"] = df["label_id"].astype(int)

    print(f"   ✅ {len(df)} échantillons après nettoyage")
    print(f"   Distribution : {df['label_name'].value_counts().to_dict()}")

    # Split stratifié
    from sklearn.model_selection import train_test_split

    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label_id"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=42, stratify=temp_df["label_id"]
    )

    print(f"   Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    return train_df, val_df, test_df


# ─────────────────────────────────────────────────────────────────────────────
# Entraînement
# ─────────────────────────────────────────────────────────────────────────────
def train(
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_rows: int = None,
):
    """Entraîne (fine-tune) FinBERT sur le dataset financier."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device : {device}")

    # Données
    train_df, val_df, test_df = prepare_data(max_rows)

    # Tokenizer & Modèle
    print(f"\n🔄 Chargement de FinBERT ({MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3
    )
    model.to(device)

    # Datasets PyTorch
    train_dataset = FinancialTweetDataset(
        train_df["text_clean"].tolist(),
        train_df["label_id"].tolist(),
        tokenizer,
    )
    val_dataset = FinancialTweetDataset(
        val_df["text_clean"].tolist(),
        val_df["label_id"].tolist(),
        tokenizer,
    )
    test_dataset = FinancialTweetDataset(
        test_df["text_clean"].tolist(),
        test_df["label_id"].tolist(),
        tokenizer,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    # Optimiseur
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    # ── Boucle d'entraînement ────────────────────────────────────────────
    print(f"\n🏋️ Entraînement : {epochs} époques, batch_size={batch_size}")
    print("─" * 60)

    best_val_f1 = 0.0
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            preds = torch.argmax(outputs.logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if (batch_idx + 1) % 50 == 0:
                print(f"  Epoch {epoch+1}/{epochs} | "
                      f"Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {loss.item():.4f}")

        train_acc = correct / total
        avg_loss = total_loss / len(train_loader)

        # ── Validation ───────────────────────────────────
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, device)

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1,
        })

        print(f"\n  📊 Epoch {epoch+1}/{epochs}")
        print(f"     Train — Loss: {avg_loss:.4f} | Acc: {train_acc:.4f}")
        print(f"     Val   — Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f}")

        # Sauvegarder le meilleur modèle
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            os.makedirs(SAVE_DIR, exist_ok=True)
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)
            print(f"     💾 Meilleur modèle sauvegardé (F1={val_f1:.4f})")

        print()

    # ── Test final ───────────────────────────────────────────────────────
    print("=" * 60)
    print("📝 ÉVALUATION SUR LE JEU DE TEST")
    print("=" * 60)
    test_loss, test_acc, test_f1 = evaluate(model, test_loader, device, detailed=True)
    print(f"\n   Test — Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | F1: {test_f1:.4f}")

    # Sauvegarder l'historique
    history_df = pd.DataFrame(history)
    history_path = os.path.join(BASE_DIR, "training_history.csv")
    history_df.to_csv(history_path, index=False)
    print(f"\n💾 Historique sauvegardé dans : {history_path}")

    return model, tokenizer, history


# ─────────────────────────────────────────────────────────────────────────────
# Évaluation
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, dataloader, device, detailed=False):
    """Évalue le modèle sur un dataset."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()

            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")

    if detailed:
        print("\n   Classification Report:")
        print(classification_report(
            all_labels, all_preds,
            target_names=LABEL_NAMES,
            digits=4,
        ))
        print("   Confusion Matrix:")
        cm = confusion_matrix(all_labels, all_preds)
        print(f"   {cm}")

    return avg_loss, accuracy, f1


# ─────────────────────────────────────────────────────────────────────────────
# Point d'entrée
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune FinBERT pour le DJIA")
    parser.add_argument("--epochs", type=int, default=3, help="Nombre d'époques")
    parser.add_argument("--batch-size", type=int, default=16, help="Taille du batch")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max-rows", type=int, default=None, help="Max lignes dataset")
    parser.add_argument("--eval-only", action="store_true", help="Évaluation seulement")
    args = parser.parse_args()

    print("🚀 TrendSens AI — Fine-tuning FinBERT")
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    if args.eval_only:
        # Charger le modèle sauvegardé et évaluer
        if os.path.exists(SAVE_DIR):
            print(f"📂 Chargement du modèle depuis {SAVE_DIR}")
            tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
            model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)

            _, _, test_df = prepare_data(args.max_rows)
            test_dataset = FinancialTweetDataset(
                test_df["text_clean"].tolist(),
                test_df["label_id"].tolist(),
                tokenizer,
            )
            test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
            evaluate(model, test_loader, device, detailed=True)
        else:
            print(f"❌ Aucun modèle trouvé dans {SAVE_DIR}")
    else:
        train(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            max_rows=args.max_rows,
        )

    print("\n✅ Terminé !")
