"""
DJIA FinBERT Fine-tuning — GPU Script
Exécute le fine-tuning FinBERT sur GPU puis évalue.
"""
from __future__ import annotations
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import random
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset, Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# ── Config ───────────────────────────────────────────────────────────────────
DEVICE = "cuda"
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
FINETUNED_PATH = MODELS_DIR / "finbert_djia_finetuned" / "best"
BASE_MODEL = "ProsusAI/finbert"

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

print(f"PyTorch {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print()

# ── Datasets ─────────────────────────────────────────────────────────────────
def load_twitter_financial():
    print("Chargement Twitter Financial News...")
    ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
    frames = [split.to_pandas() for split in ds.values()]
    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["label"].map({0: 0, 1: 2, 2: 1})
    df["source"] = "twitter_financial"
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    print(f"  -> {len(df)} tweets")
    return df[["text", "label", "source"]]

def load_nickmuchi():
    print("Chargement nickmuchi/financial-classification...")
    ds = load_dataset("nickmuchi/financial-classification")
    frames = [split.to_pandas() for split in ds.values()]
    df = pd.concat(frames, ignore_index=True)
    text_col = next((c for c in df.columns if "text" in c.lower() or "sentence" in c.lower()), df.columns[0])
    label_col = next((c for c in df.columns if "label" in c.lower() or "sentiment" in c.lower()), df.columns[1])
    df = df.rename(columns={text_col: "text", label_col: "label"})
    if df["label"].dtype == object:
        smap = {"negative": 0, "neutral": 1, "positive": 2, "bearish": 0, "bullish": 2}
        df["label"] = df["label"].str.lower().map(smap)
    else:
        df["label"] = df["label"].map({0: 0, 1: 2, 2: 1})
    df["source"] = "financial_classification"
    df = df.dropna(subset=["label", "text"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1, 2])]
    print(f"  -> {len(df)} textes")
    return df[["text", "label", "source"]]

print("=" * 60)
print("ÉTAPE 1 : Chargement des datasets")
print("=" * 60)
df_tw = load_twitter_financial()
df_cl = load_nickmuchi()
df = pd.concat([df_tw, df_cl], ignore_index=True)
df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"])
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"].str.len() > 5].reset_index(drop=True)
print(f"Total combiné : {len(df)} samples")
print(f"Distribution : {df['label'].value_counts().sort_index().to_dict()}")

df_trainval, df_test = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)
df_train, df_val = train_test_split(df_trainval, test_size=0.10/0.85, stratify=df_trainval["label"], random_state=42)
print(f"Splits : train={len(df_train)} | val={len(df_val)} | test={len(df_test)}")

dataset_dict = DatasetDict({
    "train": Dataset.from_pandas(df_train, preserve_index=False),
    "validation": Dataset.from_pandas(df_val, preserve_index=False),
    "test": Dataset.from_pandas(df_test, preserve_index=False),
})

# ── Fine-tuning ──────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("ÉTAPE 2 : Fine-tuning FinBERT sur GPU")
print("=" * 60)

if FINETUNED_PATH.exists():
    print(f"Modèle déjà entraîné : {FINETUNED_PATH}")
    print("Supprimez ce dossier pour relancer.")
else:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128, padding=False)

    tokenized = dataset_dict.map(tokenize_fn, batched=True, remove_columns=["text", "source"])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
            "f1_weighted": f1_score(labels, preds, average="weighted"),
        }

    output_path = MODELS_DIR / "finbert_djia_finetuned"
    output_path.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        fp16=False,
        dataloader_num_workers=0,
        seed=42,
        use_cpu=False,
        optim="adamw_torch",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print(f"GPU : {torch.cuda.get_device_name(0)}")
    print(f"Epochs : 4 | Batch : 16 | LR : 2e-5")
    print(f"Training...")
    torch.cuda.empty_cache()
    trainer.train()

    print("\nÉvaluation sur test set...")
    test_results = trainer.evaluate(tokenized["test"])
    for k, v in test_results.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")

    best_path = output_path / "best"
    trainer.save_model(str(best_path))
    tokenizer.save_pretrained(str(best_path))
    print(f"\nModèle sauvegardé : {best_path}")
    print(f"VRAM peak : {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")

# ── Évaluation ───────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("ÉTAPE 3 : Évaluation")
print("=" * 60)

@dataclass
class SentimentResult:
    label: str
    label_id: int
    score: float
    positive: float
    negative: float
    neutral: float
    compound: float

class FinBERTEval:
    def __init__(self, model_path, device=DEVICE):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
        self.model.eval()
        self._id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def predict(self, texts, batch_size=32):
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc = self.tokenizer(batch, truncation=True, max_length=512, padding=True, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.model(**enc).logits
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            for prob_row in probs:
                pm = {self._id2label[i].lower(): float(p) for i, p in enumerate(prob_row)}
                pos, neg, neu = pm.get("positive",0), pm.get("negative",0), pm.get("neutral",0)
                best = max(pm, key=pm.get)
                results.append(SentimentResult(
                    label=best, label_id=LABEL2ID[best], score=pm[best],
                    positive=pos, negative=neg, neutral=neu, compound=pos-neg
                ))
        return results

test_texts = list(dataset_dict["test"]["text"])
true_labels = list(dataset_dict["test"]["label"])
LABEL_NAMES = ["negative", "neutral", "positive"]

# Base model
print("\n--- FinBERT Base ---")
eval_base = FinBERTEval(BASE_MODEL)
res_base = eval_base.predict(test_texts)
preds_base = [r.label_id for r in res_base]
print(f"Accuracy: {accuracy_score(true_labels, preds_base):.4f}")
print(f"F1 macro: {f1_score(true_labels, preds_base, average='macro'):.4f}")
print(classification_report(true_labels, preds_base, target_names=LABEL_NAMES))

# Fine-tuned model
if FINETUNED_PATH.exists():
    print("\n--- FinBERT Fine-tuned ---")
    eval_ft = FinBERTEval(str(FINETUNED_PATH))
    res_ft = eval_ft.predict(test_texts)
    preds_ft = [r.label_id for r in res_ft]
    print(f"Accuracy: {accuracy_score(true_labels, preds_ft):.4f}")
    print(f"F1 macro: {f1_score(true_labels, preds_ft, average='macro'):.4f}")
    print(classification_report(true_labels, preds_ft, target_names=LABEL_NAMES))

print("\n" + "=" * 60)
print("TERMINÉ !")
print("=" * 60)
