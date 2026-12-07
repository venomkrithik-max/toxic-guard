"""
train.py
--------
Fine-tunes a multi-task transformer: one shared encoder, two heads —
  - toxicity_head: 6 sigmoid outputs (multi-label: toxic, severe_toxic,
    obscene, threat, insult, identity_hate) -> trained on Jigsaw
  - emotion_head: 7 softmax outputs (anger, disgust, fear, joy, neutral,
    sadness, surprise) -> trained on GoEmotions (collapsed to Ekman-ish set)

This is the script you actually run locally on your M4 to produce the
checkpoint that model.py loads when USE_FINE_TUNED = True.

Expected input files (adjust paths below):
  data/jigsaw_train.csv   columns: comment_text, toxic, severe_toxic,
                           obscene, threat, insult, identity_hate
  data/goemotions_train.csv  columns: text, emotion_label (already mapped
                           to one of EMOTION_LABELS)

Usage:
  pip install -r requirements.txt
  pip install iterative-stratification pandas
  python train.py
"""

import os
import json
import random
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("train")

# ----------------------------------------------------------------------
# CONFIG — tune these, and record whatever you actually used in your report
# ----------------------------------------------------------------------
SEED = 42
BASE_MODEL = "roberta-base"          # swap to "GroNLP/hateBERT" to compare, per the plan
MAX_LEN = 128
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2
EPOCHS = 5
LR = 2e-5
WARMUP_RATIO = 0.1
EMOTION_LOSS_WEIGHT = 0.4            # lambda in L = L_tox + lambda * L_emotion
EARLY_STOPPING_PATIENCE = 2
OUTPUT_DIR = "checkpoints/best"

TOXICITY_LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

DEVICE = torch.device("mps") if torch.backends.mps.is_available() else (
    torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


set_seed(SEED)


# ----------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------
class ToxicEmotionDataset(Dataset):
    """
    Each row can have EITHER toxicity labels OR an emotion label (since
    Jigsaw and GoEmotions are separate corpora). We mask the missing task's
    loss per-sample rather than requiring both labels on every row —
    this is the standard way to train a multi-task model on
    task-disjoint datasets.
    """

    def __init__(self, texts, tox_labels, emotion_labels, tokenizer, max_len):
        self.texts = texts
        self.tox_labels = tox_labels    # None or np.array(6,) per row
        self.emotion_labels = emotion_labels  # None or int per row
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}

        tox = self.tox_labels[idx]
        item["tox_labels"] = torch.tensor(tox, dtype=torch.float) if tox is not None else torch.full((6,), -1.0)
        item["has_tox"] = torch.tensor(1.0 if tox is not None else 0.0)

        emo = self.emotion_labels[idx]
        item["emotion_label"] = torch.tensor(emo if emo is not None else -1, dtype=torch.long)
        item["has_emotion"] = torch.tensor(1.0 if emo is not None else 0.0)

        return item


def load_data(tokenizer):
    jigsaw_path = "data/jigsaw_train.csv"
    goemotions_path = "data/goemotions_train.csv"

    texts, tox_labels, emotion_labels = [], [], []

    if os.path.exists(jigsaw_path):
        df = pd.read_csv(jigsaw_path)
        for _, row in df.iterrows():
            texts.append(str(row["comment_text"]))
            tox_labels.append(row[TOXICITY_LABELS].values.astype(float))
            emotion_labels.append(None)
        logger.info(f"Loaded {len(df)} Jigsaw rows")
    else:
        logger.warning(f"{jigsaw_path} not found — skipping toxicity data. "
                        f"Download the Jigsaw Toxic Comment Classification dataset from Kaggle.")

    if os.path.exists(goemotions_path):
        df = pd.read_csv(goemotions_path)
        for _, row in df.iterrows():
            texts.append(str(row["text"]))
            tox_labels.append(None)
            emotion_labels.append(EMOTION_LABELS.index(row["emotion_label"]))
        logger.info(f"Loaded {len(df)} GoEmotions rows")
    else:
        logger.warning(f"{goemotions_path} not found — skipping emotion data. "
                        f"Download GoEmotions and map its 27 labels to {EMOTION_LABELS}.")

    if not texts:
        raise FileNotFoundError(
            "No training data found. Place jigsaw_train.csv and/or "
            "goemotions_train.csv under data/ before running train.py."
        )

    # simple 80/10/10 split; for the real run use iterative-stratification
    # on the toxicity subset specifically (see project plan, Section 2)
    n = len(texts)
    idx = list(range(n))
    random.shuffle(idx)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)
    splits = {
        "train": idx[:train_end],
        "val": idx[train_end:val_end],
        "test": idx[val_end:],
    }

    def subset(split_idx):
        return (
            [texts[i] for i in split_idx],
            [tox_labels[i] for i in split_idx],
            [emotion_labels[i] for i in split_idx],
        )

    datasets = {}
    for split, split_idx in splits.items():
        t, tox, emo = subset(split_idx)
        datasets[split] = ToxicEmotionDataset(t, tox, emo, tokenizer, MAX_LEN)
    return datasets


# ----------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------
class MultiTaskModel(nn.Module):
    def __init__(self, base_model_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.toxicity_head = nn.Linear(hidden, len(TOXICITY_LABELS))
        self.emotion_head = nn.Linear(hidden, len(EMOTION_LABELS))

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0]  # [CLS]-equivalent token
        pooled = self.dropout(pooled)
        return self.toxicity_head(pooled), self.emotion_head(pooled)


# ----------------------------------------------------------------------
# TRAIN / EVAL LOOPS
# ----------------------------------------------------------------------
def compute_pos_weight(dataset):
    """Inverse-frequency class weights for the toxicity BCE loss."""
    labels = np.array([l for l in dataset.tox_labels if l is not None])
    if len(labels) == 0:
        return torch.ones(len(TOXICITY_LABELS))
    pos_counts = labels.sum(axis=0)
    total = len(labels)
    weights = total / (2 * np.clip(pos_counts, 1, None))
    return torch.tensor(weights, dtype=torch.float)


def run_epoch(model, loader, tox_loss_fn, emo_loss_fn, optimizer=None, scheduler=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_tox_preds, all_tox_true = [], []

    for step, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(DEVICE)
        attn = batch["attention_mask"].to(DEVICE)
        tox_labels = batch["tox_labels"].to(DEVICE)
        has_tox = batch["has_tox"].to(DEVICE)
        emotion_label = batch["emotion_label"].to(DEVICE)
        has_emotion = batch["has_emotion"].to(DEVICE)

        with torch.set_grad_enabled(is_train):
            tox_logits, emo_logits = model(input_ids, attn)

            tox_mask = has_tox.bool()
            if tox_mask.any():
                tox_loss = tox_loss_fn(tox_logits[tox_mask], tox_labels[tox_mask])
            else:
                tox_loss = torch.tensor(0.0, device=DEVICE)

            emo_mask = has_emotion.bool()
            if emo_mask.any():
                emo_loss = emo_loss_fn(emo_logits[emo_mask], emotion_label[emo_mask])
            else:
                emo_loss = torch.tensor(0.0, device=DEVICE)

            loss = tox_loss + EMOTION_LOSS_WEIGHT * emo_loss

            if is_train:
                loss = loss / GRAD_ACCUM_STEPS
                loss.backward()
                if (step + 1) % GRAD_ACCUM_STEPS == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

        total_loss += loss.item() * (GRAD_ACCUM_STEPS if is_train else 1)

        if tox_mask.any():
            probs = torch.sigmoid(tox_logits[tox_mask]).detach().cpu().numpy()
            all_tox_preds.append(probs)
            all_tox_true.append(tox_labels[tox_mask].cpu().numpy())

    avg_loss = total_loss / max(len(loader), 1)

    metrics = {"loss": avg_loss}
    if all_tox_preds:
        preds = np.vstack(all_tox_preds)
        true = np.vstack(all_tox_true)
        binary_preds = (preds >= 0.5).astype(int)
        metrics["macro_f1"] = f1_score(true, binary_preds, average="macro", zero_division=0)
        try:
            metrics["macro_roc_auc"] = roc_auc_score(true, preds, average="macro")
            metrics["macro_pr_auc"] = average_precision_score(true, preds, average="macro")
        except ValueError:
            pass  # happens if a class has only one label present in a small batch

    return metrics


def main():
    logger.info(f"Training on device: {DEVICE}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    datasets = load_data(tokenizer)

    train_loader = DataLoader(datasets["train"], batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(datasets["val"], batch_size=BATCH_SIZE)
    test_loader = DataLoader(datasets["test"], batch_size=BATCH_SIZE)

    model = MultiTaskModel(BASE_MODEL).to(DEVICE)

    pos_weight = compute_pos_weight(datasets["train"]).to(DEVICE)
    tox_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    emo_loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(WARMUP_RATIO * total_steps),
        num_training_steps=total_steps,
    )

    best_f1 = -1
    patience_counter = 0
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        train_metrics = run_epoch(model, train_loader, tox_loss_fn, emo_loss_fn, optimizer, scheduler)
        val_metrics = run_epoch(model, val_loader, tox_loss_fn, emo_loss_fn)

        logger.info(f"Epoch {epoch} | train_loss={train_metrics['loss']:.4f} "
                    f"| val_loss={val_metrics['loss']:.4f} "
                    f"| val_macro_f1={val_metrics.get('macro_f1', float('nan')):.4f} "
                    f"| val_pr_auc={val_metrics.get('macro_pr_auc', float('nan')):.4f}")

        current_f1 = val_metrics.get("macro_f1", -1)
        if current_f1 > best_f1:
            best_f1 = current_f1
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "model.pt"))
            tokenizer.save_pretrained(OUTPUT_DIR)
            with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
                json.dump({
                    "base_model": BASE_MODEL, "max_len": MAX_LEN,
                    "toxicity_labels": TOXICITY_LABELS, "emotion_labels": EMOTION_LABELS,
                    "val_macro_f1": best_f1, "seed": SEED,
                }, f, indent=2)
            logger.info(f"  -> new best checkpoint saved (macro_f1={best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                logger.info("Early stopping triggered.")
                break

    logger.info("Running final evaluation on held-out test set...")
    test_metrics = run_epoch(model, test_loader, tox_loss_fn, emo_loss_fn)
    logger.info(f"TEST metrics: {test_metrics}")
    with open(os.path.join(OUTPUT_DIR, "test_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)


if __name__ == "__main__":
    main()
