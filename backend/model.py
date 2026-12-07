"""
model.py
--------
Loads and wraps the toxicity + emotion models, and produces explanations.

Two operating modes:
1. BASELINE mode (default, works immediately): uses two publicly available
   pretrained models from Hugging Face so the whole pipeline runs end-to-end
   without you having to train anything first.
      - Toxicity: 'unitary/toxic-bert'  (multi-label: toxic, severe_toxic,
        obscene, threat, insult, identity_hate)
      - Emotion:  'j-hartmann/emotion-english-distilroberta-base'
        (anger, disgust, fear, joy, neutral, sadness, surprise)

2. FINE-TUNED mode: once you've run training/train.py on Jigsaw + GoEmotions
   and produced your own multi-task checkpoint, point MODEL_DIR at it and
   set USE_FINE_TUNED = True. The interface (predict()) stays identical, so
   nothing else in the app needs to change.

Run this file directly once (`python model.py`) to sanity-check it loads
and produces a prediction before wiring up the Flask app.
"""

import time
import logging
from functools import lru_cache

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("model")

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
USE_FINE_TUNED = False          # flip to True once you have your own checkpoint
MODEL_DIR = "training/checkpoints/best"  # only used if USE_FINE_TUNED = True

TOXICITY_MODEL_NAME = "unitary/toxic-bert"
EMOTION_MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

TOXICITY_LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

# Per-label thresholds. Start at 0.5 uniformly; once you have a validation
# set, tune these per-class (rare classes like 'threat' usually need a
# LOWER threshold to catch more true positives -- justify this in your
# report using your PR curves).
THRESHOLDS = {
    "toxic": 0.5,
    "severe_toxic": 0.5,
    "obscene": 0.5,
    "threat": 0.3,
    "insult": 0.5,
    "identity_hate": 0.3,
}

DEVICE = torch.device("mps") if torch.backends.mps.is_available() else (
    torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
)


class ToxicGuardModel:
    def __init__(self):
        logger.info(f"Loading models on device: {DEVICE}")
        t0 = time.time()

        if USE_FINE_TUNED:
            self.tox_tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            self.tox_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
            self.emotion_tokenizer = self.tox_tokenizer
            self.emotion_model = None  # multi-task head handles both, adapt predict() below
        else:
            self.tox_tokenizer = AutoTokenizer.from_pretrained(TOXICITY_MODEL_NAME)
            self.tox_model = AutoModelForSequenceClassification.from_pretrained(TOXICITY_MODEL_NAME)

            self.emotion_tokenizer = AutoTokenizer.from_pretrained(EMOTION_MODEL_NAME)
            self.emotion_model = AutoModelForSequenceClassification.from_pretrained(EMOTION_MODEL_NAME)

        self.tox_model.to(DEVICE).eval()
        if self.emotion_model is not None:
            self.emotion_model.to(DEVICE).eval()

        logger.info(f"Models loaded in {time.time() - t0:.2f}s")

    @torch.no_grad()
    def predict_toxicity(self, text: str):
        inputs = self.tox_tokenizer(
            text, return_tensors="pt", truncation=True, max_length=128, padding=True
        ).to(DEVICE)
        logits = self.tox_model(**inputs).logits
        probs = torch.sigmoid(logits).cpu().numpy()[0]

        # unitary/toxic-bert only outputs 6 labels in the same order as TOXICITY_LABELS
        result = {}
        for label, p in zip(TOXICITY_LABELS, probs):
            result[label] = {
                "probability": round(float(p), 4),
                "flagged": bool(p >= THRESHOLDS.get(label, 0.5)),
            }
        return result

    @torch.no_grad()
    def predict_emotion(self, text: str):
        inputs = self.emotion_tokenizer(
            text, return_tensors="pt", truncation=True, max_length=128, padding=True
        ).to(DEVICE)
        logits = self.emotion_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        labels = self.emotion_model.config.id2label
        scored = sorted(
            [(labels[i], float(p)) for i, p in enumerate(probs)],
            key=lambda x: -x[1],
        )
        return {
            "top_emotion": scored[0][0],
            "confidence": round(scored[0][1], 4),
            "distribution": {k: round(v, 4) for k, v in scored},
        }

    def predict(self, text: str):
        """Single entrypoint used by the API: returns toxicity + emotion together."""
        t0 = time.time()
        toxicity = self.predict_toxicity(text)
        emotion = self.predict_emotion(text)
        latency_ms = round((time.time() - t0) * 1000, 2)

        is_toxic = any(v["flagged"] for v in toxicity.values())

        return {
            "text": text,
            "is_toxic": is_toxic,
            "toxicity": toxicity,
            "emotion": emotion,
            "latency_ms": latency_ms,
        }


@lru_cache(maxsize=1)
def get_model() -> ToxicGuardModel:
    """Singleton loader so the model is only loaded once per process,
    not once per request. Import and call this from app.py."""
    return ToxicGuardModel()


if __name__ == "__main__":
    m = get_model()
    samples = [
        "You are a wonderful person, thank you for helping me!",
        "Shut up you absolute idiot, nobody wants you here.",
        "I will find you and make you regret this.",
    ]
    for s in samples:
        print("\nTEXT:", s)
        print(m.predict(s))
