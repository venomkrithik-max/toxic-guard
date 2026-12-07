# ToxicGuard — Emotion-Aware & Explainable Toxic Comment Filtering

Three components, one backend:

```
toxic-guard/
├── backend/          Flask API — model inference + occlusion-based word explanations
├── frontend/          Custom web console (served by Flask, no Streamlit)
├── extension/          Chrome extension — live moderation on real sites
└── training/          Multi-task fine-tuning script (toxicity + emotion)
```

---

## 1. Quick start (baseline models, no training needed)

This gets the full system running immediately using two public pretrained
models (`unitary/toxic-bert` + `j-hartmann/emotion-english-distilroberta-base`).
Good enough to demo the whole pipeline end-to-end while you run your own
fine-tuning in parallel.

```bash
cd backend
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

First run downloads both models (~700MB total) — takes a minute. Once you
see `Model ready.`, open **http://localhost:5000** — that's the web console.

## 2. Load the Chrome extension

1. Go to `chrome://extensions`
2. Enable **Developer mode** (top right)
3. Click **Load unpacked** → select the `extension/` folder
4. Pin the ToxicGuard icon. Open YouTube/Reddit/Twitter/Instagram and scroll
   a comment section — flagged comments get a badge within ~1-2 seconds.
5. Click a flagged badge to see the occlusion-based (leave-one-word-out) explanation inline.

Requires the Flask backend running on `localhost:5000` (Step 1). The popup
shows backend status and lets you toggle live moderation per tab.

## 3. Train your own fine-tuned multi-task model

The baseline models work but weren't trained by you — for your report and
for the actual accuracy numbers, run your own fine-tuning:

```bash
cd training
pip install pandas iterative-stratification
# download Jigsaw Toxic Comment Classification Challenge (Kaggle) into
# data/jigsaw_train.csv, and GoEmotions (mapped to 7 Ekman-style classes)
# into data/goemotions_train.csv — see load_data() docstring in train.py
python train.py
```

This trains a shared-encoder, two-head model (toxicity + emotion) with
early stopping, LR scheduling, class-weighted loss, and best-checkpoint
saving, per the full training pipeline in the project plan. The best
checkpoint lands in `training/checkpoints/best/`.

To make the API use it instead of the baseline models: open
`backend/model.py`, set `USE_FINE_TUNED = True`, and point `MODEL_DIR` at
`training/checkpoints/best`.

## 4. API reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/v1/health` | GET | Liveness + model version |
| `/api/v1/model/info` | GET | Label lists |
| `/api/v1/predict` | POST | `{text}` → toxicity + emotion + latency |
| `/api/v1/predict/batch` | POST | `{texts: [...]}` → list of results |
| `/api/v1/explain` | POST | `{text, label}` → occlusion-based word attribution + faithfulness score |

## 5. Known limitations (be upfront about these in your report/demo)

- Chrome extension selectors are DOM-based and will break if a platform
  redesigns its comment UI — standard trade-off for this approach, not a bug.
- Baseline models are English-centric; code-mixed text (e.g. Hinglish)
  degrades noticeably — documented in the real-world testing section of
  the project plan.
- `localhost:5000` is hardcoded in the extension for local development —
  before any real deployment, move this behind HTTPS and update
  `background.js` + `manifest.json` host permissions accordingly.

## 6. What's next

- Run `training/train.py` on the real datasets and drop the resulting
  metrics into your report's evaluation section.
- Run the bias/fairness subgroup-AUC check from the project plan (Section 5)
  using the identity-annotated Jigsaw Unintended Bias dataset.
- Record a demo video scrolling a real YouTube comment section with the
  extension active — this is the single highest-impact artifact for
  interviews.
