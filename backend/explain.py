"""
explain.py
----------
Produces human-readable explanations for a toxicity prediction using
occlusion-based word attribution (leave-one-word-out).

Why occlusion instead of SHAP's KernelExplainer:
SHAP is the more famous method, but its PartitionExplainer relies on numba
JIT compilation internally, which has known, version-sensitive native
compatibility issues (numpy/numba/llvmlite ABI mismatches vary by platform
and Python version, especially on Apple Silicon). Occlusion-based
attribution needs zero extra native dependencies, is easier to explain
in an interview ("I remove each word and measure the probability drop"),
and gives you the faithfulness score for free -- the probability drop
IS the importance score, not something computed separately afterward.

This is a legitimate, widely-used explainability technique (sometimes
called "leave-one-out" or "occlusion" attribution) -- simpler than SHAP's
Shapley-value approximation, at the cost of not accounting for
interactions between words. Worth stating that trade-off explicitly in
your report.
"""

import torch
from model import get_model, TOXICITY_LABELS, DEVICE


def _prob_for_label(text: str, label: str) -> float:
    """Single forward pass, returns probability for one toxicity label."""
    m = get_model()
    label_idx = TOXICITY_LABELS.index(label)
    inputs = m.tox_tokenizer(
        text, return_tensors="pt", truncation=True, max_length=128, padding=True
    ).to(DEVICE)
    with torch.no_grad():
        logits = m.tox_model(**inputs).logits
    return float(torch.sigmoid(logits).cpu().numpy()[0][label_idx])


def explain(text: str, label: str = "toxic", top_k: int = 5):
    """
    Leave-one-word-out attribution: for each word, remove it and measure
    how much the target label's probability drops. Words whose removal
    drops the probability the most are the words most responsible for
    the flagged prediction.
    """
    words = text.split()
    if not words:
        return {
            "label": label, "original_probability": 0.0, "ablated_probability": 0.0,
            "faithfulness_drop": 0.0, "top_tokens": [], "flagged_phrase": "",
            "human_readable": "No text provided.",
        }

    original_prob = _prob_for_label(text, label)

    impacts = []
    for i in range(len(words)):
        ablated_text = " ".join(words[:i] + words[i + 1:])
        if not ablated_text.strip():
            ablated_prob = 0.0
        else:
            ablated_prob = _prob_for_label(ablated_text, label)
        impact = original_prob - ablated_prob  # positive = word increases toxicity
        impacts.append((words[i], impact, i))

    # rank by impact, keep top_k positive-impact words
    ranked = sorted(impacts, key=lambda x: -x[1])[:top_k]
    flagged = [w for w, imp, idx in ranked if imp > 0.01]

    # faithfulness check: remove ALL flagged words together, see total drop
    if flagged:
        flagged_indices = {idx for w, imp, idx in ranked if imp > 0.01}
        remaining = [w for i, w in enumerate(words) if i not in flagged_indices]
        ablated_all_text = " ".join(remaining)
        ablated_all_prob = _prob_for_label(ablated_all_text, label) if ablated_all_text.strip() else 0.0
    else:
        ablated_all_prob = original_prob

    faithfulness_drop = round(original_prob - ablated_all_prob, 4)

    return {
        "label": label,
        "original_probability": round(original_prob, 4),
        "ablated_probability": round(ablated_all_prob, 4),
        "faithfulness_drop": faithfulness_drop,
        "top_tokens": [
            {"token": w, "impact": round(imp, 4)} for w, imp, idx in ranked
        ],
        "flagged_phrase": " ".join(flagged),
        "human_readable": _to_sentence(label, original_prob, flagged),
    }


def _to_sentence(label, prob, flagged_words):
    pct = round(prob * 100, 1)
    if not flagged_words:
        return f"This comment was NOT flagged for '{label}' ({pct}% confidence)."
    phrase = ", ".join(flagged_words)
    return (
        f"This comment was flagged as '{label}' ({pct}% confidence), "
        f"primarily due to the word(s): {phrase}."
    )


if __name__ == "__main__":
    import json
    result = explain("Shut up you absolute idiot, nobody wants you here.", label="insult")
    print(json.dumps(result, indent=2))
