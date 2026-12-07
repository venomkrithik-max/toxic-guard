"""
app.py
------
Flask API for ToxicGuard.

Endpoints:
  GET  /api/v1/health          -> liveness check
  GET  /api/v1/model/info      -> model version + label info
  POST /api/v1/predict         -> single comment prediction (toxicity + emotion)
  POST /api/v1/predict/batch   -> list of comments -> list of predictions
  POST /api/v1/explain         -> occlusion-based (leave-one-word-out) explanation for one comment + one label

Run:
  cd backend
  pip install -r requirements.txt
  python app.py
  # server starts on http://localhost:5000

CORS is enabled for all origins by default so both the local frontend and
the Chrome extension (which calls from a chrome-extension:// origin) can
reach it. Lock this down (see CORS_ORIGINS below) before any real deployment.
"""

import time
import logging
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from model import get_model, TOXICITY_LABELS, EMOTION_LABELS
from explain import explain as run_explain

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")

app = Flask(__name__, static_folder="../frontend", static_url_path="")

# For a real deployment, replace "*" with your actual frontend origin and
# the extension ID, e.g. ["http://localhost:5000", "chrome-extension://<id>"]
CORS_ORIGINS = "*"
CORS(app, resources={r"/api/*": {"origins": CORS_ORIGINS}})

MODEL_VERSION = "toxicguard-baseline-v1"

# Load the model once at startup, not per-request.
logger.info("Warming up model...")
_model = get_model()
logger.info("Model ready.")


@app.route("/")
def index():
    """Serve the custom frontend (index.html) from the frontend/ folder."""
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/v1/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_version": MODEL_VERSION})


@app.route("/api/v1/model/info", methods=["GET"])
def model_info():
    return jsonify({
        "model_version": MODEL_VERSION,
        "toxicity_labels": TOXICITY_LABELS,
        "emotion_labels": EMOTION_LABELS,
    })


@app.route("/api/v1/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Field 'text' is required and cannot be empty."}), 400
    if len(text) > 2000:
        return jsonify({"error": "Text too long. Max 2000 characters."}), 400

    t0 = time.time()
    result = _model.predict(text)
    result["latency_ms"] = round((time.time() - t0) * 1000, 2)
    return jsonify(result)


@app.route("/api/v1/predict/batch", methods=["POST"])
def predict_batch():
    data = request.get_json(silent=True) or {}
    texts = data.get("texts")

    if not texts or not isinstance(texts, list):
        return jsonify({"error": "Field 'texts' must be a non-empty list of strings."}), 400
    if len(texts) > 200:
        return jsonify({"error": "Batch too large. Max 200 comments per request."}), 400

    t0 = time.time()
    results = [_model.predict(t) for t in texts if isinstance(t, str) and t.strip()]
    total_ms = round((time.time() - t0) * 1000, 2)

    return jsonify({
        "count": len(results),
        "total_latency_ms": total_ms,
        "avg_latency_ms": round(total_ms / max(len(results), 1), 2),
        "results": results,
    })


@app.route("/api/v1/explain", methods=["POST"])
def explain_route():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    label = data.get("label", "toxic")

    if not text:
        return jsonify({"error": "Field 'text' is required."}), 400
    if label not in TOXICITY_LABELS:
        return jsonify({"error": f"'label' must be one of {TOXICITY_LABELS}"}), 400

    try:
        result = run_explain(text, label=label)
        return jsonify(result)
    except Exception as e:
        logger.exception("Explain failed")
        return jsonify({"error": f"Explanation failed: {str(e)}"}), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
