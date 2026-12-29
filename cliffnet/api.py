"""Hardened Flask REST API server for CliffNet v2 + CliffLM."""

from __future__ import annotations

import os
from flask import Flask, jsonify, request

from . import __version__
from .lm import CliffLM
from .model import CliffNetModel
from .predict import analyze_code

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_PATH = os.path.join(ROOT, "weights", "cliffnet_v1.npz")
LM_PATH = os.path.join(ROOT, "weights", "clifflm_v1.npz")
MAX_CODE_CHARS = 65_536

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024
_MODEL = CliffNetModel.load_npz(WEIGHTS_PATH)
_LM = CliffLM.load_npz(LM_PATH) if os.path.exists(LM_PATH) else None


@app.after_request
def _add_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return resp


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": "CliffNet v2 + CliffLM v1",
        "version": __version__,
        "cliffnet_params": _MODEL.count_parameters(),
        "clifflm_params": _LM.count_parameters() if _LM else 0,
    })


@app.route("/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "name": "CliffNet AI v2",
        "version": __version__,
        "cliffnet": {
            "architecture": "Multi-Task AST Self-Attention + Supervised Line Pooling (Pure NumPy)",
            "parameters": _MODEL.count_parameters(),
            "d_model": _MODEL.d_model,
            "conformal": _MODEL.conformal,
        },
        "clifflm": {
            "loaded": _LM is not None,
            "architecture": "Causal Multi-Head Decoder-Only Transformer Micro-LLM (Pure NumPy)",
            "parameters": _LM.count_parameters() if _LM else 0,
            "vocab_size": _LM.vocab_size if _LM else 0,
            "n_heads": _LM.n_heads if _LM else 0,
        },
    })


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(silent=True) or {}
    code = body.get("code", "")
    if not isinstance(code, str) or not code.strip():
        return jsonify({"error": "Provide non-empty Python source in `code`."}), 400
    if len(code) > MAX_CODE_CHARS:
        return jsonify({"error": f"Code exceeds maximum length ({MAX_CODE_CHARS} chars)."}), 413
    try:
        report = analyze_code(code, _MODEL, lm=_LM)
        return jsonify(report)
    except SyntaxError as exc:
        return jsonify({"error": f"Invalid Python syntax on line {exc.lineno}: {exc.msg}"}), 400
    except Exception:
        return jsonify({"error": "Could not analyze code."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5055")))
