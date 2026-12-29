"""Hardened Flask REST API server for CliffNet."""

from __future__ import annotations

import os
from flask import Flask, jsonify, request

from . import __version__
from .model import CliffNetModel
from .predict import analyze_code

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_PATH = os.path.join(ROOT, "weights", "cliffnet_v1.npz")
MAX_CODE_CHARS = 65_536

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024  # 256 KB max request payload
_MODEL = CliffNetModel.load_npz(WEIGHTS_PATH)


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
        "model": "CliffNet",
        "version": __version__,
        "parameters": _MODEL.count_parameters(),
    })


@app.route("/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "name": "CliffNet v1.0",
        "version": __version__,
        "architecture": "Multi-Task AST Self-Attention + Supervised Line Pooling (Pure NumPy)",
        "parameters": _MODEL.count_parameters(),
        "d_model": _MODEL.d_model,
        "conformal": _MODEL.conformal,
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
        report = analyze_code(code, _MODEL)
        return jsonify(report)
    except SyntaxError as exc:
        return jsonify({"error": f"Invalid Python syntax on line {exc.lineno}: {exc.msg}"}), 400
    except Exception:
        return jsonify({"error": "Could not analyze code."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5055")))
