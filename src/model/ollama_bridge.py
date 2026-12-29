"""Opt-in local Ollama / llama.cpp OpenAI-compatible bridge for Qwen2.5-Coder-1.5B-Instruct (or any local tag).

Security: Strictly loopback-only by default (127.0.0.1 / localhost) so no code ever leaves the machine.
Falls back cleanly with status='unavailable' when no local runtime is reachable.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5-coder:1.5b-instruct"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _validate_local_url(base_url: str, *, allow_remote: bool = False) -> str:
    parsed = urllib.parse.urlparse(base_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
    host = (parsed.hostname or "").lower()
    if not allow_remote and host not in _LOOPBACK_HOSTS:
        raise ValueError(f"Refusing non-loopback LLM endpoint '{host}' without allow_remote=True.")
    return base_url.rstrip("/")


def check_ollama_available(base_url: str = DEFAULT_OLLAMA_URL, *, timeout_s: float = 1.5, allow_remote: bool = False) -> Dict[str, Any]:
    try:
        clean = _validate_local_url(base_url, allow_remote=allow_remote)
    except ValueError as exc:
        return {"available": False, "reason": str(exc), "models": []}
    req = urllib.request.Request(f"{clean}/api/tags", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
        return {"available": True, "url": clean, "models": models}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"available": False, "reason": str(exc), "models": []}


def ask_ollama_chat(
    prompt: str,
    *,
    system: str = "You are CliffNet AI, a concise expert in Python algorithmic scaling, memory growth, and bottleneck fixes.",
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout_s: float = 20.0,
    allow_remote: bool = False,
) -> Dict[str, Any]:
    """Queries a local Ollama server via /api/generate; returns honest status without fabricating outputs."""
    clean = _validate_local_url(base_url, allow_remote=allow_remote)
    payload = json.dumps({
        "model": model,
        "system": system,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{clean}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return {"ok": True, "model": model, "response": str(body.get("response", "")).strip()}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "status": "unavailable", "error": str(exc), "response": ""}
