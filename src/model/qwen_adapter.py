"""Qwen2.5-Coder-1.5B-Instruct 4-bit GGUF backend with pinned SHA-256 hash & GBNF decoding."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from typing import Any, Dict, Optional, Tuple

from .adapter import ModelAdapter
from ..data.features import extract_features, serialize_prompt
from ..schema import emit_contract_json, validate_contract


class QwenGGUFAdapter(ModelAdapter):
    """Swappable LLM head served via llama.cpp (llama-cli) under config/grammar.gbnf.

    Enforces pinned SHA-256 weight verification and falls back explicitly when unavailable.
    """

    def __init__(
        self,
        gguf_path: str,
        expected_sha256: str,
        grammar_path: str = "config/grammar.gbnf",
        name: str = "qwen_gguf",
        fallback: Optional[ModelAdapter] = None,
    ) -> None:
        self.name = name
        self.gguf_path = gguf_path
        self.expected_sha256 = expected_sha256
        self.grammar_path = grammar_path
        self.fallback = fallback

    @staticmethod
    def runtime_status(gguf_path: str) -> Dict[str, Any]:
        llama = shutil.which("llama-cli")
        ollama = shutil.which("ollama")
        return {
            "llama_cli": llama,
            "ollama": ollama,
            "gguf_exists": os.path.exists(gguf_path),
            "ready": bool(llama and os.path.exists(gguf_path)),
        }

    def _verify_hash(self) -> bool:
        if not os.path.exists(self.gguf_path):
            return False
        h = hashlib.sha256()
        with open(self.gguf_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest() == self.expected_sha256

    def artifact_bytes(self) -> int:
        return os.path.getsize(self.gguf_path) if os.path.exists(self.gguf_path) else 0

    def predict(self, source: str, n_param: str, *, budget: str = "1s", knee_resource: str = "time",
                ops_per_sec: float = 5e6, probe_summary=None, has_m: bool = False, abstain_threshold: float = 0.0) -> Tuple[str, Dict[str, Any]]:
        status = self.runtime_status(self.gguf_path)
        if not status["ready"] or not self._verify_hash():
            if self.fallback is not None:
                return self.fallback.predict(
                    source, n_param, budget=budget, knee_resource=knee_resource,
                    ops_per_sec=ops_per_sec, probe_summary=probe_summary,
                    has_m=has_m, abstain_threshold=abstain_threshold,
                )
            return emit_contract_json(
                size_parameter=n_param, time_class="O(n)", coef_ops=0.0, time_r2=0.0,
                space_class="O(n)", coef_bytes=0.0, space_r2=0.0, budget=budget,
                knee_resource=knee_resource, ops_per_sec=ops_per_sec,
                blame_items=[], confidence=0.0, abstain=True,
            )

        feat = extract_features(source, probe_summary, use_probe=bool(probe_summary), has_m=has_m)
        prompt = serialize_prompt(source, n_param, feat, probe_summary)
        proc = subprocess.run(
            [status["llama_cli"], "-m", self.gguf_path, "--grammar-file", self.grammar_path, "-n", "256", "-t", "4", "-p", prompt],
            capture_output=True, text=True, timeout=10.0,
        )
        raw = proc.stdout.strip()
        try:
            obj = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
            ok, _ = validate_contract(obj)
            if ok:
                return json.dumps(obj, separators=(",", ":")), obj
        except Exception:
            pass
        return emit_contract_json(
            size_parameter=n_param, time_class="O(n)", coef_ops=0.0, time_r2=0.0,
            space_class="O(n)", coef_bytes=0.0, space_r2=0.0, budget=budget,
            knee_resource=knee_resource, ops_per_sec=ops_per_sec,
            blame_items=[], confidence=0.0, abstain=True,
        )
