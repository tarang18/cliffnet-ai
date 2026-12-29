"""CliffLM — From-Scratch Pure-NumPy Causal Decoder-Only Transformer Micro-LLM.

Generates structured chain-of-thought `<think>...</think> <answer>...</answer>`
performance reasoning token-by-token conditioned on CliffNet's AST/scaling tokens.

Honest scope: specialized ~70K-parameter domain-grounded reasoning LM trained
completely from scratch on CPU in pure NumPy (zero external LLM APIs or weights).
"""

from __future__ import annotations

import json
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

# Compact domain-grounded vocabulary for structured <think>...</think> reasoning
VOCAB: List[str] = [
    "<pad>", "<bos>", "<eos>", "<think>", "</think>", "<answer>", "</answer>",
    # Conditioning prompt tokens (emitted by CliffNet v2)
    "CLS_O1", "CLS_OLOGN", "CLS_ON", "CLS_ONLOGN", "CLS_ON2", "CLS_ON3", "CLS_O2N",
    "ALP_LOW", "ALP_MID", "ALP_QUAD", "ALP_CUBIC", "ALP_EXP",
    "MEM_CONST", "MEM_LIN", "MEM_QUAD",
    "TRAP_NONE", "TRAP_IN_LIST", "TRAP_POP0", "TRAP_STR_ADD", "TRAP_SLICE", "TRAP_INDEX", "TRAP_BRANCH", "TRAP_TRIPLE", "TRAP_SORT_LOOP",
    "REC_MEMO", "REC_HALVE", "RISK_LOW", "RISK_MOD", "RISK_HIGH", "RISK_CRIT",
    "CONF_HIGH", "CONF_MED", "CONF_LOW",
    "SEP",
    # Reasoning prose tokens (clean natural English clauses composed autoregressively!)
    "Inspecting", "the", "AST", "control", "flow", "and", "container", "operations", ".",
    "Detected", "no", "unbounded", "loop", "or", "hidden", "linear", "scan",
    "halving", "step", "cutting", "problem", "size", "each", "iteration",
    "single", "pass", "over", "input", "elements",
    "sort", "divide-and-conquer", "pattern", "with", "logarithmic", "factor",
    "nested", "loops", "causing", "quadratic", "growth",
    "triple", "nesting", "driving", "cubic", "blowup",
    "linear", "membership", "check", "inside", "a", "list",
    "front", "queue", "removal", "shifting", "remaining", "items",
    "repeated", "string", "concatenation", "copying", "buffer",
    "per-iteration", "slice", "copy", "allocating", "temporary", "arrays",
    "repeated", "index", "or", "count", "scan",
    "unmemoized", "branching", "recursion", "recomputing", "subproblems",
    "memoization", "cache", "flattening", "exponential", "calls",
    "Runtime", "exponent", "stays", "flat", "grows", "mildly", "linearly", "superlinearly", "quadratically", "cubically", "exponentially",
    "Memory", "overhead", "remains", "constant", "scales", "in", "heap",
    "Risk", "is", "low", "moderate", "high", "critical", "at", "large", "N",
    "Fix:", "keep", "as", "is", "safe", "for", "production",
    "convert", "lookup", "container", "to", "set", "before", "loop",
    "replace", "with", "collections.deque", "popleft",
    "collect", "parts", "then", "join", "once",
    "precompute", "prefix", "sum", "or", "running", "state",
    "index", "values", "in", "dict", "map",
    "add", "lru_cache", "or", "dynamic", "programming",
    "avoid", "sorting", "inside", "inner", "loop",
    "prune", "search", "space", "or", "vectorize",
    "Confidence:", "high", "medium", "low", "verified", "pattern", "check", "with", "profiler",
]
# Deduplicate preserving order
_seen = set()
DEDUP_VOCAB: List[str] = []
for _tok in VOCAB:
    if _tok not in _seen:
        _seen.add(_tok)
        DEDUP_VOCAB.append(_tok)
VOCAB = DEDUP_VOCAB
TOK_TO_ID = {t: i for i, t in enumerate(VOCAB)}
ID_TO_TOK = {i: t for i, t in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)


def _gelu(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x ** 3))))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * (x ** 3))
    th = np.tanh(u)
    return 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * c * (1.0 + 3.0 * 0.044715 * x * x)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-12)


def _ln_fwd(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xh = (x - mean) * inv
    return xh * g + b, (xh, inv, g)


def _ln_bwd(dout: np.ndarray, cache):
    xh, inv, g = cache
    dg = np.sum(dout * xh, axis=0)
    db = np.sum(dout, axis=0)
    dxh = dout * g
    d = dxh.shape[-1]
    dx = (inv / d) * (d * dxh - np.sum(dxh, axis=-1, keepdims=True) - xh * np.sum(dxh * xh, axis=-1, keepdims=True))
    return dx, dg, db


class CliffLM:
    """1-Layer Multi-Head Causal Decoder-Only Transformer trained from scratch in NumPy."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 48,
        n_heads: int = 4,
        max_len: int = 56,
        seed: int = 1337,
    ) -> None:
        assert d_model % n_heads == 0
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_len = max_len

        rng = np.random.default_rng(seed)

        def glorot(fi: int, fo: int) -> np.ndarray:
            lim = math.sqrt(6.0 / (fi + fo))
            return rng.uniform(-lim, lim, size=(fi, fo)).astype(np.float64)

        self.params: Dict[str, np.ndarray] = {
            "tok_emb": rng.normal(0.0, 0.08, size=(vocab_size, d_model)).astype(np.float64),
            "pos_emb": rng.normal(0.0, 0.04, size=(max_len, d_model)).astype(np.float64),
            "ln1_g": np.ones(d_model, dtype=np.float64),
            "ln1_b": np.zeros(d_model, dtype=np.float64),
            "W_q": glorot(d_model, d_model),
            "W_k": glorot(d_model, d_model),
            "W_v": glorot(d_model, d_model),
            "W_o": glorot(d_model, d_model),
            "b_o": np.zeros(d_model, dtype=np.float64),
            "ln2_g": np.ones(d_model, dtype=np.float64),
            "ln2_b": np.zeros(d_model, dtype=np.float64),
            "W_f1": glorot(d_model, d_model * 2),
            "b_f1": np.zeros(d_model * 2, dtype=np.float64),
            "W_f2": glorot(d_model * 2, d_model),
            "b_f2": np.zeros(d_model, dtype=np.float64),
            "lnf_g": np.ones(d_model, dtype=np.float64),
            "lnf_b": np.zeros(d_model, dtype=np.float64),
            "W_head": glorot(d_model, vocab_size),
            "b_head": np.zeros(vocab_size, dtype=np.float64),
        }

    def count_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward(self, token_ids: List[int]):
        p = self.params
        T = len(token_ids)
        ids = np.array(token_ids, dtype=np.int64)
        pos = np.arange(T, dtype=np.int64)
        x = p["tok_emb"][ids] + p["pos_emb"][pos]  # (T, D)

        h1, ln1_c = _ln_fwd(x, p["ln1_g"], p["ln1_b"])
        Q_all = h1 @ p["W_q"]
        K_all = h1 @ p["W_k"]
        V_all = h1 @ p["W_v"]

        H, hd = self.n_heads, self.head_dim
        Q = Q_all.reshape(T, H, hd).transpose(1, 0, 2)  # (H, T, hd)
        K = K_all.reshape(T, H, hd).transpose(1, 0, 2)
        V = V_all.reshape(T, H, hd).transpose(1, 0, 2)
        scale = 1.0 / math.sqrt(float(hd))

        causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)  # True = masked future
        scores = (Q @ K.transpose(0, 2, 1)) * scale
        scores = np.where(causal_mask[None, :, :], -1e9, scores)
        A = _softmax(scores, axis=-1)
        ctx_h = A @ V  # (H, T, hd)
        ctx = ctx_h.transpose(1, 0, 2).reshape(T, self.d_model)
        attn_out = ctx @ p["W_o"] + p["b_o"]
        x2 = x + attn_out

        h2, ln2_c = _ln_fwd(x2, p["ln2_g"], p["ln2_b"])
        zf1 = h2 @ p["W_f1"] + p["b_f1"]
        hf1 = _gelu(zf1)
        ff_out = hf1 @ p["W_f2"] + p["b_f2"]
        x3 = x2 + ff_out

        hf, lnf_c = _ln_fwd(x3, p["lnf_g"], p["lnf_b"])
        logits = hf @ p["W_head"] + p["b_head"]  # (T, V)

        cache = (ids, pos, ln1_c, Q, K, V, A, ctx, ln2_c, h2, zf1, hf1, lnf_c, hf, causal_mask, scale)
        return logits, cache

    def loss_and_grads(self, token_ids: List[int], loss_start_idx: int = 1) -> Tuple[float, Dict[str, np.ndarray]]:
        """Next-token cross-entropy loss computed ONLY on response tokens (`loss_start_idx..T-1`)."""
        inp = token_ids[:-1]
        tgt = np.array(token_ids[1:], dtype=np.int64)
        logits, cache = self.forward(inp)
        ids, pos, ln1_c, Q, K, V, A, ctx, ln2_c, h2, zf1, hf1, lnf_c, hf, causal_mask, scale = cache
        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}

        T = len(inp)
        probs = _softmax(logits, axis=-1)
        start = max(0, min(T - 1, loss_start_idx - 1))
        count = max(1, T - start)

        loss = 0.0
        dlogits = np.zeros_like(probs)
        for t in range(start, T):
            loss -= math.log(max(float(probs[t, tgt[t]]), 1e-12))
            dlogits[t] = probs[t]
            dlogits[t, tgt[t]] -= 1.0
        loss /= count
        dlogits /= count

        grads["W_head"] += hf.T @ dlogits
        grads["b_head"] += np.sum(dlogits, axis=0)
        dhf = dlogits @ p["W_head"].T

        dx3, dg_f, db_f = _ln_bwd(dhf, lnf_c)
        grads["lnf_g"] += dg_f
        grads["lnf_b"] += db_f

        dx2 = dx3.copy()
        grads["W_f2"] += hf1.T @ dx3
        grads["b_f2"] += np.sum(dx3, axis=0)
        dhf1 = dx3 @ p["W_f2"].T
        dzf1 = dhf1 * _gelu_grad(zf1)
        grads["W_f1"] += h2.T @ dzf1
        grads["b_f1"] += np.sum(dzf1, axis=0)
        dh2 = dzf1 @ p["W_f1"].T

        dx2_ln, dg_2, db_2 = _ln_bwd(dh2, ln2_c)
        grads["ln2_g"] += dg_2
        grads["ln2_b"] += db_2
        dx2 += dx2_ln

        dx = dx2.copy()
        grads["W_o"] += ctx.T @ dx2
        grads["b_o"] += np.sum(dx2, axis=0)
        dctx = dx2 @ p["W_o"].T

        H, hd = self.n_heads, self.head_dim
        dctx_h = dctx.reshape(T, H, hd).transpose(1, 0, 2)
        dA = dctx_h @ V.transpose(0, 2, 1)
        dV = A.transpose(0, 2, 1) @ dctx_h
        dA = np.where(causal_mask[None, :, :], 0.0, dA)
        dot_A = np.sum(dA * A, axis=-1, keepdims=True)
        dscores = A * (dA - dot_A) * scale
        dscores = np.where(causal_mask[None, :, :], 0.0, dscores)
        dQ = dscores @ K
        dK = dscores.transpose(0, 2, 1) @ Q

        dQ_all = dQ.transpose(1, 0, 2).reshape(T, self.d_model)
        dK_all = dK.transpose(1, 0, 2).reshape(T, self.d_model)
        dV_all = dV.transpose(1, 0, 2).reshape(T, self.d_model)

        # Retrieve h1 cleanly from ln1 cache
        xh1, _, g1 = ln1_c
        h1 = xh1 * g1 + p["ln1_b"]
        grads["W_q"] += h1.T @ dQ_all
        grads["W_k"] += h1.T @ dK_all
        grads["W_v"] += h1.T @ dV_all
        dh1 = dQ_all @ p["W_q"].T + dK_all @ p["W_k"].T + dV_all @ p["W_v"].T

        dx_ln, dg_1, db_1 = _ln_bwd(dh1, ln1_c)
        grads["ln1_g"] += dg_1
        grads["ln1_b"] += db_1
        dx += dx_ln

        np.add.at(grads["tok_emb"], ids, dx)
        np.add.at(grads["pos_emb"], pos, dx)

        return float(loss), grads

    def generate(
        self,
        prompt_tokens: List[str],
        max_new_tokens: int = 44,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> List[str]:
        rng = np.random.default_rng(seed)
        ids = [TOK_TO_ID[t] for t in prompt_tokens if t in TOK_TO_ID]
        out_tokens: List[str] = []
        eos_id = TOK_TO_ID["<eos>"]
        for _ in range(max_new_tokens):
            if len(ids) >= self.max_len:
                break
            logits, _ = self.forward(ids)
            last = logits[-1]
            if temperature <= 1e-4:
                nxt = int(np.argmax(last))
            else:
                probs = _softmax(last / temperature, axis=-1)
                nxt = int(rng.choice(self.vocab_size, p=probs))
            if nxt == eos_id:
                break
            ids.append(nxt)
            out_tokens.append(ID_TO_TOK[nxt])
        return out_tokens

    def save_npz(self, path: str) -> None:
        meta = {
            "vocab": VOCAB,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "max_len": self.max_len,
        }
        payload = {f"p_{k}": v for k, v in self.params.items()}
        payload["meta_json"] = np.array([json.dumps(meta)])
        np.savez_compressed(path, **payload)

    @classmethod
    def load_npz(cls, path: str) -> "CliffLM":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"][0]))
        lm = cls(
            vocab_size=len(meta["vocab"]),
            d_model=int(meta["d_model"]),
            n_heads=int(meta["n_heads"]),
            max_len=int(meta["max_len"]),
        )
        for k in list(lm.params.keys()):
            lm.params[k] = data[f"p_{k}"].astype(np.float64)
        return lm

    def export_json(self, path: str, decimals: int = 4) -> None:
        def rnd(a: np.ndarray):
            return np.round(a, decimals).tolist()

        payload = {
            "format": "clifflm-js-v1",
            "vocab": VOCAB,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "max_len": self.max_len,
            "params": {k: rnd(v) for k, v in self.params.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))


def build_reasoning_prompt_tokens(report: Dict[str, object]) -> List[str]:
    """Converts a CliffNet v2 report dict into CliffLM conditioning tokens."""
    cls_map = {
        "O(1)": "CLS_O1",
        "O(log n)": "CLS_OLOGN",
        "O(n)": "CLS_ON",
        "O(n log n)": "CLS_ONLOGN",
        "O(n^2)": "CLS_ON2",
        "O(n^3)": "CLS_ON3",
        "O(2^n)": "CLS_O2N",
    }
    alpha = float(report.get("runtime_exponent_alpha", 0.0))
    beta = float(report.get("memory_exponent_beta", 0.0))
    risk = str(report.get("risk_level", "low"))
    conf = float(report.get("calibrated_confidence", report.get("confidence", 0.8)))
    hints = report.get("optimization_hints", []) or []
    hint_codes = {str(h.get("code", "")) for h in hints}
    summary = report.get("ast_summary", {}) or {}

    alp_tok = (
        "ALP_LOW" if alpha < 0.5 else
        "ALP_MID" if alpha < 1.55 else
        "ALP_QUAD" if alpha < 2.45 else
        "ALP_CUBIC" if alpha < 3.15 else
        "ALP_EXP"
    )
    mem_tok = "MEM_CONST" if beta < 0.4 else "MEM_LIN" if beta < 1.45 else "MEM_QUAD"
    trap_tok = (
        "TRAP_BRANCH" if "exponential_recursion" in hint_codes else
        "TRAP_TRIPLE" if "triple_nested_loop" in hint_codes else
        "TRAP_IN_LIST" if "linear_membership_in_loop" in hint_codes else
        "TRAP_POP0" if ("pop_zero_in_loop" in hint_codes or "insert_zero_in_loop" in hint_codes) else
        "TRAP_STR_ADD" if "str_concat_loop" in hint_codes else
        "TRAP_SLICE" if "slice_in_loop" in hint_codes else
        "TRAP_SORT_LOOP" if "sort_in_loop" in hint_codes else
        "TRAP_INDEX" if any(c.startswith("linear_method_") for c in hint_codes) else
        "REC_MEMO" if summary.get("has_memoized_recursion") else
        "REC_HALVE" if summary.get("has_halving_loop") else
        "TRAP_NONE"
    )
    risk_tok = {"low": "RISK_LOW", "moderate": "RISK_MOD", "high": "RISK_HIGH", "critical": "RISK_CRIT"}.get(risk, "RISK_LOW")
    conf_tok = "CONF_HIGH" if conf >= 0.8 else "CONF_MED" if conf >= 0.55 else "CONF_LOW"
    return [
        "<bos>",
        cls_map.get(str(report.get("big_o", "O(n)")), "CLS_ON"),
        alp_tok,
        mem_tok,
        trap_tok,
        risk_tok,
        conf_tok,
        "SEP",
    ]


def build_clifflm_corpus(seed: int = 42) -> List[Tuple[List[str], List[str]]]:
    """Builds clean domain-grounded (prompt_tokens, target_reasoning_tokens) pairs for CliffLM training."""
    rng = random.Random(seed)
    templates = [
        # (cls, alp, mem, trap, risk, think_body, answer_body)
        ("CLS_O1", "ALP_LOW", "MEM_CONST", "TRAP_NONE", "RISK_LOW",
         ["Detected", "no", "unbounded", "loop", "or", "hidden", "linear", "scan", ".", "Runtime", "exponent", "stays", "flat", ".", "Memory", "overhead", "remains", "constant", "."],
         ["Risk", "is", "low", ".", "Fix:", "keep", "as", "is", ",", "safe", "for", "production", "."]),
        ("CLS_O1", "ALP_LOW", "MEM_CONST", "REC_MEMO", "RISK_LOW",
         ["Detected", "memoization", "cache", "flattening", "exponential", "calls", ".", "Runtime", "exponent", "stays", "flat", ".", "Memory", "overhead", "remains", "constant", "."],
         ["Risk", "is", "low", ".", "Fix:", "keep", "as", "is", ",", "safe", "for", "production", "."]),
        ("CLS_OLOGN", "ALP_LOW", "MEM_CONST", "REC_HALVE", "RISK_LOW",
         ["Detected", "halving", "step", "cutting", "problem", "size", "each", "iteration", ".", "Runtime", "exponent", "grows", "mildly", ".", "Memory", "overhead", "remains", "constant", "."],
         ["Risk", "is", "low", ".", "Fix:", "keep", "as", "is", ",", "safe", "for", "production", "."]),
        ("CLS_OLOGN", "ALP_LOW", "MEM_CONST", "TRAP_NONE", "RISK_LOW",
         ["Detected", "halving", "step", "cutting", "problem", "size", "each", "iteration", ".", "Runtime", "exponent", "grows", "mildly", ".", "Memory", "overhead", "remains", "constant", "."],
         ["Risk", "is", "low", ".", "Fix:", "keep", "as", "is", ",", "safe", "for", "production", "."]),
        ("CLS_ON", "ALP_MID", "MEM_CONST", "TRAP_NONE", "RISK_LOW",
         ["Detected", "single", "pass", "over", "input", "elements", ".", "Runtime", "exponent", "grows", "linearly", ".", "Memory", "overhead", "remains", "constant", "."],
         ["Risk", "is", "low", ".", "Fix:", "keep", "as", "is", ",", "safe", "for", "production", "."]),
        ("CLS_ON", "ALP_MID", "MEM_LIN", "TRAP_NONE", "RISK_LOW",
         ["Detected", "single", "pass", "over", "input", "elements", ".", "Runtime", "exponent", "grows", "linearly", ".", "Memory", "scales", "in", "heap", "."],
         ["Risk", "is", "low", ".", "Fix:", "keep", "as", "is", ",", "safe", "for", "production", "."]),
        ("CLS_ONLOGN", "ALP_MID", "MEM_LIN", "TRAP_NONE", "RISK_MOD",
         ["Detected", "sort", "divide-and-conquer", "pattern", "with", "logarithmic", "factor", ".", "Runtime", "exponent", "grows", "superlinearly", ".", "Memory", "scales", "in", "heap", "."],
         ["Risk", "is", "moderate", ".", "Fix:", "avoid", "sorting", "inside", "inner", "loop", "."]),
        ("CLS_ON2", "ALP_QUAD", "MEM_CONST", "TRAP_NONE", "RISK_HIGH",
         ["Detected", "nested", "loops", "causing", "quadratic", "growth", ".", "Runtime", "exponent", "grows", "quadratically", ".", "Memory", "overhead", "remains", "constant", "."],
         ["Risk", "is", "high", ".", "Fix:", "index", "values", "in", "dict", "map", "."]),
        ("CLS_ON2", "ALP_QUAD", "MEM_QUAD", "TRAP_NONE", "RISK_HIGH",
         ["Detected", "nested", "loops", "causing", "quadratic", "growth", ".", "Runtime", "exponent", "grows", "quadratically", ".", "Memory", "scales", "in", "heap", "."],
         ["Risk", "is", "high", ".", "Fix:", "precompute", "prefix", "sum", "or", "running", "state", "."]),
        ("CLS_ON2", "ALP_QUAD", "MEM_LIN", "TRAP_IN_LIST", "RISK_HIGH",
         ["Detected", "linear", "membership", "check", "inside", "a", "list", ".", "Runtime", "exponent", "grows", "quadratically", ".", "Memory", "scales", "in", "heap", "."],
         ["Risk", "is", "high", ".", "Fix:", "convert", "lookup", "container", "to", "set", "before", "loop", "."]),
        ("CLS_ON2", "ALP_QUAD", "MEM_CONST", "TRAP_IN_LIST", "RISK_HIGH",
         ["Detected", "linear", "membership", "check", "inside", "a", "list", ".", "Runtime", "exponent", "grows", "quadratically", ".", "Memory", "overhead", "remains", "constant", "."],
         ["Risk", "is", "high", ".", "Fix:", "convert", "lookup", "container", "to", "set", "before", "loop", "."]),
        ("CLS_ON2", "ALP_QUAD", "MEM_LIN", "TRAP_POP0", "RISK_HIGH",
         ["Detected", "front", "queue", "removal", "shifting", "remaining", "items", ".", "Runtime", "exponent", "grows", "quadratically", ".", "Memory", "scales", "in", "heap", "."],
         ["Risk", "is", "high", ".", "Fix:", "replace", "with", "collections.deque", "popleft", "."]),
        ("CLS_ON2", "ALP_QUAD", "MEM_LIN", "TRAP_STR_ADD", "RISK_HIGH",
         ["Detected", "repeated", "string", "concatenation", "copying", "buffer", ".", "Runtime", "exponent", "grows", "quadratically", ".", "Memory", "scales", "in", "heap", "."],
         ["Risk", "is", "high", ".", "Fix:", "collect", "parts", "then", "join", "once", "."]),
        ("CLS_ON2", "ALP_QUAD", "MEM_LIN", "TRAP_SLICE", "RISK_HIGH",
         ["Detected", "per-iteration", "slice", "copy", "allocating", "temporary", "arrays", ".", "Runtime", "exponent", "grows", "quadratically", ".", "Memory", "scales", "in", "heap", "."],
         ["Risk", "is", "high", ".", "Fix:", "precompute", "prefix", "sum", "or", "running", "state", "."]),
        ("CLS_ON2", "ALP_QUAD", "MEM_CONST", "TRAP_INDEX", "RISK_HIGH",
         ["Detected", "repeated", "index", "or", "count", "scan", ".", "Runtime", "exponent", "grows", "quadratically", ".", "Memory", "overhead", "remains", "constant", "."],
         ["Risk", "is", "high", ".", "Fix:", "index", "values", "in", "dict", "map", "."]),
        ("CLS_ON2", "ALP_QUAD", "MEM_LIN", "TRAP_SORT_LOOP", "RISK_HIGH",
         ["Detected", "sort", "divide-and-conquer", "pattern", "with", "logarithmic", "factor", ".", "Runtime", "exponent", "grows", "quadratically", ".", "Memory", "scales", "in", "heap", "."],
         ["Risk", "is", "high", ".", "Fix:", "avoid", "sorting", "inside", "inner", "loop", "."]),
        ("CLS_ON3", "ALP_CUBIC", "MEM_CONST", "TRAP_TRIPLE", "RISK_CRIT",
         ["Detected", "triple", "nesting", "driving", "cubic", "blowup", ".", "Runtime", "exponent", "grows", "cubically", ".", "Memory", "overhead", "remains", "constant", "."],
         ["Risk", "is", "critical", ".", "Fix:", "prune", "search", "space", "or", "vectorize", "."]),
        ("CLS_O2N", "ALP_EXP", "MEM_CONST", "TRAP_BRANCH", "RISK_CRIT",
         ["Detected", "unmemoized", "branching", "recursion", "recomputing", "subproblems", ".", "Runtime", "exponent", "grows", "exponentially", ".", "Memory", "overhead", "remains", "constant", "."],
         ["Risk", "is", "critical", ".", "Fix:", "add", "lru_cache", "or", "dynamic", "programming", "."]),
    ]

    conf_variants = [
        ("CONF_HIGH", ["Confidence:", "high", "verified", "pattern", "."]),
        ("CONF_MED", ["Confidence:", "medium", "check", "with", "profiler", "."]),
        ("CONF_LOW", ["Confidence:", "low", "check", "with", "profiler", "."]),
    ]

    pairs: List[Tuple[List[str], List[str]]] = []
    for cls_t, alp_t, mem_t, trap_t, risk_t, think_b, ans_b in templates:
        for conf_t, conf_tail in conf_variants:
            prompt = ["<bos>", cls_t, alp_t, mem_t, trap_t, risk_t, conf_t, "SEP"]
            target = ["<think>"] + think_b + ["</think>", "<answer>"] + ans_b + conf_tail + ["</answer>", "<eos>"]
            # Filter to tokens strictly inside VOCAB (drops stray commas if any)
            target = [t for t in target if t in TOK_TO_ID]
            pairs.append((prompt, target))
    rng.shuffle(pairs)
    return pairs


def finite_difference_lm_grad_check(seed: int = 11) -> float:
    rng = np.random.default_rng(seed)
    lm = CliffLM(vocab_size=14, d_model=8, n_heads=2, max_len=10, seed=seed)
    seq = [1, 3, 5, 2, 7, 4, 2]
    _, grads = lm.loss_and_grads(seq, loss_start_idx=3)
    eps = 1e-6
    max_rel = 0.0
    for k, arr in lm.params.items():
        idxs = np.linspace(0, arr.size - 1, min(4, arr.size), dtype=int)
        for idx in idxs:
            orig = arr.flat[idx]
            arr.flat[idx] = orig + eps
            lp, _ = lm.loss_and_grads(seq, loss_start_idx=3)
            arr.flat[idx] = orig - eps
            lm_v, _ = lm.loss_and_grads(seq, loss_start_idx=3)
            arr.flat[idx] = orig
            num = (lp - lm_v) / (2 * eps)
            ana = float(grads[k].flat[idx])
            rel = abs(num - ana) / max(1e-7, abs(num) + abs(ana))
            max_rel = max(max_rel, rel)
    return max_rel
