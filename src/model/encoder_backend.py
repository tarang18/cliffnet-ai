"""Pure-NumPy small AST self-attention multi-task encoder backend (EncoderAdapter)."""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .adapter import ModelAdapter
from ..data.features import extract_features
from ..schema import CLASS_ID, CLASS_NAMES, emit_contract_json


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-12)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * x * x * x)
    th = np.tanh(u)
    return 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * c * (1.0 + 3.0 * 0.044715 * x * x)


class EncoderAdapter(ModelAdapter):
    def __init__(self, line_dim: int, glob_dim: int, d_model: int = 24, use_probe: bool = True, seed: int = 42) -> None:
        self.line_dim = line_dim
        self.glob_dim = glob_dim
        self.d_model = d_model
        self.use_probe = use_probe
        self.name = "encoder_ast_probe" if use_probe else "encoder_no_probe"
        self.K = len(CLASS_NAMES)
        self.temp_t = 1.0
        self.temp_s = 1.0
        self.line_scale = np.ones(line_dim, dtype=np.float64)
        self.glob_scale = np.ones(glob_dim, dtype=np.float64)
        self._path: Optional[str] = None
        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {
            "W_in": rng.normal(0.0, math.sqrt(1.0 / line_dim), (line_dim, d_model)),
            "b_in": np.zeros(d_model),
            "W_q": rng.normal(0.0, math.sqrt(1.0 / d_model), (d_model, d_model)),
            "W_k": rng.normal(0.0, math.sqrt(1.0 / d_model), (d_model, d_model)),
            "W_v": rng.normal(0.0, math.sqrt(1.0 / d_model), (d_model, d_model)),
            "W_o": rng.normal(0.0, math.sqrt(1.0 / d_model), (d_model, d_model)),
            "b_o": np.zeros(d_model),
            "w_pool": rng.normal(0.0, math.sqrt(1.0 / d_model), (d_model,)),
            "b_pool": np.zeros(1),
            "w_ptr": rng.normal(0.0, math.sqrt(1.0 / d_model), (d_model,)),
            "b_ptr": np.zeros(1),
            "W_g": rng.normal(0.0, math.sqrt(1.0 / (d_model + glob_dim)), (d_model + glob_dim, d_model)),
            "b_g": np.zeros(d_model),
            "W_t": rng.normal(0.0, math.sqrt(1.0 / d_model), (d_model, self.K)),
            "b_t": np.zeros(self.K),
            "W_s": rng.normal(0.0, math.sqrt(1.0 / d_model), (d_model, self.K)),
            "b_s": np.zeros(self.K),
            "W_r": rng.normal(0.0, math.sqrt(1.0 / d_model), (d_model, 2)),
            "b_r": np.asarray([0.5, 1.5], dtype=np.float64),
        }

    def param_count(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def artifact_bytes(self) -> int:
        return os.path.getsize(self._path) if (self._path and os.path.exists(self._path)) else 0

    def _fwd(self, xl_r: np.ndarray, xg_r: np.ndarray):
        p, d = self.params, self.d_model
        sc = 1.0 / math.sqrt(d)
        Xl, Xg = xl_r / self.line_scale, xg_r / self.glob_scale
        z0 = Xl @ p["W_in"] + p["b_in"]
        h0 = _gelu(z0)
        Q, K, V = h0 @ p["W_q"], h0 @ p["W_k"], h0 @ p["W_v"]
        A = _softmax((Q @ K.T) * sc)
        AV = A @ V
        h1 = h0 + (AV @ p["W_o"] + p["b_o"])
        pw = _softmax(h1 @ p["w_pool"] + p["b_pool"][0])
        pooled = pw @ h1
        ptr = _softmax(h1 @ p["w_ptr"] + p["b_ptr"][0])
        gfi = np.concatenate([pooled, Xg])
        zg = gfi @ p["W_g"] + p["b_g"]
        hg = _gelu(zg)
        return (
            {"tl": hg @ p["W_t"] + p["b_t"], "sl": hg @ p["W_s"] + p["b_s"], "reg": hg @ p["W_r"] + p["b_r"], "ptr": ptr},
            {"Xl": Xl, "z0": z0, "h0": h0, "Q": Q, "K": K, "V": V, "A": A, "AV": AV, "h1": h1, "pw": pw, "gfi": gfi, "zg": zg, "hg": hg},
        )

    def _bwd(self, out, c, yt: int, ys: int, ytc: float, ysc: float, ptr_t: np.ndarray):
        p, d = self.params, self.d_model
        sc = 1.0 / math.sqrt(d)
        g = {k: np.zeros_like(v) for k, v in p.items()}
        tp, sp = _softmax(out["tl"]), _softmax(out["sl"])
        dt = tp.copy(); dt[yt] -= 1.0
        ds = sp.copy(); ds[ys] -= 1.0
        dr = 0.28 * np.asarray([out["reg"][0] - ytc, out["reg"][1] - ysc])
        dptr = 0.65 * (out["ptr"] - ptr_t)
        g["W_t"] = np.outer(c["hg"], dt); g["b_t"] = dt
        g["W_s"] = np.outer(c["hg"], ds); g["b_s"] = ds
        g["W_r"] = np.outer(c["hg"], dr); g["b_r"] = dr
        dhg = p["W_t"] @ dt + p["W_s"] @ ds + p["W_r"] @ dr
        dzg = dhg * _gelu_grad(c["zg"])
        g["W_g"] = np.outer(c["gfi"], dzg); g["b_g"] = dzg
        d_pool = (p["W_g"] @ dzg)[:d]
        g["w_ptr"] = dptr @ c["h1"]; g["b_ptr"] = np.asarray([np.sum(dptr)])
        dh1 = np.outer(dptr, p["w_ptr"]) + np.outer(c["pw"], d_pool)
        dpw = c["h1"] @ d_pool
        dpl = c["pw"] * (dpw - np.sum(c["pw"] * dpw))
        g["w_pool"] = dpl @ c["h1"]; g["b_pool"] = np.asarray([np.sum(dpl)])
        dh1 += np.outer(dpl, p["w_pool"])
        dh0 = dh1.copy()
        g["W_o"] = c["AV"].T @ dh1; g["b_o"] = np.sum(dh1, axis=0)
        dAV = dh1 @ p["W_o"].T
        dA = dAV @ c["V"].T; dV = c["A"].T @ dAV
        dS = c["A"] * (dA - np.sum(c["A"] * dA, axis=-1, keepdims=True)) * sc
        dQ = dS @ c["K"]; dK = dS.T @ c["Q"]
        g["W_q"] = c["h0"].T @ dQ; g["W_k"] = c["h0"].T @ dK; g["W_v"] = c["h0"].T @ dV
        dh0 += dQ @ p["W_q"].T + dK @ p["W_k"].T + dV @ p["W_v"].T
        dz0 = dh0 * _gelu_grad(c["z0"])
        g["W_in"] = c["Xl"].T @ dz0; g["b_in"] = np.sum(dz0, axis=0)
        return g

    def fit(self, train_rows: List[Dict[str, Any]], cal_rows: Optional[List[Dict[str, Any]]] = None,
            epochs: int = 85, lr: float = 0.007, wd: float = 3e-3, seed: int = 42) -> "EncoderAdapter":
        rng = np.random.default_rng(seed)
        feats = [extract_features(r["source"], r.get("probe_summary"), use_probe=self.use_probe, has_m=bool(r.get("input_spec", {}).get("has_m"))) for r in train_rows]
        self.line_scale = np.maximum(np.std(np.concatenate([f["line_mat"] for f in feats], axis=0), axis=0), 0.35)
        self.glob_scale = np.maximum(np.std(np.stack([f["global_vec"] for f in feats], axis=0), axis=0), 0.35)

        data = []
        for r, f in zip(train_rows, feats):
            yt, ys = CLASS_ID[r["time_class"]], CLASS_ID[r["space_class"]]
            ytc = math.log10(max(float(r["coef_time"]), 1e-4))
            ysc = math.log10(max(float(r["coef_mem"]), 1e-1))
            ptr = np.zeros(len(f["line_nos"]), dtype=np.float64)
            lmap = {int(ln): i for i, ln in enumerate(f["line_nos"])}
            for ll in r.get("line_labels", []):
                if ll.get("resource") == "time" and int(ll["lineno"]) in lmap:
                    ptr[lmap[int(ll["lineno"])]] += max(float(ll["share"]), 0.05)
            ptr = (ptr / np.sum(ptr)) if np.sum(ptr) > 0 else np.full(len(ptr), 1.0 / len(ptr))
            data.append((f["line_mat"].astype(np.float64), f["global_vec"].astype(np.float64), yt, ys, ytc, ysc, ptr))

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(val) for k, val in self.params.items()}
        step = 0
        for ep in range(epochs):
            order = rng.permutation(len(data))
            clr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1))))
            for s in range(0, len(data), 16):
                b = order[s:s + 16]
                ga = {k: np.zeros_like(val) for k, val in self.params.items()}
                for idx in b:
                    xl, xg, yt, ys, ytc, ysc, ptr = data[int(idx)]
                    out, c = self._fwd(xl, xg)
                    gi = self._bwd(out, c, yt, ys, ytc, ysc, ptr)
                    for k in ga:
                        ga[k] += gi[k] / len(b)
                step += 1
                for k in self.params:
                    gk = np.clip(ga[k], -5.0, 5.0)
                    m[k] = 0.9 * m[k] + 0.1 * gk
                    v[k] = 0.999 * v[k] + 0.001 * gk * gk
                    mh, vh = m[k] / (1.0 - 0.9 ** step), v[k] / (1.0 - 0.999 ** step)
                    self.params[k] -= clr * (mh / (np.sqrt(vh) + 1e-8) + (wd if k.startswith("W_") else 0.0) * self.params[k])

        if cal_rows:
            for key in ("time", "space"):
                ls, ys = [], []
                for r in cal_rows:
                    f = extract_features(r["source"], r.get("probe_summary"), use_probe=self.use_probe, has_m=bool(r.get("input_spec", {}).get("has_m")))
                    o, _ = self._fwd(f["line_mat"].astype(np.float64), f["global_vec"].astype(np.float64))
                    ls.append(o["tl" if key == "time" else "sl"])
                    ys.append(CLASS_ID[r[f"{key}_class"]])
                L, Y = np.stack(ls, axis=0), np.asarray(ys, dtype=np.int64)
                bt, bn = 1.0, float("inf")
                for t in (0.5, 0.75, 1.0, 1.35, 1.8, 2.5):
                    P = _softmax(L / t)
                    nll = -float(np.mean(np.log(np.maximum(P[np.arange(len(Y)), Y], 1e-12))))
                    if nll < bn:
                        bn, bt = nll, t
                if key == "time":
                    self.temp_t = bt
                else:
                    self.temp_s = bt
        return self

    def save_npz(self, path: str) -> None:
        self._path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        meta = json.dumps({"line_dim": self.line_dim, "glob_dim": self.glob_dim, "d_model": self.d_model, "use_probe": self.use_probe, "temp_t": self.temp_t, "temp_s": self.temp_s})
        np.savez_compressed(path, meta=np.asarray(meta), line_scale=self.line_scale, glob_scale=self.glob_scale, **self.params)

    def predict(self, source: str, n_param: str, *, budget: str = "1s", knee_resource: str = "time",
                ops_per_sec: float = 5e6, probe_summary=None, has_m: bool = False, abstain_threshold: float = 0.0) -> Tuple[str, Dict[str, Any]]:
        f = extract_features(source, probe_summary, use_probe=self.use_probe, has_m=has_m)
        o, _ = self._fwd(f["line_mat"].astype(np.float64), f["global_vec"].astype(np.float64))
        tp, sp = _softmax(o["tl"] / self.temp_t), _softmax(o["sl"] / self.temp_s)
        ti, si = int(np.argmax(tp)), int(np.argmax(sp))
        tc, sc = CLASS_NAMES[ti], CLASS_NAMES[si]
        t_ops = float(10.0 ** max(-4.0, min(6.0, float(o["reg"][0]))))
        s_byt = float(10.0 ** max(-1.0, min(8.0, float(o["reg"][1]))))
        ptr = o["ptr"]
        order = np.argsort(-ptr)[:4]
        tot = float(np.sum(ptr[order])) or 1.0
        blame = [
            {
                "line": int(f["line_nos"][int(oi)]),
                "role": "dominant" if rk == 0 else ("contributing" if float(ptr[int(oi)]) / tot >= 0.14 else "constant_factor"),
                "resource": "time",
                "class": tc if rk == 0 else sc,
                "share": round(max(0.0, min(1.0, float(ptr[int(oi)]) / tot)), 4),
                "confidence": round(float(max(0.15, min(0.99, tp[ti] * (0.95 if rk == 0 else 0.72)))), 4),
            }
            for rk, oi in enumerate(order)
        ]
        conf = float(0.6 * tp[ti] + 0.4 * sp[si])
        return emit_contract_json(
            size_parameter=n_param, time_class=tc, coef_ops=t_ops,
            time_r2=float(probe_summary.get("t_r2", 0.78)) if (self.use_probe and probe_summary) else 0.70,
            space_class=sc, coef_bytes=s_byt,
            space_r2=float(probe_summary.get("s_r2", 0.72)) if (self.use_probe and probe_summary) else 0.65,
            budget=budget, knee_resource=knee_resource, ops_per_sec=ops_per_sec,
            blame_items=blame, confidence=conf, abstain_threshold=abstain_threshold,
        )
