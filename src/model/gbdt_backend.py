"""Pure-NumPy GBDTAdapter backend (non-neural fallback on AST + probe features or no-probe)."""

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


class _Tree:
    def __init__(self, max_depth: int = 2, min_leaf: int = 2, l2: float = 1.5) -> None:
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.l2 = l2
        self.node: Dict[str, Any] = {}

    def _fit(self, X: np.ndarray, g: np.ndarray, d: int) -> Dict[str, Any]:
        n = len(g)
        val = float(np.sum(g) / (n + self.l2))
        if d >= self.max_depth or n < self.min_leaf * 2 or float(np.var(g)) < 1e-10:
            return {"leaf": val}
        best_gain, best_f, best_t = 1e-9, -1, 0.0
        base = (float(np.sum(g)) ** 2) / (n + self.l2)
        for j in range(X.shape[1]):
            col = X[:, j]
            uniq = np.unique(col)
            if uniq.size <= 1:
                continue
            thrs = uniq if uniq.size <= 8 else np.quantile(uniq, np.linspace(0.15, 0.85, 7))
            for thr in thrs:
                left = col <= thr
                nl = int(np.sum(left))
                nr = n - nl
                if nl < self.min_leaf or nr < self.min_leaf:
                    continue
                gl = float(np.sum(g[left]))
                gr = float(np.sum(g[~left]))
                gain = (gl * gl) / (nl + self.l2) + (gr * gr) / (nr + self.l2) - base
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, j, float(thr)
        if best_f < 0:
            return {"leaf": val}
        m = X[:, best_f] <= best_t
        return {"f": best_f, "t": best_t, "l": self._fit(X[m], g[m], d + 1), "r": self._fit(X[~m], g[~m], d + 1)}

    def fit(self, X: np.ndarray, g: np.ndarray) -> "_Tree":
        self.node = self._fit(X, g, 0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=np.float64)
        for i in range(X.shape[0]):
            nd = self.node
            row = X[i]
            while "leaf" not in nd:
                nd = nd["l"] if row[nd["f"]] <= nd["t"] else nd["r"]
            out[i] = float(nd["leaf"])
        return out

    def count_params(self, nd: Optional[Dict[str, Any]] = None) -> int:
        nd = self.node if nd is None else nd
        return 1 if "leaf" in nd else 2 + self.count_params(nd["l"]) + self.count_params(nd["r"])


class GBDTAdapter(ModelAdapter):
    def __init__(self, use_probe: bool = True, n_rounds: int = 30, lr: float = 0.22, max_depth: int = 2) -> None:
        self.use_probe = use_probe
        self.name = "gbdt_ast_probe" if use_probe else "gbdt_no_probe"
        self.n_rounds = n_rounds
        self.lr = lr
        self.max_depth = max_depth
        self.K = len(CLASS_NAMES)
        self.t_init = np.zeros(self.K)
        self.s_init = np.zeros(self.K)
        self.t_trees: List[List[_Tree]] = []
        self.s_trees: List[List[_Tree]] = []
        self.tc_init = 0.5
        self.sc_init = 1.5
        self.tc_trees: List[_Tree] = []
        self.sc_trees: List[_Tree] = []
        self.bl_init = 0.0
        self.bl_trees: List[_Tree] = []
        self.temp_t = 1.0
        self.temp_s = 1.0
        self._path: Optional[str] = None

    def _fit_cls(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, List[List[_Tree]]]:
        cnt = np.bincount(y, minlength=self.K).astype(np.float64) + 0.25
        init = np.log(cnt / np.sum(cnt))
        F = np.tile(init, (len(y), 1))
        Y = np.eye(self.K, dtype=np.float64)[y]
        rnds: List[List[_Tree]] = []
        for _ in range(self.n_rounds):
            R = Y - _softmax(F)
            ts = []
            for k in range(self.K):
                tr = _Tree(self.max_depth).fit(X, R[:, k])
                F[:, k] += self.lr * tr.predict(X)
                ts.append(tr)
            rnds.append(ts)
        return init, rnds

    def _fit_reg(self, X: np.ndarray, y: np.ndarray, n_r: int = 24) -> Tuple[float, List[_Tree]]:
        init = float(np.median(y)) if len(y) else 0.0
        p = np.full(len(y), init, dtype=np.float64)
        ts = []
        for _ in range(n_r):
            tr = _Tree(self.max_depth).fit(X, y - p)
            p += self.lr * tr.predict(X)
            ts.append(tr)
        return init, ts

    def fit(self, train_rows: List[Dict[str, Any]], cal_rows: Optional[List[Dict[str, Any]]] = None) -> "GBDTAdapter":
        feats = [
            extract_features(r["source"], r.get("probe_summary"), use_probe=self.use_probe, has_m=bool(r.get("input_spec", {}).get("has_m")))
            for r in train_rows
        ]
        X = np.stack([f["global_vec"] for f in feats], axis=0).astype(np.float64)
        yt = np.asarray([CLASS_ID[r["time_class"]] for r in train_rows], dtype=np.int64)
        ys = np.asarray([CLASS_ID[r["space_class"]] for r in train_rows], dtype=np.int64)
        ytc = np.asarray([math.log10(max(float(r["coef_time"]), 1e-4)) for r in train_rows], dtype=np.float64)
        ysc = np.asarray([math.log10(max(float(r["coef_mem"]), 1e-1)) for r in train_rows], dtype=np.float64)

        self.t_init, self.t_trees = self._fit_cls(X, yt)
        self.s_init, self.s_trees = self._fit_cls(X, ys)
        self.tc_init, self.tc_trees = self._fit_reg(X, ytc)
        self.sc_init, self.sc_trees = self._fit_reg(X, ysc)

        lx, ly = [], []
        for r, f in zip(train_rows, feats):
            bm = {}
            for ll in r.get("line_labels", []):
                if ll.get("resource") == "time":
                    bm[int(ll["lineno"])] = max(bm.get(int(ll["lineno"]), 0.0), float(ll["share"]))
            for i, ln in enumerate(f["line_nos"]):
                lx.append(f["line_mat"][i])
                ly.append(bm.get(int(ln), 0.0))
        if lx:
            self.bl_init, self.bl_trees = self._fit_reg(np.stack(lx, axis=0).astype(np.float64), np.asarray(ly, dtype=np.float64), n_r=22)

        if cal_rows:
            self.temp_t = self._fit_temp(cal_rows, "time")
            self.temp_s = self._fit_temp(cal_rows, "space")
        return self

    def _logits(self, X: np.ndarray, init: np.ndarray, rnds: List[List[_Tree]]) -> np.ndarray:
        F = np.tile(init, (X.shape[0], 1))
        for ts in rnds:
            for k, tr in enumerate(ts):
                F[:, k] += self.lr * tr.predict(X)
        return F

    def _pred_reg(self, X: np.ndarray, init: float, ts: List[_Tree]) -> np.ndarray:
        p = np.full(X.shape[0], init, dtype=np.float64)
        for tr in ts:
            p += self.lr * tr.predict(X)
        return p

    def _fit_temp(self, cal_rows: List[Dict[str, Any]], key: str) -> float:
        feats = [extract_features(r["source"], r.get("probe_summary"), use_probe=self.use_probe, has_m=bool(r.get("input_spec", {}).get("has_m"))) for r in cal_rows]
        X = np.stack([f["global_vec"] for f in feats], axis=0).astype(np.float64)
        y = np.asarray([CLASS_ID[r[f"{key}_class"]] for r in cal_rows], dtype=np.int64)
        L = self._logits(X, self.t_init if key == "time" else self.s_init, self.t_trees if key == "time" else self.s_trees)
        best_t, best_nll = 1.0, float("inf")
        for temp in (0.5, 0.75, 1.0, 1.35, 1.8, 2.5):
            P = _softmax(L / temp)
            nll = -float(np.mean(np.log(np.maximum(P[np.arange(len(y)), y], 1e-12))))
            if nll < best_nll:
                best_nll, best_t = nll, temp
        return best_t

    def param_count(self) -> int:
        c = self.K * 2 + 3
        for rnd in self.t_trees + self.s_trees:
            for t in rnd:
                c += t.count_params()
        for t in self.tc_trees + self.sc_trees + self.bl_trees:
            c += t.count_params()
        return c

    def artifact_bytes(self) -> int:
        return os.path.getsize(self._path) if (self._path and os.path.exists(self._path)) else 0

    def save_json(self, path: str) -> None:
        self._path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "format": "cliffnet-v4-gbdt", "use_probe": self.use_probe, "lr": self.lr,
            "temp_t": self.temp_t, "temp_s": self.temp_s,
            "t_init": self.t_init.tolist(), "s_init": self.s_init.tolist(),
            "tc_init": self.tc_init, "sc_init": self.sc_init, "bl_init": self.bl_init,
            "t_trees": [[t.node for t in rnd] for rnd in self.t_trees],
            "s_trees": [[t.node for t in rnd] for rnd in self.s_trees],
            "tc_trees": [t.node for t in self.tc_trees],
            "sc_trees": [t.node for t in self.sc_trees],
            "bl_trees": [t.node for t in self.bl_trees],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load_json(cls, path: str) -> "GBDTAdapter":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        obj = cls(use_probe=bool(d["use_probe"]), lr=float(d["lr"]))
        obj.temp_t = float(d["temp_t"]); obj.temp_s = float(d["temp_s"])
        obj.t_init = np.asarray(d["t_init"], dtype=np.float64)
        obj.s_init = np.asarray(d["s_init"], dtype=np.float64)
        obj.tc_init = float(d["tc_init"]); obj.sc_init = float(d["sc_init"]); obj.bl_init = float(d["bl_init"])

        def mk(nd: Dict[str, Any]) -> _Tree:
            t = _Tree(); t.node = nd; return t

        obj.t_trees = [[mk(nd) for nd in rnd] for rnd in d["t_trees"]]
        obj.s_trees = [[mk(nd) for nd in rnd] for rnd in d["s_trees"]]
        obj.tc_trees = [mk(nd) for nd in d["tc_trees"]]
        obj.sc_trees = [mk(nd) for nd in d["sc_trees"]]
        obj.bl_trees = [mk(nd) for nd in d["bl_trees"]]
        obj._path = path
        return obj

    def predict(self, source: str, n_param: str, *, budget: str = "1s", knee_resource: str = "time",
                ops_per_sec: float = 5e6, probe_summary=None, has_m: bool = False, abstain_threshold: float = 0.0) -> Tuple[str, Dict[str, Any]]:
        f = extract_features(source, probe_summary, use_probe=self.use_probe, has_m=has_m)
        X = f["global_vec"][None, :].astype(np.float64)
        tp = _softmax(self._logits(X, self.t_init, self.t_trees) / self.temp_t)[0]
        sp = _softmax(self._logits(X, self.s_init, self.s_trees) / self.temp_s)[0]
        ti, si = int(np.argmax(tp)), int(np.argmax(sp))
        tc, sc = CLASS_NAMES[ti], CLASS_NAMES[si]
        t_ops = float(10.0 ** max(-4.0, min(6.0, self._pred_reg(X, self.tc_init, self.tc_trees)[0])))
        s_byt = float(10.0 ** max(-1.0, min(8.0, self._pred_reg(X, self.sc_init, self.sc_trees)[0])))
        blame = []
        if self.bl_trees and f["line_mat"].shape[0] > 0:
            ls = np.maximum(0.0, self._pred_reg(f["line_mat"].astype(np.float64), self.bl_init, self.bl_trees))
            order = np.argsort(-ls)[:4]
            tot = float(np.sum(ls[order])) or 1.0
            for rk, oi in enumerate(order):
                sh = float(ls[oi]) / tot
                blame.append({
                    "line": int(f["line_nos"][int(oi)]),
                    "role": "dominant" if rk == 0 else ("contributing" if sh >= 0.12 else "constant_factor"),
                    "resource": "time",
                    "class": tc if rk == 0 else sc,
                    "share": round(max(0.0, min(1.0, sh)), 4),
                    "confidence": round(float(max(0.15, min(0.98, tp[ti] * (1.0 if rk == 0 else 0.72)))), 4),
                })
        conf = float(0.6 * tp[ti] + 0.4 * sp[si])
        return emit_contract_json(
            size_parameter=n_param, time_class=tc, coef_ops=t_ops,
            time_r2=float(probe_summary.get("t_r2", 0.75)) if (self.use_probe and probe_summary) else 0.70,
            space_class=sc, coef_bytes=s_byt,
            space_r2=float(probe_summary.get("s_r2", 0.70)) if (self.use_probe and probe_summary) else 0.65,
            budget=budget, knee_resource=knee_resource, ops_per_sec=ops_per_sec,
            blame_items=blame, confidence=conf, abstain_threshold=abstain_threshold,
        )
