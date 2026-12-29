"""From-scratch pure-NumPy Multi-Task AST Self-Attention Network (CliffNet).

Architecture (per Python snippet represented as L x 36 AST node matrix):
    X (L, 36) -> Linear+Bias -> GELU -> Residual FFN + LayerNorm
              -> Single/Multi-Head Masked Self-Attention (Q, K, V) + Residual + LayerNorm
              -> Learned Query Attention Pooling (supervised toward bottleneck line!)
              -> Pooled embedding h (D,)
              -> 4 Joint Heads: alpha (time exp), log10_c (latency intercept),
                                beta (memory exp), logits (7-class Big-O)

Every gradient is analytically derived in NumPy and checked via finite differences.
"""

from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .parser import CLASSES, NODE_FEAT_DIM

NUM_CLASSES = len(CLASSES)


def _gelu(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * (x ** 3))
    return 0.5 * x * (1.0 + np.tanh(u))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * (x ** 3))
    th = np.tanh(u)
    sech2 = 1.0 - th * th
    du = c * (1.0 + 3.0 * 0.044715 * (x ** 2))
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * du


def _softmax(x: np.ndarray, axis: int = -1, mask: Optional[np.ndarray] = None) -> np.ndarray:
    z = x.copy()
    if mask is not None:
        z = np.where(mask, z, -1e9)
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    if mask is not None:
        e = np.where(mask, e, 0.0)
    denom = np.sum(e, axis=axis, keepdims=True)
    return e / np.maximum(denom, 1e-12)


def _layernorm_fwd(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xhat = (x - mean) * inv_std
    out = xhat * gamma + beta
    return out, (xhat, inv_std, gamma)


def _layernorm_bwd(dout: np.ndarray, cache) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xhat, inv_std, gamma = cache
    dgamma = np.sum(dout * xhat, axis=tuple(range(dout.ndim - 1)))
    dbeta = np.sum(dout, axis=tuple(range(dout.ndim - 1)))
    dxhat = dout * gamma
    d = dxhat.shape[-1]
    dx = (inv_std / d) * (
        d * dxhat - np.sum(dxhat, axis=-1, keepdims=True) - xhat * np.sum(dxhat * xhat, axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


def _huber_loss_and_grad(pred: np.ndarray, target: np.ndarray, delta: float = 0.5) -> Tuple[float, np.ndarray]:
    diff = pred - target
    adiff = np.abs(diff)
    quad = adiff <= delta
    loss = np.where(quad, 0.5 * diff * diff, delta * (adiff - 0.5 * delta))
    grad = np.where(quad, diff, delta * np.sign(diff))
    return float(np.mean(loss)), grad / max(1, pred.size)


class CliffNetModel:
    """Compact pure-NumPy AST Self-Attention Multi-Task Neural Network."""

    def __init__(
        self,
        in_dim: int = NODE_FEAT_DIM,
        d_model: int = 40,
        num_classes: int = NUM_CLASSES,
        use_attention: bool = True,
        seed: int = 42,
    ) -> None:
        self.in_dim = in_dim
        self.d_model = d_model
        self.num_classes = num_classes
        self.use_attention = use_attention
        rng = np.random.default_rng(seed)

        def glorot(fan_in: int, fan_out: int) -> np.ndarray:
            lim = math.sqrt(6.0 / (fan_in + fan_out))
            return rng.uniform(-lim, lim, size=(fan_in, fan_out)).astype(np.float64)

        self.params: Dict[str, np.ndarray] = {
            # Input encoder
            "W_in": glorot(in_dim, d_model),
            "b_in": np.zeros(d_model, dtype=np.float64),
            "ln1_g": np.ones(d_model, dtype=np.float64),
            "ln1_b": np.zeros(d_model, dtype=np.float64),
            # Self-attention (single head with residual — lean, interpretable, exact backprop)
            "W_q": glorot(d_model, d_model),
            "W_k": glorot(d_model, d_model),
            "W_v": glorot(d_model, d_model),
            "W_o": glorot(d_model, d_model),
            "b_o": np.zeros(d_model, dtype=np.float64),
            "ln2_g": np.ones(d_model, dtype=np.float64),
            "ln2_b": np.zeros(d_model, dtype=np.float64),
            # Residual FFN
            "W_f1": glorot(d_model, d_model * 2),
            "b_f1": np.zeros(d_model * 2, dtype=np.float64),
            "W_f2": glorot(d_model * 2, d_model),
            "b_f2": np.zeros(d_model, dtype=np.float64),
            "ln3_g": np.ones(d_model, dtype=np.float64),
            "ln3_b": np.zeros(d_model, dtype=np.float64),
            # Learned Attention Pooling (attribution vector over AST nodes)
            "w_pool": glorot(d_model, 1).reshape(d_model),
            "b_pool": np.zeros(1, dtype=np.float64),
            # Multi-task output heads: [alpha, log10_c, beta] + class logits
            "W_reg": glorot(d_model, 3),
            "b_reg": np.array([1.2, -5.0, 0.5], dtype=np.float64),
            "W_cls": glorot(d_model, num_classes),
            "b_cls": np.zeros(num_classes, dtype=np.float64),
        }

        # Calibration quantiles & OOD centroid populated via calibrate_conformal()
        self.conformal: Dict[str, float] = {
            "alpha_q90": 0.35,
            "beta_q90": 0.35,
            "logc_q90": 0.65,
            "temperature": 1.0,
            "ece_before": 0.0,
            "ece_after": 0.0,
            "ood_dist_p95": 4.0,
        }

        self.feat_mean = np.zeros(in_dim, dtype=np.float64)
        self.feat_std = np.ones(in_dim, dtype=np.float64)
        self.ood_centroid = np.zeros(d_model, dtype=np.float64)

    def count_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def fit_normalizer(self, x_list: List[np.ndarray]) -> None:
        all_rows = np.concatenate(x_list, axis=0)
        # Keep sparse binary/bounded AST features in [0, 1]-friendly range to prevent
        # 20x-30x logit spikes on rare cues in unseen OOD programs.
        self.feat_mean = np.zeros(self.in_dim, dtype=np.float64)
        std = np.std(all_rows, axis=0)
        self.feat_std = np.maximum(std, 0.35)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.feat_mean) / self.feat_std

    def forward_single(self, x_raw: np.ndarray):
        """Forward pass for one snippet x_raw of shape (L, in_dim)."""
        p = self.params
        x = self.normalize(x_raw)
        L = x.shape[0]
        scale = 1.0 / math.sqrt(float(self.d_model))

        # 1. Input projection + GELU + LN1
        z1 = x @ p["W_in"] + p["b_in"]
        h0 = _gelu(z1)
        h1, ln1_cache = _layernorm_fwd(h0, p["ln1_g"], p["ln1_b"])

        # 2. Masked Self-Attention block (disabled cleanly for mean-pool ablation!)
        if self.use_attention:
            Q = h1 @ p["W_q"]
            K = h1 @ p["W_k"]
            V = h1 @ p["W_v"]
            scores = (Q @ K.T) * scale
            A = _softmax(scores, axis=-1)
            ctx = A @ V
            attn_out = ctx @ p["W_o"] + p["b_o"]
            h2_in = h1 + attn_out
            h2, ln2_cache = _layernorm_fwd(h2_in, p["ln2_g"], p["ln2_b"])
        else:
            Q = K = V = scores = A = ctx = attn_out = None
            h2_in = h1
            h2, ln2_cache = h1, None

        # 3. Residual FFN + LN3
        zf1 = h2 @ p["W_f1"] + p["b_f1"]
        hf1 = _gelu(zf1)
        hf2 = hf1 @ p["W_f2"] + p["b_f2"]
        h3_in = h2 + hf2
        h3, ln3_cache = _layernorm_fwd(h3_in, p["ln3_g"], p["ln3_b"])

        # 4. Pooling (Learned Attention Pooling vs Mean Pooling ablation)
        if self.use_attention:
            pool_scores = h3 @ p["w_pool"] + p["b_pool"][0]  # (L,)
            pool_w = _softmax(pool_scores, axis=-1)
        else:
            pool_scores = np.zeros(L, dtype=np.float64)
            pool_w = np.full(L, 1.0 / L, dtype=np.float64)
        pooled = pool_w @ h3  # (D,)

        # 5. Joint output heads
        reg = pooled @ p["W_reg"] + p["b_reg"]  # [alpha, log10_c, beta]
        logits = pooled @ p["W_cls"] + p["b_cls"]  # (num_classes,)
        probs = _softmax(logits / max(0.1, self.conformal.get("temperature", 1.0)), axis=-1)

        cache = (
            x, z1, h0, h1, ln1_cache,
            Q, K, V, A, ctx, h2, ln2_cache,
            zf1, hf1, h3, ln3_cache,
            pool_w, pooled, reg, logits, scale,
        )
        return {
            "alpha": float(reg[0]),
            "log10_c": float(reg[1]),
            "beta": float(reg[2]),
            "logits": logits,
            "probs": probs,
            "attn": pool_w,
            "pooled": pooled,
        }, cache

    def loss_and_grads_single(
        self,
        x_raw: np.ndarray,
        target_alpha: float,
        target_logc: float,
        target_beta: float,
        target_class: int,
        target_attn: Optional[np.ndarray] = None,
        w_reg: Tuple[float, float, float] = (1.6, 0.25, 1.0),
        w_cls: float = 1.0,
        w_attn: float = 0.65,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        pred, cache = self.forward_single(x_raw)
        (
            x, z1, h0, h1, ln1_cache,
            Q, K, V, A, ctx, h2, ln2_cache,
            zf1, hf1, h3, ln3_cache,
            pool_w, pooled, reg, logits, scale,
        ) = cache
        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}

        # --- Multi-task losses ---
        l_a, ga = _huber_loss_and_grad(reg[0:1], np.array([target_alpha]), delta=0.45)
        l_c, gc = _huber_loss_and_grad(reg[1:2], np.array([target_logc]), delta=0.75)
        l_b, gb = _huber_loss_and_grad(reg[2:3], np.array([target_beta]), delta=0.45)

        dreg = np.array([w_reg[0] * ga[0], w_reg[1] * gc[0], w_reg[2] * gb[0]], dtype=np.float64)
        loss_reg = w_reg[0] * l_a + w_reg[1] * l_c + w_reg[2] * l_b

        probs = _softmax(logits, axis=-1)
        loss_cls = -math.log(max(float(probs[target_class]), 1e-12)) * w_cls
        dlogits = probs.copy()
        dlogits[target_class] -= 1.0
        dlogits *= w_cls

        # Supervised attention attribution loss (KL(target_attn || pool_w))
        loss_attn = 0.0
        dpool_scores = np.zeros_like(pool_w)
        if self.use_attention and target_attn is not None and float(np.sum(target_attn)) > 0:
            t_norm = target_attn / float(np.sum(target_attn))
            loss_attn = w_attn * float(-np.sum(t_norm * np.log(np.maximum(pool_w, 1e-12))))
            dpool_scores = w_attn * (pool_w - t_norm)

        total_loss = loss_reg + loss_cls + loss_attn

        # --- Backprop: Output heads ---
        grads["W_reg"] += np.outer(pooled, dreg)
        grads["b_reg"] += dreg
        grads["W_cls"] += np.outer(pooled, dlogits)
        grads["b_cls"] += dlogits

        dpooled = p["W_reg"] @ dreg + p["W_cls"] @ dlogits

        # --- Backprop: Pooling ---
        if self.use_attention:
            dpool_w = h3 @ dpooled  # (L,)
            dh3 = np.outer(pool_w, dpooled)
            # Softmax Jacobian on pool_w
            dot_pw = float(np.sum(dpool_w * pool_w))
            dpool_scores_total = dpool_scores + pool_w * (dpool_w - dot_pw)
            grads["w_pool"] += h3.T @ dpool_scores_total
            grads["b_pool"][0] += float(np.sum(dpool_scores_total))
            dh3 += np.outer(dpool_scores_total, p["w_pool"])
        else:
            dh3 = np.outer(pool_w, dpooled)

        # --- Backprop: LN3 + Residual FFN ---
        dh3_in, dg3, db3 = _layernorm_bwd(dh3, ln3_cache)
        grads["ln3_g"] += dg3
        grads["ln3_b"] += db3

        dh2 = dh3_in.copy()
        dhf2 = dh3_in
        grads["W_f2"] += hf1.T @ dhf2
        grads["b_f2"] += np.sum(dhf2, axis=0)
        dhf1 = dhf2 @ p["W_f2"].T
        dzf1 = dhf1 * _gelu_grad(zf1)
        grads["W_f1"] += h2.T @ dzf1
        grads["b_f1"] += np.sum(dzf1, axis=0)
        dh2 += dzf1 @ p["W_f1"].T

        # --- Backprop: Self-Attention ---
        if self.use_attention:
            dh2_in, dg2, db2 = _layernorm_bwd(dh2, ln2_cache)
            grads["ln2_g"] += dg2
            grads["ln2_b"] += db2
            dh1 = dh2_in.copy()
            dattn_out = dh2_in
            grads["W_o"] += ctx.T @ dattn_out
            grads["b_o"] += np.sum(dattn_out, axis=0)
            dctx = dattn_out @ p["W_o"].T
            dA = dctx @ V.T
            dV = A.T @ dctx
            dot_A = np.sum(dA * A, axis=-1, keepdims=True)
            dscores = A * (dA - dot_A) * scale
            dQ = dscores @ K
            dK = dscores.T @ Q
            grads["W_q"] += h1.T @ dQ
            grads["W_k"] += h1.T @ dK
            grads["W_v"] += h1.T @ dV
            dh1 += dQ @ p["W_q"].T + dK @ p["W_k"].T + dV @ p["W_v"].T
        else:
            dh1 = dh2

        # --- Backprop: LN1 + Input encoder ---
        dh0, dg1, db1 = _layernorm_bwd(dh1, ln1_cache)
        grads["ln1_g"] += dg1
        grads["ln1_b"] += db1
        dz1 = dh0 * _gelu_grad(z1)
        grads["W_in"] += x.T @ dz1
        grads["b_in"] += np.sum(dz1, axis=0)

        return float(total_loss), grads

    def predict(self, x_raw: np.ndarray) -> Dict[str, object]:
        out = self.forward_single(x_raw)[0]
        pred_cls_idx = int(np.argmax(out["probs"]))
        q_a = float(self.conformal.get("alpha_q90", 0.35))
        q_b = float(self.conformal.get("beta_q90", 0.35))
        alpha = max(0.0, min(3.8, out["alpha"]))
        beta = max(0.0, min(2.8, out["beta"]))
        probs = out["probs"]
        entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
        max_ent = math.log(float(self.num_classes))
        norm_ent = entropy / max(max_ent, 1e-9)
        ood_dist = float(np.linalg.norm(out["pooled"] - self.ood_centroid))
        ood_limit = max(0.5, float(self.conformal.get("ood_dist_p95", 4.0)))
        trust_tier = (
            "high"
            if (ood_dist <= ood_limit * 1.15 and float(probs[pred_cls_idx]) >= 0.72)
            else "moderate"
            if (ood_dist <= ood_limit * 1.75 and float(probs[pred_cls_idx]) >= 0.45)
            else "low"
        )
        return {
            "alpha": alpha,
            "alpha_interval": [max(0.0, alpha - q_a), min(3.8, alpha + q_a)],
            "log10_c": out["log10_c"],
            "beta": beta,
            "beta_interval": [max(0.0, beta - q_b), min(2.8, beta + q_b)],
            "class_idx": pred_cls_idx,
            "big_o": CLASSES[pred_cls_idx],
            "class_probs": {CLASSES[i]: round(float(probs[i]), 4) for i in range(self.num_classes)},
            "confidence": round(float(probs[pred_cls_idx]), 4),
            "predictive_entropy": round(norm_ent, 4),
            "ood_distance": round(ood_dist, 4),
            "trust_tier": trust_tier,
            "attn": out["attn"],
        }

    def compute_ece(self, samples: List[Dict[str, object]], temperature: float = 1.0, bins: int = 10) -> float:
        confs, accs = [], []
        for s in samples:
            logits = self.forward_single(s["x"])[0]["logits"]
            probs = _softmax(logits / max(0.1, temperature), axis=-1)
            pred = int(np.argmax(probs))
            confs.append(float(probs[pred]))
            accs.append(1.0 if pred == int(s["class_idx"]) else 0.0)
        if not confs:
            return 0.0
        ece = 0.0
        n = len(confs)
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            idxs = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
            if not idxs:
                continue
            avg_c = sum(confs[i] for i in idxs) / len(idxs)
            avg_a = sum(accs[i] for i in idxs) / len(idxs)
            ece += (len(idxs) / n) * abs(avg_a - avg_c)
        return round(float(ece), 4)

    def fit_temperature(self, val_samples: List[Dict[str, object]]) -> float:
        """Grid-searches softmax temperature on validation set to minimize NLL (reduces overconfidence)."""
        if not val_samples:
            return 1.0
        cached = [(self.forward_single(s["x"])[0]["logits"], int(s["class_idx"])) for s in val_samples]
        best_t = 1.0
        best_nll = float("inf")
        for t in [0.5, 0.7, 0.85, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0]:
            nll = 0.0
            for logits, yt in cached:
                p = _softmax(logits / t, axis=-1)
                nll -= math.log(max(float(p[yt]), 1e-12))
            nll /= len(cached)
            if nll < best_nll:
                best_nll = nll
                best_t = t
        return float(best_t)

    def fit_ood_centroid(self, train_samples: List[Dict[str, object]]) -> None:
        if not train_samples:
            return
        embs = np.array([self.forward_single(s["x"])[0]["pooled"] for s in train_samples], dtype=np.float64)
        self.ood_centroid = np.mean(embs, axis=0)
        dists = np.linalg.norm(embs - self.ood_centroid[None, :], axis=1)
        self.conformal["ood_dist_p95"] = round(float(np.percentile(dists, 95)), 4)

    def calibrate_conformal(
        self,
        cal_samples: List[Dict[str, object]],
        alpha_level: float = 0.10,
        val_samples: Optional[List[Dict[str, object]]] = None,
        train_samples: Optional[List[Dict[str, object]]] = None,
    ) -> Dict[str, float]:
        """Split-conformal calibration + temperature scaling + OOD trust radius."""
        res_a, res_b, res_c = [], [], []
        for s in cal_samples:
            out = self.forward_single(s["x"])[0]
            res_a.append(abs(out["alpha"] - s["alpha"]))
            res_b.append(abs(out["beta"] - s["beta"]))
            res_c.append(abs(out["log10_c"] - s["log10_c"]))

        def q_val(errs: List[float]) -> float:
            if not errs:
                return 0.35
            arr = np.sort(np.array(errs, dtype=np.float64))
            n = len(arr)
            k = min(n - 1, max(0, int(math.ceil((n + 1) * (1.0 - alpha_level))) - 1))
            return float(max(0.08, arr[k]))

        ref = val_samples if val_samples else cal_samples
        ece_before = self.compute_ece(ref, temperature=1.0)
        best_t = self.fit_temperature(ref)
        ece_after = self.compute_ece(ref, temperature=best_t)

        if train_samples:
            self.fit_ood_centroid(train_samples)

        self.conformal = {
            "alpha_q90": round(q_val(res_a), 4),
            "beta_q90": round(q_val(res_b), 4),
            "logc_q90": round(q_val(res_c), 4),
            "temperature": round(best_t, 3),
            "ece_before": ece_before,
            "ece_after": ece_after,
            "ood_dist_p95": round(float(self.conformal.get("ood_dist_p95", 4.0)), 4),
        }
        return self.conformal

    def save_npz(self, path: str) -> None:
        meta = {
            "in_dim": self.in_dim,
            "d_model": self.d_model,
            "num_classes": self.num_classes,
            "use_attention": self.use_attention,
            "conformal": self.conformal,
        }
        payload = {f"p_{k}": v for k, v in self.params.items()}
        payload["feat_mean"] = self.feat_mean
        payload["feat_std"] = self.feat_std
        payload["ood_centroid"] = self.ood_centroid
        payload["meta_json"] = np.array([json.dumps(meta)])
        np.savez_compressed(path, **payload)

    @classmethod
    def load_npz(cls, path: str) -> "CliffNetModel":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"][0]))
        model = cls(
            in_dim=int(meta["in_dim"]),
            d_model=int(meta["d_model"]),
            num_classes=int(meta["num_classes"]),
            use_attention=bool(meta["use_attention"]),
        )
        for k in list(model.params.keys()):
            model.params[k] = data[f"p_{k}"].astype(np.float64)
        model.feat_mean = data["feat_mean"].astype(np.float64)
        model.feat_std = data["feat_std"].astype(np.float64)
        if "ood_centroid" in data:
            model.ood_centroid = data["ood_centroid"].astype(np.float64)
        model.conformal = dict(meta["conformal"])
        return model

    def export_json(self, path: str, decimals: int = 5) -> None:
        """Exports exact trained model weights JSON for zero-dependency browser JS inference."""
        def rnd(arr: np.ndarray):
            return np.round(arr, decimals).tolist()

        payload = {
            "format": "cliffnet-js-v2",
            "classes": CLASSES,
            "in_dim": self.in_dim,
            "d_model": self.d_model,
            "num_classes": self.num_classes,
            "use_attention": self.use_attention,
            "feat_mean": rnd(self.feat_mean),
            "feat_std": rnd(self.feat_std),
            "ood_centroid": rnd(self.ood_centroid),
            "conformal": self.conformal,
            "params": {k: rnd(v) for k, v in self.params.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))


class AdamW:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 4e-3, wd: float = 1e-4) -> None:
        self.lr = lr
        self.wd = wd
        self.b1 = 0.9
        self.b2 = 0.999
        self.eps = 1e-8
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray], clip_norm: float = 5.0) -> None:
        self.t += 1
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = math.sqrt(total_sq)
        scale = min(1.0, clip_norm / max(norm, 1e-12))

        bc1 = 1.0 - (self.b1 ** self.t)
        bc2 = 1.0 - (self.b2 ** self.t)
        for k, p in params.items():
            g = grads[k] * scale
            if k.startswith("W_"):
                p -= self.lr * self.wd * p
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def finite_difference_grad_check(seed: int = 7) -> Dict[str, float]:
    """Verifies analytical backprop against central finite differences on every parameter tensor."""
    rng = np.random.default_rng(seed)
    model = CliffNetModel(in_dim=NODE_FEAT_DIM, d_model=8, num_classes=NUM_CLASSES, use_attention=True, seed=seed)
    x = rng.normal(size=(5, NODE_FEAT_DIM))
    t_attn = np.array([0.0, 0.2, 0.8, 0.0, 0.0])
    _, grads = model.loss_and_grads_single(x, 1.8, -4.5, 1.0, 4, target_attn=t_attn)

    eps = 1e-6
    max_rel = 0.0
    per_param: Dict[str, float] = {}
    for k, arr in model.params.items():
        worst = 0.0
        # Check up to 6 entries per tensor for speed
        flat_idx = np.linspace(0, arr.size - 1, min(6, arr.size), dtype=int)
        for idx in flat_idx:
            orig = arr.flat[idx]
            arr.flat[idx] = orig + eps
            lp, _ = model.loss_and_grads_single(x, 1.8, -4.5, 1.0, 4, target_attn=t_attn)
            arr.flat[idx] = orig - eps
            lm, _ = model.loss_and_grads_single(x, 1.8, -4.5, 1.0, 4, target_attn=t_attn)
            arr.flat[idx] = orig
            num = (lp - lm) / (2.0 * eps)
            ana = float(grads[k].flat[idx])
            rel = abs(num - ana) / max(1e-7, abs(num) + abs(ana))
            worst = max(worst, rel)
        per_param[k] = round(worst, 8)
        max_rel = max(max_rel, worst)
    return {"max_relative_error": max_rel, "per_param": per_param}
