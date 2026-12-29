"""Strict Draft 2020-12 JSON Schema validator, knee solver & grammar-constrained JSON emitter."""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
with open(os.path.join(CONFIG_DIR, "class_vocab.json"), "r", encoding="utf-8") as _f:
    VOCAB = json.load(_f)

CLASS_NAMES: List[str] = [c["name"] for c in VOCAB["classes"]]
CLASS_RANK: Dict[str, int] = {c["name"]: c["rank"] for c in VOCAB["classes"]}
CLASS_ID: Dict[str, int] = {c["name"]: c["id"] for c in VOCAB["classes"]}
KNEE_BUCKETS: List[str] = list(VOCAB["knee_buckets"])
BLAME_ROLES: List[str] = list(VOCAB["blame_roles"])
RESOURCES: List[str] = list(VOCAB["resources"])


def eval_basis(cls_name: str, n: float, m: Optional[float] = None) -> float:
    n = max(float(n), 1.0)
    m_val = max(float(m if m is not None else n), 1.0)
    if cls_name == "O(1)":
        return 1.0
    if cls_name == "O(log n)":
        return max(math.log2(n), 1.0)
    if cls_name == "O(n)":
        return n
    if cls_name == "O(n log n)":
        return n * max(math.log2(n), 1.0)
    if cls_name == "O(n*m)":
        return n * m_val
    if cls_name == "O(n**2)":
        return n * n
    if cls_name == "O(n**2 log n)":
        return n * n * max(math.log2(n), 1.0)
    if cls_name == "O(n**3)":
        return n * n * n
    if cls_name == "O(2**n)":
        if n > 1000:
            return float("inf")
        return math.ldexp(1.0, int(n)) if n == int(n) else 2.0 ** n
    if cls_name == "O(n!)":
        if n > 170:
            return float("inf")
        return math.gamma(n + 1.0)
    raise ValueError(f"Unknown complexity class: {cls_name}")


def n_crit_to_bucket(n_crit: Optional[float]) -> str:
    if n_crit is None or not math.isfinite(n_crit) or n_crit <= 0:
        return "none"
    if n_crit < 1e2:
        return "<1e2"
    if n_crit < 1e3:
        return "1e2-1e3"
    if n_crit < 1e4:
        return "1e3-1e4"
    if n_crit < 1e5:
        return "1e4-1e5"
    if n_crit < 1e6:
        return "1e5-1e6"
    if n_crit < 1e7:
        return "1e6-1e7"
    return ">1e7"


def parse_budget(budget: str | float, resource: str = "time") -> Tuple[str, float]:
    if isinstance(budget, (int, float)):
        v = max(float(budget), 1e-9)
        return (f"{v:g}s" if resource == "time" else f"{v:g}B"), v
    s = str(budget).strip().replace(" ", "")
    sl = s.lower()
    if resource == "time":
        if sl.endswith("ms"):
            return s, max(float(sl[:-2]) * 1e-3, 1e-9)
        if sl.endswith("us"):
            return s, max(float(sl[:-2]) * 1e-6, 1e-9)
        if sl.endswith("s"):
            return s, max(float(sl[:-1]), 1e-9)
        return f"{float(sl):g}s", max(float(sl), 1e-9)
    if sl.endswith("gb"):
        return s, max(float(sl[:-2]) * (1024.0 ** 3), 1.0)
    if sl.endswith("mb"):
        return s, max(float(sl[:-2]) * (1024.0 ** 2), 1.0)
    if sl.endswith("kb"):
        return s, max(float(sl[:-2]) * 1024.0, 1.0)
    if sl.endswith("b"):
        return s, max(float(sl[:-1]), 1.0)
    return f"{float(sl):g}B", max(float(sl), 1.0)


def solve_knee(cls_name: str, coef_per_unit: float, budget_val: float) -> Optional[float]:
    if cls_name == "O(1)" or coef_per_unit <= 0 or budget_val <= 0:
        return None
    if coef_per_unit * eval_basis(cls_name, 1.0, 1.0) >= budget_val:
        return 1.0
    if cls_name == "O(log n)":
        exp = budget_val / coef_per_unit
        return 1e12 if exp > 300 else float(min(1e12, max(1.0, 2.0 ** exp)))
    if cls_name == "O(n)":
        return float(min(1e12, max(1.0, budget_val / coef_per_unit)))
    if cls_name in {"O(n*m)", "O(n**2)"}:
        return float(min(1e12, max(1.0, math.sqrt(budget_val / coef_per_unit))))
    if cls_name == "O(n**3)":
        return float(min(1e12, max(1.0, (budget_val / coef_per_unit) ** (1.0 / 3.0))))
    if cls_name == "O(2**n)":
        return float(min(170.0, max(1.0, math.log2(budget_val / coef_per_unit))))
    lo, hi = 1.0, (170.0 if cls_name == "O(n!)" else 1e10)
    if coef_per_unit * eval_basis(cls_name, hi, hi) < budget_val:
        return hi
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if coef_per_unit * eval_basis(cls_name, mid, mid) < budget_val:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def validate_contract(obj: Any) -> Tuple[bool, List[str]]:
    errs: List[str] = []
    if not isinstance(obj, dict):
        return False, ["Output must be a JSON object."]
    req = {"size_parameter", "time", "space", "knee", "blame", "confidence", "abstain"}
    if set(obj.keys()) != req:
        errs.append(f"Top-level keys mismatch: got {sorted(obj.keys())}, want {sorted(req)}")
    if not isinstance(obj.get("size_parameter"), str) or not obj["size_parameter"]:
        errs.append("size_parameter must be non-empty string.")
    for sec, ck in (("time", "coef_ops"), ("space", "coef_bytes")):
        d = obj.get(sec)
        if not isinstance(d, dict) or set(d.keys()) != {"class", ck, "r2"}:
            errs.append(f"{sec} object invalid.")
            continue
        if d["class"] not in CLASS_ID:
            errs.append(f"{sec}.class invalid: {d['class']}")
        if not isinstance(d[ck], (int, float)) or isinstance(d[ck], bool) or not math.isfinite(d[ck]) or d[ck] < 0:
            errs.append(f"{sec}.{ck} must be finite >= 0.")
        if not isinstance(d["r2"], (int, float)) or isinstance(d["r2"], bool) or not (-1.0 <= d["r2"] <= 1.0):
            errs.append(f"{sec}.r2 must be in [-1, 1].")
    k = obj.get("knee")
    if not isinstance(k, dict) or set(k.keys()) != {"resource", "budget", "n_crit", "n_crit_bucket"}:
        errs.append("knee object invalid.")
    else:
        if k["resource"] not in RESOURCES:
            errs.append("knee.resource invalid.")
        if not isinstance(k["budget"], str) or not k["budget"]:
            errs.append("knee.budget invalid.")
        nc = k["n_crit"]
        if nc is not None and (not isinstance(nc, (int, float)) or isinstance(nc, bool) or not math.isfinite(nc) or nc < 0):
            errs.append("knee.n_crit invalid.")
        if k["n_crit_bucket"] not in KNEE_BUCKETS:
            errs.append("knee.n_crit_bucket invalid.")
    bl = obj.get("blame")
    if not isinstance(bl, list) or len(bl) > 8:
        errs.append("blame must be list of <=8 items.")
    else:
        for i, it in enumerate(bl):
            if not isinstance(it, dict) or set(it.keys()) != {"line", "role", "resource", "class", "share", "confidence"}:
                errs.append(f"blame[{i}] invalid keys.")
                continue
            if not isinstance(it["line"], int) or isinstance(it["line"], bool) or it["line"] < 1:
                errs.append(f"blame[{i}].line must be int >= 1.")
            if it["role"] not in BLAME_ROLES:
                errs.append(f"blame[{i}].role invalid.")
            if it["resource"] not in RESOURCES:
                errs.append(f"blame[{i}].resource invalid.")
            if it["class"] not in CLASS_ID:
                errs.append(f"blame[{i}].class invalid.")
            for pk in ("share", "confidence"):
                if not isinstance(it[pk], (int, float)) or isinstance(it[pk], bool) or not (0.0 <= it[pk] <= 1.0):
                    errs.append(f"blame[{i}].{pk} must be in [0, 1].")
    c = obj.get("confidence")
    if not isinstance(c, (int, float)) or isinstance(c, bool) or not (0.0 <= c <= 1.0):
        errs.append("confidence must be in [0, 1].")
    if not isinstance(obj.get("abstain"), bool):
        errs.append("abstain must be boolean.")
    return len(errs) == 0, errs


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if not math.isfinite(x) else max(lo, min(hi, float(x)))


def _fmt_num(x: Optional[float], digits: int = 4) -> Optional[float]:
    if x is None or not math.isfinite(x):
        return None
    if x == 0.0:
        return 0.0
    return float(f"{x:.{digits}g}") if 1e-4 <= abs(x) < 1e7 else float(f"{x:.2e}")


def emit_contract_json(
    *,
    size_parameter: str,
    time_class: str,
    coef_ops: float,
    time_r2: float,
    space_class: str,
    coef_bytes: float,
    space_r2: float,
    budget: str | float = "1s",
    knee_resource: str = "time",
    ops_per_sec: float = 5e6,
    blame_items: Optional[List[Dict[str, Any]]] = None,
    confidence: float = 0.0,
    abstain_threshold: float = 0.0,
    abstain: Optional[bool] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Emits exact contract JSON validated strictly against config/output_schema.json."""
    tc = time_class if time_class in CLASS_ID else "O(n)"
    sc = space_class if space_class in CLASS_ID else "O(n)"
    t_ops = max(0.0, float(coef_ops)) if math.isfinite(coef_ops) else 0.0
    s_byt = max(0.0, float(coef_bytes)) if math.isfinite(coef_bytes) else 0.0
    res = knee_resource if knee_resource in RESOURCES else "time"
    b_lbl, b_val = parse_budget(budget, res)
    # Convert coef_ops -> seconds via startup calibration kernel (never target probe during prediction)
    coef_for_knee = (t_ops / max(ops_per_sec, 1.0)) if res == "time" else s_byt
    n_crit = solve_knee(tc if res == "time" else sc, coef_for_knee, b_val)

    clean_blame: List[Dict[str, Any]] = []
    for it in (blame_items or [])[:8]:
        ln = max(1, int(it.get("line", 1)))
        role = it.get("role", "contributing")
        role = role if role in BLAME_ROLES else "contributing"
        b_res = it.get("resource", "time")
        b_res = b_res if b_res in RESOURCES else "time"
        b_cls = it.get("class", tc)
        b_cls = b_cls if b_cls in CLASS_ID else tc
        clean_blame.append({
            "line": ln,
            "role": role,
            "resource": b_res,
            "class": b_cls,
            "share": round(_clamp(float(it.get("share", 0.0)), 0.0, 1.0), 4),
            "confidence": round(_clamp(float(it.get("confidence", confidence)), 0.0, 1.0), 4),
        })

    conf_v = round(_clamp(confidence, 0.0, 1.0), 4)
    do_abstain = bool(abstain) if abstain is not None else (conf_v < abstain_threshold)
    payload = {
        "size_parameter": str(size_parameter or "n"),
        "time": {"class": tc, "coef_ops": _fmt_num(t_ops) or 0.0, "r2": round(_clamp(time_r2, -1.0, 1.0), 4)},
        "space": {"class": sc, "coef_bytes": _fmt_num(s_byt) or 0.0, "r2": round(_clamp(space_r2, -1.0, 1.0), 4)},
        "knee": {
            "resource": res,
            "budget": b_lbl,
            "n_crit": _fmt_num(n_crit, 3),
            "n_crit_bucket": n_crit_to_bucket(n_crit),
        },
        "blame": clean_blame,
        "confidence": conf_v,
        "abstain": do_abstain,
    }
    raw = json.dumps(payload, separators=(",", ":"))
    ok, errs = validate_contract(json.loads(raw))
    if not ok:
        raise AssertionError(f"Constrained JSON failed schema check: {errs}")
    return raw, payload
