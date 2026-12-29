"""Mandatory baselines implementing ModelAdapter: always-O(n), static rules + builtin table, probe-only."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

from .adapter import ModelAdapter
from ..data.features import extract_features
from ..schema import emit_contract_json

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config")
BUILTIN_COSTS_PATH = os.path.join(CONFIG_DIR, "builtin_costs.json")


class AlwaysOnAdapter(ModelAdapter):
    name = "always_O(n)"

    def predict(self, source: str, n_param: str, *, budget: str = "1s", knee_resource: str = "time",
                ops_per_sec: float = 5e6, probe_summary=None, has_m: bool = False, abstain_threshold: float = 0.0) -> Tuple[str, Dict[str, Any]]:
        lnos = extract_features(source, None, use_probe=False)["line_nos"]
        blame = [{"line": lnos[0], "role": "dominant", "resource": "time", "class": "O(n)", "share": 1.0, "confidence": 0.2}]
        return emit_contract_json(
            size_parameter=n_param, time_class="O(n)", coef_ops=5.0, time_r2=0.0,
            space_class="O(n)", coef_bytes=32.0, space_r2=0.0, budget=budget,
            knee_resource=knee_resource, ops_per_sec=ops_per_sec, blame_items=blame,
            confidence=0.20, abstain=False,
        )


class StaticRulesAdapter(ModelAdapter):
    name = "static_rules"

    def __init__(self) -> None:
        with open(BUILTIN_COSTS_PATH, "r", encoding="utf-8") as f:
            self.cost_table = json.load(f)

    def artifact_bytes(self) -> int:
        return os.path.getsize(BUILTIN_COSTS_PATH) if os.path.exists(BUILTIN_COSTS_PATH) else 0

    def predict(self, source: str, n_param: str, *, budget: str = "1s", knee_resource: str = "time",
                ops_per_sec: float = 5e6, probe_summary=None, has_m: bool = False, abstain_threshold: float = 0.0) -> Tuple[str, Dict[str, Any]]:
        feat = extract_features(source, None, use_probe=False, has_m=has_m)
        fl = feat["flags"]
        mld = feat["max_loop_depth"]

        if fl[13] > 0.5:
            tc, t_ops = "O(n!)", 3.0
        elif fl[14] > 0.5 or fl[11] > 0.5:
            tc, t_ops = "O(2**n)", 4.0
        elif mld >= 3:
            tc, t_ops = "O(n**3)", 3.0
        elif fl[2] > 0.5:
            tc, t_ops = "O(n**2 log n)", 2.5
        elif fl[15] > 0.5 and mld == 2:
            tc, t_ops = "O(n*m)", 3.0
        elif mld >= 2 or fl[4] > 0.5 or fl[5] > 0.5 or fl[6] > 0.5 or fl[7] > 0.5 or fl[18] > 0.5:
            tc, t_ops = "O(n**2)", 3.0
        elif fl[1] > 0.5 or fl[9] > 0.5:
            tc, t_ops = "O(n log n)", 2.0
        elif mld == 1 or fl[8] > 0.5 or fl[12] > 0.5 or fl[16] > 0.5:
            tc, t_ops = "O(n)", 3.0
        elif fl[3] > 0.5:
            tc, t_ops = "O(log n)", 4.0
        else:
            tc, t_ops = "O(1)", 2.0

        if fl[17] > 0.5:
            sc, s_byt = ("O(n*m)", 40.0) if fl[15] > 0.5 else ("O(n**2)", 40.0)
        elif fl[16] > 0.5 or fl[12] > 0.5 or fl[11] > 0.5 or fl[8] > 0.5 or fl[13] > 0.5 or fl[14] > 0.5:
            sc, s_byt = "O(n)", 48.0
        elif fl[9] > 0.5:
            sc, s_byt = "O(log n)", 64.0
        else:
            sc, s_byt = "O(1)", 128.0

        scored: List[Tuple[float, int]] = []
        for i, ln in enumerate(feat["line_nos"]):
            v = feat["line_mat"][i]
            w = (
                4.0 * v[24] + 3.5 * (v[25] + v[22]) + 3.0 * v[12]
                + 2.8 * (v[10] + v[13] + v[14] + v[15] + v[18])
                + 2.0 * (v[11] + v[21] + v[20]) + 1.6 * v[3] + 1.0 * (v[1] + v[4] + v[16]) + 0.2 * v[7]
            )
            scored.append((float(w), int(ln)))
        scored.sort(key=lambda x: (-x[0], x[1]))
        tot = sum(max(x[0], 0.0) for x in scored[:3]) or 1.0
        blame = [
            {
                "line": ln,
                "role": "dominant" if r == 0 else "contributing",
                "resource": "time",
                "class": tc if r == 0 else sc,
                "share": round(max(0.05, sc_w / tot), 4),
                "confidence": 0.72 if r == 0 else 0.52,
            }
            for r, (sc_w, ln) in enumerate(scored[:3])
        ]
        return emit_contract_json(
            size_parameter=n_param, time_class=tc, coef_ops=t_ops, time_r2=0.72,
            space_class=sc, coef_bytes=s_byt, space_r2=0.68, budget=budget,
            knee_resource=knee_resource, ops_per_sec=ops_per_sec, blame_items=blame,
            confidence=0.68, abstain_threshold=abstain_threshold,
        )


class ProbeOnlyAdapter(ModelAdapter):
    name = "probe_only"

    def predict(self, source: str, n_param: str, *, budget: str = "1s", knee_resource: str = "time",
                ops_per_sec: float = 5e6, probe_summary=None, has_m: bool = False, abstain_threshold: float = 0.0) -> Tuple[str, Dict[str, Any]]:
        if not probe_summary:
            return emit_contract_json(
                size_parameter=n_param, time_class="O(n)", coef_ops=0.0, time_r2=0.0,
                space_class="O(n)", coef_bytes=0.0, space_r2=0.0, budget=budget,
                knee_resource=knee_resource, ops_per_sec=ops_per_sec, blame_items=[],
                confidence=0.0, abstain=True,
            )
        tc = probe_summary.get("t_cls", "O(n)")
        sc = probe_summary.get("s_cls", "O(n)")
        t_ops = max(0.0, float(probe_summary.get("t_coef", 0.0)))
        s_byt = max(0.0, float(probe_summary.get("s_coef", 0.0)))
        t_r2 = float(probe_summary.get("t_r2", 0.0))
        s_r2 = float(probe_summary.get("s_r2", 0.0))
        ls = probe_summary.get("line_stats", {})
        ranked = sorted(
            [(float(v.get("count_share", 0.0)) * (1.0 + max(0.0, float(v.get("count_slope", 0.0)))), int(k), float(v.get("count_share", 0.0))) for k, v in ls.items()],
            reverse=True,
        )
        blame = [
            {
                "line": ln,
                "role": "dominant" if i == 0 else "contributing",
                "resource": "time",
                "class": tc if i == 0 else "O(n)",
                "share": round(min(1.0, max(0.02, sh)), 4),
                "confidence": round(max(0.15, min(0.98, t_r2)), 4),
            }
            for i, (_, ln, sh) in enumerate(ranked[:4]) if sh > 0
        ]
        conf = max(0.05, min(0.98, 0.5 * max(0.0, t_r2) + 0.5 * max(0.0, s_r2)))
        return emit_contract_json(
            size_parameter=n_param, time_class=tc, coef_ops=t_ops, time_r2=t_r2,
            space_class=sc, coef_bytes=s_byt, space_r2=s_r2, budget=budget,
            knee_resource=knee_resource, ops_per_sec=ops_per_sec, blame_items=blame,
            confidence=conf, abstain_threshold=abstain_threshold,
        )
