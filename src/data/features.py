"""Compact AST + oracle-probe feature serializer with explicit `no_probe_features` variant."""

from __future__ import annotations

import ast
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from ..schema import CLASS_ID, CLASS_RANK

STATIC_LINE_DIM = 28
PROBE_LINE_DIM = 4
STATIC_GLOBAL_DIM = 24
PROBE_GLOBAL_DIM = 14


def _call_name(node: ast.Call) -> Tuple[str, Optional[str]]:
    if isinstance(node.func, ast.Name):
        return node.func.id, None
    if isinstance(node.func, ast.Attribute):
        recv = node.func.value.id if isinstance(node.func.value, ast.Name) else None
        return node.func.attr, recv
    return "", None


def _max_calls_on_path(node: ast.AST, fn_name: str) -> Tuple[int, int]:
    if isinstance(node, (ast.If, ast.IfExp)):
        tc, th = _max_calls_on_path(node.test, fn_name)
        bns = node.body if isinstance(node.body, list) else [node.body]
        ens = node.orelse if isinstance(node.orelse, list) else [node.orelse]
        bc = bh = ec = eh = 0
        for s in bns:
            c, h = _max_calls_on_path(s, fn_name); bc += c; bh += h
        for s in ens:
            c, h = _max_calls_on_path(s, fn_name); ec += c; eh += h
        return tc + max(bc, ec), th + max(bh, eh)
    if isinstance(node, ast.Call):
        c = h = 0
        if isinstance(node.func, ast.Name) and node.func.id == fn_name:
            c = 1
            d = ast.dump(node)
            if "FloorDiv" in d or "RShift" in d or "Slice" in d:
                h = 1
        for ch in ast.iter_child_nodes(node):
            cc, chh = _max_calls_on_path(ch, fn_name); c += cc; h += chh
        return c, h
    c = h = 0
    for ch in ast.iter_child_nodes(node):
        cc, chh = _max_calls_on_path(ch, fn_name); c += cc; h += chh
    return c, h


def innermost_loop_map(source: str) -> Dict[int, int]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    lm: Dict[int, int] = {}

    def walk(node: ast.AST, cur: Optional[int]) -> None:
        nxt = getattr(node, "lineno", cur) if isinstance(node, (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) else cur
        ln = getattr(node, "lineno", None)
        if ln is not None and nxt is not None:
            lm[int(ln)] = int(nxt)
        for ch in ast.iter_child_nodes(node):
            walk(ch, nxt)

    walk(tree, None)
    return lm


def extract_features(source: str, probe_summary: Optional[Dict[str, Any]] = None, *, use_probe: bool = True, has_m: bool = False) -> Dict[str, Any]:
    """Produces per-line matrix (L, D_l), global vector (D_g,), line numbers & structured text summary."""
    probe = (probe_summary or {}) if use_probe else {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        tree = ast.parse("pass\n")

    hash_vars: Set[str] = set()
    deque_vars: Set[str] = set()
    str_vars: Set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            ts = [t.id for t in n.targets if isinstance(t, ast.Name)]
            v = n.value
            if isinstance(v, (ast.Set, ast.Dict, ast.SetComp, ast.DictComp)):
                hash_vars.update(ts)
            elif isinstance(v, ast.Constant) and isinstance(v.value, str):
                str_vars.update(ts)
            elif isinstance(v, ast.Call):
                cn, _ = _call_name(v)
                if cn in {"set", "dict", "Counter", "defaultdict"}:
                    hash_vars.update(ts)
                elif cn == "deque":
                    deque_vars.update(ts)

    func_rec: Dict[str, Tuple[int, int, bool]] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            mc, mh = _max_calls_on_path(n, n.name)
            memo = any(("lru_cache" in ast.dump(d) or "cache" in ast.dump(d)) for d in n.decorator_list)
            func_rec[n.name] = (mc, mh, memo)

    line_feats: Dict[int, np.ndarray] = {}
    max_ld = 0
    g_flags = np.zeros(STATIC_GLOBAL_DIM, dtype=np.float32)
    builtin_hints: List[str] = []

    def eline(ln: int) -> np.ndarray:
        ln = max(1, int(ln))
        if ln not in line_feats:
            line_feats[ln] = np.zeros(STATIC_LINE_DIM, dtype=np.float32)
        return line_feats[ln]

    def walk(node: ast.AST, ld: int, in_fn: Optional[str]) -> None:
        nonlocal max_ld
        ln = getattr(node, "lineno", None)
        if isinstance(node, ast.FunctionDef):
            mc, mh, memo = func_rec.get(node.name, (0, 0, False))
            if ln is not None:
                vf = eline(ln); vf[0] = 1.0
                if memo:
                    vf[23] = 1.0; g_flags[12] = 1.0; builtin_hints.append(f"L{ln}:memoized")
                if mc >= 2 and mh >= 2:
                    vf[21] = 1.0; g_flags[10] = 1.0
                elif mc >= 2 and not memo:
                    vf[22] = 1.0; g_flags[11] = 1.0; builtin_hints.append(f"L{ln}:branching_rec")
                elif mc == 1 and mh >= 1:
                    vf[20] = 1.0; g_flags[9] = 1.0
                elif mc == 1:
                    vf[19] = 1.0; g_flags[8] = 1.0
            for ch in node.body:
                walk(ch, ld, node.name)
            return

        if isinstance(node, (ast.For, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            is_c = isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and _call_name(node.iter)[0] == "range" and len(node.iter.args) == 1 and isinstance(node.iter.args[0], ast.Constant)
            nd = ld if is_c else ld + 1
            max_ld = max(max_ld, nd)
            if ln is not None:
                vf = eline(ln)
                vf[1 if isinstance(node, ast.For) else 2] = 1.0
                vf[3] = min(1.0, nd / 4.0)
                if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
                    vf[16] = 1.0; g_flags[16] = 1.0
                    if nd >= 2:
                        g_flags[17] = 1.0
            for ch in ast.iter_child_nodes(node):
                walk(ch, nd, in_fn)
            return

        if isinstance(node, ast.While):
            d = ast.dump(node)
            halving = "FloorDiv" in d or "RShift" in d
            nd = ld if halving else ld + 1
            if not halving:
                max_ld = max(max_ld, nd)
            if ln is not None:
                vf = eline(ln); vf[4] = 1.0; vf[3] = min(1.0, nd / 4.0)
                if halving:
                    vf[5] = 1.0; g_flags[3] = 1.0
            for ch in ast.iter_child_nodes(node):
                walk(ch, nd, in_fn)
            return

        if ln is not None:
            vf = eline(ln); vf[3] = max(vf[3], min(1.0, ld / 4.0))
            if isinstance(node, ast.If):
                vf[6] = 1.0
            elif isinstance(node, ast.Return):
                vf[7] = 1.0
            elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
                vf[17] = 1.0
                if ld > 0:
                    vf[18] = 1.0; g_flags[18] = 1.0; builtin_hints.append(f"L{ln}:slice_in_loop")
                else:
                    g_flags[16] = 1.0
            elif isinstance(node, ast.AugAssign):
                vf[8] = 1.0
                if ld > 0 and isinstance(node.target, ast.Name) and node.target.id in str_vars:
                    vf[15] = 1.0; g_flags[7] = 1.0; builtin_hints.append(f"L{ln}:str_concat")
            elif isinstance(node, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                if node.comparators and isinstance(node.comparators[0], ast.Name):
                    cid = node.comparators[0].id
                    if cid in hash_vars:
                        vf[9] = 1.0
                    elif ld > 0:
                        vf[10] = 1.0; g_flags[4] = 1.0; builtin_hints.append(f"L{ln}:in_list")
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                if isinstance(node.left, ast.List) or isinstance(node.right, ast.List):
                    vf[16] = 1.0; g_flags[16] = 1.0
                    if ld > 0:
                        g_flags[17] = 1.0
            elif isinstance(node, ast.Call):
                cn, recv = _call_name(node)
                if cn in {"sorted", "sort"}:
                    vf[11] = 1.0; g_flags[1] = 1.0; g_flags[16] = 1.0
                    builtin_hints.append(f"L{ln}:sort")
                    if ld > 0:
                        vf[12] = 1.0; g_flags[2] = 1.0
                elif cn in {"heappush", "heappop", "bisect_left", "bisect_right"}:
                    vf[5] = 1.0; g_flags[3] = 1.0
                    if ld > 0:
                        g_flags[1] = 1.0
                elif cn in {"pop", "insert"} and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0:
                    if recv not in deque_vars and ld > 0:
                        vf[13] = 1.0; g_flags[5] = 1.0; builtin_hints.append(f"L{ln}:front_shift")
                elif cn in {"index", "count", "remove"} and ld > 0:
                    vf[14] = 1.0; g_flags[6] = 1.0; builtin_hints.append(f"L{ln}:{cn}_in_loop")
                elif cn in {"append", "add", "extend"} and ld > 0:
                    vf[16] = 1.0; g_flags[16] = 1.0
                elif cn in {"list", "set", "dict", "deque", "Counter", "defaultdict"}:
                    g_flags[16] = 1.0
                elif cn == "permutations":
                    vf[24] = 1.0; g_flags[13] = 1.0; builtin_hints.append(f"L{ln}:permutations")
                elif cn == "combinations":
                    vf[25] = 1.0; g_flags[14] = 1.0; builtin_hints.append(f"L{ln}:combinations")
                elif cn in {"sum", "min", "max"} and ld > 0:
                    vf[26] = 1.0; g_flags[19] = 1.0
                if in_fn and cn == in_fn:
                    mc, mh, memo = func_rec.get(in_fn, (0, 0, False))
                    if mc >= 2 and mh >= 2:
                        vf[21] = 1.0
                    elif mc >= 2 and not memo:
                        vf[22] = 1.0
                    elif mc == 1 and mh >= 1:
                        vf[20] = 1.0
                    else:
                        vf[19] = 1.0
                    if memo:
                        vf[23] = 1.0
        for ch in ast.iter_child_nodes(node):
            walk(ch, ld, in_fn)

    walk(tree, 0, None)
    g_flags[0] = min(1.0, max_ld / 4.0)
    g_flags[15] = 1.0 if (has_m and max_ld >= 2) else 0.0
    g_flags[20] = 1.0 if max_ld == 0 else 0.0
    g_flags[21] = 1.0 if max_ld == 1 else 0.0
    g_flags[22] = 1.0 if max_ld == 2 else 0.0
    g_flags[23] = 1.0 if max_ld >= 3 else 0.0

    lnos = sorted(line_feats.keys()) or [1]
    if not line_feats:
        line_feats[1] = np.zeros(STATIC_LINE_DIM, dtype=np.float32)

    pls = probe.get("line_stats", {}) if use_probe else {}
    rows = []
    for pos, ln in enumerate(lnos):
        sv = line_feats[ln].copy()
        sv[27] = pos / max(1, len(lnos) - 1)
        if use_probe:
            ls = pls.get(str(ln), {})
            pv = np.asarray([
                float(ls.get("count_share", 0.0)),
                min(4.0, max(-1.0, float(ls.get("count_slope", 0.0)))) / 3.0,
                float(ls.get("mem_share", 0.0)),
                min(4.0, max(-1.0, float(ls.get("mem_slope", 0.0)))) / 3.0,
            ], dtype=np.float32)
            rows.append(np.concatenate([sv, pv]))
        else:
            rows.append(sv)
    line_mat = np.stack(rows, axis=0)

    if use_probe and probe:
        tc = probe.get("t_cls", "O(n)")
        sc = probe.get("s_cls", "O(n)")
        pg = np.asarray([
            min(5.0, max(-1.0, float(probe.get("t_slope", 0.0)))) / 3.0,
            min(5.0, max(-1.0, float(probe.get("s_slope", 0.0)))) / 3.0,
            min(6.0, math.log10(max(float(probe.get("t_ratio", 1.0)), 1.0))) / 4.0,
            min(6.0, math.log10(max(float(probe.get("s_ratio", 1.0)), 1.0))) / 4.0,
            CLASS_RANK.get(tc, 2) / 9.0,
            CLASS_RANK.get(sc, 2) / 9.0,
            float(probe.get("t_r2", 0.0)),
            float(probe.get("s_r2", 0.0)),
            (math.log10(max(float(probe.get("t_coef", 1e-3)), 1e-6)) + 3.0) / 6.0,
            (math.log10(max(float(probe.get("s_coef", 1.0)), 1e-2)) - 1.0) / 4.0,
            min(8.0, math.log10(max(float(probe.get("max_ops", 1.0)), 1.0))) / 6.0,
            min(9.0, math.log10(max(float(probe.get("max_bytes", 1.0)), 1.0))) / 7.0,
            1.0 if has_m else 0.0,
            CLASS_ID.get(tc, 2) / 9.0,
        ], dtype=np.float32)
        glob_vec = np.concatenate([g_flags, pg])
    else:
        glob_vec = g_flags

    return {
        "line_mat": line_mat,
        "line_nos": lnos,
        "global_vec": glob_vec,
        "max_loop_depth": max_ld,
        "flags": g_flags,
        "builtin_hints": sorted(set(builtin_hints))[:10],
        "loop_map": innermost_loop_map(source),
    }


def build_probe_summary_from_oracle(oracle_row: Dict[str, Any]) -> Dict[str, Any]:
    """Builds leak-free cheap early-n probe summary strictly from the FIRST strategy's first 3 small points.

    NEVER copies oracle_row['time_class'], 'space_class', 'coef_time', 'coef_mem', or 'r2'.
    """
    from ..oracle.nnls import select_class_nnls

    raw = oracle_row.get("raw_measurements", [])
    if not raw:
        return {}
    # Strictly first strategy (e.g., 'sorted') + first 3 smallest n points -> strictly weaker/cheaper than full 6-strategy oracle!
    s_first = raw[0]
    ns = [float(x) for x in s_first.get("ns", [])][:3]
    ms_raw = s_first.get("ms", [])[:3]
    ms = [float(x) for x in ms_raw] if ms_raw and all(x is not None for x in ms_raw) else None
    ops = [float(x) for x in s_first.get("total_ops", [])][:3]
    byt = [float(x) for x in s_first.get("peak_bytes", [])][:3]
    has_m = bool(oracle_row.get("input_spec", {}).get("has_m", False)) and ms is not None

    def _slope(xs: List[float], ys: List[float]) -> float:
        k = min(len(xs), len(ys))
        if k < 2:
            return 0.0
        lx = np.log10(np.maximum(xs[:k], 1.0))
        ly = np.log10(np.maximum(ys[:k], 1.0))
        v = float(np.var(lx))
        return 0.0 if v <= 1e-12 else float(np.cov(lx, ly, ddof=0)[0, 1] / v)

    t_fit = select_class_nnls(ns, ops, ms=ms, has_secondary=has_m, abs_flat_floor=3.0) if len(ns) >= 2 else {"class": "O(1)", "coef": 0.0, "r2": 0.0}
    s_fit = select_class_nnls(ns, byt, ms=ms, has_secondary=has_m, abs_flat_floor=512.0, simplicity_weight=0.065) if len(ns) >= 2 else {"class": "O(1)", "coef": 0.0, "r2": 0.0}

    # Early-n per-line stats using only first 3 points (zero access to final line classes)
    line_stats: Dict[str, Dict[str, float]] = {}
    t_max_early = max((max(ll.get("counts", [0])[:3], default=0) for ll in oracle_row.get("line_labels", []) if ll.get("resource") == "time"), default=1) or 1
    m_max_early = max((max(ll.get("counts", [0])[:3], default=0) for ll in oracle_row.get("line_labels", []) if ll.get("resource") == "memory"), default=1) or 1
    for ll in oracle_row.get("line_labels", []):
        ln_s = str(ll["lineno"])
        cur = line_stats.setdefault(ln_s, {"count_share": 0.0, "count_slope": 0.0, "mem_share": 0.0, "mem_slope": 0.0})
        early_c = [float(c) for c in ll.get("counts", [])[:3]]
        sl = _slope(ns, early_c)
        if ll.get("resource") == "time":
            cur["count_share"] = max(cur["count_share"], round(max(early_c, default=0.0) / t_max_early, 4))
            cur["count_slope"] = round(sl, 4)
        else:
            cur["mem_share"] = max(cur["mem_share"], round(max(early_c, default=0.0) / m_max_early, 4))
            cur["mem_slope"] = round(sl, 4)

    return {
        "t_cls": t_fit["class"],
        "s_cls": s_fit["class"],
        "t_coef": float(t_fit.get("coef", 0.0)),
        "s_coef": float(s_fit.get("coef", 0.0)),
        "t_r2": round(float(t_fit.get("r2", 0.0)), 4),
        "s_r2": round(float(s_fit.get("r2", 0.0)), 4),
        "t_slope": round(_slope(ns, ops), 4),
        "s_slope": round(_slope(ns, byt), 4),
        "t_ratio": round(max(ops) / max(min(ops), 1.0), 4) if ops else 1.0,
        "s_ratio": round(max(byt) / max(min(byt), 1.0), 4) if byt else 1.0,
        "max_ops": max(ops) if ops else 0.0,
        "max_bytes": max(byt) if byt else 0.0,
        "line_stats": line_stats,
    }


def serialize_prompt(source: str, n_param: str, feat: Dict[str, Any], probe_summary: Optional[Dict[str, Any]] = None) -> str:
    """Compact structured prompt serializer used by LLM / GGUF adapters."""
    parts = [
        f"FUNCTION (size_param={n_param}, max_loop_depth={feat['max_loop_depth']}, hints={feat['builtin_hints']}):",
        source.strip(),
    ]
    if probe_summary:
        parts.append(
            f"PROBE: t_slope={probe_summary.get('t_slope')} s_slope={probe_summary.get('s_slope')} "
            f"t_cls={probe_summary.get('t_cls')} s_cls={probe_summary.get('s_cls')} "
            f"lines={probe_summary.get('line_stats')}"
        )
    parts.append("Emit ONLY strict JSON matching schema.")
    return "\n".join(parts)
