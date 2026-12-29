"""Mines pure, self-contained Python functions from 4 cloned repos + stdlib + adversarial seeds."""

from __future__ import annotations

import ast
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from .adversarial_seeds import ADVERSARIAL_SEEDS

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(DATA_DIR))
REPOS_DIR = os.path.join(ROOT_DIR, "data", "repos")

_FORBIDDEN_NAMES = {
    "open", "input", "print", "eval", "exec", "compile", "__import__", "breakpoint",
    "os", "sys", "subprocess", "socket", "urllib", "http", "requests", "pathlib",
    "shutil", "tempfile", "threading", "multiprocessing", "asyncio", "random", "time",
    "datetime", "ctypes", "pickle", "sqlite3", "csv", "json", "logging", "glob", "re",
}
_SAFE_FREE_NAMES = {
    "len", "range", "sorted", "sum", "min", "max", "abs", "all", "any", "bool", "chr",
    "dict", "divmod", "enumerate", "filter", "float", "frozenset", "getattr", "hasattr",
    "hash", "hex", "int", "isinstance", "iter", "list", "map", "next", "oct", "ord", "pow",
    "reversed", "round", "set", "slice", "str", "tuple", "type", "zip", "bytes", "bytearray",
    "ValueError", "TypeError", "IndexError", "KeyError", "ZeroDivisionError", "StopIteration",
    "RuntimeError", "ArithmeticError", "AssertionError", "Exception",
    "math", "collections", "functools", "heapq", "bisect", "itertools", "statistics",
    "operator", "string", "copy", "deque", "defaultdict", "Counter", "OrderedDict",
    "lru_cache", "cache", "reduce", "heappush", "heappop", "heapify",
    "bisect_left", "bisect_right", "accumulate", "permutations", "combinations", "product",
    "chain", "islice", "groupby", "deepcopy", "True", "False", "None",
}


def _infer_arg_kind(arg_name: str, ann: Optional[ast.AST]) -> str:
    nm = arg_name.lower()
    if ann is not None:
        ad = ast.dump(ann).lower()
        if "str" in ad and "list" not in ad and "sequence" not in ad:
            return "str"
        if "dict" in ad or "mapping" in ad:
            return "dict"
        if "set" in ad:
            return "set"
        if "float" in ad and "list" not in ad:
            return "float"
        if "bool" in ad and "list" not in ad:
            return "bool"
        if "int" in ad and "list" not in ad and "sequence" not in ad and "iterable" not in ad:
            return "int"
        if "list" in ad and ad.count("list") >= 2:
            return "matrix"
    if nm in {"n", "k", "m", "num", "number", "count", "size", "length", "limit", "target", "value", "val", "x", "y", "a", "b"}:
        return "int" if nm in {"n", "k", "m", "num", "number", "count", "size", "length", "limit"} else "list_int"
    if nm in {"s", "text", "string", "word", "pattern", "seq_s", "s1", "s2"}:
        return "str"
    if nm in {"mat", "matrix", "grid", "board", "table"}:
        return "matrix"
    if nm in {"d", "mapping", "dct", "freq", "counts"}:
        return "dict"
    return "list_int"


def _is_pure_standalone_func(fn: ast.FunctionDef) -> Tuple[bool, str]:
    """Checks that fn is self-contained, has 1-2 simple args, no IO/globals/custom deps."""
    if fn.name.startswith("_") or fn.name.startswith("test"):
        return False, "private_or_test"
    if fn.decorator_list:
        for d in fn.decorator_list:
            if "lru_cache" not in ast.dump(d) and "cache" not in ast.dump(d):
                return False, "unsupported_decorator"
    if len(fn.args.args) < 1 or len(fn.args.args) > 2:
        return False, "arg_count"
    if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
        return False, "varargs_or_kwonly"
    if any(a.arg == "self" or a.arg == "cls" for a in fn.args.args):
        return False, "method"
    body_lines = (getattr(fn, "end_lineno", fn.lineno) - fn.lineno) + 1
    if body_lines < 2 or body_lines > 45:
        return False, "length_bounds"

    # Collect bound local names
    bound = {a.arg for a in fn.args.args} | {fn.name}
    for sub in ast.walk(fn):
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            return False, "inner_import"
        if isinstance(sub, (ast.Global, ast.Nonlocal)):
            return False, "global_or_nonlocal"
        if isinstance(sub, ast.FunctionDef) and sub is not fn:
            bound.add(sub.name)
            for a in sub.args.args:
                bound.add(a.arg)
        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            bound.add(sub.id)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            bound.add(sub.name)
        elif isinstance(sub, ast.comprehension):
            for t in ast.walk(sub.target):
                if isinstance(t, ast.Name):
                    bound.add(t.id)
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            if sub.id in _FORBIDDEN_NAMES:
                return False, f"forbidden_{sub.id}"
            if sub.id not in bound and sub.id not in _SAFE_FREE_NAMES:
                return False, f"external_ref_{sub.id}"
        if isinstance(sub, ast.Yield) or isinstance(sub, ast.YieldFrom):
            return False, "generator_object_not_consumed"
    return True, "ok"


def _mine_dir(repo_name: str, repo_dir: str, limit: int = 220) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    candidates: List[Dict[str, Any]] = []
    skipped: Dict[str, int] = {}
    if not os.path.isdir(repo_dir):
        return candidates, {"repo_missing": 1}

    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = sorted(d for d in dirs if d not in {".git", "tests", "test", "__pycache__", "docs", ".github", "benchmarks"})
        for fname in sorted(files):
            if not fname.endswith(".py") or fname.startswith("test_"):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    src = f.read()
                tree = ast.parse(src)
            except Exception:
                skipped["parse_error"] = skipped.get("parse_error", 0) + 1
                continue
            for node in tree.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                ok, reason = _is_pure_standalone_func(node)
                if not ok:
                    skipped[reason] = skipped.get(reason, 0) + 1
                    continue
                seg = ast.get_source_segment(src, node)
                if not seg:
                    skipped["no_segment"] = skipped.get("no_segment", 0) + 1
                    continue
                arg_names = [a.arg for a in node.args.args]
                arg_kinds = [_infer_arg_kind(a.arg, a.annotation) for a in node.args.args]
                candidates.append({
                    "id": f"{repo_name}__{os.path.splitext(fname)[0]}__{node.name}",
                    "repo": repo_name,
                    "origin_file": os.path.relpath(fpath, repo_dir),
                    "func_name": node.name,
                    "input_spec": {
                        "kind": "generic_args",
                        "size_param": arg_names[0],
                        "arg_kinds": arg_kinds,
                        "has_m": len(arg_names) == 2 and arg_kinds[1] in {"list_int", "str", "matrix"},
                        "scale": "poly",
                    },
                    "source": seg.rstrip() + "\n",
                })
                if len(candidates) >= limit:
                    return candidates, skipped
    return candidates, skipped


def mine_all_candidates(per_repo_limit: int = 160) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collects ~500-900 pure candidate functions across 4 public repos + stdlib + 30 adversarial seeds."""
    all_cands: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {"repos": {}, "adversarial_seeds": len(ADVERSARIAL_SEEDS)}

    for item in ADVERSARIAL_SEEDS:
        all_cands.append({**item, "origin_file": "adversarial_seeds.py"})

    for repo_name in ("algorithms", "thealgorithms", "more_itertools", "boltons"):
        cands, skips = _mine_dir(repo_name, os.path.join(REPOS_DIR, repo_name), limit=per_repo_limit)
        report["repos"][repo_name] = {"accepted_pure": len(cands), "skipped_reasons": skips}
        all_cands.extend(cands)

    # Also mine pure functions directly from Python 3.14 stdlib modules
    stdlib_dir = os.path.dirname(os.__file__)
    stdlib_mods = ("bisect.py", "heapq.py", "statistics.py", "fnmatch.py", "graphlib.py", "colorsys.py")
    std_cands: List[Dict[str, Any]] = []
    std_skips: Dict[str, int] = {}
    for mod in stdlib_mods:
        mp = os.path.join(stdlib_dir, mod)
        if not os.path.exists(mp):
            continue
        try:
            with open(mp, "r", encoding="utf-8", errors="ignore") as f:
                src = f.read()
            tree = ast.parse(src)
        except Exception:
            continue
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            ok, reason = _is_pure_standalone_func(node)
            if not ok:
                std_skips[reason] = std_skips.get(reason, 0) + 1
                continue
            seg = ast.get_source_segment(src, node)
            if not seg:
                continue
            arg_names = [a.arg for a in node.args.args]
            arg_kinds = [_infer_arg_kind(a.arg, a.annotation) for a in node.args.args]
            std_cands.append({
                "id": f"stdlib__{os.path.splitext(mod)[0]}__{node.name}",
                "repo": "stdlib_lib",
                "origin_file": mod,
                "func_name": node.name,
                "input_spec": {"kind": "generic_args", "size_param": arg_names[0], "arg_kinds": arg_kinds, "has_m": False, "scale": "poly"},
                "source": seg.rstrip() + "\n",
            })
    report["repos"]["stdlib_lib"] = {"accepted_pure": len(std_cands), "skipped_reasons": std_skips}
    all_cands.extend(std_cands)
    report["total_candidates"] = len(all_cands)
    return all_cands, report
