"""Normalized AST-hash deduplication & strict repo-level train/val/cal/test splitting."""

from __future__ import annotations

import ast
import hashlib
from typing import Any, Dict, List, Tuple


class _Normalizer(ast.NodeTransformer):
    def __init__(self) -> None:
        self._map: Dict[str, str] = {}

    def _ren(self, nm: str) -> str:
        if nm in {"len", "range", "sorted", "sum", "min", "max", "abs", "set", "dict", "list",
                  "deque", "heappush", "heappop", "lru_cache", "permutations", "combinations"}:
            return nm
        if nm not in self._map:
            self._map[nm] = f"v{len(self._map)}"
        return self._map[nm]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = "fn"
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
        self.generic_visit(node)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._ren(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._ren(node.id)
        return node


def ast_hash(source: str) -> str:
    tree = ast.parse(source)
    norm = _Normalizer().visit(tree)
    return hashlib.sha256(ast.dump(norm, include_attributes=False).encode("utf-8")).hexdigest()[:16]


def dedupe_by_ast(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    seen = set()
    out: List[Dict[str, Any]] = []
    dups = 0
    for it in items:
        try:
            h = ast_hash(it["source"])
        except SyntaxError:
            dups += 1
            continue
        if h in seen:
            dups += 1
            continue
        seen.add(h)
        rec = dict(it)
        rec["ast_hash"] = h
        out.append(rec)
    return out, dups


def split_by_repo(records: List[Dict[str, Any]]) -> Dict[str, str]:
    """Splits STRICTLY by repo name (never by function). Zero repo overlap guaranteed."""
    # Fixed deterministic repo assignment ensuring every split gets diverse real repos
    preferred = {
        "thealgorithms": "train",
        "adversarial_seeds": "train",
        "more_itertools": "val",
        "boltons": "cal",
        "algorithms": "test",
        "stdlib_lib": "test",
    }
    repos = sorted({r["repo"] for r in records})
    mapping: Dict[str, str] = {}
    for rp in repos:
        if rp in preferred:
            mapping[rp] = preferred[rp]
        else:
            h = int(hashlib.sha256(rp.encode()).hexdigest(), 16) % 10
            mapping[rp] = "train" if h < 6 else "val" if h < 8 else "test"
    # Verify non-empty splits; if a repo had 0 runnable functions, fall back gracefully
    counts = {sp: sum(1 for r in records if mapping[r["repo"]] == sp) for sp in ("train", "val", "cal", "test")}
    if counts["test"] == 0 and len(repos) >= 2:
        mapping[repos[-1]] = "test"
    if counts["val"] == 0 and len(repos) >= 3:
        mapping[repos[-2]] = "val"
    if counts["cal"] == 0 and len(repos) >= 4:
        mapping[repos[-3]] = "cal"
    return mapping
