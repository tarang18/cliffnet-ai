"""Static software complexity metrics for Python (Cyclomatic, Cognitive, Halstead, Maintainability Index)."""

from __future__ import annotations

import ast
import math
from typing import Dict, Set


def _cyclomatic_complexity(tree: ast.AST) -> int:
    """McCabe Cyclomatic Complexity: 1 + decision points."""
    cc = 1
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp)):
            cc += 1
        elif isinstance(node, ast.BoolOp):
            cc += max(0, len(node.values) - 1)
        elif isinstance(node, ast.comprehension):
            cc += 1 + len(node.ifs)
    return cc


def _cognitive_complexity(tree: ast.AST) -> int:
    """Cognitive complexity penalizing deeply nested branching & loops."""
    score = 0

    def walk_node(node: ast.AST, nesting: int) -> None:
        nonlocal score
        if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler)):
            score += 1 + nesting
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.If) and isinstance(node, ast.If) and node.orelse == [child]:
                    # elif continues same level without extra nesting penalty
                    score += 1
                    for sub in ast.iter_child_nodes(child):
                        walk_node(sub, nesting + 1)
                else:
                    walk_node(child, nesting + 1)
            return
        if isinstance(node, ast.IfExp):
            score += 1 + nesting
        elif isinstance(node, ast.BoolOp):
            score += 1
        elif isinstance(node, (ast.Break, ast.Continue)):
            score += 1
        for child in ast.iter_child_nodes(node):
            walk_node(child, nesting)

    walk_node(tree, 0)
    return score


def _halstead_metrics(tree: ast.AST) -> Dict[str, float]:
    operators: Set[str] = set()
    operands: Set[str] = set()
    n1 = 0  # total operators
    n2 = 0  # total operands

    for node in ast.walk(tree):
        if isinstance(node, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
            op = type(node).__name__
            operators.add(op)
            n1 += 1
        elif isinstance(node, (ast.And, ast.Or, ast.Not, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot)):
            op = type(node).__name__
            operators.add(op)
            n1 += 1
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.Return, ast.If, ast.For, ast.While, ast.Call)):
            op = type(node).__name__
            operators.add(op)
            n1 += 1
        elif isinstance(node, ast.Name):
            operands.add(node.id)
            n2 += 1
        elif isinstance(node, ast.Constant):
            operands.add(repr(node.value))
            n2 += 1

    eta1 = max(1, len(operators))
    eta2 = max(1, len(operands))
    vocab = eta1 + eta2
    length = n1 + n2
    volume = length * math.log2(max(2, vocab)) if length > 0 else 0.0
    difficulty = (eta1 / 2.0) * (n2 / eta2)
    effort = volume * difficulty
    return {
        "vocabulary": vocab,
        "length": length,
        "volume": round(volume, 1),
        "difficulty": round(difficulty, 2),
        "effort": round(effort, 1),
    }


def _cc_grade(cc: int) -> str:
    if cc <= 5:
        return "A"
    if cc <= 10:
        return "B"
    if cc <= 20:
        return "C"
    if cc <= 30:
        return "D"
    return "F"


def _mi_grade(mi: float) -> str:
    if mi >= 80:
        return "A"
    if mi >= 60:
        return "B"
    return "C"


def compute_code_metrics(source: str) -> Dict[str, object]:
    """Computes full static complexity profile for any valid Python snippet."""
    tree = ast.parse(source)
    lines = source.splitlines()
    sloc = sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))
    comments = sum(1 for ln in lines if ln.strip().startswith("#"))
    cc = _cyclomatic_complexity(tree)
    cog = _cognitive_complexity(tree)
    hal = _halstead_metrics(tree)

    # Standard SEI / Radon-compatible Maintainability Index normalized to [0, 100]
    hv = max(1.0, hal["volume"])
    loc = max(1, sloc)
    raw_mi = 171.0 - 5.2 * math.log(hv) - 0.23 * cc - 16.2 * math.log(loc)
    if comments > 0 and len(lines) > 0:
        ratio = comments / len(lines)
        raw_mi += 50.0 * math.sin(math.sqrt(2.4 * ratio))
    mi = round(max(0.0, min(100.0, (raw_mi / 171.0) * 100.0)), 1)

    return {
        "sloc": sloc,
        "total_lines": len(lines),
        "comment_lines": comments,
        "cyclomatic": cc,
        "cyclomatic_grade": _cc_grade(cc),
        "cognitive": cog,
        "halstead_volume": hal["volume"],
        "halstead_difficulty": hal["difficulty"],
        "halstead_effort": hal["effort"],
        "maintainability_index": mi,
        "maintainability_grade": _mi_grade(mi),
    }
