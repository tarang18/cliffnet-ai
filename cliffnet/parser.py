"""Static Python AST + dataflow node feature extractor for CliffNet.

Converts any Python snippet into a bounded sequence of typed AST node feature
vectors capturing algorithmic scaling cues, hidden quadratic/linear stdlib
traps, loop-bound coupling, recursion structure, and heap allocations.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

CLASSES = [
    "O(1)",
    "O(log n)",
    "O(n)",
    "O(n log n)",
    "O(n^2)",
    "O(n^3)",
    "O(2^n)",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Exact dimensionality of each AST node feature vector
NODE_FEAT_DIM = 36
MAX_NODES = 64

FEATURE_NAMES = [
    "is_func_def",
    "is_for_loop",
    "is_while_loop",
    "is_comprehension",
    "is_if",
    "is_return",
    "is_assign",
    "is_call",
    "is_augassign",
    "is_compare_in",
    "is_subscript_slice",
    "loop_depth_norm",
    "max_loop_depth_norm",
    "iter_over_n",
    "iter_over_const",
    "iter_over_slice_or_nested",
    "while_halving",
    "while_linear_step",
    "has_break_early",
    "in_container_linear",
    "list_pop_front_or_insert0",
    "list_index_or_count_or_remove",
    "str_concat_aug",
    "sort_or_sorted_call",
    "set_or_dict_op",
    "bisect_or_heapq_call",
    "alloc_in_loop",
    "slice_copy_in_loop",
    "recursion_single_linear",
    "recursion_halving",
    "recursion_branching",
    "has_memoization",
    "sum_min_max_any_all",
    "matmul_or_nested_comp",
    "node_pos_norm",
    "const_loop_size_flag",
]
assert len(FEATURE_NAMES) == NODE_FEAT_DIM

# Names of functions/methods known to scale non-constantly
SORT_NAMES = {"sort", "sorted"}
LINEAR_LIST_METHODS = {"index", "count", "remove"}
AGG_NAMES = {"sum", "min", "max", "any", "all"}
HASH_NAMES = {"set", "dict", "Counter", "defaultdict"}
LOG_NAMES = {"bisect", "bisect_left", "bisect_right", "insort", "heappush", "heappop", "heapify"}


@dataclass
class ParsedCode:
    features: List[List[float]]
    line_nos: List[int]
    node_kinds: List[str]
    hints: List[Dict[str, object]]
    summary: Dict[str, object]


def _get_call_name(node: ast.Call) -> Tuple[str, Optional[str]]:
    if isinstance(node.func, ast.Name):
        return node.func.id, None
    if isinstance(node.func, ast.Attribute):
        base = node.func.value.id if isinstance(node.func.value, ast.Name) else None
        return node.func.attr, base
    return "", None


def _is_const_expr(node: Optional[ast.AST]) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float))
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        return True
    return False


def _is_const_range_call(iter_node: ast.AST) -> Tuple[bool, bool]:
    """Returns (is_const_range, is_small_const_flag)."""
    if isinstance(iter_node, ast.Call):
        name, _ = _get_call_name(iter_node)
        if name == "range" and iter_node.args:
            if all(_is_const_expr(a) for a in iter_node.args):
                return True, True
            return False, False
    if isinstance(iter_node, (ast.List, ast.Tuple, ast.Set)) and len(iter_node.elts) <= 12:
        if all(_is_const_expr(e) or isinstance(e, ast.Constant) for e in iter_node.elts):
            return True, True
    return False, False


def _iter_depends_on_n(iter_node: ast.AST) -> bool:
    is_const, _ = _is_const_range_call(iter_node)
    if is_const:
        return False
    if isinstance(iter_node, ast.Call):
        name, _ = _get_call_name(iter_node)
        if name in {"range", "enumerate", "reversed", "zip", "sorted", "list", "set", "tuple"}:
            return any(not _is_const_expr(a) for a in iter_node.args)
    return isinstance(
        iter_node,
        (ast.Name, ast.Subscript, ast.Call, ast.Attribute, ast.ListComp, ast.GeneratorExp),
    )


def _while_step_type(while_node: ast.While) -> Tuple[bool, bool]:
    """Detects (halving_step, linear_step) inside a while loop body."""
    halving = False
    linear = False
    for sub in ast.walk(while_node):
        if isinstance(sub, ast.AugAssign):
            if isinstance(sub.op, (ast.FloorDiv, ast.Div, ast.RShift)):
                halving = True
            elif isinstance(sub.op, (ast.Mult, ast.LShift)):
                halving = True
            elif isinstance(sub.op, (ast.Add, ast.Sub)):
                linear = True
        elif isinstance(sub, ast.Assign):
            if isinstance(sub.value, ast.BinOp):
                if isinstance(sub.value.op, (ast.FloorDiv, ast.Div, ast.RShift, ast.LShift)):
                    halving = True
                elif isinstance(sub.value.op, (ast.Add, ast.Sub)):
                    linear = True
        # Binary-search style: mid = (lo + hi) // 2; lo = mid + 1 / hi = mid - 1
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.FloorDiv, ast.RShift)):
            if isinstance(sub.right, ast.Constant) and sub.right.value == 2:
                halving = True
    return halving, (linear and not halving)


def _has_memo_decorator(func_node: ast.FunctionDef) -> bool:
    for dec in func_node.decorator_list:
        txt = ast.unparse(dec).lower() if hasattr(ast, "unparse") else ""
        if "lru_cache" in txt or "cache" in txt or "memo" in txt:
            return True
    return False


def _detect_dict_memo_check(func_node: ast.FunctionDef) -> bool:
    for sub in ast.walk(func_node):
        if isinstance(sub, ast.If) and isinstance(sub.test, ast.Compare):
            if any(isinstance(op, ast.In) for op in sub.test.ops):
                comp = sub.test.comparators[0] if sub.test.comparators else None
                if isinstance(comp, ast.Name) and comp.id.lower() in {"memo", "cache", "dp", "seen_memo"}:
                    return True
    return False


def _max_self_calls_on_path(node: ast.AST, fname: str) -> int:
    """Computes max self-recursive calls executed on any single control-flow path.

    Prevents mutually exclusive branches (`return search(L) if c else search(R)` or
    `if/else` binary search) from being misclassified as exponential O(2^n) branching.
    """
    if isinstance(node, ast.IfExp):
        test_c = _max_self_calls_on_path(node.test, fname)
        return test_c + max(
            _max_self_calls_on_path(node.body, fname),
            _max_self_calls_on_path(node.orelse, fname),
        )
    if isinstance(node, ast.If):
        test_c = _max_self_calls_on_path(node.test, fname)
        body_c = sum(_max_self_calls_on_path(s, fname) for s in node.body)
        else_c = sum(_max_self_calls_on_path(s, fname) for s in node.orelse)
        return test_c + max(body_c, else_c)
    if isinstance(node, ast.Call):
        name, _ = _get_call_name(node)
        inner = sum(_max_self_calls_on_path(c, fname) for c in ast.iter_child_nodes(node))
        return (1 if name == fname else 0) + inner
    return sum(_max_self_calls_on_path(c, fname) for c in ast.iter_child_nodes(node))


def _analyze_recursion(func_node: ast.FunctionDef) -> Tuple[bool, bool, bool, bool]:
    """Returns (single_linear, halving, branching, memoized)."""
    fname = func_node.name
    self_calls: List[ast.Call] = []
    for sub in ast.walk(func_node):
        if isinstance(sub, ast.Call):
            name, _ = _get_call_name(sub)
            if name == fname:
                self_calls.append(sub)
    if not self_calls:
        return False, False, False, False

    memo = _has_memo_decorator(func_node) or _detect_dict_memo_check(func_node)
    path_calls = sum(_max_self_calls_on_path(stmt, fname) for stmt in func_node.body)
    uses_mid_halving = any(
        isinstance(n, ast.BinOp) and isinstance(n.op, (ast.FloorDiv, ast.Div, ast.RShift))
        for n in ast.walk(func_node)
    )
    if path_calls >= 2:
        # Distinguish divide-and-conquer (e.g. mergesort splitting by //2 or slices) from exponential branching
        div_args = 0
        for c in self_calls:
            for arg in c.args:
                if any(
                    isinstance(n, ast.BinOp) and isinstance(n.op, (ast.FloorDiv, ast.Div, ast.RShift))
                    for n in ast.walk(arg)
                ) or isinstance(arg, ast.Subscript):
                    div_args += 1
                    break
        if div_args >= 2:
            # Divide-and-conquer behaves like O(n log n) or O(n)
            return False, True, False, memo
        return False, False, not memo, memo

    # Single self call per execution path (may still be halving binary search!)
    c = self_calls[0]
    is_halving = uses_mid_halving or any(
        isinstance(n, ast.BinOp) and isinstance(n.op, (ast.FloorDiv, ast.Div, ast.RShift))
        for arg in c.args
        for n in ast.walk(arg)
    )
    return (not is_halving), is_halving, False, memo


def _collect_hash_vars(tree: ast.AST) -> Set[str]:
    hash_vars: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            is_hash = isinstance(node.value, (ast.Dict, ast.Set, ast.DictComp, ast.SetComp))
            if isinstance(node.value, ast.Call):
                cname, _ = _get_call_name(node.value)
                if cname in HASH_NAMES or cname == "fromkeys":
                    is_hash = True
            if is_hash:
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        hash_vars.add(t.id)
    return hash_vars


def _collect_list_or_str_vars(tree: ast.AST) -> Tuple[Set[str], Set[str]]:
    list_vars: Set[str] = set()
    str_vars: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            val = node.value
            if isinstance(val, (ast.List, ast.ListComp)):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        list_vars.add(t.id)
            elif isinstance(val, ast.Call):
                cname, _ = _get_call_name(val)
                if cname == "list":
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            list_vars.add(t.id)
                elif cname == "str":
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            str_vars.add(t.id)
            elif isinstance(val, ast.Constant) and isinstance(val.value, str):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        str_vars.add(t.id)
    return list_vars, str_vars


def parse_python_code(source: str, max_nodes: int = MAX_NODES) -> ParsedCode:
    """Parses Python source into fixed-width AST node feature vectors + optimization hints."""
    source = source.lstrip("\ufeff")
    tree = ast.parse(source)
    hash_vars = _collect_hash_vars(tree)
    list_vars, str_vars = _collect_list_or_str_vars(tree)

    # Track per-function recursion characteristics
    func_rec: Dict[int, Tuple[bool, bool, bool, bool]] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            func_rec[id(n)] = _analyze_recursion(n)

    # Collect AST nodes via DFS keeping loop depth & context accurately
    records: List[Tuple[List[float], int, str]] = []
    hints: List[Dict[str, object]] = []
    seen_hint_keys: Set[Tuple[int, str]] = set()
    max_loop_depth = 0
    has_branch_rec = False
    has_sort_call = False
    has_halving_loop = False
    has_memo_rec = False

    def add_hint(line: int, code: str, message: str, severity: str = "warning") -> None:
        key = (line, code)
        if key in seen_hint_keys:
            return
        seen_hint_keys.add(key)
        hints.append({"line": line, "code": code, "severity": severity, "message": message})

    def visit(node: ast.AST, loop_depth: int, in_func: Optional[ast.FunctionDef], in_comp_depth: int) -> None:
        nonlocal max_loop_depth, has_branch_rec, has_sort_call, has_halving_loop, has_memo_rec

        is_interesting = isinstance(
            node,
            (
                ast.FunctionDef,
                ast.For,
                ast.While,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
                ast.If,
                ast.Return,
                ast.Assign,
                ast.AugAssign,
                ast.Call,
                ast.Compare,
                ast.Subscript,
            ),
        )

        next_loop_depth = loop_depth
        next_comp_depth = in_comp_depth
        next_func = in_func
        vec = [0.0] * NODE_FEAT_DIM
        line = int(getattr(node, "lineno", 1) or 1)
        kind = type(node).__name__

        if isinstance(node, ast.FunctionDef):
            next_func = node
            vec[0] = 1.0
            s_lin, s_halv, s_branch, s_memo = func_rec.get(id(node), (False, False, False, False))
            vec[28] = 1.0 if s_lin else 0.0
            vec[29] = 1.0 if s_halv else 0.0
            vec[30] = 1.0 if s_branch else 0.0
            vec[31] = 1.0 if s_memo else 0.0
            if s_branch:
                has_branch_rec = True
                add_hint(
                    line,
                    "exponential_recursion",
                    f"Function `{node.name}` makes branching recursive calls without memoization — adding `@functools.lru_cache` or DP usually collapses O(2^n) to O(n).",
                    "critical",
                )
            if s_memo:
                has_memo_rec = True

        elif isinstance(node, ast.For):
            vec[1] = 1.0
            is_const, small_flag = _is_const_range_call(node.iter)
            iter_n = _iter_depends_on_n(node.iter)
            vec[13] = 1.0 if iter_n else 0.0
            vec[14] = 1.0 if is_const else 0.0
            vec[35] = 1.0 if small_flag else 0.0
            if isinstance(node.iter, ast.Subscript) and isinstance(node.iter.slice, ast.Slice):
                vec[15] = 1.0
            if iter_n:
                next_loop_depth = loop_depth + 1
                max_loop_depth = max(max_loop_depth, next_loop_depth)
            if any(isinstance(sub, ast.Break) for sub in ast.walk(node)):
                vec[18] = 1.0
            if next_loop_depth >= 3:
                add_hint(
                    line,
                    "triple_nested_loop",
                    "Triple-nested loop detected — runtime grows cubically (~O(n^3)). Consider precomputing lookups or pruning.",
                    "critical",
                )

        elif isinstance(node, ast.While):
            vec[2] = 1.0
            halving, linear = _while_step_type(node)
            vec[16] = 1.0 if halving else 0.0
            vec[17] = 1.0 if linear else 0.0
            if halving:
                has_halving_loop = True
                # Halving loop does not raise polynomial power as full n
                next_loop_depth = loop_depth
                vec[13] = 0.0
            else:
                vec[13] = 1.0
                next_loop_depth = loop_depth + 1
                max_loop_depth = max(max_loop_depth, next_loop_depth)
            if any(isinstance(sub, ast.Break) for sub in ast.walk(node)):
                vec[18] = 1.0

        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            vec[3] = 1.0
            num_gens = len(node.generators)
            if num_gens >= 2:
                vec[33] = 1.0
            non_const_gens = sum(1 for g in node.generators if _iter_depends_on_n(g.iter))
            if non_const_gens > 0:
                vec[13] = 1.0
                next_comp_depth = in_comp_depth + non_const_gens
                next_loop_depth = loop_depth + non_const_gens
                max_loop_depth = max(max_loop_depth, next_loop_depth)
            if loop_depth > 0 and isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
                vec[26] = 1.0

        elif isinstance(node, ast.If):
            vec[4] = 1.0

        elif isinstance(node, ast.Return):
            vec[5] = 1.0

        elif isinstance(node, ast.Assign):
            vec[6] = 1.0
            if loop_depth > 0:
                if isinstance(node.value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
                    vec[26] = 1.0
                if isinstance(node.value, ast.Subscript) and isinstance(node.value.slice, ast.Slice):
                    vec[27] = 1.0
                    add_hint(
                        line,
                        "slice_in_loop",
                        "Slicing a list/string inside a loop allocates an O(n) copy each iteration, turning a single loop into O(n^2).",
                        "warning",
                    )

        elif isinstance(node, ast.AugAssign):
            vec[8] = 1.0
            if isinstance(node.op, ast.Add) and isinstance(node.target, ast.Name):
                if node.target.id in str_vars and loop_depth > 0:
                    vec[22] = 1.0
                    vec[26] = 1.0
                    add_hint(
                        line,
                        "str_concat_loop",
                        f"String `+=` inside a loop on `{node.target.id}` copies the whole string repeatedly. Collect parts in a list and use `''.join(...)`.",
                        "warning",
                    )
                elif node.target.id in list_vars and loop_depth > 0:
                    vec[26] = 1.0

        elif isinstance(node, ast.Compare):
            if any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                vec[9] = 1.0
                comp = node.comparators[0] if node.comparators else None
                is_hash = False
                if isinstance(comp, ast.Name) and comp.id in hash_vars:
                    is_hash = True
                elif isinstance(comp, (ast.Set, ast.Dict)):
                    is_hash = True
                elif isinstance(comp, ast.Call):
                    cname, _ = _get_call_name(comp)
                    if cname in HASH_NAMES:
                        is_hash = True
                if is_hash:
                    vec[24] = 1.0
                elif loop_depth > 0:
                    # Linear membership test inside a loop!
                    is_const_lit = isinstance(comp, (ast.List, ast.Tuple)) and len(comp.elts) <= 8
                    if not is_const_lit:
                        vec[19] = 1.0
                        add_hint(
                            line,
                            "linear_membership_in_loop",
                            "Checking `x in list/sequence` inside a loop scans linearly each step (~O(n^2)). Convert the container to a `set` once before the loop.",
                            "critical",
                        )

        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            vec[10] = 1.0
            if loop_depth > 0:
                vec[27] = 1.0

        elif isinstance(node, ast.Call):
            vec[7] = 1.0
            cname, base = _get_call_name(node)
            if cname in SORT_NAMES:
                vec[23] = 1.0
                has_sort_call = True
                if loop_depth > 0:
                    add_hint(
                        line,
                        "sort_in_loop",
                        "Sorting inside a loop multiplies work to O(n^2 log n). Move sorting outside the loop if possible.",
                        "critical",
                    )
            elif cname == "pop" and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0:
                vec[20] = 1.0
                if loop_depth > 0:
                    add_hint(
                        line,
                        "pop_zero_in_loop",
                        "`list.pop(0)` shifts every remaining element (O(n)). Use `collections.deque.popleft()` for O(1).",
                        "critical",
                    )
            elif cname == "insert" and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0:
                vec[20] = 1.0
                if loop_depth > 0:
                    add_hint(
                        line,
                        "insert_zero_in_loop",
                        "`list.insert(0, x)` shifts the entire list (O(n)). Use `collections.deque.appendleft()`.",
                        "critical",
                    )
            elif cname in LINEAR_LIST_METHODS:
                vec[21] = 1.0
                if loop_depth > 0:
                    add_hint(
                        line,
                        f"linear_method_{cname}",
                        f"Calling `.{cname}()` inside a loop scans linearly each iteration (~O(n^2)). Index values in a dict/set instead.",
                        "warning",
                    )
            elif cname in HASH_NAMES:
                vec[24] = 1.0
            elif cname in LOG_NAMES:
                vec[25] = 1.0
            elif cname in AGG_NAMES:
                vec[32] = 1.0
                if loop_depth > 0 and any(isinstance(a, ast.Subscript) for a in node.args):
                    vec[27] = 1.0
            elif cname == "append" and loop_depth > 0:
                vec[26] = 1.0
            elif cname == "extend" and loop_depth > 0:
                vec[26] = 1.0
            elif cname == "join" and loop_depth > 0:
                vec[26] = 1.0
            elif in_func and cname == in_func.name:
                s_lin, s_halv, s_branch, s_memo = func_rec.get(id(in_func), (False, False, False, False))
                vec[28] = 1.0 if s_lin else 0.0
                vec[29] = 1.0 if s_halv else 0.0
                vec[30] = 1.0 if s_branch else 0.0
                vec[31] = 1.0 if s_memo else 0.0
            elif base == "re" and cname in {"search", "match", "findall"} and loop_depth > 0:
                vec[26] = 1.0

        vec[11] = min(1.0, next_loop_depth / 4.0)

        if is_interesting and len(records) < max_nodes:
            records.append((vec, line, kind))

        for child in ast.iter_child_nodes(node):
            visit(child, next_loop_depth, next_func, next_comp_depth)

    visit(tree, 0, None, 0)

    if not records:
        records.append(([0.0] * NODE_FEAT_DIM, 1, "Module"))

    # Fill global context features (max loop depth & normalized position)
    n_rec = len(records)
    max_ld_norm = min(1.0, max_loop_depth / 4.0)
    features: List[List[float]] = []
    line_nos: List[int] = []
    node_kinds: List[str] = []
    for idx, (vec, line, kind) in enumerate(records):
        vec[12] = max_ld_norm
        vec[34] = idx / max(1, n_rec - 1)
        features.append(vec)
        line_nos.append(line)
        node_kinds.append(kind)

    summary = {
        "node_count": n_rec,
        "max_loop_depth": max_loop_depth,
        "has_branching_recursion": has_branch_rec,
        "has_memoized_recursion": has_memo_rec,
        "has_sort": has_sort_call,
        "has_halving_loop": has_halving_loop,
        "total_lines": max(1, len(source.splitlines())),
    }
    return ParsedCode(features=features, line_nos=line_nos, node_kinds=node_kinds, hints=hints, summary=summary)
