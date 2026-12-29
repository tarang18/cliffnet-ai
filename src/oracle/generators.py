"""6-strategy input expansion generator (sorted, reverse_sorted, random, all_equal, duplicated, adversarial) + joint arg expansion."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

STRATEGIES = ("sorted", "reverse_sorted", "random", "all_equal", "duplicated", "adversarial")


def _gen_seq(n: int, strategy: str, rng: random.Random, unique: bool = False) -> List[int]:
    n = max(1, int(n))
    if strategy == "sorted":
        return list(range(n))
    if strategy == "reverse_sorted":
        return list(range(n - 1, -1, -1))
    if strategy == "all_equal":
        return list(range(n)) if unique else [7] * n
    if strategy == "duplicated":
        if unique:
            arr = list(range(n))
            rng.shuffle(arr)
            return arr
        k = max(1, min(4, n // 4))
        return [i % k for i in range(n)]
    if strategy == "adversarial":
        # Alternating high/low or distinct reversed to expose worst-case scans/sorts/Timsort runs
        if unique:
            return list(range(n - 1, -1, -1))
        out = []
        for i in range(n):
            out.append((n - i) if (i % 2 == 0) else (i * 3 % max(n, 2)))
        return out
    # random
    if unique:
        arr = list(range(n))
        rng.shuffle(arr)
        return arr
    return [rng.randint(-n * 2, n * 2) for _ in range(n)]


def _gen_str(n: int, strategy: str, rng: random.Random) -> str:
    n = max(1, int(n))
    if strategy == "sorted":
        return "".join(chr(97 + (i % 26)) for i in range(n))
    if strategy == "reverse_sorted":
        return "".join(chr(122 - (i % 26)) for i in range(n))
    if strategy == "all_equal":
        return "a" * n
    if strategy == "duplicated":
        return ("ab" * ((n // 2) + 1))[:n]
    if strategy == "adversarial":
        return ("a" * (n - 1)) + "z" if n > 1 else "a"
    return "".join(chr(97 + rng.randint(0, 25)) for _ in range(n))


def _gen_matrix(r: int, c: int, strategy: str, rng: random.Random) -> List[List[int]]:
    r, c = max(1, int(r)), max(1, int(c))
    if strategy == "all_equal":
        return [[1] * c for _ in range(r)]
    if strategy == "reverse_sorted":
        return [[(r - i) * c + (c - j) for j in range(c)] for i in range(r)]
    if strategy == "random":
        return [[rng.randint(0, 9) for _ in range(c)] for _ in range(r)]
    return [[(i * 3 + j) % 19 for j in range(c)] for i in range(r)]


def _gen_graph_edges(n: int, strategy: str, rng: random.Random) -> List[Tuple[int, int]]:
    n = max(2, int(n))
    edges = [(i, i + 1) for i in range(n - 1)]
    if strategy in {"random", "adversarial"}:
        for i in range(n):
            u, v = (i, (i + 2) % n) if strategy == "adversarial" else (rng.randint(0, n - 1), rng.randint(0, n - 1))
            if u != v:
                edges.append((u, v))
    return edges


def _gen_weighted_graph(n: int, strategy: str, rng: random.Random) -> Dict[int, List[Tuple[int, int]]]:
    n = max(2, int(n))
    g: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(n)}
    for i in range(n - 1):
        w = 1 if strategy == "all_equal" else (n - i) if strategy == "adversarial" else rng.randint(1, 10)
        g[i].append((i + 1, w))
    for i in range(max(0, n - 2)):
        g[i].append((i + 2, 1 if strategy == "sorted" else rng.randint(1, 15)))
    return g


def build_call_args(input_spec: Dict[str, Any], n: int, m: Optional[int], strategy: str, seed: int) -> Tuple[List[Any], Dict[str, Any]]:
    """Builds positional args expanding size param AND jointly expanding sibling args."""
    rng = random.Random(seed)
    m_val = int(m if m is not None else n)
    kind = input_spec.get("kind", "list_int")

    if kind == "int":
        return [int(n)], {}
    if kind == "int_pair":
        return [int(n), int(m_val)], {}
    if kind == "list_int":
        return [_gen_seq(n, strategy, rng, unique=False)], {}
    if kind == "list_unique":
        return [_gen_seq(n, strategy, rng, unique=True)], {}
    if kind == "list_int_and_target":
        arr = _gen_seq(n, strategy, rng, unique=False)
        tgt = (10**9 + 7) if strategy in {"adversarial", "reverse_sorted"} else (arr[0] if strategy == "sorted" else arr[-1])
        return [arr, tgt], {}
    if kind == "sorted_list_and_target":
        arr = sorted(_gen_seq(n, strategy, rng, unique=False))
        tgt = (arr[-1] + 1) if strategy in {"adversarial", "reverse_sorted"} else arr[len(arr) // 2]
        return [arr, tgt], {}
    if kind == "two_lists":
        return [_gen_seq(n, strategy, rng), _gen_seq(m_val, strategy, rng)], {}
    if kind == "two_lists_equal":
        return [_gen_seq(n, strategy, rng), _gen_seq(n, strategy, rng)], {}
    if kind == "list_and_k":
        k = max(1, min(n, int(m_val // 2 + 1)))
        return [_gen_seq(n, strategy, rng), k], {}
    if kind == "string":
        return [_gen_str(n, strategy, rng)], {}
    if kind == "two_strings":
        return [_gen_str(n, strategy, rng), _gen_str(m_val, strategy, rng)], {}
    if kind == "matrix_square":
        return [_gen_matrix(n, n, strategy, rng)], {}
    if kind == "matrix_rect":
        return [_gen_matrix(n, m_val, strategy, rng)], {}
    if kind == "two_matrices_square":
        return [_gen_matrix(n, n, strategy, rng), _gen_matrix(n, n, strategy, rng)], {}
    if kind == "dict_int":
        return [{f"k{i}": i for i in range(max(1, n))}], {}
    if kind == "edges":
        return [int(n), _gen_graph_edges(n, strategy, rng)], {}
    if kind == "weighted_graph":
        return [_gen_weighted_graph(n, strategy, rng), 0], {}
    if kind == "intervals":
        arr = _gen_seq(n, strategy, rng)
        return [[(v, v + 3) for v in arr]], {}
    if kind == "list_small_int":
        return [[(i % 7 + 1) if strategy != "random" else rng.randint(1, 20) for i in range(max(1, n))]], {}
    if kind == "set_int":
        return [set(range(max(1, n)))], {}
    if kind == "generic_args":
        # Generic mined pure function synthesizer using inferred arg kinds
        arg_kinds: List[str] = input_spec.get("arg_kinds", ["list_int"])
        args: List[Any] = []
        for idx, ak in enumerate(arg_kinds):
            sz = n if idx == 0 else m_val
            if ak == "int":
                args.append(int(sz))
            elif ak == "float":
                args.append(float(sz) + 0.5)
            elif ak == "str":
                args.append(_gen_str(sz, strategy, rng))
            elif ak == "bool":
                args.append(idx % 2 == 0)
            elif ak == "dict":
                args.append({i: i * 2 for i in range(max(1, sz))})
            elif ak == "set":
                args.append(set(range(max(1, sz))))
            elif ak == "matrix":
                args.append(_gen_matrix(sz, sz, strategy, rng))
            else:
                args.append(_gen_seq(sz, strategy, rng))
        return args, {}
    return [_gen_seq(n, strategy, rng)], {}


def build_schedule(input_spec: Dict[str, Any]) -> Tuple[List[Tuple[int, Optional[int]]], bool]:
    mode = input_spec.get("scale", "poly")
    has_m = bool(input_spec.get("has_m", False))
    if mode == "exp":
        return [(n, None) for n in (4, 6, 8, 10, 12)], False
    if mode == "fact":
        return [(n, None) for n in (3, 4, 5, 6, 7)], False
    if mode == "cubic":
        return [(n, None) for n in (6, 10, 16, 24, 34)], False
    if mode == "quad":
        return [(n, None) for n in (20, 48, 100, 200, 360)], False
    if mode == "nm" or has_m:
        # Independent (vary n or m separately) + joint (n == m)
        return [(16, 16), (48, 16), (120, 16), (16, 60), (16, 140), (48, 48), (96, 96)], True
    if mode == "log":
        return [(n, None) for n in (16, 128, 1024, 8192, 65536)], False
    if mode == "nlogn":
        return [(n, None) for n in (32, 96, 280, 780, 2000)], False
    return [(n, None) for n in (24, 64, 160, 400, 900)], False
