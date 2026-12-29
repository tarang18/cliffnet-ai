"""Lightweight pytest-compatible complexity assertion helper (inspired by pytest-memray / pytest-benchmark).

Usage:
    from src.pytest_helper import assert_complexity
    assert_complexity(my_fn, {"kind": "list_int", "size_param": "arr", "scale": "poly"}, max_time="O(n log n)")
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, Optional

from .oracle.harness import probe_and_label
from .schema import CLASS_RANK


def assert_complexity(
    fn: Callable[..., Any],
    input_spec: Dict[str, Any],
    *,
    max_time: str = "O(n log n)",
    max_space: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Asserts a Python function stays within asymptotic time/space bounds via oracle-v2.0.0."""
    src = inspect.getsource(fn)
    res = probe_and_label(fn.__name__, src, fn.__name__, input_spec, repeats_k=2, seed=seed)
    t_cls = res.get("time_class")
    s_cls = res.get("space_class")
    if t_cls and CLASS_RANK.get(t_cls, 99) > CLASS_RANK.get(max_time, 99):
        raise AssertionError(f"{fn.__name__} time complexity {t_cls} exceeds budget {max_time} (r2={res.get('r2')})")
    if max_space and s_cls and CLASS_RANK.get(s_cls, 99) > CLASS_RANK.get(max_space, 99):
        raise AssertionError(f"{fn.__name__} space complexity {s_cls} exceeds budget {max_space} (r2={res.get('r2')})")
    return res
