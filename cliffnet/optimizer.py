"""Safe rule-guided Python auto-optimizer & unified diff generator for CliffNet."""

from __future__ import annotations

import difflib
import re
from typing import Dict, List, Optional, Tuple


def auto_optimize_python(source: str) -> Dict[str, object]:
    """Produces a clean, idiomatic faster Python rewrite for common scaling traps.

    Returns `{changed, optimized_code, applied_fixes, diff}`.
    """
    code = source
    applied: List[str] = []

    # 1. `seen = []` + `if x not in seen:` / `seen.append(x)` -> `set()`
    list_in_match = re.search(
        r"^(\s*)([a-zA-Z_]\w*)\s*=\s*\[\s*\]\s*$",
        code,
        flags=re.MULTILINE,
    )
    if list_in_match:
        var = list_in_match.group(2)
        if re.search(rf"\b(?:not\s+)?in\s+{re.escape(var)}\b", code):
            # Replace initialization with set() and .append( with .add(
            updated = re.sub(
                rf"^(\s*){re.escape(var)}\s*=\s*\[\s*\]\s*$",
                rf"\1{var} = set()",
                code,
                count=1,
                flags=re.MULTILINE,
            )
            updated = re.sub(rf"\b{re.escape(var)}\.append\(", f"{var}.add(", updated)
            if updated != code:
                code = updated
                applied.append(f"Converted `{var}` from `list` to `set` for O(1) membership checks.")

    # 2. `buf.pop(0)` / `buf.insert(0, x)` -> `collections.deque`
    pop0_match = re.search(r"\b([a-zA-Z_]\w*)\.pop\(\s*0\s*\)", code)
    if pop0_match:
        qvar = pop0_match.group(1)
        updated = code
        if "from collections import deque" not in updated:
            updated = "from collections import deque\n" + updated
        updated = re.sub(
            rf"(\b{re.escape(qvar)}\s*=\s*)list\(([^)]+)\)",
            r"\1deque(\2)",
            updated,
        )
        updated = re.sub(
            rf"\b{re.escape(qvar)}\.pop\(\s*0\s*\)",
            f"{qvar}.popleft()",
            updated,
        )
        if updated != code:
            code = updated
            applied.append(f"Swapped `{qvar}.pop(0)` to `deque.popleft()` (O(n) → O(1) per pop).")

    # 3. `s = ''` + `s += ...` inside a loop -> list + `''.join(...)`
    str_init = re.search(r"^(\s*)([a-zA-Z_]\w*)\s*=\s*(['\"])\3\s*$", code, flags=re.MULTILINE)
    if str_init and re.search(r"\b(for|while)\b", code):
        svar = str_init.group(2)
        aug_re = re.compile(rf"^(\s*){re.escape(svar)}\s*\+=\s*(.+)$", flags=re.MULTILINE)
        if aug_re.search(code):
            updated = re.sub(
                rf"^(\s*){re.escape(svar)}\s*=\s*(['\"])\2\s*$",
                rf"\1{svar}_parts = []",
                code,
                count=1,
                flags=re.MULTILINE,
            )
            updated = aug_re.sub(rf"\1{svar}_parts.append(\2)", updated)
            updated = re.sub(rf"\blen\({re.escape(svar)}\)", f"len(''.join({svar}_parts))", updated)
            updated = re.sub(rf"(\breturn\s+){re.escape(svar)}\b", rf"\1''.join({svar}_parts)", updated)
            if updated != code:
                code = updated
                applied.append(f"Replaced string `+=` loop on `{svar}` with list `.append()` + `''.join()` (O(n²) → O(n)).")

    # 4. Unmemoized branching recursion (`def fn(k): ... return fn(k-1) + fn(k-2)`) -> `@lru_cache`
    if "@lru_cache" not in code and "@cache" not in code:
        lines = code.splitlines()
        for idx, ln in enumerate(lines):
            m = re.match(r"^(\s*)def\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)\s*:", ln)
            if not m:
                continue
            indent, fname, params = m.group(1), m.group(2), m.group(3)
            if len(params.strip()) == 0:
                continue
            # Inspect body at deeper indent
            body_lines = []
            for bl in lines[idx + 1 :]:
                if bl.strip() == "":
                    body_lines.append(bl)
                    continue
                if len(bl) - len(bl.lstrip()) <= len(indent):
                    break
                body_lines.append(bl)
            body = "\n".join(body_lines)
            calls = len(re.findall(rf"\b{re.escape(fname)}\s*\(", body))
            if calls >= 2 and "// 2" not in body and "[:mid]" not in body and "[:m]" not in body:
                lines.insert(idx, f"{indent}@lru_cache(maxsize=None)")
                updated = "\n".join(lines) + ("\n" if code.endswith("\n") else "")
                if "from functools import lru_cache" not in updated:
                    updated = "from functools import lru_cache\n" + updated
                code = updated
                applied.append(f"Added `@lru_cache(maxsize=None)` to recursive `{fname}` to eliminate exponential recomputation.")
                break

    # 5. `arr.index(x)` inside loop -> prebuilt dict map
    idx_call = re.search(r"([a-zA-Z_]\w*)\.index\(\s*([a-zA-Z_]\w*)\s*\)", code)
    if idx_call and re.search(r"\bfor\s+", code):
        arr_var, item_var = idx_call.group(1), idx_call.group(2)
        loop_m = re.search(rf"^(\s*)for\s+{re.escape(item_var)}\s+in\s+{re.escape(arr_var)}\s*:", code, flags=re.MULTILINE)
        if loop_m:
            ind = loop_m.group(1)
            map_line = f"{ind}_idx_map = {{v: i for i, v in enumerate({arr_var})}}\n"
            pos = loop_m.start()
            updated = code[:pos] + map_line + code[pos:]
            updated = updated.replace(f"{arr_var}.index({item_var})", f"_idx_map[{item_var}]")
            if updated != code:
                code = updated
                applied.append(f"Prebuilt `_idx_map` dict before loop to turn `.index()` from O(n) → O(1).")

    changed = len(applied) > 0 and code != source
    diff_lines = list(
        difflib.unified_diff(
            source.splitlines(),
            code.splitlines(),
            fromfile="before.py",
            tofile="after.py",
            lineterm="",
        )
    ) if changed else []

    return {
        "changed": changed,
        "optimized_code": code,
        "applied_fixes": applied,
        "diff": "\n".join(diff_lines),
    }


def estimate_speedup(alpha_before: float, logc_before: float, alpha_after: float, logc_after: float, n: int = 10_000) -> Optional[float]:
    """Computes predicted speedup factor T_before(n) / T_after(n) at input size n."""
    import math
    if n <= 1:
        return None
    log_n = math.log10(float(n))
    lt_b = logc_before + alpha_before * log_n
    lt_a = logc_after + alpha_after * log_n
    diff = max(-6.0, min(9.0, lt_b - lt_a))
    return round(10.0 ** diff, 1)
