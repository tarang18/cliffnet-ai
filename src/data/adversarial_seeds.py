"""30 hand-written adversarial seed functions covering all 10 required trap families."""

from __future__ import annotations

from typing import Any, Dict, List

ADVERSARIAL_SEEDS: List[Dict[str, Any]] = [
    # 1. Quadratic nested loops (3)
    {"id": "adv_quad_pairs", "repo": "adversarial_seeds", "func_name": "quad_pairs", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def quad_pairs(arr):\n    s = 0\n    for i in range(len(arr)):\n        for j in range(len(arr)):\n            s += (arr[i] ^ arr[j]) & 7\n    return s\n"},
    {"id": "adv_quad_tri", "repo": "adversarial_seeds", "func_name": "quad_upper_tri", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def quad_upper_tri(arr):\n    c = 0\n    n = len(arr)\n    for i in range(n):\n        for j in range(i + 1, n):\n            if arr[i] == arr[j]:\n                c += 1\n    return c\n"},
    {"id": "adv_cubic_triples", "repo": "adversarial_seeds", "func_name": "cubic_triples", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "cubic"},
     "source": "def cubic_triples(arr):\n    c = 0\n    n = len(arr)\n    for i in range(n):\n        for j in range(n):\n            for k in range(n):\n                c += (arr[i] + arr[j] + arr[k]) & 1\n    return c\n"},
    # 2. O(n**2) memory list-of-lists (3)
    {"id": "adv_mem_grid", "repo": "adversarial_seeds", "func_name": "mem_grid", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def mem_grid(arr):\n    n = len(arr)\n    g = [[arr[i] + arr[j] for j in range(n)] for i in range(n)]\n    return g[0][-1]\n"},
    {"id": "adv_mem_dp_append", "repo": "adversarial_seeds", "func_name": "mem_dp_append", "input_spec": {"kind": "int", "size_param": "n", "scale": "quad"},
     "source": "def mem_dp_append(n):\n    rows = []\n    for i in range(n):\n        row = [0] * n\n        row[i] = i\n        rows.append(row)\n    return len(rows)\n"},
    {"id": "adv_mem_adj_matrix", "repo": "adversarial_seeds", "func_name": "mem_adj_matrix", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def mem_adj_matrix(arr):\n    n = len(arr)\n    mat = [[1 if i == j else 0 for j in range(n)] for i in range(n)]\n    return sum(mat[0])\n"},
    # 3. list.insert(0, x) & pop(0) (3)
    {"id": "adv_insert0_loop", "repo": "adversarial_seeds", "func_name": "prepend_list", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def prepend_list(arr):\n    out = []\n    for x in arr:\n        out.insert(0, x)\n    return out[0]\n"},
    {"id": "adv_pop0_drain", "repo": "adversarial_seeds", "func_name": "drain_front", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def drain_front(arr):\n    q = list(arr)\n    s = 0\n    while q:\n        s += q.pop(0)\n    return s\n"},
    {"id": "adv_deque_contrast", "repo": "adversarial_seeds", "func_name": "drain_deque_ok", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "poly"},
     "source": "def drain_deque_ok(arr):\n    q = deque(arr)\n    s = 0\n    while q:\n        s += q.popleft()\n    return s\n"},
    # 4. x in list (3)
    {"id": "adv_in_list_dedup", "repo": "adversarial_seeds", "func_name": "dedup_list_bad", "input_spec": {"kind": "list_unique", "size_param": "arr", "scale": "quad"},
     "source": "def dedup_list_bad(arr):\n    seen = []\n    for x in arr:\n        if x not in seen:\n            seen.append(x)\n    return len(seen)\n"},
    {"id": "adv_in_set_good", "repo": "adversarial_seeds", "func_name": "dedup_set_ok", "input_spec": {"kind": "list_unique", "size_param": "arr", "scale": "poly"},
     "source": "def dedup_set_ok(arr):\n    seen = set()\n    for x in arr:\n        if x not in seen:\n            seen.add(x)\n    return len(seen)\n"},
    {"id": "adv_list_index_loop", "repo": "adversarial_seeds", "func_name": "index_in_loop", "input_spec": {"kind": "list_unique", "size_param": "arr", "scale": "quad"},
     "source": "def index_in_loop(arr):\n    s = 0\n    for x in arr:\n        s += arr.index(x)\n    return s\n"},
    # 5. string += in loop (3)
    {"id": "adv_str_plus_eq", "repo": "adversarial_seeds", "func_name": "str_concat_bad", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def str_concat_bad(arr):\n    out = ''\n    for x in arr:\n        out += str(x) + ','\n    return len(out)\n"},
    {"id": "adv_str_plus_alias", "repo": "adversarial_seeds", "func_name": "str_concat_keep", "input_spec": {"kind": "string", "size_param": "s", "scale": "quad"},
     "source": "def str_concat_keep(s):\n    buf = ''\n    prev = ''\n    for ch in s:\n        prev = buf\n        buf += ch\n    return len(buf) + len(prev)\n"},
    {"id": "adv_str_join_ok", "repo": "adversarial_seeds", "func_name": "str_join_ok", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "poly"},
     "source": "def str_join_ok(arr):\n    parts = []\n    for x in arr:\n        parts.append(str(x))\n    return len(','.join(parts))\n"},
    # 6. Slicing copies (3)
    {"id": "adv_slice_sum", "repo": "adversarial_seeds", "func_name": "slice_sum_bad", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def slice_sum_bad(arr):\n    s = 0\n    for i in range(len(arr)):\n        s += sum(arr[i:])\n    return s\n"},
    {"id": "adv_slice_prefix", "repo": "adversarial_seeds", "func_name": "slice_prefix_bad", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def slice_prefix_bad(arr):\n    t = 0\n    for i in range(1, len(arr) + 1):\n        t += arr[:i][-1]\n    return t\n"},
    {"id": "adv_slice_sort_loop", "repo": "adversarial_seeds", "func_name": "sort_slices_n2logn", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def sort_slices_n2logn(arr):\n    t = 0\n    for i in range(1, len(arr) + 1):\n        t += sorted(arr[:i])[0]\n    return t\n"},
    # 7. Deep recursion (3)
    {"id": "adv_rec_linear", "repo": "adversarial_seeds", "func_name": "rec_countdown", "input_spec": {"kind": "int", "size_param": "n", "scale": "poly"},
     "source": "def rec_countdown(n):\n    def go(k):\n        if k <= 0:\n            return 0\n        return 1 + go(k - 1)\n    return go(min(n, 400))\n"},
    {"id": "adv_rec_bsearch", "repo": "adversarial_seeds", "func_name": "rec_bsearch", "input_spec": {"kind": "sorted_list_and_target", "size_param": "arr", "scale": "log"},
     "source": "def rec_bsearch(arr, target):\n    def go(lo, hi):\n        if lo > hi:\n            return -1\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        return go(mid + 1, hi) if arr[mid] < target else go(lo, mid - 1)\n    return go(0, len(arr) - 1)\n"},
    {"id": "adv_rec_sum_slice", "repo": "adversarial_seeds", "func_name": "rec_sum_slice", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def rec_sum_slice(arr):\n    def go(xs):\n        if not xs:\n            return 0\n        return xs[0] + go(xs[1:])\n    return go(arr[:250])\n"},
    # 8. Memoized recursion (3)
    {"id": "adv_memo_fib", "repo": "adversarial_seeds", "func_name": "memo_fib", "input_spec": {"kind": "int", "size_param": "n", "scale": "poly"},
     "source": "def memo_fib(n):\n    @lru_cache(maxsize=None)\n    def f(k):\n        if k <= 1:\n            return k\n        return (f(k - 1) + f(k - 2)) & 0xFFFFFFFF\n    return f(min(n, 300))\n"},
    {"id": "adv_memo_stairs", "repo": "adversarial_seeds", "func_name": "memo_stairs", "input_spec": {"kind": "int", "size_param": "n", "scale": "poly"},
     "source": "def memo_stairs(n):\n    memo = {0: 1, 1: 1}\n    def f(k):\n        if k in memo:\n            return memo[k]\n        memo[k] = (f(k - 1) + f(k - 2)) & 0xFFFFFFFF\n        return memo[k]\n    return f(min(n, 300))\n"},
    {"id": "adv_memo_grid", "repo": "adversarial_seeds", "func_name": "memo_paths", "input_spec": {"kind": "int_pair", "size_param": "n", "has_m": True, "scale": "nm"},
     "source": "def memo_paths(n, m):\n    @lru_cache(maxsize=None)\n    def go(r, c):\n        if r == 0 or c == 0:\n            return 1\n        return (go(r - 1, c) + go(r, c - 1)) & 0xFFFFFFFF\n    return go(min(n, 40), min(m, 40))\n"},
    # 9. itertools / generators (3)
    {"id": "adv_iter_perms", "repo": "adversarial_seeds", "func_name": "iter_perms", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "fact"},
     "source": "def iter_perms(arr):\n    s = 0\n    for p in permutations(arr):\n        s += p[0]\n    return s\n"},
    {"id": "adv_iter_combs2", "repo": "adversarial_seeds", "func_name": "iter_combs2", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "quad"},
     "source": "def iter_combs2(arr):\n    s = 0\n    for a, b in combinations(arr, 2):\n        s += a + b\n    return s\n"},
    {"id": "adv_iter_gen_chain", "repo": "adversarial_seeds", "func_name": "iter_gen_sum", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "poly"},
     "source": "def iter_gen_sum(arr):\n    def evens(xs):\n        for x in xs:\n            if x % 2 == 0:\n                yield x * x\n    return sum(evens(arr))\n"},
    # 10. Exponential backtracking (3)
    {"id": "adv_bt_subsets", "repo": "adversarial_seeds", "func_name": "bt_subsets", "input_spec": {"kind": "list_int", "size_param": "arr", "scale": "exp"},
     "source": "def bt_subsets(arr):\n    def dfs(i, total):\n        if i == len(arr):\n            return 1 if total >= 0 else 0\n        return dfs(i + 1, total + arr[i]) + dfs(i + 1, total)\n    return dfs(0, 0)\n"},
    {"id": "adv_bt_fib_raw", "repo": "adversarial_seeds", "func_name": "bt_fib_raw", "input_spec": {"kind": "int", "size_param": "n", "scale": "exp"},
     "source": "def bt_fib_raw(n):\n    if n <= 1:\n        return n\n    return bt_fib_raw(n - 1) + bt_fib_raw(n - 2)\n"},
    {"id": "adv_bt_coin_ways", "repo": "adversarial_seeds", "func_name": "bt_ways", "input_spec": {"kind": "int", "size_param": "n", "scale": "exp"},
     "source": "def bt_ways(n):\n    if n < 0:\n        return 0\n    if n == 0:\n        return 1\n    return bt_ways(n - 1) + bt_ways(n - 2)\n"},
]
