"""One-shot host startup calibration kernel converting coef_ops -> seconds.

Runs a fixed pure-Python micro-loop ONCE at startup (cached in memory/disk).
Never executes or times the target function during prediction.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, Optional

_CACHED_OPS_PER_SEC: Optional[float] = None
DEFAULT_CACHE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "host_calibration.json"
)


def measure_host_ops_per_sec(iterations: int = 80_000, trials: int = 5) -> float:
    """Runs a deterministic synthetic micro-kernel (loop + arithmetic + list/dict access)."""
    buf = [i & 0xFF for i in range(64)]
    lut = {i: (i * 3) & 0xFF for i in range(64)}
    samples = []
    # Warm up
    acc = 0
    for i in range(5_000):
        idx = i & 63
        acc = (acc + buf[idx] + lut[idx]) & 0xFFFF
    for _ in range(trials):
        t0 = time.perf_counter_ns()
        s = 0
        for i in range(iterations):
            idx = i & 63
            s = (s + buf[idx] + lut[idx]) & 0xFFFF
        dt_s = max((time.perf_counter_ns() - t0) / 1e9, 1e-6)
        samples.append(iterations / dt_s)
    samples.sort()
    return float(samples[len(samples) // 2])


def get_host_calibration(cache_path: str = DEFAULT_CACHE_PATH, force: bool = False) -> Dict[str, float]:
    """Returns cached {ops_per_sec, calibrated_at_unix} running startup kernel at most once."""
    global _CACHED_OPS_PER_SEC
    if not force and _CACHED_OPS_PER_SEC is not None:
        return {"ops_per_sec": _CACHED_OPS_PER_SEC}
    if not force and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            ops = float(data["ops_per_sec"])
            if ops > 1e3:
                _CACHED_OPS_PER_SEC = ops
                return data
        except Exception:
            pass
    ops = measure_host_ops_per_sec()
    _CACHED_OPS_PER_SEC = ops
    data = {"ops_per_sec": round(ops, 2), "calibrated_at_unix": round(time.time(), 2)}
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError:
        pass
    return data


def ops_coef_to_seconds_coef(coef_ops: float, ops_per_sec: float) -> float:
    """Converts line-ops coefficient into estimated wall-seconds coefficient."""
    if coef_ops <= 0 or ops_per_sec <= 0:
        return 0.0
    return float(coef_ops / ops_per_sec)
