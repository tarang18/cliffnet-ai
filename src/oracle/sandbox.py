"""Isolated subprocess sandbox runner with hard timeout & memory caps."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_worker_subprocess(
    source: str,
    func_name: str,
    input_spec: Dict[str, Any],
    schedule: List[List[Optional[int]]],
    strategy: str,
    *,
    seed: int = 42,
    call_timeout_s: float = 0.6,
    subprocess_timeout_s: float = 10.0,
    memory_cap_mb: int = 128,
    early_abort_growth_ratio: float = 2.2,
    python_exe: Optional[str] = None,
) -> Dict[str, Any]:
    exe = python_exe or sys.executable
    payload = json.dumps({
        "source": source,
        "func_name": func_name,
        "input_spec": input_spec,
        "schedule": schedule,
        "strategy": strategy,
        "seed": seed,
        "call_timeout_s": call_timeout_s,
        "memory_cap_mb": memory_cap_mb,
        "early_abort_growth_ratio": early_abort_growth_ratio,
    })
    env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""), "PYTHONUTF8": "1"}
    try:
        proc = subprocess.run(
            [exe, "-m", "src.oracle.worker"],
            input=payload,
            capture_output=True,
            text=True,
            timeout=subprocess_timeout_s,
            cwd=ROOT_DIR,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "subprocess_timeout", "strategy": strategy, "points": []}
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit_{proc.returncode}").strip()[:240]
        return {"ok": False, "error": err, "strategy": strategy, "points": []}
    try:
        return json.loads(proc.stdout)
    except Exception as exc:
        return {"ok": False, "error": f"bad_json: {exc}", "strategy": strategy, "points": []}


def run_batch_subprocess(
    source: str,
    func_name: str,
    input_spec: Dict[str, Any],
    schedule: List[List[Optional[int]]],
    strategies: List[str],
    *,
    repeats_k: int = 3,
    seed: int = 42,
    call_timeout_s: float = 0.4,
    subprocess_timeout_s: float = 18.0,
    memory_cap_mb: int = 128,
    python_exe: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs all K repeats x strategies for ONE function inside one isolated subprocess."""
    exe = python_exe or sys.executable
    payload = json.dumps({
        "batch": True,
        "source": source,
        "func_name": func_name,
        "input_spec": input_spec,
        "schedule": schedule,
        "strategies": list(strategies),
        "repeats_k": repeats_k,
        "seed": seed,
        "call_timeout_s": call_timeout_s,
        "memory_cap_mb": memory_cap_mb,
    })
    env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""), "PYTHONUTF8": "1"}
    try:
        proc = subprocess.run(
            [exe, "-m", "src.oracle.worker"],
            input=payload,
            capture_output=True,
            text=True,
            timeout=subprocess_timeout_s,
            cwd=ROOT_DIR,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "subprocess_timeout", "repeats": []}
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit_{proc.returncode}").strip()[:240]
        return {"ok": False, "error": err, "repeats": []}
    try:
        return json.loads(proc.stdout)
    except Exception as exc:
        return {"ok": False, "error": f"bad_json: {exc}", "repeats": []}
