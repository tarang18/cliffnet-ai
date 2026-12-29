"""Phase 5 CLI: `predict <file.py> --func f --n-arg n --budget 1s` -> strict JSON (or Speedscope) on stdout."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .calibration import get_host_calibration
from .exporters import contract_to_speedscope
from .model.baselines import StaticRulesAdapter
from .model.gbdt_backend import GBDTAdapter
from .model.ollama_bridge import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, ask_ollama_chat, check_ollama_available
from .model.qwen_adapter import QwenGGUFAdapter
from .profiler_ext import profile_native_vs_python, profile_threads

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GBDT = os.path.join(ROOT_DIR, "models", "gbdt_ast_probe.json")
DEFAULT_GBDT_NOPROBE = os.path.join(ROOT_DIR, "models", "gbdt_no_probe.json")
DEFAULT_GGUF = os.path.join(ROOT_DIR, "models", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")


def main() -> None:
    parser = argparse.ArgumentParser(prog="predict", description="Offline Python scaling predictor emitting strict JSON.")
    parser.add_argument("file", help="Path to Python source file")
    parser.add_argument("--func", required=True, help="Target function name")
    parser.add_argument("--n-arg", required=True, help="Designated size parameter name")
    parser.add_argument("--budget", default="1s", help="Budget string, e.g. 1s, 500ms, 256MB")
    parser.add_argument("--resource", choices=("time", "memory"), default="time")
    parser.add_argument("--backend", choices=("auto", "gbdt", "static", "qwen"), default="auto")
    parser.add_argument("--format", choices=("json", "speedscope"), default="json", help="Output format")
    parser.add_argument("--abstain-threshold", type=float, default=0.45)
    parser.add_argument("--ollama", action="store_true", help="Request optional loopback Ollama explanation (stderr)")
    parser.add_argument("--ollama-model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--profile-native", action="store_true", help="Opt-in cProfile C/built-in vs Python split (executes --func)")
    parser.add_argument("--profile-threads", type=int, default=0, help="Opt-in GIL/contention check across N threads (executes --func)")
    parser.add_argument("--sample-n", type=int, default=500, help="List input size for opt-in --profile-* flags")
    args = parser.parse_args()

    with open(args.file, "r", encoding="utf-8-sig") as f:
        source = f.read()

    cal = get_host_calibration()
    ops_per_sec = float(cal["ops_per_sec"])

    fallback = GBDTAdapter.load_json(DEFAULT_GBDT_NOPROBE) if os.path.exists(DEFAULT_GBDT_NOPROBE) else StaticRulesAdapter()
    if args.backend == "static":
        adapter = StaticRulesAdapter()
    elif args.backend == "qwen":
        adapter = QwenGGUFAdapter(DEFAULT_GGUF, expected_sha256="UNPINNED", fallback=fallback)
    else:
        adapter = fallback

    raw_json, payload = adapter.predict(
        source,
        args.n_arg,
        budget=args.budget,
        knee_resource=args.resource,
        ops_per_sec=ops_per_sec,
        probe_summary=None,
        abstain_threshold=args.abstain_threshold,
    )

    if args.format == "speedscope":
        sc = contract_to_speedscope(payload, profile_name=f"{os.path.basename(args.file)}:{args.func}")
        sys.stdout.write(json.dumps(sc, indent=2) + "\n")
    else:
        sys.stdout.write(raw_json + "\n")

    if args.ollama:
        status = check_ollama_available(args.ollama_url)
        if status.get("available"):
            res = ask_ollama_chat(
                f"Explain this scaling prediction in 3 concise sentences and suggest 1 fix.\nPrediction: {raw_json}\nCode:\n{source[:4000]}",
                model=args.ollama_model,
                base_url=args.ollama_url,
            )
            sys.stderr.write(f"[ollama:{args.ollama_model}] {res.get('response') or res.get('error')}\n")
        else:
            sys.stderr.write(f"[ollama:unavailable] {status.get('reason', 'not running')}\n")

    if args.profile_native or args.profile_threads > 0:
        ns: dict = {}
        exec(compile(source, args.file, "exec"), ns)
        fn = ns.get(args.func)
        if not callable(fn):
            sys.stderr.write(f"[profile:error] Function '{args.func}' not found.\n")
            return
        sample_arg = list(range(max(1, args.sample_n)))
        prof_out: dict = {}
        if args.profile_native:
            prof_out["native_vs_python"] = profile_native_vs_python(fn, sample_arg)
        if args.profile_threads > 0:
            prof_out["threads"] = profile_threads(fn, (sample_arg,), n_threads=args.profile_threads)
        sys.stderr.write(json.dumps(prof_out, indent=2) + "\n")


if __name__ == "__main__":
    main()
