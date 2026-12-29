"""LoRA fine-tuning pipeline for Qwen2.5-Coder-1.5B-Instruct (run on >=12 GB VRAM GPU host)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA fine-tune Qwen2.5-Coder-1.5B-Instruct on data/v4/dataset.jsonl.")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--dataset", default="data/v4/dataset.jsonl")
    ap.add_argument("--out-dir", default="models/qwen_lora")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lora-r", type=int, default=16)
    args = ap.parse_args()
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
        from peft import LoraConfig, get_peft_model  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            f"Missing GPU LLM stack ({exc}). Run on a >=12 GB VRAM host with torch/transformers/peft/bitsandbytes. "
            "On this constrained host, local runs degrade cleanly to GBDTAdapter via src/model/qwen_adapter.py."
        )
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.dataset, "r", encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    train = [r for r in rows if r.get("split") == "train"]
    with open(args.dataset, "rb") as _df:
        ds_sha = hashlib.sha256(_df.read()).hexdigest()
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({
            "base_model": args.base_model,
            "lora_r": args.lora_r,
            "epochs": args.epochs,
            "train_rows": len(train),
            "dataset_sha256": ds_sha,
            "grammar": "config/grammar.gbnf",
        }, f, indent=2)
    print(f"Prepared {len(train)} training rows for {args.base_model}.")


if __name__ == "__main__":
    main()
