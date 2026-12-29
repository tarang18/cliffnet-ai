#!/usr/bin/env bash
# Merge Qwen2.5-Coder-1.5B-Instruct LoRA -> Q4_K_M 4-bit GGUF + SHA-256 pin
set -euo pipefail

MERGED_DIR="${1:-models/qwen_merged}"
OUT_GGUF="${2:-models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf}"

python llama.cpp/convert_hf_to_gguf.py "$MERGED_DIR" --outtype f16 --outfile /tmp/qwen_f16.gguf
llama-quantize /tmp/qwen_f16.gguf "$OUT_GGUF" Q4_K_M
sha256sum "$OUT_GGUF" | tee "${OUT_GGUF}.sha256"
