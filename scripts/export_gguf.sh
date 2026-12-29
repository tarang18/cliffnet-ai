#!/usr/bin/env bash
# Merge Qwen2.5-Coder-1.5B-Instruct LoRA -> Q4_K_M 4-bit GGUF + SHA-256 pin
set -euo pipefail

MERGED_DIR="${1:-models/qwen_merged}"
OUT_GGUF="${2:-models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf}"

TMP_F16="$(mktemp --suffix=.gguf)"
trap 'rm -f "$TMP_F16"' EXIT

python llama.cpp/convert_hf_to_gguf.py "$MERGED_DIR" --outtype f16 --outfile "$TMP_F16"
llama-quantize "$TMP_F16" "$OUT_GGUF" Q4_K_M
sha256sum "$OUT_GGUF" | tee "${OUT_GGUF}.sha256"
