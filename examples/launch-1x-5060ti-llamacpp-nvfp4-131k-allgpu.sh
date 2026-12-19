#!/usr/bin/env bash
# 1x RTX 5060 Ti 16 GB (SM120) | unsloth NVFP4 GGUF | 131K LM-only (all 52/52 layers on GPU, no spec)
# Verified 7-iter b=1: 32.3 R1 / 32.3 C1 | 1,427.3 R1 prefill | Only token_embd.weight on CPU
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_GGUF="${MODEL_GGUF:-/path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "$MODEL_GGUF" \
  --host 127.0.0.1 --port "$PORT" \
  -ngl 999 -ot token_embd.weight=CPU \
  -b 512 -ub 256 --load-mode none -c 131072 -np 1 -t 16 -fa on --jinja \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16
