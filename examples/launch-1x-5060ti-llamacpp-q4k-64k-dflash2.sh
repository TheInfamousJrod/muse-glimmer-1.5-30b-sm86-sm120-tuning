#!/usr/bin/env bash
# 1x RTX 5060 Ti 16 GB (SM120) | Meta QAD INT4-Q4_K GGUF | 64K LM-only + DFlash-2 (50/52 layers on GPU)
# Verified 7-iter b=1: 54.9 R1 / 44.3 C1 at 88.5 W (62.0 R1 tok/s per 100 W)
# Note: offloads token_embd.weight and DFlash-2 selector_.* tensors to host RAM.
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_GGUF="${MODEL_GGUF:-/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
DRAFT_GGUF="${DRAFT_GGUF:-/path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "$MODEL_GGUF" \
  --model-draft "$DRAFT_GGUF" --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 \
  --host 127.0.0.1 --port "$PORT" \
  -ngl 50 -ot token_embd.weight=CPU -otd 'selector_.*=CPU' \
  -b 256 -ub 128 --load-mode none -c 65536 -np 1 -t 16 -fa on --jinja \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16
