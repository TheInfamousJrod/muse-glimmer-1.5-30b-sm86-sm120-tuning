#!/usr/bin/env bash
# 2x RTX 5060 Ti 16 GB (SM120, 32 GB) | AtomicChat Q6_K GGUF | 512K hybrid q4_1/f16 KV LM-only + DFlash-2
# Verified 7-iter b=1: 93.6 R1 / 62.1 C1 (173.7 W) | 97.51% top-1 vs BF16 Gold
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

MODEL_GGUF="${MODEL_GGUF:-/path/to/Muse-Glimmer-1.5-30B-Q6_K.gguf}"
DRAFT_GGUF="${DRAFT_GGUF:-/path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "$MODEL_GGUF" \
  --model-draft "$DRAFT_GGUF" --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 \
  --host 127.0.0.1 --port "$PORT" \
  -ngl 999 -sm layer -ts 0.56,0.44 \
  -b 256 -ub 128 -c 524288 -np 1 -t 16 -fa on --jinja \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16
