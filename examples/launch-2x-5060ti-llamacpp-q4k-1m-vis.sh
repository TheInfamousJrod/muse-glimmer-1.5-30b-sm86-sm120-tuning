#!/usr/bin/env bash
# 2x RTX 5060 Ti 16 GB (SM120, 32 GB) | Meta QAD INT4-Q4_K GGUF | 1M hybrid q4_1/f16 KV + Vision + DFlash-2
# Verified 7-iter b=1: 119.1 R1 / 84.1 C1 (174.4 W) | Use -sm layer (llama.cpp -sm tensor crashes with DFlash-2)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

MODEL_GGUF="${MODEL_GGUF:-/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
MMPROJ_GGUF="${MMPROJ_GGUF:-/path/to/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
DRAFT_GGUF="${DRAFT_GGUF:-/path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "$MODEL_GGUF" \
  --mmproj "$MMPROJ_GGUF" \
  --model-draft "$DRAFT_GGUF" --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 \
  --host 127.0.0.1 --port "$PORT" \
  -ngl 999 -sm layer -ts 0.43,0.57 \
  -b 256 -ub 128 -c 1048576 -np 1 -t 16 -fa on --jinja \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16
