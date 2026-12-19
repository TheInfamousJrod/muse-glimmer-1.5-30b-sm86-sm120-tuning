#!/usr/bin/env bash
# 1x RTX 3090 (SM86, 24 GB) | Meta QAD INT4-Q4_K GGUF | 256K hybrid q4_1/f16 KV + Vision + DFlash-2
# Verified 7-iter b=1: 162.8 R1 / 125.7 C1 | Requires llama.cpp master + PR #35154 (--cache-type-*-swa)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_GGUF="${MODEL_GGUF:-/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
MMPROJ_GGUF="${MMPROJ_GGUF:-/path/to/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
DRAFT_GGUF="${DRAFT_GGUF:-/path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "$MODEL_GGUF" \
  --mmproj "$MMPROJ_GGUF" --image-max-tokens 4096 \
  --model-draft "$DRAFT_GGUF" --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 \
  --host 127.0.0.1 --port "$PORT" \
  -ngl 999 -fa on --jinja -sm none -c 262144 -np 1 \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16
