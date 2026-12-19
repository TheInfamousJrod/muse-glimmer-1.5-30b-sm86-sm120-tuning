#!/usr/bin/env bash
# 2x RTX 5060 Ti 16 GB (SM120, 32 GB) | ggml-org Q8_0 GGUF | 256K hybrid q4_1/f16 KV LM-only (-sm tensor, no spec)
# Verified 7-iter b=1: 26.2 R1 / 26.2 C1 (232.0 W) | 97.67% top-1 vs BF16 Gold
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=SYS

MODEL_GGUF="${MODEL_GGUF:-/path/to/Muse-Glimmer-1.5-30B-Q8_0.gguf}"
PORT="${PORT:-8080}"

exec llama-server \
  -m "$MODEL_GGUF" \
  --host 127.0.0.1 --port "$PORT" \
  -ngl 999 -sm tensor -ot token_embd.weight=CPU \
  -b 512 -ub 256 -c 262144 -np 1 -t 16 -fa on --jinja \
  -ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16
