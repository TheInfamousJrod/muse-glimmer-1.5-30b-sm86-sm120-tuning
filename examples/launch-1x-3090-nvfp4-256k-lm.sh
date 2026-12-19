#!/usr/bin/env bash
# 1x RTX 3090 (SM86, 24 GB) | NVFP4 (Humming W4A16) | 256K BF16 KV (296K pool) LM-only
# Verified 7-iter b=1: 227.8 R1 / 172.0 C1 (305.6 W = 74.5 R1 tok/s per 100 W)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_NO_USAGE_STATS=1

MODEL="${MODEL:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
DRAFT="${DRAFT:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
PORT="${PORT:-8000}"

exec vllm serve "$MODEL" \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --host 127.0.0.1 --port "$PORT" \
  -tp 1 --dtype bfloat16 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype auto \
  --no-enable-extensible-kv-cache \
  --enable-prefix-caching \
  --language-model-only \
  --reasoning-parser muse \
  --enable-auto-tool-choice --tool-call-parser muse \
  --kernel-config.linear_backend humming \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":15}"
