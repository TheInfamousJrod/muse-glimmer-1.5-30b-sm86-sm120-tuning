#!/usr/bin/env bash
# 4x RTX 3090 (SM86, 96 GB) | Muse-Glimmer-1.5-30B-FP8 (Humming FP8_BLOCK) | 1M BF16 KV (1.64M pool) + Vision
# Verified 7-iter b=1: 301.8 R1 / 204.0 C1 | 98.55% top-1 vs BF16 Gold
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=SYS
export VLLM_NO_USAGE_STATS=1

MODEL="${MODEL:-abdulaziz-almalki/Muse-Glimmer-1.5-30B-FP8}"
DRAFT="${DRAFT:-meta-models/Muse-Glimmer-1.5-30B-assistant}"
PORT="${PORT:-8000}"

exec vllm serve "$MODEL" \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --host 127.0.0.1 --port "$PORT" \
  -tp 4 --dtype bfloat16 \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.94 \
  --kv-cache-dtype auto \
  --no-enable-extensible-kv-cache \
  --enable-prefix-caching \
  --disable-custom-all-reduce \
  --reasoning-parser muse \
  --enable-auto-tool-choice --tool-call-parser muse \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --kernel-config.linear_backend humming \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":15}"
