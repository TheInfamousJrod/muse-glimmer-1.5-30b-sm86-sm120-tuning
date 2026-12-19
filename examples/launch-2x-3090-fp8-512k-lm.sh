#!/usr/bin/env bash
# 2x RTX 3090 NVLink4 (SM86, 48 GB) | FP8_BLOCK (Humming) | 512K BF16 KV (789K pool) LM-only
# Verified 7-iter b=1: 259.7 R1 / 186.1 C1 | 98.55% top-1 vs BF16 Gold
set -euo pipefail

unset PYTORCH_CUDA_ALLOC_CONF || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=SYS
export VLLM_NO_USAGE_STATS=1
export VLLM_FORCE_CUSTOM_ALL_REDUCE=1

MODEL="${MODEL:-abdulaziz-almalki/Muse-Glimmer-1.5-30B-FP8}"
DRAFT="${DRAFT:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
PORT="${PORT:-8000}"

exec vllm serve "$MODEL" \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --host 127.0.0.1 --port "$PORT" \
  -tp 2 --dtype bfloat16 \
  --max-model-len 524288 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype auto \
  --no-enable-extensible-kv-cache \
  --enable-prefix-caching \
  --language-model-only \
  --reasoning-parser muse \
  --enable-auto-tool-choice --tool-call-parser muse \
  --kernel-config.linear_backend humming \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":15}"
