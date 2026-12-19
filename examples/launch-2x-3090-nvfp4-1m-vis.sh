#!/usr/bin/env bash
# 2x RTX 3090 NVLink4 (SM86, 48 GB) | NVFP4 (Humming W4A16) | 1M BF16 KV (1.71M pool) + Vision
# Verified 7-iter b=1: 345.4 R1 / 261.9 C1 (607 W) | 983K: 1,148 pf / 27.2 dec | c=4: 535.3
# Note: unset PYTORCH_CUDA_ALLOC_CONF so native CustomAllReduce over NVLink4 activates cleanly.
set -euo pipefail

unset PYTORCH_CUDA_ALLOC_CONF || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=SYS
export VLLM_NO_USAGE_STATS=1
export VLLM_FORCE_CUSTOM_ALL_REDUCE=1

MODEL="${MODEL:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
DRAFT="${DRAFT:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
PORT="${PORT:-8000}"

exec vllm serve "$MODEL" \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --host 127.0.0.1 --port "$PORT" \
  -tp 2 --dtype bfloat16 \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.94 \
  --kv-cache-dtype auto \
  --no-enable-extensible-kv-cache \
  --enable-prefix-caching \
  --reasoning-parser muse \
  --enable-auto-tool-choice --tool-call-parser muse \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --kernel-config.linear_backend humming \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":15}"
