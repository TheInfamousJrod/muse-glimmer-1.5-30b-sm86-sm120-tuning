#!/usr/bin/env bash
# 2x RTX 5060 Ti 16 GB (SM120, 32 GB) | MarlinNvFp4 W4A16 | 512K pure BF16 KV (576K pool) + Vision
# Verified 7-iter b=1: 195.7 R1 / 141.9 C1 (244.3 W = 80.1 R1 tok/s per 100 W)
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
  -tp 2 --gpu-memory-utilization 0.94 \
  --no-enable-extensible-kv-cache \
  --kv-cache-dtype auto \
  --max-model-len 524288 \
  --max-num-seqs 2 --max-num-batched-tokens 2048 \
  --reasoning-parser muse \
  --enable-auto-tool-choice --tool-call-parser muse \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --kernel-config '{"linear_backend":"marlin"}' \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":15}"
