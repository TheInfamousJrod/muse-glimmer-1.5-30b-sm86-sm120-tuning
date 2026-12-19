#!/usr/bin/env bash
# 6x RTX 3090 (SM86, 144 GB, 3x NVLink4 pairs) | DP=3 x TP=2 NVFP4 (Humming W4A16) | 1M BF16 KV (4.82M total pool) + Vision
# Local multi-replica throughput: 1,467.8 R6 / 1,092.8 C6 / 1,133.8 C12 (b=1: 310.8 R1 / 270.8 C1)
# Order GPUs as PairA_0,PairA_1,PairB_0,PairB_1,PairC_0,PairC_1.
set -euo pipefail

unset PYTORCH_CUDA_ALLOC_CONF || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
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
  --data-parallel-size 3 --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.93 \
  --no-enable-extensible-kv-cache \
  --enable-prefix-caching \
  --max-num-seqs 12 --max-num-batched-tokens 4096 \
  --reasoning-parser muse \
  --enable-auto-tool-choice --tool-call-parser muse \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --kernel-config.linear_backend humming \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":15}"
