#!/usr/bin/env bash
# 4x RTX 3090 (SM86, 96 GB) | Full Unquantized BF16 + NVFP4 DFlash-2 k=15 | 1M BF16 KV (1.10M pool) LM-only
# Verified 7-iter b=1: 220.6 R1 / 148.5 C1 | 99.36% top-1 vs Gold | 983K: 1,976 pf / 22.1 dec | c=4: 393.6
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=SYS
export VLLM_NO_USAGE_STATS=1

MODEL="${MODEL:-meta-models/Muse-Glimmer-1.5-30B}"
DRAFT="${DRAFT:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
PORT="${PORT:-8000}"

exec vllm serve "$MODEL" \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --host 127.0.0.1 --port "$PORT" \
  -tp 4 --dtype bfloat16 \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype auto \
  --no-enable-extensible-kv-cache \
  --enable-prefix-caching \
  --disable-custom-all-reduce \
  --language-model-only \
  --reasoning-parser muse \
  --enable-auto-tool-choice --tool-call-parser muse \
  --kernel-config.linear_backend humming \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":15}"
