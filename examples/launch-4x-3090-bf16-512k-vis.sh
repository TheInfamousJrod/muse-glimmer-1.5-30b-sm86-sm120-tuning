#!/usr/bin/env bash
# 4x RTX 3090 (SM86, 96 GB) | Full Unquantized BF16 + BF16 DFlash-2 k=15 | 512K BF16 KV (699K pool) + Vision
# Verified 7-iter b=1: 221.4 R1 / 136.3 C1 (4.6x over vanilla 47.9 R1 BF16 baseline)
# Requires vllm-nvlink-pair-comm for TP4_HIERAR <=64KB (order GPUs PairA_0,PairA_1,PairB_0,PairB_1).
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=SYS
export VLLM_NO_USAGE_STATS=1
export VLLM_TP4_HIERAR=1 VLLM_TP4_HIER=1 VLLM_TP4_HIER2SM=1 VLLM_TP4_BLOCKS_H2SM=2
export VLLM_TP4_HIER_MAX_BYTES=65536
export VLLM_TP4_HIER_CE=0 VLLM_TP4_AG_CE=0 VLLM_TP4_BLOCKS_HIER=32 VLLM_TP4_BLOCKS_AG=8

MODEL="${MODEL:-meta-models/Muse-Glimmer-1.5-30B}"
DRAFT="${DRAFT:-meta-models/Muse-Glimmer-1.5-30B-assistant}"
PORT="${PORT:-8000}"

exec vllm serve "$MODEL" \
  --served-model-name meta-models/Muse-Glimmer-1.5-30B \
  --host 127.0.0.1 --port "$PORT" \
  -tp 4 --dtype bfloat16 \
  --max-model-len 524288 \
  --gpu-memory-utilization 0.94 \
  --kv-cache-dtype auto \
  --no-enable-extensible-kv-cache \
  --enable-prefix-caching \
  --disable-custom-all-reduce \
  --reasoning-parser muse \
  --enable-auto-tool-choice --tool-call-parser muse \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":15}"
