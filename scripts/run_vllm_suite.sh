#!/usr/bin/env bash
# Zero-compromise production vLLM + Automatic Prefix Caching (APC) multi-model validation suite
# Full 26k-char (~6.5k-token) papers, 48-token realistic answers, 600 reqs (150 warmup + 450 eval),
# 5 matched seeds (42..46), exact tokenizer-calibrated KV capacity @ block_size=16.
set -euo pipefail

OUT_ROOT="${1:-results/exp3_vllm_csl_v2}"
mkdir -p "$OUT_ROOT"

echo "=== GPU Hardware ==="
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv

MODELS=(
  "Qwen/Qwen3-1.7B"
  "Qwen/Qwen3-4B"
  "Qwen/Qwen3-8B"
)
WORKLOADS=(
  "uniform"
  "predictable_sequences"
  "changing_popularity"
)

for MODEL in "${MODELS[@]}"; do
  TAG="$(echo "$MODEL" | tr '/' '_' | tr '[:upper:]' '[:lower:]')"
  MODEL_DIR="$OUT_ROOT/$TAG"
  mkdir -p "$MODEL_DIR"
  for WL in "${WORKLOADS[@]}"; do
    echo ">>> [vLLM APC] model=$MODEL workload=$WL -> $MODEL_DIR"
    python3 -u -m src.exp3_qasper \
      --backend vllm \
      --model "$MODEL" \
      --workload "$WL" \
      --n-requests 600 \
      --warmup 150 \
      --n-docs 8 \
      --semantic-cap 16 \
      --prefix-cap 4 \
      --window-size 256 \
      --max-new-tokens 48 \
      --max-paper-chars 26000 \
      --prefer-longest \
      --sim-threshold 0.90 \
      --auto-calibrate-pr \
      --vllm-auto-kv-blocks \
      --vllm-max-model-len 8192 \
      --configs A B D E F G H I --resume \
      --seeds 42 43 44 45 46 \
      --output-dir "$MODEL_DIR" \
      2>&1 | tee "$MODEL_DIR/vllm_${WL}.log"
  done
done

echo "=== All vLLM multi-model runs completed cleanly: $OUT_ROOT ==="
