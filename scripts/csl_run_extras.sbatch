#!/usr/bin/env bash
#SBATCH --job-name=semcache_extras_csl
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=logs/csl_extras_%j.out
#SBATCH --error=logs/csl_extras_%j.err

# Optional fallback to idle 24GB A5000:
#   sbatch --gres=gpu:a5000:1 scripts/csl_run_extras.sbatch

set -euo pipefail
mkdir -p logs

module load cuda/cuda-12.9 2>/dev/null || true
source "$HOME/.venvs/semcache/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/tmp/flashinfer-$USER"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [1/3] Concurrent Multi-User vLLM Continuous Batching (C=4, 8 on Qwen3-4B) ==="
python3 -u -m src.exp3_concurrent_vllm \
  --backend vllm_server \
  --model Qwen/Qwen3-4B \
  --workload uniform \
  --concurrencies 4 8 \
  --n-requests 400 --warmup 80 \
  --max-paper-chars 18000 --max-new-tokens 24 \
  --sim-threshold 0.90 \
  --seeds 42 43 44 \
  --output-dir results/exp3_vllm_csl/concurrent

python3 -u -m src.exp3_concurrent_vllm \
  --backend vllm_server \
  --model Qwen/Qwen3-4B \
  --workload predictable_sequences \
  --concurrencies 4 8 \
  --n-requests 400 --warmup 80 \
  --max-paper-chars 18000 --max-new-tokens 24 \
  --sim-threshold 0.90 \
  --seeds 42 43 44 \
  --output-dir results/exp3_vllm_csl/concurrent

echo "=== [2/3] Second Real Long-Document Dataset: NarrativeQA (Qwen3-4B, vLLM APC) ==="
for WL in uniform predictable_sequences; do
  python3 -u -m src.exp3_qasper \
    --backend vllm \
    --dataset narrativeqa \
    --model Qwen/Qwen3-4B \
    --workload "$WL" \
    --n-requests 400 --warmup 80 \
    --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
    --max-paper-chars 18000 --max-new-tokens 24 \
    --prefer-longest --sim-threshold 0.90 \
    --auto-calibrate-pr --vllm-auto-kv-blocks --vllm-max-model-len 6144 \
    --configs B E F G H I \
    --seeds 42 43 44 45 46 \
    --output-dir results/exp3_vllm_csl/narrativeqa
done

echo "=== [3/3] Adversarial Near-Miss & Similarity Threshold Sensitivity (tau = 0.82..0.96) ==="
python3 -u -m src.exp3_threshold_sensitivity \
  --backend vllm \
  --model Qwen/Qwen3-4B \
  --thresholds 0.82 0.86 0.90 0.92 0.94 0.96 \
  --n-requests 300 --warmup 60 \
  --max-paper-chars 16000 --max-new-tokens 24 \
  --seeds 42 43 44 \
  --output-dir results/exp3_vllm_csl/threshold

echo "=== All 3 extra robustness suites completed cleanly! ==="
