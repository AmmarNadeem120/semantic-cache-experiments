#!/usr/bin/env bash
#SBATCH --job-name=semcache_extras_csl
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=18:00:00
#SBATCH --output=logs/csl_extras_%j.out
#SBATCH --error=logs/csl_extras_%j.err

# With explicit block_size=16, Qwen3-4B + 4x 6.5k-token papers uses only ~11.8 GiB total VRAM,
# so this full zero-compromise suite fits cleanly on BOTH a 24 GB A5000 and a 48 GB A6000!
#   bash go2.sh --gres=gpu:a5000:1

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

OUT_ROOT="results/exp3_vllm_csl_v2"

echo "=== [1/3] Concurrent Multi-User vLLM Continuous Batching (C=4, 8 on Qwen3-4B, 5 seeds, 600 reqs) ==="
for WL in uniform predictable_sequences; do
  python3 -u -m src.exp3_concurrent_vllm \
    --backend vllm_server \
    --model Qwen/Qwen3-4B \
    --workload "$WL" \
    --concurrencies 4 8 \
    --n-requests 600 --warmup 150 \
    --max-paper-chars 26000 --max-new-tokens 48 \
    --sim-threshold 0.90 \
    --seeds 42 43 44 45 46 --resume \
    --output-dir "$OUT_ROOT/concurrent"
done

echo "=== [2/3] Second Real Long-Document Dataset: NarrativeQA (Qwen3-4B, vLLM APC, 5 seeds, 600 reqs) ==="
for WL in uniform predictable_sequences; do
  python3 -u -m src.exp3_qasper \
    --backend vllm \
    --dataset narrativeqa \
    --model Qwen/Qwen3-4B \
    --workload "$WL" \
    --n-requests 600 --warmup 150 \
    --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
    --max-paper-chars 26000 --max-new-tokens 48 \
    --prefer-longest --sim-threshold 0.90 \
    --auto-calibrate-pr --vllm-auto-kv-blocks \
    --vllm-max-model-len 8192 \
    --configs B E F G H I \
    --seeds 42 43 44 45 46 --resume \
    --output-dir "$OUT_ROOT/narrativeqa"
done

echo "=== [3/3] Adversarial Near-Miss & Similarity Threshold Sensitivity (tau = 0.82..0.96, 5 seeds, 400 reqs) ==="
python3 -u -m src.exp3_threshold_sensitivity \
  --backend vllm \
  --model Qwen/Qwen3-4B \
  --thresholds 0.82 0.86 0.90 0.92 0.94 0.96 \
  --n-requests 400 --warmup 100 \
  --max-paper-chars 26000 --max-new-tokens 48 \
  --seeds 42 43 44 45 46 --resume \
  --output-dir "$OUT_ROOT/threshold"


echo "=== [4/4] Short-Context P/R<=1 Calibration Ablation (Uncalibrated vs Live Calibrated, 5 seeds, 600 reqs) ==="
python3 -u -m src.exp3_qasper \
  --backend vllm \
  --model Qwen/Qwen3-4B \
  --workload predictable_sequences \
  --n-requests 600 --warmup 150 \
  --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
  --max-paper-chars 6000 --max-new-tokens 128 \
  --sim-threshold 0.90 \
  --vllm-auto-kv-blocks --vllm-max-model-len 4096 \
  --configs E F G H I \
  --seeds 42 43 44 45 46 --resume \
  --output-dir "$OUT_ROOT/calib_ablation_uncal"

python3 -u -m src.exp3_qasper \
  --backend vllm \
  --model Qwen/Qwen3-4B \
  --workload predictable_sequences \
  --n-requests 600 --warmup 150 \
  --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
  --max-paper-chars 6000 --max-new-tokens 128 \
  --sim-threshold 0.90 \
  --auto-calibrate-pr --vllm-auto-kv-blocks --vllm-max-model-len 4096 \
  --configs E F G H I \
  --seeds 42 43 44 45 46 --resume \
  --output-dir "$OUT_ROOT/calib_ablation_livecal"

echo "=== All 4 extra robustness suites completed cleanly: $OUT_ROOT ==="
