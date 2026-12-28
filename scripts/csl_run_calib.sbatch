#!/usr/bin/env bash
#SBATCH --job-name=semcache_calib_csl
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/csl_calib_%j.out
#SBATCH --error=logs/csl_calib_%j.err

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

echo "=== [1/2] Short-Context P/R<=1 Uncalibrated Control (assumed P/R=4, 5 seeds, 600 reqs) ==="
python3 -u -m src.exp3_qasper \
  --backend vllm \
  --model Qwen/Qwen3-4B \
  --workload predictable_sequences \
  --n-requests 600 --warmup 150 \
  --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
  --max-paper-chars 6000 --max-new-tokens 128 \
  --sim-threshold 0.90 \
  --vllm-auto-kv-blocks --vllm-max-model-len 4096 \
  --configs E F G H I --resume \
  --seeds 42 43 44 45 46 \
  --output-dir "$OUT_ROOT/calib_ablation_uncal"

echo "=== [2/2] Short-Context P/R<=1 Live Hardware-Calibrated Control (--auto-calibrate-pr, 5 seeds, 600 reqs) ==="
python3 -u -m src.exp3_qasper \
  --backend vllm \
  --model Qwen/Qwen3-4B \
  --workload predictable_sequences \
  --n-requests 600 --warmup 150 \
  --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
  --max-paper-chars 6000 --max-new-tokens 128 \
  --sim-threshold 0.90 \
  --auto-calibrate-pr --vllm-auto-kv-blocks --vllm-max-model-len 4096 \
  --configs E F G H I --resume \
  --seeds 42 43 44 45 46 \
  --output-dir "$OUT_ROOT/calib_ablation_livecal"

echo "=== Calibration ablation completed cleanly: $OUT_ROOT ==="
