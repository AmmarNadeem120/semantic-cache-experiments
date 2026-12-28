#!/usr/bin/env bash
#SBATCH --job-name=sc_thresh
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=36G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sc_thresh_%j.out
#SBATCH --error=logs/sc_thresh_%j.err

set -euo pipefail
mkdir -p logs results/exp3_vllm_csl_v2/threshold_par
module load cuda/cuda-12.9 2>/dev/null || true
source "$HOME/.venvs/semcache/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/tmp/flashinfer-$USER"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 -u -m src.exp3_threshold_sensitivity \
  --backend vllm --model Qwen/Qwen3-4B \
  --thresholds 0.82 0.86 0.90 0.92 0.94 0.96 \
  --n-requests 400 --warmup 100 --max-paper-chars 26000 --max-new-tokens 48 \
  --seeds 42 43 44 45 46 --resume \
  --output-dir results/exp3_vllm_csl_v2/threshold_par
echo "=== Adversarial Threshold Sensitivity completed cleanly ==="
