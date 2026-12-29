#!/usr/bin/env bash
#SBATCH --job-name=v3_thrcal
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=36G
#SBATCH --time=10:00:00
#SBATCH --output=logs/v3_thrcal_%j.out
#SBATCH --error=logs/v3_thrcal_%j.err

set -euo pipefail
mkdir -p logs results/exp3_vllm_csl_v3/threshold results/exp3_vllm_csl_v3/calib_uncal results/exp3_vllm_csl_v3/calib_livecal
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
module load cuda/cuda-12.9 2>/dev/null || true
source "$HOME/.venvs/semcache/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/tmp/flashinfer-$USER"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo ">>> [1/3] Exp 3F Adversarial Threshold Sensitivity (non-repeating perturbations)..."
python3 -u -m src.exp3_threshold_sensitivity \
  --backend vllm --model Qwen/Qwen3-4B \
  --thresholds 0.82 0.86 0.90 0.92 0.94 0.96 \
  --n-requests 400 --warmup 100 --max-paper-chars 26000 --max-new-tokens 48 \
  --seeds 42 43 44 45 46 --resume \
  --output-dir results/exp3_vllm_csl_v3/threshold

echo ">>> [2/3] Short-Context Calibration Ablation (Uncalibrated fixed P)..."
python3 -u -m src.exp3_qasper \
  --backend vllm --model Qwen/Qwen3-4B --workload predictable_sequences \
  --n-requests 600 --warmup 150 --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
  --window-size 256 --max-new-tokens 128 --max-paper-chars 6000 \
  --prefer-longest --sim-threshold 0.90 \
  --vllm-auto-kv-blocks --vllm-max-model-len 4096 \
  --configs E F G H I --seeds 42 43 44 45 46 --resume \
  --output-dir results/exp3_vllm_csl_v3/calib_uncal

echo ">>> [3/3] Short-Context Calibration Ablation (Fixed End-to-End Physics Auto-Calibration)..."
python3 -u -m src.exp3_qasper \
  --backend vllm --model Qwen/Qwen3-4B --workload predictable_sequences \
  --n-requests 600 --warmup 150 --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
  --window-size 256 --max-new-tokens 128 --max-paper-chars 6000 \
  --prefer-longest --sim-threshold 0.90 --auto-calibrate-pr \
  --vllm-auto-kv-blocks --vllm-max-model-len 4096 \
  --configs E F G H I --seeds 42 43 44 45 46 --resume \
  --output-dir results/exp3_vllm_csl_v3/calib_livecal

echo "=== v3_thrcal completed cleanly ==="
