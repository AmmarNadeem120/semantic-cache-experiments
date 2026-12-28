#!/usr/bin/env bash
#SBATCH --job-name=semcache_vllm_csl
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=logs/csl_vllm_%j.out
#SBATCH --error=logs/csl_vllm_%j.err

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

bash scripts/run_vllm_suite.sh results/exp3_vllm_csl_v2
