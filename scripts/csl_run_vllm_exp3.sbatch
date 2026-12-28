#!/usr/bin/env bash
#SBATCH --job-name=semcache_vllm_csl
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=logs/csl_vllm_%j.out
#SBATCH --error=logs/csl_vllm_%j.err

# If no A6000 is free, submit with:
#   sbatch --gres=gpu:a5000:1 scripts/csl_run_vllm_exp3.sbatch

set -euo pipefail
mkdir -p logs

# Load modern CUDA 12.9 toolkit (avoids legacy /auto/pkg/local/bin/nvcc errors)
module load cuda/cuda-12.9 2>/dev/null || true

source "$HOME/.venvs/semcache/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

# Use precompiled FlashAttention-2 + native vLLM/PyTorch sampler (skips FlashInfer nvcc/ninja JIT entirely)
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/tmp/flashinfer-$USER"

bash scripts/run_vllm_suite.sh results/exp3_vllm_csl
