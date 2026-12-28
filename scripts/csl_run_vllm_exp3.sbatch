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
# (A5000 24GB comfortably runs Qwen3-1.7B, Qwen3-4B, and Qwen3-8B in BF16/FP16 with --vllm-auto-kv-blocks!)

set -euo pipefail
mkdir -p logs

source "$HOME/.venvs/semcache/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

bash scripts/run_vllm_suite.sh results/exp3_vllm_csl
