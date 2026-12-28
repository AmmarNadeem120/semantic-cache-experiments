#!/usr/bin/env bash
#SBATCH --job-name=semcache_vllm_exp3
#SBATCH --partition=gpu-common
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/dcc_vllm_%j.out
#SBATCH --error=logs/dcc_vllm_%j.err

set -euo pipefail
mkdir -p logs

# Activate your project venv or conda environment containing vllm, sentence-transformers, pynvml, numba
# module load Python/3.11 CUDA/12.4
# source ~/.venvs/semcache/bin/activate

bash scripts/run_vllm_suite.sh results/exp3_vllm_dcc
