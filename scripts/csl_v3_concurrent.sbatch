#!/usr/bin/env bash
#SBATCH --job-name=v3_conc
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=36G
#SBATCH --time=12:00:00
#SBATCH --output=logs/v3_conc_%j.out
#SBATCH --error=logs/v3_conc_%j.err

set -euo pipefail
mkdir -p logs results/exp3_vllm_csl_v3/concurrent
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
module load cuda/cuda-12.9 2>/dev/null || true
source "$HOME/.venvs/semcache/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/tmp/flashinfer-$USER"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for WL in uniform predictable_sequences; do
  python3 -u -m src.exp3_concurrent_vllm \
    --backend vllm_server --model Qwen/Qwen3-4B --workload "$WL" \
    --concurrencies 4 8 --n-requests 600 --warmup 150 \
    --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
    --max-paper-chars 26000 --max-new-tokens 48 --sim-threshold 0.90 \
    --port 8027 --seeds 42 43 44 45 46 --resume \
    --output-dir results/exp3_vllm_csl_v3/concurrent
done
echo "=== v3_conc completed cleanly ==="
