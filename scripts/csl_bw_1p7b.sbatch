#!/usr/bin/env bash
#SBATCH --job-name=sc_bw_1p7b
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=36G
#SBATCH --time=08:00:00
#SBATCH --output=logs/sc_bw_1p7b_%j.out
#SBATCH --error=logs/sc_bw_1p7b_%j.err

set -euo pipefail
mkdir -p logs results/exp3_vllm_csl_v2/qwen_qwen3-1.7b_blackwell
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
module load cuda/cuda-12.9 2>/dev/null || true
source "$HOME/.venvs/semcache/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/tmp/flashinfer-$USER"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for WL in uniform predictable_sequences changing_popularity; do
  python3 -u -m src.exp3_qasper \
    --backend vllm --model Qwen/Qwen3-1.7B --workload "$WL" \
    --n-requests 600 --warmup 150 --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
    --window-size 256 --max-new-tokens 48 --max-paper-chars 26000 \
    --prefer-longest --sim-threshold 0.90 --auto-calibrate-pr \
    --vllm-auto-kv-blocks --vllm-max-model-len 8192 \
    --configs A B D E F G H I --seeds 42 43 44 45 46 --resume \
    --output-dir results/exp3_vllm_csl_v2/qwen_qwen3-1.7b_blackwell
done
echo "=== Qwen3-1.7B Blackwell completed cleanly ==="
