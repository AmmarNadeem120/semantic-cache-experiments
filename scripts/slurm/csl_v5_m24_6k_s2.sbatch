#!/usr/bin/env bash
#SBATCH --job-name=v5_m24_6b
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/v5_m24_6b_%j.out
#SBATCH --error=logs/v5_m24_6b_%j.err

set -euo pipefail
mkdir -p logs "/usr/project/xtmp/$USER/hf_cache"
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
module load cuda/cuda-12.9 2>/dev/null || true
source "$HOME/.venvs/semcache/bin/activate"
export HF_HOME="/usr/project/xtmp/$USER/hf_cache"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/tmp/flashinfer-$USER-${SLURM_JOB_ID:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MISTRAL_MODEL="mistralai/Mistral-Small-24B-Instruct-2501"
mkdir -p "results/exp3_vllm_csl_v5/mistral24b_6k_s2"
echo "=== High-Power v5 Mistral-Small-24B 6.7k NarrativeQA (s2, seeds=48 49 50 51 52 53) ==="
for WL in predictable_sequences uniform; do
  python3 -u -m src.exp3_qasper \
    --backend vllm --dataset narrativeqa --model "$MISTRAL_MODEL" --workload "$WL" \
    --n-requests 1000 --warmup 250 --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
    --window-size 256 --max-new-tokens 48 --max-paper-chars 26000 \
    --prefer-longest --sim-threshold 0.90 --auto-calibrate-pr \
    --vllm-auto-kv-blocks --vllm-max-model-len 12288 --vllm-gpu-mem 0.90 \
    --configs E F J G H I --seeds 48 49 50 51 52 53 --resume \
    --output-dir "results/exp3_vllm_csl_v5/mistral24b_6k_s2"
done
echo "=== v5_m24_6b completed cleanly ==="
