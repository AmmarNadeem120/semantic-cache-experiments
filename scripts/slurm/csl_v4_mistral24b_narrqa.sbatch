#!/usr/bin/env bash
#SBATCH --job-name=v4_m24_nqa
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output=logs/v4_m24_nqa_%j.out
#SBATCH --error=logs/v4_m24_nqa_%j.err

set -euo pipefail
MISTRAL_MODEL="mistralai/Mistral-Small-24B-Instruct-2501"
mkdir -p logs results/exp3_vllm_csl_v4/mistral24b_narrativeqa "/usr/project/xtmp/$USER/hf_cache"
echo "=== Cross-Family 24B Scale-Up (NarrativeQA): $MISTRAL_MODEL ==="
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
module load cuda/cuda-12.9 2>/dev/null || true
source "$HOME/.venvs/semcache/bin/activate"
# Keep 48 GB weights in /usr/project/xtmp scratch so 100 GB $HOME quota stays completely safe
export HF_HOME="/usr/project/xtmp/$USER/hf_cache"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/tmp/flashinfer-$USER"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for WL in uniform predictable_sequences; do
  python3 -u -m src.exp3_qasper \
    --backend vllm --dataset narrativeqa --model "$MISTRAL_MODEL" --workload "$WL" \
    --n-requests 600 --warmup 150 --n-docs 8 --semantic-cap 16 --prefix-cap 4 \
    --window-size 256 --max-new-tokens 48 --max-paper-chars 26000 \
    --prefer-longest --sim-threshold 0.90 --auto-calibrate-pr \
    --vllm-auto-kv-blocks --vllm-max-model-len 12288 --vllm-gpu-mem 0.90 \
    --configs B E F G H I --seeds 42 43 44 45 46 --resume \
    --output-dir results/exp3_vllm_csl_v4/mistral24b_narrativeqa
done
echo "=== v4_m24_nqa ($MISTRAL_MODEL) completed cleanly ==="
