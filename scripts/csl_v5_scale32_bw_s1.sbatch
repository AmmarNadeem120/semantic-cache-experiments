#!/usr/bin/env bash
#SBATCH --job-name=v5_sc32_a
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=20:00:00
#SBATCH --output=logs/v5_sc32_a_%j.out
#SBATCH --error=logs/v5_sc32_a_%j.err

set -euo pipefail
mkdir -p logs "/usr/project/xtmp/$USER/hf_cache"
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
module load cuda/cuda-12.9 2>/dev/null || true
source "$HOME/.venvs/semcache/bin/activate"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="/tmp/flashinfer-$USER-${SLURM_JOB_ID:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export VLLM_ATTENTION_BACKEND=FLASH_ATTN
mkdir -p "results/exp3_vllm_csl_v5/scale32_bw_s1"
echo "=== Large-Scale D=32 Non-Stationary GPU Suite on Blackwell (s1, seeds=42 43 44 45 46) ==="
python3 -u -m src.exp3_qasper \
  --backend vllm --dataset narrativeqa --model Qwen/Qwen3-8B --workload shifting_zipf_bursty \
  --n-requests 1600 --warmup 300 --n-docs 32 --semantic-cap 64 --prefix-cap 8 \
  --window-size 1024 --sample-k 16 --max-new-tokens 48 --max-paper-chars 26000 \
  --prefer-longest --sim-threshold 0.90 --auto-calibrate-pr \
  --vllm-auto-kv-blocks --vllm-max-model-len 12288 --vllm-gpu-mem 0.88 \
  --configs E F J G I --seeds 42 43 44 45 46 --resume \
  --output-dir "results/exp3_vllm_csl_v5/scale32_bw_s1"
echo "=== v5_sc32_a completed cleanly ==="
