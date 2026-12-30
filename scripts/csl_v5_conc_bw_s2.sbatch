#!/usr/bin/env bash
#SBATCH --job-name=v5_conc_b
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/v5_conc_b_%j.out
#SBATCH --error=logs/v5_conc_b_%j.err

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
mkdir -p "results/exp3_vllm_csl_v5/concurrent_bw_s2"
echo "=== Fair Equal-Footing Concurrent vLLM Serve on Blackwell (s2, seeds=47 48 49 50 51) ==="
for WL in predictable_sequences uniform; do
  python3 -u -m src.exp3_concurrent_vllm \
    --backend vllm_server --dataset narrativeqa --model Qwen/Qwen3-8B --workload "$WL" \
    --concurrencies 4 8 --n-requests 1000 --warmup 250 \
    --n-docs 8 --semantic-cap 16 --prefix-cap 4 --window-size 256 \
    --eval-interval 5 --vllm-max-model-len 12288 \
    --max-paper-chars 26000 --max-new-tokens 48 --sim-threshold 0.90 \
    --port 8042 --configs E F J G I_coordinated_sync I_coordinated_async \
    --seeds 47 48 49 50 51 --resume \
    --output-dir "results/exp3_vllm_csl_v5/concurrent_bw_s2"
done
echo "=== v5_conc_b completed cleanly ==="
