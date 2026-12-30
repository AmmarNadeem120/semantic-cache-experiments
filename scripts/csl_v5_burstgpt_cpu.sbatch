#!/usr/bin/env bash
#SBATCH --job-name=v5_bgpt_cpu
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/v5_bgpt_cpu_%j.out
#SBATCH --error=logs/v5_bgpt_cpu_%j.err

set -euo pipefail
mkdir -p logs data results/exp4_burstgpt_d64 results/exp4_burstgpt_d128
source "$HOME/.venvs/semcache/bin/activate"

CSV_PATH="data/BurstGPT_without_fails_1.csv"
if [ ! -f "$CSV_PATH" ]; then
  echo ">>> Downloading real public BurstGPT trace..."
  curl -L --fail -o "$CSV_PATH" \
    "https://raw.githubusercontent.com/HPMLL/BurstGPT/main/data/BurstGPT_without_fails_1.csv" || true
fi

TRACE_ARG=""
if [ -s "$CSV_PATH" ]; then
  echo ">>> Using real BurstGPT trace: $(wc -l < "$CSV_PATH") lines"
  TRACE_ARG="--trace-csv $CSV_PATH"
else
  echo ">>> BurstGPT download unavailable; using calibrated fallback"
fi

echo ">>> [1/2] D=64, B=128, C_p=12, W=2048, sample_k=16 (20 seeds x 20k reqs)..."
python3 -u -m src.exp4_production_trace $TRACE_ARG \
  --n-requests 20000 --warmup 3000 --n-docs 64 --semantic-cap 128 --prefix-cap 12 \
  --window-size 2048 --sample-k 16 --base-pr 6.0 \
  --seeds 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 \
  --output-dir results/exp4_burstgpt_d64

echo ">>> [2/2] D=128, B=256, C_p=24, W=4096, sample_k=16 (20 seeds x 25k reqs)..."
python3 -u -m src.exp4_production_trace $TRACE_ARG \
  --n-requests 25000 --warmup 4000 --n-docs 128 --semantic-cap 256 --prefix-cap 24 \
  --window-size 4096 --sample-k 16 --base-pr 8.0 \
  --seeds 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 \
  --output-dir results/exp4_burstgpt_d128

echo "=== v5_bgpt_cpu completed cleanly ==="
