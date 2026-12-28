#!/usr/bin/env bash
# One-command Duke CS Cluster (CSL) setup + RTX A6000 vLLM launch
set -euo pipefail

if [ ! -x "$HOME/.venvs/semcache/bin/python" ]; then
  echo ">>> Step 1/2: Building Python 3.12 + vLLM venv on a compsci CPU node..."
  srun -p compsci --mem=16G --cpus-per-task=4 --time=00:25:00 bash scripts/setup_csl_env.sh
fi

echo ">>> Step 2/2: Submitting Experiment 3D (vLLM Qwen3-1.7B/4B/8B) to compsci-gpu..."
sbatch scripts/csl_run_vllm_exp3.sbatch
squeue -u "$USER"
