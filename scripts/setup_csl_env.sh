#!/usr/bin/env bash
# Bootstrap Python venv for Experiment 3D (vLLM + Qwen3 + Qasper + NVML) on Duke CS Cluster (CSL)
# Recommended: run inside a short CPU compute job so pip avoids the 4 GB login-node RAM cap:
#   srun -p compsci --mem=16G --cpus-per-task=4 --time=00:30:00 bash scripts/setup_csl_env.sh
set -euo pipefail

VENV_DIR="${1:-$HOME/.venvs/semcache}"
echo "Creating virtual environment at $VENV_DIR..."
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel
pip install --no-cache-dir vllm transformers sentence-transformers datasets numba pandas scipy matplotlib nvidia-ml-py pytest
echo "Done! Verify with: source $VENV_DIR/bin/activate && python3 -m pytest -v tests"
