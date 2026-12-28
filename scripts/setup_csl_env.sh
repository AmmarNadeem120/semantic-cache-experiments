#!/usr/bin/env bash
# Bootstrap self-contained Python 3.12 + vLLM environment on Duke CS Cluster (CSL) using uv.
set -euo pipefail

module load uv
VENV_DIR="${1:-$HOME/.venvs/semcache}"
export UV_CACHE_DIR="/tmp/uv-cache-$USER"

echo "=== Building Python 3.12 + vLLM venv at $VENV_DIR ==="
uv venv --python 3.12 --python-preference only-managed --seed "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv pip install vllm transformers sentence-transformers datasets numba pandas scipy matplotlib nvidia-ml-py pytest

echo "=== Running 9-test verification suite ==="
python3 -m pytest -v -p no:cacheprovider tests
echo "=== Environment ready! ==="
