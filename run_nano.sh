#!/usr/bin/env bash
# Download Mistral 5 Nano locally to /usr/project/xtmp/$USER/models/NemoChonk-Nano-95B-A7B-Preview
# (required by Mistral's preview fp8_scales.py safetensors scanner), verify local scan + tokenizer, and queue both Blackwell jobs!
set -euo pipefail

XTMP_ROOT="/usr/project/xtmp/$USER"
VENV_DIR="$XTMP_ROOT/venv_nano"
FORK_DIR="$XTMP_ROOT/Mistral5-NemoChonk-Preview"
LOCAL_MODEL="$XTMP_ROOT/models/NemoChonk-Nano-95B-A7B-Preview"
export HF_HOME="$XTMP_ROOT/hf_cache"
export UV_CACHE_DIR="$XTMP_ROOT/uv_cache"
export UV_LINK_MODE=copy
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$XTMP_ROOT/models" logs

module load uv 2>/dev/null || true

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo ">>> [0a/3] Creating isolated Python 3.12 venv in $VENV_DIR..."
  uv venv --python 3.12 "$VENV_DIR"
fi

if ! "$VENV_DIR/bin/python" -c "import vllm, os, runai_model_streamer; assert 'Mistral5-NemoChonk-Preview' in os.path.abspath(vllm.__file__)" 2>/dev/null; then
  if [ ! -d "$FORK_DIR/.git" ]; then
    echo ">>> [0b/3] Cloning Mistral official Mistral5-NemoChonk-Preview vLLM fork into $FORK_DIR..."
    git clone --depth 1 https://github.com/mistral/Mistral5-NemoChonk-Preview.git "$FORK_DIR"
  fi
  echo ">>> [0c/3] Installing precompiled Mistral5-NemoChonk-Preview vLLM + deps into $VENV_DIR..."
  uv pip install --python "$VENV_DIR/bin/python" \
    'setuptools>=78.1.1,<81.0.0' 'setuptools-rust>=1.9.0,<1.14' setuptools-scm wheel packaging jinja2 \
    mistral-common runai-model-streamer sentence-transformers datasets numba scipy pandas nvidia-ml-py
  VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \
    uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation -e "$FORK_DIR"
else
  echo ">>> [0/3] Reusing installed Mistral5-NemoChonk-Preview in $VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

echo ">>> [1/3] Ensuring local snapshot of Mistral 5 Nano (~56 GB) in $LOCAL_MODEL (resumable)..."
python3 - "$LOCAL_MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
local_dir = sys.argv[1]
path = snapshot_download(
    repo_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
    local_dir=local_dir,
)
print("  Local snapshot ready:", path)
PY

echo ">>> [2/3] Verifying fp8_scales safetensors scan + tokenizer on local snapshot..."
python3 - "$LOCAL_MODEL" <<'PY'
import sys
local_dir = sys.argv[1]
from vllm.models.mistral.mistral_large5.nvidia.fp8_scales import _read_tensor_names
names = _read_tensor_names(local_dir)
print("  fp8_scales _read_tensor_names OK! tensors=", len(names))
from vllm.tokenizers import get_tokenizer
tok = get_tokenizer(local_dir, tokenizer_mode="mistral", trust_remote_code=True)
print("  Tokenizer OK! sample_len=", len(tok.encode("[INST] Hello [/INST][THINK][/THINK]")))
PY

echo ""
echo ">>> [3/3] Pre-flight PASSED! Submitting Mistral 5 Nano (Qasper + NarrativeQA) on 1x Blackwell..."
sbatch scripts/csl_v4_nano_narrqa.sbatch
sbatch scripts/csl_v4_nano_qasper.sbatch

echo ""
squeue -u "$USER" -o "%i %j %T %M %S %R"
