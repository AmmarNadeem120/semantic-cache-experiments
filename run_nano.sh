#!/usr/bin/env bash
# Install Mistral's official Mistral5-NemoChonk-Preview vLLM fork (precompiled wheel, zero CUDA compile!)
# into isolated /usr/project/xtmp/$USER/venv_nano, verify ModelConfig + tokenizer, and queue both Blackwell jobs!
set -euo pipefail

XTMP_ROOT="/usr/project/xtmp/$USER"
VENV_DIR="$XTMP_ROOT/venv_nano"
FORK_DIR="$XTMP_ROOT/Mistral5-NemoChonk-Preview"
export HF_HOME="$XTMP_ROOT/hf_cache"
export UV_CACHE_DIR="$XTMP_ROOT/uv_cache"
export UV_LINK_MODE=copy
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" logs

module load uv 2>/dev/null || true

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo ">>> [0a/2] Creating isolated Python 3.12 venv in $VENV_DIR..."
  uv venv --python 3.12 "$VENV_DIR"
fi

# Check if Mistral5-NemoChonk-Preview editable fork is already installed in venv_nano
if ! "$VENV_DIR/bin/python" -c "import vllm, os; import runai_model_streamer; assert 'Mistral5-NemoChonk-Preview' in os.path.abspath(vllm.__file__)" 2>/dev/null; then
  if [ ! -d "$FORK_DIR/.git" ]; then
    echo ">>> [0b/2] Cloning Mistral official Mistral5-NemoChonk-Preview vLLM fork into $FORK_DIR..."
    git clone --depth 1 https://github.com/mistral/Mistral5-NemoChonk-Preview.git "$FORK_DIR"
  fi
  echo ">>> [0c/2] Installing build helpers + precompiled Mistral5-NemoChonk-Preview vLLM into $VENV_DIR..."
  uv pip install --python "$VENV_DIR/bin/python" \
    'setuptools>=78.1.1,<81.0.0' 'setuptools-rust>=1.9.0,<1.14' setuptools-scm wheel packaging jinja2 \
    mistral-common runai-model-streamer sentence-transformers datasets numba scipy pandas nvidia-ml-py
  VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \
    uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation -e "$FORK_DIR"
else
  echo ">>> [0/2] Reusing installed Mistral5-NemoChonk-Preview in $VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

echo ">>> [1/2] Verifying Mistral5-NemoChonk-Preview ModelConfig + tokenizer for Mistral 5 Nano..."
python3 - <<'PY'
import vllm, mistral_common
print("  vllm:", getattr(vllm, "__version__", "unknown"), "from", vllm.__file__)
print("  mistral_common:", getattr(mistral_common, "__version__", "unknown"))

from vllm.config import ModelConfig
repo = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
mc = ModelConfig(
    model=repo,
    tokenizer=repo,
    tokenizer_mode="mistral",
    trust_remote_code=True,
    dtype="auto",
    config_format="mistral",
    max_model_len=8192,
)
print("  ModelConfig OK! archs=", getattr(mc.hf_config, "architectures", None))

tok = None
for mod_path in ("vllm.tokenizers", "vllm.transformers_utils.tokenizer"):
    try:
        mod = __import__(mod_path, fromlist=["get_tokenizer"])
        tok = mod.get_tokenizer(repo, tokenizer_mode="mistral", trust_remote_code=True)
        print(f"  Tokenizer OK via {mod_path}! sample_len=", len(tok.encode("[INST] Hello [/INST][THINK][/THINK]")))
        break
    except Exception:
        continue
if tok is None:
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    mtok = MistralTokenizer.from_hf_hub(repo)
    n = len(mtok.instruct_tokenizer.tokenizer.encode("[INST] Hello [/INST][THINK][/THINK]", bos=True, eos=False))
    print("  Tokenizer OK via mistral_common! sample_len=", n)
PY

echo ""
echo ">>> [2/2] Pre-flight PASSED! Submitting Mistral 5 Nano (Qasper + NarrativeQA) on 1x Blackwell..."
sbatch scripts/csl_v4_nano_narrqa.sbatch
sbatch scripts/csl_v4_nano_qasper.sbatch

echo ""
squeue -u "$USER" -o "%i %j %T %M %S %R"
