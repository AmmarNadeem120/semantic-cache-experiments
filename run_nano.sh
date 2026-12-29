#!/usr/bin/env bash
# Pre-flight check + queue Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on 1x Blackwell RTX PRO 6000
# Verifies vLLM mistral config_format + mistral_common tokenizer support BEFORE submitting!
set -euo pipefail
source "$HOME/.venvs/semcache/bin/activate"
export HF_HOME="/usr/project/xtmp/$USER/hf_cache"
mkdir -p "$HF_HOME"

echo ">>> [1/2] Verifying vLLM mistral config_format + tokenizer support for Mistral 5 Nano..."
python3 - <<'PY'
import sys
try:
    import mistral_common
    print("  mistral_common:", getattr(mistral_common, "__version__", "installed"))
except Exception as exc:
    print("  ERROR: mistral_common missing:", exc, file=sys.stderr)
    sys.exit(2)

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
