#!/usr/bin/env bash
# Pre-flight check + launch cross-family Mistral vLLM APC validation (Qasper + NarrativeQA)
# Matches Qwen3-8B protocol bit-for-bit without touching any Qwen3 directories.
# Usage:
#   bash run_mistral.sh                                              # auto-selects best ungated full-attention Mistral
#   MISTRAL_MODEL=mistralai/Mistral-7B-Instruct-v0.3 bash run_mistral.sh
#   GPU_GRES=gpu:a6000:1 bash run_mistral.sh                         # optional A6000 override for 7B/12B
set -euo pipefail
source "$HOME/.venvs/semcache/bin/activate"

echo ">>> [1/2] Running 5-second Mistral pre-flight check (gating, SWA, VRAM, vLLM)..."
CHECK_OUT="$(python3 -u scripts/check_mistral_csl.py)"
echo "$CHECK_OUT"

if [ -z "${MISTRAL_MODEL:-}" ]; then
  MISTRAL_MODEL="$(echo "$CHECK_OUT" | sed -n 's/^RECOMMENDED_MODEL=\([^ ]*\).*/\1/p' | head -n 1)"
fi
if [ -z "${MISTRAL_MODEL:-}" ]; then
  echo "ERROR: Could not select an ungated Mistral model. Set HF_TOKEN or MISTRAL_MODEL explicitly." >&2
  exit 1
fi

GPU_GRES="${GPU_GRES:-gpu:rtx_pro_6000:1}"
echo ""
echo ">>> [2/2] Submitting Mistral cross-family suite: model=$MISTRAL_MODEL | gres=$GPU_GRES"
sbatch --gres="$GPU_GRES" --export=ALL,MISTRAL_MODEL="$MISTRAL_MODEL" scripts/slurm/csl_v4_mistral_qasper.sbatch
sbatch --gres="$GPU_GRES" --export=ALL,MISTRAL_MODEL="$MISTRAL_MODEL" scripts/slurm/csl_v4_mistral_narrqa.sbatch

echo ""
squeue -u "$USER" -o "%i %j %T %M %S %R"
