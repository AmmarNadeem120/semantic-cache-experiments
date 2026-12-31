#!/usr/bin/env bash
# Submit Mistral-Small-24B-Instruct-2501 (full BF16 on single 96 GB Blackwell RTX PRO 6000)
# Stores 48 GB weights in /usr/project/xtmp/$USER/hf_cache to protect 100 GB $HOME quota.
set -euo pipefail

echo ">>> Submitting Mistral-Small-24B NarrativeQA (60 trials, ~7-9h on 1x Blackwell)..."
sbatch scripts/slurm/csl_v4_mistral24b_narrqa.sbatch

echo ">>> Submitting Mistral-Small-24B Qasper (120 trials, ~14-16h on 1x Blackwell)..."
sbatch scripts/slurm/csl_v4_mistral24b_qasper.sbatch

echo ""
squeue -u "$USER" -o "%i %j %T %M %S %R"
