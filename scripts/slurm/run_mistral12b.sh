#!/usr/bin/env bash
# Submit Mistral-Nemo-Instruct-2407 (12B, Tekken tokenizer, full BF16 on single Blackwell RTX PRO 6000)
# Completes the full Mistral scaling ladder (7B -> 12B -> 24B) alongside Qwen3 (1.7B -> 4B -> 8B).
set -euo pipefail

echo ">>> Submitting Mistral-Nemo-12B NarrativeQA (60 trials, ~4-5h on 1x Blackwell)..."
sbatch scripts/slurm/csl_v4_mistral12b_narrqa.sbatch

echo ">>> Submitting Mistral-Nemo-12B Qasper (120 trials, ~8-9h on 1x Blackwell)..."
sbatch scripts/slurm/csl_v4_mistral12b_qasper.sbatch

echo ""
squeue -u "$USER" -o "%i %j %T %M %S %R"
