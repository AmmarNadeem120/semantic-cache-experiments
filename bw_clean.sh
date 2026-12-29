#!/usr/bin/env bash
# Launch clean single-architecture Blackwell RTX PRO 6000 controls for Qwen3-1.7B and Qwen3-4B
# Matches Qwen3-8B (already completed on Blackwell) bit-for-bit without overwriting A6000/A5000 runs.
set -euo pipefail

echo ">>> Submitting Qwen3-1.7B on Blackwell RTX PRO 6000..."
sbatch scripts/csl_bw_1p7b.sbatch

echo ">>> Submitting Qwen3-4B on Blackwell RTX PRO 6000..."
sbatch scripts/csl_bw_4b.sbatch

echo ""
squeue -u "$USER" -o "%i %j %T %M %S %R"
