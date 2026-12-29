#!/usr/bin/env bash
# Launch the complete, audit-clean v3 Duke CSL GPU suite into results/exp3_vllm_csl_v3/
# - 3 Blackwell RTX PRO 6000 jobs: clean single-architecture Qwen3-1.7B / 4B / 8B scaling
# - 3 A5000 jobs (start immediately): NarrativeQA, fixed Concurrent C=4,8, fixed Threshold + Calibration
set -euo pipefail

echo ">>> [1/6] Qwen3-1.7B on Blackwell RTX PRO 6000..."
sbatch scripts/csl_v3_bw_1p7b.sbatch

echo ">>> [2/6] Qwen3-4B on Blackwell RTX PRO 6000..."
sbatch scripts/csl_v3_bw_4b.sbatch

echo ">>> [3/6] Qwen3-8B on Blackwell RTX PRO 6000..."
sbatch scripts/csl_v3_bw_8b.sbatch

echo ">>> [4/6] NarrativeQA (Qwen3-4B) on A5000..."
sbatch scripts/csl_v3_narrqa.sbatch

echo ">>> [5/6] Fixed Concurrent C=4,8 (vllm serve + Prometheus /metrics) on A5000..."
sbatch scripts/csl_v3_concurrent.sbatch

echo ">>> [6/6] Fixed Threshold Exp 3F + Short-Context Calibration Ablation on A5000..."
sbatch scripts/csl_v3_thresh_calib.sbatch

echo ""
squeue -u "$USER" -o "%i %j %T %M %S %R"
