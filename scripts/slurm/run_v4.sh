#!/usr/bin/env bash
# Final audit-clean v4 Duke CSL GPU suite (690 trials total) -> results/exp3_vllm_csl_v4/
# Fixes NVML energy polling (import os + UUID support), thread-safe concurrent embeddings,
# exact same-question concurrent P/R micro-probe, and adds true 14k-token Blackwell Qwen3-8B NarrativeQA!
set -euo pipefail

echo ">>> [1/7] Qwen3-1.7B on Blackwell RTX PRO 6000 (5.6k Qasper)..."
sbatch scripts/slurm/csl_v4_bw_1p7b.sbatch

echo ">>> [2/7] Qwen3-4B on Blackwell RTX PRO 6000 (5.6k Qasper)..."
sbatch scripts/slurm/csl_v4_bw_4b.sbatch

echo ">>> [3/7] Qwen3-8B on Blackwell RTX PRO 6000 (5.6k Qasper)..."
sbatch scripts/slurm/csl_v4_bw_8b.sbatch

echo ">>> [4/7] Qwen3-8B on Blackwell RTX PRO 6000 (14k-token long-context NarrativeQA)..."
sbatch scripts/slurm/csl_v4_bw_8b_14k.sbatch

echo ">>> [5/7] NarrativeQA (Qwen3-4B, 6.5k) on A5000..."
sbatch scripts/slurm/csl_v4_narrqa.sbatch

echo ">>> [6/7] Concurrent C=4,8 (vllm serve + Prometheus /metrics) on A5000..."
sbatch scripts/slurm/csl_v4_concurrent.sbatch

echo ">>> [7/7] Adversarial Threshold Exp 3F + Short-Context Calibration Ablation on A5000..."
sbatch scripts/slurm/csl_v4_thresh_calib.sbatch

echo ""
squeue -u "$USER" -o "%i %j %T %M %S %R"
