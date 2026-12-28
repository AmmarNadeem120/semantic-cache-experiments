#!/usr/bin/env bash
# Fan out ALL remaining zero-compromise GPU experiments in parallel across Duke CSL GPUs
# Zero overlap with running jobs 14411519 (Qwen3-1.7B) and 14411520 (Concurrent C=4,8)!
set -euo pipefail

echo ">>> 1. Resuming last 10 trials of Calibration Ablation (A5000)..."
sbatch scripts/csl_run_calib.sbatch

echo ">>> 2. Launching Qwen3-4B full 3-workload suite in parallel (A5000)..."
sbatch scripts/csl_par_4b.sbatch

echo ">>> 3. Launching Qwen3-8B full 3-workload suite in parallel (A6000)..."
sbatch scripts/csl_par_8b.sbatch

echo ">>> 4. Launching NarrativeQA second dataset in parallel (A5000)..."
sbatch scripts/csl_par_narrqa.sbatch

echo ">>> 5. Launching Adversarial Threshold Sensitivity in parallel (A5000)..."
sbatch scripts/csl_par_thresh.sbatch

if squeue -j 14411520 -h 2>/dev/null | grep -q 14411520; then
  echo ">>> 6. Auto-chaining Concurrent finisher after 14411520..."
  sbatch --dependency=afterany:14411520 scripts/csl_par_conc_fin.sbatch
else
  echo ">>> 6. Submitting Concurrent finisher immediately..."
  sbatch scripts/csl_par_conc_fin.sbatch
fi

echo ""
squeue -u "$USER" -o "%i %j %T %M %R"
