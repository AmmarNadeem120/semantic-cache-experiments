#!/usr/bin/env bash
# Cancel any old pre-fix jobs and submit BOTH zero-compromise v2 GPU suites cleanly!
set -euo pipefail
scancel -u "$USER" || true
sleep 1
echo ">>> Submitting Job 1 (Main Multi-Model Qwen3-1.7B/4B/8B on A6000 48GB)..."
sbatch scripts/csl_run_vllm_exp3.sbatch
echo ">>> Submitting Job 2 (Extras: Concurrent C=4/8 + NarrativeQA + Adversarial Thresholds on A5000 24GB)..."
sbatch --gres=gpu:a5000:1 scripts/csl_run_extras.sbatch
squeue -u "$USER" -o "%i %j %T %M %R"
