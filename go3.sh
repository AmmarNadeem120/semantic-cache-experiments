#!/usr/bin/env bash
# Standalone launcher for Item 2 (Short-context P/R<=1 calibration on vs off) without touching running jobs
set -euo pipefail
sbatch "$@" scripts/csl_run_calib.sbatch
squeue -u "$USER" -o "%i %j %T %M %R"
