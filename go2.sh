#!/usr/bin/env bash
# One-command launcher for the 3 extra systems robustness suites on Duke CSL
set -euo pipefail
sbatch "$@" scripts/csl_run_extras.sbatch
squeue -u "$USER" -o "%i %T %M %R"
