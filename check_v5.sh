#!/usr/bin/env bash
# Phone-friendly v5 Slurm healthcheck snapshot + push to GitHub
set -euo pipefail
mkdir -p logs

{
  echo "=== TIMESTAMP ==="
  date
  echo "=== SQUEUE ==="
  squeue -u "$USER" -o "%i %j %T %M %R"
  echo "=== CSV PROGRESS ==="
  wc -l results/exp3_vllm_csl_v5/*/*.csv results/exp4_burstgpt_*/*.csv 2>/dev/null || echo "(no CSVs yet)"
  echo "=== LAST 25 LINES OF EACH v5 LOG ==="
  tail -n 25 logs/v5_*.out logs/v5_*.err 2>/dev/null || echo "(no v5 logs yet)"
} > logs/v5_healthcheck.txt

git add logs/v5_healthcheck.txt
if git diff --cached --quiet; then
  echo "No log changes since last check."
else
  git commit -m "Snapshot v5 Slurm healthcheck logs"
  git push origin main
fi
echo "Done! Healthcheck pushed."
