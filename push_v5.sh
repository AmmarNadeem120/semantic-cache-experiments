#!/usr/bin/env bash
# Phone-friendly v5 results + final healthcheck push to GitHub
set -euo pipefail
shopt -s nullglob
mkdir -p logs

echo "=== SQUEUE ==="
squeue -u "$USER" -o "%i %j %T %M %R" || true

{
  echo "=== TIMESTAMP ==="
  date
  echo "=== SQUEUE ==="
  squeue -u "$USER" -o "%i %j %T %M %R" || true
  echo "=== CSV PROGRESS ==="
  wc -l results/exp3_vllm_csl_v5/*/*.csv results/exp4_burstgpt_*/*.csv 2>/dev/null || echo "(no CSVs found)"
  echo "=== LAST 25 LINES OF EACH v5 LOG ==="
  tail -n 25 logs/v5_*.out logs/v5_*.err 2>/dev/null || echo "(no v5 logs found)"
} > logs/v5_healthcheck.txt

echo "=== CSV LINE COUNTS ==="
wc -l results/exp3_vllm_csl_v5/*/*.csv results/exp4_burstgpt_*/*.csv 2>/dev/null || true

FILES=(results/exp3_vllm_csl_v5/*/*.csv results/exp4_burstgpt_*/*.csv logs/v5_healthcheck.txt)
git add "${FILES[@]}"

if git diff --cached --quiet; then
  echo "No new v5 CSVs or log changes to push."
else
  git commit -m "Add completed v5 NeurIPS/ICLR Blackwell and BurstGPT results"
  git push origin main
  echo "Done! All v5 results pushed to GitHub."
fi
