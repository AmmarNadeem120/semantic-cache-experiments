#!/usr/bin/env bash
# NeurIPS / ICLR / MLSys v5 Blackwell Suite (12 parallel Blackwell GPUs + 1 BurstGPT CPU job)
# Every job has 2.4x-4.5x wall-time safety margin inside Duke CSL's 24h limit + full --resume support.
# All outputs go to strictly disjoint directories under results/exp3_vllm_csl_v5/ and results/exp4_burstgpt_*/
set -euo pipefail

echo ">>> [1-4/13] Flagship Mistral-Small-24B 12.5k NarrativeQA (12 seeds across 4 Blackwells, ~8h each)..."
sbatch scripts/slurm/csl_v5_m24_14k_s1.sbatch
sbatch scripts/slurm/csl_v5_m24_14k_s2.sbatch
sbatch scripts/slurm/csl_v5_m24_14k_s3.sbatch
sbatch scripts/slurm/csl_v5_m24_14k_s4.sbatch

echo ">>> [5-6/13] Dual-Family Qwen3-8B 12.5k NarrativeQA (12 seeds across 2 Blackwells, ~7.5h each)..."
sbatch scripts/slurm/csl_v5_q8b_14k_s1.sbatch
sbatch scripts/slurm/csl_v5_q8b_14k_s2.sbatch

echo ">>> [7-8/13] High-Power Mistral-Small-24B 6.7k NarrativeQA (12 seeds, damped calibrator, 2 Blackwells, ~10h each)..."
sbatch scripts/slurm/csl_v5_m24_6k_s1.sbatch
sbatch scripts/slurm/csl_v5_m24_6k_s2.sbatch

echo ">>> [9-10/13] Fair Equal-Footing Concurrent vLLM Serve on Blackwell (Qwen3-8B, C=4,8, 10 seeds, 2 Blackwells, ~7.5h each)..."
sbatch scripts/slurm/csl_v5_conc_bw_s1.sbatch
sbatch scripts/slurm/csl_v5_conc_bw_s2.sbatch

echo ">>> [11-12/13] Large-Scale D=32 Non-Stationary GPU Suite (B=64, C_p=8, sample_k=16, 10 seeds, 2 Blackwells, ~4.5h each)..."
sbatch scripts/slurm/csl_v5_scale32_bw_s1.sbatch
sbatch scripts/slurm/csl_v5_scale32_bw_s2.sbatch

echo ">>> [13/13] Real Public BurstGPT Production-Trace Benchmark (D=64 & D=128, 20 seeds, ~30m)..."
sbatch scripts/slurm/csl_v5_burstgpt_cpu.sbatch

echo ""
squeue -u "$USER" -o "%i %j %T %M %S %R"
