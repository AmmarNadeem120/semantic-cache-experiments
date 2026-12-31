# Cluster & Environment Scripts

Run all Slurm launchers from the repository root on the Duke CS GPU cluster (`compsci-gpu`).

## One-Time Environment Setup

```bash
bash scripts/setup_csl_env.sh
```

## Paper-Reproducing GPU Suites (`scripts/slurm/`)

- `scripts/slurm/run_v4.sh` -- Audit-clean v4 single-architecture Blackwell Qwen3 scaling ladder (`1.7B`/`4B`/`8B`), `12.5k` NarrativeQA, and A5000 concurrent/adversarial/calibration suites (`results/exp3_vllm_csl_v4/`).
- `scripts/slurm/run_mistral.sh`, `run_mistral12b.sh`, `run_mistral24b.sh` -- Cross-family Mistral Blackwell ladder (`Mistral-7B-v0.3`, `Mistral-Nemo-12B`, `Mistral-Small-24B`; uses `scripts/check_mistral_csl.py` for pre-flight gating/SWA verification).
- `scripts/slurm/run_v5_neurips.sh` -- High-power flagship v5 Blackwell suite (12-seed `Mistral-Small-24B` `6.7k`/`12.5k`, 12-seed `Qwen3-8B` `12.5k`, 10-seed equal-footing concurrent `vllm serve`, 10-seed `D=32` shifting GPU workload, and 20-seed `BurstGPT` CPU job -> `results/exp3_vllm_csl_v5/` and `results/exp4_burstgpt_*/`).
