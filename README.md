# Beyond Hit Rate: Coordinating Semantic Response Caching and Prefix Reuse for Compute-Efficient LLM Serving

Code, formal verification, simulation benchmarks, and dual-family production **vLLM** GPU validation (**1,850+ real GPU trials** across **Qwen3 1.7B--8B** and **Mistral 7B--24B** on NVIDIA RTX PRO 6000 Blackwell & RTX A5000) for **ShadowCache (Coordinated Counterfactual Caching)**.

> **Core Thesis:** Optimizing an upstream semantic response cache solely for hit rate is misaligned with compute-efficient LLM serving whenever a bounded downstream KV prefix cache is present. Because upstream hits filter and reshape the miss stream hitting the GPU, deliberately trading semantic hit rate to concentrate slots onto fewer documents can strictly reduce downstream KV thrashing, uncached prefill tokens, tail latency, and real GPU electricity---with **zero modifications to stock `vLLM`**.

![Architecture Overview](paper/images/architecture_diagram.png)

See **[FAQ.md](FAQ.md)** for plain-English answers on workload fit, short-prompt/reasoning fallback, accuracy guarantees, and production scaling (100B--1T models and multi-replica deployments).

## Headline Results

### 1. Theory & Phenomenon Verification
- **Hit-Rate Paradox (Proposition 1):** Exact 13-request construction proving a cache with **15.4%** semantic hit rate incurs strictly lower total compute than one with **23.1%** hit rate whenever cold-prefix cost $P > R$.
- **Identical Hit Rate, 35.7% Less Prefill Work (Exp 1, 100 trials):** At identical **40.1%** semantic hit rate, concentrating semantic entries onto fewer documents cuts downstream GPU prefix misses by **-35.69%** (`766.1` vs `1,191.2`).
- **Schur-Concavity under Che's LRU Model (Proposition 2):** Formal proof via the Schur--Ostrowski criterion that majorizing document miss probabilities monotonically reduces downstream LRU misses; validated within **1.71% mean absolute relative error** across 24 Monte Carlo regimes.

### 2. Flagship Dual-Family Production `vLLM` GPU Results (NVIDIA Blackwell RTX PRO 6000, Live 20 Hz NVML Joules)
All primary scaling models run on identical single **RTX PRO 6000 Blackwell (96 GB, 300 W)** GPUs with strict answer-capacity enforcement (zero shadow-cache resurrection), CPU-pinned `all-MiniLM-L6-v2` embeddings ($\tau=0.90$), and `0.00%` Qasper false hits. Real silicon Joules fit $E = P\cdot M_{\mathrm{prefix}} + R\cdot M_{\mathrm{llm}}$ with **$R^2 = 0.997\text{--}0.999$**.

| Suite (Blackwell, `predictable_sequences`) | True $P/R$ | Energy vs. LFU | Time vs. LFU | Prefill Toks vs. LFU | P95 vs. LFU | Energy vs. Static Conc. | Energy vs. Doc-LFU | Energy vs. Direct-Only | Seeds |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Mistral-Small-24B` NarrQA 12.5k** | **11.0x** | **-16.86%** ($p=1.4\times 10^{-7}$) | **-17.64%** | **-25.48%** | **-8.10%** | **-11.52%** ($p=1.1\times 10^{-5}$) | **-19.66%** ($p=4.0\times 10^{-10}$) | **-7.16%** ($p=5.6\times 10^{-4}$) | 12/12 |
| **`Mistral-Small-24B` NarrQA 6.7k** | **5.8x** | **-8.83%** ($p=8.0\times 10^{-4}$) | **-8.99%** | **-21.72%** | **-2.56%** | -2.47% | **-12.19%** ($p=1.4\times 10^{-5}$) | -3.51% | 10/12 |
| **`Qwen3-8B` NarrQA 12.5k** | **5.1x** | **-9.37%** ($p=1.2\times 10^{-5}$) | **-10.60%** | **-22.44%** | **-4.26%** | **-3.45%** ($p=0.021$) | **-12.15%** ($p=7.8\times 10^{-8}$) | **-5.55%** ($p=0.0017$) | 12/12 |
| **Concurrent `vllm serve` $C=4$ (`Qwen3-8B`)** | 5.3x | **-9.53%** ($p=2.8\times 10^{-4}$) | **-9.54%** | **-17.29%** | **-25.67%** ($p=1.2\times 10^{-9}$) | **-5.57%** ($p=0.0056$) | **-12.22%** ($p=2.5\times 10^{-5}$) | **-6.10%** ($p=0.011$) | 10/10 |
| **Concurrent `vllm serve` $C=8$ (`Qwen3-8B`)** | 5.3x | **-7.86%** ($p=0.0051$) | **-7.85%** | **-11.93%** | **-24.12%** ($p=1.2\times 10^{-5}$) | -3.93% | **-9.67%** ($p=0.0022$) | -4.29% (**-12.8% P95**) | 9/10 |

- **Hit-Rate Paradox on Real Silicon:** On `Mistral-Small-24B` 12.5k (`F1 = 0.67`), ShadowCache achieves **-16.86% real GPU energy** and **-17.64% wall-clock time** while deliberately operating at an **18.3 pp lower semantic hit rate** (`34.0%` vs `52.3%`).
- **Automatic Short-Context Boundary Protection:** On `1.2k`-token prompts where $P/R < 1$, our damped end-to-end physics calibrator detects `cal_PR = 0.38`, restores hit rate, and cuts ShadowCache energy by **-21.4%** (beating LFU and Static Concentration).
- **Zero-Compromise Reliability:** Adversarial near-miss sweep (`Exp 3F`) achieves **0.00% false semantic hits** across $\tau \in [0.90, 0.94]$ with preserved answer F1.

![Dual-Family Blackwell Scaling](paper/images/exp3d_vllm_multimodel.png)

![Flagship High-P/R Energy & Equal-Footing Concurrent Batching](paper/images/exp3e_narrativeqa_and_concurrent.png)

### 3. Simulation & Large-Scale Non-Stationary Benchmarks
- **Matched-Window 30-Seed Benchmark ($W=1024, P/R=4$):** ShadowCache beats LFU by **-19.10%** on `uniform` (`30/30`, $p=6.3\times 10^{-29}$) and **-12.88%** on `predictable_sequences` (`30/30`), beats CoverCache by **4.1%--25.6%** on 5/5 workloads, and beats Direct-Only by **-6.09%** / **-4.99%** ($p \le 3.6\times 10^{-7}$). At $P/R=16$, ShadowCache ranks **#1 on every swept workload** (up to **-27.3%** vs. LFU).
- **Asymmetric Memory Budgets (2,400 Trials, 30 Seeds):** ShadowCache beats LFU on **30/30 seeds across 15/16 budgets** (`28/30` on the 16th; all $p < 10^{-4}$).
- **Real Public `BurstGPT` v2.0 Non-Stationary Traces ($D=64\text{--}128$, $B=128\text{--}256$, $k=16$ Sampled Replay, 20 Seeds):** Replaying real production `BurstGPT_without_fails_1.csv` prompt/response streams with our $O(W\log B + kW)$ splinter-aware sampled Numba kernel, ShadowCache ranks **#1 overall at $D=64$** (beating Direct-Only, CoverCache `-5.22%`, Document-LFU `-3.62%`, Static Concentration `-2.16%`, and LFU `-1.32%`), and at $D=128$ significantly beats LFU (`-1.48%`, $p=0.027$), CoverCache (`-4.21%`, `20/20`), Static Concentration (`-3.09%`, `18/20`), and Document-LFU (`-5.59%`, `20/20`, $p=9.3\times 10^{-7}$).

## Quick Start & Reproducibility

```powershell
# Run full automated verification suite (23/23 tests)
py -3 -X utf8 -m pytest -v -p no:cacheprovider tests

# CPU Theory, Phenomenon, Matched-Window, Memory Sweep, and Large-Scale Non-Stationary Traces
py -3 -X utf8 -m src.exp1
py -3 -X utf8 -m src.phase2_theory
py -3 -X utf8 -m src.phase3_5_extended
py -3 -X utf8 -m src.phase5_memory_sweep
py -3 -X utf8 -m src.exp4_production_trace

# Analyze v5 GPU results and regenerate all publication figures
py -3 -X utf8 -m src.exp3_v5_analyze
py -3 -X utf8 -m src.exp3_vllm_plots
```

## Repository Layout

- `paper/` -- Compiled manuscript (`paper/main.tex`, `paper/main.pdf`, `paper/refs.bib`), single-source publication figures in `paper/images/`, and venue-ready packages in `paper/submissions/{neurips,iclr,mlsys}/`.
- `src/` -- Core simulator, Numba kernels (`models.py`), 12 policies (`policies.py`), CPU benchmarks (`exp1.py`, `exp2.py`, `phase2_theory.py`, `phase3_5_extended.py`, `phase5_memory_sweep.py`, `exp4_production_trace.py`), production `vLLM` GPU runners (`exp3_qasper.py`, `exp3_concurrent_vllm.py`, `exp3_threshold_sensitivity.py`), and analysis/plotting (`exp3_vllm_analyze.py`, `exp3_v5_analyze.py`, `exp3_vllm_plots.py`, `visualize.py`).
- `results/` -- Audit-clean CPU benchmark CSVs/JSONs, `v4` and `v5` production `vLLM` GPU CSVs (`exp3_vllm_csl_v4/`, `exp3_vllm_csl_v5/`), and 20-seed `BurstGPT` v2.0 results (`exp4_burstgpt_d64/`, `exp4_burstgpt_d128/`).
- `scripts/` -- Cluster environment setup (`setup_csl_env.sh`), Mistral pre-flight checker (`check_mistral_csl.py`), and Duke Slurm launchers/job definitions in `scripts/slurm/` (see `scripts/README.md`).
- `notebooks/` -- Kaggle T4 notebooks for early long-context and Qasper validation.
- `tests/test_verification.py` -- 23 regression and unit tests covering math proofs, Numba bit-for-bit parity, zero-resurrection capacity invariants, damped physics calibration, NVML parsing, and concurrent Prometheus safety.
- `requirements.txt` -- Core CPU dependencies and optional GPU/`vLLM` extras.
