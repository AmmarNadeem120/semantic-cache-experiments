# Beyond Hit Rate: Coordinating Semantic Response Caching and Prefix Reuse for Compute-Efficient LLM Serving

Simulation, mathematical verification, and online eviction benchmark suite for coordinating semantic response caching with downstream LLM KV prefix caching.

## Quick Start

```powershell
# Verify Section 6 mathematical proof + run Experiment 1 (100 trials + 5 sensitivity conditions)
py -3 -X utf8 -m src.exp1

# Run Experiment 2 (5 workloads x 9 policies x 30 seeds + P/R cost-ratio sweep + dynamics traces)
py -3 -X utf8 -m src.exp2

# Regenerate all figures into results/figures/
py -3 -X utf8 -m src.visualize

# Run automated verification tests
py -3 -X utf8 -m pytest -v -p no:cacheprovider tests
```

## Repository Structure

- `src/models.py` -- Request/cost models, exact LRU prefix cache, pure-Python reference replay, and zero-copy Numba ring-buffer counterfactual kernels (`66.5 us/decision`, `60.2x` faster than pure Python).
- `src/workloads.py` -- Section 6 13-request counterexample, Experiment 1 synthetic document-QA generator, and 5 Experiment 2 workloads (`uniform`, `bursty`, `changing_popularity`, `predictable_sequences`, `shuffled_sequences`).
- `src/policies.py` -- Online chronological simulator and 9 policies (`prefix_only`, `random`, `lru`, `lfu`, `cost_aware`, `prefix_aware_baseline`, `static_concentration`, `counterfactual_direct` [Version A], `counterfactual_full` [Version B]).
- `src/exp1.py` / `src/exp2.py` -- Experiment runners and paired statistical analysis (`t`-test, Wilcoxon signed-rank, 95% CIs, Cohen's `d`).
- `src/visualize.py` -- Publication-ready figure generation.
- `tests/test_verification.py` -- Verification suite for math proofs, Experiment 1 reproduction, Numba/Python equivalence, and `Delta_total = Delta_direct + Delta_indirect`.

## Key Results

### Experiment 1: Establishing the Phenomenon
At an identical **40.1%** semantic hit rate and 4,000 requests (8 docs, 4 recurring questions/doc, 20% unique, semantic cap 16, prefix cap 4), **Concentrated** placement cuts downstream document prefix misses by **35.69%** compared to **Distributed** placement (`766.1` vs `1,191.2` misses across 100 trials).

![Experiment 1 Phenomenon](results/figures/exp1_phenomenon.png)

### Experiment 2: Direct vs Indirect Ablation & `P/R` Crossover
Across 30 matched seeds (10,000 requests, 2,000 warm-up, 8,000 evaluated):

- At `P/R = 4`, **Version B (`Direct + Indirect`)** beats every baseline on **Uniform** (`-14.0%` vs LFU, `-5.1%` vs Version A, `p = 6.9e-16`) and **Predictable Sequences** (`-12.1%` vs LFU, `-9.0%` vs Static Concentration, `-2.6%` vs Version A) while deliberately accepting an **18.2 percentage point lower semantic hit rate** (`35.97%` vs `54.18%`).
- On skewed random-order workloads at `P/R = 4`, unregularized single-window replay (`window=512, margin=0`) overfits noisy permutations and loses to Static Concentration; adding window/hysteresis regularization (`window=1024, margin=8`) eliminates most excess swaps.
- At long-document prefix cost ratios (`P/R = 16`), **Version B** outperforms every policy on all swept workloads, including **Changing Popularity** (`-12.8%` vs LFU, `-5.4%` vs Static Concentration, `-10.3%` vs Version A) with a **23.3 percentage point lower semantic hit rate** (`33.2%` vs `56.5%`).

![Direct vs Indirect Ablation](results/figures/exp2_ablation_direct_vs_indirect.png)

![Cost Ratio Sweep](results/figures/exp2_cost_ratio_sweep.png)

See [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) for the complete numerical tables and statistical summary.

## Extended Research Modules (Phases 2, 3, 5 & Experiment 3 Prep)

- `src/phase2_theory.py` -- Che's analytical LRU approximation verification (`1.71%` mean error), Schur-concavity majorization ladder, and multi-start Offline Static Oracle `S*` benchmark.
- `src/phase3_5_extended.py` -- Matched-window (`W=1024`) progressive ablation (`CoverCache`, `Version A -> B -> C`), heterogeneous Qasper-like document costs, scale sweep (`8 -> 16 -> 32` docs), and async optimizer interval Pareto curve (`T = 1..25` misses, `6.3 us/req` amortized).
- `src/exp3_qasper.py` & `notebooks/kaggle_exp3_qasper.ipynb` -- Real GPU validation pipeline for Kaggle (`Qwen/Qwen3-1.7B`, `allenai/qasper`, SentenceTransformers, NVML GPU energy polling, Configurations A-I, plus `--backend mock` CPU test mode).
- `PAPER_DRAFT_OUTLINE.md` -- 10-section manuscript outline populated with verified CPU results and Experiment 3 GPU placeholders.

![Theory & Schur-Concavity](results/figures/phase2_theory_and_oracle.png)

![Phase 3 Matched-Window Benchmark vs Offline Oracle](results/figures/phase3_matched_window_ablation.png)

![Phase 5 Generalizability & Async Pareto](results/figures/phase5_generalizability.png)

### Experiment 3: Real Tesla T4 GPU Validation (Qwen3-1.7B + allenai/qasper, 5 Seeds, 90 Trials)

- **Uncached prefill token reduction**: `-12.91%` vs LFU (`p = 0.0124`, 5/5 seeds) on `uniform` (`H_raw_counterfactual`) and `-9.36%` vs LFU (4/5 seeds) on `predictable_sequences` (`I_coordinated_counterfactual`), with **0.0 pp Qasper F1 degradation**.
- **Silicon validation of the `P > R` boundary**: Empirical T4 hardware calibration measured `P_obs = 70.0 J` vs `R_obs = 72.7 J` (`P/R = 0.965 < 1.0`) for 2k-token papers, confirming that all counterfactual policies beat LFU/Static Concentration in Joules on `uniform` (`9,811 - 9,890 J` vs `9,996 - 10,074 J`) while demonstrating why live hardware `(P_obs, R_obs)` calibration is essential before trading hit rate for prefix hits.

![Experiment 3 Real Tesla T4 GPU Results](results/figures/exp3_real_gpu_t4.png)
