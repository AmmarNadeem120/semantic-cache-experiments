# Beyond Hit Rate: Complete CPU Research Report (Phases 1, 2, 3 & 5)

Repository: `AmmarNadeem120/semantic-cache-experiments`

## 1. Phase 1: Verification of Section 6 Proof & Experiment 1

### Section 6 Mathematical Counterexample
- 13-request deterministic sequence, `semantic_cap=1, prefix_cap=1`.
- **Cache X**: 2 semantic hits (`15.38%`), 11 LLM calls, 9 document prefix misses -> `C_X = 9P + 11R`.
- **Cache Y**: 3 semantic hits (`23.08%`), 10 LLM calls, 10 document prefix misses -> `C_Y = 10P + 10R`.
- Verified exact crossover: `C_X < C_Y` iff `P > R`.

### Experiment 1 (100 trials, 4,000 requests, 8 docs x 4 recurring Qs, 20% unique)
- Identical ~40.1% semantic hit rate across placements.
- **Distributed**: `1,191.2 (+/- 29.2)` prefix misses.
- **Random**: `1,110.8 (+/- 53.6)` (-6.75%).
- **Concentrated**: `766.1 (+/- 31.7)` (**-35.69%**, matching preliminary 35.26%).
- Sensitivity: `cap=2`: 14.15%; `cap=4`: 35.69%; `cap=8`: 0.00%; grouped: 0.00%; 50% unique: 8.39%.

## 2. Phase 2: Theoretical Limits & Offline Optimal Benchmark

### Che's Analytical LRU Approximation & Schur-Concavity Theorem
- Solving `sum_d (1 - exp(-q_d(S) * T_c)) = C_p` predicts simulated prefix misses across all 24 `(prefix_cap in {2,4,6} x unique_prob in {0.10..0.50} x {Distributed, Concentrated})` conditions with **1.71% mean absolute relative error** (`results/phase2_che_validation.csv`).
- Across the 5-step majorization ladder from Distributed (`HHI = 0.125`) to Concentrated (`HHI = 0.250`), both analytical prediction and 40-trial simulation decline monotonically from `~1,204` to `~777` prefix misses at identical 40% semantic hit rate (`results/phase2_majorization_ladder.csv`).

### Offline Static Near-Optimal Benchmark `S*` (30 seeds, 8,000 eval reqs, P=4, R=1)
| Workload | Offline Static `S*` | `S*` Sem. Hit Rate | `S*` HHI | Version C (Ours, W=1024) | Gap vs `S*` |
|---|---:|---:|---:|---:|---:|
| Uniform | 10,670.6 | 40.5% | 0.250 | **11,143.1** | +4.4% |
| Bursty | 8,925.1 | 42.9% | 0.250 | **9,510.4** | +6.6% |
| Changing Pop. | 9,230.6 | 50.3% | 0.240 | **9,706.9** | +5.2% |
| Predictable Seq. | 9,831.2 | 41.9% | 0.250 | **10,275.3** | +4.5% |
| Shuffled Seq. | 8,844.0 | 54.3% | 0.250 | **9,240.7** | +4.5% |

Notably, on `predictable_sequences`, the true offline static optimum `S*` selects a **41.9%** semantic hit rate (far below LFU's 54.2%) to eliminate 5-doc cyclic LRU thrashing.

## 3. Phase 3: Coordinated Counterfactual Algorithm (Version C) & Matched-Window Ablation

Unregularized single-slot replay (Version B, `W=512, margin=0`) won strongly on `uniform` and `predictable_sequences` (and everywhere at `P/R = 16`), but suffered from in-sample permutation overfitting and two-basin non-convexity on skewed random-order workloads at `P/R = 4`.

**Version C (`CoordinatedCounterfactualPolicy`)** resolves both issues with three general mechanisms:
1. **Document-block counterfactual candidates** (atomic multi-slot document swaps alongside single-slot swaps, jumping cleanly across the two-basin ridge).
2. **Variance-scaled hysteresis margin** (`margin = 2.0 * P * sqrt(W / 512)`).
3. **Split-window recency consistency guard** (candidate must not worsen the most recent half of `W`).

### Matched-Window (`W=1024`) 30-Seed Results (P=4, R=1)
| Policy | Uniform | Bursty | Changing Pop. | Predictable Seq. | Shuffled Seq. |
|---|---:|---:|---:|---:|---:|
| CoverCache | 14,447.6 | 11,046.6 | 10,243.0 | 13,524.6 | 11,464.7 |
| LFU | 13,867.7 | 9,839.3 | 9,804.2 | 11,977.6 | 9,636.4 |
| Prefix-Aware Heuristic | 12,592.1 | 9,750.8 | 9,801.2 | 11,458.8 | 9,130.3 |
| Static Concentration | 11,932.6 | **9,199.8** | **9,346.1** | 11,694.0 | **9,062.2** |
| Version A: Direct Only | 11,947.0 | 9,511.9 | 9,742.2 | 10,983.3 | 9,085.1 |
| Version B: Raw Counterfactual | 11,255.3 | 9,656.3 | 9,840.7 | 10,398.8 | 9,305.3 |
| Version C (No Block Swaps) | 11,205.5 | 9,704.5 | 9,814.6 | 10,456.4 | 9,312.8 |
| **Version C: Coordinated (Ours)** | **11,143.1** | 9,510.4 | 9,706.9 | **10,275.3** | 9,240.7 |

Key statistical findings (`results/phase3_matched_window_stats.csv`):
- **vs CoverCache**: Version C reduces compute cost by **5.2% to 24.0%** across all 5 workloads (`p <= 7.3e-12`), exposing how coverage-maximizing semantic caching inadvertently creates worst-case distributed prefix thrashing.
- **vs LFU**: Version C significantly outperforms LFU on **all 5 workloads** (`-19.65%` uniform, `-14.21%` predictable, `-4.11%` shuffled, `-3.34%` bursty, `-0.99%` changing pop.; all `p <= 0.022`).
- **vs Version A (Direct Only, matched W=1024)**: Version C wins decisively on `uniform` (`-6.73%`, 30/30, `p = 8.0e-17`) and `predictable_sequences` (`-6.45%`, 30/30, `p = 3.5e-11`), ties/edges on `bursty` and `changing_popularity` (eliminating Raw Version B's regressions), and narrows the gap on `shuffled_sequences` to `1.71%`.
- **Block-swap ablation**: Adding document-block candidates significantly lowers cost over `Version C (No Block)` on 4 of 5 workloads (`p < 0.05`).

## 4. Phase 5: Generalizability, Scale, Cost Ratio & Async Overhead

- **`P/R` Crossover (`1x .. 16x`)**: At `P/R = 16` (long-document RAG/Qasper regime), counterfactual indirect optimization wins on **every swept workload**, including `changing_popularity` (`-12.8%` vs LFU, `-5.4%` vs Static Concentration, `-10.3%` vs Version A, with 23.3 pts lower semantic hit rate) and `predictable_sequences` (`-30.0%` vs LFU).
- **Heterogeneous Qasper-like Costs (`P in 1.5..12.0, R in 0.6..2.0`)**: On `predictable_sequences`, Version C (`12,001`) beats Version A by **-17.2%**, Cost-Aware by **-22.3%**, Static Concentration by **-26.1%**, LFU by **-27.5%**, and CoverCache by **-36.8%**.
- **Scale Sweep (`8 -> 16 -> 32` docs)**: Version C achieves the lowest cost per request at every scale (`1.39` at 8 docs, `1.41` at 16 docs, `1.85` at 32 docs), beating LFU by **10.2% to 19.7%** and CoverCache by **12.7% to 22.3%**.
- **Asynchronous Periodic Execution (`T = 1..25` misses)**: Evaluating once every 25 misses cuts optimizer CPU overhead by **22x** (`1,486 ms -> 62.9 ms` per 10,000 requests, or **6.3 us amortized/request**) while slightly improving compute cost (`10,376 -> 10,213` on predictable sequences).

## 5. Experiment 3 Readiness (Kaggle GPU)
- Complete GPU pipeline in `src/exp3_qasper.py` (verified end-to-end with `--backend mock` and automated pytest).
- Turnkey Kaggle notebook in `notebooks/kaggle_exp3_qasper.ipynb` targeting `Qwen/Qwen3-1.7B` + `allenai/qasper` + SentenceTransformers + NVML energy telemetry across Configurations A-I (5 seeds).
