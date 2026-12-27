# Beyond Hit Rate: Experiments 1 & 2 Verification and Results

Workspace: `C:\Future Planning\semantic-cache-experiments`

## 1. Reproducible Commands

```powershell
# Verify mathematical proof + run Experiment 1 (100 trials + 5 sensitivity conditions)
py -3 -X utf8 -m src.exp1

# Run full Experiment 2 (5 workloads x 9 policies x 30 seeds + P/R sweep + traces)
py -3 -X utf8 -m src.exp2

# Regenerate all figures into results/figures/
py -3 -X utf8 -m src.visualize

# Run automated verification test suite
py -3 -X utf8 -m pytest -v
```

## 2. Verification of Section 6 Proof and Experiment 1

### Section 6 Mathematical Counterexample (13 requests, prefix_cap=1, semantic_cap=1)
- **Cache X**: 2 semantic hits (15.38%), 11 LLM calls, 9 document prefix misses -> `C_X = 9P + 11R` (`47.0` at `P=4, R=1`)
- **Cache Y**: 3 semantic hits (23.08%), 10 LLM calls, 10 document prefix misses -> `C_Y = 10P + 10R` (`50.0` at `P=4, R=1`)
- Exact algebraic crossover confirmed: `C_X < C_Y` iff `P > R`.

### Experiment 1 Main & Sensitivity (100 randomized trials, 4,000 requests, 8 docs x 4 recurring Qs)
| Placement / Condition | Reported Preliminary | Verified Result |
|---|---:|---:|
| Distributed prefix misses (40% hit rate) | 1,200 | 1,191.2 (+/- 29.2) |
| Random prefix misses / reduction | 1,115 (-7.1%) | 1,110.8 (-6.75%) |
| Concentrated prefix misses / reduction | 777 (-35.26%) | 766.1 (-35.69%) |
| Prefix capacity = 2 docs | 13.95% | 14.15% |
| Prefix capacity = 4 docs | 35.26% | 35.69% |
| Prefix capacity = 8 docs | 0% | 0.00% |
| Requests grouped by document | 0% | 0.00% |
| 50% nonrecurring questions | 8.34% | 8.39% |

## 3. Experiment 2 Results (30 seeds, 10,000 reqs, 2,000 warm-up, 8,000 eval, P=4, R=1, window=512)

### Mean Total Compute Cost Across Workloads
| Policy | Uniform | Bursty | Changing Pop. | Predictable Seq. | Shuffled Seq. |
|---|---:|---:|---:|---:|---:|
| Prefix Only | 24,016.8 | 19,028.1 | 20,110.4 | 38,720.0 | 20,721.9 |
| Random | 17,871.6 | 13,993.6 | 14,690.5 | 23,915.3 | 15,149.2 |
| LRU | 17,652.2 | 13,612.7 | 14,277.4 | 38,720.0 | 14,777.0 |
| LFU (windowed) | 13,933.2 | 9,804.5 | 9,908.3 | 12,284.8 | 9,803.2 |
| Cost-Aware | 13,933.2 | 9,804.5 | 9,908.3 | 12,284.8 | 9,803.2 |
| Prefix-Aware Heuristic | 13,254.9 | 9,830.9 | 9,870.9 | 11,459.5 | 9,526.7 |
| Static Concentration | 12,242.2 | **9,240.3** | **9,384.7** | 11,866.9 | **9,136.3** |
| Version A: Direct Only | 12,617.3 | 9,726.2 | 9,881.7 | 11,086.0 | 9,502.9 |
| Version B: Direct + Indirect | **11,978.3** | 10,005.4 | 10,099.9 | **10,803.1** | 9,891.9 |

### Critical Ablation: Version B (Direct + Indirect) vs Version A (Direct Only)
- **Uniform**: **-5.06%** cost vs Version A (`p = 6.9e-16`, `d = 2.91`, 30/30 seeds), **-14.03%** vs LFU, **-2.16%** vs Static Concentration.
- **Predictable Sequences**: **-2.55%** cost vs Version A (`p = 0.0016`, 20/30 seeds), **-12.06%** vs LFU, **-8.96%** vs Static Concentration -- while achieving **35.97%** semantic hit rate vs **54.18%** for LFU (**18.2 percentage points lower hit rate**, validating the central "Beyond Hit Rate" hypothesis).
- **Bursty / Changing Popularity / Shuffled Sequences (at `P/R = 4`)**: Unregularized greedy 1-slot replay (`window=512, margin=0`) underperforms Version A by `2.2% - 4.1%` and Static Concentration by `7.6% - 8.3%`.

### Why Unregularized Version B Loses at Low/Moderate `P/R` on Skewed Random-Order Workloads -- and When It Wins
1. **In-sample replay overfitting (winner's curse)**: Evaluating 17 candidates over one noisy 512-request random permutation chases accidental prefix-hit collisions (`389-486` swaps vs `190-248` for Static Concentration). Increasing window & hysteresis (`window=1024, margin=8`) cuts swaps by ~8x and drops seed-2000 cost from `10,029 -> 9,282` on `shuffled_sequences` and `11,946 -> 11,099` on `uniform` (within 1.0% of the offline oracle).
2. **Two-basin non-convexity**: Under skewed Zipf traffic, caching the top-4 hot docs and caching the bottom-4 cold docs are both strong local minima separated by a higher-cost mixed ridge; greedy 1-slot swaps during regime shifts can stall on the ridge.
3. **Strong `P/R` crossover (long-document prefixes)**: As cold-prefix cost rises to `P/R = 16` (realistic long-context RAG / Qasper papers):
   - **Changing Popularity**: Version B (`25,514`) beats **every** policy including Static Concentration (`26,960`, -5.4%), Version A (`28,446`, -10.3%), and LFU (`29,251`, -12.8%) -- with **23.3 percentage points lower semantic hit rate** (`33.2%` vs `56.5%`).
   - **Predictable Sequences**: Version B (`26,737`) beats LFU by **-30.0%**, Static Concentration by **-27.8%**, and Version A by **-10.7%**.
   - **Uniform**: Version B (`32,599`) beats LFU by **-21.0%**, Static Concentration by **-5.5%**, and Version A by **-5.3%**.

### Optimizer CPU Overhead
- Pure Python reference (`window=512, K=16, prefix_cap=4`): `4.00 ms / decision`
- Numba-compiled zero-copy ring buffer kernel: `66.5 us / decision` (**60.2x speedup**, negligible relative to GPU LLM prefill/decode latency).
