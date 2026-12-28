# Beyond Hit Rate: Coordinating Semantic Response Caching and Prefix Reuse for Compute-Efficient LLM Serving

Structured 10-section manuscript outline populated with verified CPU results (Phases 1, 2, 3, 5) and real Tesla T4 GPU validation (Experiment 3, 90 trials across 5 matched seeds).

## 1. Introduction
- **Motivation**: Modern LLM serving stacks deploy semantic response caching (upstream) and KV prefix caching (downstream) independently. Optimizing upstream hit rate ignores how semantic hits filter and reshape the request stream reaching the downstream prefix cache.
- **Central Hypothesis**: An online semantic caching policy optimizing predicted downstream prefix-cache reuse can achieve strictly lower total inference computation than conventional hit-rate-maximizing policies, even at an equal or substantially lower semantic cache hit rate.
- **Contributions**:
  1. Empirical & analytical demonstration that two semantic caches with identical 40% hit rates differ by **35.7%** in downstream prefix misses (Experiment 1).
  2. Mathematical formulation `V(x) = V_direct(x) + V_indirect(x)`, Che-approximation / Schur-concavity proof (1.71% analytical error), and offline static optimum `S*` benchmark.
  3. **Coordinated Counterfactual Caching (Version C)**: zero-copy ring-buffer replay combining single-slot swaps, document-block swaps, variance-scaled hysteresis, and split-window recency validation (66.5 us/decision; 6.3 us/req amortized at `T=25`).
  4. Multi-workload CPU evaluation (5 workloads x 30 seeds, heterogeneous costs, scale to 32 docs, `P/R in [1, 16]`) plus 90-trial real Tesla T4 GPU validation on `Qwen/Qwen3-1.7B` + `allenai/qasper` (confirming -12.9% uncached prefill tokens at `p = 0.0124` and directly validating the `P > R` hardware calibration boundary at measured `P/R = 0.965`).
  5. Characterization of when coordinated caching helps vs hurts (in-sample replay overfitting and two-basin non-convexity at low `P/R` on random-order Zipf traffic, versus decisive wins on flat/cyclic workloads and high `P/R` long-context RAG).

## 2. Background
- Semantic response caching (embedding similarity + validity checks).
- Transformer KV prefix caching (vLLM Automatic Prefix Caching / bounded LRU KV cache).
- Compute asymmetry between cold prefix prefill (`P`) and cached-prefix suffix+decode (`R`).

## 3. Related Work
- **LLM Semantic + KV Coordination**: SmartCache (NeurIPS 2025, STEP eviction using semantic depth & session affinity to manage KV cache -- opposite optimization direction), SCALM (2024), SISO (2025), RAC (2026), Intent-Aware Caching (2026), CoverCache (semantic coverage maximization -- empirically degrades downstream prefix misses by up to 24%).
- **Classical Multi-Level & Search-Engine Caching**: Filter effects in web caching hierarchies; mutual dependency between Result Cache and Posting List Cache (2017).

## 4. Problem Formulation & Theoretical Analysis
- Objective: `S* = argmin_{|S| <= B} C(S)` with `C(S) = C_semantic + C_prefill + C_decode + C_management`.
- Exact window decomposition: `Delta C(S -> S_i) = [V_direct(c|S) - V_direct(e_i|S)] + V_indirect(c, e_i | S)`.
- **Proposition 1 (Lower Hit Rate, Lower Compute)**: 13-request construction yielding `C_X = 9P + 11R < 10P + 10R = C_Y` whenever `P > R`, despite `15.4% < 23.1%` hit rate.
- **Proposition 2 (Schur-Concavity of Downstream LRU Miss Rate)**: Under Che's model, majorizing `q(S)` via semantic concentration strictly lowers downstream LRU prefix misses (verified across 24 regimes at 1.71% mean error; `results/figures/phase2_theory_and_oracle.png`).

## 5. Proposed Architecture
- Four components: Semantic Response Cache, Workload Monitor (`RollingWindow`), Prefix Cache Simulator (zero-copy JIT replay), Async Cost Optimizer.
- Progressive evolution: Version A (`Direct Only`) -> Version B (`Raw Counterfactual`) -> Version C (`Coordinated Counterfactual` with document-block swaps, hysteresis `2*P*sqrt(W/512)`, split-window recency guard).

## 6. Experimental Methodology
- **Experiment 1**: 100 trials, 8 docs x 4 recurring Qs, 4,000 reqs, 5 sensitivity axes.
- **Experiment 2**: 5 traffic patterns, 30 seeds, 10,000 reqs (2,000 warm-up), 10 baselines + Offline Static Oracle `S*`, `P/R` sweep (`1..16`), heterogeneous costs, scale (`8..32` docs), async intervals (`T = 1..25`).
- **Experiment 3**: Real LLM validation on `allenai/qasper` with `Qwen/Qwen3-1.7B`, SentenceTransformers, NVML GPU energy monitoring, Configurations A-I across 5 matched seeds (90 real GPU trials, isolated single-T4 NVML power polling at `67.6 W`).

## 7. Results
- Experiment 1 (`exp1_phenomenon.png`): -35.69% prefix misses at identical 40% hit rate.
- Experiment 2 & Matched-Window Benchmark (`exp2_workloads_cost.png`, `phase3_matched_window_ablation.png`): Version C within 4.4%-6.6% of offline oracle `S*`, beating LFU on all 5 workloads and CoverCache by up to 24.0%.
- `P/R` Crossover (`exp2_cost_ratio_sweep.png`): wins across all swept workloads at `P/R = 16` (up to -30.0% vs LFU).
- Generalizability, Memory Constraints & Async Pareto (`phase5_generalizability.png`, `phase5_memory_constraints.png`): sweeps across `prefix_cap in {2, 3, 4, 6}` and `semantic_cap in {8, 12, 16, 24}` (30/30 seed wins vs LFU at every budget, up to `-22.9%`); scales to 32 docs; `T=25` cuts CPU overhead 22x to 6.3 us/req while improving cost.
- Experiment 3 Real GPU Results (`exp3_real_gpu_t4.png`): On `uniform`, all three counterfactual policies (`9,811 - 9,890 J`) beat LFU (`9,996 J`), Static Concentration (`10,074 J`), LRU (`11,309 J`), and No Cache (`19,970 J`), with `H_raw_counterfactual` cutting uncached prefill tokens by **-12.91% vs LFU (`p = 0.0124`, 5/5 seeds)**; on `predictable_sequences`, `I_coordinated_counterfactual` achieves the #1 lowest uncached prefill tokens (`81,069`, **-9.36% vs LFU**) with 0.0 pp F1 degradation, while empirical T4 calibration (`P/R = 0.965 < 1.0` for 2k-token docs) directly validates why uncalibrated `P/R = 4.0` over-trades semantic hits in Joules unless calibrated online to hardware `(P_obs, R_obs)`.

## 8. Ablation Studies
- Direct (Version A) vs Indirect (Version B/C): `exp2_ablation_direct_vs_indirect.png`.
- Raw 1-slot replay (Version B) vs Regularized (No Block) vs Full Coordinated (Version C): both hysteresis and block swaps give statistically significant improvements.
- Predictable vs Shuffled Sequences: isolates temporal-order exploitation vs stationary frequency concentration.

## 9. Limitations & When Coordinated Caching Is Detrimental
- Low `P/R <= 4` skewed random-order traffic: simpler popular-doc static concentration stays ~2%-3.9% ahead due to two-basin transition lag.
- Hysteresis calibration under extreme 8x document-length heterogeneity (per-request `P` vs window-mean `P`).
- Historical window stationarity and semantic false-hit rate (`0.0% - 4.3%` at `cosine >= 0.86` on `all-MiniLM-L6-v2`, with 0.0 pp F1 loss); also confirms online hardware `(P_obs, R_obs)` calibration is mandatory when `P/R <= 1`.

## 10. Conclusion
- Summary and multi-tenant / multi-GPU KV-tier future directions.
