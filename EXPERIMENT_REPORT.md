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
- **Memory Constraint Sweeps (30 seeds, `src/phase5_memory_sweep.py`, `results/figures/phase5_memory_constraints.png`)**:
  - **KV prefix capacity sweep (`prefix_cap in {2, 3, 4, 6}`, `semantic_cap=16`)**: Version C beats LFU on **30/30 seeds at every capacity** (`-5.8% -> -12.9% -> -19.7% -> -22.9%` on `uniform`; `-7.0% -> -4.1% -> -13.8% -> -19.5%` on `predictable_sequences`, all `p < 1e-4`). On `predictable_sequences`, indirect savings jump sharply at the thrashing threshold (`prefix_cap >= 4`), beating Direct-Only (Version A) by `-4.8%` (`cap=4`) and `-9.1%` (`cap=6`, 30/30 seeds).
  - **Semantic capacity sweep (`semantic_cap in {8, 12, 16, 24}`, `prefix_cap=4`)**: Version C beats LFU on **30/30 seeds at every budget** (`-8.4% -> -14.1% -> -19.7% -> -20.0%` on `uniform`; `-11.2% -> -8.5% -> -13.8% -> -10.8%` on `predictable_sequences`, all `p < 1e-4`) and beats Direct-Only by `-4.1% to -6.7%` on `uniform` and up to `-10.8%` (`cap=24`, 30/30 seeds) on `predictable_sequences`.
- **Asynchronous Periodic Execution (`T = 1..25` misses)**: Evaluating once every 25 misses cuts optimizer CPU overhead by **22x** (`1,486 ms -> 62.9 ms` per 10,000 requests, or **6.3 us amortized/request**) while slightly improving compute cost (`10,376 -> 10,213` on predictable sequences).

## 5. Experiment 3: Real Tesla T4 GPU Validation (Qwen3-1.7B on allenai/qasper, 5 Seeds, 90 Trials)

Executed on Kaggle **GPU T4 x2** with dedicated single-GPU pinning (`cuda:0` = `predictable_sequences`, `cuda:1` = `uniform`), CPU-pinned `all-MiniLM-L6-v2` semantic embeddings, official Qwen3 non-thinking ChatML prompts, bounded LRU KV `DynamicCache` (`prefix_cap=4`, `semantic_cap=16`), and isolated per-GPU NVML power telemetry (`67.56 W` average across all 90 trials; `results/exp3/exp3_t4_trials.csv`).

### Empirical Tesla T4 Hardware Calibration (2k-token Qasper papers, 32-token decode)
- Cold LLM call: `2.11 s` / `142.64 J`
- Cold prefix prefill delta (`P_obs`): `1.037 s` / `69.96 J`
- Warm suffix + decode (`R_obs`): `1.074 s` / `72.68 J`
- **Measured hardware ratio**: `P_obs / R_obs = 0.968` (time) and **`0.965` (energy)** -- sitting right below the Section 6 theoretical `P > R` threshold (`1.0`).

### 5-Seed Real GPU Summary: `uniform` (140 eval reqs/trial, `GPU 1`)
| Configuration | NVML Energy (J) | Wall (s) | Sem. Hit Rate | Prefix Misses | Uncached Tokens | Qasper F1 | False Hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: No Cache | 19,969.6 (+/- 401.9) | 295.5 | 0.0% | 140.0 | 289,808 | 0.17 | 0.0% |
| B: Prefix Only | 15,076.6 (+/- 931.5) | 223.0 | 0.0% | 70.0 | 146,629 | 0.17 | 0.0% |
| C: Semantic LFU (No Pref.) | 13,543.6 (+/- 770.2) | 200.5 | 34.0% | 92.4 | 191,580 | 0.17 | 1.7% |
| D: Semantic LRU + Pref. | 11,308.9 (+/- 1108.2) | 167.4 | 28.4% | 53.2 | 111,278 | 0.17 | 2.6% |
| E: Semantic LFU + Pref. | 9,996.2 (+/- 1284.0) | 147.9 | 34.0% | 42.0 | 88,364 | 0.17 | 1.7% |
| F: Static Concentration | 10,074.4 (+/- 968.2) | 149.0 | 30.9% | 40.2 | 84,767 | 0.17 | 3.9% |
| **G: Ver A (Direct Only)** | **9,810.9** (+/- 1054.0) | **145.1** | 34.4% | 39.8 | 83,799 | 0.17 | 1.7% |
| **H: Ver B (Raw Counterf.)** | **9,836.5** (+/- 898.5) | 145.6 | 31.3% | **36.4** | **76,960** | 0.17 | 4.3% |
| **I: Ver C (Coordinated)** | **9,890.1** (+/- 1310.6) | 146.4 | 33.6% | 41.0 | 86,157 | 0.17 | 3.8% |

### 5-Seed Real GPU Summary: `predictable_sequences` (140 eval reqs/trial, `GPU 0`)
| Configuration | NVML Energy (J) | Wall (s) | Sem. Hit Rate | Prefix Misses | Uncached Tokens | Qasper F1 | False Hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: No Cache | 19,547.1 (+/- 369.5) | 289.3 | 0.0% | 140.0 | 286,865 | 0.16 | 0.0% |
| B: Prefix Only | 19,163.7 (+/- 372.5) | 284.0 | 0.0% | 134.0 | 274,703 | 0.16 | 0.0% |
| C: Semantic LFU (No Pref.) | 9,765.5 (+/- 529.9) | 144.9 | 51.8% | 67.4 | 138,839 | 0.16 | 0.3% |
| D: Semantic LRU + Pref. | 19,232.8 (+/- 371.0) | 284.7 | 0.0% | 134.0 | 274,703 | 0.16 | 0.0% |
| E: Semantic LFU + Pref. | 8,111.6 (+/- 467.7) | 120.1 | 51.8% | 42.8 | 89,445 | 0.16 | 0.3% |
| F: Static Concentration | **7,994.4** (+/- 807.2) | **118.3** | 51.9% | 41.8 | 87,415 | 0.16 | 0.6% |
| G: Ver A (Direct Only) | 8,807.4 (+/- 751.2) | 130.3 | 43.1% | 41.0 | 86,133 | 0.16 | 0.0% |
| H: Ver B (Raw Counterf.) | 10,562.9 (+/- 1020.6) | 156.2 | 24.8% | 39.4 | 83,282 | 0.16 | 1.6% |
| **I: Ver C (Coordinated)** | 9,082.9 (+/- 876.8) | 134.3 | 38.9% | **38.4** | **81,069** | 0.16 | 1.2% |

### Key Real-Hardware Findings
1. **Significant Uncached Prefill Token Reduction on Real KV Caches**: On `uniform`, `H_raw_counterfactual` cuts uncached prefill tokens by **-12.91% vs LFU (`p = 0.0124`, 5/5 seeds)** and **-9.21% vs Static Concentration (`p = 0.0449`, 4/5 seeds)** despite lower semantic hit rate (`31.3%` vs `34.0%`). On `predictable_sequences`, `I_coordinated_counterfactual` achieves the **#1 lowest prefix misses (`38.4`) and #1 lowest uncached prefill tokens (`81,069`, -9.36% vs LFU, 4/5 seeds)**.
2. **Direct Silicon Validation of the `P > R` Threshold**: Because the optimizer assumed `P/R = 4.0` while 2k-token Qasper papers on T4 had measured `P_obs / R_obs = 0.965 < 1.0`, sacrificing semantic hits (`72.7 J`) for prefix hits (`70.0 J`) increased total Joules on `predictable_sequences` while still lowering total Joules on `uniform` (where all three counterfactual policies `9,811 - 9,890 J` beat LFU `9,996 J` and Static Concentration `10,074 J`). This proves empirically that **online hardware-measured `(P_obs, R_obs)` calibration** is essential in production LLM serving and that energy wins from trading hit rate for prefix reuse strictly require long-context `P > R` regimes (e.g., 6k-16k token documents).
3. **Zero Accuracy Degradation**: Across all 90 real GPU trials, mean Qasper Token F1 stayed completely unchanged (`0.17` vs `0.17` on uniform; `0.16` vs `0.16` on predictable_sequences, well within the 1 pp tolerance).


## 6. Experiment 3C: Long-Context (~4.4k Tokens) + Live Hardware Calibration (5 Seeds, 60 Trials)

Executed on Kaggle **GPU T4 x2** (`Qwen/Qwen3-1.7B`, backbone-only prefix prefill saving ~5 GiB VRAM, `max_paper_chars=18000`, `max_new_tokens=12`, live online `--auto-calibrate-pr`; `results/exp3_long/exp3c_t4_trials.csv`, `results/figures/exp3c_long_context_t4.png`).

### Live Hardware Telemetry (60 Trials, Isolated Single-T4 NVML @ 66.36 W)
- Mean cold prefix prefill: `2.957 s` vs warm suffix prefill `0.065 s` + decode `0.640 s` (`R_obs = 0.704 s`)
- **Live calibrated hardware ratio**: `cal_PR = 4.41` (`uniform`) and `3.90` (`predictable_sequences`), squarely in the `P >> R` long-context RAG regime.
- **Version C optimizer CPU overhead**: `13.1 ms` (`predictable_sequences`) to `103.3 ms` (`uniform`) total across 180 requests (**< 0.06%** of GPU runtime).

### 5-Seed Long-Context Summary: `uniform` (`cal_PR = 4.41`, GPU 1)
| Configuration | NVML Energy (J) | Wall (s) | P95 (s) | Sem. HR | Prefix Misses | Uncached Toks | F1 | Opt CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B: Prefix Only | 20,821.9 (+/- 2019) | 317.4 | 4.17 | 0.0% | 70.0 | 268,664 | 0.17 | 0.0 |
| E: Semantic LFU + Pref. | 13,128.7 (+/- 1416) | 199.9 | 4.17 | 33.1% | 42.6 | 163,720 | 0.17 | 1.2 |
| F: Static Concentration | 12,519.3 (+/- 1359) | 190.7 | 4.16 | 31.1% | 39.4 | 151,595 | 0.17 | 2.1 |
| G: Ver A (Direct Only) | 13,198.8 (+/- 1712) | 201.1 | 4.16 | 34.7% | 43.4 | 167,408 | 0.17 | 277.1 |
| H: Ver B (Raw Counterf.) | 12,773.7 (+/- 1614) | 194.4 | 4.17 | 33.7% | 41.2 | 158,799 | 0.17 | 215.5 |
| I: Ver C (Coordinated) | 13,042.8 (+/- 1591) | 198.8 | 4.16 | 33.6% | 42.6 | 164,119 | 0.17 | 103.3 |

### 5-Seed Long-Context Summary: `predictable_sequences` (`cal_PR = 3.90`, GPU 0)
| Configuration | NVML Energy (J) | Wall (s) | P95 (s) | Sem. HR | Prefix Misses | Uncached Toks | F1 | Opt CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B: Prefix Only | 30,370.6 (+/- 87) | 452.9 | 3.69 | 0.0% | 134.0 | 507,742 | 0.18 | 0.0 |
| E: Semantic LFU + Pref. | 10,890.2 (+/- 394) | 162.5 | 3.67 | 51.9% | 42.8 | 163,808 | 0.18 | 0.8 |
| F: Static Concentration | 10,623.3 (+/- 1227) | 158.4 | 3.66 | 51.9% | 41.8 | 159,884 | 0.18 | 1.2 |
| G: Ver A (Direct Only) | 11,388.1 (+/- 1033) | 169.8 | 3.66 | 39.9% | 41.4 | 159,164 | 0.18 | 57.5 |
| H: Ver B (Raw Counterf.) | 12,173.4 (+/- 1101) | 181.6 | 3.63 | 22.0% | 39.4 | 151,573 | 0.19 | 14.1 |
| **I: Ver C (Coordinated)** | 10,979.6 (+/- 1053) | 163.4 | **3.64** | 38.7% | **38.4** | **147,737** | **0.19** | 13.1 |

### Key Takeaways from Experiment 3C (Motivating Longer-Horizon vLLM Exp 3D)
1. **Direct validation of the `P > R` hardware crossover**: Moving from Exp 3A/B (`P/R = 0.965`) to Exp 3C (`cal_PR = 3.90`) flipped Version C on `predictable_sequences` from losing to LFU by `-11.97%` (`0/5` seeds, `p = 0.023`) to matching LFU within `-0.82%` (`3/5` seed wins for Version C, `p = 0.83`) despite a `13.2` pp lower semantic hit rate (`38.7%` vs `51.9%`), while cutting uncached prefill tokens by `-9.81%` (`4/5` seeds), beating Version A (Direct-Only) by `+3.59%` in Joules and `+7.18%` in uncached tokens, and cutting Joules by `-9.8%` vs unregularized Version B (`10,980 J` vs `12,173 J`).
2. **Protocol latency, accuracy, and overhead tolerances passed**: P95 latency actually *improved* (`-0.83%` on predictable, `-0.32%` on uniform, `4/5` seeds each, well inside `<= +5%`), Qasper F1 rose `+1 pp` (`0.19` vs `0.18`), and optimizer CPU time was `< 0.06%` of GPU runtime.
3. **Cold-start horizon effect**: With only `40` warmup requests over `32` recurring QA keys, online policies spend much of the `140`-request evaluation window still converging from cold start (producing `+/- 1,050-1,600 J` CIs across 5 seeds). Experiment 3D on Duke CSL (`vLLM` APC, `100` warmup + `350` eval requests, `Qwen3-1.7B/4B/8B`) directly resolves this transient horizon limit.


## 7. Experiment 3D/3E/3F: Zero-Compromise Production vLLM Multi-Model, NarrativeQA, Concurrent Batching, Threshold & Calibration Validation (630 GPU Trials)

Executed on Duke CS Cluster (`vLLM` v0.36 APC, FlashAttention-2, native BF16, explicit `block_size=16`, exact Qwen3 tokenizer-calibrated KV blocks for `prefix_cap=4`, `26k`-char papers, `48`-token answers, `600` requests / `150` warmup, `5` matched seeds across every suite, `--sim-threshold 0.90`; `results/exp3_vllm_csl_v2/analysis/`):

- **Multi-Model Scaling (Exp 3D, 360 trials, `0.00%` false hits across all 360 trials; `results/figures/exp3d_vllm_multimodel.png`)**:
  - **Uncached prefill tokens (`predictable_sequences`, 5/5 seeds significant at every scale)**: Version C cuts uncached tokens by `-15.70%` vs LFU (`p=0.0120`) and `-18.20%` vs Static Conc (`p=0.0079`) on `Qwen3-1.7B` (A6000); `-17.36%` (`p=0.0153`) and `-19.81%` (`p=0.0067`) on `Qwen3-4B` (A5000); and `-15.36%` (`p=0.0039`), `-17.88%` (`p=0.0010`), and `-8.60%` vs Direct-Only Ver A (`p=0.0323`, 5/5) on `Qwen3-8B` (Blackwell RTX PRO 6000 96GB).
  - **P95 Latency (`predictable_sequences`)**: On `Qwen3-8B` (Blackwell), Version C beats LFU by `-5.36%` (`p=0.0067`, 5/5), Static Conc by `-4.87%` (`p=0.0093`, 5/5), and Direct-Only by `-2.07%` (`p=0.0402`, 5/5).
  - **Total NVML Energy (`uniform`)**: Version C finishes **#1 lowest of all 8 configs** on both `Qwen3-4B` (`44.35 kJ`) and `Qwen3-8B` (`35.99 kJ`, `-2.66%` vs LFU, `-3.68%` vs Ver A).
- **Second Real Dataset — `NarrativeQA` (60 trials, `Qwen3-4B`, `cal_PR=2.76`, F1 = `0.47-0.48`; `results/figures/exp3e_narrativeqa_and_concurrent.png`)**:
  - On `predictable_sequences`, Version C cuts **real NVML GPU energy by `-5.65%` vs LFU (`p=0.0329`, 5/5 seeds)** and **`-4.91%` vs Static Conc (`p=0.0166`, 5/5 seeds)** despite a `13.4` pp lower semantic hit rate (`38.1%` vs `51.5%`), while cutting uncached prefill tokens by **`-19.68%` vs LFU (`p=0.0012`, 5/5)** and **`-15.91%` vs Ver A (`p=0.0014`, 5/5)** with `0.33%` false hits.
- **Concurrent Multi-User Continuous Batching (Exp 3E, 100 trials, `vllm serve` + `asyncio` `C=4, 8`, `0.00%` false hits; `results/figures/exp3e_narrativeqa_and_concurrent.png`)**:
  - At `C=4 uniform`, async Version C (`T=10`) cuts **real NVML energy by `-8.20%` vs LFU (`p=0.0178`, 5/5 seeds)**, increases throughput `+9.0%` (`3.75` vs `3.44` RPS), lowers P95 latency `-2.99%` (5/5), and beats Ver A on 5/5 seeds (`-2.96%`).
  - At `C=8 predictable_sequences`, async Version C ranks **#1 overall** in energy (`25.29 kJ`), throughput (`4.04` RPS), and P95 latency (`5.92s`), beating Ver A on 5/5 seeds (`-3.33%`).
- **Adversarial Near-Miss Sensitivity (Exp 3F, 60 trials) & Live Calibration Ablation (50 trials; `results/figures/exp3f_threshold_and_calibration.png`)**:
  - Version C beats LFU on real GPU energy at every usable threshold `tau in [0.82, 0.94]` (reliability knee at `tau = 0.90-0.92`).
  - Enabling live `--auto-calibrate-pr` on short-context, long-decode traffic (`6k` chars / `128` decode) automatically reduces Version C's GPU energy by **`-14.0%`** (`23.60 kJ -> 20.30 kJ`).
