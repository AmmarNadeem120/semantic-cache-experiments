"""Experiment 2: Online eviction algorithms, Direct vs Indirect ablation, P/R sweep, and statistical analysis."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .models import CostModel, evaluate_candidates_jit, evaluate_candidates_python, evaluate_direct_ring_jit
from .policies import POLICY_REGISTRY, run_online_simulation
from .workloads import generate_exp2_workload

WORKLOADS = [
    "uniform",
    "bursty",
    "changing_popularity",
    "predictable_sequences",
    "shuffled_sequences",
]

POLICIES = [
    "prefix_only",
    "random",
    "lru",
    "lfu",
    "cost_aware",
    "prefix_aware_baseline",
    "static_concentration",
    "counterfactual_direct",
    "counterfactual_full",
]


def warmup_jit() -> None:
    """Trigger Numba JIT compilation once before timing measurements."""
    docs = np.array([0, 1, 2, 3, 4, 0, 1, 2], dtype=np.int32)
    keys = np.array([0, 4, 8, 12, 16, 1, 5, 9], dtype=np.int32)
    ps = np.full(8, 4.0, dtype=np.float64)
    rs = np.full(8, 1.0, dtype=np.float64)
    cache_keys = np.array([0, 4, 8, 12], dtype=np.int32)
    evaluate_direct_ring_jit(docs, keys, ps, rs, 0, 8, cache_keys, 16, 4)
    evaluate_candidates_jit(docs, keys, ps, rs, cache_keys, 16, 4)


def benchmark_optimizer_overhead(
    n_iters: int = 200,
    window_size: int = 512,
    semantic_cap: int = 16,
    prefix_cap: int = 4,
) -> dict[str, float]:
    """Benchmark Numba-compiled vs pure-Python counterfactual replay overhead."""
    rng = np.random.default_rng(42)
    docs = rng.integers(0, 8, size=window_size, dtype=np.int32)
    qs = rng.integers(0, 4, size=window_size, dtype=np.int32)
    keys = (docs * 4 + qs).astype(np.int32)
    ps = np.full(window_size, 4.0, dtype=np.float64)
    rs = np.full(window_size, 1.0, dtype=np.float64)
    cache_keys = np.arange(semantic_cap, dtype=np.int32)
    cand_key = int(semantic_cap)

    # Warm up JIT
    evaluate_candidates_jit(docs, keys, ps, rs, cache_keys, cand_key, prefix_cap)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        evaluate_candidates_jit(docs, keys, ps, rs, cache_keys, cand_key, prefix_cap)
    jit_sec = time.perf_counter() - t0

    docs_py = docs.tolist()
    keys_py = keys.tolist()
    ps_py = ps.tolist()
    rs_py = rs.tolist()
    cache_py = cache_keys.tolist()

    py_iters = min(30, n_iters)
    t1 = time.perf_counter()
    for _ in range(py_iters):
        evaluate_candidates_python(docs_py, keys_py, ps_py, rs_py, cache_py, cand_key, prefix_cap)
    py_sec = time.perf_counter() - t1

    return {
        "window_size": float(window_size),
        "semantic_cap": float(semantic_cap),
        "prefix_cap": float(prefix_cap),
        "jit_us_per_decision": (jit_sec / n_iters) * 1e6,
        "python_ms_per_decision": (py_sec / py_iters) * 1e3,
        "speedup_factor": ((py_sec / py_iters) / (jit_sec / n_iters)),
    }


def compute_paired_stats(
    df: pd.DataFrame,
    focal_policy: str = "counterfactual_full",
    metric: str = "total_cost",
) -> pd.DataFrame:
    """Compute paired statistical comparisons of focal_policy vs every other policy per workload."""
    rows = []
    for wl in WORKLOADS:
        sub = df[df["workload_name"] == wl]
        focal = sub[sub["policy_name"] == focal_policy].sort_values("seed")
        f_vals = focal[metric].to_numpy(dtype=np.float64)

        for other in POLICIES:
            if other == focal_policy:
                continue
            comp = sub[sub["policy_name"] == other].sort_values("seed")
            o_vals = comp[metric].to_numpy(dtype=np.float64)
            assert np.array_equal(focal["seed"].to_numpy(), comp["seed"].to_numpy())

            diff = o_vals - f_vals  # Positive = focal_policy has lower cost (better)
            n = len(diff)
            mean_diff = float(np.mean(diff))
            sd_diff = float(np.std(diff, ddof=1))
            se_diff = sd_diff / np.sqrt(n)
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            ci_low = mean_diff - t_crit * se_diff
            ci_high = mean_diff + t_crit * se_diff
            pct_red = float((mean_diff / np.mean(o_vals)) * 100.0) if np.mean(o_vals) > 0 else 0.0
            cohen_d = float(mean_diff / sd_diff) if sd_diff > 1e-12 else 0.0

            if sd_diff > 1e-12:
                t_stat, t_p = stats.ttest_rel(o_vals, f_vals)
                try:
                    w_stat, w_p = stats.wilcoxon(o_vals, f_vals)
                except ValueError:
                    w_stat, w_p = 0.0, 1.0
            else:
                t_stat, t_p = 0.0, 1.0
                w_stat, w_p = 0.0, 1.0

            wins = int(np.sum(f_vals < o_vals))
            rows.append(
                {
                    "workload": wl,
                    "baseline": other,
                    "focal_mean": float(np.mean(f_vals)),
                    "baseline_mean": float(np.mean(o_vals)),
                    "mean_cost_saved": mean_diff,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "pct_reduction": pct_red,
                    "cohens_d": cohen_d,
                    "t_stat": float(t_stat),
                    "t_pvalue": float(t_p),
                    "wilcoxon_pvalue": float(w_p),
                    "focal_wins": wins,
                    "n_seeds": n,
                }
            )
    return pd.DataFrame(rows)


def run_main_exp2(
    n_seeds: int = 30,
    n_requests: int = 10000,
    warmup: int = 2000,
    window_size: int = 512,
    semantic_cap: int = 16,
    prefix_cap: int = 4,
    cost_model: CostModel | None = None,
    base_seed: int = 2000,
) -> pd.DataFrame:
    """Run the full 5-workload x 9-policy x 30-seed Experiment 2 matrix."""
    cm = cost_model or CostModel(prefix_cost_P=4.0, base_cost_R=1.0)
    rows: list[dict[str, Any]] = []

    for wl in WORKLOADS:
        print(f"  Running main Exp 2 workload: {wl} ({n_seeds} seeds)...", flush=True)
        for s_idx in range(n_seeds):
            seed = base_seed + s_idx
            reqs = generate_exp2_workload(
                workload_name=wl,
                n_requests=n_requests,
                n_docs=8,
                questions_per_doc=4,
                unique_prob=0.20,
                seed=seed,
                prefix_cost=cm.prefix_cost_P,
                base_cost=cm.base_cost_R,
            )
            for pname in POLICIES:
                policy_cls = POLICY_REGISTRY[pname]
                policy = policy_cls(
                    semantic_cap=semantic_cap,
                    prefix_cap=prefix_cap,
                    window_size=window_size,
                    seed=seed + 777,
                )
                res = run_online_simulation(
                    requests=reqs,
                    policy=policy,
                    prefix_cap=prefix_cap,
                    warmup=warmup,
                    cost_model=cm,
                    record_trace_every=0,
                    workload_name=wl,
                    seed=seed,
                )
                d = asdict(res)
                d.pop("trace", None)
                rows.append(d)
    return pd.DataFrame(rows)


def run_cost_ratio_sweep(
    ratios: list[float] | None = None,
    sweep_workloads: list[str] | None = None,
    sweep_policies: list[str] | None = None,
    n_seeds: int = 15,
    n_requests: int = 10000,
    warmup: int = 2000,
    window_size: int = 512,
    semantic_cap: int = 16,
    prefix_cap: int = 4,
    base_seed: int = 5000,
) -> pd.DataFrame:
    """Vary cold prefix cost ratio P/R from 1 to 16."""
    ratios = ratios or [1.0, 2.0, 4.0, 8.0, 16.0]
    sweep_workloads = sweep_workloads or ["uniform", "changing_popularity", "predictable_sequences"]
    sweep_policies = sweep_policies or [
        "lfu",
        "prefix_aware_baseline",
        "static_concentration",
        "counterfactual_direct",
        "counterfactual_full",
    ]
    rows: list[dict[str, Any]] = []
    for wl in sweep_workloads:
        print(f"  Running P/R sweep: {wl} ({n_seeds} seeds x {len(ratios)} ratios)...", flush=True)
        for ratio in ratios:
            cm = CostModel(prefix_cost_P=ratio, base_cost_R=1.0)
            for s_idx in range(n_seeds):
                seed = base_seed + s_idx
                reqs = generate_exp2_workload(
                    workload_name=wl,
                    n_requests=n_requests,
                    n_docs=8,
                    questions_per_doc=4,
                    unique_prob=0.20,
                    seed=seed,
                    prefix_cost=cm.prefix_cost_P,
                    base_cost=cm.base_cost_R,
                )
                for pname in sweep_policies:
                    policy = POLICY_REGISTRY[pname](
                        semantic_cap=semantic_cap,
                        prefix_cap=prefix_cap,
                        window_size=window_size,
                        seed=seed + 777,
                    )
                    res = run_online_simulation(
                        requests=reqs,
                        policy=policy,
                        prefix_cap=prefix_cap,
                        warmup=warmup,
                        cost_model=cm,
                        workload_name=wl,
                        seed=seed,
                    )
                    rows.append(
                        {
                            "workload": wl,
                            "P_over_R": ratio,
                            "policy": pname,
                            "seed": seed,
                            "total_cost": res.total_cost,
                            "prefix_misses": res.prefix_misses,
                            "llm_calls": res.llm_calls,
                            "semantic_hit_rate": res.semantic_hit_rate,
                            "hhi": res.mean_doc_concentration_hhi,
                        }
                    )
    return pd.DataFrame(rows)


def run_chronological_traces(
    trace_workloads: list[str] | None = None,
    trace_policies: list[str] | None = None,
    seed: int = 2000,
    n_requests: int = 10000,
    bucket_size: int = 200,
    window_size: int = 512,
    semantic_cap: int = 16,
    prefix_cap: int = 4,
) -> pd.DataFrame:
    """Capture chronological trajectory (cost, prefix misses, HHI) over time."""
    trace_workloads = trace_workloads or ["uniform", "changing_popularity", "predictable_sequences"]
    trace_policies = trace_policies or [
        "lfu",
        "static_concentration",
        "counterfactual_direct",
        "counterfactual_full",
    ]
    cm = CostModel(prefix_cost_P=4.0, base_cost_R=1.0)
    rows: list[dict[str, Any]] = []
    for wl in trace_workloads:
        reqs = generate_exp2_workload(
            workload_name=wl,
            n_requests=n_requests,
            n_docs=8,
            questions_per_doc=4,
            unique_prob=0.20,
            seed=seed,
            prefix_cost=cm.prefix_cost_P,
            base_cost=cm.base_cost_R,
        )
        for pname in trace_policies:
            policy = POLICY_REGISTRY[pname](
                semantic_cap=semantic_cap,
                prefix_cap=prefix_cap,
                window_size=window_size,
                seed=seed + 777,
            )
            res = run_online_simulation(
                requests=reqs,
                policy=policy,
                prefix_cap=prefix_cap,
                warmup=2000,
                cost_model=cm,
                record_trace_every=bucket_size,
                workload_name=wl,
                seed=seed,
            )
            for pt in res.trace:
                pt_row = dict(pt)
                pt_row["workload"] = wl
                pt_row["policy"] = pname
                rows.append(pt_row)
    return pd.DataFrame(rows)


def run_all_exp2(output_dir: Path | str = "results", resume_main: bool = False) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    warmup_jit()
    t_start = time.perf_counter()

    overhead = benchmark_optimizer_overhead()
    main_csv = out / "exp2_main_trials.csv"
    if resume_main and main_csv.exists():
        main_df = pd.read_csv(main_csv)
    else:
        main_df = run_main_exp2()
        main_df.to_csv(main_csv, index=False)

    # Summary table with 95% CIs
    agg_rows = []
    for wl in WORKLOADS:
        for pname in POLICIES:
            sub = main_df[(main_df["workload_name"] == wl) & (main_df["policy_name"] == pname)]
            n = len(sub)
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            cost_mean = float(sub["total_cost"].mean())
            cost_ci = t_crit * float(sub["total_cost"].std(ddof=1)) / np.sqrt(n)
            agg_rows.append(
                {
                    "workload": wl,
                    "policy": pname,
                    "total_cost_mean": cost_mean,
                    "total_cost_ci95": cost_ci,
                    "prefix_misses_mean": float(sub["prefix_misses"].mean()),
                    "llm_calls_mean": float(sub["llm_calls"].mean()),
                    "semantic_hit_rate_pct": float(sub["semantic_hit_rate"].mean() * 100.0),
                    "prefix_hit_rate_pct": float(sub["prefix_hit_rate"].mean() * 100.0),
                    "hhi_mean": float(sub["mean_doc_concentration_hhi"].mean()),
                    "swaps_mean": float(sub["swaps_made"].mean()),
                    "us_per_decision_mean": float(sub["us_per_decision"].mean()),
                }
            )
    summary_df = pd.DataFrame(agg_rows)
    summary_df.to_csv(out / "exp2_summary.csv", index=False)

    paired_df = compute_paired_stats(main_df, focal_policy="counterfactual_full", metric="total_cost")
    paired_df.to_csv(out / "exp2_paired_stats.csv", index=False)

    sweep_df = run_cost_ratio_sweep()
    sweep_df.to_csv(out / "exp2_cost_ratio_sweep.csv", index=False)

    traces_df = run_chronological_traces()
    traces_df.to_csv(out / "exp2_traces.csv", index=False)

    elapsed = time.perf_counter() - t_start
    meta = {
        "elapsed_seconds": elapsed,
        "overhead_benchmark": overhead,
        "ablation_version_B_vs_A": paired_df[paired_df["baseline"] == "counterfactual_direct"].to_dict(
            orient="records"
        ),
    }
    (out / "exp2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    import sys
    out_dir = Path(__file__).resolve().parent.parent / "results"
    meta = run_all_exp2(out_dir, resume_main=("--resume" in sys.argv))
    print(f"Completed Experiment 2 in {meta['elapsed_seconds']:.1f}s")
    print("Optimizer overhead:", meta["overhead_benchmark"])
    print("\n=== Summary: Mean Total Compute Cost (8,000 evaluated requests, 30 seeds, P=4, R=1) ===")
    sdf = pd.read_csv(out_dir / "exp2_summary.csv")
    piv = sdf.pivot(index="policy", columns="workload", values="total_cost_mean").loc[POLICIES, WORKLOADS]
    print(piv.round(1).to_string())
    print("\n=== Critical Ablation: Version B (Direct+Indirect) vs Version A (Direct only) ===")
    pdf = pd.read_csv(out_dir / "exp2_paired_stats.csv")
    ab = pdf[pdf["baseline"] == "counterfactual_direct"][
        ["workload", "baseline_mean", "focal_mean", "pct_reduction", "cohens_d", "t_pvalue", "wilcoxon_pvalue", "focal_wins"]
    ]
    print(ab.to_string(index=False))
