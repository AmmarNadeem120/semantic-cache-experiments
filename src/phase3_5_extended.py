"""Phases 3 & 5: Matched-window progressive ablation (Ver A -> B -> C), CoverCache,
heterogeneous Qasper-like costs, scale sweep (16/32 docs), and async optimizer Pareto curve."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .models import CostModel, Request, eval_cache_set_ring_jit, evaluate_direct_ring_jit, evaluate_full_ring_jit
from .policies import (
    BaseSemanticPolicy,
    CoordinatedCounterfactualPolicy,
    POLICY_REGISTRY,
    run_online_simulation,
)
from .workloads import generate_exp2_workload

WORKLOADS = [
    "uniform",
    "bursty",
    "changing_popularity",
    "predictable_sequences",
    "shuffled_sequences",
]


def warmup_all_jit() -> None:
    docs = np.array([0, 1, 2, 3, 4, 0, 1, 2], dtype=np.int32)
    keys = np.array([0, 4, 8, 12, 16, 1, 5, 9], dtype=np.int32)
    ps = np.full(8, 4.0, dtype=np.float64)
    rs = np.full(8, 1.0, dtype=np.float64)
    ck = np.array([0, 4, 8, 12], dtype=np.int32)
    evaluate_direct_ring_jit(docs, keys, ps, rs, 0, 8, ck, 16, 4)
    evaluate_full_ring_jit(docs, keys, ps, rs, 0, 8, ck, 16, 4)
    eval_cache_set_ring_jit(docs, keys, ps, rs, 0, 8, ck, 4)


def make_policy(tag: str, semantic_cap: int, prefix_cap: int, window_size: int, seed: int, eval_interval: int = 1) -> BaseSemanticPolicy:
    if tag == "counterfactual_reg_noblk":
        pol = CoordinatedCounterfactualPolicy(
            semantic_cap=semantic_cap,
            prefix_cap=prefix_cap,
            window_size=window_size,
            seed=seed,
            margin_p_mult=2.0,
            enable_block_swaps=False,
            require_recent_nonharm=True,
            eval_interval=eval_interval,
        )
        pol.name = "counterfactual_reg_noblk"
        return pol
    if tag == "counterfactual_coordinated":
        return CoordinatedCounterfactualPolicy(
            semantic_cap=semantic_cap,
            prefix_cap=prefix_cap,
            window_size=window_size,
            seed=seed,
            margin_p_mult=1.0,
            enable_block_swaps=False,
            require_recent_nonharm=False,
            eval_interval=eval_interval,
        )
    if tag == "counterfactual_direct":
        return POLICY_REGISTRY[tag](
            semantic_cap=semantic_cap,
            prefix_cap=prefix_cap,
            window_size=window_size,
            seed=seed,
            eval_interval=eval_interval,
        )
    return POLICY_REGISTRY[tag](
        semantic_cap=semantic_cap,
        prefix_cap=prefix_cap,
        window_size=window_size,
        seed=seed,
    )


def run_matched_window_ablation(
    output_dir: Path,
    n_seeds: int = 30,
    window_size: int = 1024,
    base_seed: int = 2000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fair matched-window (W=1024) benchmark across all 5 workloads x 30 seeds."""
    tags = [
        "lfu",
        "covercache",
        "prefix_aware_baseline",
        "static_concentration",
        "counterfactual_direct",
        "counterfactual_full",
        "counterfactual_reg_noblk",
        "counterfactual_coordinated",
    ]
    cm = CostModel(4.0, 1.0)
    rows = []
    for wl in WORKLOADS:
        print(f"  [Matched W={window_size}] {wl} ({n_seeds} seeds)...", flush=True)
        for i in range(n_seeds):
            seed = base_seed + i
            reqs = generate_exp2_workload(wl, n_requests=10000, seed=seed, prefix_cost=4.0, base_cost=1.0)
            for tag in tags:
                pol = make_policy(tag, semantic_cap=16, prefix_cap=4, window_size=window_size, seed=seed + 777)
                res = run_online_simulation(reqs, pol, prefix_cap=4, warmup=2000, cost_model=cm, workload_name=wl, seed=seed)
                d = asdict(res)
                d.pop("trace", None)
                rows.append(d)

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "phase3_matched_window_trials.csv", index=False)

    # Paired stats: Version C (counterfactual_coordinated) vs every other policy
    stat_rows = []
    for wl in WORKLOADS:
        sub = df[df["workload_name"] == wl]
        focal = sub[sub["policy_name"] == "counterfactual_coordinated"].sort_values("seed")
        f_vals = focal["total_cost"].to_numpy(dtype=np.float64)
        for other in tags:
            if other == "counterfactual_coordinated":
                continue
            comp = sub[sub["policy_name"] == other].sort_values("seed")
            o_vals = comp["total_cost"].to_numpy(dtype=np.float64)
            diff = o_vals - f_vals
            n = len(diff)
            md = float(np.mean(diff))
            sd = float(np.std(diff, ddof=1))
            se = sd / np.sqrt(n)
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            t_stat, t_p = stats.ttest_rel(o_vals, f_vals) if sd > 1e-12 else (0.0, 1.0)
            try:
                _, w_p = stats.wilcoxon(o_vals, f_vals) if sd > 1e-12 else (0.0, 1.0)
            except ValueError:
                w_p = 1.0
            stat_rows.append(
                {
                    "workload": wl,
                    "baseline": other,
                    "verC_mean": float(np.mean(f_vals)),
                    "baseline_mean": float(np.mean(o_vals)),
                    "mean_saved": md,
                    "ci95_low": md - t_crit * se,
                    "ci95_high": md + t_crit * se,
                    "pct_reduction": (md / float(np.mean(o_vals))) * 100.0,
                    "cohens_d": (md / sd) if sd > 1e-12 else 0.0,
                    "t_pvalue": float(t_p),
                    "wilcoxon_pvalue": float(w_p),
                    "verC_wins": int(np.sum(f_vals < o_vals)),
                    "n_seeds": n,
                }
            )
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(output_dir / "phase3_matched_window_stats.csv", index=False)
    return df, stat_df


def assign_heterogeneous_costs(reqs: list[Request], seed: int) -> list[Request]:
    """Assign realistic Qasper-like heterogeneous paper lengths (1.5k..12k tokens) and answer lengths."""
    rng = np.random.default_rng(seed + 4242)
    doc_p_table = np.array([1.5, 2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 12.0], dtype=np.float64)
    rng.shuffle(doc_p_table)  # Randomize which docs are long vs short per seed
    q_r_table = np.array([0.6, 1.0, 1.4, 2.0], dtype=np.float64)

    out: list[Request] = []
    for r in reqs:
        p = float(doc_p_table[r.document_id % len(doc_p_table)])
        base_r = float(q_r_table[r.question_id % len(q_r_table)]) if r.question_id >= 0 else float(rng.choice(q_r_table))
        out.append(
            Request(
                document_id=r.document_id,
                question_id=r.question_id,
                key_id=r.key_id,
                input_tokens=int(p * 1024),
                output_tokens=int(base_r * 120),
                timestamp=r.timestamp,
                is_unique=r.is_unique,
                prefix_cost=p,
                base_cost=base_r,
            )
        )
    return out


def run_heterogeneous_qasper_like(output_dir: Path, n_seeds: int = 20, base_seed: int = 8000) -> pd.DataFrame:
    """Evaluate policies when document lengths (1.5x..12x) and output costs vary realistically."""
    wls = ["uniform", "changing_popularity", "predictable_sequences"]
    tags = [
        "lfu",
        "cost_aware",
        "covercache",
        "prefix_aware_baseline",
        "static_concentration",
        "counterfactual_direct",
        "counterfactual_coordinated",
    ]
    rows = []
    for wl in wls:
        print(f"  [Heterogeneous costs] {wl} ({n_seeds} seeds)...", flush=True)
        for i in range(n_seeds):
            seed = base_seed + i
            raw = generate_exp2_workload(wl, n_requests=10000, seed=seed)
            reqs = assign_heterogeneous_costs(raw, seed=seed)
            for tag in tags:
                pol = make_policy(tag, semantic_cap=16, prefix_cap=4, window_size=1024, seed=seed + 777)
                res = run_online_simulation(reqs, pol, prefix_cap=4, warmup=2000, cost_model=CostModel(), workload_name=wl, seed=seed)
                rows.append(
                    {
                        "workload": wl,
                        "policy": tag,
                        "seed": seed,
                        "total_cost": res.total_cost,
                        "prefix_misses": res.prefix_misses,
                        "llm_calls": res.llm_calls,
                        "semantic_hit_rate": res.semantic_hit_rate,
                        "hhi": res.mean_doc_concentration_hhi,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "phase5_heterogeneous_costs.csv", index=False)
    return df


def run_scale_sweep(output_dir: Path, n_seeds: int = 10, base_seed: int = 9000) -> pd.DataFrame:
    """Test scalability beyond 8 documents: 16 docs (sem=32, pref=8) and 32 docs (sem=64, pref=12)."""
    configs = [
        ("8_docs_sem16_pref4", 8, 4, 16, 4, 10000, 1024, 1),
        ("16_docs_sem32_pref8", 16, 4, 32, 8, 12000, 1536, 4),
        ("32_docs_sem64_pref12", 32, 4, 64, 12, 16000, 2048, 8),
    ]
    tags = ["lfu", "covercache", "static_concentration", "counterfactual_direct", "counterfactual_coordinated"]
    cm = CostModel(4.0, 1.0)
    rows = []
    for label, n_docs, q_pd, sem_cap, pref_cap, n_req, win_sz, interval in configs:
        print(f"  [Scale sweep] {label} ({n_seeds} seeds)...", flush=True)
        warmup = n_req // 4
        for i in range(n_seeds):
            seed = base_seed + i
            reqs = generate_exp2_workload(
                "uniform", n_requests=n_req, n_docs=n_docs, questions_per_doc=q_pd, seed=seed
            )
            for tag in tags:
                pol = make_policy(tag, sem_cap, pref_cap, win_sz, seed + 777, eval_interval=interval)
                res = run_online_simulation(reqs, pol, prefix_cap=pref_cap, warmup=warmup, cost_model=cm, workload_name=label, seed=seed)
                rows.append(
                    {
                        "scale_config": label,
                        "n_docs": n_docs,
                        "semantic_cap": sem_cap,
                        "prefix_cap": pref_cap,
                        "policy": tag,
                        "seed": seed,
                        "cost_per_req": res.total_cost / res.eval_requests,
                        "prefix_miss_rate": res.prefix_misses / max(1, res.llm_calls),
                        "semantic_hit_rate": res.semantic_hit_rate,
                        "optimizer_time_ms": res.optimizer_time_ms,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "phase5_scale_sweep.csv", index=False)
    return df


def run_async_interval_pareto(output_dir: Path, n_seeds: int = 15, base_seed: int = 9500) -> pd.DataFrame:
    """Measure cost vs CPU overhead as counterfactual optimizer runs every T misses (async simulation)."""
    intervals = [1, 2, 5, 10, 25]
    wls = ["uniform", "predictable_sequences"]
    cm = CostModel(4.0, 1.0)
    rows = []
    for wl in wls:
        print(f"  [Async Pareto] {wl} ({n_seeds} seeds x {len(intervals)} intervals)...", flush=True)
        for i in range(n_seeds):
            seed = base_seed + i
            reqs = generate_exp2_workload(wl, n_requests=10000, seed=seed)
            for interval in intervals:
                pol = CoordinatedCounterfactualPolicy(
                    semantic_cap=16, prefix_cap=4, window_size=1024, seed=seed + 777, eval_interval=interval
                )
                res = run_online_simulation(reqs, pol, prefix_cap=4, warmup=2000, cost_model=cm, workload_name=wl, seed=seed)
                rows.append(
                    {
                        "workload": wl,
                        "eval_interval": interval,
                        "seed": seed,
                        "total_cost": res.total_cost,
                        "prefix_misses": res.prefix_misses,
                        "optimizer_total_ms": res.optimizer_time_ms,
                        "decisions_made": res.decisions_made,
                        "swaps_made": res.swaps_made,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "phase5_async_pareto.csv", index=False)
    return df


def run_all_phase3_5(output_dir: Path | str = "results") -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    warmup_all_jit()
    t0 = time.perf_counter()

    df_match, df_stats = run_matched_window_ablation(out)
    df_het = run_heterogeneous_qasper_like(out)
    df_scale = run_scale_sweep(out)
    df_async = run_async_interval_pareto(out)

    elapsed = time.perf_counter() - t0
    meta = {"elapsed_seconds": elapsed}
    (out / "phase3_5_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "results"
    meta = run_all_phase3_5(out_dir)
    print(f"Completed Phases 3 & 5 in {meta['elapsed_seconds']:.1f}s", flush=True)

    df_m = pd.read_csv(out_dir / "phase3_matched_window_trials.csv")
    print("\n=== Matched-Window (W=1024) Mean Total Cost (30 seeds, P=4, R=1) ===")
    print(df_m.pivot_table(index="policy_name", columns="workload_name", values="total_cost", aggfunc="mean").round(1).to_string())

    df_s = pd.read_csv(out_dir / "phase3_matched_window_stats.csv")
    print("\n=== Version C (Coordinated) vs Version A (Direct, matched W=1024) ===")
    print(
        df_s[df_s["baseline"] == "counterfactual_direct"][
            ["workload", "baseline_mean", "verC_mean", "pct_reduction", "cohens_d", "t_pvalue", "verC_wins"]
        ].to_string(index=False)
    )
