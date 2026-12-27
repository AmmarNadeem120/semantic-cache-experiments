"""Phase 2: Theoretical analysis (Che's LRU approximation & Schur-concavity) + Offline Optimal benchmark."""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .models import CostModel, eval_cache_set_ring_jit, simulate_fixed_semantic_cache
from .workloads import generate_exp1_requests, generate_exp2_workload

WORKLOADS = [
    "uniform",
    "bursty",
    "changing_popularity",
    "predictable_sequences",
    "shuffled_sequences",
]


def che_lru_prefix_miss_rate(doc_miss_probs: np.ndarray, prefix_cap: int) -> tuple[float, float]:
    """Compute Che's characteristic-time LRU miss probability for i.i.d. document access distribution q.

    Solves sum_d (1 - exp(-q_d * T_c)) = prefix_cap for T_c > 0, then returns
    (expected_prefix_miss_rate, T_c) where miss_rate = sum_d q_d * exp(-q_d * T_c).
    """
    q = np.asarray(doc_miss_probs, dtype=np.float64)
    q = q[q > 0]
    if prefix_cap <= 0:
        return 1.0, 0.0
    if prefix_cap >= len(q):
        return 0.0, float("inf")

    q = q / q.sum()

    def f(tc: float) -> float:
        return float(np.sum(1.0 - np.exp(-q * tc)) - prefix_cap)

    hi = 1.0
    while f(hi) < 0:
        hi *= 2.0
    tc = float(brentq(f, 0.0, hi, xtol=1e-12))
    miss_rate = float(np.sum(q * np.exp(-q * tc)))
    return miss_rate, tc


def run_che_validation(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate Che's analytical approximation against Monte Carlo simulation across regimes & concentration levels."""
    n_docs = 8
    q_per_doc = 4
    n_requests = 4000
    n_trials = 40

    # Part A: Distributed vs Concentrated across prefix capacities and unique rates
    rows_a = []
    for pref_cap in [2, 4, 6]:
        for uniq_p in [0.10, 0.20, 0.35, 0.50]:
            for pname in ["Distributed", "Concentrated"]:
                if pname == "Distributed":
                    counts = [2] * n_docs
                    cached = {d * q_per_doc + q for d in range(n_docs) for q in range(2)}
                else:
                    counts = [4, 4, 4, 4, 0, 0, 0, 0]
                    cached = {d * q_per_doc + q for d in range(4) for q in range(q_per_doc)}

                # Exact post-semantic-filter document miss weights
                weights = np.array(
                    [uniq_p + (1.0 - uniq_p) * ((q_per_doc - c) / q_per_doc) for c in counts],
                    dtype=np.float64,
                )
                total_miss_prob = float(weights.mean())
                q_dist = weights / weights.sum()
                pred_miss_rate, tc = che_lru_prefix_miss_rate(q_dist, pref_cap)
                pred_misses = n_requests * total_miss_prob * pred_miss_rate

                sim_misses = []
                for tr in range(n_trials):
                    reqs = generate_exp1_requests(
                        n_requests=n_requests,
                        n_docs=n_docs,
                        questions_per_doc=q_per_doc,
                        unique_prob=uniq_p,
                        seed=7000 + tr,
                    )
                    m = simulate_fixed_semantic_cache(reqs, cached, prefix_cap=pref_cap)
                    sim_misses.append(m["prefix_misses"])

                sim_mean = float(np.mean(sim_misses))
                rel_err_pct = abs(pred_misses - sim_mean) / max(sim_mean, 1.0) * 100.0
                rows_a.append(
                    {
                        "prefix_cap": pref_cap,
                        "unique_prob": uniq_p,
                        "placement": pname,
                        "che_predicted_misses": pred_misses,
                        "simulated_misses_mean": sim_mean,
                        "simulated_misses_std": float(np.std(sim_misses, ddof=1)),
                        "abs_rel_error_pct": rel_err_pct,
                        "che_Tc": tc,
                    }
                )
    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(output_dir / "phase2_che_validation.csv", index=False)

    # Part B: Schur-concavity majorization ladder from Distributed (2,2,2,2,2,2,2,2) to Concentrated (4,4,4,4,0,0,0,0)
    ladder = [
        ("Distributed (2x8)", [2, 2, 2, 2, 2, 2, 2, 2]),
        ("Step 1 (3,3,2,2,2,2,1,1)", [3, 3, 2, 2, 2, 2, 1, 1]),
        ("Step 2 (3,3,3,3,1,1,1,1)", [3, 3, 3, 3, 1, 1, 1, 1]),
        ("Step 3 (4,4,3,3,1,1,0,0)", [4, 4, 3, 3, 1, 1, 0, 0]),
        ("Concentrated (4x4)", [4, 4, 4, 4, 0, 0, 0, 0]),
    ]
    rows_b = []
    uniq_p = 0.20
    for label, counts in ladder:
        cached = {d * q_per_doc + q for d, c in enumerate(counts) for q in range(c)}
        weights = np.array([uniq_p + (1.0 - uniq_p) * ((q_per_doc - c) / q_per_doc) for c in counts], dtype=np.float64)
        q_dist = weights / weights.sum()
        hhi = float(np.sum((np.array(counts) / sum(counts)) ** 2))
        pred_mr, _ = che_lru_prefix_miss_rate(q_dist, 4)
        pred_misses = n_requests * float(weights.mean()) * pred_mr

        sim_vals = []
        for tr in range(n_trials):
            reqs = generate_exp1_requests(n_requests=n_requests, unique_prob=uniq_p, seed=7500 + tr)
            sim_vals.append(simulate_fixed_semantic_cache(reqs, cached, prefix_cap=4)["prefix_misses"])

        rows_b.append(
            {
                "config": label,
                "hhi": hhi,
                "che_predicted_misses": pred_misses,
                "simulated_misses_mean": float(np.mean(sim_vals)),
                "simulated_misses_std": float(np.std(sim_vals, ddof=1)),
            }
        )
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(output_dir / "phase2_majorization_ladder.csv", index=False)
    return df_a, df_b


def solve_offline_near_optimal(
    eval_docs: np.ndarray,
    eval_keys: np.ndarray,
    eval_P: np.ndarray,
    eval_R: np.ndarray,
    n_docs: int = 8,
    q_per_doc: int = 4,
    semantic_cap: int = 16,
    prefix_cap: int = 4,
) -> dict[str, Any]:
    """Compute a tight offline static optimum S* over the evaluated trace.

    1. Exhaustively evaluates all C(n_docs, semantic_cap // q_per_doc) = 70 full-document placements.
    2. Starts 1-swap coordinate ascent from: best full-doc set, top-4 docs, bottom-4 docs, and offline LFU,
       iterating until exact 1-swap local optimality.
    """
    n_eval = eval_docs.shape[0]
    all_recurring = list(range(n_docs * q_per_doc))

    def eval_set(key_list: list[int]) -> tuple[float, int, int]:
        arr = np.asarray(key_list, dtype=np.int32)
        c, calls, misses = eval_cache_set_ring_jit(
            eval_docs, eval_keys, eval_P, eval_R, 0, n_eval, arr, prefix_cap
        )
        return float(c), int(calls), int(misses)

    # 1. Exact search over all 70 4-document concentrated placements
    best_conc_cost = float("inf")
    best_conc_keys: list[int] = []
    n_conc_docs = semantic_cap // q_per_doc
    for doc_combo in combinations(range(n_docs), n_conc_docs):
        ks = [d * q_per_doc + q for d in doc_combo for q in range(q_per_doc)]
        c, _, _ = eval_set(ks)
        if c < best_conc_cost:
            best_conc_cost = c
            best_conc_keys = ks

    # Offline frequency ranking for additional seeds
    key_freq = {k: int(np.sum(eval_keys == k)) for k in all_recurring}
    lfu_keys = sorted(all_recurring, key=lambda k: key_freq[k], reverse=True)[:semantic_cap]
    doc_freq = {d: int(np.sum(eval_docs == d)) for d in range(n_docs)}
    ranked_docs = sorted(range(n_docs), key=lambda d: doc_freq[d], reverse=True)
    top4_keys = [d * q_per_doc + q for d in ranked_docs[:n_conc_docs] for q in range(q_per_doc)]
    bot4_keys = [d * q_per_doc + q for d in ranked_docs[-n_conc_docs:] for q in range(q_per_doc)]

    starts = [best_conc_keys, lfu_keys, top4_keys, bot4_keys]
    best_cost = float("inf")
    best_keys: list[int] = []
    best_calls = 0
    best_misses = 0

    for init_keys in starts:
        cur = list(init_keys)
        cur_set = set(cur)
        cur_cost, cur_calls, cur_misses = eval_set(cur)

        # Coordinate ascent (1-swap to exact local optimality)
        improved = True
        while improved:
            improved = False
            outside = [k for k in all_recurring if k not in cur_set]
            best_swap = None
            best_swap_res = (cur_cost, cur_calls, cur_misses)
            for out_idx in range(len(cur)):
                for in_k in outside:
                    cand = list(cur)
                    cand[out_idx] = in_k
                    c, calls, misses = eval_set(cand)
                    if c < best_swap_res[0] - 1e-9:
                        best_swap_res = (c, calls, misses)
                        best_swap = (out_idx, in_k)
            if best_swap is not None:
                out_idx, in_k = best_swap
                cur_set.remove(cur[out_idx])
                cur[out_idx] = in_k
                cur_set.add(in_k)
                cur_cost, cur_calls, cur_misses = best_swap_res
                improved = True

        if cur_cost < best_cost:
            best_cost, best_calls, best_misses = cur_cost, cur_calls, cur_misses
            best_keys = list(cur)

    doc_counts: dict[int, int] = {}
    for k in best_keys:
        d = k // q_per_doc
        doc_counts[d] = doc_counts.get(d, 0) + 1
    hhi = sum((c / semantic_cap) ** 2 for c in doc_counts.values())

    return {
        "offline_opt_cost": best_cost,
        "offline_best_conc_cost": best_conc_cost,
        "offline_opt_calls": best_calls,
        "offline_opt_misses": best_misses,
        "offline_opt_hr_pct": (1.0 - best_calls / n_eval) * 100.0,
        "offline_opt_hhi": hhi,
    }


def run_offline_oracle_suite(
    output_dir: Path,
    n_seeds: int = 30,
    base_seed: int = 2000,
    prefix_cost: float = 4.0,
    base_cost: float = 1.0,
) -> pd.DataFrame:
    rows = []
    for wl in WORKLOADS:
        print(f"  Solving offline benchmark: {wl} ({n_seeds} seeds)...", flush=True)
        for i in range(n_seeds):
            seed = base_seed + i
            reqs = generate_exp2_workload(
                workload_name=wl,
                n_requests=10000,
                seed=seed,
                prefix_cost=prefix_cost,
                base_cost=base_cost,
            )
            eval_reqs = reqs[2000:]
            docs = np.array([r.document_id for r in eval_reqs], dtype=np.int32)
            keys = np.array([r.key_id for r in eval_reqs], dtype=np.int32)
            ps = np.array([r.prefix_cost for r in eval_reqs], dtype=np.float64)
            rs = np.array([r.base_cost for r in eval_reqs], dtype=np.float64)
            sol = solve_offline_near_optimal(docs, keys, ps, rs)
            sol["workload"] = wl
            sol["seed"] = seed
            rows.append(sol)
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "phase2_offline_oracle.csv", index=False)
    return df


def run_all_phase2(output_dir: Path | str = "results") -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df_che, df_lad = run_che_validation(out)
    df_oracle = run_offline_oracle_suite(out)
    summary = {
        "che_mean_abs_rel_error_pct": float(df_che["abs_rel_error_pct"].mean()),
        "che_max_abs_rel_error_pct": float(df_che["abs_rel_error_pct"].max()),
        "oracle_by_workload": (
            df_oracle.groupby("workload")[
                ["offline_opt_cost", "offline_best_conc_cost", "offline_opt_misses", "offline_opt_hr_pct", "offline_opt_hhi"]
            ]
            .mean()
            .round(2)
            .to_dict(orient="index")
        ),
    }
    (out / "phase2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_all_phase2(Path(__file__).resolve().parent.parent / "results")
    print("=== Phase 2: Che's Analytical LRU Approximation ===")
    print(f"Mean abs rel error: {res['che_mean_abs_rel_error_pct']:.2f}% | Max: {res['che_max_abs_rel_error_pct']:.2f}%")
    print("\n=== Phase 2: Offline Near-Optimal Benchmark (30 seeds, P=4, R=1) ===")
    for wl, vals in res["oracle_by_workload"].items():
        print(
            f"{wl:22s} | opt_cost={vals['offline_opt_cost']:7.1f} | best_conc={vals['offline_best_conc_cost']:7.1f} | "
            f"misses={vals['offline_opt_misses']:6.1f} | hr={vals['offline_opt_hr_pct']:5.1f}% | hhi={vals['offline_opt_hhi']:.3f}"
        )
