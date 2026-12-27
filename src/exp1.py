"""Experiment 1: Establish the phenomenon and verify the Section 6 mathematical example."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .models import CostModel, simulate_fixed_semantic_cache
from .workloads import generate_exp1_requests, make_section6_example


def verify_section6_math_example() -> dict[str, Any]:
    """Verify the 13-request mathematical counterexample from Section 6."""
    requests, key_x, key_y = make_section6_example(prefix_cost=4.0, base_cost=1.0)
    res_x = simulate_fixed_semantic_cache(requests, {key_x}, prefix_cap=1)
    res_y = simulate_fixed_semantic_cache(requests, {key_y}, prefix_cap=1)

    assert int(res_x["total_requests"]) == 13
    assert int(res_x["semantic_hits"]) == 2
    assert int(res_x["llm_calls"]) == 11
    assert int(res_x["prefix_misses"]) == 9

    assert int(res_y["total_requests"]) == 13
    assert int(res_y["semantic_hits"]) == 3
    assert int(res_y["llm_calls"]) == 10
    assert int(res_y["prefix_misses"]) == 10

    # Verify algebraic crossover P > R across multiple ratios
    crossover_checks = []
    for p, r in [(0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (4.0, 1.0), (8.0, 1.0)]:
        reqs_pr, kx, ky = make_section6_example(prefix_cost=p, base_cost=r)
        cx = simulate_fixed_semantic_cache(reqs_pr, {kx}, prefix_cap=1, cost_model=CostModel(p, r))["total_cost"]
        cy = simulate_fixed_semantic_cache(reqs_pr, {ky}, prefix_cap=1, cost_model=CostModel(p, r))["total_cost"]
        assert abs(cx - (9 * p + 11 * r)) < 1e-9
        assert abs(cy - (10 * p + 10 * r)) < 1e-9
        crossover_checks.append({"P": p, "R": r, "C_X": cx, "C_Y": cy, "X_beats_Y": cx < cy})

    return {
        "cache_X": res_x,
        "cache_Y": res_y,
        "crossover_checks": crossover_checks,
    }


def make_exp1_placements(
    n_docs: int = 8,
    questions_per_doc: int = 4,
    semantic_cap: int = 16,
    rng: np.random.Generator | None = None,
) -> dict[str, set[int]]:
    """Construct Distributed, Random, and Concentrated semantic cache placements."""
    rng = rng or np.random.default_rng(0)
    per_doc_dist = semantic_cap // n_docs
    distributed = {
        d * questions_per_doc + q
        for d in range(n_docs)
        for q in range(per_doc_dist)
    }

    n_conc_docs = semantic_cap // questions_per_doc
    concentrated = {
        d * questions_per_doc + q
        for d in range(n_conc_docs)
        for q in range(questions_per_doc)
    }

    all_recurring = np.arange(n_docs * questions_per_doc)
    rand_keys = rng.choice(all_recurring, size=semantic_cap, replace=False)
    random_set = {int(k) for k in rand_keys}

    return {
        "Distributed": distributed,
        "Random": random_set,
        "Concentrated": concentrated,
    }


def run_exp1_condition(
    n_trials: int = 100,
    n_requests: int = 4000,
    n_docs: int = 8,
    questions_per_doc: int = 4,
    semantic_cap: int = 16,
    prefix_cap: int = 4,
    unique_prob: float = 0.20,
    grouped_by_doc: bool = False,
    cost_model: CostModel | None = None,
    base_seed: int = 1000,
) -> pd.DataFrame:
    """Run n_trials randomized trials comparing Distributed, Random, and Concentrated."""
    cm = cost_model or CostModel(prefix_cost_P=4.0, base_cost_R=1.0)
    rows = []
    for trial in range(n_trials):
        seed = base_seed + trial
        reqs = generate_exp1_requests(
            n_requests=n_requests,
            n_docs=n_docs,
            questions_per_doc=questions_per_doc,
            unique_prob=unique_prob,
            grouped_by_doc=grouped_by_doc,
            seed=seed,
            prefix_cost=cm.prefix_cost_P,
            base_cost=cm.base_cost_R,
        )
        placements = make_exp1_placements(
            n_docs=n_docs,
            questions_per_doc=questions_per_doc,
            semantic_cap=semantic_cap,
            rng=np.random.default_rng(seed + 99999),
        )
        for pname, key_set in placements.items():
            metrics = simulate_fixed_semantic_cache(reqs, key_set, prefix_cap=prefix_cap, cost_model=cm)
            metrics["placement"] = pname
            metrics["trial"] = trial
            rows.append(metrics)
    return pd.DataFrame(rows)


def run_all_exp1(output_dir: Path | str = "results") -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    sec6 = verify_section6_math_example()

    # Main Experiment 1 condition (100 trials)
    main_df = run_exp1_condition(n_trials=100, prefix_cap=4, unique_prob=0.20, grouped_by_doc=False)
    main_df.to_csv(out / "exp1_main_trials.csv", index=False)

    summary = (
        main_df.groupby("placement")[["semantic_hit_rate", "llm_calls", "prefix_misses", "total_cost"]]
        .agg(["mean", "std"])
    )
    dist_misses = float(summary.loc["Distributed", ("prefix_misses", "mean")])
    dist_cost = float(summary.loc["Distributed", ("total_cost", "mean")])

    main_summary: dict[str, dict[str, float]] = {}
    for pname in ["Distributed", "Random", "Concentrated"]:
        pm = float(summary.loc[pname, ("prefix_misses", "mean")])
        tc = float(summary.loc[pname, ("total_cost", "mean")])
        main_summary[pname] = {
            "semantic_hit_rate_pct": float(summary.loc[pname, ("semantic_hit_rate", "mean")] * 100.0),
            "llm_calls_mean": float(summary.loc[pname, ("llm_calls", "mean")]),
            "prefix_misses_mean": pm,
            "prefix_misses_std": float(summary.loc[pname, ("prefix_misses", "std")]),
            "prefix_miss_reduction_pct": (1.0 - pm / dist_misses) * 100.0 if dist_misses > 0 else 0.0,
            "total_cost_mean": tc,
            "total_cost_reduction_pct": (1.0 - tc / dist_cost) * 100.0 if dist_cost > 0 else 0.0,
        }

    # Sensitivity conditions from the research protocol
    sensitivity_specs = [
        ("Capacity of 2 documents", {"prefix_cap": 2, "unique_prob": 0.20, "grouped_by_doc": False}),
        ("Capacity of 4 documents", {"prefix_cap": 4, "unique_prob": 0.20, "grouped_by_doc": False}),
        ("Capacity of 8 documents", {"prefix_cap": 8, "unique_prob": 0.20, "grouped_by_doc": False}),
        ("Requests grouped by document", {"prefix_cap": 4, "unique_prob": 0.20, "grouped_by_doc": True}),
        ("50% nonrecurring questions", {"prefix_cap": 4, "unique_prob": 0.50, "grouped_by_doc": False}),
    ]
    sens_rows = []
    for label, kwargs in sensitivity_specs:
        sdf = run_exp1_condition(n_trials=100, **kwargs)
        dm = float(sdf[sdf["placement"] == "Distributed"]["prefix_misses"].mean())
        cm_val = float(sdf[sdf["placement"] == "Concentrated"]["prefix_misses"].mean())
        dc = float(sdf[sdf["placement"] == "Distributed"]["total_cost"].mean())
        cc = float(sdf[sdf["placement"] == "Concentrated"]["total_cost"].mean())
        sens_rows.append(
            {
                "condition": label,
                "distributed_misses": dm,
                "concentrated_misses": cm_val,
                "prefix_miss_reduction_pct": (1.0 - cm_val / dm) * 100.0 if dm > 0 else 0.0,
                "cost_reduction_pct": (1.0 - cc / dc) * 100.0 if dc > 0 else 0.0,
            }
        )
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out / "exp1_sensitivity.csv", index=False)

    report = {
        "section6_math_example": sec6,
        "exp1_main": main_summary,
        "exp1_sensitivity": sens_rows,
    }
    (out / "exp1_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_all_exp1(Path(__file__).resolve().parent.parent / "results")
    print("=== Section 6 Verification ===")
    print("Cache X:", res["section6_math_example"]["cache_X"])
    print("Cache Y:", res["section6_math_example"]["cache_Y"])
    print("\n=== Experiment 1 Main (100 trials) ===")
    for k, v in res["exp1_main"].items():
        print(
            f"{k:14s} | hit_rate={v['semantic_hit_rate_pct']:5.2f}% | calls={v['llm_calls_mean']:7.1f} | "
            f"misses={v['prefix_misses_mean']:7.1f} (+/- {v['prefix_misses_std']:4.1f}) | "
            f"miss_red={v['prefix_miss_reduction_pct']:6.2f}% | cost_red={v['total_cost_reduction_pct']:6.2f}%"
        )
    print("\n=== Experiment 1 Sensitivity ===")
    for row in res["exp1_sensitivity"]:
        print(
            f"{row['condition']:30s} | dist={row['distributed_misses']:7.1f} | "
            f"conc={row['concentrated_misses']:7.1f} | miss_red={row['prefix_miss_reduction_pct']:6.2f}% | "
            f"cost_red={row['cost_reduction_pct']:6.2f}%"
        )
