"""Phase 5 Memory-Constraint Sweeps (30 seeds): varying prefix_cap and semantic_cap independently.

Directly strengthens Paper Contribution #4 ('Evaluate the architecture across models, workloads,
and memory constraints') by mapping how Version C behaves under asymmetric semantic vs KV prefix budgets.
"""

from __future__ import annotations

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .models import CostModel
from .policies import CoordinatedCounterfactualPolicy, POLICY_REGISTRY, run_online_simulation
from .workloads import generate_exp2_workload

SWEEP_POLICIES = [
    "lfu",
    "covercache",
    "static_concentration",
    "counterfactual_direct",
    "counterfactual_coordinated",
]

POLICY_META = {
    "lfu": ("LFU", "#3d5a80", "o"),
    "covercache": ("CoverCache", "#e07a5f", "s"),
    "static_concentration": ("Static Conc.", "#8d5b4c", "^"),
    "counterfactual_direct": ("Ver A (Direct)", "#457b9d", "D"),
    "counterfactual_coordinated": ("Ver C (Ours)", "#081c15", "*"),
}


def make_policy(name: str, sem_cap: int, pref_cap: int, window: int, seed: int):
    if name == "counterfactual_coordinated":
        return CoordinatedCounterfactualPolicy(
            semantic_cap=sem_cap,
            prefix_cap=pref_cap,
            window_size=window,
            seed=seed,
            margin_p_mult=1.0,
            enable_block_swaps=False,
            require_recent_nonharm=False,
        )
    return POLICY_REGISTRY[name](semantic_cap=sem_cap, prefix_cap=pref_cap, window_size=window, seed=seed)


def run_memory_sweeps(
    out_dir: Path,
    fig_dir: Path,
    n_seeds: int = 30,
    n_requests: int = 10000,
    warmup: int = 2000,
    window: int = 1024,
) -> None:
    t0 = time.perf_counter()
    cm = CostModel(4.0, 1.0)
    workloads = ["uniform", "predictable_sequences"]

    # Sweep 1: Prefix cache capacity in {2, 3, 4, 6} at fixed semantic_cap=16, n_docs=8
    pref_rows = []
    for wl in workloads:
        for s_idx in range(n_seeds):
            reqs = generate_exp2_workload(wl, n_requests=n_requests, seed=7000 + s_idx)
            for pref_cap in (2, 3, 4, 6):
                for pname in SWEEP_POLICIES:
                    pol = make_policy(pname, sem_cap=16, pref_cap=pref_cap, window=window, seed=777 + s_idx)
                    res = run_online_simulation(reqs, pol, pref_cap, warmup, cm, workload_name=wl, seed=s_idx)
                    pref_rows.append(
                        {
                            "sweep": "prefix_cap",
                            "workload": wl,
                            "prefix_cap": pref_cap,
                            "semantic_cap": 16,
                            "policy": pname,
                            "seed": s_idx,
                            "total_cost": res.total_cost,
                            "prefix_misses": res.prefix_misses,
                            "semantic_hit_rate": res.semantic_hit_rate,
                            "hhi": res.mean_doc_concentration_hhi,
                        }
                    )

    # Sweep 2: Semantic cache capacity in {8, 12, 16, 24} at fixed prefix_cap=4, n_docs=8
    sem_rows = []
    for wl in workloads:
        for s_idx in range(n_seeds):
            reqs = generate_exp2_workload(wl, n_requests=n_requests, seed=7000 + s_idx)
            for sem_cap in (8, 12, 16, 24):
                for pname in SWEEP_POLICIES:
                    pol = make_policy(pname, sem_cap=sem_cap, pref_cap=4, window=window, seed=777 + s_idx)
                    res = run_online_simulation(reqs, pol, 4, warmup, cm, workload_name=wl, seed=s_idx)
                    sem_rows.append(
                        {
                            "sweep": "semantic_cap",
                            "workload": wl,
                            "prefix_cap": 4,
                            "semantic_cap": sem_cap,
                            "policy": pname,
                            "seed": s_idx,
                            "total_cost": res.total_cost,
                            "prefix_misses": res.prefix_misses,
                            "semantic_hit_rate": res.semantic_hit_rate,
                            "hhi": res.mean_doc_concentration_hhi,
                        }
                    )

    df = pd.DataFrame(pref_rows + sem_rows)
    out_csv = out_dir / "phase5_memory_constraints.csv"
    df.to_csv(out_csv, index=False)

    # Paired stats: Ver C vs LFU and Ver A at every (sweep, workload, cap)
    stat_rows = []
    for sweep_name, cap_col in [("prefix_cap", "prefix_cap"), ("semantic_cap", "semantic_cap")]:
        sub_s = df[df["sweep"] == sweep_name]
        for wl in workloads:
            for cap_val in sorted(sub_s[cap_col].unique()):
                c_vals = sub_s[(sub_s["workload"] == wl) & (sub_s[cap_col] == cap_val) & (sub_s["policy"] == "counterfactual_coordinated")].sort_values("seed")["total_cost"].to_numpy()
                for base in ("lfu", "covercache", "static_concentration", "counterfactual_direct"):
                    b_vals = sub_s[(sub_s["workload"] == wl) & (sub_s[cap_col] == cap_val) & (sub_s["policy"] == base)].sort_values("seed")["total_cost"].to_numpy()
                    diff = b_vals - c_vals
                    _, tp = stats.ttest_rel(b_vals, c_vals) if diff.std(ddof=1) > 1e-12 else (0.0, 1.0)
                    stat_rows.append(
                        {
                            "sweep": sweep_name,
                            "workload": wl,
                            "cap_value": int(cap_val),
                            "baseline": base,
                            "verC_mean": float(c_vals.mean()),
                            "baseline_mean": float(b_vals.mean()),
                            "pct_reduction": float(diff.mean() / b_vals.mean() * 100.0),
                            "t_pvalue": float(tp),
                            "verC_wins": int(np.sum(c_vals < b_vals)),
                            "n_seeds": len(c_vals),
                        }
                    )
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(out_dir / "phase5_memory_constraints_stats.csv", index=False)

    # Publication-ready 2x2 figure
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4))
    t_crit = float(stats.t.ppf(0.975, df=n_seeds - 1))

    panels = [
        (0, 0, "prefix_cap", "prefix_cap", "uniform", "Uniform: Varying KV Prefix Cache Capacity (Sem Cap = 16)"),
        (0, 1, "prefix_cap", "prefix_cap", "predictable_sequences", "Predictable Seq.: Varying KV Prefix Capacity (Sem Cap = 16)"),
        (1, 0, "semantic_cap", "semantic_cap", "uniform", "Uniform: Varying Semantic Cache Capacity (Pref Cap = 4)"),
        (1, 1, "semantic_cap", "semantic_cap", "predictable_sequences", "Predictable Seq.: Varying Semantic Capacity (Pref Cap = 4)"),
    ]
    for r, c, sname, col, wl, title in panels:
        ax = axes[r, c]
        sub = df[(df["sweep"] == sname) & (df["workload"] == wl)]
        xs = sorted(sub[col].unique())
        for pname in SWEEP_POLICIES:
            lbl, clr, mk = POLICY_META[pname]
            means, cis = [], []
            for x in xs:
                vals = sub[(sub[col] == x) & (sub["policy"] == pname)]["total_cost"].to_numpy()
                means.append(float(vals.mean()))
                cis.append(float(t_crit * vals.std(ddof=1) / np.sqrt(len(vals))))
            lw = 2.4 if pname == "counterfactual_coordinated" else 1.5
            ms = 8.5 if pname == "counterfactual_coordinated" else 5.5
            ax.errorbar(xs, means, yerr=cis, label=lbl, color=clr, marker=mk, linewidth=lw, markersize=ms, capsize=3)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xlabel("Prefix Cache Capacity (Documents)" if col == "prefix_cap" else "Semantic Cache Capacity (Answers)")
        ax.set_ylabel("Total Compute Cost (8k Eval Reqs)")
        if r == 0 and c == 0:
            ax.legend(fontsize=8.2, ncol=2, loc="upper right")

    fig.suptitle("Phase 5: Memory Constraint Sweeps Across Asymmetric Semantic & KV Prefix Budgets (30 Seeds, P/R = 4)", y=1.01, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig_path = fig_dir / "phase5_memory_constraints.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    print(f"Completed 30-seed memory constraint sweeps in {elapsed:.1f}s -> {out_csv} & {fig_path}", flush=True)
    print("\n=== Key Memory Sweep Comparisons (Ver C vs LFU & Ver A) ===")
    key = stat_df[stat_df["baseline"].isin(["lfu", "counterfactual_direct", "static_concentration"])]
    print(key[["sweep", "workload", "cap_value", "baseline", "pct_reduction", "t_pvalue", "verC_wins"]].round(4).to_string(index=False))


if __name__ == "__main__":
    proj = Path(__file__).resolve().parent.parent
    run_memory_sweeps(proj / "results", proj / "results" / "figures")
