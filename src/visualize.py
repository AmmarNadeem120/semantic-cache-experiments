"""Generate publication-quality visualizations for Experiments 1 and 2."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Clean, refined styling with a diverse, non-monochrome palette
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
    }
)

POLICY_LABELS = {
    "prefix_only": "Prefix Only",
    "random": "Random",
    "lru": "LRU",
    "lfu": "LFU",
    "cost_aware": "Cost-Aware",
    "prefix_aware_baseline": "Prefix-Aware Heuristic",
    "static_concentration": "Static Concentration",
    "counterfactual_direct": "Version A: Direct Only",
    "covercache": "CoverCache",
    "counterfactual_full": "Version B: Raw Direct+Indirect",
    "counterfactual_reg_noblk": "Version C (No Block)",
    "counterfactual_coordinated": "Version C: Coordinated (Ours)",
}

POLICY_COLORS = {
    "prefix_only": "#6c757d",
    "random": "#adb5bd",
    "lru": "#e07a5f",
    "lfu": "#3d5a80",
    "cost_aware": "#2a9d8f",
    "prefix_aware_baseline": "#e9c46a",
    "static_concentration": "#8d5b4c",
    "counterfactual_direct": "#457b9d",
    "covercache": "#d62828",
    "counterfactual_full": "#2d6a4f",
    "counterfactual_reg_noblk": "#52b788",
    "counterfactual_coordinated": "#081c15",
}

WORKLOAD_LABELS = {
    "uniform": "Uniform",
    "bursty": "Bursty",
    "changing_popularity": "Changing\nPopularity",
    "predictable_sequences": "Predictable\nSequences",
    "shuffled_sequences": "Shuffled\nSequences",
}


def plot_exp1(results_dir: Path, fig_dir: Path) -> Path:
    main_df = pd.read_csv(results_dir / "exp1_main_trials.csv")
    sens_df = pd.read_csv(results_dir / "exp1_sensitivity.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Left: Main Experiment 1 (Distributed vs Random vs Concentrated)
    order = ["Distributed", "Random", "Concentrated"]
    means = [main_df[main_df["placement"] == p]["prefix_misses"].mean() for p in order]
    stds = [main_df[main_df["placement"] == p]["prefix_misses"].std() for p in order]
    colors = ["#e07a5f", "#457b9d", "#1b4332"]

    bars = axes[0].bar(order, means, yerr=stds, capsize=5, color=colors, width=0.55, edgecolor="#222222", linewidth=0.7)
    axes[0].set_ylabel("Document Prefix Misses (out of ~2,400 LLM calls)")
    axes[0].set_title("Experiment 1: Identical 40% Semantic Hit Rate,\nDifferent Downstream Prefix Misses")
    axes[0].set_ylim(0, max(means) * 1.22)
    for bar, m in zip(bars, means):
        red = (1.0 - m / means[0]) * 100.0
        lbl = f"{m:.0f}" if red < 0.1 else f"{m:.0f}\n(-{red:.1f}%)"
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(stds) + 25,
            lbl,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    # Right: Sensitivity conditions
    y_pos = np.arange(len(sens_df))
    vals = sens_df["prefix_miss_reduction_pct"].to_numpy()
    bar_colors = ["#1b4332" if v > 1.0 else "#adb5bd" for v in vals]
    axes[1].barh(y_pos, vals, color=bar_colors, height=0.58, edgecolor="#222222", linewidth=0.7)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sens_df["condition"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Prefix Miss Reduction: Concentrated vs Distributed (%)")
    axes[1].set_title("Experiment 1 Sensitivity Across Cache & Traffic Regimes")
    axes[1].set_xlim(0, max(42.0, float(np.max(vals)) * 1.22))
    for i, v in enumerate(vals):
        axes[1].text(v + 0.8, i, f"{v:.2f}%", va="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    out_path = fig_dir / "exp1_phenomenon.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exp2_workloads_cost(results_dir: Path, fig_dir: Path) -> Path:
    sdf = pd.read_csv(results_dir / "exp2_summary.csv")
    workloads = ["uniform", "bursty", "changing_popularity", "predictable_sequences", "shuffled_sequences"]
    policies = [
        "prefix_only",
        "lru",
        "lfu",
        "prefix_aware_baseline",
        "static_concentration",
        "counterfactual_direct",
        "counterfactual_full",
    ]

    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    x = np.arange(len(workloads))
    width = 0.115
    offsets = (np.arange(len(policies)) - (len(policies) - 1) / 2.0) * width

    for idx, p in enumerate(policies):
        sub = sdf[sdf["policy"] == p].set_index("workload").loc[workloads]
        means = sub["total_cost_mean"].to_numpy()
        cis = sub["total_cost_ci95"].to_numpy()
        hatch = "//" if p == "counterfactual_full" else None
        ax.bar(
            x + offsets[idx],
            means,
            width=width,
            yerr=cis,
            capsize=2.5,
            label=POLICY_LABELS[p],
            color=POLICY_COLORS[p],
            edgecolor="#1e1e1e",
            linewidth=0.6,
            hatch=hatch,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([WORKLOAD_LABELS[w] for w in workloads])
    ax.set_ylabel("Total Compute Cost (8,000 Evaluated Requests, P=4, R=1)")
    ax.set_title("Experiment 2: Online Total Inference Cost Across Five Workloads (30 Seeds, 95% CI)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.8)

    fig.tight_layout()
    out_path = fig_dir / "exp2_workloads_cost.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exp2_ablation(results_dir: Path, fig_dir: Path) -> Path:
    main_df = pd.read_csv(results_dir / "exp2_main_trials.csv")
    paired_df = pd.read_csv(results_dir / "exp2_paired_stats.csv")
    workloads = ["uniform", "bursty", "changing_popularity", "predictable_sequences", "shuffled_sequences"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel 1: Paired % cost reduction (Version B vs Version A) with 95% CI
    ab = paired_df[paired_df["baseline"] == "counterfactual_direct"].set_index("workload").loc[workloads]
    pct_red = ab["pct_reduction"].to_numpy()
    ci_pct_low = (ab["ci95_low"] / ab["baseline_mean"] * 100.0).to_numpy()
    ci_pct_high = (ab["ci95_high"] / ab["baseline_mean"] * 100.0).to_numpy()
    yerr = np.vstack([pct_red - ci_pct_low, ci_pct_high - pct_red])
    bar_colors = ["#1b4332" if v > 0 else "#e07a5f" for v in pct_red]

    x = np.arange(len(workloads))
    axes[0].bar(x, pct_red, yerr=np.maximum(yerr, 0.0), capsize=4, color=bar_colors, width=0.58, edgecolor="#222")
    axes[0].axhline(0, color="#222", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([WORKLOAD_LABELS[w] for w in workloads], fontsize=8.5)
    axes[0].set_ylabel("Compute Cost Reduction: Version B vs A (%)")
    axes[0].set_title("Ablation: Indirect Savings Effect\n(Version B vs Version A)")
    yerr_pos = np.maximum(yerr, 0.0)
    lo_min = float(np.min(pct_red - yerr_pos[0]))
    hi_max = float(np.max(pct_red + yerr_pos[1]))
    axes[0].set_ylim(lo_min - 2.3, hi_max + 2.1)
    for i, (v, pval) in enumerate(zip(pct_red, ab["t_pvalue"].to_numpy())):
        stars = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
        if v >= 0:
            y_txt = v + yerr_pos[1, i] + 0.25
            va = "bottom"
        else:
            y_txt = v - yerr_pos[0, i] - 0.25
            va = "top"
        axes[0].text(i, y_txt, f"{v:+.1f}%\n({stars})", ha="center", va=va, fontsize=8.5, fontweight="bold")

    # Panel 2: Prefix misses (Version A vs Version B)
    a_miss = [main_df[(main_df["workload_name"] == w) & (main_df["policy_name"] == "counterfactual_direct")]["prefix_misses"].mean() for w in workloads]
    b_miss = [main_df[(main_df["workload_name"] == w) & (main_df["policy_name"] == "counterfactual_full")]["prefix_misses"].mean() for w in workloads]
    w_bar = 0.35
    axes[1].bar(x - w_bar / 2, a_miss, width=w_bar, label="Version A (Direct Only)", color=POLICY_COLORS["counterfactual_direct"], edgecolor="#222")
    axes[1].bar(x + w_bar / 2, b_miss, width=w_bar, label="Version B (Direct + Indirect)", color=POLICY_COLORS["counterfactual_full"], edgecolor="#222")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([WORKLOAD_LABELS[w] for w in workloads], fontsize=8.5)
    axes[1].set_ylabel("Mean Document Prefix Misses")
    axes[1].set_title("Downstream Prefix Misses:\nVersion A vs Version B")
    axes[1].set_ylim(0, max(max(a_miss), max(b_miss)) * 1.24)
    axes[1].legend(loc="upper right", fontsize=8.5)

    # Panel 3: Semantic Hit Rate vs Total Cost scatter (showing Beyond Hit Rate!)
    a_hr = [main_df[(main_df["workload_name"] == w) & (main_df["policy_name"] == "counterfactual_direct")]["semantic_hit_rate"].mean() * 100.0 for w in workloads]
    b_hr = [main_df[(main_df["workload_name"] == w) & (main_df["policy_name"] == "counterfactual_full")]["semantic_hit_rate"].mean() * 100.0 for w in workloads]
    axes[2].bar(x - w_bar / 2, a_hr, width=w_bar, label="Version A (Direct Only)", color=POLICY_COLORS["counterfactual_direct"], edgecolor="#222")
    axes[2].bar(x + w_bar / 2, b_hr, width=w_bar, label="Version B (Direct + Indirect)", color=POLICY_COLORS["counterfactual_full"], edgecolor="#222")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([WORKLOAD_LABELS[w] for w in workloads], fontsize=8.5)
    axes[2].set_ylabel("Semantic Cache Hit Rate (%)")
    axes[2].set_title("Semantic Hit Rate:\nEqual or Lower Hit Rate, Lower Total Cost")
    axes[2].set_ylim(0, max(max(a_hr), max(b_hr)) * 1.25)
    axes[2].legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out_path = fig_dir / "exp2_ablation_direct_vs_indirect.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exp2_cost_ratio_sweep(results_dir: Path, fig_dir: Path) -> Path:
    df = pd.read_csv(results_dir / "exp2_cost_ratio_sweep.csv")
    workloads = ["uniform", "changing_popularity", "predictable_sequences"]
    focal_p = "counterfactual_coordinated" if "counterfactual_coordinated" in set(df["policy"].unique()) else "counterfactual_full"
    policies = ["lfu", "prefix_aware_baseline", "static_concentration", "counterfactual_direct", focal_p]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharey=False)
    for ax, wl in zip(axes, workloads):
        sub = df[df["workload"] == wl]
        # Plot cost relative to LFU (%) so improvements across P/R=1..16 are crystal clear!
        lfu_means = sub[sub["policy"] == "lfu"].groupby("P_over_R")["total_cost"].mean()
        ratios = sorted(sub["P_over_R"].unique())
        for p in policies:
            p_means = sub[sub["policy"] == p].groupby("P_over_R")["total_cost"].mean()
            rel = [(p_means[r] / lfu_means[r] - 1.0) * 100.0 for r in ratios]
            lw = 2.6 if p == focal_p else 1.7
            marker = "o" if p == focal_p else "s"
            ax.plot(
                ratios,
                rel,
                marker=marker,
                linewidth=lw,
                label=POLICY_LABELS[p],
                color=POLICY_COLORS[p],
            )
        ax.axhline(0, color="#333", linewidth=0.8, linestyle=":")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ratios)
        ax.set_xticklabels([f"{int(r)}x" for r in ratios])
        ax.set_xlabel("Cold Prefix Cost Ratio (P / R)")
        ax.set_title(WORKLOAD_LABELS[wl].replace("\n", " "))
        if ax is axes[0]:
            ax.set_ylabel("Total Compute Cost vs LFU (%)  [Lower = Better]")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=8.8)
    fig.suptitle("Sensitivity to Cold-Prefix Cost Ratio (P/R): Savings Grow as Prefix Prefill Dominates", y=1.02, fontweight="bold")
    fig.tight_layout()
    out_path = fig_dir / "exp2_cost_ratio_sweep.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_exp2_dynamics(results_dir: Path, fig_dir: Path) -> Path:
    df = pd.read_csv(results_dir / "exp2_traces.csv")
    workloads = ["uniform", "changing_popularity", "predictable_sequences"]
    policies = ["lfu", "static_concentration", "counterfactual_direct", "counterfactual_full"]

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 6.8), sharex=True)
    for col, wl in enumerate(workloads):
        sub = df[df["workload"] == wl]
        for p in policies:
            psub = sub[sub["policy"] == p]
            lw = 2.3 if p == "counterfactual_full" else 1.4
            smooth_cost = psub["avg_cost"].rolling(3, min_periods=1).mean()
            smooth_hhi = psub["hhi"].rolling(3, min_periods=1).mean()
            axes[0, col].plot(psub["step"], smooth_cost, label=POLICY_LABELS[p], color=POLICY_COLORS[p], linewidth=lw)
            axes[1, col].plot(psub["step"], smooth_hhi, label=POLICY_LABELS[p], color=POLICY_COLORS[p], linewidth=lw)

        axes[0, col].axvline(2000, color="#666", linestyle="--", linewidth=0.9, alpha=0.7)
        axes[1, col].axvline(2000, color="#666", linestyle="--", linewidth=0.9, alpha=0.7)
        if wl == "changing_popularity":
            for shift in [2500, 5000, 7500]:
                axes[0, col].axvline(shift, color="#b5179e", linestyle=":", linewidth=1.0, alpha=0.7)
                axes[1, col].axvline(shift, color="#b5179e", linestyle=":", linewidth=1.0, alpha=0.7)
        axes[0, col].set_title(WORKLOAD_LABELS[wl].replace("\n", " "))
        axes[1, col].set_xlabel("Request Timestamp")

    axes[0, 0].set_ylabel("Rolling Avg Cost / Request")
    axes[1, 0].set_ylabel("Cache Doc Concentration (HHI)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=9)
    fig.suptitle("Chronological Replay Dynamics: Rolling Cost & Emergent Document Concentration (HHI)", y=1.01, fontweight="bold")
    fig.tight_layout()
    out_path = fig_dir / "exp2_cache_concentration_dynamics.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path




def plot_phase2_theory_and_oracle(results_dir: Path, fig_dir: Path) -> Path:
    che_df = pd.read_csv(results_dir / "phase2_che_validation.csv")
    lad_df = pd.read_csv(results_dir / "phase2_majorization_ladder.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))

    # Left: Che analytical prediction vs simulated misses across all 24 conditions
    for pname, col, mk in [("Distributed", "#e07a5f", "o"), ("Concentrated", "#1b4332", "^")]:
        sub = che_df[che_df["placement"] == pname]
        axes[0].scatter(
            sub["che_predicted_misses"],
            sub["simulated_misses_mean"],
            label=pname,
            color=col,
            marker=mk,
            s=65,
            edgecolor="#222",
            linewidth=0.6,
            zorder=3,
        )
    max_v = max(float(che_df["che_predicted_misses"].max()), float(che_df["simulated_misses_mean"].max())) * 1.05
    axes[0].plot([0, max_v], [0, max_v], linestyle="--", color="#555", linewidth=1.1, label="Exact match (y = x)")
    mean_err = float(che_df["abs_rel_error_pct"].mean())
    axes[0].text(0.05, 0.85, f"Mean Abs. Rel. Error: {mean_err:.2f}%", transform=axes[0].transAxes, fontsize=9.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#ccc"))
    axes[0].set_xlabel("Che Analytical Predicted Prefix Misses")
    axes[0].set_ylabel("Simulated Prefix Misses (40-Trial Mean)")
    axes[0].set_title("Theoretical LRU Model Verification\n(Prefix Caps 2, 4, 6 x Unique Rates 10%..50%)")
    axes[0].legend(loc="lower right", fontsize=8.8)

    # Right: Schur-concavity majorization ladder
    x = np.arange(len(lad_df))
    axes[1].plot(x, lad_df["che_predicted_misses"], marker="o", linewidth=2.2, color="#457b9d", linestyle="--", label="Che Analytical Prediction")
    axes[1].errorbar(
        x,
        lad_df["simulated_misses_mean"],
        yerr=lad_df["simulated_misses_std"],
        marker="s",
        linewidth=2.2,
        capsize=4,
        color="#1b4332",
        label="Simulated Mean (+/- 1 SD)",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"HHI={h:.3f}" for h in lad_df["hhi"]], fontsize=8.8)
    axes[1].set_xlabel("Semantic Cache Document Concentration (Majorization Ladder)")
    axes[1].set_ylabel("Document Prefix Misses (Identical 40% Semantic Hit Rate)")
    axes[1].set_title("Schur-Concavity of LRU Miss Rate:\nMonotonic Prefix Savings via Concentration")
    axes[1].legend(fontsize=8.8)

    fig.tight_layout()
    out_path = fig_dir / "phase2_theory_and_oracle.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_phase3_matched_window(results_dir: Path, fig_dir: Path) -> Path:
    df = pd.read_csv(results_dir / "phase3_matched_window_trials.csv")
    oracle_df = pd.read_csv(results_dir / "phase2_offline_oracle.csv")
    workloads = ["uniform", "bursty", "changing_popularity", "predictable_sequences", "shuffled_sequences"]
    policies = [
        "lfu",
        "covercache",
        "static_concentration",
        "counterfactual_direct",
        "counterfactual_full",
        "counterfactual_coordinated",
    ]

    fig, ax = plt.subplots(figsize=(13.8, 5.4))
    x = np.arange(len(workloads))
    width = 0.13
    offsets = (np.arange(len(policies)) - (len(policies) - 1) / 2.0) * width

    for idx, p in enumerate(policies):
        means = []
        cis = []
        for wl in workloads:
            vals = df[(df["workload_name"] == wl) & (df["policy_name"] == p)]["total_cost"].to_numpy()
            means.append(float(np.mean(vals)))
            t_crit = float(stats.t.ppf(0.975, df=max(1, len(vals) - 1)))
            cis.append(t_crit * float(np.std(vals, ddof=1)) / np.sqrt(len(vals)))
        hatch = "//" if p == "counterfactual_coordinated" else None
        ax.bar(
            x + offsets[idx],
            means,
            width=width,
            yerr=cis,
            capsize=2.5,
            label=POLICY_LABELS[p],
            color=POLICY_COLORS[p],
            edgecolor="#1e1e1e",
            linewidth=0.6,
            hatch=hatch,
        )

    # Overlay offline static oracle horizontal markers per workload
    for i, wl in enumerate(workloads):
        opt = float(oracle_df[oracle_df["workload"] == wl]["offline_opt_cost"].mean())
        ax.hlines(opt, i - 0.43, i + 0.43, colors="#000000", linestyles="--", linewidth=1.6, label="Offline Static Oracle S*" if i == 0 else None)

    ax.set_xticks(x)
    ax.set_xticklabels([WORKLOAD_LABELS[w] for w in workloads])
    ax.set_ylabel("Total Compute Cost (8,000 Evaluated Requests, P=4, R=1)")
    ax.set_title("Phase 3 Matched-Window Benchmark (W=1024, 30 Seeds, 95% CI) vs Offline Static Oracle")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.8)

    fig.tight_layout()
    out_path = fig_dir / "phase3_matched_window_ablation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_phase5_generalizability(results_dir: Path, fig_dir: Path) -> Path:
    het_df = pd.read_csv(results_dir / "phase5_heterogeneous_costs.csv")
    scale_df = pd.read_csv(results_dir / "phase5_scale_sweep.csv")
    async_df = pd.read_csv(results_dir / "phase5_async_pareto.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6))

    # Panel 1: Heterogeneous Qasper-like document/output costs
    het_wls = ["uniform", "changing_popularity", "predictable_sequences"]
    het_pols = ["lfu", "cost_aware", "covercache", "static_concentration", "counterfactual_direct", "counterfactual_coordinated"]
    xh = np.arange(len(het_wls))
    wh = 0.13
    offs = (np.arange(len(het_pols)) - (len(het_pols) - 1) / 2.0) * wh
    for i, p in enumerate(het_pols):
        vals = [het_df[(het_df["workload"] == w) & (het_df["policy"] == p)]["total_cost"].mean() for w in het_wls]
        axes[0].bar(xh + offs[i], vals, width=wh, label=POLICY_LABELS[p], color=POLICY_COLORS[p], edgecolor="#222", linewidth=0.5)
    axes[0].set_xticks(xh)
    axes[0].set_xticklabels([WORKLOAD_LABELS[w] for w in het_wls], fontsize=8.5)
    axes[0].set_ylabel("Total Compute Cost (Variable P: 1.5x..12x)")
    axes[0].set_title("Heterogeneous Qasper-Like Costs")
    axes[0].set_ylim(0, float(het_df.groupby(["workload", "policy"])["total_cost"].mean().max()) * 1.28)
    axes[0].legend(fontsize=7.3, ncol=2, loc="upper center")

    # Panel 2: Scale sweep (8 -> 16 -> 32 docs)
    scales = ["8_docs_sem16_pref4", "16_docs_sem32_pref8", "32_docs_sem64_pref12"]
    scale_lbls = ["8 docs\n(S=16, P=4)", "16 docs\n(S=32, P=8)", "32 docs\n(S=64, P=12)"]
    sc_pols = ["lfu", "covercache", "static_concentration", "counterfactual_direct", "counterfactual_coordinated"]
    xs = np.arange(len(scales))
    ws = 0.15
    soffs = (np.arange(len(sc_pols)) - (len(sc_pols) - 1) / 2.0) * ws
    for i, p in enumerate(sc_pols):
        vals = [scale_df[(scale_df["scale_config"] == s) & (scale_df["policy"] == p)]["cost_per_req"].mean() for s in scales]
        axes[1].bar(xs + soffs[i], vals, width=ws, label=POLICY_LABELS[p], color=POLICY_COLORS[p], edgecolor="#222", linewidth=0.5)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(scale_lbls, fontsize=8.5)
    axes[1].set_ylabel("Mean Compute Cost / Request")
    axes[1].set_title("Scale Sweep (Uniform Traffic)")
    axes[1].set_ylim(0, 2.75)
    axes[1].legend(fontsize=7.3, ncol=2, loc="upper center")

    # Panel 3: Async optimizer interval Pareto curve
    for wl, col, mk in [("uniform", "#1b4332", "o"), ("predictable_sequences", "#457b9d", "s")]:
        sub = async_df[async_df["workload"] == wl].groupby("eval_interval")[["total_cost", "optimizer_total_ms"]].mean().reset_index()
        axes[2].plot(sub["optimizer_total_ms"], sub["total_cost"], marker=mk, linewidth=2.2, color=col, label=WORKLOAD_LABELS[wl].replace("\\n", " "))
        for _, row in sub.iterrows():
            iv = int(row["eval_interval"])
            dy = -13 if iv == 25 else 6
            dx = -4 if iv == 1 else 3
            axes[2].annotate(f"T={iv}", (row["optimizer_total_ms"], row["total_cost"]), textcoords="offset points", xytext=(dx, dy), fontsize=8, fontweight="bold")
    axes[2].set_xlabel("Total Optimizer CPU Time / 10k Reqs (ms)")
    axes[2].set_ylabel("Total Compute Cost (Lower = Better)")
    axes[2].set_title("Async Optimizer Pareto Curve\n(Evaluate Every T Misses)")
    axes[2].legend(fontsize=8.5)

    fig.tight_layout()
    out_path = fig_dir / "phase5_generalizability.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(results_dir: Path | str = "results") -> list[Path]:
    rdir = Path(results_dir)
    fdir = rdir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_exp1(rdir, fdir),
        plot_exp2_workloads_cost(rdir, fdir),
        plot_exp2_ablation(rdir, fdir),
        plot_exp2_cost_ratio_sweep(rdir, fdir),
        plot_exp2_dynamics(rdir, fdir),
    ]
    if (rdir / "phase2_che_validation.csv").exists():
        paths.append(plot_phase2_theory_and_oracle(rdir, fdir))
    if (rdir / "phase3_matched_window_trials.csv").exists():
        paths.append(plot_phase3_matched_window(rdir, fdir))
    if (rdir / "phase5_heterogeneous_costs.csv").exists():
        paths.append(plot_phase5_generalizability(rdir, fdir))
    return paths


if __name__ == "__main__":
    out_paths = generate_all_figures(Path(__file__).resolve().parent.parent / "results")
    for p in out_paths:
        print(f"Saved figure: {p}")
