"""Statistical analysis and visualization for Experiment 3C (60 Long-Context Calibrated Tesla T4 GPU Trials)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CONFIG_ORDER_3C = [
    "B_prefix_only",
    "E_semantic_lfu",
    "F_static_concentration",
    "G_direct_only",
    "H_raw_counterfactual",
    "I_coordinated_counterfactual",
]

CONFIG_LABELS_3C = {
    "B_prefix_only": "B: Prefix Only",
    "E_semantic_lfu": "E: Semantic LFU + Pref.",
    "F_static_concentration": "F: Static Concentration",
    "G_direct_only": "G: Ver A (Direct Only)",
    "H_raw_counterfactual": "H: Ver B (Raw Counterf.)",
    "I_coordinated_counterfactual": "I: Ver C (Coordinated)",
}

CONFIG_COLORS_3C = {
    "B_prefix_only": "#6c757d",
    "E_semantic_lfu": "#3d5a80",
    "F_static_concentration": "#8d5b4c",
    "G_direct_only": "#457b9d",
    "H_raw_counterfactual": "#2d6a4f",
    "I_coordinated_counterfactual": "#081c15",
}


def analyze_exp3c(exp3_long_dir: Path, fig_dir: Path) -> None:
    df_u = pd.read_csv(exp3_long_dir / "exp3_hf_kv_uniform.csv")
    df_p = pd.read_csv(exp3_long_dir / "exp3_hf_kv_predictable_sequences.csv")
    df = pd.concat([df_u, df_p], ignore_index=True)
    df["avg_power_w"] = df["energy_joules"] / np.maximum(df["eval_wall_sec"], 1e-6)
    df.to_csv(exp3_long_dir / "exp3c_t4_trials.csv", index=False)

    assert len(df) == 60, f"Expected 60 trials (5 seeds x 2 workloads x 6 configs), got {len(df)}"

    metrics = [
        "energy_joules",
        "energy_per_correct_j",
        "eval_wall_sec",
        "p95_latency_sec",
        "throughput_rps",
        "avg_power_w",
        "semantic_hit_rate_pct",
        "prefix_misses",
        "uncached_input_tokens",
        "output_tokens",
        "mean_f1",
        "false_cache_reuse_rate_pct",
        "optimizer_cpu_ms",
        "mean_cold_prefill_sec",
        "mean_warm_prefill_sec",
        "mean_decode_sec",
        "calibrated_p_over_r",
    ]

    sum_rows = []
    for wl in ["uniform", "predictable_sequences"]:
        for cfg in CONFIG_ORDER_3C:
            sub = df[(df["workload"] == wl) & (df["config_id"] == cfg)]
            n = len(sub)
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            row = {"workload": wl, "config_id": cfg, "n_seeds": n}
            for col in metrics:
                m = float(sub[col].mean())
                sd = float(sub[col].std(ddof=1))
                row[f"{col}_mean"] = m
                row[f"{col}_std"] = sd
                row[f"{col}_ci95"] = t_crit * sd / np.sqrt(n)
            sum_rows.append(row)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(exp3_long_dir / "exp3c_t4_summary.csv", index=False)

    # Paired tests across 5 matched seeds
    stat_rows = []
    for wl in ["uniform", "predictable_sequences"]:
        for metric in ["energy_joules", "energy_per_correct_j", "uncached_input_tokens", "prefix_misses", "eval_wall_sec", "p95_latency_sec"]:
            for focal in ["G_direct_only", "H_raw_counterfactual", "I_coordinated_counterfactual"]:
                f_vals = df[(df["workload"] == wl) & (df["config_id"] == focal)].sort_values("seed")[metric].to_numpy(dtype=float)
                for base in ["B_prefix_only", "E_semantic_lfu", "F_static_concentration", "G_direct_only"]:
                    if base == focal:
                        continue
                    b_vals = df[(df["workload"] == wl) & (df["config_id"] == base)].sort_values("seed")[metric].to_numpy(dtype=float)
                    diff = b_vals - f_vals
                    md = float(diff.mean())
                    sd = float(diff.std(ddof=1))
                    _, t_p = stats.ttest_rel(b_vals, f_vals) if sd > 1e-12 else (0.0, 1.0)
                    stat_rows.append(
                        {
                            "workload": wl,
                            "metric": metric,
                            "focal": focal,
                            "baseline": base,
                            "focal_mean": float(f_vals.mean()),
                            "baseline_mean": float(b_vals.mean()),
                            "pct_reduction": (md / float(b_vals.mean())) * 100.0,
                            "cohens_d": (md / sd) if sd > 1e-12 else 0.0,
                            "t_pvalue": float(t_p),
                            "focal_wins": int(np.sum(f_vals < b_vals)),
                            "n_seeds": len(diff),
                        }
                    )
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(exp3_long_dir / "exp3c_t4_paired_stats.csv", index=False)

    meta = {
        "n_trials": int(len(df)),
        "avg_power_w": float(df["avg_power_w"].mean()),
        "mean_cold_prefill_sec": float(df["mean_cold_prefill_sec"].mean()),
        "mean_warm_prefill_sec": float(df["mean_warm_prefill_sec"].mean()),
        "mean_decode_sec": float(df["mean_decode_sec"].mean()),
        "mean_calibrated_p_over_r_uniform": float(df[df["workload"] == "uniform"]["calibrated_p_over_r"].mean()),
        "mean_calibrated_p_over_r_predictable": float(df[df["workload"] == "predictable_sequences"]["calibrated_p_over_r"].mean()),
        "mean_optimizer_cpu_ms_verC": float(df[df["config_id"] == "I_coordinated_counterfactual"]["optimizer_cpu_ms"].mean()),
    }
    (exp3_long_dir / "exp3c_t4_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Plot 2x2 publication-ready figure
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.2), sharey="row")
    y = np.arange(len(CONFIG_ORDER_3C))
    labels = [CONFIG_LABELS_3C[c] for c in CONFIG_ORDER_3C]
    colors = [CONFIG_COLORS_3C[c] for c in CONFIG_ORDER_3C]

    for row_idx, (wl, wl_title) in enumerate([
        ("uniform", f"Uniform Long-Context Qasper (cal P/R = {meta['mean_calibrated_p_over_r_uniform']:.2f})"),
        ("predictable_sequences", f"Predictable Sequences Long-Context (cal P/R = {meta['mean_calibrated_p_over_r_predictable']:.2f})"),
    ]):
        sub = sum_df[sum_df["workload"] == wl].set_index("config_id").loc[CONFIG_ORDER_3C]

        ax_e = axes[row_idx, 0]
        e_m = sub["energy_joules_mean"].to_numpy()
        e_ci = sub["energy_joules_ci95"].to_numpy()
        ax_e.barh(y, e_m, xerr=e_ci, capsize=3, color=colors, height=0.60, edgecolor="#1e1e1e", linewidth=0.6)
        ax_e.set_yticks(y)
        ax_e.set_yticklabels(labels)
        ax_e.invert_yaxis()
        ax_e.set_xlabel("NVML Measured GPU Energy (Joules, 5-Seed Mean +/- 95% CI)")
        ax_e.set_title(f"{wl_title}\nTotal Real GPU Energy")
        ax_e.set_xlim(0, float(np.max(e_m + e_ci)) * 1.28)
        for i, (m, ci) in enumerate(zip(e_m, e_ci)):
            ax_e.text(m + ci + 350, i, f"{m:,.0f} J", va="center", fontsize=8.5, fontweight="bold" if i >= 3 else "normal")

        ax_t = axes[row_idx, 1]
        t_m = sub["uncached_input_tokens_mean"].to_numpy() / 1000.0
        t_ci = sub["uncached_input_tokens_ci95"].to_numpy() / 1000.0
        ax_t.barh(y, t_m, xerr=t_ci, capsize=3, color=colors, height=0.60, edgecolor="#1e1e1e", linewidth=0.6)
        ax_t.set_xlabel("Uncached Input Tokens Prefilled (Thousands, 5-Seed Mean +/- 95% CI)")
        ax_t.set_title(f"{wl_title}\nUncached Prefill Tokens (4.4k-Token Papers)")
        ax_t.set_xlim(0, float(np.max(t_m + t_ci)) * 1.38)
        for i, (m, ci, pm) in enumerate(zip(t_m, t_ci, sub["prefix_misses_mean"].to_numpy())):
            ax_t.text(m + ci + 8, i, f"{m:.1f}k ({pm:.1f} misses)", va="center", fontsize=8.5, fontweight="bold" if i >= 3 else "normal")

    fig.suptitle("Experiment 3C: Long-Context (~4.4k Tokens) + Live Hardware Calibration on Tesla T4 (5 Seeds, 60 Trials)", y=1.01, fontsize=12.2, fontweight="bold")
    fig.tight_layout()
    fig_path = fig_dir / "exp3c_long_context_t4.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    print("=== Experiment 3C Hardware Metadata ===")
    print(json.dumps(meta, indent=2))
    for wl in ["uniform", "predictable_sequences"]:
        print(f"\n=== Experiment 3C 5-Seed Summary: {wl} ===")
        sub = sum_df[sum_df["workload"] == wl][
            ["config_id", "energy_joules_mean", "energy_joules_ci95", "eval_wall_sec_mean", "p95_latency_sec_mean", "semantic_hit_rate_pct_mean", "prefix_misses_mean", "uncached_input_tokens_mean", "mean_f1_mean", "false_cache_reuse_rate_pct_mean", "optimizer_cpu_ms_mean", "calibrated_p_over_r_mean"]
        ]
        print(sub.round(2).to_string(index=False))

    print("\n=== Key Experiment 3C Paired Tests (Energy & Uncached Tokens vs LFU, Static Conc., Ver A) ===")
    key = stat_df[
        (stat_df["baseline"].isin(["E_semantic_lfu", "F_static_concentration", "G_direct_only"]))
        & (stat_df["metric"].isin(["energy_joules", "uncached_input_tokens", "p95_latency_sec"]))
    ][["workload", "metric", "focal", "baseline", "pct_reduction", "cohens_d", "t_pvalue", "focal_wins"]]
    print(key.round(4).to_string(index=False))


if __name__ == "__main__":
    proj = Path(__file__).resolve().parent.parent
    analyze_exp3c(proj / "results" / "exp3_long", proj / "results" / "figures")
