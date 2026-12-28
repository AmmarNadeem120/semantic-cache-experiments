"""Parse, statistically analyze, and visualize the 90 real Tesla T4 GPU trials from Experiment 3."""

from __future__ import annotations

import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CONFIG_ORDER = [
    "A_no_cache",
    "B_prefix_only",
    "C_semantic_lfu_no_prefix",
    "D_semantic_lru",
    "E_semantic_lfu",
    "F_static_concentration",
    "G_direct_only",
    "H_raw_counterfactual",
    "I_coordinated_counterfactual",
]

CONFIG_LABELS = {
    "A_no_cache": "A: No Cache",
    "B_prefix_only": "B: Prefix Only",
    "C_semantic_lfu_no_prefix": "C: Semantic LFU (No Pref.)",
    "D_semantic_lru": "D: Semantic LRU + Pref.",
    "E_semantic_lfu": "E: Semantic LFU + Pref.",
    "F_static_concentration": "F: Static Concentration",
    "G_direct_only": "G: Ver A (Direct Only)",
    "H_raw_counterfactual": "H: Ver B (Raw Counterf.)",
    "I_coordinated_counterfactual": "I: Ver C (Coordinated)",
}

CONFIG_COLORS = {
    "A_no_cache": "#495057",
    "B_prefix_only": "#6c757d",
    "C_semantic_lfu_no_prefix": "#adb5bd",
    "D_semantic_lru": "#e07a5f",
    "E_semantic_lfu": "#3d5a80",
    "F_static_concentration": "#8d5b4c",
    "G_direct_only": "#457b9d",
    "H_raw_counterfactual": "#2d6a4f",
    "I_coordinated_counterfactual": "#081c15",
}


def parse_kaggle_raw_log(log_path: Path) -> pd.DataFrame:
    lines = log_path.read_text(encoding="utf-8").splitlines()
    run_re = re.compile(r"^\[(GPU\d+/\w+)\]\s+\[Exp3 wl=(\w+) seed=(\d+)\]\s+Running\s+(\S+)\s+\((\w+)\)\.\.\.$")
    res_re = re.compile(
        r"^\[(GPU\d+/\w+)\]\s+->\s+wall=([\d.]+)s\s+\|\s+E=([\d.]+)J\s+\|\s+hr=([\d.]+)%\s+\|\s+"
        r"p_miss=(\d+)\s+\|\s+uncached_toks=(\d+)\s+\|\s+F1=([\d.]+)\s+\|\s+false_hit=([\d.]+)%$"
    )
    pending: dict[str, dict] = {}
    rows = []
    for line in lines:
        m1 = run_re.match(line.strip())
        if m1:
            worker, wl, seed, cfg, backend = m1.groups()
            pending[worker] = {
                "gpu_worker": worker,
                "workload": wl,
                "seed": int(seed),
                "config_id": cfg,
                "backend": backend,
            }
            continue
        m2 = res_re.match(line.strip())
        if m2:
            worker, wall, energy, hr, p_miss, uncached, f1, false_hit = m2.groups()
            meta = pending.pop(worker)
            wall_f = float(wall)
            energy_f = float(energy)
            eval_n = 140
            sem_hits = round(float(hr) / 100.0 * eval_n)
            llm_calls = eval_n - sem_hits
            rows.append(
                {
                    **meta,
                    "eval_requests": eval_n,
                    "eval_wall_sec": wall_f,
                    "energy_joules": energy_f,
                    "avg_power_w": energy_f / wall_f if wall_f > 0 else 0.0,
                    "semantic_hit_rate_pct": float(hr),
                    "llm_calls_est": llm_calls,
                    "prefix_misses": int(p_miss),
                    "uncached_input_tokens": int(uncached),
                    "mean_f1": float(f1),
                    "false_cache_reuse_rate_pct": float(false_hit),
                }
            )
    df = pd.DataFrame(rows)
    assert len(df) == 90, f"Expected 90 GPU trials, parsed {len(df)}"
    return df


def summarize_and_test(df: pd.DataFrame, out_dir: Path) -> dict:
    df.to_csv(out_dir / "exp3_t4_trials.csv", index=False)

    # 1. Summary table with 95% t-CIs (n=5 seeds)
    sum_rows = []
    for wl in ["uniform", "predictable_sequences"]:
        for cfg in CONFIG_ORDER:
            sub = df[(df["workload"] == wl) & (df["config_id"] == cfg)]
            n = len(sub)
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            row = {"workload": wl, "config_id": cfg, "n_seeds": n}
            for col in [
                "energy_joules",
                "eval_wall_sec",
                "avg_power_w",
                "semantic_hit_rate_pct",
                "prefix_misses",
                "uncached_input_tokens",
                "mean_f1",
                "false_cache_reuse_rate_pct",
            ]:
                m = float(sub[col].mean())
                sd = float(sub[col].std(ddof=1))
                row[f"{col}_mean"] = m
                row[f"{col}_std"] = sd
                row[f"{col}_ci95"] = t_crit * sd / np.sqrt(n)
            sum_rows.append(row)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(out_dir / "exp3_t4_summary.csv", index=False)

    # 2. Empirical T4 hardware P/R calibration from uniform A_no_cache vs B_prefix_only
    u_a = df[(df["workload"] == "uniform") & (df["config_id"] == "A_no_cache")].sort_values("seed")
    u_b = df[(df["workload"] == "uniform") & (df["config_id"] == "B_prefix_only")].sort_values("seed")
    saved_misses = (u_a["prefix_misses"].to_numpy() - u_b["prefix_misses"].to_numpy()).astype(float)
    saved_sec = u_a["eval_wall_sec"].to_numpy() - u_b["eval_wall_sec"].to_numpy()
    saved_j = u_a["energy_joules"].to_numpy() - u_b["energy_joules"].to_numpy()
    p_sec_arr = saved_sec / saved_misses
    r_sec_arr = (u_a["eval_wall_sec"].to_numpy() / 140.0) - p_sec_arr
    p_j_arr = saved_j / saved_misses
    r_j_arr = (u_a["energy_joules"].to_numpy() / 140.0) - p_j_arr
    hw_calib = {
        "mean_cold_call_sec": float((u_a["eval_wall_sec"] / 140.0).mean()),
        "mean_cold_call_j": float((u_a["energy_joules"] / 140.0).mean()),
        "empirical_P_sec": float(p_sec_arr.mean()),
        "empirical_R_sec": float(r_sec_arr.mean()),
        "empirical_P_over_R_time": float((p_sec_arr / r_sec_arr).mean()),
        "empirical_P_joules": float(p_j_arr.mean()),
        "empirical_R_joules": float(r_j_arr.mean()),
        "empirical_P_over_R_energy": float((p_j_arr / r_j_arr).mean()),
        "avg_t4_power_w": float(df["avg_power_w"].mean()),
    }

    # 3. Paired statistical tests across 5 matched seeds
    stat_rows = []
    for wl in ["uniform", "predictable_sequences"]:
        for metric in ["energy_joules", "uncached_input_tokens", "prefix_misses", "eval_wall_sec"]:
            for focal in ["G_direct_only", "H_raw_counterfactual", "I_coordinated_counterfactual"]:
                f_vals = df[(df["workload"] == wl) & (df["config_id"] == focal)].sort_values("seed")[metric].to_numpy(dtype=float)
                for base in ["A_no_cache", "B_prefix_only", "D_semantic_lru", "E_semantic_lfu", "F_static_concentration", "G_direct_only"]:
                    if base == focal:
                        continue
                    b_vals = df[(df["workload"] == wl) & (df["config_id"] == base)].sort_values("seed")[metric].to_numpy(dtype=float)
                    diff = b_vals - f_vals
                    md = float(diff.mean())
                    sd = float(diff.std(ddof=1))
                    t_s, t_p = stats.ttest_rel(b_vals, f_vals) if sd > 1e-12 else (0.0, 1.0)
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
    stat_df.to_csv(out_dir / "exp3_t4_paired_stats.csv", index=False)

    meta = {"hardware_calibration": hw_calib}
    (out_dir / "exp3_t4_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def plot_exp3_gpu(sum_df: pd.DataFrame, fig_dir: Path) -> Path:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2), sharey="row")
    y = np.arange(len(CONFIG_ORDER))
    labels = [CONFIG_LABELS[c] for c in CONFIG_ORDER]
    colors = [CONFIG_COLORS[c] for c in CONFIG_ORDER]

    for row_idx, (wl, wl_title) in enumerate([
        ("uniform", "Uniform Qasper Traffic (GPU 1: Tesla T4)"),
        ("predictable_sequences", "Predictable Multi-Paper Sequences (GPU 0: Tesla T4)"),
    ]):
        sub = sum_df[sum_df["workload"] == wl].set_index("config_id").loc[CONFIG_ORDER]

        # Left column: Real NVML GPU Energy (Joules) with 95% CI
        ax_e = axes[row_idx, 0]
        e_means = sub["energy_joules_mean"].to_numpy()
        e_cis = sub["energy_joules_ci95"].to_numpy()
        ax_e.barh(y, e_means, xerr=e_cis, capsize=3, color=colors, height=0.64, edgecolor="#1e1e1e", linewidth=0.6)
        ax_e.set_yticks(y)
        ax_e.set_yticklabels(labels)
        ax_e.invert_yaxis()
        ax_e.set_xlabel("NVML Measured GPU Energy (Joules, 5-Seed Mean +/- 95% CI)")
        ax_e.set_title(f"{wl_title}\nTotal GPU Energy")
        ax_e.set_xlim(0, float(np.max(e_means + e_cis)) * 1.26)
        for i, (m, ci) in enumerate(zip(e_means, e_cis)):
            ax_e.text(m + ci + 250, i, f"{m:,.0f} J", va="center", fontsize=8.3, fontweight="bold" if i >= 6 else "normal")

        # Right column: Uncached Input Tokens Processed (in thousands) with 95% CI
        ax_t = axes[row_idx, 1]
        t_means = sub["uncached_input_tokens_mean"].to_numpy() / 1000.0
        t_cis = sub["uncached_input_tokens_ci95"].to_numpy() / 1000.0
        ax_t.barh(y, t_means, xerr=t_cis, capsize=3, color=colors, height=0.64, edgecolor="#1e1e1e", linewidth=0.6)
        ax_t.set_xlabel("Uncached Input Tokens Prefilled (Thousands, 5-Seed Mean +/- 95% CI)")
        ax_t.set_title(f"{wl_title}\nUncached Prefill Tokens (Prefix Miss Workload)")
        ax_t.set_xlim(0, float(np.max(t_means + t_cis)) * 1.38)
        for i, (m, ci, pm) in enumerate(zip(t_means, t_cis, sub["prefix_misses_mean"].to_numpy())):
            ax_t.text(m + ci + 4, i, f"{m:.1f}k ({pm:.1f} misses)", va="center", fontsize=8.3, fontweight="bold" if i >= 6 else "normal")

    fig.suptitle("Experiment 3: Real Tesla T4 GPU Validation (Qwen3-1.7B on allenai/qasper, 5 Matched Seeds)", y=1.01, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path = fig_dir / "exp3_real_gpu_t4.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    proj = Path(__file__).resolve().parent.parent
    exp3_dir = proj / "results" / "exp3"
    fig_dir = proj / "results" / "figures"
    df = parse_kaggle_raw_log(exp3_dir / "kaggle_dual_t4_raw_log.txt")
    meta = summarize_and_test(df, exp3_dir)
    sum_df = pd.read_csv(exp3_dir / "exp3_t4_summary.csv")
    fig_path = plot_exp3_gpu(sum_df, fig_dir)

    print("Saved figure:", fig_path)
    print("\n=== Empirical Tesla T4 Hardware Calibration (2k-token Qasper, 32-tok decode) ===")
    print(json.dumps(meta["hardware_calibration"], indent=2))

    for wl in ["uniform", "predictable_sequences"]:
        print(f"\n=== 5-Seed Real Tesla T4 Summary: {wl} ===")
        sub = sum_df[sum_df["workload"] == wl][
            ["config_id", "energy_joules_mean", "energy_joules_ci95", "eval_wall_sec_mean", "semantic_hit_rate_pct_mean", "prefix_misses_mean", "uncached_input_tokens_mean", "mean_f1_mean", "false_cache_reuse_rate_pct_mean"]
        ]
        print(sub.round(2).to_string(index=False))

    st = pd.read_csv(exp3_dir / "exp3_t4_paired_stats.csv")
    print("\n=== Key Paired Comparisons (Counterfactual vs LFU & Static Concentration) ===")
    key = st[
        (st["baseline"].isin(["E_semantic_lfu", "F_static_concentration"]))
        & (st["metric"].isin(["energy_joules", "uncached_input_tokens"]))
    ][["workload", "metric", "focal", "baseline", "pct_reduction", "t_pvalue", "focal_wins"]]
    print(key.round(4).to_string(index=False))
