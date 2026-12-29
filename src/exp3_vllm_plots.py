"""Generate publication-ready figures for all 630 zero-compromise Duke CSL vLLM GPU trials."""

from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "font.size": 9.2,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

COLORS = {
    "B_prefix_only": "#6c757d",
    "E_semantic_lfu": "#3d5a80",
    "F_static_concentration": "#8d5b4c",
    "G_direct_only": "#457b9d",
    "H_raw_counterfactual": "#2d6a4f",
    "I_coordinated_counterfactual": "#081c15",
    "I_coordinated_async": "#081c15",
}

LABELS = {
    "B_prefix_only": "Prefix Only",
    "E_semantic_lfu": "Sem. LFU",
    "F_static_concentration": "Static Conc.",
    "G_direct_only": "Ver A (Direct)",
    "H_raw_counterfactual": "Ver B (Raw)",
    "I_coordinated_counterfactual": "Ver C (Ours)",
    "I_coordinated_async": "Ver C (Async)",
}


def ci95(arr: np.ndarray) -> float:
    n = len(arr)
    if n <= 1:
        return 0.0
    return float(stats.t.ppf(0.975, df=n - 1) * arr.std(ddof=1) / np.sqrt(n))


def plot_exp3d_multimodel(v2_dir: Path, fig_dir: Path) -> Path:
    s3d = pd.read_csv(v2_dir / "analysis" / "exp3d_multimodel_summary.csv")
    models = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]
    hw_tags = {"Qwen3-1.7B": "RTX A6000 48GB", "Qwen3-4B": "RTX A5000 24GB", "Qwen3-8B": "RTX PRO 6000 96GB (Blackwell)"}
    cfgs = ["E_semantic_lfu", "F_static_concentration", "G_direct_only", "H_raw_counterfactual", "I_coordinated_counterfactual"]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    x = np.arange(len(cfgs))
    lbls = [LABELS[c] for c in cfgs]
    clrs = [COLORS[c] for c in cfgs]

    for col_idx, m in enumerate(models):
        # Row 0: Predictable Sequences — Uncached Prefill Tokens (k) + P95 latency callout
        ax0 = axes[0, col_idx]
        sub_p = s3d[(s3d["model"] == m) & (s3d["workload"] == "predictable_sequences")].set_index("config_id").loc[cfgs]
        t_m = sub_p["uncached_input_tokens_mean"].to_numpy() / 1000.0
        t_ci = sub_p["uncached_input_tokens_ci95"].to_numpy() / 1000.0
        ax0.bar(x, t_m, yerr=t_ci, capsize=3, color=clrs, width=0.62, edgecolor="#1e1e1e", linewidth=0.6)
        ax0.set_xticks(x)
        ax0.set_xticklabels(lbls, rotation=20, ha="right", fontsize=8.3)
        ax0.set_title(f"{m} ({hw_tags[m]})\nPredictable Seq.: Uncached Prefill Tokens")
        if col_idx == 0:
            ax0.set_ylabel("Uncached Input Tokens (Thousands)")
        ymax0 = float(np.max(t_m + t_ci))
        ax0.set_ylim(0, ymax0 * 1.24)
        lfu_t = float(t_m[0])
        for i, (val, ci_v) in enumerate(zip(t_m, t_ci)):
            pct = (1.0 - val / lfu_t) * 100.0
            txt = f"{val:.0f}k" if i == 0 else f"{val:.0f}k\n({-pct:+.1f}%)"
            ax0.text(i, val + ci_v + ymax0 * 0.02, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold" if i == 4 else "normal")

        # Row 1: Uniform — Real NVML GPU Energy (kJ)
        ax1 = axes[1, col_idx]
        sub_u = s3d[(s3d["model"] == m) & (s3d["workload"] == "uniform")].set_index("config_id").loc[cfgs]
        e_m = sub_u["energy_joules_mean"].to_numpy() / 1000.0
        e_ci = sub_u["energy_joules_ci95"].to_numpy() / 1000.0
        ax1.bar(x, e_m, yerr=e_ci, capsize=3, color=clrs, width=0.62, edgecolor="#1e1e1e", linewidth=0.6)
        ax1.set_xticks(x)
        ax1.set_xticklabels(lbls, rotation=20, ha="right", fontsize=8.3)
        ax1.set_title(f"{m}: Uniform Qasper\nTotal NVML GPU Energy (0.0% False Hits)")
        if col_idx == 0:
            ax1.set_ylabel("NVML GPU Energy (kJ, 450 Eval Reqs)")
        ymin1 = float(np.min(e_m - e_ci)) * 0.84
        ymax1 = float(np.max(e_m + e_ci)) * 1.12
        ax1.set_ylim(ymin1, ymax1)
        for i, (val, ci_v) in enumerate(zip(e_m, e_ci)):
            ax1.text(i, val + ci_v + (ymax1 - ymin1) * 0.02, f"{val:.2f} kJ", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if i == 4 else "normal")

    fig.suptitle("Experiment 3D: Production vLLM APC Multi-Model Scaling Across Qwen3-1.7B, 4B, and 8B (360 Trials, 5 Seeds, 600 Reqs)", y=1.01, fontsize=12.0, fontweight="bold")
    fig.tight_layout()
    out_p = fig_dir / "exp3d_vllm_multimodel.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_exp3e_narrativeqa_and_concurrent(v2_dir: Path, fig_dir: Path) -> Path:
    df_np = pd.read_csv(v2_dir / "narrativeqa_par" / "exp3_narrativeqa_vllm_predictable_sequences.csv")
    df_cu = pd.read_csv(v2_dir / "concurrent" / "exp3_concurrent_vllm_server_uniform.csv")
    df_cp = pd.read_csv(v2_dir / "concurrent" / "exp3_concurrent_vllm_server_predictable_sequences.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.4))

    # Panel (0,0): NarrativeQA Predictable Sequences — Real NVML Energy (kJ)
    nqa_cfgs = ["E_semantic_lfu", "F_static_concentration", "G_direct_only", "H_raw_counterfactual", "I_coordinated_counterfactual"]
    x0 = np.arange(len(nqa_cfgs))
    e_m = [df_np[df_np["config_id"] == c]["energy_joules"].mean() / 1000.0 for c in nqa_cfgs]
    e_ci = [ci95(df_np[df_np["config_id"] == c]["energy_joules"].to_numpy() / 1000.0) for c in nqa_cfgs]
    ax = axes[0, 0]
    ax.bar(x0, e_m, yerr=e_ci, capsize=3, color=[COLORS[c] for c in nqa_cfgs], width=0.58, edgecolor="#1e1e1e", linewidth=0.6)
    ax.set_xticks(x0)
    ax.set_xticklabels([LABELS[c] for c in nqa_cfgs], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("NVML GPU Energy (kJ, 5-Seed Mean +/- 95% CI)")
    ax.set_title("NarrativeQA (cal P/R = 2.76): Real GPU Energy\nVer C: -5.65% vs LFU (p=0.033, 5/5) at -13.4 pp HR")
    ax.set_ylim(28, float(np.max(np.array(e_m) + np.array(e_ci))) * 1.12)
    for i, (m, c) in enumerate(zip(e_m, e_ci)):
        ax.text(i, m + c + 0.35, f"{m:.2f} kJ", ha="center", va="bottom", fontsize=8.2, fontweight="bold" if i == 4 else "normal")

    # Panel (0,1): NarrativeQA Predictable Sequences — Uncached Prefill Tokens (k)
    t_m = [df_np[df_np["config_id"] == c]["uncached_input_tokens"].mean() / 1000.0 for c in nqa_cfgs]
    t_ci = [ci95(df_np[df_np["config_id"] == c]["uncached_input_tokens"].to_numpy() / 1000.0) for c in nqa_cfgs]
    ax = axes[0, 1]
    ax.bar(x0, t_m, yerr=t_ci, capsize=3, color=[COLORS[c] for c in nqa_cfgs], width=0.58, edgecolor="#1e1e1e", linewidth=0.6)
    ax.set_xticks(x0)
    ax.set_xticklabels([LABELS[c] for c in nqa_cfgs], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Uncached Input Tokens (Thousands)")
    ax.set_title("NarrativeQA (Qwen3-4B vLLM): Uncached Prefill Tokens\nVer C: -19.7% vs LFU (p=0.0012), -15.9% vs Ver A (p=0.0014)")
    ax.set_ylim(0, float(np.max(np.array(t_m) + np.array(t_ci))) * 1.22)
    for i, (m, c) in enumerate(zip(t_m, t_ci)):
        pct = (m / t_m[0] - 1.0) * 100.0
        txt = f"{m:.0f}k" if i == 0 else f"{m:.0f}k\n({pct:+.1f}%)"
        ax.text(i, m + c + 14, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold" if i == 4 else "normal")

    # Panel (1,0): Concurrent vLLM Continuous Batching — Uniform C=4 Energy (kJ)
    conc_cfgs = ["B_prefix_only", "E_semantic_lfu", "F_static_concentration", "G_direct_only", "I_coordinated_async"]
    xc = np.arange(len(conc_cfgs))
    sub_c4 = df_cu[df_cu["concurrency"] == 4]
    ce_m = [sub_c4[sub_c4["config_id"] == c]["energy_joules"].mean() / 1000.0 for c in conc_cfgs]
    ce_ci = [ci95(sub_c4[sub_c4["config_id"] == c]["energy_joules"].to_numpy() / 1000.0) for c in conc_cfgs]
    ax = axes[1, 0]
    ax.bar(xc, ce_m, yerr=ce_ci, capsize=3, color=[COLORS[c] for c in conc_cfgs], width=0.58, edgecolor="#1e1e1e", linewidth=0.6)
    ax.set_xticks(xc)
    ax.set_xticklabels([LABELS[c] for c in conc_cfgs], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("NVML GPU Energy (kJ, 5-Seed Mean +/- 95% CI)")
    ax.set_title("Concurrent vLLM Server (C=4, Uniform, Qwen3-4B)\nVer C Async: -8.2% Energy vs LFU (p=0.018, 5/5), +9% RPS")
    ax.set_ylim(0, float(np.max(np.array(ce_m) + np.array(ce_ci))) * 1.18)
    for i, (m, c) in enumerate(zip(ce_m, ce_ci)):
        ax.text(i, m + c + 0.9, f"{m:.1f} kJ", ha="center", va="bottom", fontsize=8.2, fontweight="bold" if i == 4 else "normal")

    # Panel (1,1): Concurrent vLLM Continuous Batching — Predictable Seq. C=8 Energy & RPS
    sub_c8 = df_cp[df_cp["concurrency"] == 8]
    c8_m = [sub_c8[sub_c8["config_id"] == c]["energy_joules"].mean() / 1000.0 for c in conc_cfgs]
    c8_ci = [ci95(sub_c8[sub_c8["config_id"] == c]["energy_joules"].to_numpy() / 1000.0) for c in conc_cfgs]
    c8_rps = [sub_c8[sub_c8["config_id"] == c]["throughput_rps"].mean() for c in conc_cfgs]
    ax = axes[1, 1]
    ax.bar(xc, c8_m, yerr=c8_ci, capsize=3, color=[COLORS[c] for c in conc_cfgs], width=0.58, edgecolor="#1e1e1e", linewidth=0.6)
    ax.set_xticks(xc)
    ax.set_xticklabels([LABELS[c] for c in conc_cfgs], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("NVML GPU Energy (kJ, 5-Seed Mean +/- 95% CI)")
    ax.set_title("Concurrent vLLM Server (C=8, Predictable Seq., Qwen3-4B)\nVer C Async #1 Energy & Throughput (4.04 RPS, -3.3% vs Ver A, 5/5)")
    ax.set_ylim(0, float(np.max(np.array(c8_m) + np.array(c8_ci))) * 1.20)
    for i, (m, c, rps) in enumerate(zip(c8_m, c8_ci, c8_rps)):
        ax.text(i, m + c + 1.0, f"{m:.1f} kJ\n({rps:.2f} rps)", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if i == 4 else "normal")

    fig.suptitle("Second Dataset (NarrativeQA) & Concurrent Multi-User vLLM Continuous Batching (160 Real GPU Trials, 5 Seeds)", y=1.01, fontsize=12.0, fontweight="bold")
    fig.tight_layout()
    out_p = fig_dir / "exp3e_narrativeqa_and_concurrent.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_exp3f_threshold_and_calibration(v2_dir: Path, fig_dir: Path) -> Path:
    df_thr = pd.read_csv(v2_dir / "threshold_par" / "exp3_threshold_vllm.csv")
    df_uncal = pd.read_csv(v2_dir / "calib_ablation_uncal" / "exp3_vllm_predictable_sequences.csv")
    df_lcal = pd.read_csv(v2_dir / "calib_ablation_livecal" / "exp3_vllm_predictable_sequences.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))

    # Left: Adversarial Near-Miss Threshold Sensitivity (Energy & False Hit vs tau)
    ax1 = axes[0]
    taus = sorted(df_thr["sim_threshold"].unique())
    for cid, lbl, clr, mk in [
        ("E_semantic_lfu", "Sem. LFU (Energy)", "#3d5a80", "o"),
        ("I_coordinated_counterfactual", "Ver C Ours (Energy)", "#081c15", "*"),
    ]:
        ms = [df_thr[(df_thr["sim_threshold"] == t) & (df_thr["config_id"] == cid)]["energy_joules"].mean() / 1000.0 for t in taus]
        cis = [ci95(df_thr[(df_thr["sim_threshold"] == t) & (df_thr["config_id"] == cid)]["energy_joules"].to_numpy() / 1000.0) for t in taus]
        ax1.errorbar(taus, ms, yerr=cis, label=lbl, color=clr, marker=mk, linewidth=2.0, markersize=7.5 if mk == "*" else 5.5, capsize=3)
    ax1.set_xlabel("Cosine Similarity Threshold ($\\tau$, all-MiniLM-L6-v2)")
    ax1.set_ylabel("NVML GPU Energy (kJ, 5-Seed Mean +/- 95% CI)")
    ax1.set_title("Exp 3F: Adversarial Near-Miss Sensitivity\nVer C Lower Energy at Every Usable $\\tau \\in [0.82, 0.94]$")
    ax1.set_xticks(taus)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    fh_lfu = [df_thr[(df_thr["sim_threshold"] == t) & (df_thr["config_id"] == "E_semantic_lfu")]["false_cache_reuse_rate_pct"].mean() for t in taus]
    fh_vc = [df_thr[(df_thr["sim_threshold"] == t) & (df_thr["config_id"] == "I_coordinated_counterfactual")]["false_cache_reuse_rate_pct"].mean() for t in taus]
    ax1_r.plot(taus, fh_lfu, linestyle="--", color="#e07a5f", marker="^", alpha=0.8, label="False Hit % (LFU)")
    ax1_r.plot(taus, fh_vc, linestyle=":", color="#c1121f", marker="s", alpha=0.85, label="False Hit % (Ver C)")
    ax1_r.set_ylabel("Adversarial False Cache Reuse Rate (%)", color="#c1121f")
    ax1_r.tick_params(axis="y", labelcolor="#c1121f")
    ax1_r.set_ylim(0, 30)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.6, ncol=2)

    # Right: Short-Context Calibration Ablation (Uncalibrated vs Live Calibrated)
    ax2 = axes[1]
    cal_cfgs = ["E_semantic_lfu", "F_static_concentration", "G_direct_only", "H_raw_counterfactual", "I_coordinated_counterfactual"]
    x2 = np.arange(len(cal_cfgs))
    w = 0.36
    u_m = [df_uncal[df_uncal["config_id"] == c]["energy_joules"].mean() / 1000.0 for c in cal_cfgs]
    u_ci = [ci95(df_uncal[df_uncal["config_id"] == c]["energy_joules"].to_numpy() / 1000.0) for c in cal_cfgs]
    l_m = [df_lcal[df_lcal["config_id"] == c]["energy_joules"].mean() / 1000.0 for c in cal_cfgs]
    l_ci = [ci95(df_lcal[df_lcal["config_id"] == c]["energy_joules"].to_numpy() / 1000.0) for c in cal_cfgs]

    ax2.bar(x2 - w / 2, u_m, width=w, yerr=u_ci, capsize=3, color="#adb5bd", edgecolor="#1e1e1e", linewidth=0.6, label="Uncalibrated (Uncalibrated (fixed P))")
    ax2.bar(x2 + w / 2, l_m, width=w, yerr=l_ci, capsize=3, color="#2d6a4f", edgecolor="#1e1e1e", linewidth=0.6, label="Live Hardware Calibration (cal P/R = 1.53)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([LABELS[c] for c in cal_cfgs], rotation=18, ha="right", fontsize=8.4)
    ax2.set_ylabel("NVML GPU Energy (kJ, 450 Eval Reqs)")
    ax2.set_title("Short-Context Calibration Ablation (6k Chars / 128 Decode)\nLive Calibration Cuts Ver C Energy by -14.0% Automatically")
    ax2.set_ylim(0, float(np.max(np.array(u_m) + np.array(u_ci))) * 1.24)
    ax2.legend(fontsize=8.0, loc="upper left")
    for i in (2, 3, 4):
        pct = (l_m[i] / u_m[i] - 1.0) * 100.0
        ax2.text(i + w / 2, l_m[i] + l_ci[i] + 0.45, f"{pct:+.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#081c15")

    fig.tight_layout()
    out_p = fig_dir / "exp3f_threshold_and_calibration.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


if __name__ == "__main__":
    proj = Path(__file__).resolve().parent.parent
    v2 = proj / "results" / "exp3_vllm_csl_v2"
    fdir = proj / "results" / "figures"
    pdir = proj / "paper" / "images"
    pdir.mkdir(parents=True, exist_ok=True)
    for fn in (plot_exp3d_multimodel, plot_exp3e_narrativeqa_and_concurrent, plot_exp3f_threshold_and_calibration):
        out = fn(v2, fdir)
        shutil.copy2(out, pdir / out.name)
        print("Generated & copied:", out)
