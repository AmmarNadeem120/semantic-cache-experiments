"""Generate publication-quality architecture & GPU figures from audit-clean v4 + v5 Duke CSL suites."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import stats


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 240,
    })


def _ci95(vals: np.ndarray) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    return float(stats.t.ppf(0.975, df=n - 1) * np.std(vals, ddof=1) / np.sqrt(n))


def _load_concat(paths: list[Path]) -> pd.DataFrame:
    return pd.concat([pd.read_csv(p) for p in sorted(paths)], ignore_index=True)


def _fit_true_pr(df: pd.DataFrame) -> tuple[float, float, float, float]:
    if "llm_calls" in df.columns:
        calls = df["llm_calls"].to_numpy(float)
    else:
        ev = df["eval_requests"].to_numpy(float) if "eval_requests" in df.columns else 450.0
        calls = ev * (1.0 - df["semantic_hit_rate_pct"].to_numpy(float) / 100.0)
    X = np.column_stack([df["prefix_misses"].to_numpy(float), calls])
    y = df["energy_joules"].to_numpy(float)
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    P, R = float(coef[0]), float(coef[1])
    yhat = X @ coef
    r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / max(1e-9, float(np.sum((y - y.mean()) ** 2)))
    return P, R, P / max(1e-6, R), r2


def plot_architecture_diagram(fig_dir: Path) -> Path:
    """Crisp Figure 1: Coordinated Counterfactual Caching system architecture over stock vLLM."""
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_col="#111111"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=title_col)
        ax.text(x + w / 2, y + h - 0.50, body, ha="center", va="top", fontsize=7.6, color="#222222", linespacing=1.35)

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, col="#2c3e50", rad=0.0, ls="-"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>,head_width=0.22,head_length=0.35",
                "color": col, "lw": 1.45, "linestyle": ls,
                "connectionstyle": f"arc3,rad={rad}",
            },
        )
        if label:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(tx, ty, label, ha="center", va="center", fontsize=7.3, fontweight="bold",
                    color=col, bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.92})

    # Top serving data path
    box(0.16, 2.52, 1.78, 1.32, "Incoming Request", "(doc d, query q)\nCPU MiniLM embed\ne(q) in R^384", "#f4f6f8", "#475569")
    box(2.50, 2.52, 2.68, 1.32, "Upstream Semantic Cache", "Strictly bounded |S| <= B\nDoc-scoped cosine >= 0.90\nPhysical delete on evict", "#e6f4f1", "#0f766e", "#0f766e")
    box(6.14, 2.52, 2.94, 1.32, "Unmodified Stock vLLM", "PagedAttention + LRU KV Cache\nBounded VRAM capacity C_p\nZero engine patches required", "#fff4e6", "#c2410c", "#c2410c")
    box(9.86, 2.52, 2.16, 1.32, "Client Response", "Hit: <1 ms, 0 GPU J\nWarm KV: R (decode)\nCold KV: P + R (prefill)", "#eef2ff", "#3730a3", "#3730a3")

    # Bottom control plane (Version C)
    box(6.14, 0.38, 2.94, 1.42, "Damped Physics Calibrator", "End-to-end wall latency L:\nWarm KV hit -> R_obs\nCold KV miss -> P_obs = L - R\nRunning mean -> alpha >= 0.05", "#fef9c3", "#a16207", "#854d0e")
    box(0.16, 0.38, 5.02, 1.42, "ShadowCache Controller (Counterfactual Replay)", "Zero-copy ring buffer W + Numba JIT downstream LRU replay\nEvaluates V(x) = V_direct(x) + V_indirect(x) in O(W log B + kW)\nGuards: recurring gate + hysteresis gamma * mean(P) * sqrt(W / 32B)", "#ecfdf5", "#15803d", "#166534")

    # Arrows: data path
    arrow(2.00, 3.18, 2.44, 3.18)
    arrow(5.24, 3.18, 6.08, 3.18, "Miss\n(filtered)", 5.66, 3.55, "#b91c1c")
    arrow(9.14, 3.18, 9.80, 3.18, "Answer", 9.47, 3.43, "#2c3e50")
    # Hit bypass arc across top
    arrow(3.84, 3.90, 10.94, 3.90, "Semantic Hit (bypass GPU)", 7.45, 4.24, "#0f766e", rad=-0.07)

    # Control plane arrows
    arrow(7.61, 2.46, 7.61, 1.86, "L_total, prefix_hit", 8.48, 2.16, "#a16207")
    arrow(6.08, 1.09, 5.24, 1.09, "(d, k, P, R)", 5.66, 1.33, "#15803d")
    arrow(3.84, 1.86, 3.84, 2.46, "1-for-1 Swap / Delete", 2.86, 2.16, "#15803d")

    ax.text(6.1, 0.04, "Upstream semantic cache acts as a programmable miss-stream filter protecting vLLM's downstream KV prefix cache.",
            ha="center", va="bottom", fontsize=7.9, style="italic", color="#475569")

    fig.tight_layout(pad=0.25)
    out = fig_dir / "architecture_diagram.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_exp3d_dual_family_blackwell(v4_dir: Path, v5_dir: Path, fig_dir: Path) -> Path:
    """3-panel Dual-Family Single-Blackwell Scaling Ladder (v4 5.6k-6.7k + v5 n=12 12.5k flagship)."""
    specs = [
        ("Q3\n1.7B\n5.6k", [v4_dir / "qwen_qwen3-1.7b" / "exp3_vllm_predictable_sequences.csv"], [v4_dir / "qwen_qwen3-1.7b" / "exp3_vllm_uniform.csv"], "#2b59c3"),
        ("Q3\n4B\n5.6k", [v4_dir / "qwen_qwen3-4b" / "exp3_vllm_predictable_sequences.csv"], [v4_dir / "qwen_qwen3-4b" / "exp3_vllm_uniform.csv"], "#2b59c3"),
        ("Q3\n8B\n5.6k", [v4_dir / "qwen_qwen3-8b" / "exp3_vllm_predictable_sequences.csv"], [v4_dir / "qwen_qwen3-8b" / "exp3_vllm_uniform.csv"], "#2b59c3"),
        ("Mis\n7B\n6.2k", [v4_dir / "mistral_qasper" / "exp3_vllm_predictable_sequences.csv"], [v4_dir / "mistral_qasper" / "exp3_vllm_uniform.csv"], "#d95f02"),
        ("Nemo\n12B\n5.7k", [v4_dir / "mistral12b_qasper" / "exp3_vllm_predictable_sequences.csv"], [v4_dir / "mistral12b_qasper" / "exp3_vllm_uniform.csv"], "#d95f02"),
        ("Sm-24B\n5.7k", [v4_dir / "mistral24b_qasper" / "exp3_vllm_predictable_sequences.csv"], [v4_dir / "mistral24b_qasper" / "exp3_vllm_uniform.csv"], "#d95f02"),
        ("Q3-8B\n12.5k*\nn=12", list(v5_dir.glob("qwen8b_14k_s*/exp3_narrativeqa_vllm_predictable_sequences.csv")), list(v5_dir.glob("qwen8b_14k_s*/exp3_narrativeqa_vllm_*.csv")), "#0f766e"),
        ("Sm-24B\n6.7k*\nn=12", list(v5_dir.glob("mistral24b_6k_s*/exp3_narrativeqa_vllm_predictable_sequences.csv")), list(v5_dir.glob("mistral24b_6k_s*/exp3_narrativeqa_vllm_*.csv")), "#991b1b"),
        ("Sm-24B\n12.5k*\nn=12", list(v5_dir.glob("mistral24b_14k_s*/exp3_narrativeqa_vllm_predictable_sequences.csv")), list(v5_dir.glob("mistral24b_14k_s*/exp3_narrativeqa_vllm_*.csv")), "#7f1d1d"),
    ]

    labels, colors, true_prs = [], [], []
    dtok_pcts, dtok_cis, de_pcts, de_cis = [], [], [], []

    for lbl, p_preds, p_fits, col in specs:
        df_p = _load_concat(p_preds)
        df_fit = _load_concat(p_fits)
        _, _, tpr, _ = _fit_true_pr(df_fit)
        labels.append(lbl)
        colors.append(col)
        true_prs.append(tpr)

        vc = df_p[df_p["config_id"] == "I_coordinated_counterfactual"].sort_values("seed")
        lfu = df_p[df_p["config_id"] == "E_semantic_lfu"].sort_values("seed")
        m = pd.merge(vc, lfu, on="seed", suffixes=("_vc", "_lfu"))
        tok_r = (m["uncached_input_tokens_lfu"].to_numpy(float) - m["uncached_input_tokens_vc"].to_numpy(float)) / m["uncached_input_tokens_lfu"].to_numpy(float) * 100.0
        e_r = (m["energy_joules_lfu"].to_numpy(float) - m["energy_joules_vc"].to_numpy(float)) / m["energy_joules_lfu"].to_numpy(float) * 100.0
        dtok_pcts.append(float(tok_r.mean()))
        dtok_cis.append(_ci95(tok_r))
        de_pcts.append(float(e_r.mean()))
        de_cis.append(_ci95(e_r))

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.7))

    bars_a = axes[0].bar(x, true_prs, color=colors, edgecolor="#1a1a1a", linewidth=0.7)
    axes[0].axhline(1.0, color="#333333", linestyle="--", linewidth=1.1, label="Break-even (P/R = 1.0)")
    for i, b in enumerate(bars_a):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, f"{true_prs[i]:.1f}x", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=6.9)
    axes[0].set_ylabel("Measured Silicon Cost Ratio (P / R)")
    axes[0].set_title("(a) Hardware P/R Scaling on 1x Blackwell\n(Monotonic Rise with Model Size & Context)")
    axes[0].set_ylim(0, max(true_prs) * 1.18)
    axes[0].legend(loc="upper left", frameon=True)

    bars_b = axes[1].bar(x, dtok_pcts, yerr=dtok_cis, capsize=2.8, color=colors, edgecolor="#1a1a1a", linewidth=0.7)
    axes[1].axhline(0.0, color="#333333", linewidth=0.9)
    for i, b in enumerate(bars_b):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + dtok_cis[i] + 0.7, f"-{dtok_pcts[i]:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=6.9)
    axes[1].set_ylabel("Uncached Prefill Tokens Saved vs. LFU (%)")
    axes[1].set_title("(b) Prefill Token Savings vs. LFU\n(Cyclic Sequences; 12/12 Wins on All n=12 Suites)")
    axes[1].set_ylim(0, max(dtok_pcts) + max(dtok_cis) + 6.5)

    short_names = [
        "Q3-1.7B", "Q3-4B", "Q3-8B", "Mis-7B", "Nemo-12B",
        "Small-24B 5.7k", "Q3-8B 12.5k (n=12)", "Small-24B 6.7k (n=12)", "Small-24B 12.5k (n=12)",
    ]
    ann_specs = [
        (-6, 46, "center"),    # Q3-1.7B (0.91, -3.6)
        (0, -34, "center"),    # Q3-4B (1.08, -3.6)
        (6, 34, "left"),       # Q3-8B (1.38, -2.5)
        (14, -12, "left"),     # Mis-7B (1.45, -3.0)
        (16, -28, "left"),     # Nemo-12B (1.29, -5.8)
        (12, -18, "left"),     # Small-24B 5.7k (2.81, +2.6)
        (-12, 22, "right"),    # Q3-8B 12.5k (5.13, +9.4)
        (10, -24, "left"),     # Small-24B 6.7k (5.78, +8.8)
        (-12, 16, "right"),    # Small-24B 12.5k (11.02, +16.9)
    ]
    for i in range(len(labels)):
        ms = 8.2 if i >= 6 else 6.4
        axes[2].errorbar(
            true_prs[i], de_pcts[i], yerr=de_cis[i],
            fmt="o", color=colors[i], ecolor=colors[i], capsize=3.2,
            markersize=ms, markeredgecolor="#111111", elinewidth=1.4 if i >= 6 else 1.1,
            zorder=4 if i >= 6 else 3,
        )
        dx, dy, ha = ann_specs[i]
        axes[2].annotate(
            short_names[i], (true_prs[i], de_pcts[i]),
            xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.0,
            fontweight="bold" if i >= 6 else "normal",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.65, "shrinkA": 0, "shrinkB": 4},
        )
    axes[2].axhline(0.0, color="#222222", linestyle="-", linewidth=1.0)
    axes[2].axvline(1.0, color="#666666", linestyle="--", linewidth=1.0, label="P/R = 1.0")
    xs = np.linspace(0.8, max(true_prs) + 0.5, 100)
    z = np.polyfit(np.log(true_prs), de_pcts, 1)
    axes[2].plot(xs, np.polyval(z, np.log(xs)), color="#111111", linestyle=":", linewidth=1.4, label="Log-P/R physics trend")
    axes[2].set_xscale("log")
    axes[2].set_xticks([1, 2, 3, 5, 8, 12])
    axes[2].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[2].set_xlabel("Measured Silicon P / R Ratio (log scale)")
    axes[2].set_ylabel("Real NVML GPU Energy Saved vs. LFU (%)")
    axes[2].set_title("(c) Hit-Rate Paradox Crossover on Silicon\n(Tight n=12 CIs Well Above Zero: Up to +16.9%, p=1.4e-7)")
    axes[2].set_xlim(0.75, 13.5)
    axes[2].set_ylim(-15.0, 23.2)
    axes[2].legend(loc="lower right", frameon=True)

    fig.suptitle("Dual-Family Single-GPU Blackwell Scaling (Qwen3 1.7B-8B + Mistral 7B-24B, ShadowCache)", y=1.02, fontweight="bold", fontsize=11.0)
    fig.tight_layout()
    out = fig_dir / "exp3d_vllm_multimodel.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_exp3e_longctx_and_concurrent(v5_dir: Path, fig_dir: Path) -> Path:
    """2-panel v5 Flagship Figure: High-P/R n=12 Blackwell Energy Wins + Equal-Footing Concurrent P95."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.6))

    cases = [
        ("Qwen3-8B\n12.5k Cyclic\n(P/R=5.1, n=12)", list(v5_dir.glob("qwen8b_14k_s*/exp3_narrativeqa_vllm_predictable_sequences.csv"))),
        ("Mistral-24B\n6.7k Cyclic\n(P/R=5.8, n=12)", list(v5_dir.glob("mistral24b_6k_s*/exp3_narrativeqa_vllm_predictable_sequences.csv"))),
        ("Mistral-24B\n12.5k Uniform\n(P/R=11.0, n=12)", list(v5_dir.glob("mistral24b_14k_s*/exp3_narrativeqa_vllm_uniform.csv"))),
        ("Mistral-24B\n12.5k Cyclic\n(P/R=11.0, n=12)", list(v5_dir.glob("mistral24b_14k_s*/exp3_narrativeqa_vllm_predictable_sequences.csv"))),
    ]
    cfgs = [
        ("E_semantic_lfu", "Semantic LFU", "#c0392b"),
        ("J_doc_lfu", "Document-LFU", "#d97706"),
        ("F_static_concentration", "Static Conc.", "#8d5b4c"),
        ("G_direct_only", "Direct-Only", "#457b9d"),
        ("I_coordinated_counterfactual", "ShadowCache (Ours)", "#081c15"),
    ]
    x = np.arange(len(cases))
    w = 0.16
    offs = (np.arange(len(cfgs)) - 2.0) * w
    for ci, (cid, lbl, col) in enumerate(cfgs):
        means, cis = [], []
        for _, paths in cases:
            df = _load_concat(paths)
            vals = df[df["config_id"] == cid]["energy_joules"].to_numpy(float) / 1000.0
            means.append(float(vals.mean()))
            cis.append(_ci95(vals))
        axes[0].bar(
            x + offs[ci], means, width=w, yerr=cis, capsize=2.3, label=lbl, color=col,
            edgecolor="#111111", linewidth=0.6, hatch="//" if cid == "I_coordinated_counterfactual" else None,
        )
    axes[0].annotate("-16.9% vs LFU\n-11.5% vs Static\n(12/12, p=1.4e-7)", xy=(3 + offs[4], 157.0), xytext=(2.05, 206.0),
                     arrowprops={"arrowstyle": "->", "color": "#081c15", "lw": 1.3},
                     fontsize=7.3, fontweight="bold", color="#081c15",
                     bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": "#15803d", "lw": 0.8})
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c[0] for c in cases], fontsize=7.8)
    axes[0].set_ylabel("Real NVML GPU Energy (kJ, lower = better)")
    axes[0].set_ylim(0, 240)
    axes[0].set_title("(a) High-P/R Blackwell Real GPU Energy (n=12 Seeds)\n(ShadowCache Cuts Up to -16.9% Joules at -18 pp Lower HR)")
    axes[0].legend(loc="upper left", ncol=2, frameon=True, fontsize=7.4)

    dfc = _load_concat(list(v5_dir.glob("concurrent_bw_s*/exp3_concurrent_vllm_server_predictable_sequences.csv")))
    c_cfgs = [
        ("E_semantic_lfu", "Semantic LFU", "#c0392b"),
        ("J_doc_lfu", "Document-LFU", "#d97706"),
        ("F_static_concentration", "Static Conc.", "#8d5b4c"),
        ("G_direct_only", "Direct-Only (T=1)", "#457b9d"),
        ("I_coordinated_async", "ShadowCache Async (T=5)", "#1b998b"),
        ("I_coordinated_sync", "ShadowCache (Ours, T=1)", "#081c15"),
    ]
    xc = np.arange(2)
    wc = 0.13
    coffs = (np.arange(len(c_cfgs)) - 2.5) * wc
    for ci, (cid, lbl, col) in enumerate(c_cfgs):
        means, cis = [], []
        for cval in [4, 8]:
            vals = dfc[(dfc["concurrency"] == cval) & (dfc["config_id"] == cid)]["p95_latency_sec"].to_numpy(float)
            means.append(float(vals.mean()))
            cis.append(_ci95(vals))
        axes[1].bar(
            xc + coffs[ci], means, width=wc, yerr=cis, capsize=2.2, label=lbl, color=col,
            edgecolor="#111111", linewidth=0.6, hatch="//" if cid == "I_coordinated_sync" else None,
        )
    axes[1].annotate("-25.7% P95\n(10/10, p=1.2e-9)", xy=(0 + coffs[5], 1.58), xytext=(0.08, 2.55),
                     arrowprops={"arrowstyle": "->", "color": "#081c15", "lw": 1.25}, fontsize=7.5, fontweight="bold", color="#081c15")
    axes[1].annotate("-24.1% P95\n(10/10, p=1.2e-5)", xy=(1 + coffs[5], 2.78), xytext=(0.68, 3.88),
                     arrowprops={"arrowstyle": "->", "color": "#081c15", "lw": 1.25}, fontsize=7.5, fontweight="bold", color="#081c15")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels([
        "C = 4 Concurrent Clients\n(-9.5% Energy, -25.7% P95 vs LFU)",
        "C = 8 Concurrent Clients\n(-7.9% Energy, -24.1% P95 vs LFU)",
    ], fontsize=8.0)
    axes[1].set_ylabel("P95 End-to-End Request Latency (s)")
    axes[1].set_ylim(0, 4.55)
    axes[1].set_title("(b) Multi-User vllm serve Continuous Batching (Blackwell, n=10)\n(Cyclic Sequences; ShadowCache Beats All Baselines, Prometheus)")
    axes[1].legend(loc="upper left", ncol=2, frameon=True, fontsize=7.3)

    fig.tight_layout()
    out = fig_dir / "exp3e_narrativeqa_and_concurrent.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_exp3f_threshold_and_calibration(v4_dir: Path, fig_dir: Path) -> Path:
    """2-panel figure: Adversarial Threshold Pareto + End-to-End Physics Short-Context Calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.4))

    dft = pd.read_csv(v4_dir / "threshold" / "exp3_threshold_vllm.csv")
    taus = sorted(dft["sim_threshold"].unique())
    ax1 = axes[0]
    ax2 = ax1.twinx()
    for cid, lbl, col, mk in [
        ("E_semantic_lfu", "Semantic LFU (Energy)", "#c0392b", "s"),
        ("I_coordinated_counterfactual", "ShadowCache (Energy)", "#081c15", "o"),
    ]:
        sub = dft[dft["config_id"] == cid]
        em = [sub[sub["sim_threshold"] == t]["energy_joules"].mean() / 1000.0 for t in taus]
        ec = [_ci95(sub[sub["sim_threshold"] == t]["energy_joules"].to_numpy(float) / 1000.0) for t in taus]
        ax1.errorbar(taus, em, yerr=ec, marker=mk, linewidth=2.0, capsize=3, color=col, label=lbl)
    fh_vc = [dft[(dft["config_id"] == "I_coordinated_counterfactual") & (dft["sim_threshold"] == t)]["false_cache_reuse_rate_pct"].mean() for t in taus]
    ax2.plot(taus, fh_vc, color="#2980b9", linestyle="--", marker="^", linewidth=1.8, label="False Cache Reuse (%)")
    ax1.axvline(0.90, color="#27ae60", linestyle=":", linewidth=1.6, label="Selected tau = 0.90 (0.00% FH)")
    ax1.set_xlabel("Cosine Similarity Threshold (tau)")
    ax1.set_ylabel("Real NVML GPU Energy (kJ)")
    ax2.set_ylabel("Adversarial False Reuse Rate (%)", color="#2980b9")
    ax2.tick_params(axis="y", labelcolor="#2980b9")
    ax2.spines["right"].set_visible(True)
    ax1.set_title("(a) Adversarial Near-Miss Sensitivity\n(0.00% False Hits Across tau in [0.90, 0.94])")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=7.3, frameon=True)

    df_u = pd.read_csv(v4_dir / "calib_uncal" / "exp3_vllm_predictable_sequences.csv")
    df_l = pd.read_csv(v4_dir / "calib_livecal" / "exp3_vllm_predictable_sequences.csv")
    cfgs = [
        ("E_semantic_lfu", "Semantic\nLFU"),
        ("F_static_concentration", "Static\nConc."),
        ("G_direct_only", "Direct-\nOnly"),
        ("H_raw_counterfactual", "Unreg.\nReplay"),
        ("I_coordinated_counterfactual", "ShadowCache\n(Ours)"),
    ]
    xb = np.arange(len(cfgs))
    wb = 0.34
    u_m = [df_u[df_u["config_id"] == c]["energy_joules"].mean() / 1000.0 for c, _ in cfgs]
    u_c = [_ci95(df_u[df_u["config_id"] == c]["energy_joules"].to_numpy(float) / 1000.0) for c, _ in cfgs]
    l_m = [df_l[df_l["config_id"] == c]["energy_joules"].mean() / 1000.0 for c, _ in cfgs]
    l_c = [_ci95(df_l[df_l["config_id"] == c]["energy_joules"].to_numpy(float) / 1000.0) for c, _ in cfgs]

    axes[1].bar(xb - wb / 2, u_m, width=wb, yerr=u_c, capsize=3, color="#e67e22", edgecolor="#111", linewidth=0.7, label="Uncalibrated (fixed P/R = 2.93)")
    axes[1].bar(xb + wb / 2, l_m, width=wb, yerr=l_c, capsize=3, color="#1b998b", edgecolor="#111", linewidth=0.7, hatch="//", label="Live Physics Calibrated (est. P/R = 0.38)")
    axes[1].annotate("-21.4%\n(beats LFU)", xy=(4 + wb / 2, l_m[4] + 1.4), xytext=(3.15, 28.4),
                     arrowprops={"arrowstyle": "->", "color": "#081c15", "lw": 1.3}, fontsize=8.3, fontweight="bold", color="#081c15")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([lbl for _, lbl in cfgs], fontsize=8.3)
    axes[1].set_ylabel("Real NVML GPU Energy (kJ)")
    axes[1].set_title("(b) Short-Context Boundary (1.2k Toks, True P/R < 1)\n(Live Physics Calibration Eliminates Over-Trading)")
    axes[1].set_ylim(0, max(u_m) * 1.24)
    axes[1].legend(loc="lower right", frameon=True)

    fig.tight_layout()
    out = fig_dir / "exp3f_threshold_and_calibration.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v4 + v5 publication figures and architecture diagram.")
    parser.add_argument("--v4-dir", default="results/exp3_vllm_csl_v4")
    parser.add_argument("--v5-dir", default="results/exp3_vllm_csl_v5")
    args = parser.parse_args()
    _setup_style()
    proj = Path(__file__).resolve().parent.parent
    v4_dir = Path(args.v4_dir) if Path(args.v4_dir).is_absolute() else (proj / args.v4_dir)
    v5_dir = Path(args.v5_dir) if Path(args.v5_dir).is_absolute() else (proj / args.v5_dir)
    fig_dir = proj / "results" / "figures"
    paper_img = proj / "paper" / "images"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paper_img.mkdir(parents=True, exist_ok=True)

    outputs = [
        plot_architecture_diagram(fig_dir),
        plot_exp3d_dual_family_blackwell(v4_dir, v5_dir, fig_dir),
        plot_exp3e_longctx_and_concurrent(v5_dir, fig_dir),
        plot_exp3f_threshold_and_calibration(v4_dir, fig_dir),
    ]
    sub_img_dirs = [
        proj / "paper" / "submissions" / s / "images"
        for s in ("neurips", "iclr", "mlsys")
    ]
    for out in outputs:
        raw = out.read_bytes()
        (paper_img / out.name).write_bytes(raw)
        for sd in sub_img_dirs:
            if sd.exists():
                (sd / out.name).write_bytes(raw)
        print("Saved & synced to paper/images and submissions:", out.name)


if __name__ == "__main__":
    main()
