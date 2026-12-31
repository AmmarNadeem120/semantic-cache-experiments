"""Comprehensive statistical analysis for the v5 NeurIPS/ICLR/MLSys Blackwell + BurstGPT suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _analyze_suite(
    v5_dir: Path,
    name: str,
    globs: list[str],
    focal: str = "I_coordinated_counterfactual",
    group_cols: list[str] | None = None,
    out_rows: list[dict[str, Any]] | None = None,
    ols_rows: list[dict[str, Any]] | None = None,
) -> None:
    group_cols = group_cols or ["workload"]
    frames = []
    for g in globs:
        for p in sorted(v5_dir.glob(g)):
            frames.append(pd.read_csv(p))
    if not frames:
        print(f"Skipping {name}: no files matched {globs}")
        return
    df = pd.concat(frames, ignore_index=True)
    nvml_pos = int((df["energy_joules"] > 0).sum())
    print(f"\n==================== {name} (rows={len(df)}, NVML>0={nvml_pos}/{len(df)}) ====================")

    if "prefix_misses" in df.columns and "llm_calls" in df.columns:
        X = np.column_stack([df["prefix_misses"].to_numpy(float), df["llm_calls"].to_numpy(float)])
        y = df["energy_joules"].to_numpy(float)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        yhat = X @ coef
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / ss_tot if ss_tot > 0 else 0.0
        toks = (df["uncached_input_tokens"] + df["cached_input_tokens"]) / df["llm_calls"].clip(lower=1)
        pr_true = float(coef[0] / coef[1]) if coef[1] > 0 else 0.0
        print(
            f"OLS Energy Fit: P={coef[0]:.1f} J, R={coef[1]:.1f} J, "
            f"True P/R={pr_true:.2f}x, R^2={r2:.4f}, mean_toks={toks.mean():.0f}"
        )
        if ols_rows is not None:
            ols_rows.append(
                {
                    "suite": name,
                    "n_rows": len(df),
                    "mean_prompt_toks": float(toks.mean()),
                    "P_joules": float(coef[0]),
                    "R_joules": float(coef[1]),
                    "true_P_over_R": pr_true,
                    "r2": r2,
                }
            )

    agg_candidates = [
        "energy_joules",
        "eval_wall_sec",
        "uncached_input_tokens",
        "p95_latency_sec",
        "semantic_hit_rate_pct",
        "false_cache_reuse_rate_pct",
        "mean_f1",
        "calibrated_p_over_r",
    ]
    baselines = [
        "E_semantic_lfu",
        "F_static_concentration",
        "J_doc_lfu",
        "G_direct_only",
        "H_raw_counterfactual",
        "I_coordinated_async",
    ]

    for gvals, sub in df.groupby(group_cols):
        print(f"--- Group: {gvals} ---")
        agg_cols = [c for c in agg_candidates if c in sub.columns]
        print(sub.groupby("config_id")[agg_cols].mean().round(3).to_string())
        f_df = sub[sub["config_id"] == focal].sort_values("seed")
        for b_cfg in baselines:
            if b_cfg == focal or b_cfg not in sub["config_id"].values:
                continue
            b_df = sub[sub["config_id"] == b_cfg].sort_values("seed")
            m = pd.merge(f_df, b_df, on="seed", suffixes=("_f", "_b"))
            if len(m) < 2:
                continue
            parts = []
            for met in ["energy_joules", "eval_wall_sec", "uncached_input_tokens", "p95_latency_sec"]:
                if f"{met}_f" not in m.columns:
                    continue
                fv = m[f"{met}_f"].to_numpy(float)
                bv = m[f"{met}_b"].to_numpy(float)
                diff = bv - fv
                pct_arr = diff / bv * 100.0
                pct_mean = (bv.mean() - fv.mean()) / bv.mean() * 100.0
                _, p_val = stats.ttest_rel(bv, fv)
                try:
                    _, w_val = stats.wilcoxon(diff)
                except ValueError:
                    w_val = 1.0
                sd = float(diff.std(ddof=1))
                d = float(diff.mean() / sd) if sd > 0 else 0.0
                tcrit = float(stats.t.ppf(0.975, len(m) - 1))
                ci = tcrit * float(pct_arr.std(ddof=1)) / np.sqrt(len(m))
                wins = int((diff > 0).sum())
                parts.append(
                    f"{met[:4]}={pct_mean:+.2f}%[{pct_arr.mean()-ci:+.1f},{pct_arr.mean()+ci:+.1f}]"
                    f"(p={p_val:.4g},w={w_val:.4g},d={d:.2f},{wins}/{len(m)})"
                )
                if out_rows is not None:
                    out_rows.append(
                        {
                            "suite": name,
                            "group": str(gvals),
                            "focal": focal,
                            "baseline": b_cfg,
                            "metric": met,
                            "focal_mean": float(fv.mean()),
                            "baseline_mean": float(bv.mean()),
                            "pct_saved": float(pct_mean),
                            "ci95_lo": float(pct_arr.mean() - ci),
                            "ci95_hi": float(pct_arr.mean() + ci),
                            "cohens_d": d,
                            "paired_t_p": float(p_val),
                            "wilcoxon_p": float(w_val),
                            "wins": wins,
                            "n_seeds": len(m),
                        }
                    )
            print(f"  {focal[:14]} vs {b_cfg[:20]:20s}: " + " | ".join(parts))


def main() -> None:
    v5_dir = Path("results/exp3_vllm_csl_v5")
    out_dir = v5_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_rows: list[dict[str, Any]] = []
    ols_rows: list[dict[str, Any]] = []

    _analyze_suite(
        v5_dir,
        "Mistral-Small-24B 12.5k NarrQA (12 seeds)",
        ["mistral24b_14k_s*/exp3_narrativeqa_vllm_*.csv"],
        out_rows=out_rows,
        ols_rows=ols_rows,
    )
    _analyze_suite(
        v5_dir,
        "Qwen3-8B 12.5k NarrQA (12 seeds)",
        ["qwen8b_14k_s*/exp3_narrativeqa_vllm_*.csv"],
        out_rows=out_rows,
        ols_rows=ols_rows,
    )
    _analyze_suite(
        v5_dir,
        "Mistral-Small-24B 6.7k NarrQA (12 seeds, damped cal)",
        ["mistral24b_6k_s*/exp3_narrativeqa_vllm_*.csv"],
        out_rows=out_rows,
        ols_rows=ols_rows,
    )
    _analyze_suite(
        v5_dir,
        "Scale D=32 Shifting Zipf Bursty GPU (10 seeds, k=16)",
        ["scale32_bw_s*/exp3_narrativeqa_vllm_*.csv"],
        out_rows=out_rows,
        ols_rows=ols_rows,
    )
    _analyze_suite(
        v5_dir,
        "Concurrent vLLM Serve Blackwell Qwen3-8B (10 seeds)",
        ["concurrent_bw_s*/exp3_concurrent_*.csv"],
        focal="I_coordinated_sync",
        group_cols=["workload", "concurrency"],
        out_rows=out_rows,
        ols_rows=ols_rows,
    )

    pd.DataFrame(out_rows).to_csv(out_dir / "v5_paired_stats.csv", index=False)
    pd.DataFrame(ols_rows).to_csv(out_dir / "v5_ols_energy_fits.csv", index=False)

    print("\n==================== BurstGPT Production Trace Suites ====================")
    for dtag in ("results/exp4_burstgpt_d64", "results/exp4_burstgpt_d128"):
        p_stats = Path(dtag) / "exp4_production_trace_stats.csv"
        p_trials = Path(dtag) / "exp4_production_trace_trials.csv"
        if p_trials.exists():
            dft = pd.read_csv(p_trials)
            src_tag = dft["trace_source"].iloc[0] if "trace_source" in dft.columns else "unknown"
            print(f"\n--- {dtag} (source={src_tag}, rows={len(dft)}) ---")
            print(
                dft.groupby("policy_label", sort=False)[
                    ["total_cost", "semantic_hit_rate_pct", "prefix_misses", "optimizer_us_per_req"]
                ]
                .mean()
                .round(2)
                .to_string()
            )
            if p_stats.exists():
                print(pd.read_csv(p_stats).to_string(index=False))


if __name__ == "__main__":
    main()
