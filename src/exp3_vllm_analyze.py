"""Complete statistical analysis & publication figures for all 630 Duke CSL vLLM GPU trials (Exp 3D, 3E, 3F, NarrativeQA, Calibration)."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CONFIG_ORDER = [
    "A_no_cache",
    "B_prefix_only",
    "D_semantic_lru",
    "E_semantic_lfu",
    "F_static_concentration",
    "G_direct_only",
    "H_raw_counterfactual",
    "I_coordinated_counterfactual",
]

SHORT_LABELS = {
    "A_no_cache": "No Cache",
    "B_prefix_only": "Prefix Only",
    "D_semantic_lru": "Sem. LRU",
    "E_semantic_lfu": "Sem. LFU",
    "F_static_concentration": "Static Conc.",
    "G_direct_only": "Ver A (Direct)",
    "H_raw_counterfactual": "Ver B (Raw)",
    "I_coordinated_counterfactual": "Ver C (Ours)",
    "I_coordinated_async": "Ver C (Async)",
}

COLORS = {
    "A_no_cache": "#495057",
    "B_prefix_only": "#6c757d",
    "D_semantic_lru": "#e07a5f",
    "E_semantic_lfu": "#3d5a80",
    "F_static_concentration": "#8d5b4c",
    "G_direct_only": "#457b9d",
    "H_raw_counterfactual": "#2d6a4f",
    "I_coordinated_counterfactual": "#081c15",
    "I_coordinated_async": "#081c15",
}


def _aligned_pair(sub: pd.DataFrame, focal: str, base: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    fa = sub[sub["config_id"] == focal][["seed", metric]].drop_duplicates("seed")
    ba = sub[sub["config_id"] == base][["seed", metric]].drop_duplicates("seed")
    m = fa.merge(ba, on="seed", suffixes=("_f", "_b")).sort_values("seed")
    return m[f"{metric}_f"].to_numpy(float), m[f"{metric}_b"].to_numpy(float)


def paired_test(f_vals: np.ndarray, b_vals: np.ndarray) -> dict:
    diff = b_vals - f_vals
    md = float(diff.mean())
    sd = float(diff.std(ddof=1))
    _, tp = stats.ttest_rel(b_vals, f_vals) if sd > 1e-12 else (0.0, 1.0)
    return {
        "focal_mean": float(f_vals.mean()),
        "baseline_mean": float(b_vals.mean()),
        "pct_reduction": (md / float(b_vals.mean()) * 100.0) if float(b_vals.mean()) != 0 else 0.0,
        "cohens_d": (md / sd) if sd > 1e-12 else 0.0,
        "t_pvalue": float(tp),
        "focal_wins": int(np.sum(f_vals < b_vals)),
        "n_seeds": len(diff),
    }


def analyze_all(v2_dir: Path, fig_dir: Path) -> None:
    out_analysis = v2_dir / "analysis"
    out_analysis.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Experiment 3D: Multi-Model Qwen3-1.7B / 4B / 8B x 3 Workloads (360 trials)
    # -----------------------------------------------------------------------
    def _pick(primary: str, fallback: str) -> Path:
        return (v2_dir / primary) if (v2_dir / primary).exists() else (v2_dir / fallback)

    model_dirs = [
        ("Qwen3-1.7B", v2_dir / "qwen_qwen3-1.7b"),
        ("Qwen3-4B", _pick("qwen_qwen3-4b_par", "qwen_qwen3-4b")),
        ("Qwen3-8B", _pick("qwen_qwen3-8b_par", "qwen_qwen3-8b")),
    ]
    wls = ["uniform", "predictable_sequences", "changing_popularity"]
    d3_frames = []
    for m_label, m_dir in model_dirs:
        for wl in wls:
            df_part = pd.read_csv(m_dir / f"exp3_vllm_{wl}.csv")
            df_part["model_short"] = m_label
            d3_frames.append(df_part)
    df3d = pd.concat(d3_frames, ignore_index=True)
    assert len(df3d) == 360, f"Expected 360 Exp 3D trials, got {len(df3d)}"
    df3d["avg_power_w"] = df3d["energy_joules"] / np.maximum(df3d["eval_wall_sec"], 1e-6)

    # Summary & paired stats for Exp 3D
    s3d_rows = []
    for m_label, _ in model_dirs:
        for wl in wls:
            for cfg in CONFIG_ORDER:
                sub = df3d[(df3d["model_short"] == m_label) & (df3d["workload"] == wl) & (df3d["config_id"] == cfg)]
                n = len(sub)
                t_c = float(stats.t.ppf(0.975, df=n - 1))
                row = {"model": m_label, "workload": wl, "config_id": cfg, "n": n}
                for col in [
                    "energy_joules", "energy_per_correct_j", "eval_wall_sec", "p95_latency_sec",
                    "throughput_rps", "semantic_hit_rate_pct", "prefix_misses", "uncached_input_tokens",
                    "mean_f1", "false_cache_reuse_rate_pct", "optimizer_cpu_ms", "calibrated_p_over_r", "avg_power_w"
                ]:
                    m = float(sub[col].mean())
                    sd = float(sub[col].std(ddof=1))
                    row[f"{col}_mean"] = m
                    row[f"{col}_ci95"] = t_c * sd / np.sqrt(n)
                s3d_rows.append(row)
    s3d = pd.DataFrame(s3d_rows)
    s3d.to_csv(out_analysis / "exp3d_multimodel_summary.csv", index=False)

    p3d_rows = []
    for m_label, _ in model_dirs:
        for wl in wls:
            for metric in ["energy_joules", "uncached_input_tokens", "eval_wall_sec", "p95_latency_sec", "prefix_misses"]:
                for focal in ["H_raw_counterfactual", "I_coordinated_counterfactual"]:
                    fv = df3d[(df3d["model_short"] == m_label) & (df3d["workload"] == wl) & (df3d["config_id"] == focal)].sort_values("seed")[metric].to_numpy(float)
                    for base in ["A_no_cache", "B_prefix_only", "D_semantic_lru", "E_semantic_lfu", "F_static_concentration", "G_direct_only"]:
                        bv = df3d[(df3d["model_short"] == m_label) & (df3d["workload"] == wl) & (df3d["config_id"] == base)].sort_values("seed")[metric].to_numpy(float)
                        p3d_rows.append({"model": m_label, "workload": wl, "metric": metric, "focal": focal, "baseline": base, **paired_test(fv, bv)})
    p3d = pd.DataFrame(p3d_rows)
    p3d.to_csv(out_analysis / "exp3d_multimodel_paired_stats.csv", index=False)

    print("========================================================================")
    print("1. EXP 3D: MULTI-MODEL vLLM APC (360 TRIALS: 1.7B, 4B, 8B x 3 WORKLOADS)")
    print("========================================================================")
    for m_label, _ in model_dirs:
        sub_m = df3d[df3d["model_short"] == m_label]
        print(f"\n--- {m_label} | avg_power={sub_m['avg_power_w'].mean():.1f}W | cal_PR={sub_m['calibrated_p_over_r'].mean():.2f} | false_hit_max={sub_m['false_cache_reuse_rate_pct'].max():.2f}% ---")
        for wl in wls:
            print(f"  [{wl}]")
            t = s3d[(s3d["model"] == m_label) & (s3d["workload"] == wl)][
                ["config_id", "energy_joules_mean", "energy_joules_ci95", "eval_wall_sec_mean", "p95_latency_sec_mean", "semantic_hit_rate_pct_mean", "prefix_misses_mean", "uncached_input_tokens_mean", "mean_f1_mean", "false_cache_reuse_rate_pct_mean"]
            ]
            print(t.round(2).to_string(index=False))

    print("\n--- EXP 3D KEY PAIRED STATS (Ver C & Ver B vs LFU, Static Conc., Ver A) ---")
    k3d = p3d[
        (p3d["focal"].isin(["I_coordinated_counterfactual", "H_raw_counterfactual"]))
        & (p3d["baseline"].isin(["E_semantic_lfu", "F_static_concentration", "G_direct_only"]))
        & (p3d["metric"].isin(["energy_joules", "uncached_input_tokens"]))
    ][["model", "workload", "metric", "focal", "baseline", "pct_reduction", "t_pvalue", "focal_wins"]]
    print(k3d.round(4).to_string(index=False))

    # -----------------------------------------------------------------------
    # 2. Experiment 3E: Concurrent Multi-User Continuous Batching (100 trials)
    # -----------------------------------------------------------------------
    df_cu = pd.read_csv(v2_dir / "concurrent" / "exp3_concurrent_vllm_server_uniform.csv")
    df_cp = pd.read_csv(v2_dir / "concurrent" / "exp3_concurrent_vllm_server_predictable_sequences.csv")
    df_conc = pd.concat([df_cu, df_cp], ignore_index=True)
    assert len(df_conc) == 100, f"Expected 100 concurrent trials, got {len(df_conc)}"

    c_stats = []
    print("\n========================================================================")
    print("2. EXP 3E: CONCURRENT MULTI-USER vLLM CONTINUOUS BATCHING (100 TRIALS)")
    print("========================================================================")
    for wl in ["uniform", "predictable_sequences"]:
        for conc_val in [4, 8]:
            sub = df_conc[(df_conc["workload"] == wl) & (df_conc["concurrency"] == conc_val)]
            print(f"\n--- Concurrent C={conc_val} | {wl} ---")
            g = sub.groupby("config_id")[["energy_joules", "throughput_rps", "p95_latency_sec", "semantic_hit_rate_pct", "prefix_misses", "uncached_input_tokens", "mean_f1", "false_cache_reuse_rate_pct"]].mean().round(2)
            print(g.to_string())
            fv_e = sub[sub["config_id"] == "I_coordinated_async"].sort_values("seed")["energy_joules"].to_numpy(float)
            fv_t = sub[sub["config_id"] == "I_coordinated_async"].sort_values("seed")["uncached_input_tokens"].to_numpy(float)
            fv_p = sub[sub["config_id"] == "I_coordinated_async"].sort_values("seed")["p95_latency_sec"].to_numpy(float)
            for base in ["B_prefix_only", "E_semantic_lfu", "F_static_concentration", "G_direct_only"]:
                for mname, fv in [("energy_joules", fv_e), ("uncached_input_tokens", fv_t), ("p95_latency_sec", fv_p)]:
                    bv = sub[sub["config_id"] == base].sort_values("seed")[mname].to_numpy(float)
                    c_stats.append({"workload": wl, "concurrency": conc_val, "metric": mname, "baseline": base, **paired_test(fv, bv)})
    c_stats_df = pd.DataFrame(c_stats)
    c_stats_df.to_csv(out_analysis / "exp3e_concurrent_paired_stats.csv", index=False)
    print("\n--- CONCURRENT PAIRED STATS (Ver C Async vs LFU, Static Conc., Ver A) ---")
    print(c_stats_df[c_stats_df["baseline"].isin(["E_semantic_lfu", "F_static_concentration", "G_direct_only"])][["workload", "concurrency", "metric", "baseline", "pct_reduction", "t_pvalue", "focal_wins"]].round(4).to_string(index=False))

    # -----------------------------------------------------------------------
    # 3. NarrativeQA Second Dataset (60 trials)
    # -----------------------------------------------------------------------
    nqa_dir = _pick("narrativeqa_par", "narrativeqa")
    df_nu = pd.read_csv(nqa_dir / "exp3_narrativeqa_vllm_uniform.csv")
    df_np = pd.read_csv(nqa_dir / "exp3_narrativeqa_vllm_predictable_sequences.csv")
    df_nqa = pd.concat([df_nu, df_np], ignore_index=True)
    assert len(df_nqa) == 60, f"Expected 60 NarrativeQA trials, got {len(df_nqa)}"
    nqa_stats = []
    print("\n========================================================================")
    print("3. SECOND REAL DATASET: NARRATIVEQA (60 TRIALS, QWEN3-4B vLLM APC)")
    print("========================================================================")
    for wl in ["uniform", "predictable_sequences"]:
        sub = df_nqa[df_nqa["workload"] == wl]
        print(f"\n--- NarrativeQA | {wl} | cal_PR={sub['calibrated_p_over_r'].mean():.2f} ---")
        g = sub.groupby("config_id")[["energy_joules", "eval_wall_sec", "p95_latency_sec", "semantic_hit_rate_pct", "prefix_misses", "uncached_input_tokens", "mean_f1", "false_cache_reuse_rate_pct"]].mean().round(2)
        print(g.to_string())
        for focal in ["H_raw_counterfactual", "I_coordinated_counterfactual"]:
            for mname in ["energy_joules", "uncached_input_tokens"]:
                fv = sub[sub["config_id"] == focal].sort_values("seed")[mname].to_numpy(float)
                for base in ["E_semantic_lfu", "F_static_concentration", "G_direct_only"]:
                    bv = sub[sub["config_id"] == base].sort_values("seed")[mname].to_numpy(float)
                    nqa_stats.append({"workload": wl, "metric": mname, "focal": focal, "baseline": base, **paired_test(fv, bv)})
    nqa_stats_df = pd.DataFrame(nqa_stats)
    nqa_stats_df.to_csv(out_analysis / "exp3_narrativeqa_paired_stats.csv", index=False)
    print("\n--- NARRATIVEQA PAIRED STATS ---")
    print(nqa_stats_df[["workload", "metric", "focal", "baseline", "pct_reduction", "t_pvalue", "focal_wins"]].round(4).to_string(index=False))

    # -----------------------------------------------------------------------
    # 4. Exp 3F: Adversarial Near-Miss Threshold Sensitivity (60 trials)
    # -----------------------------------------------------------------------
    thr_dir = _pick("threshold_par", "threshold")
    df_thr = pd.read_csv(thr_dir / "exp3_threshold_vllm.csv")
    assert len(df_thr) == 60, f"Expected 60 threshold trials, got {len(df_thr)}"
    print("\n========================================================================")
    print("4. EXP 3F: ADVERSARIAL NEAR-MISS & THRESHOLD SENSITIVITY (60 TRIALS)")
    print("========================================================================")
    g_thr = df_thr.groupby(["sim_threshold", "config_id"])[["energy_joules", "semantic_hit_rate_pct", "false_cache_reuse_rate_pct", "uncached_input_tokens", "mean_f1"]].mean().round(2)
    print(g_thr.to_string())
    g_thr.reset_index().to_csv(out_analysis / "exp3f_threshold_summary.csv", index=False)

    # -----------------------------------------------------------------------
    # 5. Calibration Ablation (Uncalibrated vs Live Calibrated, 50 trials)
    # -----------------------------------------------------------------------
    df_uncal = pd.read_csv(_pick("calib_ablation_uncal", "calib_uncal") / "exp3_vllm_predictable_sequences.csv")
    df_lcal = pd.read_csv(_pick("calib_ablation_livecal", "calib_livecal") / "exp3_vllm_predictable_sequences.csv")
    print("\n========================================================================")
    print("5. SHORT-CONTEXT CALIBRATION ABLATION (50 TRIALS, 6k CHARS / 128 DECODE)")
    print("========================================================================")
    for lbl, dfc in [("Uncalibrated (fixed p_scale=2.0/1k)", df_uncal), ("Live Calibrated (--auto-calibrate-pr)", df_lcal)]:
        print(f"\n--- {lbl} | cal_PR={dfc['calibrated_p_over_r'].mean():.2f} ---")
        print(dfc.groupby("config_id")[["energy_joules", "eval_wall_sec", "semantic_hit_rate_pct", "prefix_misses", "uncached_input_tokens", "mean_f1"]].mean().round(2).to_string())


# -----------------------------------------------------------------------
    # 6. Optional Cross-Family Mistral Validation (Qasper + NarrativeQA)
    # -----------------------------------------------------------------------
    mis_q_dir = v2_dir / "mistral_qasper"
    if mis_q_dir.exists() and any(mis_q_dir.glob("exp3_vllm_*.csv")):
        print("\n========================================================================")
        print("6. CROSS-FAMILY VALIDATION: MISTRAL ON QASPER (vLLM APC)")
        print("========================================================================")
        mq_frames = [pd.read_csv(p) for p in sorted(mis_q_dir.glob("exp3_vllm_*.csv"))]
        df_mq = pd.concat(mq_frames, ignore_index=True)
        mq_stats = []
        for wl in sorted(df_mq["workload"].unique()):
            sub = df_mq[df_mq["workload"] == wl]
            print(f"\n--- Mistral Qasper | {wl} | cal_PR={sub['calibrated_p_over_r'].mean():.2f} ---")
            print(sub.groupby("config_id")[["energy_joules", "eval_wall_sec", "p95_latency_sec", "semantic_hit_rate_pct", "prefix_misses", "uncached_input_tokens", "mean_f1", "false_cache_reuse_rate_pct"]].mean().round(2).to_string())
            for metric in ["energy_joules", "uncached_input_tokens", "p95_latency_sec", "eval_wall_sec"]:
                for base in ["E_semantic_lfu", "F_static_concentration", "G_direct_only"]:
                    fv, bv = _aligned_pair(sub, "I_coordinated_counterfactual", base, metric)
                    if len(fv) >= 2:
                        mq_stats.append({"workload": wl, "metric": metric, "baseline": base, **paired_test(fv, bv)})
        pd.DataFrame(mq_stats).to_csv(out_analysis / "exp3d_mistral_qasper_paired_stats.csv", index=False)

    mis_n_dir = v2_dir / "mistral_narrativeqa"
    if mis_n_dir.exists() and any(mis_n_dir.glob("exp3_narrativeqa_vllm_*.csv")):
        print("\n========================================================================")
        print("7. CROSS-FAMILY VALIDATION: MISTRAL ON NARRATIVEQA (vLLM APC)")
        print("========================================================================")
        mn_frames = [pd.read_csv(p) for p in sorted(mis_n_dir.glob("exp3_narrativeqa_vllm_*.csv"))]
        df_mn = pd.concat(mn_frames, ignore_index=True)
        mn_stats = []
        for wl in sorted(df_mn["workload"].unique()):
            sub = df_mn[df_mn["workload"] == wl]
            print(f"\n--- Mistral NarrativeQA | {wl} | cal_PR={sub['calibrated_p_over_r'].mean():.2f} ---")
            print(sub.groupby("config_id")[["energy_joules", "eval_wall_sec", "p95_latency_sec", "semantic_hit_rate_pct", "prefix_misses", "uncached_input_tokens", "mean_f1", "false_cache_reuse_rate_pct"]].mean().round(2).to_string())
            for metric in ["energy_joules", "uncached_input_tokens", "p95_latency_sec", "eval_wall_sec"]:
                for base in ["E_semantic_lfu", "F_static_concentration", "G_direct_only"]:
                    fv, bv = _aligned_pair(sub, "I_coordinated_counterfactual", base, metric)
                    if len(fv) >= 2:
                        mn_stats.append({"workload": wl, "metric": metric, "baseline": base, **paired_test(fv, bv)})
        pd.DataFrame(mn_stats).to_csv(out_analysis / "exp3_mistral_narrativeqa_paired_stats.csv", index=False)

    nqa_14k_dir = v2_dir / "narrativeqa_8b_14k"
    if nqa_14k_dir.exists() and any(nqa_14k_dir.glob("exp3_narrativeqa_vllm_*.csv")):
        print("\n========================================================================")
        print("8. LONG-CONTEXT BLACKWELL QWEN3-8B NARRATIVEQA (~12.5k TOKENS)")
        print("========================================================================")
        l_frames = [pd.read_csv(p) for p in sorted(nqa_14k_dir.glob("exp3_narrativeqa_vllm_*.csv"))]
        df_l = pd.concat(l_frames, ignore_index=True)
        l_stats = []
        for wl in sorted(df_l["workload"].unique()):
            sub = df_l[df_l["workload"] == wl]
            print(f"\n--- Qwen3-8B 12.5k NarrativeQA | {wl} | cal_PR={sub['calibrated_p_over_r'].mean():.2f} ---")
            print(sub.groupby("config_id")[["energy_joules", "eval_wall_sec", "p95_latency_sec", "semantic_hit_rate_pct", "prefix_misses", "uncached_input_tokens", "mean_f1", "false_cache_reuse_rate_pct"]].mean().round(2).to_string())
            for metric in ["energy_joules", "uncached_input_tokens", "p95_latency_sec", "eval_wall_sec"]:
                for base in ["E_semantic_lfu", "F_static_concentration", "G_direct_only"]:
                    fv, bv = _aligned_pair(sub, "I_coordinated_counterfactual", base, metric)
                    if len(fv) >= 2:
                        l_stats.append({"workload": wl, "metric": metric, "baseline": base, **paired_test(fv, bv)})
        pd.DataFrame(l_stats).to_csv(out_analysis / "exp3_narrativeqa_8b_14k_paired_stats.csv", index=False)

    for tag, folder, pat, out_csv in [
        ("Mistral-Nemo-12B Qasper", "mistral12b_qasper", "exp3_vllm_*.csv", "exp3d_mistral12b_qasper_paired_stats.csv"),
        ("Mistral-Nemo-12B NarrativeQA", "mistral12b_narrativeqa", "exp3_narrativeqa_vllm_*.csv", "exp3_mistral12b_narrativeqa_paired_stats.csv"),
        ("Mistral-Small-24B Qasper", "mistral24b_qasper", "exp3_vllm_*.csv", "exp3d_mistral24b_qasper_paired_stats.csv"),
        ("Mistral-Small-24B NarrativeQA", "mistral24b_narrativeqa", "exp3_narrativeqa_vllm_*.csv", "exp3_mistral24b_narrativeqa_paired_stats.csv"),
        ("Mistral-5-Nano-95B-A7B Qasper", "mistral5_nano_qasper", "exp3_vllm_*.csv", "exp3d_mistral5_nano_qasper_paired_stats.csv"),
        ("Mistral-5-Nano-95B-A7B NarrativeQA", "mistral5_nano_narrativeqa", "exp3_narrativeqa_vllm_*.csv", "exp3_mistral5_nano_narrativeqa_paired_stats.csv"),
    ]:
        mdir = v2_dir / folder
        if mdir.exists() and any(mdir.glob(pat)):
            print(f"\n========================================================================")
            print(f"9. CROSS-FAMILY 24B SCALE-UP: {tag.upper()} (vLLM APC)")
            print("========================================================================")
            df_m = pd.concat([pd.read_csv(p) for p in sorted(mdir.glob(pat))], ignore_index=True)
            m_stats = []
            for wl in sorted(df_m["workload"].unique()):
                sub = df_m[df_m["workload"] == wl]
                print(f"\n--- {tag} | {wl} | cal_PR={sub['calibrated_p_over_r'].mean():.2f} ---")
                print(sub.groupby("config_id")[["energy_joules", "eval_wall_sec", "p95_latency_sec", "semantic_hit_rate_pct", "prefix_misses", "uncached_input_tokens", "mean_f1", "false_cache_reuse_rate_pct"]].mean().round(2).to_string())
                for metric in ["energy_joules", "uncached_input_tokens", "p95_latency_sec", "eval_wall_sec"]:
                    for base in ["E_semantic_lfu", "F_static_concentration", "G_direct_only"]:
                        fv, bv = _aligned_pair(sub, "I_coordinated_counterfactual", base, metric)
                        if len(fv) >= 2:
                            m_stats.append({"workload": wl, "metric": metric, "baseline": base, **paired_test(fv, bv)})
            pd.DataFrame(m_stats).to_csv(out_analysis / out_csv, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Duke CSL vLLM APC GPU suites.")
    parser.add_argument("--v-dir", default="results/exp3_vllm_csl_v4", help="Result directory (default: v4)")
    args = parser.parse_args()
    proj = Path(__file__).resolve().parent.parent
    v_path = Path(args.v_dir)
    if not v_path.is_absolute():
        v_path = proj / v_path
    analyze_all(v_path, proj / "results" / "figures")

