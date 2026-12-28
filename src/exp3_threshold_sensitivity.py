"""Experiment 3F: Adversarial Near-Miss & Cosine Similarity Threshold Sensitivity (Section 3.2).

Constructs controlled near-miss queries that share high lexical/embedding overlap with recurring
Qasper questions while requiring genuinely different answers, and sweeps tau in {0.82..0.96}
to quantify the exact Reliability (False Reuse / F1) vs Efficiency (Energy / Prefill Tokens) Pareto frontier.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .exp3_qasper import (
    MockInferenceBackend,
    QasperQuery,
    VLLMBackend,
    VectorSemanticStore,
    build_qasper_request_stream,
    compute_exact_vllm_kv_blocks,
    extract_qasper_papers,
    make_synthetic_qasper_papers,
    run_exp3_config,
)


ADVERSARIAL_PERTURBATIONS = [
    ("primary contribution", "main limitation"),
    ("methodology", "baseline method compared against"),
    ("datasets", "excluded datasets"),
    ("evaluated", "omitted from evaluation"),
    ("improve", "degrade"),
    ("best", "worst"),
    ("used", "rejected"),
    ("results", "failure cases"),
]


def inject_adversarial_nearmisses(stream: list[QasperQuery], rate: float = 0.10, seed: int = 123) -> list[QasperQuery]:
    """Replace a controlled fraction of unique queries with high-overlap near-miss questions requiring different answers."""
    rng = np.random.default_rng(seed)
    out: list[QasperQuery] = []
    for idx, q in enumerate(stream):
        if q.is_unique and rng.random() < rate:
            # Take a recurring question from the same document and invert its target aspect
            base_q = q.question_text
            for r in stream:
                if r.document_id == q.document_id and not r.is_unique:
                    base_q = r.question_text
                    break
            mutated = base_q
            changed = False
            for src_w, dst_w in ADVERSARIAL_PERTURBATIONS:
                if src_w in mutated.lower():
                    mutated = mutated.lower().replace(src_w, dst_w, 1)
                    changed = True
                    break
            if not changed:
                mutated = f"Unlike the main claim, what is the opposite limitation regarding: {base_q}"
            out.append(
                QasperQuery(
                    q.request_id, q.document_id, q.paper_id, q.paper_text,
                    -2, -(100000 + idx), mutated,
                    ["No, this adversarial near-miss asks about an opposite aspect not answered by the original cache entry."],
                    False, True, q.prefix_tokens_est,
                )
            )
        else:
            out.append(q)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3F: Cosine threshold & adversarial near-miss sensitivity.")
    parser.add_argument("--backend", choices=["mock", "vllm"], default="mock")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.82, 0.86, 0.90, 0.92, 0.94, 0.96])
    parser.add_argument("--n-requests", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--max-paper-chars", type=int, default=20000)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output-dir", default="results/exp3_threshold")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output CSV")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"exp3_threshold_{args.backend}.csv"

    if args.backend == "mock":
        papers = make_synthetic_qasper_papers(n_docs=8)
        backend = MockInferenceBackend(prefix_cap=4)
        shared_emb = None
    else:
        from sentence_transformers import SentenceTransformer  # type: ignore

        papers = extract_qasper_papers(max_docs=8, min_questions_per_doc=4, max_paper_chars=args.max_paper_chars, prefer_longest=True)
        shared_emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        kv_blocks, doc_tok_lens = compute_exact_vllm_kv_blocks(
            model_name=args.model, papers=papers, prefix_cap=4, block_size=16, extra_doc_fraction=0.15
        )
        print(f"[Exp3F] Exact KV budget: {kv_blocks} blocks @ block_size=16 ({kv_blocks * 16} tokens; doc_tokens={doc_tok_lens})", flush=True)
        backend = VLLMBackend(model_name=args.model, prefix_cap=4, max_new_tokens=args.max_new_tokens, max_model_len=8192, kv_cache_blocks=kv_blocks, block_size=16)

    rows: list[dict[str, Any]] = []
    completed: set[tuple[float, int, str]] = set()
    if args.resume and out_csv.exists():
        prev_df = pd.read_csv(out_csv)
        rows = prev_df.to_dict(orient="records")
        completed = {(round(float(r["sim_threshold"]), 4), int(r["seed"]), str(r["config_id"])) for r in rows}
        print(f"[Resume] Loaded {len(rows)} completed threshold trials from {out_csv}", flush=True)
    for tau in args.thresholds:
        vstore = VectorSemanticStore(similarity_threshold=tau, use_mock=(args.backend == "mock"), shared_model=shared_emb)
        for seed in args.seeds:
            base_stream = build_qasper_request_stream(papers, n_requests=args.n_requests, workload_mode="uniform", seed=seed)
            stream = inject_adversarial_nearmisses(base_stream, rate=0.50, seed=seed + 999)
            for cfg_id, p_tag in [("E_semantic_lfu", "lfu"), ("I_coordinated_counterfactual", "counterfactual_coordinated")]:
                if (round(float(tau), 4), int(seed), cfg_id) in completed:
                    print(f"[Exp3F tau={tau:.2f} seed={seed} {cfg_id}] Skipping completed", flush=True)
                    continue
                row = run_exp3_config(
                    config_id=cfg_id,
                    policy_tag=p_tag,
                    enable_semantic=True,
                    enable_prefix=True,
                    stream=stream,
                    backend=backend,
                    vector_store=vstore,
                    warmup=args.warmup,
                    seed=seed,
                    auto_calibrate_pr=True,
                )
                row["sim_threshold"] = tau
                row["seed"] = seed
                row["model"] = args.model
                rows.append(row)
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                print(
                    f"[Exp3F tau={tau:.2f} seed={seed} {cfg_id}] E={row['energy_joules']:.1f}J | "
                    f"hr={row['semantic_hit_rate_pct']:.1f}% | false_hit={row['false_cache_reuse_rate_pct']:.1f}% | F1={row['mean_f1']:.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
