"""Experiment 3E: Concurrent Multi-User Continuous-Batching Validation (vLLM HTTP Server + asyncio).

Measures real GPU energy (NVML), throughput (RPS), P50/P95/P99 latency, and genuine server-side
vLLM prefix-cache token telemetry (per-request prompt_tokens_details or Prometheus /metrics)
under concurrent multi-user load (C = 4, 8 in-flight clients) hitting a live 'vllm serve' engine
with Automatic Prefix Caching enabled, with our async periodic Version C optimizer (T=10 misses).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import urllib.request

import numpy as np
import pandas as pd

from .exp3_qasper import (
    GPUEnergyMonitor,
    MockInferenceBackend,
    QasperQuery,
    VectorSemanticStore,
    build_qasper_request_stream,
    compute_exact_vllm_kv_blocks,
    extract_narrativeqa_documents,
    extract_qasper_papers,
    make_synthetic_qasper_papers,
    token_f1,
)
from .models import PrefixCacheLRU, Request
from .policies import BaseSemanticPolicy, CoordinatedCounterfactualPolicy, POLICY_REGISTRY


CONCURRENT_CONFIGS = [
    ("B_prefix_only", "prefix_only", False, True),
    ("E_semantic_lfu", "lfu", True, True),
    ("F_static_concentration", "static_concentration", True, True),
    ("J_doc_lfu", "doc_lfu", True, True),
    ("G_direct_only", "counterfactual_direct", True, True),
    ("I_coordinated_sync", "counterfactual_coordinated", True, True),
    ("I_coordinated_async", "counterfactual_coordinated", True, True),
]


def _post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _read_vllm_prefix_metrics(base_url: str, timeout: float = 5.0) -> tuple[float | None, float | None]:
    """Read cumulative vLLM server Prometheus prefix-cache hit & query token totals from /metrics."""
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None, None

    hits_total: float | None = None
    queries_total: float | None = None
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if "prefix_cache_hits_total" in line:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    hits_total = (hits_total or 0.0) + float(parts[-1])
                except ValueError:
                    pass
        elif "prefix_cache_queries_total" in line:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    queries_total = (queries_total or 0.0) + float(parts[-1])
                except ValueError:
                    pass
    return hits_total, queries_total


def probe_server_pr(
    base_url: str,
    model_name: str,
    paper: dict[str, Any],
    max_new_tokens: int,
) -> tuple[float, float, float]:
    """Measure uncontaminated single-request cold (P+R) and warm (R) latency on the live vLLM server.

    Uses the EXACT SAME question with temperature=0.0 on cold and warm calls (differing only by
    fresh vs reused prefix salt) so output token count is identical and (cold - warm) isolates pure P.
    Returns (cold_sec_per_1k_tokens, warm_r_sec, mean_probe_pr).
    """
    q0 = paper["qas"][0]["question"]
    cold_lats: list[float] = []
    warm_lats: list[float] = []
    prompt_toks = max(512, len(paper["paper_text"]) // 4)
    # rep=0 is untimed CUDA-graph/kernel warmup; rep=1,2 are timed matched pairs
    for rep in range(3):
        salt = f"[pr_probe={rep}] "
        prompt = (
            "<|im_start|>system\n"
            + salt
            + "You are a concise scientific QA assistant. Answer directly in one short phrase using only the paper.<|im_end|>\n"
            f"<|im_start|>user\nPaper:\n{paper['paper_text']}\n\nQuestion: {q0}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n"
        )
        payload = {
            "model": model_name,
            "prompt": prompt,
            "temperature": 0.0,
            "max_tokens": max_new_tokens,
            "stop": ["<|im_end|>"],
        }
        for is_warm in (False, True):
            t0 = time.perf_counter()
            resp = _post_json(f"{base_url}/v1/completions", payload)
            dt = max(1e-4, time.perf_counter() - t0)
            usage = resp.get("usage") or {}
            if usage.get("prompt_tokens"):
                prompt_toks = int(usage["prompt_tokens"])
            if rep >= 1:
                if is_warm:
                    warm_lats.append(dt)
                else:
                    cold_lats.append(dt)
    warm_r = float(np.mean(warm_lats))
    cold_p = max(1e-4, float(np.mean(cold_lats)) - warm_r)
    cold_per_1k = cold_p / max(0.25, prompt_toks / 1024.0)
    pr_ratio = cold_p / max(1e-4, warm_r)
    return cold_per_1k, warm_r, pr_ratio


async def run_concurrent_trial(
    config_id: str,
    policy_tag: str,
    enable_semantic: bool,
    enable_prefix: bool,
    stream: list[QasperQuery],
    vector_store: VectorSemanticStore,
    concurrency: int,
    backend_mode: str,
    base_url: str,
    model_name: str,
    run_epoch: int,
    semantic_cap: int = 16,
    prefix_cap: int = 4,
    window_size: int = 256,
    warmup: int = 80,
    max_new_tokens: int = 48,
    seed: int = 42,
    device_index: int = 0,
    eval_interval: int = 10,
    calibrated_cold_per_1k: float = 0.12,
    calibrated_warm_r: float = 0.08,
) -> dict[str, Any]:
    vector_store.reset_entries()
    sem_cap = semantic_cap if enable_semantic else 0
    pref_cap = prefix_cap if enable_prefix else 0
    eff_eval_interval = 1 if config_id == "I_coordinated_sync" else eval_interval
    if policy_tag == "counterfactual_coordinated":
        policy: BaseSemanticPolicy = CoordinatedCounterfactualPolicy(
            semantic_cap=sem_cap,
            prefix_cap=pref_cap,
            window_size=window_size,
            seed=seed,
            margin_p_mult=1.0,
            enable_block_swaps=False,
            require_recent_nonharm=False,
            eval_interval=eff_eval_interval,
        )
    else:
        policy = POLICY_REGISTRY[policy_tag](semantic_cap=sem_cap, prefix_cap=pref_cap, window_size=window_size, seed=seed)

    shadow_prefix = PrefixCacheLRU(pref_cap)
    mock_backend = MockInferenceBackend(prefix_cap=prefix_cap) if backend_mode == "mock" else None
    energy_mon = GPUEnergyMonitor(device_index=device_index)
    state_lock = asyncio.Lock()

    latencies: list[float] = []
    f1_scores: list[float] = []
    sem_hits = 0
    false_hits = 0
    llm_calls = 0
    prefix_hits = 0
    prefix_misses = 0
    uncached_in_toks = 0
    cached_in_toks = 0
    total_prompt_toks_eval = 0
    out_toks = 0
    sim_energy_j = 0.0
    per_req_cached_seen = 0
    call_counter = 0

    # Chronological arrival-order commit buffer so policy.window preserves true request ordering
    # without blocking concurrent in-flight HTTP inference calls.
    pending_commits: dict[int, tuple[str, Any]] = {}
    next_commit_idx = 0

    def _flush_ordered_commits() -> None:
        nonlocal next_commit_idx
        while next_commit_idx in pending_commits:
            kind, data = pending_commits.pop(next_commit_idx)
            if kind == "hit":
                req_obj = data
                policy.on_hit(req_obj)
            else:
                q_item, q_vec_item, ans_item, p_hit_item, actual_ptoks, o_toks_item, p_est_item, r_est_item = data
                kid = (
                    vector_store.register(q_item.document_id, q_vec_item, ans_item, q_item.canonical_key_id)
                    if enable_semantic
                    else -(next_commit_idx + 1)
                )
                if enable_prefix:
                    shadow_prefix.access(q_item.document_id)
                req_obj = Request(
                    q_item.document_id,
                    q_item.question_id,
                    kid,
                    actual_ptoks,
                    o_toks_item,
                    next_commit_idx,
                    q_item.is_unique,
                    p_est_item,
                    r_est_item,
                )
                policy.on_miss(req_obj, p_hit_item, shadow_prefix)
                if enable_semantic:
                    vector_store.prune_inactive(set(policy.cache.keys()), set(policy.window.key_counts.keys()))
                    assert len(vector_store._entries) <= sem_cap, (
                        f"VectorSemanticStore exceeded semantic_cap: {len(vector_store._entries)} > {sem_cap}"
                    )
            next_commit_idx += 1

    async def process_one(idx: int, q: QasperQuery, in_eval: bool) -> None:
        nonlocal sem_hits, false_hits, llm_calls, prefix_hits, prefix_misses
        nonlocal uncached_in_toks, cached_in_toks, total_prompt_toks_eval, out_toks, sim_energy_j
        nonlocal per_req_cached_seen, call_counter

        t0 = time.perf_counter()
        if enable_semantic:
            q_vec = await asyncio.to_thread(vector_store.encode, q.question_text)
        else:
            q_vec = np.zeros(1, dtype=np.float32)

        p_est = max(1e-4, (q.prefix_tokens_est / 1024.0) * calibrated_cold_per_1k)
        r_est = max(1e-4, calibrated_warm_r)

        async with state_lock:
            hit_key, hit_ans, hit_canon = None, None, None
            if enable_semantic and len(policy.cache) > 0:
                hit_key, hit_ans, hit_canon, _ = vector_store.lookup(q.document_id, q_vec, set(policy.cache.keys()))
            if hit_key is not None and hit_ans is not None:
                req_obj = Request(q.document_id, q.question_id, hit_key, q.prefix_tokens_est, max_new_tokens, idx, q.is_unique, p_est, r_est)
                pending_commits[idx] = ("hit", req_obj)
                _flush_ordered_commits()
                lat = time.perf_counter() - t0
                if in_eval:
                    sem_hits += 1
                    if hit_canon != q.canonical_key_id:
                        false_hits += 1
                    latencies.append(lat)
                    if q.ground_truth_answers:
                        f1_scores.append(token_f1(hit_ans, q.ground_truth_answers))
                return
            call_counter += 1
            my_call_id = call_counter
            arrival_shadow_hit = shadow_prefix.contains(q.document_id) if enable_prefix else False

        # Execute concurrent LLM call outside state_lock so vLLM continuously batches in-flight misses!
        if backend_mode == "mock":
            assert mock_backend is not None
            await asyncio.sleep(0.0005)
            inf = mock_backend.generate(q, enable_prefix_cache=enable_prefix)
            ans_text = inf.answer_text
            p_hit = inf.prefix_hit
            p_toks = inf.uncached_input_tokens + inf.cached_input_tokens
            unc_in = inf.uncached_input_tokens
            cac_in = inf.cached_input_tokens
            o_toks = inf.output_tokens
            e_sim = inf.simulated_energy_j
            lat = inf.latency_sec
            got_per_req = True
        else:
            salt = f"[epoch={run_epoch}] " if enable_prefix else f"[epoch={run_epoch},call={my_call_id}] "
            prompt = (
                "<|im_start|>system\n"
                + salt
                + "You are a concise scientific QA assistant. Answer directly in one short phrase using only the paper.<|im_end|>\n"
                f"<|im_start|>user\nPaper:\n{q.paper_text}\n\nQuestion: {q.question_text}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n"
            )
            payload = {
                "model": model_name,
                "prompt": prompt,
                "temperature": 0.0,
                "max_tokens": max_new_tokens,
                "stop": ["<|im_end|>"],
            }
            resp = await asyncio.to_thread(_post_json, f"{base_url}/v1/completions", payload)
            lat = time.perf_counter() - t0
            raw_txt = resp["choices"][0]["text"]
            ans_text = re.sub(r"<think>.*?(?:</think>|$)", "", raw_txt, flags=re.DOTALL).strip()
            usage = resp.get("usage") or {}
            p_toks = int(usage.get("prompt_tokens") or q.prefix_tokens_est)
            o_toks = int(usage.get("completion_tokens") or max(1, len(ans_text.split())))
            pt_details = usage.get("prompt_tokens_details") or {}
            cached_reported = pt_details.get("cached_tokens")
            if cached_reported is not None and enable_prefix:
                cac_in = int(cached_reported)
                unc_in = max(1, p_toks - cac_in)
                p_hit = cac_in >= max(256, int(0.5 * p_toks))
                got_per_req = True
            else:
                p_hit = arrival_shadow_hit
                cac_in = 0
                unc_in = p_toks
                got_per_req = False
            e_sim = 0.0

        async with state_lock:
            pending_commits[idx] = ("miss", (q, q_vec, ans_text, p_hit, p_toks, o_toks, p_est, r_est))
            _flush_ordered_commits()
            if in_eval:
                llm_calls += 1
                total_prompt_toks_eval += p_toks
                if got_per_req:
                    per_req_cached_seen += 1
                    uncached_in_toks += unc_in
                    cached_in_toks += cac_in
                if p_hit:
                    prefix_hits += 1
                else:
                    prefix_misses += 1
                out_toks += o_toks
                sim_energy_j += e_sim
                latencies.append(lat)
                if q.ground_truth_answers:
                    f1_scores.append(token_f1(ans_text, q.ground_truth_answers))

    async def run_phase(slice_items: list[tuple[int, QasperQuery]], in_eval: bool) -> None:
        q_async: asyncio.Queue[tuple[int, QasperQuery]] = asyncio.Queue()
        for item in slice_items:
            q_async.put_nowait(item)

        async def worker() -> None:
            while True:
                try:
                    idx, item = q_async.get_nowait()
                except asyncio.QueueEmpty:
                    return
                await process_one(idx, item, in_eval)
                q_async.task_done()

        workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
        await asyncio.gather(*workers)

    # 0. Pre-encode all unique question strings sequentially so concurrent workers hit RAM cache with zero lock contention
    if enable_semantic:
        for q_item in stream:
            vector_store.encode(q_item.question_text)

    # 1. Warmup phase
    await run_phase([(i, stream[i]) for i in range(warmup)], in_eval=False)

    # 2. Eval phase with isolated NVML power polling + exact server Prometheus /metrics deltas
    prom_hits_before, prom_queries_before = (
        await asyncio.to_thread(_read_vllm_prefix_metrics, base_url)
        if backend_mode == "vllm_server"
        else (None, None)
    )
    energy_mon.start()
    t_eval0 = time.perf_counter()
    await run_phase([(i, stream[i]) for i in range(warmup, len(stream))], in_eval=True)
    eval_wall = max(1e-6, time.perf_counter() - t_eval0)
    gpu_stats = energy_mon.stop()
    prom_hits_after, prom_queries_after = (
        await asyncio.to_thread(_read_vllm_prefix_metrics, base_url)
        if backend_mode == "vllm_server"
        else (None, None)
    )

    telemetry_source = "mock" if backend_mode == "mock" else "per_request"
    if backend_mode == "vllm_server" and per_req_cached_seen < llm_calls:
        if prom_hits_before is not None and prom_hits_after is not None and prom_queries_before is not None and prom_queries_after is not None:
            d_hits = max(0, int(round(prom_hits_after - prom_hits_before)))
            d_queries = max(d_hits, int(round(prom_queries_after - prom_queries_before)))
            cached_in_toks = d_hits
            uncached_in_toks = max(0, (d_queries if d_queries > 0 else total_prompt_toks_eval) - d_hits)
            telemetry_source = "prometheus"
        else:
            # Explicit unavailable marker instead of silent client-side fabrication
            cached_in_toks = -1
            uncached_in_toks = total_prompt_toks_eval
            telemetry_source = "unavailable"

    total_e = gpu_stats["gpu_energy_joules"] if gpu_stats["nvml_available"] > 0.5 else sim_energy_j
    eval_n = max(1, len(stream) - warmup)
    mean_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    corr_n = max(1.0, float(np.sum(np.array(f1_scores) >= 0.3)))
    mean_toks = (total_prompt_toks_eval / max(1, llm_calls)) if llm_calls > 0 else float(np.mean([q.prefix_tokens_est for q in stream]))
    cal_pr_logged = (calibrated_cold_per_1k * (mean_toks / 1024.0)) / max(1e-4, calibrated_warm_r)

    return {
        "config_id": config_id,
        "policy": policy_tag,
        "concurrency": concurrency,
        "eval_interval": eff_eval_interval if policy_tag == "counterfactual_coordinated" else 1,
        "eval_requests": eval_n,
        "eval_wall_sec": eval_wall,
        "throughput_rps": eval_n / eval_wall,
        "p50_latency_sec": float(np.percentile(latencies, 50)) if latencies else 0.0,
        "p95_latency_sec": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "p99_latency_sec": float(np.percentile(latencies, 99)) if latencies else 0.0,
        "semantic_hit_rate_pct": sem_hits / eval_n * 100.0,
        "false_cache_reuse_rate_pct": (false_hits / sem_hits * 100.0) if sem_hits > 0 else 0.0,
        "llm_calls": llm_calls,
        "prefix_misses": prefix_misses,
        "uncached_input_tokens": uncached_in_toks,
        "cached_input_tokens": cached_in_toks,
        "telemetry_source": telemetry_source,
        "calibrated_p_over_r": cal_pr_logged,
        "output_tokens": out_toks,
        "energy_joules": total_e,
        "energy_per_correct_j": total_e / corr_n,
        "mean_f1": mean_f1,
        "optimizer_cpu_ms": policy.optimizer_time_sec * 1000.0,
    }


def wait_for_vllm_health(base_url: str, proc: subprocess.Popen | None = None, timeout_sec: float = 360.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_sec:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {proc.returncode}; inspect vllm_server_*.log.")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(2.0)
    raise RuntimeError(f"vLLM server at {base_url} did not become healthy within {timeout_sec}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3E: Concurrent multi-user vLLM continuous-batching test.")
    parser.add_argument("--backend", choices=["mock", "vllm_server"], default="mock")
    parser.add_argument("--dataset", choices=["qasper", "narrativeqa"], default="qasper")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--workload", choices=["uniform", "predictable_sequences"], default="uniform")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--n-requests", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--n-docs", type=int, default=8)
    parser.add_argument("--semantic-cap", type=int, default=16)
    parser.add_argument("--prefix-cap", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--vllm-max-model-len", type=int, default=8192)
    parser.add_argument("--configs", nargs="+", default=None, help="Optional subset of config_ids")
    parser.add_argument("--max-paper-chars", type=int, default=26000)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--sim-threshold", type=float, default=0.90)
    parser.add_argument("--port", type=int, default=8017)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--output-dir", default="results/exp3_concurrent")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output CSV")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"exp3_concurrent_{args.backend}_{args.workload}.csv"

    cal_cold_1k, cal_warm_r = 0.12, 0.08
    if args.backend == "mock":
        papers = make_synthetic_qasper_papers(n_docs=args.n_docs)
        vstore = VectorSemanticStore(similarity_threshold=0.82, use_mock=True)
        srv_proc = None
        base_url = ""
    else:
        if args.dataset == "narrativeqa":
            papers = extract_narrativeqa_documents(max_docs=args.n_docs, min_questions_per_doc=4, max_paper_chars=args.max_paper_chars, prefer_longest=True)
        else:
            papers = extract_qasper_papers(max_docs=args.n_docs, min_questions_per_doc=4, max_paper_chars=args.max_paper_chars, prefer_longest=True)
        vstore = VectorSemanticStore(similarity_threshold=args.sim_threshold, use_mock=False)
        kv_blocks, doc_tok_lens = compute_exact_vllm_kv_blocks(
            model_name=args.model,
            papers=papers,
            prefix_cap=args.prefix_cap,
            block_size=16,
            extra_doc_fraction=0.25,
        )
        base_url = f"http://127.0.0.1:{args.port}"
        srv_cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", args.model,
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--enable-prefix-caching",
            "--block-size", "16",
            "--max-model-len", str(args.vllm_max_model_len),
            "--gpu-memory-utilization", "0.88",
            "--num-gpu-blocks-override", str(kv_blocks),
            "--trust-remote-code",
        ]
        print(
            f"[Exp3E] Launching vLLM server ({kv_blocks} blocks @ block_size=16 = {kv_blocks * 16} KV tokens; "
            f"doc_tokens={doc_tok_lens}): {' '.join(srv_cmd)}",
            flush=True,
        )
        srv_log = open(out_dir / f"vllm_server_{args.workload}.log", "w", encoding="utf-8")
        srv_proc = subprocess.Popen(srv_cmd, stdout=srv_log, stderr=subprocess.STDOUT)
        wait_for_vllm_health(base_url, proc=srv_proc)
        print(f"[Exp3E] vLLM server healthy at {base_url}", flush=True)
        cal_cold_1k, cal_warm_r, probe_pr = probe_server_pr(base_url, args.model, papers[0], args.max_new_tokens)
        print(
            f"[Exp3E] Uncontaminated micro-probe calibration: cold_per_1k={cal_cold_1k:.4f}s | "
            f"warm_R={cal_warm_r:.4f}s | probe_PR={probe_pr:.2f}",
            flush=True,
        )

    rows: list[dict[str, Any]] = []
    completed: set[tuple[int, int, str]] = set()
    if args.resume and out_csv.exists():
        prev_df = pd.read_csv(out_csv)
        rows = prev_df.to_dict(orient="records")
        completed = {(int(r["concurrency"]), int(r["seed"]), str(r["config_id"])) for r in rows}
        print(f"[Resume] Loaded {len(rows)} completed concurrent trials from {out_csv}", flush=True)
    epoch = len(rows) + 1
    try:
        for conc in args.concurrencies:
            for seed in args.seeds:
                stream = build_qasper_request_stream(papers, n_requests=args.n_requests, workload_mode=args.workload, seed=seed)
                active_cfgs = CONCURRENT_CONFIGS
                if args.configs:
                    wanted = set(args.configs)
                    active_cfgs = [c for c in CONCURRENT_CONFIGS if c[0] in wanted or c[0].split("_")[0] in wanted]
                for cfg_id, p_tag, en_sem, en_pref in active_cfgs:
                    if (int(conc), int(seed), cfg_id) in completed:
                        print(f"[Exp3E C={conc} wl={args.workload} seed={seed}] Skipping completed {cfg_id}", flush=True)
                        continue
                    print(f"[Exp3E C={conc} wl={args.workload} seed={seed}] Running {cfg_id}...", flush=True)
                    row = asyncio.run(
                        run_concurrent_trial(
                            config_id=cfg_id,
                            policy_tag=p_tag,
                            enable_semantic=en_sem,
                            enable_prefix=en_pref,
                            stream=stream,
                            vector_store=vstore,
                            concurrency=conc,
                            backend_mode=args.backend,
                            base_url=base_url,
                            model_name=args.model,
                            run_epoch=epoch,
                            semantic_cap=args.semantic_cap,
                            prefix_cap=args.prefix_cap,
                            window_size=args.window_size,
                            warmup=args.warmup,
                            max_new_tokens=args.max_new_tokens,
                            seed=seed,
                            eval_interval=args.eval_interval,
                            calibrated_cold_per_1k=cal_cold_1k,
                            calibrated_warm_r=cal_warm_r,
                        )
                    )
                    epoch += 1
                    row["seed"] = seed
                    row["workload"] = args.workload
                    row["model"] = args.model
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(out_csv, index=False)
                    print(
                        f"  -> wall={row['eval_wall_sec']:.1f}s | rps={row['throughput_rps']:.2f} | "
                        f"p95={row['p95_latency_sec']:.2f}s | E={row['energy_joules']:.1f}J | "
                        f"uncached={row['uncached_input_tokens']} ({row['telemetry_source']}) | "
                        f"cal_PR={row['calibrated_p_over_r']:.2f} | F1={row['mean_f1']:.3f} | false_hit={row['false_cache_reuse_rate_pct']:.1f}%",
                        flush=True,
                    )
    finally:
        if srv_proc is not None:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=15)
            except Exception:
                srv_proc.kill()


if __name__ == "__main__":
    main()
