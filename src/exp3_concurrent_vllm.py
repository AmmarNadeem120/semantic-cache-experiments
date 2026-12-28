"""Experiment 3E: Concurrent Multi-User Continuous-Batching Validation (vLLM HTTP Server + asyncio).

Measures real GPU energy (NVML), throughput (RPS), P50/P95/P99 latency, and uncached prefill tokens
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
    ("G_direct_only", "counterfactual_direct", True, True),
    ("I_coordinated_async", "counterfactual_coordinated", True, True),
]


def _post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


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
    max_new_tokens: int = 24,
    seed: int = 42,
    device_index: int = 0,
    eval_interval: int = 10,
) -> dict[str, Any]:
    vector_store.reset_entries()
    sem_cap = semantic_cap if enable_semantic else 0
    pref_cap = prefix_cap if enable_prefix else 0
    if policy_tag == "counterfactual_coordinated":
        policy: BaseSemanticPolicy = CoordinatedCounterfactualPolicy(
            semantic_cap=sem_cap,
            prefix_cap=pref_cap,
            window_size=window_size,
            seed=seed,
            margin_p_mult=1.5,
            enable_block_swaps=True,
            require_recent_nonharm=True,
            eval_interval=eval_interval,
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
    out_toks = 0
    sim_energy_j = 0.0
    ema_cold_per_1k = 0.12
    ema_r = 0.08
    call_counter = 0

    async def process_one(idx: int, q: QasperQuery, in_eval: bool) -> None:
        nonlocal sem_hits, false_hits, llm_calls, prefix_hits, prefix_misses
        nonlocal uncached_in_toks, cached_in_toks, out_toks, sim_energy_j
        nonlocal ema_cold_per_1k, ema_r, call_counter

        t0 = time.perf_counter()
        q_vec = vector_store.encode(q.question_text) if enable_semantic else np.zeros(1, dtype=np.float32)

        async with state_lock:
            hit_key, hit_ans, hit_canon = None, None, None
            if enable_semantic and len(policy.cache) > 0:
                hit_key, hit_ans, hit_canon, _ = vector_store.lookup(q.document_id, q_vec, set(policy.cache.keys()))
            p_est = max(0.01, (q.prefix_tokens_est / 1024.0) * ema_cold_per_1k)
            r_est = max(0.01, ema_r)
            if hit_key is not None and hit_ans is not None:
                policy.on_hit(Request(q.document_id, q.question_id, hit_key, q.prefix_tokens_est, 24, idx, q.is_unique, p_est, r_est))
                lat = time.perf_counter() - t0
                if in_eval:
                    sem_hits += 1
                    if hit_canon != q.canonical_key_id:
                        false_hits += 1
                    latencies.append(lat)
                    f1_scores.append(token_f1(hit_ans, q.ground_truth_answers))
                return
            call_counter += 1
            my_call_id = call_counter

        # Execute concurrent LLM call outside state_lock so vLLM continuously batches in-flight misses!
        if backend_mode == "mock":
            assert mock_backend is not None
            await asyncio.sleep(0.0005)
            inf = mock_backend.generate(q, enable_prefix_cache=enable_prefix)
            ans_text = inf.answer_text
            p_hit = inf.prefix_hit
            unc_in = inf.uncached_input_tokens
            cac_in = inf.cached_input_tokens
            o_toks = inf.output_tokens
            e_sim = inf.simulated_energy_j
            lat = inf.latency_sec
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
            else:
                p_hit = shadow_prefix.contains(q.document_id) if enable_prefix else False
                cac_in = max(0, p_toks - 64) if p_hit else 0
                unc_in = p_toks - cac_in
            e_sim = 0.0

        async with state_lock:
            kid = vector_store.register(q.document_id, q_vec, ans_text, q.canonical_key_id) if enable_semantic else -(idx + 1)
            if enable_prefix:
                shadow_prefix.access(q.document_id)
            if p_hit:
                ema_r = 0.8 * ema_r + 0.2 * max(0.01, lat)
            else:
                obs_p = max(0.01, lat - ema_r) / max(0.5, q.prefix_tokens_est / 1024.0)
                ema_cold_per_1k = 0.8 * ema_cold_per_1k + 0.2 * obs_p
            p_est = max(0.01, (q.prefix_tokens_est / 1024.0) * ema_cold_per_1k)
            r_est = max(0.01, ema_r)
            policy.on_miss(Request(q.document_id, q.question_id, kid, q.prefix_tokens_est, o_toks, idx, q.is_unique, p_est, r_est), p_hit, shadow_prefix)
            if in_eval:
                llm_calls += 1
                if p_hit:
                    prefix_hits += 1
                else:
                    prefix_misses += 1
                uncached_in_toks += unc_in
                cached_in_toks += cac_in
                out_toks += o_toks
                sim_energy_j += e_sim
                latencies.append(lat)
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

    # 1. Warmup phase
    await run_phase([(i, stream[i]) for i in range(warmup)], in_eval=False)

    # 2. Evaluated concurrent phase
    energy_mon.start()
    t_eval_start = time.perf_counter()
    await run_phase([(i, stream[i]) for i in range(warmup, len(stream))], in_eval=True)
    eval_wall = max(1e-6, time.perf_counter() - t_eval_start)
    gpu_stats = energy_mon.stop()

    total_e = gpu_stats["gpu_energy_joules"] if gpu_stats["nvml_available"] > 0.5 else sim_energy_j
    eval_n = max(1, len(stream) - warmup)
    mean_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    corr_n = max(1.0, float(np.sum(np.array(f1_scores) >= 0.3)))

    return {
        "config_id": config_id,
        "policy": policy_tag,
        "concurrency": concurrency,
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
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--workload", choices=["uniform", "predictable_sequences"], default="uniform")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--n-requests", type=int, default=400)
    parser.add_argument("--warmup", type=int, default=80)
    parser.add_argument("--n-docs", type=int, default=8)
    parser.add_argument("--semantic-cap", type=int, default=16)
    parser.add_argument("--prefix-cap", type=int, default=4)
    parser.add_argument("--max-paper-chars", type=int, default=24000)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--sim-threshold", type=float, default=0.90)
    parser.add_argument("--port", type=int, default=8017)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output-dir", default="results/exp3_concurrent")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output CSV")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"exp3_concurrent_{args.backend}_{args.workload}.csv"

    if args.backend == "mock":
        papers = make_synthetic_qasper_papers(n_docs=args.n_docs)
        vstore = VectorSemanticStore(similarity_threshold=0.82, use_mock=True)
        srv_proc = None
        base_url = ""
    else:
        papers = extract_qasper_papers(max_docs=args.n_docs, min_questions_per_doc=4, max_paper_chars=args.max_paper_chars, prefer_longest=True)
        vstore = VectorSemanticStore(similarity_threshold=args.sim_threshold, use_mock=False)
        kv_blocks, doc_tok_lens = compute_exact_vllm_kv_blocks(
            model_name=args.model,
            papers=papers,
            prefix_cap=args.prefix_cap,
            block_size=16,
            extra_doc_fraction=0.20,
        )
        base_url = f"http://127.0.0.1:{args.port}"
        srv_cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", args.model,
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--enable-prefix-caching",
            "--block-size", "16",
            "--max-model-len", "8192",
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
                for cfg_id, p_tag, en_sem, en_pref in CONCURRENT_CONFIGS:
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
                            warmup=args.warmup,
                            max_new_tokens=args.max_new_tokens,
                            seed=seed,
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
                        f"uncached={row['uncached_input_tokens']} | F1={row['mean_f1']:.3f} | false_hit={row['false_cache_reuse_rate_pct']:.1f}%",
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
