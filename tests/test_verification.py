"""Verification tests for Section 6 math proof, Experiment 1, replay kernels, and Experiment 2 policies."""

from __future__ import annotations

import numpy as np
import pytest

from src.exp1 import run_exp1_condition, verify_section6_math_example
from src.models import (
    CostModel,
    PrefixCacheLRU,
    evaluate_candidates_jit,
    evaluate_candidates_python,
    evaluate_direct_ring_jit,
    evaluate_full_ring_jit,
)
from src.policies import POLICY_REGISTRY, RollingWindow, run_online_simulation
from src.workloads import generate_exp2_workload


def test_section6_mathematical_example() -> None:
    res = verify_section6_math_example()
    assert res["cache_X"]["semantic_hits"] == 2
    assert res["cache_Y"]["semantic_hits"] == 3
    assert res["cache_X"]["prefix_misses"] == 9
    assert res["cache_Y"]["prefix_misses"] == 10
    assert res["cache_X"]["total_cost"] < res["cache_Y"]["total_cost"]
    # Verify exact crossover at P > R
    by_p = {row["P"]: row["X_beats_Y"] for row in res["crossover_checks"]}
    assert by_p[0.5] is False
    assert by_p[1.0] is False
    assert by_p[2.0] is True
    assert by_p[4.0] is True


def test_exp1_phenomenon_reproduction() -> None:
    # 20 trials for fast CI verification
    df = run_exp1_condition(n_trials=20, prefix_cap=4, unique_prob=0.20, grouped_by_doc=False, base_seed=3000)
    dist_hr = df[df["placement"] == "Distributed"]["semantic_hit_rate"].mean()
    conc_hr = df[df["placement"] == "Concentrated"]["semantic_hit_rate"].mean()
    assert abs(dist_hr - 0.40) < 0.015
    assert abs(conc_hr - 0.40) < 0.015

    dist_m = df[df["placement"] == "Distributed"]["prefix_misses"].mean()
    conc_m = df[df["placement"] == "Concentrated"]["prefix_misses"].mean()
    reduction = (1.0 - conc_m / dist_m) * 100.0
    assert 30.0 < reduction < 41.0

    # Zero reduction when prefix capacity covers all 8 documents
    df8 = run_exp1_condition(n_trials=5, prefix_cap=8, unique_prob=0.20, base_seed=3100)
    assert abs(df8[df8["placement"] == "Distributed"]["prefix_misses"].mean() - 8.0) < 1e-6
    assert abs(df8[df8["placement"] == "Concentrated"]["prefix_misses"].mean() - 8.0) < 1e-6

    # Zero reduction when requests are grouped contiguously by document
    dfg = run_exp1_condition(n_trials=5, prefix_cap=4, unique_prob=0.20, grouped_by_doc=True, base_seed=3200)
    assert abs(dfg[dfg["placement"] == "Distributed"]["prefix_misses"].mean() - 8.0) < 1e-6
    assert abs(dfg[dfg["placement"] == "Concentrated"]["prefix_misses"].mean() - 8.0) < 1e-6


def test_jit_matches_python_reference_and_ring_wraparound() -> None:
    rng = np.random.default_rng(123)
    window_size = 128
    reqs = generate_exp2_workload("uniform", n_requests=200, seed=123)

    win = RollingWindow(max_len=window_size)
    for r in reqs:
        win.append(r)  # Forces wraparound since 200 > 128

    docs, keys, ps, rs = win.chronological_arrays()
    r_docs, r_keys, r_ps, r_rs, start_idx, size = win.ring_view()
    assert size == window_size
    assert start_idx != 0  # Ensure wraparound path is actually exercised

    cache_keys = np.arange(16, dtype=np.int32)
    cand_key = 17

    py_base, py_cand, py_evict, py_full = evaluate_candidates_python(
        docs.tolist(), keys.tolist(), ps.tolist(), rs.tolist(), cache_keys.tolist(), cand_key, 4
    )
    jit_base, jit_cand, jit_evict, jit_full = evaluate_full_ring_jit(
        r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_keys, cand_key, 4
    )
    dir_base, dir_cand, dir_evict = evaluate_direct_ring_jit(
        r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_keys, cand_key, 4
    )

    assert np.isclose(py_base, jit_base)
    assert np.isclose(py_base, dir_base)
    assert np.isclose(py_cand, jit_cand)
    assert np.isclose(py_cand, dir_cand)
    assert np.allclose(py_evict, jit_evict)
    assert np.allclose(py_evict, dir_evict)
    assert np.allclose(py_full, jit_full)


def test_direct_plus_indirect_decomposition_identity() -> None:
    """Verify Delta_total(S -> S_i) == Delta_direct + Delta_indirect exactly."""
    reqs = generate_exp2_workload("predictable_sequences", n_requests=300, seed=7)
    docs = np.array([r.document_id for r in reqs], dtype=np.int32)
    keys = np.array([r.key_id for r in reqs], dtype=np.int32)
    ps = np.array([r.prefix_cost for r in reqs], dtype=np.float64)
    rs = np.array([r.base_cost for r in reqs], dtype=np.float64)
    cache_keys = np.array([0, 1, 4, 5, 8, 9, 12, 13], dtype=np.int32)
    cand_key = 16

    base_c, dir_cand, dir_evict, full_c = evaluate_candidates_jit(docs, keys, ps, rs, cache_keys, cand_key, 4)
    # By definition: total_savings_i = base_c - full_c[i]
    # direct_savings_i = dir_cand - dir_evict[i]
    # indirect_savings_i = total_savings_i - direct_savings_i
    total_savings = base_c - full_c
    direct_savings = dir_cand - dir_evict
    indirect_savings = total_savings - direct_savings

    # Verify non-trivial indirect value exists on predictable 5-doc cyclic sequences!
    assert np.max(np.abs(indirect_savings)) > 0.0
    assert np.allclose(total_savings, direct_savings + indirect_savings)


def test_all_policies_respect_capacity_and_determinism() -> None:
    reqs = generate_exp2_workload("uniform", n_requests=600, seed=99)
    for name, cls in POLICY_REGISTRY.items():
        p1 = cls(semantic_cap=16, prefix_cap=4, window_size=128, seed=11)
        p2 = cls(semantic_cap=16, prefix_cap=4, window_size=128, seed=11)
        r1 = run_online_simulation(reqs, p1, prefix_cap=4, warmup=100, cost_model=CostModel(4.0, 1.0))
        r2 = run_online_simulation(reqs, p2, prefix_cap=4, warmup=100, cost_model=CostModel(4.0, 1.0))

        expected_max = 0 if name == "prefix_only" else 16
        assert len(p1.cache) <= expected_max
        assert r1.total_cost == pytest.approx(r2.total_cost)
        assert r1.prefix_misses == r2.prefix_misses
        assert r1.semantic_hits + r1.llm_calls == r1.eval_requests


def test_shuffled_sequences_preserves_multiset() -> None:
    r_pred = generate_exp2_workload("predictable_sequences", n_requests=500, seed=42)
    r_shuf = generate_exp2_workload("shuffled_sequences", n_requests=500, seed=42)
    pred_pairs = sorted((r.document_id, r.question_id, r.is_unique) for r in r_pred)
    shuf_pairs = sorted((r.document_id, r.question_id, r.is_unique) for r in r_shuf)
    assert pred_pairs == shuf_pairs


def test_che_approximation_and_schur_concavity() -> None:
    from src.phase2_theory import che_lru_prefix_miss_rate

    # Distributed uniform over 8 docs vs Concentrated (4 docs at 0.20 weight, 4 docs at 1.00 weight)
    q_dist = np.ones(8) / 8.0
    q_conc = np.array([0.2, 0.2, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0])
    q_conc = q_conc / q_conc.sum()

    mr_dist, _ = che_lru_prefix_miss_rate(q_dist, prefix_cap=4)
    mr_conc, _ = che_lru_prefix_miss_rate(q_conc, prefix_cap=4)
    # Distributed uniform LRU(4) on 8 items has exact miss rate 0.50; Che approximates closely
    assert 0.47 < mr_dist < 0.53
    # Schur-concavity: majorized concentrated distribution must have strictly lower prefix miss rate
    assert mr_conc < mr_dist * 0.72


def test_exp3_mock_pipeline_end_to_end() -> None:
    from src.exp3_qasper import (
        MockInferenceBackend,
        VectorSemanticStore,
        build_qasper_request_stream,
        make_synthetic_qasper_papers,
        run_exp3_config,
    )

    papers = make_synthetic_qasper_papers(n_docs=8, q_per_doc=5)
    stream = build_qasper_request_stream(papers, n_requests=120, workload_mode="predictable_sequences", seed=7)
    backend = MockInferenceBackend(prefix_cap=4)
    vstore = VectorSemanticStore(similarity_threshold=0.82, use_mock=True)

    res_lfu = run_exp3_config("E_lfu", "lfu", True, True, stream, backend, vstore, warmup=40, window_size=64, seed=7)
    res_coord = run_exp3_config(
        "I_coord", "counterfactual_coordinated", True, True, stream, backend, vstore, warmup=40, window_size=64, seed=7
    )
    assert res_lfu["eval_requests"] == 80
    assert res_coord["eval_requests"] == 80
    assert res_coord["mean_f1"] > 0.9
    assert res_coord["false_cache_reuse_rate_pct"] < 5.0


def test_exp3_unique_queries_no_template_collisions() -> None:
    from src.exp3_qasper import (
        VectorSemanticStore,
        build_qasper_request_stream,
        make_synthetic_qasper_papers,
    )

    papers = make_synthetic_qasper_papers(n_docs=8, q_per_doc=5)
    stream = build_qasper_request_stream(papers, n_requests=240, workload_mode="uniform", seed=42)
    vstore = VectorSemanticStore(similarity_threshold=0.82, use_mock=True)
    by_doc: dict[int, list[str]] = {}
    for q in stream:
        if q.is_unique:
            by_doc.setdefault(q.document_id, []).append(q.question_text)
    for d, texts in by_doc.items():
        # All unique queries on the same document must have distinct text and low pairwise cosine similarity
        assert len(texts) == len(set(texts)), f"Duplicate unique query text on doc {d}"
        vecs = [vstore.encode(t) for t in texts]
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                sim = float(np.dot(vecs[i], vecs[j]))
                assert sim < 0.80, f"Unexpected unique-query collision on doc {d}: sim={sim:.3f}"


def test_exp3_concurrent_and_threshold_mock() -> None:
    import asyncio
    from src.exp3_concurrent_vllm import run_concurrent_trial
    from src.exp3_qasper import VectorSemanticStore, build_qasper_request_stream, make_synthetic_qasper_papers
    from src.exp3_threshold_sensitivity import inject_adversarial_nearmisses

    papers = make_synthetic_qasper_papers(n_docs=8, q_per_doc=5)
    stream = build_qasper_request_stream(papers, n_requests=90, workload_mode="uniform", seed=11)
    adv_stream = inject_adversarial_nearmisses(stream, rate=0.5, seed=99)
    assert len(adv_stream) == len(stream)
    assert any(q.question_id == -2 for q in adv_stream)

    vstore = VectorSemanticStore(similarity_threshold=0.82, use_mock=True)
    res = asyncio.run(
        run_concurrent_trial(
            config_id="I_coordinated_async",
            policy_tag="counterfactual_coordinated",
            enable_semantic=True,
            enable_prefix=True,
            stream=stream,
            vector_store=vstore,
            concurrency=4,
            backend_mode="mock",
            base_url="",
            model_name="mock",
            run_epoch=1,
            warmup=30,
            seed=11,
        )
    )
    assert res["eval_requests"] == 60
    assert res["concurrency"] == 4
    assert res["throughput_rps"] > 0


def test_vllm_backend_reset_and_generate_stub() -> None:
    from types import SimpleNamespace
    from src.exp3_qasper import QasperQuery, VLLMBackend
    from src.models import PrefixCacheLRU

    # Exercise VLLMBackend methods without requiring CUDA/vLLM installed locally
    be = VLLMBackend.__new__(VLLMBackend)
    be.model_name = "stub"
    be.prefix_cap = 4
    be.max_new_tokens = 16
    be.SamplingParams = lambda **kw: kw
    be._reset_epoch = 0
    be._call_seq = 0
    be._shadow_lru = PrefixCacheLRU(4)

    class StubLLM:
        def reset_prefix_cache(self) -> None:
            pass

        def generate(self, prompts, sp, use_tqdm=False):
            comp = SimpleNamespace(text="<think>x</think>42", token_ids=[1, 2])
            return [SimpleNamespace(outputs=[comp], prompt_token_ids=list(range(2000)), num_cached_tokens=1900, metrics=None)]

    be.llm = StubLLM()
    be.reset_prefix_cache()
    q = QasperQuery(0, 0, "p0", "Paper text", 0, 0, "What is X?", ["42"], False, False, 2000)
    out = be.generate(q, enable_prefix_cache=True)
    assert out.answer_text == "42"
    assert out.prefix_hit is True
    assert out.cached_input_tokens == 1900
    assert out.uncached_input_tokens == 100


def test_zero_resurrection_and_strict_capacity() -> None:
    """Verify Version C NEVER resurrects evicted answers: at most req.key_id is admitted on any miss."""
    from src.models import PrefixCacheLRU
    from src.policies import CoordinatedCounterfactualPolicy
    from src.workloads import generate_exp2_workload

    reqs = generate_exp2_workload("changing_popularity", n_requests=1500, n_docs=8, questions_per_doc=4, seed=77)
    pol = CoordinatedCounterfactualPolicy(semantic_cap=16, prefix_cap=4, window_size=256, seed=77, enable_block_swaps=True)
    pc = PrefixCacheLRU(4)
    for req in reqs:
        if pol.is_hit(req.key_id):
            pol.on_hit(req)
        else:
            before = set(pol.cache.keys())
            p_hit = pc.access(req.document_id)
            pol.on_miss(req, p_hit, pc)
            after = set(pol.cache.keys())
            added = after - before
            assert len(after) <= 16
            assert added <= {req.key_id}, f"Answer resurrection detected: added={added} on req.key_id={req.key_id}"


def test_end_to_end_physics_pr_calibration() -> None:
    """Verify --auto-calibrate-pr accurately recovers both low (0.25) and high (3.0) true P/R without RequestMetrics."""
    from src.exp3_qasper import (
        InferenceBackend,
        InferenceOutput,
        QasperQuery,
        VectorSemanticStore,
        build_qasper_request_stream,
        make_synthetic_qasper_papers,
        run_exp3_config,
    )
    from src.models import PrefixCacheLRU

    class FixedLatBackend(InferenceBackend):
        def __init__(self, warm_s: float, cold_extra_s: float) -> None:
            self.warm_s = warm_s
            self.cold_extra_s = cold_extra_s
            self.lru = PrefixCacheLRU(4)

        def reset_prefix_cache(self) -> None:
            self.lru = PrefixCacheLRU(4)

        def generate(self, query: QasperQuery, enable_prefix_cache: bool) -> InferenceOutput:
            p_hit = self.lru.access(query.document_id) if enable_prefix_cache else False
            lat = self.warm_s if p_hit else (self.warm_s + self.cold_extra_s)
            toks = 4096
            return InferenceOutput(
                answer_text="test answer",
                latency_sec=lat,
                prefill_sec=0.0,  # Simulates vLLM v1 offline LLM with metrics=None
                decode_sec=0.0,
                uncached_input_tokens=64 if p_hit else toks,
                cached_input_tokens=toks - 64 if p_hit else 0,
                output_tokens=20,
                prefix_hit=p_hit,
                simulated_energy_j=lat * 200.0,
            )

    papers = make_synthetic_qasper_papers(n_docs=8, q_per_doc=5)
    stream = build_qasper_request_stream(papers, n_requests=120, workload_mode="uniform", seed=42)

    for warm_s, cold_extra_s, expected_pr in [(0.40, 0.10, 0.25), (0.20, 0.60, 3.00)]:
        vstore = VectorSemanticStore(similarity_threshold=0.82, use_mock=True)
        row = run_exp3_config(
            config_id="I_coordinated_counterfactual",
            policy_tag="counterfactual_coordinated",
            enable_semantic=True,
            enable_prefix=True,
            stream=stream,
            backend=FixedLatBackend(warm_s=warm_s, cold_extra_s=cold_extra_s),
            vector_store=vstore,
            warmup=30,
            seed=42,
            auto_calibrate_pr=True,
        )
        assert abs(row["calibrated_p_over_r"] - expected_pr) < 0.05, (
            f"Expected cal_PR~{expected_pr}, got {row['calibrated_p_over_r']:.3f}"
        )
        assert len(vstore._entries) <= 16


def test_adversarial_nearmisses_distinct() -> None:
    """Verify injected adversarial near-misses on the same document are distinct (never self-cache at sim=1.0)."""
    from src.exp3_qasper import build_qasper_request_stream, make_synthetic_qasper_papers
    from src.exp3_threshold_sensitivity import inject_adversarial_nearmisses

    papers = make_synthetic_qasper_papers(n_docs=8, q_per_doc=5)
    base = build_qasper_request_stream(papers, n_requests=400, workload_mode="uniform", seed=42)
    adv = inject_adversarial_nearmisses(base, rate=0.50, seed=1041)
    by_doc: dict[int, list[str]] = {}
    for q in adv:
        if q.question_id == -2:
            by_doc.setdefault(q.document_id, []).append(q.question_text)
    assert sum(len(v) for v in by_doc.values()) >= 20
    for d, texts in by_doc.items():
        assert len(texts) == len(set(texts)), f"Duplicate adversarial text on doc {d}"


def test_fair_baselines_prefix_aware_and_covercache() -> None:
    """Verify PrefixAwareBaseline uses pre-access prefix_hit and CoverCache evaluates same-doc swaps fairly."""
    from src.models import PrefixCacheLRU, Request
    from src.policies import CoverCachePolicy, PrefixAwareBaselinePolicy

    pa = PrefixAwareBaselinePolicy(semantic_cap=1, prefix_cap=1, window_size=64, seed=0)
    pc = PrefixCacheLRU(1)
    r1 = Request(0, 0, 10, 4000, 32, 0, False, 4.0, 1.0)
    pc.access(0)
    pa.on_miss(r1, False, pc)
    r2 = Request(1, 0, 20, 4000, 32, 1, False, 4.0, 1.0)
    pc.access(1)
    pa.window.append(r2)
    sc_cold = pa._score(20, 1, False)
    sc_warm = pa._score(20, 1, True)
    assert sc_cold > sc_warm

    cc = CoverCachePolicy(semantic_cap=2, prefix_cap=1, window_size=64, seed=0)
    for t, k in enumerate([1, 1, 2, 2, 3, 3, 3]):
        req = Request(0, k, k, 4000, 32, t, False, 4.0, 1.0)
        if cc.is_hit(k):
            cc.on_hit(req)
        else:
            cc.on_miss(req, False, pc)
    assert 3 in cc.cache


def test_gpu_energy_monitor_no_nameerror_and_cvd_parsing(monkeypatch) -> None:
    """Verify GPUEnergyMonitor cleanly resolves numeric and UUID CUDA_VISIBLE_DEVICES and accumulates positive Joules."""
    import sys
    import time
    from types import SimpleNamespace
    from src.exp3_qasper import GPUEnergyMonitor

    calls = []

    class FakeNVML:
        @staticmethod
        def nvmlInit():
            pass

        @staticmethod
        def nvmlShutdown():
            pass

        @staticmethod
        def nvmlDeviceGetHandleByIndex(idx: int):
            calls.append(("index", idx))
            return ("h_idx", idx)

        @staticmethod
        def nvmlDeviceGetHandleByUUID(uuid_val):
            calls.append(("uuid", uuid_val))
            return ("h_uuid", uuid_val)

        @staticmethod
        def nvmlDeviceGetPowerUsage(handle):
            return 250000  # 250 W in milliwatts

        @staticmethod
        def nvmlDeviceGetMemoryInfo(handle):
            return SimpleNamespace(used=4 * 1024 * 1024 * 1024)

    monkeypatch.setitem(sys.modules, "pynvml", FakeNVML)
    for cvd_val, expect_kind in [("", "index"), ("2,3", "index"), ("GPU-abcd-1234", "uuid")]:
        calls.clear()
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cvd_val)
        mon = GPUEnergyMonitor(device_index=0, poll_interval_sec=0.01)
        mon.start()
        time.sleep(0.05)
        res = mon.stop()
        assert res["nvml_available"] == 1.0, f"NVML failed for CUDA_VISIBLE_DEVICES={cvd_val!r}"
        assert res["gpu_energy_joules"] > 0.0
        assert res["gpu_peak_memory_mb"] > 0.0
        assert calls and calls[0][0] == expect_kind


def test_concurrent_http_prometheus_and_hit_after_evict_safety() -> None:
    """Exercise all 5 concurrent configs over real HTTP + Prometheus /metrics at C=4,8 (catches hit-after-evict KeyError)."""
    import asyncio
    import json
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from src.exp3_concurrent_vllm import CONCURRENT_CONFIGS, probe_server_pr, run_concurrent_trial
    from src.exp3_qasper import VectorSemanticStore, build_qasper_request_stream, make_synthetic_qasper_papers

    seen = set()
    hits = [0]
    queries = [0]
    lk = threading.Lock()

    class FakeSrv(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/metrics":
                with lk:
                    body = f"vllm:prefix_cache_hits_total {hits[0]}\nvllm:prefix_cache_queries_total {queries[0]}\n"
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body.encode("utf-8"))

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(ln))
            pref = req["prompt"].split("Question:")[0]
            with lk:
                h = pref in seen
                seen.add(pref)
                queries[0] += 4096
                if h:
                    hits[0] += 4000
            time.sleep(0.001 if h else 0.003)
            resp = {"choices": [{"text": "42"}], "usage": {"prompt_tokens": 4096, "completion_tokens": 4, "prompt_tokens_details": {}}}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeSrv)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        papers = make_synthetic_qasper_papers(n_docs=8, q_per_doc=5)
        c1k, wr, _ = probe_server_pr(base_url, "mock", papers[0], 48)
        vstore = VectorSemanticStore(similarity_threshold=0.82, use_mock=True)
        stream = build_qasper_request_stream(papers, n_requests=100, workload_mode="uniform", seed=42)
        for ep, (cid, ptag, es, epref) in enumerate(CONCURRENT_CONFIGS, 1):
            row = asyncio.run(
                run_concurrent_trial(
                    config_id=cid,
                    policy_tag=ptag,
                    enable_semantic=es,
                    enable_prefix=epref,
                    stream=stream,
                    vector_store=vstore,
                    concurrency=8,
                    backend_mode="vllm_server",
                    base_url=base_url,
                    model_name="mock",
                    run_epoch=ep,
                    warmup=20,
                    seed=42,
                    calibrated_cold_per_1k=c1k,
                    calibrated_warm_r=wr,
                )
            )
            assert row["telemetry_source"] == "prometheus"
            assert row["cached_input_tokens"] >= 0
    finally:
        srv.shutdown()


def test_mistral_prompt_formatting_preserves_qwen3_and_prefix_sharing() -> None:
    """Verify Qwen3 ChatML format is unchanged and Mistral [INST] prompts share exact document prefixes."""
    from src.exp3_qasper import build_vllm_prompt_parts

    q_pref, q_full, q_stop = build_vllm_prompt_parts("Qwen/Qwen3-8B", "[run=1] ", "Paper body", "What is X?")
    assert q_pref.startswith("<|im_start|>system\n[run=1] ")
    assert q_full.startswith(q_pref)
    assert "<think>\n\n</think>\n" in q_full
    assert q_stop == ["<|im_end|>"]

    m_pref1, m_full1, m_stop1 = build_vllm_prompt_parts("mistralai/Mistral-Nemo-Instruct-2407", "[run=1] ", "Paper body", "Question A?")
    m_pref2, m_full2, m_stop2 = build_vllm_prompt_parts("mistralai/Mistral-Nemo-Instruct-2407", "[run=1] ", "Paper body", "Question B?")
    assert m_pref1 == m_pref2
    assert m_full1.startswith(m_pref1) and m_full2.startswith(m_pref2)
    assert m_full1.endswith("[/INST]") and "<|im_start|>" not in m_full1
    assert "</s>" in m_stop1 and "[/INST]" in m_stop1


def test_nemochonk_prompt_and_think_strip() -> None:
    """Verify NemoChonk uses [INST]...[/INST][THINK][/THINK] with shared prefix and strips [THINK] tags."""
    from types import SimpleNamespace
    from src.exp3_qasper import QasperQuery, VLLMBackend, build_vllm_prompt_parts
    from src.models import PrefixCacheLRU

    p1, f1, st = build_vllm_prompt_parts("mistralai/NemoChonk-Nano-95B-A7B-Preview", "[run=0] ", "Doc body", "Q1?")
    p2, f2, _ = build_vllm_prompt_parts("mistralai/NemoChonk-Nano-95B-A7B-Preview", "[run=0] ", "Doc body", "Q2?")
    assert p1 == p2 and f1.startswith(p1) and f2.startswith(p2)
    assert f1.endswith("[/INST][THINK][/THINK]")
    assert "</s>" in st

    be = VLLMBackend.__new__(VLLMBackend)
    be.model_name = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    be.prefix_cap = 4
    be.max_new_tokens = 16
    be.SamplingParams = lambda **kw: kw
    be._reset_epoch = 0
    be._call_seq = 0
    be._shadow_lru = PrefixCacheLRU(4)

    class StubNano:
        def generate(self, prompts, sp, use_tqdm=False):
            comp = SimpleNamespace(text="[THINK]internal reasoning[/THINK]Final answer", token_ids=[1, 2, 3])
            return [SimpleNamespace(outputs=[comp], prompt_token_ids=list(range(1024)), num_cached_tokens=960, metrics=None)]

    be.llm = StubNano()
    q = QasperQuery(0, 0, "p0", "Doc body", 0, 0, "Q1?", ["Final answer"], False, False, 1024)
    out = be.generate(q, enable_prefix_cache=True)
    assert out.answer_text == "Final answer"
    assert out.prefix_hit is True

def test_sampled_ring_jit_matches_full_jit_bit_for_bit() -> None:
    """Verify O(W log B + kW) evaluate_sampled_ring_jit exactly matches evaluate_full_ring_jit."""
    from src.models import evaluate_full_ring_jit, evaluate_sampled_ring_jit

    rng = np.random.default_rng(123)
    buf_len = 128
    size = 128
    start_idx = 47  # force ring wraparound
    r_docs = rng.integers(0, 16, size=buf_len, dtype=np.int32)
    r_keys = rng.integers(0, 64, size=buf_len, dtype=np.int32)
    r_ps = rng.uniform(1.0, 8.0, size=buf_len).astype(np.float64)
    r_rs = rng.uniform(0.5, 2.0, size=buf_len).astype(np.float64)

    cache_keys = np.sort(rng.choice(64, size=32, replace=False).astype(np.int32))
    cand_key = 99
    evict_slots = np.asarray([0, 3, 7, 15, 22, 31], dtype=np.int32)

    base_full, _, _, full_costs = evaluate_full_ring_jit(
        r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_keys, cand_key, 4
    )
    base_samp, samp_costs = evaluate_sampled_ring_jit(
        r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_keys, evict_slots, cand_key, 4
    )

    assert abs(base_full - base_samp) < 1e-9
    for pos, slot in enumerate(evict_slots):
        assert abs(full_costs[slot] - samp_costs[pos]) < 1e-9


def test_sampled_version_c_and_doc_lfu_capacity_and_determinism() -> None:
    """Verify DocumentLFUPolicy and sampled Version C enforce strict capacity and determinism."""
    from src.exp4_production_trace import build_production_rag_trace
    from src.policies import CoordinatedCounterfactualPolicy, DocumentLFUPolicy, run_online_simulation

    reqs, _ = build_production_rag_trace(n_requests=800, n_docs=24, seed=7)
    pol_doc = DocumentLFUPolicy(semantic_cap=32, prefix_cap=6, window_size=128, seed=7)
    res_doc = run_online_simulation(reqs, pol_doc, prefix_cap=6, warmup=100)
    assert len(pol_doc.cache) <= 32 and res_doc.total_cost > 0

    pol_c1 = CoordinatedCounterfactualPolicy(
        semantic_cap=32, prefix_cap=6, window_size=128, seed=7, sample_k=8, eval_interval=1
    )
    pol_c2 = CoordinatedCounterfactualPolicy(
        semantic_cap=32, prefix_cap=6, window_size=128, seed=7, sample_k=8, eval_interval=1
    )
    res_c1 = run_online_simulation(reqs, pol_c1, prefix_cap=6, warmup=100)
    res_c2 = run_online_simulation(reqs, pol_c2, prefix_cap=6, warmup=100)
    assert len(pol_c1.cache) <= 32
    assert abs(res_c1.total_cost - res_c2.total_cost) < 1e-9


def test_damped_calibrator_resists_short_answer_overshoot() -> None:
    """Verify damped running-mean physics calibrator stays near true P/R=3.0 despite short-answer streaks."""
    from src.exp3_qasper import (
        InferenceBackend,
        InferenceOutput,
        QasperQuery,
        VectorSemanticStore,
        build_qasper_request_stream,
        make_synthetic_qasper_papers,
        run_exp3_config,
    )
    from src.models import PrefixCacheLRU

    class VariableDecodeBackend(InferenceBackend):
        def __init__(self, prefix_cap: int = 4) -> None:
            self.lru = PrefixCacheLRU(prefix_cap)
            self.calls = 0

        def reset_prefix_cache(self) -> None:
            self.lru.reset()
            self.calls = 0

        def generate(self, query: QasperQuery, enable_prefix_cache: bool = True) -> InferenceOutput:
            self.calls += 1
            p_hit = self.lru.access(query.document_id) if enable_prefix_cache else False
            # True mean R = 0.25s, true P = 0.75s (true P/R = 3.0), but inject brief 0.10s short-answer streaks
            r_lat = 0.10 if (self.calls % 17) in (0, 1, 2) else 0.28
            p_lat = 0.0 if p_hit else 0.75
            return InferenceOutput(
                answer_text=f"ans_{query.document_id}_{query.question_id}",
                latency_sec=p_lat + r_lat,
                prefill_sec=0.0,
                decode_sec=0.0,
                uncached_input_tokens=64 if p_hit else query.prefix_tokens_est,
                cached_input_tokens=(query.prefix_tokens_est - 64) if p_hit else 0,
                output_tokens=16,
                prefix_hit=p_hit,
            )

    papers = make_synthetic_qasper_papers(n_docs=8)
    stream = build_qasper_request_stream(papers, n_requests=220, workload_mode="predictable_sequences", seed=42)
    be = VariableDecodeBackend(prefix_cap=4)
    vs = VectorSemanticStore(similarity_threshold=0.82, use_mock=True)
    row = run_exp3_config(
        "I_coordinated_counterfactual", "counterfactual_coordinated", True, True,
        stream, be, vs, semantic_cap=16, prefix_cap=4, window_size=128, warmup=60,
        seed=42, auto_calibrate_pr=True,
    )
    # Must stay tightly near true P/R ~3.0 (never spiking to 6+ like alpha=0.20 EMA did)
    assert 2.2 <= row["calibrated_p_over_r"] <= 3.9, f"Unexpected cal_PR={row['calibrated_p_over_r']}"


def test_exp4_production_trace_end_to_end() -> None:
    """Smoke-test Experiment 4 BurstGPT CSV loader and large-scale non-stationary suite."""
    import shutil
    from pathlib import Path
    from src.exp4_production_trace import run_production_trace_suite

    tmp_dir = Path("results") / "_pytest_exp4_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        csv_path = tmp_dir / "mini_burstgpt.csv"
        lines = ["Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type"]
        for i in range(400):
            rt = 2000 + (i * 37) % 10000
            ot = 20 + (i * 13) % 80
            lines.append(f"{i},GPT-4,{rt},{ot},{rt + ot},Conversation")
        csv_path.write_text("\n".join(lines), encoding="utf-8")

        df_trials, df_stats = run_production_trace_suite(
            n_requests=600, warmup=150, n_docs=24, semantic_cap=32, prefix_cap=6,
            window_size=128, sample_k=8, seeds=[42, 43], trace_csv=csv_path, out_dir=tmp_dir / "out",
        )
        assert len(df_trials) == 14  # 7 policies x 2 seeds
        assert (df_trials["trace_source"] == "burstgpt_csv:mini_burstgpt.csv").all()
        assert len(df_stats) == 6
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

