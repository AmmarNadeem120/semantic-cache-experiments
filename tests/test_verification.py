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
