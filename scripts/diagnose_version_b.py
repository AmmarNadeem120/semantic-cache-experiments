"""Diagnose why unregularized Version B underperformed on skewed random-order workloads."""
from collections import Counter
import numpy as np
from src.models import CostModel, simulate_fixed_semantic_cache
from src.policies import POLICY_REGISTRY, CounterfactualFullPolicy, run_online_simulation
from src.workloads import generate_exp2_workload

for wl in ["uniform", "bursty", "changing_popularity", "predictable_sequences", "shuffled_sequences"]:
    reqs = generate_exp2_workload(wl, n_requests=10000, seed=2000)
    eval_reqs = reqs[2000:]
    doc_freq = Counter(r.document_id for r in eval_reqs)
    print(f"\n=== {wl} | doc freqs (eval): {dict(sorted(doc_freq.items()))} ===")
    for pname in ["lfu", "static_concentration", "counterfactual_direct", "counterfactual_full"]:
        pol = POLICY_REGISTRY[pname](16, 4, 512, 2777)
        res = run_online_simulation(reqs, pol, 4, 2000, CostModel(4.0, 1.0))
        print(
            f"  {pname:24s} | cost={res.total_cost:7.1f} | hr={res.semantic_hit_rate*100:5.1f}% | "
            f"misses={res.prefix_misses:4d} | swaps={res.swaps_made:4d} | final_docs={dict(sorted(pol.doc_distribution().items()))}"
        )

    # Test regularized Version B (min_gain_margin = 2*P, and window = 1024)
    for w, m in [(512, 4.0), (512, 8.0), (512, 12.0), (1024, 8.0)]:
        pol = CounterfactualFullPolicy(16, 4, window_size=w, seed=2777, min_gain_margin=m)
        res = run_online_simulation(reqs, pol, 4, 2000, CostModel(4.0, 1.0))
        print(
            f"  full(w={w:4d}, m={m:4.1f})       | cost={res.total_cost:7.1f} | hr={res.semantic_hit_rate*100:5.1f}% | "
            f"misses={res.prefix_misses:4d} | swaps={res.swaps_made:4d} | final_docs={dict(sorted(pol.doc_distribution().items()))}"
        )

    # Check static oracle on top-4 docs vs bottom-4 docs (for stationary workloads)
    ranked_docs = [d for d, _ in doc_freq.most_common()]
    top4_keys = {d * 4 + q for d in ranked_docs[:4] for q in range(4)}
    bot4_keys = {d * 4 + q for d in ranked_docs[4:] for q in range(4)}
    r_top = simulate_fixed_semantic_cache(eval_reqs, top4_keys, 4, CostModel(4.0, 1.0))
    r_bot = simulate_fixed_semantic_cache(eval_reqs, bot4_keys, 4, CostModel(4.0, 1.0))
    print(f"  [Oracle top-4 docs]      | cost={r_top['total_cost']:7.1f} | hr={r_top['semantic_hit_rate']*100:5.1f}% | misses={int(r_top['prefix_misses']):4d}")
    print(f"  [Oracle bot-4 docs]      | cost={r_bot['total_cost']:7.1f} | hr={r_bot['semantic_hit_rate']*100:5.1f}% | misses={int(r_bot['prefix_misses']):4d}")
