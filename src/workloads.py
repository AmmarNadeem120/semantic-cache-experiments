"""Workload generators for Section 6 mathematical proof, Experiment 1, and Experiment 2."""

from __future__ import annotations

import numpy as np

from .models import Request


def make_section6_example(prefix_cost: float = 4.0, base_cost: float = 1.0) -> tuple[list[Request], int, int]:
    """Construct the exact 13-request sequence from Section 6 of the research plan.

    Competing candidates for 1 semantic cache slot (with prefix cache capacity = 1):
      - key_x (appears 2 times -> 15.4% hit rate): 11 LLM calls, 9 document prefix misses => 9P + 11R
      - key_y (appears 3 times -> 23.1% hit rate): 10 LLM calls, 10 document prefix misses => 10P + 10R
    Caching X beats caching Y whenever P > R despite lower semantic hit rate.
    """
    # Documents: A=0, B=1, C=2
    # Candidate X = (doc=1, q=0) -> key_id = 100
    # Candidate Y = (doc=2, q=0) -> key_id = 200
    key_x = 100
    key_y = 200
    # Sequence:
    # 0..4: A, B(X), A, B(X), A  -> caching X yields A, A, A (3 calls, 1 miss); caching Y yields 5 calls, 5 misses
    # 5..12: C(Y), B, C(Y), A, C(Y), B, A, B
    #   under X: A(prev) then C, B, C, A, C, B, A, B -> 8 calls, 8 misses => total 11 calls, 9 misses
    #   under Y: A(prev) then B, A, B, A, B -> 5 calls, 5 misses => total 10 calls, 10 misses
    spec = [
        (0, 1, 1),      # A
        (1, 0, key_x),  # B (X)
        (0, 2, 2),      # A
        (1, 0, key_x),  # B (X)
        (0, 3, 3),      # A
        (2, 0, key_y),  # C (Y)
        (1, 4, 4),      # B
        (2, 0, key_y),  # C (Y)
        (0, 5, 5),      # A
        (2, 0, key_y),  # C (Y)
        (1, 6, 6),      # B
        (0, 7, 7),      # A
        (1, 8, 8),      # B
    ]
    requests = [
        Request(
            document_id=doc,
            question_id=q,
            key_id=key,
            input_tokens=4096,
            output_tokens=120,
            timestamp=t,
            is_unique=(key not in (key_x, key_y)),
            prefix_cost=prefix_cost,
            base_cost=base_cost,
        )
        for t, (doc, q, key) in enumerate(spec)
    ]
    return requests, key_x, key_y


def generate_exp1_requests(
    n_requests: int = 4000,
    n_docs: int = 8,
    questions_per_doc: int = 4,
    unique_prob: float = 0.20,
    grouped_by_doc: bool = False,
    seed: int = 0,
    prefix_cost: float = 4.0,
    base_cost: float = 1.0,
) -> list[Request]:
    """Generate Experiment 1 synthetic document-QA stream."""
    rng = np.random.default_rng(seed)
    if grouped_by_doc:
        # Requests grouped contiguously by document
        per_doc = n_requests // n_docs
        docs = np.repeat(np.arange(n_docs), per_doc)
        if len(docs) < n_requests:
            extra = rng.integers(0, n_docs, size=n_requests - len(docs))
            docs = np.concatenate([docs, extra])
    else:
        docs = rng.integers(0, n_docs, size=n_requests)

    is_unique_arr = rng.random(n_requests) < unique_prob
    q_choices = rng.integers(0, questions_per_doc, size=n_requests)

    requests: list[Request] = []
    for t in range(n_requests):
        doc = int(docs[t])
        if bool(is_unique_arr[t]):
            qid = -1
            key = -(t + 1)
            uniq = True
        else:
            qid = int(q_choices[t])
            key = doc * questions_per_doc + qid
            uniq = False
        requests.append(
            Request(
                document_id=doc,
                question_id=qid,
                key_id=key,
                input_tokens=4096,
                output_tokens=120,
                timestamp=t,
                is_unique=uniq,
                prefix_cost=prefix_cost,
                base_cost=base_cost,
            )
        )
    return requests


def generate_exp2_workload(
    workload_name: str,
    n_requests: int = 10000,
    n_docs: int = 8,
    questions_per_doc: int = 4,
    unique_prob: float = 0.20,
    seed: int = 0,
    prefix_cost: float = 4.0,
    base_cost: float = 1.0,
) -> list[Request]:
    """Generate one of the 5 Experiment 2 workloads.

    Workloads:
      - uniform: Uniform document and recurring question distribution (20% unique).
      - bursty: Topic-concentrated bursts (hot subset of 2-3 docs takes 75% of traffic
                for bursts of ~200-350 requests before switching).
      - changing_popularity: Zipfian document popularity whose ranking rotates every 2,500 requests.
      - predictable_sequences: Recurring 5-document interleaved workflows (just above prefix cap 4)
                plus 20% unique queries, testing exploitation of temporal order.
      - shuffled_sequences: Exact multiset permutation of predictable_sequences, isolating
                the contribution of temporal order vs stationary frequency.
    """
    rng = np.random.default_rng(seed)

    if workload_name == "uniform":
        return generate_exp1_requests(
            n_requests=n_requests,
            n_docs=n_docs,
            questions_per_doc=questions_per_doc,
            unique_prob=unique_prob,
            grouped_by_doc=False,
            seed=seed,
            prefix_cost=prefix_cost,
            base_cost=base_cost,
        )

    if workload_name == "bursty":
        requests: list[Request] = []
        t = 0
        # Active burst subset of 5 documents (just above prefix cap 4) or 3-5 docs
        # Wait: keep 2-3 hot docs at 75% traffic with background across remaining docs
        # so both concentration and adaptation matter.
        while t < n_requests:
            burst_len = int(rng.integers(250, 450))
            hot_size = int(rng.choice([3, 4, 5]))
            hot_docs = rng.choice(n_docs, size=hot_size, replace=False)
            cold_docs = np.array([d for d in range(n_docs) if d not in hot_docs], dtype=np.int64)
            end_t = min(n_requests, t + burst_len)
            for cur_t in range(t, end_t):
                if rng.random() < 0.80 or len(cold_docs) == 0:
                    doc = int(rng.choice(hot_docs))
                else:
                    doc = int(rng.choice(cold_docs))
                if rng.random() < unique_prob:
                    qid, key, uniq = -1, -(cur_t + 1), True
                else:
                    qid = int(rng.integers(0, questions_per_doc))
                    key, uniq = doc * questions_per_doc + qid, False
                requests.append(
                    Request(doc, qid, key, 4096, 120, cur_t, uniq, prefix_cost, base_cost)
                )
            t = end_t
        return requests

    if workload_name == "changing_popularity":
        # Non-stationary Zipfian document popularity rotating every 2,500 requests
        ranks = np.arange(1, n_docs + 1, dtype=np.float64)
        base_probs = (1.0 / np.power(ranks, 0.85))
        base_probs /= base_probs.sum()

        # Mild within-document question skew
        q_probs = np.array([0.34, 0.27, 0.22, 0.17], dtype=np.float64)
        if questions_per_doc != 4:
            q_probs = np.ones(questions_per_doc, dtype=np.float64) / questions_per_doc

        phase_len = max(1, n_requests // 4)
        perm = rng.permutation(n_docs)
        requests = []
        for t in range(n_requests):
            if t > 0 and t % phase_len == 0:
                # Shift popularity ranking so previously cold docs become hot
                perm = np.roll(perm, n_docs // 2)
            doc_rank = int(rng.choice(n_docs, p=base_probs))
            doc = int(perm[doc_rank])
            if rng.random() < unique_prob:
                qid, key, uniq = -1, -(t + 1), True
            else:
                qid = int(rng.choice(questions_per_doc, p=q_probs))
                key, uniq = doc * questions_per_doc + qid, False
            requests.append(
                Request(doc, qid, key, 4096, 120, t, uniq, prefix_cost, base_cost)
            )
        return requests

    if workload_name in ("predictable_sequences", "shuffled_sequences"):
        # Recurring multi-document cyclic workflow templates.
        # Core 5-document round-robin cycles thrash a 4-document LRU prefix cache (100% miss rate
        # if all 5 documents reach the prefix cache), while caching one full document's recurring
        # questions drops the remaining 4-doc cycle cleanly inside the prefix cache!
        # We run two alternating 5-doc cycles sharing documents 0..2 and using bridge docs 3..7,
        # plus 20% unique queries.
        # Specifically:
        #   Cycle A (60% of templates): docs [0, 1, 2, 3, 4]
        #   Cycle B (40% of templates): docs [0, 1, 2, 5, 6] with occasional doc 7 bridge
        # Each recurring doc cycles deterministically through its 4 questions q0..q3.
        requests = []
        doc_q_cursor = [0] * n_docs
        t = 0
        cycle_idx = 0
        while t < n_requests:
            # Choose deterministic repeating template
            if cycle_idx % 5 < 3:
                seq_docs = [0, 1, 2, 3, 4]
            elif cycle_idx % 5 == 3:
                seq_docs = [0, 1, 2, 5, 6]
            else:
                seq_docs = [0, 1, 2, 6, 7]
            cycle_idx += 1

            for doc in seq_docs:
                if t >= n_requests:
                    break
                if rng.random() < unique_prob:
                    qid, key, uniq = -1, -(t + 1), True
                else:
                    qid = doc_q_cursor[doc] % questions_per_doc
                    doc_q_cursor[doc] += 1
                    key, uniq = doc * questions_per_doc + qid, False
                requests.append(
                    Request(doc, qid, key, 4096, 120, t, uniq, prefix_cost, base_cost)
                )
                t += 1

        if workload_name == "shuffled_sequences":
            # Exact same multiset of requests, randomly permuted in time
            order = rng.permutation(len(requests))
            shuffled: list[Request] = []
            for new_t, old_idx in enumerate(order):
                r = requests[int(old_idx)]
                shuffled.append(
                    Request(
                        document_id=r.document_id,
                        question_id=r.question_id,
                        key_id=r.key_id,
                        input_tokens=r.input_tokens,
                        output_tokens=r.output_tokens,
                        timestamp=new_t,
                        is_unique=r.is_unique,
                        prefix_cost=r.prefix_cost,
                        base_cost=r.base_cost,
                    )
                )
            return shuffled

        return requests

    raise ValueError(f"Unknown workload: {workload_name}")
