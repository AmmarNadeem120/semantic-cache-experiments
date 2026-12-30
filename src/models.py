"""Core data structures, cost model, prefix cache, and fast counterfactual replay kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        def decorator(fn):
            return fn

        return decorator


@dataclass(slots=True)
class Request:
    """Single incoming LLM request with document prefix and semantic question identity."""

    document_id: int
    question_id: int
    key_id: int  # >=0 for recurring (doc, q) pairs; <0 unique ID for nonrecurring queries
    input_tokens: int
    output_tokens: int
    timestamp: int
    is_unique: bool = False
    prefix_cost: float = 4.0
    base_cost: float = 1.0


@dataclass(frozen=True)
class CostModel:
    """Compute cost model: C = prefix_misses * P + llm_calls * R."""

    prefix_cost_P: float = 4.0
    base_cost_R: float = 1.0

    def call_cost(self, prefix_hit: bool, p_override: float | None = None, r_override: float | None = None) -> float:
        p = self.prefix_cost_P if p_override is None else p_override
        r = self.base_cost_R if r_override is None else r_override
        return r if prefix_hit else (p + r)


class PrefixCacheLRU:
    """Exact LRU prefix cache for document KV prefixes."""

    __slots__ = ("capacity", "_items")

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("Prefix cache capacity must be non-negative.")
        self.capacity = capacity
        self._items: list[int] = []

    def reset(self) -> None:
        self._items.clear()

    def clear(self) -> None:
        self._items.clear()

    def contains(self, doc_id: int) -> bool:
        return doc_id in self._items

    def access(self, doc_id: int) -> bool:
        """Access document prefix. Returns True on prefix hit, False on prefix miss."""
        if self.capacity == 0:
            return False
        items = self._items
        try:
            idx = items.index(doc_id)
            if idx != 0:
                items.pop(idx)
                items.insert(0, doc_id)
            return True
        except ValueError:
            if len(items) >= self.capacity:
                items.pop()
            items.insert(0, doc_id)
            return False

    def snapshot(self) -> list[int]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)


@njit(cache=True)
def evaluate_direct_ring_jit(
    ring_docs: np.ndarray,
    ring_keys: np.ndarray,
    ring_P: np.ndarray,
    ring_R: np.ndarray,
    start_idx: int,
    size: int,
    cache_keys: np.ndarray,
    cand_key: int,
    prefix_cap: int,
) -> tuple[float, float, np.ndarray]:
    """Version A (Direct only): single baseline S0 replay over a zero-copy ring buffer."""
    buf_len = ring_docs.shape[0]
    k = cache_keys.shape[0]
    baseline_cost = 0.0
    direct_cand_gain = 0.0
    direct_evict_losses = np.zeros(k, dtype=np.float64)

    lru = np.empty(prefix_cap if prefix_cap > 0 else 1, dtype=np.int32)
    lru_len = 0

    idx = start_idx
    for _ in range(size):
        wk = ring_keys[idx]
        doc = ring_docs[idx]
        p_val = ring_P[idx]
        r_val = ring_R[idx]
        idx += 1
        if idx == buf_len:
            idx = 0

        # Identify slot
        s = -1
        if wk == cand_key:
            s = k
        else:
            for j in range(k):
                if cache_keys[j] == wk:
                    s = j
                    break

        # Check prefix residency before step
        found = -1
        for i in range(lru_len):
            if lru[i] == doc:
                found = i
                break

        if 0 <= s < k:
            if found >= 0:
                direct_evict_losses[s] += r_val
            else:
                direct_evict_losses[s] += p_val + r_val
            continue

        if found >= 0:
            step_cost = r_val
            for j in range(found, 0, -1):
                lru[j] = lru[j - 1]
            lru[0] = doc
        else:
            step_cost = p_val + r_val
            if prefix_cap > 0:
                if lru_len < prefix_cap:
                    for j in range(lru_len, 0, -1):
                        lru[j] = lru[j - 1]
                    lru[0] = doc
                    lru_len += 1
                else:
                    for j in range(prefix_cap - 1, 0, -1):
                        lru[j] = lru[j - 1]
                    lru[0] = doc

        baseline_cost += step_cost
        if s == k:
            direct_cand_gain += step_cost

    return baseline_cost, direct_cand_gain, direct_evict_losses


@njit(cache=True)
def evaluate_full_ring_jit(
    ring_docs: np.ndarray,
    ring_keys: np.ndarray,
    ring_P: np.ndarray,
    ring_R: np.ndarray,
    start_idx: int,
    size: int,
    cache_keys: np.ndarray,
    cand_key: int,
    prefix_cap: int,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    r"""Version B (Direct + Indirect): exact counterfactual replay over a zero-copy ring buffer.

    Returns:
        baseline_cost: C(S0)
        direct_cand_gain: V_direct(cand | S0)
        direct_evict_losses: array[K] of V_direct(e_i | S0)
        full_costs: array[K] of exact C((S0  {e_i}) U {cand})
    """
    buf_len = ring_docs.shape[0]
    k = cache_keys.shape[0]

    # Materialize compact chronological arrays once per decision
    win_docs = np.empty(size, dtype=np.int32)
    win_slots = np.full(size, -1, dtype=np.int32)
    win_P = np.empty(size, dtype=np.float64)
    win_R = np.empty(size, dtype=np.float64)

    idx = start_idx
    for t in range(size):
        wk = ring_keys[idx]
        win_docs[t] = ring_docs[idx]
        win_P[t] = ring_P[idx]
        win_R[t] = ring_R[idx]
        idx += 1
        if idx == buf_len:
            idx = 0

        if wk == cand_key:
            win_slots[t] = k
        else:
            for j in range(k):
                if cache_keys[j] == wk:
                    win_slots[t] = j
                    break

    # Baseline S0 + direct values
    baseline_cost = 0.0
    direct_cand_gain = 0.0
    direct_evict_losses = np.zeros(k, dtype=np.float64)
    lru = np.empty(prefix_cap if prefix_cap > 0 else 1, dtype=np.int32)
    lru_len = 0

    for t in range(size):
        s = win_slots[t]
        doc = win_docs[t]
        found = -1
        for i in range(lru_len):
            if lru[i] == doc:
                found = i
                break

        if 0 <= s < k:
            if found >= 0:
                direct_evict_losses[s] += win_R[t]
            else:
                direct_evict_losses[s] += win_P[t] + win_R[t]
            continue

        if found >= 0:
            step_cost = win_R[t]
            for j in range(found, 0, -1):
                lru[j] = lru[j - 1]
            lru[0] = doc
        else:
            step_cost = win_P[t] + win_R[t]
            if prefix_cap > 0:
                if lru_len < prefix_cap:
                    for j in range(lru_len, 0, -1):
                        lru[j] = lru[j - 1]
                    lru[0] = doc
                    lru_len += 1
                else:
                    for j in range(prefix_cap - 1, 0, -1):
                        lru[j] = lru[j - 1]
                    lru[0] = doc

        baseline_cost += step_cost
        if s == k:
            direct_cand_gain += step_cost

    # Candidate replays S_0..S_{k-1}
    full_costs = np.empty(k, dtype=np.float64)
    for evict_idx in range(k):
        c_cost = 0.0
        lru_len = 0
        for t in range(size):
            s = win_slots[t]
            if s >= 0 and s != evict_idx:
                continue
            doc = win_docs[t]
            if prefix_cap == 0:
                c_cost += win_P[t] + win_R[t]
                continue
            found = -1
            for i in range(lru_len):
                if lru[i] == doc:
                    found = i
                    break
            if found >= 0:
                for j in range(found, 0, -1):
                    lru[j] = lru[j - 1]
                lru[0] = doc
                c_cost += win_R[t]
            else:
                if lru_len < prefix_cap:
                    for j in range(lru_len, 0, -1):
                        lru[j] = lru[j - 1]
                    lru[0] = doc
                    lru_len += 1
                else:
                    for j in range(prefix_cap - 1, 0, -1):
                        lru[j] = lru[j - 1]
                    lru[0] = doc
                c_cost += win_P[t] + win_R[t]
        full_costs[evict_idx] = c_cost

    return baseline_cost, direct_cand_gain, direct_evict_losses, full_costs




@njit(cache=True)
def evaluate_sampled_ring_jit(
    ring_docs: np.ndarray,
    ring_keys: np.ndarray,
    ring_P: np.ndarray,
    ring_R: np.ndarray,
    start_idx: int,
    size: int,
    sorted_cache_keys: np.ndarray,
    cand_evict_slots: np.ndarray,
    cand_key: int,
    prefix_cap: int,
) -> tuple[float, np.ndarray]:
    """O(W log B + m*W) sampled counterfactual ring-buffer replay.

    Maps window requests to cache slots in O(W log B) via binary search over
    sorted_cache_keys, then replays ONLY the m = len(cand_evict_slots) candidate
    single-slot swaps instead of all B cache entries. Exact match with
    evaluate_full_ring_jit on every evaluated slot.
    """
    buf_len = ring_docs.shape[0]
    b = sorted_cache_keys.shape[0]
    m = cand_evict_slots.shape[0]

    win_docs = np.empty(size, dtype=np.int32)
    win_slots = np.full(size, -1, dtype=np.int32)
    win_P = np.empty(size, dtype=np.float64)
    win_R = np.empty(size, dtype=np.float64)

    idx = start_idx
    for t in range(size):
        wk = ring_keys[idx]
        win_docs[t] = ring_docs[idx]
        win_P[t] = ring_P[idx]
        win_R[t] = ring_R[idx]
        idx += 1
        if idx == buf_len:
            idx = 0

        if wk == cand_key:
            win_slots[t] = b
        else:
            lo = 0
            hi = b - 1
            while lo <= hi:
                mid = (lo + hi) >> 1
                mv = sorted_cache_keys[mid]
                if mv == wk:
                    win_slots[t] = mid
                    break
                elif mv < wk:
                    lo = mid + 1
                else:
                    hi = mid - 1

    # Baseline S0 cost
    baseline_cost = 0.0
    lru = np.empty(prefix_cap if prefix_cap > 0 else 1, dtype=np.int32)
    lru_len = 0

    for t in range(size):
        s = win_slots[t]
        if 0 <= s < b:
            continue
        doc = win_docs[t]
        if prefix_cap == 0:
            baseline_cost += win_P[t] + win_R[t]
            continue
        found = -1
        for i in range(lru_len):
            if lru[i] == doc:
                found = i
                break
        if found >= 0:
            for j in range(found, 0, -1):
                lru[j] = lru[j - 1]
            lru[0] = doc
            baseline_cost += win_R[t]
        else:
            if lru_len < prefix_cap:
                for j in range(lru_len, 0, -1):
                    lru[j] = lru[j - 1]
                lru[0] = doc
                lru_len += 1
            else:
                for j in range(prefix_cap - 1, 0, -1):
                    lru[j] = lru[j - 1]
                lru[0] = doc
            baseline_cost += win_P[t] + win_R[t]

    # Sampled candidate replays for only the m chosen slots
    sampled_costs = np.empty(m, dtype=np.float64)
    for ci in range(m):
        evict_idx = cand_evict_slots[ci]
        c_cost = 0.0
        lru_len = 0
        for t in range(size):
            s = win_slots[t]
            if s >= 0 and s != evict_idx:
                continue
            doc = win_docs[t]
            if prefix_cap == 0:
                c_cost += win_P[t] + win_R[t]
                continue
            found = -1
            for i in range(lru_len):
                if lru[i] == doc:
                    found = i
                    break
            if found >= 0:
                for j in range(found, 0, -1):
                    lru[j] = lru[j - 1]
                lru[0] = doc
                c_cost += win_R[t]
            else:
                if lru_len < prefix_cap:
                    for j in range(lru_len, 0, -1):
                        lru[j] = lru[j - 1]
                    lru[0] = doc
                    lru_len += 1
                else:
                    for j in range(prefix_cap - 1, 0, -1):
                        lru[j] = lru[j - 1]
                    lru[0] = doc
                c_cost += win_P[t] + win_R[t]
        sampled_costs[ci] = c_cost

    return baseline_cost, sampled_costs


@njit(cache=True)
def eval_cache_set_ring_jit(
    ring_docs: np.ndarray,
    ring_keys: np.ndarray,
    ring_P: np.ndarray,
    ring_R: np.ndarray,
    start_idx: int,
    size: int,
    candidate_keys: np.ndarray,
    prefix_cap: int,
) -> tuple[float, int, int]:
    """Evaluate exact (total_cost, llm_calls, prefix_misses) for an arbitrary semantic cache set over a ring buffer."""
    buf_len = ring_docs.shape[0]
    k = candidate_keys.shape[0]
    lru = np.empty(prefix_cap if prefix_cap > 0 else 1, dtype=np.int32)
    lru_len = 0
    total_cost = 0.0
    llm_calls = 0
    prefix_misses = 0

    idx = start_idx
    for _ in range(size):
        wk = ring_keys[idx]
        doc = ring_docs[idx]
        p_val = ring_P[idx]
        r_val = ring_R[idx]
        idx += 1
        if idx == buf_len:
            idx = 0

        is_hit = False
        for j in range(k):
            if candidate_keys[j] == wk:
                is_hit = True
                break
        if is_hit:
            continue

        llm_calls += 1
        if prefix_cap == 0:
            prefix_misses += 1
            total_cost += p_val + r_val
            continue

        found = -1
        for i in range(lru_len):
            if lru[i] == doc:
                found = i
                break
        if found >= 0:
            for j in range(found, 0, -1):
                lru[j] = lru[j - 1]
            lru[0] = doc
            total_cost += r_val
        else:
            prefix_misses += 1
            if lru_len < prefix_cap:
                for j in range(lru_len, 0, -1):
                    lru[j] = lru[j - 1]
                lru[0] = doc
                lru_len += 1
            else:
                for j in range(prefix_cap - 1, 0, -1):
                    lru[j] = lru[j - 1]
                lru[0] = doc
            total_cost += p_val + r_val

    return total_cost, llm_calls, prefix_misses


def evaluate_candidates_jit(
    win_docs: np.ndarray,
    win_keys: np.ndarray,
    win_P: np.ndarray,
    win_R: np.ndarray,
    cache_keys: np.ndarray,
    cand_key: int,
    prefix_cap: int,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Convenience wrapper for contiguous arrays."""
    return evaluate_full_ring_jit(
        win_docs, win_keys, win_P, win_R, 0, win_docs.shape[0], cache_keys, cand_key, prefix_cap
    )


def evaluate_candidates_python(
    win_docs: Sequence[int],
    win_keys: Sequence[int],
    win_P: Sequence[float],
    win_R: Sequence[float],
    cache_keys: Sequence[int],
    cand_key: int,
    prefix_cap: int,
) -> tuple[float, float, list[float], list[float]]:
    """Pure-Python reference implementation for verification and CPU overhead benchmarking."""
    k = len(cache_keys)
    key_to_slot = {ck: i for i, ck in enumerate(cache_keys)}
    win_slots = [k if wk == cand_key else key_to_slot.get(wk, -1) for wk in win_keys]

    baseline_cost = 0.0
    direct_cand_gain = 0.0
    direct_evict_losses = [0.0] * k
    lru = PrefixCacheLRU(prefix_cap)

    for t, (doc, s) in enumerate(zip(win_docs, win_slots)):
        if 0 <= s < k:
            in_pref = lru.contains(doc)
            direct_evict_losses[s] += win_R[t] if in_pref else (win_P[t] + win_R[t])
            continue
        hit = lru.access(doc)
        step_cost = win_R[t] if hit else (win_P[t] + win_R[t])
        baseline_cost += step_cost
        if s == k:
            direct_cand_gain += step_cost

    full_costs: list[float] = []
    for evict_idx in range(k):
        c_lru = PrefixCacheLRU(prefix_cap)
        c_cost = 0.0
        for t, (doc, s) in enumerate(zip(win_docs, win_slots)):
            if s >= 0 and s != evict_idx:
                continue
            hit = c_lru.access(doc)
            c_cost += win_R[t] if hit else (win_P[t] + win_R[t])
        full_costs.append(c_cost)

    return baseline_cost, direct_cand_gain, direct_evict_losses, full_costs


def simulate_fixed_semantic_cache(
    requests: Sequence[Request],
    cached_keys: set[int],
    prefix_cap: int,
    cost_model: CostModel | None = None,
) -> dict[str, float]:
    """Run a fixed (static) semantic cache configuration over a request stream."""
    cm = cost_model or CostModel()
    prefix_cache = PrefixCacheLRU(prefix_cap)
    sem_hits = 0
    llm_calls = 0
    prefix_hits = 0
    prefix_misses = 0
    total_cost = 0.0

    for req in requests:
        if req.key_id in cached_keys:
            sem_hits += 1
        else:
            llm_calls += 1
            if prefix_cache.access(req.document_id):
                prefix_hits += 1
                total_cost += cm.call_cost(True, req.prefix_cost, req.base_cost)
            else:
                prefix_misses += 1
                total_cost += cm.call_cost(False, req.prefix_cost, req.base_cost)

    n = len(requests)
    return {
        "total_requests": float(n),
        "semantic_hits": float(sem_hits),
        "semantic_hit_rate": (sem_hits / n) if n else 0.0,
        "llm_calls": float(llm_calls),
        "prefix_hits": float(prefix_hits),
        "prefix_misses": float(prefix_misses),
        "total_cost": total_cost,
    }
