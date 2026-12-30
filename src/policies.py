"""Online semantic cache eviction policies and chronological workload replay engine."""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
import time
from typing import Sequence

import numpy as np

from .models import (
    CostModel,
    PrefixCacheLRU,
    Request,
    eval_cache_set_ring_jit,
    evaluate_candidates_python,
    evaluate_direct_ring_jit,
    evaluate_full_ring_jit,
    evaluate_sampled_ring_jit,
)


class RollingWindow:
    """Fixed-size ring buffer of recent requests for fast numpy/Numba counterfactual replay."""

    def __init__(self, max_len: int = 512) -> None:
        self.max_len = max_len
        self._docs = np.empty(max_len, dtype=np.int32)
        self._keys = np.empty(max_len, dtype=np.int32)
        self._P = np.empty(max_len, dtype=np.float64)
        self._R = np.empty(max_len, dtype=np.float64)
        self._write_idx = 0
        self._size = 0
        self.key_counts: Counter[int] = Counter()
        self.key_to_doc: dict[int, int] = {}
        self.doc_recurring_counts: Counter[int] = Counter()

    def append(self, req: Request) -> None:
        if self._size == self.max_len:
            old_key = int(self._keys[self._write_idx])
            old_doc = int(self._docs[self._write_idx])
            prev_old = self.key_counts[old_key]
            new_old = prev_old - 1
            if new_old <= 0:
                del self.key_counts[old_key]
                self.key_to_doc.pop(old_key, None)
            else:
                self.key_counts[old_key] = new_old
            # Strictly online recurring count: keys observed >= 2 times in window
            if prev_old >= 3:
                self.doc_recurring_counts[old_doc] -= 1
            elif prev_old == 2:
                self.doc_recurring_counts[old_doc] -= 2
            if self.doc_recurring_counts.get(old_doc, 0) <= 0:
                self.doc_recurring_counts.pop(old_doc, None)
        else:
            self._size += 1

        self._docs[self._write_idx] = req.document_id
        self._keys[self._write_idx] = req.key_id
        self._P[self._write_idx] = req.prefix_cost
        self._R[self._write_idx] = req.base_cost
        prev_new = self.key_counts.get(req.key_id, 0)
        new_cnt = prev_new + 1
        self.key_counts[req.key_id] = new_cnt
        self.key_to_doc[req.key_id] = req.document_id
        if new_cnt == 2:
            self.doc_recurring_counts[req.document_id] += 2
        elif new_cnt > 2:
            self.doc_recurring_counts[req.document_id] += 1

        self._write_idx = (self._write_idx + 1) % self.max_len

    def chronological_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return contiguous arrays ordered oldest -> newest."""
        if self._size < self.max_len:
            n = self._size
            return self._docs[:n], self._keys[:n], self._P[:n], self._R[:n]
        idx = self._write_idx
        if idx == 0:
            return self._docs, self._keys, self._P, self._R
        docs = np.concatenate((self._docs[idx:], self._docs[:idx]))
        keys = np.concatenate((self._keys[idx:], self._keys[:idx]))
        ps = np.concatenate((self._P[idx:], self._P[:idx]))
        rs = np.concatenate((self._R[idx:], self._R[:idx]))
        return docs, keys, ps, rs

    def ring_view(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        start_idx = self._write_idx if self._size == self.max_len else 0
        return self._docs, self._keys, self._P, self._R, start_idx, self._size

    def __len__(self) -> int:
        return self._size


class BaseSemanticPolicy:
    """Base interface for online semantic cache admission and eviction."""

    name: str = "base"

    def __init__(
        self,
        semantic_cap: int,
        prefix_cap: int,
        window_size: int = 512,
        seed: int = 0,
    ) -> None:
        self.semantic_cap = semantic_cap
        self.prefix_cap = prefix_cap
        self.window_size = window_size
        self.rng = np.random.default_rng(seed)
        self.cache: OrderedDict[int, int] = OrderedDict()  # key_id -> document_id
        self.window = RollingWindow(window_size)
        self.decisions_made: int = 0
        self.swaps_made: int = 0
        self.optimizer_time_sec: float = 0.0

    def is_hit(self, key_id: int) -> bool:
        return key_id in self.cache

    def on_hit(self, req: Request) -> None:
        self.window.append(req)
        if req.key_id in self.cache:
            self.cache.move_to_end(req.key_id)

    def on_miss(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> None:
        self.window.append(req)
        if self.semantic_cap <= 0:
            return
        if req.key_id in self.cache:
            self.cache.move_to_end(req.key_id)
            return
        if len(self.cache) < self.semantic_cap:
            self.cache[req.key_id] = req.document_id
            return
        t0 = time.perf_counter()
        self.decisions_made += 1
        swapped = self._decide_full_cache(req, prefix_hit, prefix_cache)
        self.optimizer_time_sec += time.perf_counter() - t0
        if swapped:
            self.swaps_made += 1

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        raise NotImplementedError

    def doc_distribution(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for doc in self.cache.values():
            counts[doc] = counts.get(doc, 0) + 1
        return counts


class PrefixOnlyPolicy(BaseSemanticPolicy):
    name = "prefix_only"

    def __init__(self, semantic_cap: int, prefix_cap: int, window_size: int = 512, seed: int = 0) -> None:
        super().__init__(0, prefix_cap, window_size, seed)

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        return False


class LRUPolicy(BaseSemanticPolicy):
    name = "lru"

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        self.cache.popitem(last=False)
        self.cache[req.key_id] = req.document_id
        return True


class RandomPolicy(BaseSemanticPolicy):
    name = "random"

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        keys = list(self.cache.keys())
        victim = keys[int(self.rng.integers(0, len(keys)))]
        del self.cache[victim]
        self.cache[req.key_id] = req.document_id
        return True


class LFUPolicy(BaseSemanticPolicy):
    """Windowed LFU with frequency-gated admission (strong online LFU baseline)."""

    name = "lfu"

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        counts = self.window.key_counts
        cand_freq = counts.get(req.key_id, 0)
        # Find least-frequently-used entry in cache (OrderedDict order breaks ties by LRU)
        min_key = None
        min_freq = 10**9
        for k in self.cache:
            f = counts.get(k, 0)
            if f < min_freq:
                min_freq = f
                min_key = k
        if min_key is not None and cand_freq > min_freq:
            del self.cache[min_key]
            self.cache[req.key_id] = req.document_id
            return True
        return False


class CostAwarePolicy(BaseSemanticPolicy):
    """Prioritize frequently requested, expensive answers (frequency x full inference cost)."""

    name = "cost_aware"

    def __init__(self, semantic_cap: int, prefix_cap: int, window_size: int = 512, seed: int = 0) -> None:
        super().__init__(semantic_cap, prefix_cap, window_size, seed)
        self._key_unit_cost: dict[int, float] = {}

    def on_hit(self, req: Request) -> None:
        self._key_unit_cost[req.key_id] = req.prefix_cost + req.base_cost
        super().on_hit(req)

    def on_miss(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> None:
        self._key_unit_cost[req.key_id] = req.prefix_cost + req.base_cost
        super().on_miss(req, prefix_hit, prefix_cache)

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        counts = self.window.key_counts
        cand_score = counts.get(req.key_id, 0) * (req.prefix_cost + req.base_cost)
        min_key = None
        min_score = float("inf")
        for k in self.cache:
            sc = counts.get(k, 0) * self._key_unit_cost.get(k, req.prefix_cost + req.base_cost)
            if sc < min_score:
                min_score = sc
                min_key = k
        if min_key is not None and cand_score > min_score + 1e-9:
            del self.cache[min_key]
            self.cache[req.key_id] = req.document_id
            return True
        return False


class PrefixAwareBaselinePolicy(BaseSemanticPolicy):
    """Discount answers whose document prefixes are already hot in the prefix cache."""

    name = "prefix_aware_baseline"

    def __init__(self, semantic_cap: int, prefix_cap: int, window_size: int = 512, seed: int = 0) -> None:
        super().__init__(semantic_cap, prefix_cap, window_size, seed)
        self._doc_miss_ema: dict[int, float] = {}
        self._alpha = 0.05
        self._key_costs: dict[int, tuple[float, float]] = {}

    def on_hit(self, req: Request) -> None:
        self._key_costs[req.key_id] = (req.prefix_cost, req.base_cost)
        super().on_hit(req)

    def on_miss(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> None:
        self._key_costs[req.key_id] = (req.prefix_cost, req.base_cost)
        prev = self._doc_miss_ema.get(req.document_id, 0.5)
        miss_obs = 0.0 if prefix_hit else 1.0
        self._doc_miss_ema[req.document_id] = (1.0 - self._alpha) * prev + self._alpha * miss_obs
        super().on_miss(req, prefix_hit, prefix_cache)

    def _score(self, key_id: int, doc_id: int, is_resident: bool) -> float:
        freq = self.window.key_counts.get(key_id, 0)
        p_cost, r_cost = self._key_costs.get(key_id, (4.0, 1.0))
        p_miss = self._doc_miss_ema.get(doc_id, 0.5)
        residency_factor = 0.5 if is_resident else 1.0
        expected_cost = r_cost + (p_miss * residency_factor) * p_cost
        return freq * expected_cost

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        cand_score = self._score(req.key_id, req.document_id, prefix_hit)
        min_key = None
        min_score = float("inf")
        for k, d in self.cache.items():
            sc = self._score(k, d, prefix_cache.contains(d))
            if sc < min_score:
                min_score = sc
                min_key = k
        if min_key is not None and cand_score > min_score + 1e-9:
            del self.cache[min_key]
            self.cache[req.key_id] = req.document_id
            return True
        return False


class StaticConcentrationPolicy(BaseSemanticPolicy):
    """Concentrate semantic cache slots onto the top recurring documents.

    Packs full documents (all recurring questions of a document together) ranked by
    windowed recurring document volume, with deterministic doc-id tie-breaking so
    it stably concentrates even under uniform traffic.
    """

    name = "static_concentration"

    def __init__(
        self,
        semantic_cap: int,
        prefix_cap: int,
        window_size: int = 512,
        seed: int = 0,
        questions_per_doc: int = 4,
    ) -> None:
        super().__init__(semantic_cap, prefix_cap, window_size, seed)
        self.questions_per_doc = questions_per_doc
        self.target_doc_count = max(1, (semantic_cap + questions_per_doc - 1) // questions_per_doc)

    def _target_docs(self) -> set[int]:
        doc_counts = self.window.doc_recurring_counts
        # Quantize slightly or add small doc-id tie-breaker so uniform traffic locks onto a stable set
        ranked = sorted(
            doc_counts.keys(),
            key=lambda d: (doc_counts[d] // 4, -d),
            reverse=True,
        )
        return set(ranked[: self.target_doc_count])

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        counts = self.window.key_counts
        cand_freq = counts.get(req.key_id, 0)
        if cand_freq <= 1 and not any(counts.get(k, 0) == 0 for k in self.cache):
            return False

        targets = self._target_docs()
        cand_in_target = req.document_id in targets

        # Score cached items: (in_target_doc, frequency)
        min_key = None
        min_tuple = (2, 10**9)
        for k, d in self.cache.items():
            t = (1 if d in targets else 0, counts.get(k, 0))
            if t < min_tuple:
                min_tuple = t
                min_key = k

        cand_tuple = (1 if cand_in_target else 0, cand_freq)
        if min_key is not None and cand_tuple > min_tuple:
            del self.cache[min_key]
            self.cache[req.key_id] = req.document_id
            return True
        return False


class DocumentLFUPolicy(BaseSemanticPolicy):
    """Adaptive online document-level concentration baseline (no fixed questions_per_doc).

    Dynamically concentrates semantic slots onto whichever documents currently have the
    highest recurring demand in the sliding window, breaking ties by key frequency.
    Adapts cleanly to popularity drift and heterogeneous per-document question counts,
    providing a strong non-counterfactual online rival to Version C.
    """

    name = "doc_lfu"

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        counts = self.window.key_counts
        doc_counts = self.window.doc_recurring_counts
        cand_freq = counts.get(req.key_id, 0)
        has_stale = any(counts.get(k, 0) == 0 for k in self.cache)
        if cand_freq <= 1 and not has_stale:
            return False

        cand_doc_score = doc_counts.get(req.document_id, 0)
        cand_tuple = (cand_doc_score, cand_freq)

        min_key = None
        min_tuple = (10**9, 10**9)
        for k, d in self.cache.items():
            kf = counts.get(k, 0)
            # Evict stale (zero-count) entries first before comparing active docs
            ds = -1 if kf == 0 else doc_counts.get(d, 0)
            t = (ds, kf)
            if t < min_tuple:
                min_tuple = t
                min_key = k

        if min_key is not None and cand_tuple > min_tuple:
            del self.cache[min_key]
            self.cache[req.key_id] = req.document_id
            return True
        return False


class CounterfactualDirectPolicy(BaseSemanticPolicy):
    """Version A (Ablation): Uses window + cost model + prefix cache simulation, DIRECT savings only.

    V_A(x) = V_direct(x | S): measures direct compute savings of admitting cand vs
    direct compute loss of evicting e_i while holding all other requests' prefix states fixed.
    """

    name = "counterfactual_direct"

    def __init__(
        self,
        semantic_cap: int,
        prefix_cap: int,
        window_size: int = 512,
        seed: int = 0,
        use_jit: bool = True,
        eval_interval: int = 1,
    ) -> None:
        super().__init__(semantic_cap, prefix_cap, window_size, seed)
        self.use_jit = use_jit
        self.eval_interval = max(1, eval_interval)
        self._miss_counter = 0

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        self._miss_counter += 1
        if self.eval_interval > 1 and (self._miss_counter % self.eval_interval != 0):
            return False
        cache_keys_list = list(self.cache.keys())
        if self.use_jit:
            r_docs, r_keys, r_ps, r_rs, start_idx, size = self.window.ring_view()
            cache_arr = np.asarray(cache_keys_list, dtype=np.int32)
            _, direct_cand, direct_evict = evaluate_direct_ring_jit(
                r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_arr, int(req.key_id), self.prefix_cap
            )
            min_idx = int(np.argmin(direct_evict))
            min_loss = float(direct_evict[min_idx])
        else:
            docs, keys, ps, rs = self.window.chronological_arrays()
            _, direct_cand, direct_evict_py, _ = evaluate_candidates_python(
                docs, keys, ps, rs, cache_keys_list, int(req.key_id), self.prefix_cap
            )
            min_idx = min(range(len(direct_evict_py)), key=lambda i: direct_evict_py[i])
            min_loss = float(direct_evict_py[min_idx])

        if direct_cand > min_loss + 1e-9:
            victim = cache_keys_list[min_idx]
            del self.cache[victim]
            self.cache[req.key_id] = req.document_id
            return True
        return False


class CounterfactualFullPolicy(BaseSemanticPolicy):
    r"""Version B (Proposed Architecture): Full counterfactual replay capturing V_direct + V_indirect.

    Evaluates S_0 (reject) and S_i = (S \ {e_i}) U {cand} by replaying the historical
    window through the simulated prefix cache and selecting the minimum total cost.
    """

    name = "counterfactual_full"

    def __init__(
        self,
        semantic_cap: int,
        prefix_cap: int,
        window_size: int = 512,
        seed: int = 0,
        use_jit: bool = True,
        min_gain_margin: float = 1e-9,
    ) -> None:
        super().__init__(semantic_cap, prefix_cap, window_size, seed)
        self.use_jit = use_jit
        self.min_gain_margin = min_gain_margin

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        cache_keys_list = list(self.cache.keys())
        if self.use_jit:
            r_docs, r_keys, r_ps, r_rs, start_idx, size = self.window.ring_view()
            cache_arr = np.asarray(cache_keys_list, dtype=np.int32)
            baseline_cost, _, _, full_costs = evaluate_full_ring_jit(
                r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_arr, int(req.key_id), self.prefix_cap
            )
            best_idx = int(np.argmin(full_costs))
            best_cost = float(full_costs[best_idx])
        else:
            docs, keys, ps, rs = self.window.chronological_arrays()
            baseline_cost, _, _, full_costs_py = evaluate_candidates_python(
                docs, keys, ps, rs, cache_keys_list, int(req.key_id), self.prefix_cap
            )
            best_idx = min(range(len(full_costs_py)), key=lambda i: full_costs_py[i])
            best_cost = float(full_costs_py[best_idx])

        if best_cost < baseline_cost - self.min_gain_margin:
            victim = cache_keys_list[best_idx]
            del self.cache[victim]
            self.cache[req.key_id] = req.document_id
            return True
        return False




class CoverCachePolicy(BaseSemanticPolicy):
    """CoverCache baseline: maximizes unique semantic demand coverage across documents/clusters.

    Assigns diminishing marginal utility to additional cached answers on the same document:
    marginal_value(k) = freq_win(k) / (1 + other_cached_answers_in_doc(k)).
    """

    name = "covercache"

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        counts = self.window.key_counts
        cand_freq = counts.get(req.key_id, 0)
        if cand_freq <= 1 and not any(counts.get(k, 0) == 0 for k in self.cache):
            return False

        doc_counts = self.doc_distribution()
        cand_doc_existing = doc_counts.get(req.document_id, 0)

        best_victim = None
        best_gain = 1e-9
        for k, d in self.cache.items():
            others_in_victim_doc = max(0, doc_counts.get(d, 1) - 1)
            victim_marginal = counts.get(k, 0) / (1.0 + others_in_victim_doc)
            # If replacing an entry on the same document, post-eviction count on req's doc is cand_doc_existing - 1
            cand_others = max(0, cand_doc_existing - 1) if d == req.document_id else cand_doc_existing
            cand_marginal = cand_freq / (1.0 + cand_others)
            gain = cand_marginal - victim_marginal
            if gain > best_gain:
                best_gain = gain
                best_victim = k

        if best_victim is not None:
            del self.cache[best_victim]
            self.cache[req.key_id] = req.document_id
            return True
        return False


class CoordinatedCounterfactualPolicy(BaseSemanticPolicy):
    """Version C (Proposed Complete Architecture): Coordinated Counterfactual Cache Optimizer.

    Extends raw single-slot counterfactual replay (Version B) with three strictly online,
    zero-resurrection mechanisms:
      1. Planned document-block migration: simulates multi-slot document transitions over
         frequently recurring window keys to escape two-basin non-convexity, then executes
         them strictly 1-by-1 on real cache misses (never resurrecting evicted answers).
      2. Window-mean variance-scaled hysteresis margin to suppress replay overfitting.
      3. Split-window recency consistency check to preserve fast adaptation under shifts.
    Also supports asynchronous/periodic optimization via eval_interval >= 1.
    """

    name = "counterfactual_coordinated"

    def __init__(
        self,
        semantic_cap: int,
        prefix_cap: int,
        window_size: int = 512,
        seed: int = 0,
        margin_p_mult: float = 1.0,
        enable_block_swaps: bool = False,
        require_recent_nonharm: bool = False,
        eval_interval: int = 1,
        sample_k: int | None = None,
    ) -> None:
        super().__init__(semantic_cap, prefix_cap, window_size, seed)
        self.margin_p_mult = margin_p_mult
        self.enable_block_swaps = enable_block_swaps
        self.require_recent_nonharm = require_recent_nonharm
        self.eval_interval = max(1, eval_interval)
        self.sample_k = None if (sample_k is None or sample_k <= 0) else int(sample_k)
        self._miss_counter = 0
        # Active planned migration: (target_doc_in, target_doc_out, expires_at_miss)
        # Strictly admits only the single currently-missed req.key_id on each real miss.
        self._migration_plan: tuple[int, int, int] | None = None

    def _decide_full_cache(self, req: Request, prefix_hit: bool, prefix_cache: PrefixCacheLRU) -> bool:
        self._miss_counter += 1
        win_counts = self.window.key_counts
        cand_freq = win_counts.get(req.key_id, 0)
        has_stale = any(win_counts.get(k, 0) == 0 for k in self.cache)

        # 0. Fast-path continuation of an active zero-resurrection document migration plan
        if self.enable_block_swaps and self._migration_plan is not None:
            plan_in, plan_out, exp_miss = self._migration_plan
            out_keys = [k for k, d in self.cache.items() if d == plan_out]
            if self._miss_counter > exp_miss or not out_keys:
                self._migration_plan = None
            elif req.document_id == plan_in and (cand_freq >= 2 or has_stale):
                # Admit ONLY the current miss (which paid a real LLM call), evicting coldest slot of plan_out
                victim = min(out_keys, key=lambda k: win_counts.get(k, 0))
                del self.cache[victim]
                self.cache[req.key_id] = req.document_id
                if len(out_keys) <= 1:
                    self._migration_plan = None
                return True

        if self.eval_interval > 1 and (self._miss_counter % self.eval_interval != 0):
            return False

        if cand_freq <= 1 and not has_stale:
            return False

        r_docs, r_keys, r_ps, r_rs, start_idx, size = self.window.ring_view()
        if size <= 0:
            return False
        cache_keys_list = list(self.cache.keys())
        cache_arr = np.asarray(cache_keys_list, dtype=np.int32)

        if self.sample_k is not None and len(cache_keys_list) > self.sample_k:
            # O(W log B + kW) sampled candidate eviction for large semantic caches (B >> 64):
            # Include coldest entry of splinter/fewest-slot documents first (for V_indirect
            # de-fragmentation), then fill remaining pool up to sample_k with coldest keys.
            sorted_keys = sorted(cache_keys_list)
            key_to_slot = {k: i for i, k in enumerate(sorted_keys)}
            by_doc_slots: dict[int, list[int]] = {}
            for k in sorted_keys:
                by_doc_slots.setdefault(self.cache[k], []).append(k)

            chosen_keys: list[int] = []
            chosen_set: set[int] = set()
            # 1) Coldest slot from smallest-footprint ("splinter") documents first
            doc_order = sorted(
                by_doc_slots.items(),
                key=lambda item: (len(item[1]), sum(win_counts.get(k, 0) for k in item[1]), item[0]),
            )
            half_budget = max(1, self.sample_k // 2)
            for _, d_keys in doc_order:
                if len(chosen_keys) >= half_budget:
                    break
                coldest_k = min(d_keys, key=lambda k: (win_counts.get(k, 0), k))
                chosen_keys.append(coldest_k)
                chosen_set.add(coldest_k)
            # 2) Fill remaining budget with globally coldest keys in the window
            if len(chosen_keys) < self.sample_k:
                rest = sorted(
                    (k for k in sorted_keys if k not in chosen_set),
                    key=lambda k: (win_counts.get(k, 0), k),
                )
                for k in rest[: self.sample_k - len(chosen_keys)]:
                    chosen_keys.append(k)
                    chosen_set.add(k)

            sorted_arr = np.asarray(sorted_keys, dtype=np.int32)
            cand_slots = np.asarray([key_to_slot[k] for k in chosen_keys], dtype=np.int32)
            baseline_cost, sampled_costs = evaluate_sampled_ring_jit(
                r_docs, r_keys, r_ps, r_rs, start_idx, size, sorted_arr, cand_slots, int(req.key_id), self.prefix_cap
            )
            best_pos = int(np.argmin(sampled_costs))
            best_cost = float(sampled_costs[best_pos])
            best_action: tuple[str, int, int | None, np.ndarray] | None = None
            if best_cost < baseline_cost:
                victim_k = chosen_keys[best_pos]
                single_arr = np.asarray(
                    [k for k in cache_keys_list if k != victim_k] + [int(req.key_id)],
                    dtype=np.int32,
                )
                best_action = ("single", victim_k, None, single_arr)
        else:
            baseline_cost, _, _, full_costs = evaluate_full_ring_jit(
                r_docs, r_keys, r_ps, r_rs, start_idx, size, cache_arr, int(req.key_id), self.prefix_cap
            )

            # 1. Best single-slot counterfactual swap (admits req.key_id, evicts best_single_victim)
            best_single_idx = int(np.argmin(full_costs))
            best_cost = float(full_costs[best_single_idx])
            best_action = None
            if best_cost < baseline_cost:
                victim_k = cache_keys_list[best_single_idx]
                single_arr = np.asarray(
                    [k for i, k in enumerate(cache_keys_list) if i != best_single_idx] + [int(req.key_id)],
                    dtype=np.int32,
                )
                best_action = ("single", victim_k, None, single_arr)

        # 2. Planned document-block migration evaluation (strictly over window-observed recurring keys)
        if self.enable_block_swaps and cand_freq >= 2:
            d_in = req.document_id
            in_win = [
                k
                for k, cnt in win_counts.items()
                if cnt >= 2 and self.window.key_to_doc.get(k) == d_in and k not in self.cache
            ]
            in_win.sort(key=lambda k: win_counts.get(k, 0), reverse=True)
            if req.key_id not in in_win:
                in_win.insert(0, req.key_id)

            if len(in_win) >= 2:
                by_doc: dict[int, list[int]] = {}
                for k, d in self.cache.items():
                    if d != d_in:
                        by_doc.setdefault(d, []).append(k)

                for d_out, out_keys in by_doc.items():
                    out_keys_sorted = sorted(out_keys, key=lambda k: win_counts.get(k, 0))
                    swap_n = min(len(in_win), len(out_keys_sorted))
                    if swap_n < 2:
                        continue
                    evict_set = set(out_keys_sorted[:swap_n])
                    admit_list = in_win[:swap_n]
                    target_keys = [k for k in cache_keys_list if k not in evict_set] + admit_list
                    target_arr = np.asarray(target_keys, dtype=np.int32)
                    blk_cost, _, _ = eval_cache_set_ring_jit(
                        r_docs, r_keys, r_ps, r_rs, start_idx, size, target_arr, self.prefix_cap
                    )
                    if blk_cost < best_cost:
                        best_cost = float(blk_cost)
                        # Execute only the first single-slot step now (evict coldest of d_out, admit ONLY req.key_id)
                        best_action = ("plan", out_keys_sorted[0], d_out, target_arr)

        # 3. Window-mean variance-scaled hysteresis margin (unbiased under heterogeneous P)
        mean_p = float(np.mean(r_ps[:size])) if size < r_ps.shape[0] else float(np.mean(r_ps))
        # Per-slot sample variance scales with W / B; reduces identically to sqrt(W / 512) at B = 16
        scale = float(np.sqrt(max(size, 1) / max(32.0 * max(self.semantic_cap, 1), 1.0)))
        threshold = self.margin_p_mult * mean_p * scale
        if best_action is None or (baseline_cost - best_cost) <= threshold:
            return False

        # 4. Split-window recency consistency guard
        kind, victim_k, plan_d_out, check_arr = best_action
        min_recent_size = min(256, max(64, self.window_size // 2))
        if self.require_recent_nonharm and size >= min_recent_size:
            half = size // 2
            buf_len = r_docs.shape[0]
            recent_start = (start_idx + (size - half)) % buf_len
            base_recent, _, _ = eval_cache_set_ring_jit(
                r_docs, r_keys, r_ps, r_rs, recent_start, half, cache_arr, self.prefix_cap
            )
            cand_recent, _, _ = eval_cache_set_ring_jit(
                r_docs, r_keys, r_ps, r_rs, recent_start, half, check_arr, self.prefix_cap
            )
            if cand_recent > base_recent:
                return False

        # Strict 1-for-1 admission: ONLY req.key_id enters cache, zero shadow resurrection
        del self.cache[victim_k]
        self.cache[req.key_id] = req.document_id
        if kind == "plan" and plan_d_out is not None:
            self._migration_plan = (req.document_id, plan_d_out, self._miss_counter + max(64, self.window_size // 2))
        return True

POLICY_REGISTRY: dict[str, type[BaseSemanticPolicy]] = {
    "prefix_only": PrefixOnlyPolicy,
    "lru": LRUPolicy,
    "lfu": LFUPolicy,
    "random": RandomPolicy,
    "cost_aware": CostAwarePolicy,
    "prefix_aware_baseline": PrefixAwareBaselinePolicy,
    "static_concentration": StaticConcentrationPolicy,
    "doc_lfu": DocumentLFUPolicy,
    "counterfactual_direct": CounterfactualDirectPolicy,
    "covercache": CoverCachePolicy,
    "counterfactual_full": CounterfactualFullPolicy,
    "counterfactual_coordinated": CoordinatedCounterfactualPolicy,
}


@dataclass
class SimulationResult:
    policy_name: str
    workload_name: str
    seed: int
    total_requests: int
    warmup_requests: int
    eval_requests: int
    semantic_hits: int
    llm_calls: int
    prefix_hits: int
    prefix_misses: int
    total_cost: float
    semantic_hit_rate: float
    prefix_hit_rate: float
    decisions_made: int
    swaps_made: int
    optimizer_time_ms: float
    us_per_decision: float
    mean_doc_concentration_hhi: float
    trace: list[dict[str, float]] = field(default_factory=list)


def compute_hhi(doc_counts: dict[int, int]) -> float:
    """Herfindahl-Hirschman Index of semantic cache entries across documents (higher = more concentrated)."""
    total = sum(doc_counts.values())
    if total == 0:
        return 0.0
    return sum((c / total) ** 2 for c in doc_counts.values())


def run_online_simulation(
    requests: Sequence[Request],
    policy: BaseSemanticPolicy,
    prefix_cap: int,
    warmup: int = 2000,
    cost_model: CostModel | None = None,
    record_trace_every: int = 0,
    workload_name: str = "",
    seed: int = 0,
) -> SimulationResult:
    """Execute chronological online replay of requests through semantic + prefix caches."""
    cm = cost_model or CostModel()
    prefix_cache = PrefixCacheLRU(prefix_cap)

    sem_hits = 0
    llm_calls = 0
    prefix_hits = 0
    prefix_misses = 0
    total_cost = 0.0
    hhi_samples: list[float] = []
    trace: list[dict[str, float]] = []

    win_cost = 0.0
    win_misses = 0
    win_sem_hits = 0
    win_count = 0

    for t, req in enumerate(requests):
        in_eval = t >= warmup
        if policy.is_hit(req.key_id):
            policy.on_hit(req)
            step_cost = 0.0
            if in_eval:
                sem_hits += 1
            if record_trace_every > 0:
                win_sem_hits += 1
        else:
            p_hit = prefix_cache.access(req.document_id)
            step_cost = cm.call_cost(p_hit, req.prefix_cost, req.base_cost)
            policy.on_miss(req, p_hit, prefix_cache)
            if in_eval:
                llm_calls += 1
                if p_hit:
                    prefix_hits += 1
                else:
                    prefix_misses += 1
                total_cost += step_cost
            if record_trace_every > 0 and not p_hit:
                win_misses += 1

        if in_eval and (t % 100 == 0):
            hhi_samples.append(compute_hhi(policy.doc_distribution()))

        if record_trace_every > 0:
            win_cost += step_cost
            win_count += 1
            if win_count == record_trace_every:
                doc_dist = policy.doc_distribution()
                trace.append(
                    {
                        "step": float(t + 1),
                        "avg_cost": win_cost / win_count,
                        "prefix_miss_rate": win_misses / win_count,
                        "semantic_hit_rate": win_sem_hits / win_count,
                        "hhi": compute_hhi(doc_dist),
                        "n_docs_cached": float(len(doc_dist)),
                    }
                )
                win_cost = 0.0
                win_misses = 0
                win_sem_hits = 0
                win_count = 0

    eval_n = max(1, len(requests) - warmup)
    opt_ms = policy.optimizer_time_sec * 1000.0
    us_per_dec = (
        (policy.optimizer_time_sec * 1e6) / policy.decisions_made
        if policy.decisions_made > 0
        else 0.0
    )

    return SimulationResult(
        policy_name=policy.name,
        workload_name=workload_name,
        seed=seed,
        total_requests=len(requests),
        warmup_requests=warmup,
        eval_requests=len(requests) - warmup,
        semantic_hits=sem_hits,
        llm_calls=llm_calls,
        prefix_hits=prefix_hits,
        prefix_misses=prefix_misses,
        total_cost=total_cost,
        semantic_hit_rate=sem_hits / eval_n,
        prefix_hit_rate=(prefix_hits / llm_calls) if llm_calls > 0 else 0.0,
        decisions_made=policy.decisions_made,
        swaps_made=policy.swaps_made,
        optimizer_time_ms=opt_ms,
        us_per_decision=us_per_dec,
        mean_doc_concentration_hhi=float(np.mean(hhi_samples)) if hhi_samples else 0.0,
        trace=trace,
    )
