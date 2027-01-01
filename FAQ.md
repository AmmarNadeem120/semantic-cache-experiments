# ShadowCache FAQ

Plain-English answers to common questions about how **ShadowCache** works, where it helps, and how it scales in production.

---

## 1. What is ShadowCache, and does it modify `vLLM` or model weights?

**No.** ShadowCache is an upstream semantic-cache controller that sits in front of an **unmodified** `vLLM` server (stock PagedAttention + Automatic Prefix Caching). It never touches model weights, quantization, or CUDA kernels.

Instead of evicting cached semantic answers purely by frequency (LFU), ShadowCache maintains a sliding window of recent requests and replays candidate evictions through a lightweight Numba JIT **shadow simulator** of `vLLM`'s downstream LRU KV prefix cache (`66.5 us` per decision; `O(W log B + kW)` with candidate sampling). It chooses swaps that minimize **total predicted GPU compute** rather than raw upstream hit rate.

---

## 2. How can a *lower* semantic hit rate reduce GPU time and electricity?

An upstream semantic cache acts as a **stream filter** for the GPU. Suppose a GPU's KV cache can hold 4 long documents in VRAM at once, and users are querying 8 documents:

- **Spreading slots evenly (hit-rate maximizing):** Caching 2 answers on every document lets residual misses from all 8 documents keep hitting the GPU, continuously evicting and re-prefilling KV blocks (thrashing).
- **Concentrating slots (ShadowCache):** Packing semantic slots onto fewer documents absorbs most recurring traffic for those documents, shrinking the active miss stream reaching the GPU so the remaining documents stay warm in VRAM.

Whenever reading a cold document (`P`, prefill cost) is much more expensive than generating an answer (`R`, decode cost), avoiding cold GPU prefills saves far more time and energy than a few extra warm LLM calls cost. On `Mistral-Small-24B` at `12.5k` tokens (`P/R = 11.0x`), ShadowCache cuts real NVML GPU energy by **16.9%** and wall-clock runtime by **17.6%** despite operating at an **18.3 pp lower semantic hit rate** than LFU.

---

## 3. Which workloads benefit most, and what about short chat or long reasoning?

ShadowCache delivers the largest gains when three conditions hold:

1. **Shared long documents:** Multiple users query a common library of long contexts (enterprise RAG, legal/medical/HR manuals, shared codebases, scientific papers, shared agent system prompts).
2. **Prefill dominates decode (`P/R >= 2.5`):** Input contexts are long relative to output length (e.g., `6k--16k+` input tokens and moderate answer lengths).
3. **Active documents exceed GPU KV capacity (`D > C_p`):** More documents are actively queried than fit in GPU VRAM simultaneously.

**What about short-prompt chat ("What is the capital of France?") or long chain-of-thought reasoning?**
When prompts are short or outputs are thousands of thinking tokens long, decode dominates prefill (`P/R <= 1`). Trading semantic hits for prefix reuse cannot save energy there. ShadowCache's **damped end-to-end physics calibrator** continuously measures `(P, R)` from warm vs. cold request latencies; when it detects `P/R < 1`, it automatically stops sacrificing semantic hits and falls back cleanly to standard hit-rate preservation (cutting energy by **21.4%** vs. uncalibrated replay on `1.2k`-token prompts and finishing slightly ahead of LFU).

---

## 4. Does ShadowCache degrade model accuracy or cause false cache hits?

- **Zero degradation on every LLM call:** Every query that misses the semantic cache runs on unmodified `vLLM` and produces the exact same output as an uncached server.
- **Controlled semantic reuse:** Queries are strictly document-scoped and matched at cosine similarity `tau = 0.90`. On `allenai/qasper` and across `tau in [0.90, 0.94]` under distinct adversarial near-misses, we measured **0.00% false cache hits** and identical token F1 (`0.67` on `Mistral-Small-24B` 12.5k, `0.69` on 6.7k, `0.49` on `Qwen3-8B`).
- **Orthogonal to verification:** Because ShadowCache only decides *which* verified entries to retain, it can be paired directly with adaptive per-prompt verifiers such as `vCache` (ICLR 2026).

---

## 5. How do the `Direct-Only` and `Unregularized` ablations differ from `ShadowCache`?

They are stripped-down versions of ShadowCache used in the paper to isolate each design component:

- **Direct-Only:** Uses the same sliding window and live `(P, R)` cost model, but only counts compute saved on the swapped question itself (`V_indirect = 0`), ignoring downstream KV ripple effects on other requests.
- **Unregularized:** Adds full downstream LRU prefix-ripple simulation (`V_direct + V_indirect`), but swaps on any tiny positive gain without noise guards.
- **ShadowCache (Full):** Adds the recurring-query gate, per-slot variance-scaled hysteresis (`gamma * mean(P) * sqrt(W / (32 * B))`), and `O(W log B + kW)` splinter-aware candidate sampling.

---

## 6. How does ShadowCache scale to massive models (100B--1T) and 50k--1M users?

**Large models (including sparse MoE):**
Larger models generally tilt hardware physics *further* in ShadowCache's favor: cold prefill cost `P` grows with active parameters and prompt length, while larger model weights consume more GPU HBM and leave tighter VRAM headroom (`C_p`) for the KV prefix cache. Within any single tensor-parallel `vLLM` instance (e.g., 8x H200/Blackwell), `vLLM` exposes one unified KV prefix cache so ShadowCache applies directly without modification.

**Production traffic (50k--1M users):**
The eviction math already scales cleanly via `O(W log B + kW)` sampled replay (`k = 16`) and periodic/background execution (`T >= 5`). To deploy at multi-replica cluster scale, three standard systems components are paired with ShadowCache:

1. **ANN vector index:** Swap the prototype's in-memory NumPy cosine scan for FAISS/HNSW, Qdrant, or Redis Vector Search to keep lookup at `1--2 ms` for millions of cached answers.
2. **Prefix-aware sharding across replicas:** Route shared documents to dedicated `vLLM` replica pools (as in `Preble` or `Mooncake`), running one lightweight ShadowCache controller per replica pool against that pool's exact KV capacity `C_p`.
3. **Operational plumbing:** Add document-version TTL/invalidation on edits, tenant scoping, and async background replay threads so zero eviction overhead sits on the serving critical path.

*(Note: If users only ask private one-off questions over completely unshared uploads, neither semantic caching nor cross-user KV prefix caching has reuse to exploit; ShadowCache targets shared-document serving.)*

---

## 7. What is implemented in this repository today vs. production packaging?

- **Implemented and GPU-validated today:** Compiled Numba exhaustive and `O(W log B + kW)` sampled ring-buffer kernels (`src/models.py`), all 12 policies including `ShadowCache` and adaptive `Document-LFU` (`src/policies.py`), damped physics calibrator, live `vLLM` offline and concurrent `vllm serve` HTTP + Prometheus `/metrics` runners (`src/exp3_qasper.py`, `src/exp3_concurrent_vllm.py`), real public `BurstGPT` v2.0 trace benchmark (`src/exp4_production_trace.py`), and 23 automated verification tests (`tests/test_verification.py`).
- **Not yet packaged:** A standalone drop-in OpenAI-compatible HTTP reverse proxy (`shadowcache serve --upstream http://vllm:8000`) backed by an external vector store and document-edit invalidation.
