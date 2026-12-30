"""Experiment 3: Real LLM inference validation (Qwen3 + Qasper + SentenceTransformers + NVML).

Hardened for Kaggle T4/P100 GPUs:
  - 3-tier allenai/qasper loader (HF datasets -> HF parquet -> official AllenAI S3 tarball).
  - Exact manual greedy decode loop with bounded LRU KV DynamicCache (compatible with transformers 4.x & 5.x,
    and directly logs separate prefill vs decode GPU timings to measure empirical P/R!).
  - Supports 'hf_kv', 'vllm', and 'mock' backends.
  - Per-seed CSV checkpointing so long multi-seed runs are resilient.
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
import json
import os
import sys
from pathlib import Path
import re
import string
import tarfile
import tempfile
import threading
import time
from typing import Any, Protocol
import urllib.request

import numpy as np
import pandas as pd

from .models import PrefixCacheLRU, Request
from .policies import BaseSemanticPolicy, CoordinatedCounterfactualPolicy, POLICY_REGISTRY


# ---------------------------------------------------------------------------
# 1. Text QA Accuracy Metrics (Standard Qasper / SQuAD Token F1)
# ---------------------------------------------------------------------------

def normalize_answer(text: str) -> str:
    text = re.sub(r"<think>.*?(?:</think>|$)", " ", text, flags=re.DOTALL)
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, ground_truths: list[str]) -> float:
    pred_toks = normalize_answer(prediction).split()
    if not ground_truths:
        return 0.0
    best = 0.0
    for gt in ground_truths:
        gt_toks = normalize_answer(gt).split()
        if not pred_toks and not gt_toks:
            best = max(best, 1.0)
            continue
        if not pred_toks or not gt_toks:
            continue
        common = Counter(pred_toks) & Counter(gt_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(pred_toks)
        rec = num_same / len(gt_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


# ---------------------------------------------------------------------------
# 2. Qasper Loader (3-Tier Resilient Loader + Controlled Paraphrases)
# ---------------------------------------------------------------------------

PARAPHRASE_TEMPLATES = [
    "{q}",
    "Based on this paper, {q_lower}",
    "From the research paper, {q_lower}",
    "According to the authors, {q_lower}",
]


class QasperQuery:
    __slots__ = (
        "request_id",
        "document_id",
        "paper_id",
        "paper_text",
        "question_id",
        "canonical_key_id",
        "question_text",
        "ground_truth_answers",
        "is_paraphrase",
        "is_unique",
        "prefix_tokens_est",
    )

    def __init__(
        self,
        request_id: int,
        document_id: int,
        paper_id: str,
        paper_text: str,
        question_id: int,
        canonical_key_id: int,
        question_text: str,
        ground_truth_answers: list[str],
        is_paraphrase: bool,
        is_unique: bool,
        prefix_tokens_est: int,
    ) -> None:
        self.request_id = request_id
        self.document_id = document_id
        self.paper_id = paper_id
        self.paper_text = paper_text
        self.question_id = question_id
        self.canonical_key_id = canonical_key_id
        self.question_text = question_text
        self.ground_truth_answers = ground_truth_answers
        self.is_paraphrase = is_paraphrase
        self.is_unique = is_unique
        self.prefix_tokens_est = prefix_tokens_est


def _parse_qasper_s3_json(data: dict[str, Any], max_docs: int, min_q: int, max_chars: int, prefer_longest: bool = False) -> list[dict[str, Any]]:
    papers = []
    for pid, row in data.items():
        chunks = [f"Title: {row.get('title', '')}", f"Abstract: {row.get('abstract', '')}"]
        for sec in row.get("full_text", []):
            sname = sec.get("section_name")
            if sname:
                chunks.append(f"\n## {sname}")
            for p in sec.get("paragraphs", []):
                if p:
                    chunks.append(p)
        paper_text = "\n".join(chunks)[:max_chars]

        valid_qas = []
        for qa in row.get("qas", []):
            q_text = (qa.get("question") or "").strip()
            gts: list[str] = []
            for ann in qa.get("answers", []):
                a = ann.get("answer", {})
                if a.get("unanswerable"):
                    continue
                ff = (a.get("free_form_answer") or "").strip()
                if ff:
                    gts.append(ff)
                elif a.get("extractive_spans"):
                    gts.append(" ".join(a["extractive_spans"]).strip())
                elif a.get("yes_no") is not None:
                    gts.append("Yes" if a["yes_no"] else "No")
            if q_text and gts:
                valid_qas.append({"question": q_text, "answers": gts})

        if len(valid_qas) >= min_q and len(paper_text) >= 4000:
            papers.append(
                {"paper_id": str(pid), "title": str(row.get("title", "")), "paper_text": paper_text, "qas": valid_qas}
            )
        if not prefer_longest and len(papers) >= max_docs:
            break
    if prefer_longest:
        papers.sort(key=lambda p: len(p["paper_text"]), reverse=True)
        papers = papers[:max_docs]
    return papers


def _parse_qasper_hf_rows(ds: Any, max_docs: int, min_q: int, max_chars: int) -> list[dict[str, Any]]:
    papers = []
    for row in ds:
        full_text = row.get("full_text", {})
        sec_names = full_text.get("section_name", [])
        paragraphs = full_text.get("paragraphs", [])
        chunks = [f"Title: {row.get('title', '')}", f"Abstract: {row.get('abstract', '')}"]
        for sname, plist in zip(sec_names, paragraphs):
            if sname:
                chunks.append(f"\n## {sname}")
            for p in plist:
                if p:
                    chunks.append(p)
        paper_text = "\n".join(chunks)[:max_chars]

        qas = row.get("qas", {})
        questions = qas.get("question", [])
        answers_list = qas.get("answers", [])
        valid_qas = []
        for q_text, ans_bundle in zip(questions, answers_list):
            gts: list[str] = []
            for a in ans_bundle.get("answer", []):
                if a.get("unanswerable"):
                    continue
                ff = (a.get("free_form_answer") or "").strip()
                if ff:
                    gts.append(ff)
                elif a.get("extractive_spans"):
                    gts.append(" ".join(a["extractive_spans"]).strip())
                elif a.get("yes_no") is not None:
                    gts.append("Yes" if a["yes_no"] else "No")
            if q_text and gts:
                valid_qas.append({"question": q_text.strip(), "answers": gts})

        if len(valid_qas) >= min_q and len(paper_text) >= 4000:
            papers.append(
                {
                    "paper_id": str(row.get("id", len(papers))),
                    "title": str(row.get("title", "")),
                    "paper_text": paper_text,
                    "qas": valid_qas,
                }
            )
        if len(papers) >= max_docs:
            break
    return papers


def extract_qasper_papers(
    max_docs: int = 8,
    min_questions_per_doc: int = 4,
    max_paper_chars: int = 12000,
    split: str = "validation",
    prefer_longest: bool = False,
) -> list[dict[str, Any]]:
    """Load real allenai/qasper papers via 3-tier resilient loader (HF -> Parquet -> AllenAI S3)."""
    errors: list[str] = []

    # Tier 1: Standard HuggingFace datasets (skip if prefer_longest so S3 scans all dev papers cleanly)
    if not prefer_longest:
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("allenai/qasper", split=split)
            papers = _parse_qasper_hf_rows(ds, max_docs, min_questions_per_doc, max_paper_chars)
            if len(papers) >= max_docs:
                print(f"[Qasper] Loaded {len(papers)} papers via HF datasets.", flush=True)
                return papers
        except Exception as exc:
            errors.append(f"HF default: {exc}")

    # Tier 2: Official AllenAI S3 tarball (zero dependency on HF dataset scripts)
    try:
        url = "https://qasper-dataset.s3-us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
        cache_dir = Path(tempfile.gettempdir()) / "qasper_v03"
        cache_dir.mkdir(parents=True, exist_ok=True)
        dev_json = cache_dir / "qasper-dev-v0.3.json"
        if not dev_json.exists():
            tgz_path = cache_dir / "qasper-train-dev-v0.3.tgz"
            print(f"[Qasper] Downloading official AllenAI tarball from {url}...", flush=True)
            urllib.request.urlretrieve(url, tgz_path)
            with tarfile.open(tgz_path, "r:gz") as tf:
                tf.extractall(cache_dir)
        data = json.loads(dev_json.read_text(encoding="utf-8"))
        papers = _parse_qasper_s3_json(data, max_docs, min_questions_per_doc, max_paper_chars, prefer_longest=prefer_longest)
        if len(papers) >= max_docs:
            print(f"[Qasper] Loaded {len(papers)} papers from official AllenAI S3 v0.3 dev split.", flush=True)
            return papers
    except Exception as exc:
        errors.append(f"AllenAI S3: {exc}")

    # Tier 3: HF auto-converted parquet branch
    try:
        from datasets import load_dataset  # type: ignore

        pq_url = "https://huggingface.co/datasets/allenai/qasper/resolve/refs%2Fconvert%2Fparquet/qasper/validation/0000.parquet"
        ds = load_dataset("parquet", data_files=pq_url, split="train")
        papers = _parse_qasper_hf_rows(ds, max_docs, min_questions_per_doc, max_paper_chars)
        if len(papers) >= max_docs:
            print(f"[Qasper] Loaded {len(papers)} papers via HF parquet mirror.", flush=True)
            return papers
    except Exception as exc:
        errors.append(f"HF parquet: {exc}")

    raise RuntimeError("Failed to load allenai/qasper via all 3 tiers: " + " | ".join(errors))



def extract_narrativeqa_documents(
    max_docs: int = 8,
    min_questions_per_doc: int = 4,
    max_paper_chars: int = 24000,
    split: str = "validation",
    prefer_longest: bool = True,
) -> list[dict[str, Any]]:
    """Load real NarrativeQA stories/scripts with >= min_questions_per_doc real human QA pairs per document."""
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("deepmind/narrativeqa", split=split)
    grouped: dict[str, dict[str, Any]] = {}
    for row in ds:
        doc = row.get("document", {}) or {}
        doc_id = str(doc.get("id", ""))
        if not doc_id:
            continue
        if doc_id not in grouped:
            # Prefer full document text when present and long enough; fall back to summary+text
            raw_text = (doc.get("text") or "").strip()
            summary_obj = doc.get("summary") or {}
            title = str(summary_obj.get("title") or doc_id)
            summary_txt = str(summary_obj.get("text") or "").strip()
            body = f"Title: {title}\nSummary: {summary_txt}\n\nStory:\n{raw_text}" if raw_text else f"Title: {title}\n{summary_txt}"
            body = body[:max_paper_chars]
            if len(body) < 4000:
                continue
            grouped[doc_id] = {"paper_id": doc_id, "title": title, "paper_text": body, "qas": [], "_seen_q": set()}
        q_txt = str((row.get("question") or {}).get("text") or "").strip()
        ans_list = [str(a.get("text") or "").strip() for a in (row.get("answers") or []) if (a.get("text") or "").strip()]
        if q_txt and ans_list and q_txt not in grouped[doc_id]["_seen_q"]:
            grouped[doc_id]["_seen_q"].add(q_txt)
            grouped[doc_id]["qas"].append({"question": q_txt, "answers": ans_list})
        # Stop scanning once we have plenty of rich candidate documents
        ready = [v for v in grouped.values() if len(v["qas"]) >= max(min_questions_per_doc, 8)]
        if len(ready) >= max_docs * 3:
            break

    docs = [
        {"paper_id": v["paper_id"], "title": v["title"], "paper_text": v["paper_text"], "qas": v["qas"]}
        for v in grouped.values()
        if len(v["qas"]) >= min_questions_per_doc
    ]
    if prefer_longest:
        docs.sort(key=lambda d: (len(d["paper_text"]), len(d["qas"])), reverse=True)
    docs = docs[:max_docs]
    if len(docs) < max_docs:
        raise RuntimeError(f"NarrativeQA returned only {len(docs)} valid documents (needed {max_docs}).")
    print(f"[NarrativeQA] Loaded {len(docs)} multi-QA documents (QAs/doc={[len(d['qas']) for d in docs]}).", flush=True)
    return docs

def make_synthetic_qasper_papers(n_docs: int = 8, q_per_doc: int = 5) -> list[dict[str, Any]]:
    topics = [
        "Transformer Prefix Quantization",
        "Sparse Attention Routing",
        "Low-Rank Adaptation Scaling",
        "Speculative Decoding Trees",
        "Retrieval-Augmented Verification",
        "Long-Context State Space Models",
        "Multimodal Vision Token Pruning",
        "Energy-Efficient Batch Scheduling",
    ]
    base_qs = [
        ("What is the paper's primary contribution?", "Proposes a coordinated method improving efficiency by 35%."),
        ("Which datasets were evaluated?", "Evaluated on Qasper, NarrativeQA, and LongBench."),
        ("What methodology did the authors use?", "Combines counterfactual simulation with dynamic memory scheduling."),
        ("What are the main limitations reported?", "Overhead increases when request histories are highly non-stationary."),
        ("How does latency scale with document length?", "P95 latency scales sub-linearly once prefixes fit in KV cache."),
    ]
    papers = []
    for d in range(n_docs):
        topic = topics[d % len(topics)]
        body = (f"Title: {topic} (Paper {d})\nAbstract: We study {topic}. " + f"Detailed analysis of {topic}. " * 180)
        qas = [{"question": f"Regarding {topic}, {q.lower()}", "answers": [a]} for q, a in base_qs[:q_per_doc]]
        papers.append({"paper_id": f"synth_{d}", "title": topic, "paper_text": body, "qas": qas})
    return papers


def build_qasper_request_stream(
    papers: list[dict[str, Any]],
    n_requests: int = 240,
    workload_mode: str = "predictable_sequences",
    questions_per_doc: int = 4,
    unique_prob: float = 0.20,
    seed: int = 42,
) -> list[QasperQuery]:
    rng = np.random.default_rng(seed)
    n_docs = len(papers)
    stream: list[QasperQuery] = []

    # Orthogonal one-off question bank (48 distinct scientific aspects, no repeated title boilerplate)
    # so distinct unique queries on the same document never collide artificially in embedding space.
    unique_templates = [
        "How many GPU hours were spent training the proposed architecture?",
        "What optimizer weight decay coefficient was chosen during fine-tuning?",
        "Did the authors release their source code under an open-source license?",
        "Which random seeds were used to average experimental runs?",
        "What batch size was selected for validation inference?",
        "How was out-of-vocabulary subword splitting handled in preprocessing?",
        "What inter-annotator agreement score (Cohen kappa or Krippendorff alpha) is reported?",
        "Which statistical significance test validated the main table gains?",
        "How many annotators participated in labeling the evaluation split?",
        "What dropout probability was applied to feed-forward layers?",
        "Does the paper include an ethics statement or broader impact section?",
        "What maximum sequence length cutoff was enforced during training?",
        "Which hardware accelerator model and memory capacity ran the benchmarks?",
        "How were tie-breaking cases resolved during human evaluation?",
        "What warmup ratio was applied to the learning rate schedule?",
        "Did the authors perform hyperparameter search via grid or Bayesian tuning?",
        "Which exact tokenizer vocabulary size is specified in the appendix?",
        "What gradient clipping norm threshold prevented training divergence?",
        "How many parameters are in the smallest ablated model variant?",
        "Were mixed-precision FP16 or BF16 weights used for evaluation?",
        "What data filtering heuristic removed noisy or duplicate samples?",
        "Which error category accounts for the largest share of failure cases?",
        "How long did dataset collection and annotation take in total?",
        "What licensing terms govern redistribution of the benchmark corpus?",
        "Did the authors measure inference peak RAM or disk footprint?",
        "Which baseline implementation codebase did the authors adapt?",
        "How sensitive are the conclusions to prompt wording variations?",
        "What confidence interval width is reported for the primary metric?",
        "Were zero-shot and few-shot prompting compared side by side?",
        "How many epochs elapsed before early stopping triggered?",
        "What domain transfer gap appears on out-of-distribution test sets?",
        "Did the authors evaluate multilingual or non-English inputs?",
        "Which punctuation or case-folding normalization is applied before scoring?",
        "What latency percentile (P50 or P99) is measured in the runtime breakdown?",
        "How does memory bandwidth scale when doubling the input context window?",
        "Were synthetic augmentations combined with human-written examples?",
        "What exact checkpoint date or software library version is cited?",
        "How many layers or attention heads were pruned in the efficiency study?",
        "Did the paper compare against a majority-class or rule-based heuristic?",
        "What compensation rate was paid to crowdworkers during annotation?",
        "How are long tables or mathematical equations linearized into text?",
        "Which qualitative case study in the appendix illustrates model hallucination?",
        "What regularization penalty controlled overfitting on small splits?",
        "Did the authors report carbon emissions or power consumption estimates?",
        "How many cross-validation folds were executed for small datasets?",
        "What exact F1 or BLEU library implementation computed the scores?",
        "Which future work direction do the authors prioritize in the conclusion?",
        "What preprocessing steps stripped citations, footnotes, or HTML markup?",
    ]
    doc_unique_cursor = [0] * n_docs

    def make_unique_q(doc_idx: int, t: int) -> tuple[str, list[str]]:
        u_idx = doc_unique_cursor[doc_idx]
        doc_unique_cursor[doc_idx] += 1
        extra_qas = papers[doc_idx]["qas"][questions_per_doc:]
        if u_idx < len(extra_qas):
            item = extra_qas[u_idx]
            return item["question"], item["answers"]
        tmpl_idx = (u_idx - len(extra_qas) + doc_idx * 7) % len(unique_templates)
        cycle_num = (u_idx - len(extra_qas)) // len(unique_templates)
        q_str = unique_templates[tmpl_idx]
        if cycle_num > 0:
            q_str = f"In section {cycle_num + 2} of the appendix, {q_str[0].lower()}{q_str[1:]}"
        return q_str, []

    doc_q_cursor = [0] * n_docs
    t = 0
    cycle_idx = 0
    while t < n_requests:
        if workload_mode == "predictable_sequences" and n_docs >= 8:
            if cycle_idx % 5 < 3:
                batch_docs = [0, 1, 2, 3, 4]
            elif cycle_idx % 5 == 3:
                batch_docs = [0, 1, 2, 5, 6]
            else:
                batch_docs = [0, 1, 2, 6, 7]
            cycle_idx += 1
        elif workload_mode == "changing_popularity":
            ranks = np.arange(1, n_docs + 1, dtype=np.float64)
            probs = 1.0 / np.power(ranks, 0.85)
            probs /= probs.sum()
            shift = (t // max(1, n_requests // 4)) * (n_docs // 2)
            doc_rank = int(rng.choice(n_docs, p=probs))
            batch_docs = [(doc_rank + shift) % n_docs]
        elif workload_mode == "shifting_zipf_bursty":
            # Production-inspired non-stationary Zipfian stream with interleaved active-set bursts:
            # Hot working set rotates across 4 epochs, with concurrent user sessions interleaving
            # slightly more hot documents than fit in prefix_cap (driving realistic KV pressure).
            ranks = np.arange(1, n_docs + 1, dtype=np.float64)
            probs = 1.0 / np.power(ranks, 0.90)
            probs /= probs.sum()
            epoch = t // max(1, n_requests // 4)
            shift = (epoch * max(1, n_docs // 3)) % n_docs
            # Interleaved micro-burst of 3 concurrent sessions drawn from the shifted Zipf distribution
            k_burst = min(3, n_docs)
            chosen = rng.choice(n_docs, size=k_burst, replace=False, p=probs)
            batch_docs = [int((int(d) + shift) % n_docs) for d in chosen]
        else:
            batch_docs = [int(rng.integers(0, n_docs))]

        for doc_idx in batch_docs:
            if t >= n_requests:
                break
            paper = papers[doc_idx]
            prefix_toks = max(512, len(paper["paper_text"]) // 4)
            if rng.random() < unique_prob:
                q_text, gts = make_unique_q(doc_idx, t)
                stream.append(
                    QasperQuery(t, doc_idx, paper["paper_id"], paper["paper_text"], -1, -(t + 1), q_text, gts, False, True, prefix_toks)
                )
            else:
                if workload_mode == "predictable_sequences":
                    qid = doc_q_cursor[doc_idx] % questions_per_doc
                    doc_q_cursor[doc_idx] += 1
                else:
                    qid = int(rng.integers(0, questions_per_doc))
                qa = paper["qas"][qid]
                tmpl_idx = int(rng.integers(0, len(PARAPHRASE_TEMPLATES)))
                orig_q = qa["question"]
                q_lower = orig_q[0].lower() + orig_q[1:] if len(orig_q) > 1 else orig_q.lower()
                q_text = PARAPHRASE_TEMPLATES[tmpl_idx].format(q=orig_q, q_lower=q_lower)
                stream.append(
                    QasperQuery(
                        t, doc_idx, paper["paper_id"], paper["paper_text"], qid, doc_idx * questions_per_doc + qid,
                        q_text, qa["answers"], tmpl_idx > 0, False, prefix_toks
                    )
                )
            t += 1

    return stream


# ---------------------------------------------------------------------------
# 3. GPU Energy & Power Telemetry (NVML)
# ---------------------------------------------------------------------------

class GPUEnergyMonitor:
    def __init__(self, device_index: int = 0, poll_interval_sec: float = 0.05) -> None:
        self.device_index = device_index
        self.poll_interval_sec = poll_interval_sec
        self.available = False
        self.energy_joules = 0.0
        self.peak_memory_mb = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle = None
        self._pynvml = None

    def start(self) -> None:
        self.energy_joules = 0.0
        self.peak_memory_mb = 0.0
        self._stop.clear()
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._pynvml = pynvml
            handle = None
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            if cvd:
                parts = [tok.strip() for tok in cvd.split(",") if tok.strip()]
                if 0 <= self.device_index < len(parts):
                    sel = parts[self.device_index]
                    if sel.isdigit():
                        handle = pynvml.nvmlDeviceGetHandleByIndex(int(sel))
                    else:
                        try:
                            handle = pynvml.nvmlDeviceGetHandleByUUID(sel)
                        except Exception:
                            handle = pynvml.nvmlDeviceGetHandleByUUID(sel.encode("utf-8"))
            if handle is None:
                handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._handle = handle
            self.available = True
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        except Exception as exc:
            print(f"[GPUEnergyMonitor] WARNING: NVML unavailable ({exc}); energy will be 0.0J", file=sys.stderr, flush=True)
            self.available = False

    def _poll_loop(self) -> None:
        assert self._pynvml is not None and self._handle is not None
        prev_t = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(self.poll_interval_sec)
            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            try:
                power_mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
                self.energy_joules += (power_mw / 1000.0) * dt
                mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                self.peak_memory_mb = max(self.peak_memory_mb, mem.used / (1024 * 1024))
            except Exception:
                pass

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
        return {
            "gpu_energy_joules": self.energy_joules,
            "gpu_peak_memory_mb": self.peak_memory_mb,
            "nvml_available": 1.0 if self.available else 0.0,
        }


# ---------------------------------------------------------------------------
# 4. Semantic Embedding Vector Cache (Document-Scoped Cosine Similarity)
# ---------------------------------------------------------------------------

class VectorSemanticStore:
    """Document-scoped semantic cache store with strict answer-capacity enforcement.

    Separates:
      - _active_answers: stored answers ONLY for keys currently admitted in policy.cache
        (physically deleted upon eviction so answer resurrection is impossible).
      - _centroids: lightweight (doc_id, query_vec) cluster metadata bounded to keys
        present in the active cache or rolling window (no answer text stored).
    """

    def __init__(
        self,
        similarity_threshold: float = 0.86,
        embedder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_mock: bool = False,
        shared_model: Any = None,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.use_mock = use_mock
        self._model = shared_model
        if not use_mock and self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(embedder_name, device="cpu")
        # _entries holds ONLY active cached answers: kid -> (doc_id, vec, answer_text, canonical_key_id)
        self._entries: dict[int, tuple[int, np.ndarray, str, int]] = {}
        # _centroids holds ONLY (doc_id, vec) for active + rolling-window cluster ID matching (zero answers)
        self._centroids: dict[int, tuple[int, np.ndarray]] = {}
        self._next_key_id = 1
        self._vec_cache: dict[str, np.ndarray] = {}
        self._encode_lock = threading.Lock()

    def reset_entries(self) -> None:
        self._entries.clear()
        self._centroids.clear()
        self._next_key_id = 1

    def prune_inactive(self, active_keys: set[int], window_keys: set[int] | None = None) -> None:
        """Physically delete evicted answers from _entries and expired centroids from _centroids."""
        for k in list(self._entries.keys()):
            if k not in active_keys:
                del self._entries[k]
        keep_centroids = active_keys if window_keys is None else (active_keys | window_keys)
        for k in list(self._centroids.keys()):
            if k not in keep_centroids:
                del self._centroids[k]

    def encode(self, text: str) -> np.ndarray:
        cached = self._vec_cache.get(text)
        if cached is not None:
            return cached
        with self._encode_lock:
            cached = self._vec_cache.get(text)
            if cached is not None:
                return cached
            if self.use_mock:
                vec = np.zeros(256, dtype=np.float32)
                cleaned = normalize_answer(text)
                for tok in cleaned.split():
                    if tok in {"based", "on", "this", "research", "paper", "from", "according", "to", "authors"}:
                        continue
                    if tok.startswith("check") or tok.isdigit() or tok == "audit":
                        vec[hash("uniq_" + tok) % 256] += 4.0
                    else:
                        vec[hash(tok) % 256] += 1.0
                norm = float(np.linalg.norm(vec))
                out = vec / norm if norm > 0 else vec
            else:
                assert self._model is not None
                emb = self._model.encode([text], normalize_embeddings=True)[0]
                out = np.asarray(emb, dtype=np.float32)
            self._vec_cache[text] = out
            return out

    def lookup(self, doc_id: int, query_vec: np.ndarray, active_keys: set[int]) -> tuple[int | None, str | None, int | None, float]:
        best_sim = -1.0
        best_key = None
        best_ans = None
        best_canon = None
        for k in active_keys:
            ent = self._entries.get(k)
            if ent is None or ent[0] != doc_id:
                continue
            sim = float(np.dot(query_vec, ent[1]))
            if sim > best_sim:
                best_sim = sim
                best_key = k
                best_ans = ent[2]
                best_canon = ent[3]
        if best_key is not None and best_sim >= self.similarity_threshold:
            return best_key, best_ans, best_canon, best_sim
        return None, None, None, best_sim

    def register(self, doc_id: int, query_vec: np.ndarray, answer_text: str, canonical_key_id: int) -> int:
        # Use argmax similarity across active + rolling-window centroids (never first-match)
        best_sim = -1.0
        best_k: int | None = None
        for k, (c_doc, c_vec) in self._centroids.items():
            if c_doc != doc_id:
                continue
            sim = float(np.dot(query_vec, c_vec))
            if sim >= self.similarity_threshold and sim > best_sim:
                best_sim = sim
                best_k = k
        if best_k is not None:
            kid = best_k
        else:
            kid = self._next_key_id
            self._next_key_id += 1
            self._centroids[kid] = (doc_id, query_vec)
        # Store freshly generated LLM answer transiently; caller must prune_inactive() after policy.on_miss
        self._entries[kid] = (doc_id, query_vec, answer_text, canonical_key_id)
        return kid

# ---------------------------------------------------------------------------
# 5. LLM Inference Backends (Exact Greedy Manual KV Loop / vLLM / Mock)
# ---------------------------------------------------------------------------

class InferenceOutput:
    __slots__ = (
        "answer_text",
        "latency_sec",
        "prefill_sec",
        "decode_sec",
        "uncached_input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "prefix_hit",
        "simulated_energy_j",
    )

    def __init__(
        self,
        answer_text: str,
        latency_sec: float,
        prefill_sec: float,
        decode_sec: float,
        uncached_input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
        prefix_hit: bool,
        simulated_energy_j: float = 0.0,
    ) -> None:
        self.answer_text = answer_text
        self.latency_sec = latency_sec
        self.prefill_sec = prefill_sec
        self.decode_sec = decode_sec
        self.uncached_input_tokens = uncached_input_tokens
        self.cached_input_tokens = cached_input_tokens
        self.output_tokens = output_tokens
        self.prefix_hit = prefix_hit
        self.simulated_energy_j = simulated_energy_j


class InferenceBackend(Protocol):
    def generate(self, query: QasperQuery, enable_prefix_cache: bool) -> InferenceOutput: ...
    def reset_prefix_cache(self) -> None: ...


class MockInferenceBackend:
    def __init__(self, prefix_cap: int = 4) -> None:
        self.prefix_cache = PrefixCacheLRU(prefix_cap)

    def reset_prefix_cache(self) -> None:
        self.prefix_cache.reset()

    def generate(self, query: QasperQuery, enable_prefix_cache: bool) -> InferenceOutput:
        p_hit = self.prefix_cache.access(query.document_id) if enable_prefix_cache else False
        suffix_toks = max(24, len(query.question_text) // 4)
        out_toks = 48
        if p_hit:
            uncached_in, cached_in = suffix_toks, query.prefix_tokens_est
            pref_s, dec_s = 0.03, 0.0004 * out_toks
            energy_j = 8.0 + 0.05 * out_toks
        else:
            uncached_in, cached_in = query.prefix_tokens_est + suffix_toks, 0
            pref_s, dec_s = 0.03 + 0.00012 * query.prefix_tokens_est, 0.0004 * out_toks
            energy_j = 8.0 + 0.015 * query.prefix_tokens_est + 0.05 * out_toks
        ans = query.ground_truth_answers[0] if query.ground_truth_answers else "Unknown."
        return InferenceOutput(ans, pref_s + dec_s, pref_s, dec_s, uncached_in, cached_in, out_toks, p_hit, energy_j)


class HuggingFaceKVBackend:
    """Real GPU inference with explicit bounded LRU document KV DynamicCache and manual greedy decode.

    Using an explicit prefill + greedy decode loop guarantees compatibility across all transformers 4.x/5.x
    versions AND separates cold-prefix prefill time from suffix+decode time for empirical P/R calibration.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-1.7B",
        prefix_cap: int = 4,
        max_new_tokens: int = 32,
        device_index: int = 0,
    ) -> None:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self.torch = torch
        self.prefix_cap = prefix_cap
        self.max_new_tokens = max_new_tokens
        self.device_index = device_index
        self.device = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()
        self._stop_ids: set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            self._stop_ids.add(int(self.tokenizer.eos_token_id))
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            self._stop_ids.add(im_end)
        self._kv_lru: OrderedDict[int, tuple[tuple[tuple[Any, Any], ...], int]] = OrderedDict()

    def reset_prefix_cache(self) -> None:
        self._kv_lru.clear()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    @staticmethod
    def _extract_kv_pairs(past_kv: Any) -> tuple[tuple[Any, Any], ...]:
        if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
            return tuple((k.detach().clone(), v.detach().clone()) for k, v in zip(past_kv.key_cache, past_kv.value_cache))
        if hasattr(past_kv, "layers"):
            return tuple((layer.keys.detach().clone(), layer.values.detach().clone()) for layer in past_kv.layers)
        return tuple((k.detach().clone(), v.detach().clone()) for k, v in past_kv)

    @staticmethod
    def _build_dynamic_cache(stored_pairs: tuple[tuple[Any, Any], ...]) -> Any:
        from transformers.cache_utils import DynamicCache  # type: ignore

        dc = DynamicCache()
        for layer_idx, (k, v) in enumerate(stored_pairs):
            dc.update(k.clone(), v.clone(), layer_idx)
        return dc

    def generate(self, query: QasperQuery, enable_prefix_cache: bool) -> InferenceOutput:
        torch = self.torch
        # Official Qwen3 ChatML non-thinking template: invariant paper prefix enables 100% KV reuse,
        # while empty <think></think> disables chain-of-thought so the model emits the direct answer.
        prefix_prompt = (
            "<|im_start|>system\nYou are a concise scientific QA assistant. "
            "Answer directly in one short phrase or sentence using only the paper.<|im_end|>\n"
            f"<|im_start|>user\nPaper:\n{query.paper_text}\n\n"
        )
        suffix_prompt = f"Question: {query.question_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        device = self.device

        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        t_start = time.perf_counter()

        with torch.no_grad():
            if enable_prefix_cache and self.prefix_cap > 0 and query.document_id in self._kv_lru:
                self._kv_lru.move_to_end(query.document_id)
                stored_pairs, prefix_len = self._kv_lru[query.document_id]
                past_kv = self._build_dynamic_cache(stored_pairs)
                p_hit = True
                cached_in = prefix_len
                suf_ids = self.tokenizer(suffix_prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                uncached_in = int(suf_ids.shape[1])
                out = self.model(input_ids=suf_ids, past_key_values=past_kv, use_cache=True)
            else:
                p_hit = False
                cached_in = 0
                pref_ids = self.tokenizer(prefix_prompt, return_tensors="pt").input_ids.to(device)
                prefix_len = int(pref_ids.shape[1])
                suf_ids = self.tokenizer(suffix_prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                uncached_in = prefix_len + int(suf_ids.shape[1])

                # Skip lm_head on long prefix prefill (we only need past_key_values, saving ~5 GiB peak VRAM)
                backbone = getattr(self.model, "model", None)
                if backbone is not None:
                    pref_out = backbone(input_ids=pref_ids, use_cache=True)
                else:
                    pref_out = self.model(input_ids=pref_ids, use_cache=True, logits_to_keep=1)
                past_kv = pref_out.past_key_values
                if enable_prefix_cache and self.prefix_cap > 0:
                    if len(self._kv_lru) >= self.prefix_cap:
                        evicted_kv = self._kv_lru.popitem(last=False)
                        del evicted_kv
                    self._kv_lru[query.document_id] = (self._extract_kv_pairs(past_kv), prefix_len)

                out = self.model(input_ids=suf_ids, past_key_values=past_kv, use_cache=True)

            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            t_prefill_done = time.perf_counter()

            # Greedy decode loop
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            past_kv = out.past_key_values
            first_id = int(next_tok.item())
            gen_ids = [] if first_id in self._stop_ids else [first_id]

            if first_id not in self._stop_ids:
                for _ in range(self.max_new_tokens - 1):
                    step_out = self.model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
                    past_kv = step_out.past_key_values
                    next_tok = torch.argmax(step_out.logits[:, -1, :], dim=-1, keepdim=True)
                    tid = int(next_tok.item())
                    if tid in self._stop_ids:
                        break
                    gen_ids.append(tid)

            del past_kv, out
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        t_end = time.perf_counter()

        ans_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        ans_text = re.sub(r"<think>.*?(?:</think>|$)", "", ans_text, flags=re.DOTALL).strip()
        return InferenceOutput(
            answer_text=ans_text,
            latency_sec=t_end - t_start,
            prefill_sec=t_prefill_done - t_start,
            decode_sec=t_end - t_prefill_done,
            uncached_input_tokens=uncached_in,
            cached_input_tokens=cached_in,
            output_tokens=len(gen_ids),
            prefix_hit=p_hit,
        )


def build_vllm_prompt_parts(
    model_name: str,
    salt: str,
    paper_text: str,
    question_text: str = "",
) -> tuple[str, str, list[str]]:
    """Build (shared_prefix, full_prompt, stop_strings) tailored to the model family.

    Preserves the exact Qwen3 non-thinking ChatML format bit-for-bit for all Qwen checkpoints,
    and uses native Mistral [INST] ... [/INST] delimiters (without manual BOS, which vLLM adds)
    for Mistral/Ministral checkpoints so APC shares 100% of document prefix blocks cleanly.
    """
    mlow = model_name.lower()
    if "mistral" in mlow or "ministral" in mlow or "nemochonk" in mlow:
        prefix_prompt = (
            f"[INST] {salt}You are a concise QA assistant. "
            "Answer directly in one short phrase or sentence using only the document.\n\n"
            f"Document:\n{paper_text}\n\n"
        )
        if "nemochonk" in mlow:
            full_prompt = f"{prefix_prompt}Question: {question_text} [/INST][THINK][/THINK]"
        else:
            full_prompt = f"{prefix_prompt}Question: {question_text} [/INST]"
        stop_strings = ["</s>", "[/INST]"]
        return prefix_prompt, full_prompt, stop_strings

    # Default / Qwen3: exact ChatML non-thinking format (bit-for-bit unchanged)
    prefix_prompt = (
        "<|im_start|>system\n"
        + salt
        + "You are a concise scientific QA assistant. "
        "Answer directly in one short phrase or sentence using only the paper.<|im_end|>\n"
        f"<|im_start|>user\nPaper:\n{paper_text}\n\n"
    )
    full_prompt = (
        prefix_prompt
        + f"Question: {question_text}<|im_end|>\n"
        + "<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    stop_strings = ["<|im_end|>"]
    return prefix_prompt, full_prompt, stop_strings


def compute_exact_vllm_kv_blocks(
    model_name: str,
    papers: list[dict[str, Any]],
    prefix_cap: int,
    block_size: int = 16,
    extra_doc_fraction: float = 0.15,
    mistral_native_format: bool = False,
) -> tuple[int, list[int]]:
    """Compute exact PagedAttention block budget for prefix_cap documents using the real model tokenizer."""
    def _encode_len(text: str) -> int:
        return len(tok.encode(text))

    if mistral_native_format or "nemochonk" in model_name.lower():
        tok = None
        for mod_path in ("vllm.tokenizers", "vllm.transformers_utils.tokenizer"):
            try:
                mod = __import__(mod_path, fromlist=["get_tokenizer"])
                tok = mod.get_tokenizer(model_name, tokenizer_mode="mistral", trust_remote_code=True)
                break
            except Exception:
                continue
        if tok is None:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer  # type: ignore

            mtok = MistralTokenizer.from_hf_hub(model_name)
            inner = mtok.instruct_tokenizer.tokenizer

            def _encode_len(text: str) -> int:
                return len(inner.encode(text, bos=True, eos=False))
    else:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    doc_tok_lens = []
    for p in papers:
        prefix_prompt, _, _ = build_vllm_prompt_parts(model_name, "[run=0] ", p["paper_text"], "")
        doc_tok_lens.append(_encode_len(prefix_prompt))
    avg_toks = float(np.mean(doc_tok_lens))
    avg_blocks = (avg_toks + block_size - 1) / block_size
    # Budget holds strictly prefix_cap full documents + small headroom for 1 active suffix/decode (never prefix_cap + 1 docs!)
    kv_blocks = int(np.ceil(avg_blocks * prefix_cap + max(32.0, extra_doc_fraction * avg_blocks)))
    return kv_blocks, doc_tok_lens


class VLLMBackend:
    """Production vLLM backend with real PagedAttention + Automatic Prefix Caching (APC).

    Designed for Ampere+ GPUs (e.g., RTX 3060, L4, A100) running Linux/WSL2 with vLLM installed.
    Supports both prefix-caching-enabled and disabled modes via two isolated engine configs or
    per-request cache-busting salt when enable_prefix_cache=False (so a single vLLM engine loads
    weights once and never leaks prefix blocks across configurations).
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-1.7B",
        prefix_cap: int = 4,
        max_new_tokens: int = 32,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 8192,
        kv_cache_blocks: int | None = None,
        block_size: int = 16,
        mistral_native_format: bool = False,
    ) -> None:
        from vllm import LLM, SamplingParams  # type: ignore

        self.model_name = model_name
        self.prefix_cap = prefix_cap
        self.max_new_tokens = max_new_tokens
        self.SamplingParams = SamplingParams
        self._reset_epoch = 0
        self._call_seq = 0
        self._shadow_lru = PrefixCacheLRU(prefix_cap)

        use_mistral_fmt = mistral_native_format or ("nemochonk" in model_name.lower())
        llm_kwargs: dict[str, Any] = {
            "model": model_name,
            "enable_prefix_caching": True,
            "block_size": block_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "trust_remote_code": True,
            "dtype": "auto",
        }
        if use_mistral_fmt:
            llm_kwargs["tokenizer_mode"] = "mistral"
            llm_kwargs["config_format"] = "mistral"
            llm_kwargs["load_format"] = "mistral"
        if kv_cache_blocks is not None and kv_cache_blocks > 0:
            llm_kwargs["num_gpu_blocks_override"] = kv_cache_blocks
        try:
            self.llm = LLM(**llm_kwargs)
        except ValueError as exc:
            if use_mistral_fmt and "num_gpu_blocks_override" in llm_kwargs:
                print(f"[VLLMBackend] Hybrid cache-group override retry ({exc}); scaling block budget 2x...", file=sys.stderr, flush=True)
                llm_kwargs["num_gpu_blocks_override"] = int(llm_kwargs["num_gpu_blocks_override"]) * 2
                self.llm = LLM(**llm_kwargs)
            else:
                raise

    def reset_prefix_cache(self) -> None:
        # Incrementing epoch salt guarantees zero KV block carryover between configurations/seeds
        self._reset_epoch += 1
        self._shadow_lru.reset()
        if hasattr(self.llm, "reset_prefix_cache"):
            try:
                self.llm.reset_prefix_cache()
            except Exception:
                pass

    def generate(self, query: QasperQuery, enable_prefix_cache: bool) -> InferenceOutput:
        self._call_seq += 1
        # When prefix caching is disabled, inject a unique per-call nonce at position 0 so vLLM APC never matches.
        # When enabled, inject only the run-epoch salt so repeated queries on the same paper share 100% of the prefix.
        salt = f"[run={self._reset_epoch}] " if enable_prefix_cache else f"[run={self._reset_epoch},req={self._call_seq}] "
        _, prompt, stop_strings = build_vllm_prompt_parts(
            self.model_name, salt, query.paper_text, query.question_text
        )
        sp = self.SamplingParams(
            temperature=0.0,
            max_tokens=self.max_new_tokens,
            stop=stop_strings,
        )

        t0 = time.perf_counter()
        outputs = self.llm.generate([prompt], sp, use_tqdm=False)
        t1 = time.perf_counter()
        total_lat = max(1e-6, t1 - t0)

        req_out = outputs[0]
        comp = req_out.outputs[0]
        ans_text = re.sub(r"(?:<think>.*?(?:</think>|$)|\[THINK\].*?(?:\[/THINK\]|$))", "", comp.text, flags=re.DOTALL).strip()
        prompt_toks = len(req_out.prompt_token_ids) if getattr(req_out, "prompt_token_ids", None) else query.prefix_tokens_est
        out_toks = len(comp.token_ids) if getattr(comp, "token_ids", None) else max(1, len(ans_text.split()))

        # Read vLLM's exact cached token telemetry if exposed (vLLM >= 0.7), else estimate via shadow LRU
        num_cached = getattr(req_out, "num_cached_tokens", None)
        if num_cached is not None and enable_prefix_cache:
            cached_in = int(num_cached)
            uncached_in = max(1, prompt_toks - cached_in)
            p_hit = cached_in >= max(256, int(0.5 * prompt_toks))
            self._shadow_lru.access(query.document_id)
        else:
            p_hit = self._shadow_lru.access(query.document_id) if enable_prefix_cache else False
            cached_in = max(0, prompt_toks - 64) if p_hit else 0
            uncached_in = prompt_toks - cached_in

        # Read exact prefill vs decode split from vLLM RequestMetrics when exposed;
        # never fabricate a hardcoded split when vLLM v1 offline LLM omits RequestMetrics.
        metrics = getattr(req_out, "metrics", None)
        if metrics is not None and getattr(metrics, "first_token_time", None) and getattr(metrics, "first_scheduled_time", None):
            pref_s = max(1e-4, float(metrics.first_token_time - metrics.first_scheduled_time))
            dec_s = max(1e-4, total_lat - pref_s)
        else:
            pref_s = 0.0
            dec_s = 0.0

        return InferenceOutput(
            answer_text=ans_text,
            latency_sec=total_lat,
            prefill_sec=pref_s,
            decode_sec=dec_s,
            uncached_input_tokens=uncached_in,
            cached_input_tokens=cached_in,
            output_tokens=out_toks,
            prefix_hit=p_hit,
        )


# ---------------------------------------------------------------------------
# 6. Configurations A-J Runner (All Paper Baselines + Coordinated Version C)
# ---------------------------------------------------------------------------

EXP3_CONFIGS: list[tuple[str, str, bool, bool]] = [
    ("A_no_cache", "prefix_only", False, False),
    ("B_prefix_only", "prefix_only", False, True),
    ("C_semantic_lfu_no_prefix", "lfu", True, False),
    ("D_semantic_lru", "lru", True, True),
    ("E_semantic_lfu", "lfu", True, True),
    ("F_static_concentration", "static_concentration", True, True),
    ("G_direct_only", "counterfactual_direct", True, True),
    ("H_raw_counterfactual", "counterfactual_full", True, True),
    ("I_coordinated_counterfactual", "counterfactual_coordinated", True, True),
    ("J_doc_lfu", "doc_lfu", True, True),
]


def run_exp3_config(
    config_id: str,
    policy_tag: str,
    enable_semantic: bool,
    enable_prefix: bool,
    stream: list[QasperQuery],
    backend: InferenceBackend,
    vector_store: VectorSemanticStore,
    semantic_cap: int = 16,
    prefix_cap: int = 4,
    window_size: int = 256,
    warmup: int = 60,
    seed: int = 42,
    p_scale_per_1k: float = 2.0,
    device_index: int = 0,
    auto_calibrate_pr: bool = False,
    sample_k: int | None = None,
    eval_interval: int = 1,
) -> dict[str, Any]:
    backend.reset_prefix_cache()
    vector_store.reset_entries()

    sem_cap = semantic_cap if enable_semantic else 0
    pref_cap = prefix_cap if enable_prefix else 0

    if policy_tag == "counterfactual_coordinated":
        policy: BaseSemanticPolicy = CoordinatedCounterfactualPolicy(
            semantic_cap=sem_cap,
            prefix_cap=pref_cap,
            window_size=window_size,
            seed=seed,
            margin_p_mult=1.0,
            enable_block_swaps=False,
            require_recent_nonharm=False,
            eval_interval=eval_interval,
            sample_k=sample_k,
        )
    else:
        policy = POLICY_REGISTRY[policy_tag](
            semantic_cap=sem_cap, prefix_cap=pref_cap, window_size=window_size, seed=seed
        )

    shadow_prefix = PrefixCacheLRU(pref_cap)
    energy_mon = GPUEnergyMonitor(device_index=device_index)

    latencies: list[float] = []
    cold_total_lats: list[float] = []
    warm_total_lats: list[float] = []
    cold_prefill_times: list[float] = []
    warm_prefill_times: list[float] = []
    decode_times: list[float] = []
    f1_scores: list[float] = []
    obs_prompt_toks_list: list[int] = []
    sem_hits = 0
    false_hits = 0
    llm_calls = 0
    prefix_hits = 0
    prefix_misses = 0
    uncached_in_toks = 0
    cached_in_toks = 0
    out_toks = 0
    sim_energy_j = 0.0
    t_eval_start = None

    # End-to-end physics online hardware calibrator (zero hardcoded prefill/decode split):
    #   warm prefix hit total latency  == R_obs
    #   cold prefix miss total latency == P_obs + R_obs  =>  P_obs = max(1e-4, cold_lat - ema_R)
    ema_cold_sec_per_1k: float | None = None
    ema_base_r_sec: float | None = None
    ema_min_alpha = 0.05
    n_warm_obs = 0
    n_cold_obs = 0
    mean_prefix_toks_est = float(np.mean([q.prefix_tokens_est for q in stream])) if stream else 1024.0
    used_p_over_r: list[float] = []

    for idx, q in enumerate(stream):
        in_eval = idx >= warmup
        if idx == warmup:
            energy_mon.start()
            t_eval_start = time.perf_counter()

        req_t0 = time.perf_counter()
        q_vec = vector_store.encode(q.question_text) if enable_semantic else np.zeros(1, dtype=np.float32)

        hit_key = None
        hit_ans = None
        hit_canon = None
        if enable_semantic and len(policy.cache) > 0:
            hit_key, hit_ans, hit_canon, _ = vector_store.lookup(q.document_id, q_vec, set(policy.cache.keys()))

        if auto_calibrate_pr:
            if ema_base_r_sec is not None and ema_cold_sec_per_1k is not None:
                p_est = max(1e-4, (q.prefix_tokens_est / 1024.0) * ema_cold_sec_per_1k)
                r_est = max(1e-4, ema_base_r_sec)
            else:
                # Neutral 1:1 prior during the first few warmup requests until both warm and cold latencies are observed
                p_est = 1.0
                r_est = 1.0
        else:
            p_est = max(1e-4, (q.prefix_tokens_est / 1024.0) * p_scale_per_1k)
            r_est = 1.0
        if in_eval:
            used_p_over_r.append(p_est / max(1e-6, r_est))

        if hit_key is not None and hit_ans is not None:
            req_obj = Request(q.document_id, q.question_id, hit_key, q.prefix_tokens_est, 48, idx, q.is_unique, p_est, r_est)
            policy.on_hit(req_obj)
            ans = hit_ans
            req_lat = time.perf_counter() - req_t0
            if in_eval:
                sem_hits += 1
                if hit_canon != q.canonical_key_id:
                    false_hits += 1
                latencies.append(req_lat)
                if q.ground_truth_answers:
                    f1_scores.append(token_f1(ans, q.ground_truth_answers))
        else:
            inf = backend.generate(q, enable_prefix_cache=enable_prefix)
            ans = inf.answer_text
            kid = vector_store.register(q.document_id, q_vec, ans, q.canonical_key_id) if enable_semantic else -(idx + 1)
            p_hit = inf.prefix_hit
            actual_prompt_toks = max(1, inf.uncached_input_tokens + inf.cached_input_tokens)
            obs_prompt_toks_list.append(actual_prompt_toks)

            if auto_calibrate_pr and inf.latency_sec > 0:
                if p_hit:
                    obs_r = max(1e-4, inf.latency_sec)
                    n_warm_obs += 1
                    alpha_r = max(ema_min_alpha, 1.0 / n_warm_obs)
                    if ema_base_r_sec is None:
                        ema_base_r_sec = obs_r
                    else:
                        ema_base_r_sec = (1.0 - alpha_r) * ema_base_r_sec + alpha_r * obs_r
                else:
                    if ema_base_r_sec is not None:
                        obs_p_sec = max(1e-4, inf.latency_sec - ema_base_r_sec)
                        obs_p_per_1k = obs_p_sec / max(0.25, actual_prompt_toks / 1024.0)
                        n_cold_obs += 1
                        alpha_p = max(ema_min_alpha, 1.0 / n_cold_obs)
                        if ema_cold_sec_per_1k is None:
                            ema_cold_sec_per_1k = obs_p_per_1k
                        else:
                            ema_cold_sec_per_1k = (1.0 - alpha_p) * ema_cold_sec_per_1k + alpha_p * obs_p_per_1k
                    elif inf.prefill_sec > 0 and inf.decode_sec > 0:
                        # Only used if backend exposes exact measured split (hf_kv/mock) before first warm hit
                        obs_r = max(1e-4, inf.decode_sec)
                        n_warm_obs = max(1, n_warm_obs)
                        ema_base_r_sec = obs_r
                        obs_p_per_1k = max(1e-4, inf.prefill_sec) / max(0.25, actual_prompt_toks / 1024.0)
                        n_cold_obs = max(1, n_cold_obs)
                        ema_cold_sec_per_1k = obs_p_per_1k

            if enable_prefix:
                shadow_prefix.access(q.document_id)
            req_obj = Request(q.document_id, q.question_id, kid, actual_prompt_toks, inf.output_tokens, idx, q.is_unique, p_est, r_est)
            policy.on_miss(req_obj, p_hit, shadow_prefix)
            if enable_semantic:
                # Strictly enforce semantic_cap in answer storage (physically delete evicted answers)
                vector_store.prune_inactive(set(policy.cache.keys()), set(policy.window.key_counts.keys()))
                assert len(vector_store._entries) <= sem_cap, (
                    f"VectorSemanticStore exceeded semantic_cap: {len(vector_store._entries)} > {sem_cap}"
                )
            req_lat = (time.perf_counter() - req_t0) if inf.simulated_energy_j == 0.0 else inf.latency_sec
            if in_eval:
                llm_calls += 1
                if p_hit:
                    prefix_hits += 1
                    warm_total_lats.append(inf.latency_sec)
                    if inf.prefill_sec > 0:
                        warm_prefill_times.append(inf.prefill_sec)
                else:
                    prefix_misses += 1
                    cold_total_lats.append(inf.latency_sec)
                    if inf.prefill_sec > 0:
                        cold_prefill_times.append(inf.prefill_sec)
                if inf.decode_sec > 0:
                    decode_times.append(inf.decode_sec)
                uncached_in_toks += inf.uncached_input_tokens
                cached_in_toks += inf.cached_input_tokens
                out_toks += inf.output_tokens
                sim_energy_j += inf.simulated_energy_j
                latencies.append(req_lat)
                if q.ground_truth_answers:
                    f1_scores.append(token_f1(ans, q.ground_truth_answers))

    eval_wall_sec = max(1e-6, time.perf_counter() - (t_eval_start or time.perf_counter()))
    gpu_stats = energy_mon.stop()
    total_energy = gpu_stats["gpu_energy_joules"] if gpu_stats["nvml_available"] > 0.5 else sim_energy_j
    eval_n = max(1, len(stream) - warmup)
    mean_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    correct_approx = max(1.0, float(np.sum(np.array(f1_scores) >= 0.3)))
    mean_actual_toks = float(np.mean(obs_prompt_toks_list)) if obs_prompt_toks_list else mean_prefix_toks_est
    if auto_calibrate_pr and ema_base_r_sec is not None and ema_cold_sec_per_1k is not None:
        cal_pr_logged = (ema_cold_sec_per_1k * (mean_actual_toks / 1024.0)) / max(1e-4, ema_base_r_sec)
    else:
        cal_pr_logged = float(np.mean(used_p_over_r)) if used_p_over_r else p_scale_per_1k

    mean_warm_lat = float(np.mean(warm_total_lats)) if warm_total_lats else 0.0
    mean_cold_lat = float(np.mean(cold_total_lats)) if cold_total_lats else 0.0
    cold_pref_logged = float(np.mean(cold_prefill_times)) if cold_prefill_times else max(0.0, mean_cold_lat - mean_warm_lat)
    warm_pref_logged = float(np.mean(warm_prefill_times)) if warm_prefill_times else mean_warm_lat
    dec_logged = float(np.mean(decode_times)) if decode_times else mean_warm_lat

    return {
        "config_id": config_id,
        "policy": policy_tag,
        "enable_semantic": enable_semantic,
        "enable_prefix": enable_prefix,
        "eval_requests": eval_n,
        "eval_wall_sec": eval_wall_sec,
        "semantic_hits": sem_hits,
        "semantic_hit_rate_pct": sem_hits / eval_n * 100.0,
        "false_cache_reuse_rate_pct": (false_hits / sem_hits * 100.0) if sem_hits > 0 else 0.0,
        "llm_calls": llm_calls,
        "prefix_hits": prefix_hits,
        "prefix_misses": prefix_misses,
        "uncached_input_tokens": uncached_in_toks,
        "cached_input_tokens": cached_in_toks,
        "output_tokens": out_toks,
        "mean_cold_prefill_sec": cold_pref_logged,
        "mean_warm_prefill_sec": warm_pref_logged,
        "mean_decode_sec": dec_logged,
        "energy_joules": total_energy,
        "energy_per_correct_j": total_energy / correct_approx,
        "mean_f1": mean_f1,
        "p95_latency_sec": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "throughput_rps": eval_n / eval_wall_sec,
        "optimizer_cpu_ms": policy.optimizer_time_sec * 1000.0,
        "gpu_peak_memory_mb": gpu_stats["gpu_peak_memory_mb"],
        "calibrated_p_over_r": cal_pr_logged,
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: Real LLM inference validation (Qasper + Qwen3).")
    parser.add_argument("--backend", choices=["mock", "hf_kv", "vllm"], default="mock")
    parser.add_argument("--dataset", choices=["qasper", "narrativeqa"], default="qasper")
    parser.add_argument("--sim-threshold", type=float, default=0.90, help="Cosine threshold for semantic cache hit")
    parser.add_argument("--vllm-gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    parser.add_argument("--vllm-max-model-len", type=int, default=8192, help="vLLM max_model_len")
    parser.add_argument("--vllm-kv-blocks", type=int, default=None, help="Optional vLLM num_gpu_blocks_override to bound prefix cache capacity")
    parser.add_argument("--vllm-auto-kv-blocks", action="store_true", help="Auto-size vLLM KV blocks to hold ~(prefix_cap + 0.35) papers so large GPUs (L40S/A100/H100) exhibit realistic KV capacity pressure")
    parser.add_argument("--vllm-mistral-format", action="store_true", help="Pass tokenizer_mode/config_format/load_format=mistral (for Mistral 5 NemoChonk)")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--workload", choices=["uniform", "changing_popularity", "predictable_sequences", "shifting_zipf_bursty"], default="predictable_sequences")
    parser.add_argument("--n-requests", type=int, default=260)
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--n-docs", type=int, default=8)
    parser.add_argument("--semantic-cap", type=int, default=16)
    parser.add_argument("--prefix-cap", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-paper-chars", type=int, default=10000)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--auto-calibrate-pr", action="store_true")
    parser.add_argument("--sample-k", type=int, default=None, help="Optional sampled candidate pool size k for O(kW) eviction")
    parser.add_argument("--eval-interval", type=int, default=1, help="Periodic replay interval T for Version C")
    parser.add_argument("--prefer-longest", action="store_true")
    parser.add_argument("--configs", nargs="+", default=None, help="Optional subset of config_id prefixes, e.g. B E F G H I")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--output-dir", default="results/exp3")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output CSV, skipping already-completed (seed, config_id) trials")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_prefix = "" if args.dataset == "qasper" else f"{args.dataset}_"
    out_csv = out_dir / f"exp3_{ds_prefix}{args.backend}_{args.workload}.csv"

    if args.backend == "mock":
        papers = make_synthetic_qasper_papers(n_docs=args.n_docs)
        backend: InferenceBackend = MockInferenceBackend(prefix_cap=args.prefix_cap)
        vec_store = VectorSemanticStore(similarity_threshold=0.82, use_mock=True)
    elif args.backend == "vllm":
        if args.dataset == "narrativeqa":
            papers = extract_narrativeqa_documents(max_docs=args.n_docs, min_questions_per_doc=4, max_paper_chars=args.max_paper_chars, prefer_longest=args.prefer_longest)
        else:
            papers = extract_qasper_papers(max_docs=args.n_docs, min_questions_per_doc=4, max_paper_chars=args.max_paper_chars, prefer_longest=args.prefer_longest)
        print(f"[{args.dataset}] Document char lengths:", [len(p["paper_text"]) for p in papers], flush=True)
        vec_store = VectorSemanticStore(similarity_threshold=args.sim_threshold, use_mock=False)
        kv_blocks = args.vllm_kv_blocks
        if kv_blocks is None and args.vllm_auto_kv_blocks:
            kv_blocks, doc_tok_lens = compute_exact_vllm_kv_blocks(
                model_name=args.model,
                papers=papers,
                prefix_cap=args.prefix_cap,
                block_size=16,
                extra_doc_fraction=0.15,
                mistral_native_format=args.vllm_mistral_format,
            )
            print(
                f"[vLLM] Exact KV cache budget: {kv_blocks} blocks @ block_size=16 "
                f"({kv_blocks * 16} total KV tokens for prefix_cap={args.prefix_cap}; doc_tokens={doc_tok_lens})",
                flush=True,
            )
        backend = VLLMBackend(
            model_name=args.model,
            prefix_cap=args.prefix_cap,
            max_new_tokens=args.max_new_tokens,
            gpu_memory_utilization=args.vllm_gpu_mem,
            max_model_len=args.vllm_max_model_len,
            kv_cache_blocks=kv_blocks,
            block_size=16,
            mistral_native_format=args.vllm_mistral_format,
        )
    else:
        if args.dataset == "narrativeqa":
            papers = extract_narrativeqa_documents(max_docs=args.n_docs, min_questions_per_doc=4, max_paper_chars=args.max_paper_chars, prefer_longest=args.prefer_longest)
        else:
            papers = extract_qasper_papers(max_docs=args.n_docs, min_questions_per_doc=4, max_paper_chars=args.max_paper_chars, prefer_longest=args.prefer_longest)
        print(f"[{args.dataset}] Document char lengths:", [len(p["paper_text"]) for p in papers], flush=True)
        vec_store = VectorSemanticStore(similarity_threshold=args.sim_threshold, use_mock=False)
        backend = HuggingFaceKVBackend(model_name=args.model, prefix_cap=args.prefix_cap, max_new_tokens=args.max_new_tokens, device_index=args.device_index)

    all_rows: list[dict[str, Any]] = []
    completed: set[tuple[int, str]] = set()
    if args.resume and out_csv.exists():
        prev_df = pd.read_csv(out_csv)
        all_rows = prev_df.to_dict(orient="records")
        completed = {(int(r["seed"]), str(r["config_id"])) for r in all_rows}
        print(f"[Resume] Loaded {len(all_rows)} completed trials from {out_csv}", flush=True)
    for seed in args.seeds:
        stream = build_qasper_request_stream(
            papers=papers,
            n_requests=args.n_requests,
            workload_mode=args.workload,
            seed=seed,
        )
        active_cfgs = EXP3_CONFIGS
        if args.configs:
            wanted = set(args.configs)
            active_cfgs = [c for c in EXP3_CONFIGS if c[0] in wanted or c[0].split("_")[0] in wanted]
        for cfg_id, p_tag, en_sem, en_pref in active_cfgs:
            if (int(seed), cfg_id) in completed:
                print(f"[Exp3 wl={args.workload} seed={seed}] Skipping completed {cfg_id}", flush=True)
                continue
            print(f"[Exp3 wl={args.workload} seed={seed}] Running {cfg_id} ({args.backend})...", flush=True)
            row = run_exp3_config(
                config_id=cfg_id,
                policy_tag=p_tag,
                enable_semantic=en_sem,
                enable_prefix=en_pref,
                stream=stream,
                backend=backend,
                vector_store=vec_store,
                semantic_cap=args.semantic_cap,
                prefix_cap=args.prefix_cap,
                window_size=args.window_size,
                warmup=args.warmup,
                seed=seed,
                device_index=args.device_index,
                auto_calibrate_pr=args.auto_calibrate_pr,
                sample_k=args.sample_k,
                eval_interval=args.eval_interval,
            )
            row["seed"] = seed
            row["backend"] = args.backend
            row["model"] = args.model
            row["workload"] = args.workload
            row["dataset"] = args.dataset
            all_rows.append(row)
            # Save incremental checkpoint after every config so no GPU time is ever lost!
            pd.DataFrame(all_rows).to_csv(out_csv, index=False)
            print(
                f"  -> wall={row['eval_wall_sec']:.1f}s | E={row['energy_joules']:.1f}J | "
                f"E/corr={row['energy_per_correct_j']:.1f}J | p95={row['p95_latency_sec']:.2f}s | "
                f"rps={row['throughput_rps']:.2f} | opt={row['optimizer_cpu_ms']:.1f}ms | "
                f"hr={row['semantic_hit_rate_pct']:.1f}% | p_miss={row['prefix_misses']} | "
                f"uncached_toks={row['uncached_input_tokens']} | out_toks={row['output_tokens']} | "
                f"F1={row['mean_f1']:.3f} | false_hit={row['false_cache_reuse_rate_pct']:.1f}% | "
                f"cal_PR={row['calibrated_p_over_r']:.2f}",
                flush=True,
            )

    df = pd.DataFrame(all_rows)
    print("\n=== Experiment 3 Summary ===")
    print(
        df.groupby("config_id")[
            ["eval_wall_sec", "energy_joules", "semantic_hit_rate_pct", "prefix_misses", "uncached_input_tokens", "mean_f1", "false_cache_reuse_rate_pct"]
        ]
        .mean()
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
