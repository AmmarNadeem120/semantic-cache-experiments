#!/usr/bin/env python3
"""Pre-flight checker for ungated Mistral checkpoints on Duke CSL (zero GPU required)."""

from __future__ import annotations

import json
import os
import urllib.request

CANDIDATES = [
    ("mistralai/Mistral-7B-Instruct-v0.3", 7.25),
    ("mistralai/Ministral-8B-Instruct-2410", 8.02),
    ("mistralai/Mistral-Nemo-Instruct-2407", 12.25),
    ("mistralai/Mistral-Small-24B-Instruct-2501", 23.60),
]


def check_hf_api(repo_id: str) -> tuple[str, str]:
    url = f"https://huggingface.co/api/models/{repo_id}"
    headers = {}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        gated = data.get("gated", False)
        return ("UNGATED" if not gated else f"GATED({gated})"), str(data.get("sha", ""))[:8]
    except Exception as exc:
        return f"API_ERR({exc})", ""


def main() -> None:
    try:
        import vllm  # type: ignore
        vllm_ver = getattr(vllm, "__version__", "unknown")
    except Exception as exc:
        vllm_ver = f"unavailable ({exc})"
    try:
        import transformers  # type: ignore
        tf_ver = getattr(transformers, "__version__", "unknown")
    except Exception as exc:
        tf_ver = f"unavailable ({exc})"

    has_tok = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    print(f"Environment: vllm={vllm_ver} | transformers={tf_ver} | HF_TOKEN_set={has_tok}\n")

    from transformers import AutoConfig, AutoTokenizer  # type: ignore

    usable = []
    for repo_id, approx_b in CANDIDATES:
        gate_str, sha = check_hf_api(repo_id)
        try:
            cfg = AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
            tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
            n_layers = int(getattr(cfg, "num_hidden_layers", 32))
            n_kv = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 8)))
            h_dim = int(getattr(cfg, "head_dim", int(getattr(cfg, "hidden_size", 4096)) // int(getattr(cfg, "num_attention_heads", 32))))
            swa = getattr(cfg, "sliding_window", None)
            kv_bytes_per_tok = n_layers * 2 * n_kv * h_dim * 2  # BF16 K+V
            # 4.2 docs x 6,500 tokens KV budget
            kv_gib = (kv_bytes_per_tok * 4.2 * 6500) / (1024 ** 3)
            wt_gib = approx_b * 2.0  # BF16 weights
            tot_gib = wt_gib + kv_gib + 3.0  # +activations/runtime headroom
            fits_a5000 = tot_gib < 22.0
            fits_a6000 = tot_gib < 44.0
            fits_bw = tot_gib < 88.0
            sample_len = len(tok.encode("[INST] Hello world [/INST]"))
            print(
                f"[OK]   {repo_id:42s} | {gate_str:14s} | SWA={str(swa):5s} | "
                f"weights~{wt_gib:4.1f}G + KV~{kv_gib:3.1f}G = {tot_gib:4.1f}G | "
                f"A5000={fits_a5000} A6000={fits_a6000} BW={fits_bw} | tok_ok={sample_len>0}"
            )
            if swa is None and gate_str == "UNGATED":
                usable.append((repo_id, tot_gib, fits_a5000, fits_a6000, fits_bw))
        except Exception as exc:
            short_err = str(exc).splitlines()[0][:95]
            print(f"[SKIP] {repo_id:42s} | {gate_str:14s} | {short_err}")

    print("\n--- Recommendation ---")
    if usable:
        # Prefer smallest ungated full-attention Mistral checkpoint closest to Qwen3-8B parameter class
        best = usable[0]
        print(f"RECOMMENDED_MODEL={best[0]} (full attention SWA=None, ~{best[1]:.1f} GiB total VRAM)")
    else:
        print("No ungated full-attention Mistral checkpoint accessible without HF_TOKEN.")


if __name__ == "__main__":
    main()
