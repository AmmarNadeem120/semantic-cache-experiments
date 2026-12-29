#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.venvs/semcache/bin/activate"
python3 - <<'PY'
import json, urllib.request
from transformers import AutoConfig

try:
    import vllm
    from vllm.model_executor.models.registry import ModelRegistry
    vllm_ver = getattr(vllm, "__version__", "unknown")
    reg_archs = set(ModelRegistry.get_supported_archs())
except Exception as exc:
    vllm_ver = f"err({exc})"
    reg_archs = set()

print(f"vllm={vllm_ver} | registered_archs={len(reg_archs)}\n")

for repo in [
    "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "mistralai/Mistral-Small-4-119B-2603",
]:
    print(f"=== {repo} ===")
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=15) as r:
            meta = json.loads(r.read().decode("utf-8"))
        print("  gated:", meta.get("gated", False))
    except Exception as exc:
        print("  api_err:", exc)
    try:
        c = AutoConfig.from_pretrained(repo, trust_remote_code=True)
        archs = getattr(c, "architectures", None) or []
        dtype = getattr(c, "torch_dtype", getattr(c, "dtype", None))
        qcfg = getattr(c, "quantization_config", None)
        swa = getattr(c, "sliding_window", None)
        vllm_ok = any(a in reg_archs for a in archs) if reg_archs else "unknown"
        print("  architectures:", archs)
        print("  vllm_supported:", vllm_ok)
        print("  torch_dtype:", dtype)
        print("  quantization_config:", qcfg)
        print("  sliding_window:", swa)
    except Exception as exc:
        print("  config_err:", str(exc).splitlines()[0])
    print()
PY
