"""Optional CUDA-only SM75 short top-k extension; importing does not build it."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import torch


__all__ = ["load_extension"]
_SOURCE = Path(__file__).resolve().parents[1] / "csrc" / "qwen4_indexer_sm75"
_SOURCES = ("bindings.cpp", "persistent_short_topk.cu")
_HEADERS = ("launcher.h", "persistent_short_topk.cuh")


@lru_cache(maxsize=1)
def load_extension():
    """Build/load the isolated extension against local CUDA Torch, not vLLM.

    Requires Ninja and a CUDA toolkit that builds SM75. Call this before
    profiling or graph capture; it does not allocate CUDA tensors or launch
    CUDA kernels. ``TORCH_EXTENSIONS_DIR`` can select an experiment cache.
    """
    from torch.utils.cpp_extension import CUDA_HOME, load

    if not torch.version.cuda or torch.version.hip or CUDA_HOME is None:
        raise RuntimeError("QSA indexer top-k requires NVIDIA CUDA Torch and an SM75 CUDA toolkit")
    missing = [name for name in (*_SOURCES, *_HEADERS) if not (_SOURCE / name).is_file()]
    if missing:
        raise RuntimeError(f"QSA indexer top-k sources missing from {_SOURCE}: {', '.join(missing)}")

    digest = hashlib.sha256(str(torch.__version__).encode())
    if hasattr(torch, "compiled_with_cxx11_abi"):
        digest.update(str(torch.compiled_with_cxx11_abi()).encode())
    for name in (*_SOURCES, *_HEADERS):
        digest.update(name.encode())
        digest.update((_SOURCE / name).read_bytes())
    return load(
        name=f"relic_qwen4_indexer_sm75_{digest.hexdigest()[:12]}",
        sources=[str(_SOURCE / name) for name in _SOURCES],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_75,code=sm_75"],
        with_cuda=True,
    )
