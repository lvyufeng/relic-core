# SPDX-License-Identifier: Apache-2.0
"""Optional vLLM E256/top-8 FP16 softmax routing for CUDA SM75."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from types import ModuleType

import torch

_SOURCE_DIR = Path(__file__).resolve().parents[1] / "csrc" / "qwen4_route_sm75"
_EXTENSION: ModuleType | None = None
_BUILD_LOCK = Lock()


def load_qwen4_route_sm75() -> ModuleType:
    """Compile/load only the SM75 router, e.g. before CUDA graph capture."""
    global _EXTENSION
    with _BUILD_LOCK:
        if _EXTENSION is None:
            if torch.version.cuda is None:
                raise RuntimeError("Qwen4 routing needs a CUDA build of PyTorch")
            sources = [_SOURCE_DIR / name for name in ("bindings.cpp", "topk_softmax.cu")]
            if not all(path.is_file() for path in sources):
                raise RuntimeError(f"Qwen4 SM75 routing sources are missing from {_SOURCE_DIR}")

            from torch.utils.cpp_extension import load

            _EXTENSION = load(
                name="relic_core_qwen4_route_sm75",
                sources=[str(path) for path in sources],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_75,code=sm_75"],
            )
        return _EXTENSION


def qwen4_route_sm75(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (FP32 weights, int32 expert IDs), both [T, 8], for FP16 [T, 256].

    Uses the upstream full-row FP32 softmax, top-8, then renormalization
    of the selected scores on SM75. Equal scores prefer lower expert IDs.
    No bias, padding mask, gradient, or dtype conversion. Unpacked or
    unaligned logits are copied to packed, 16-byte-aligned storage.
    """
    if not logits.is_cuda or logits.layout != torch.strided:
        raise ValueError("Qwen4 routing needs strided CUDA logits")
    if logits.dtype != torch.float16 or logits.ndim != 2 or logits.shape[1] != 256:
        raise ValueError("Qwen4 routing needs FP16 logits [T, 256]")
    if logits.requires_grad:
        raise ValueError("Qwen4 routing is forward-only")
    if torch.cuda.get_device_capability(logits.device) != (7, 5):
        raise ValueError("Qwen4 routing requires CUDA SM75")
    ext = load_qwen4_route_sm75()
    logits = logits.contiguous()
    if logits.data_ptr() % 16:
        logits = logits.clone()
    return ext.route(logits)
