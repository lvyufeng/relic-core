# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in forward-only FlashQLA legacy prefill for CUDA SM75."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from types import ModuleType

import torch

_SOURCE_DIR = Path(__file__).resolve().parents[1] / "csrc" / "qwen4_flashqla_sm75"
_EXTENSION_NAME = "relic_core_qwen4_flashqla_sm75"
_EXTENSION: ModuleType | None = None
_BUILD_LOCK = Lock()
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def load_flashqla_sm75() -> ModuleType:
    """Build/load this extension explicitly, e.g. before CUDA graph capture.

    No device is needed for compilation. The build targets sm_75 only and uses
    the ordinary PyTorch extension cache (configurable with TORCH_EXTENSIONS_DIR).
    """
    global _EXTENSION
    with _BUILD_LOCK:
        if _EXTENSION is None:
            if torch.version.cuda is None:
                raise RuntimeError("FlashQLA legacy SM75 needs a CUDA build of PyTorch")
            sources = [_SOURCE_DIR / name for name in ("bindings.cpp", "gdn_forward.cu")]
            if not all(path.is_file() for path in sources):
                raise RuntimeError(f"FlashQLA legacy SM75 sources are missing from {_SOURCE_DIR}")

            from torch.utils.cpp_extension import load

            _EXTENSION = load(
                name=_EXTENSION_NAME,
                sources=[str(path) for path in sources],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_75,code=sm_75"],
            )
        return _EXTENSION


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    # Match FLA l2norm_fwd's FP32 accumulation, epsilon, and rounding back to
    # the input dtype. The adapter then converts this result to FP16, not before.
    xf = x.float()
    return (xf * (xf.square().sum(dim=-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype)


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
) -> None:
    if not q.is_cuda:
        raise ValueError("FlashQLA legacy SM75 requires CUDA tensors")
    for name, x in (
        ("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta), ("initial_state", initial_state),
    ):
        if x is None and name == "initial_state":
            continue
        if x.device != q.device or x.layout != torch.strided:
            raise ValueError(f"{name} must be a strided tensor on the same CUDA device as q")
        if x.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"{name} must be float16, bfloat16, or float32")
        if x.requires_grad:
            raise ValueError(f"{name} requires gradients; FlashQLA legacy SM75 is forward-only")

    if q.ndim != 4 or q.shape != k.shape or v.ndim != 4:
        raise ValueError("q/k must share [B, T, Hq, D]; v must be [B, T, Hv, D]")
    batch, tokens, q_heads, dim = q.shape
    if dim not in (16, 32, 64, 128):
        raise ValueError("FlashQLA legacy SM75 requires D in {16, 32, 64, 128}")
    v_heads = v.shape[2]
    if v.shape != (batch, tokens, v_heads, dim) or not batch:
        raise ValueError("v must have shape [B, T, Hv, D] matching q/k with B > 0")
    if not q_heads or not v_heads or v_heads % q_heads:
        raise ValueError("Hv and Hq must be positive, and Hv divisible by Hq")
    if g.shape != v.shape[:3] or beta.shape != v.shape[:3]:
        raise ValueError("g and beta must have shape [B, T, Hv]")

    if cu_seqlens is not None:
        if (batch != 1 or cu_seqlens.device != q.device or cu_seqlens.dtype != torch.int32
                or cu_seqlens.layout != torch.strided or cu_seqlens.ndim != 1
                or cu_seqlens.numel() < 2):
            raise ValueError("cu_seqlens must be [N + 1] CUDA int32 on q's device with B == 1")
        batch = cu_seqlens.numel() - 1
    if initial_state is not None and initial_state.shape != (batch, v_heads, dim, dim):
        raise ValueError("initial_state must have shape [N, Hv, D, D] in [V, K] order")
    if torch.cuda.get_device_capability(q.device) != (7, 5):
        raise ValueError("FlashQLA legacy prefill requires an SM75 CUDA device")


def flashqla_legacy_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    *,
    use_qk_l2norm_in_kernel: bool = True,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the vLLM-2080Ti FlashQLA legacy prefill scan.

    Layout: q/k [B, T, Hq, D], v [B, T, Hv, D], g/beta [B, T, Hv],
    carry [N, Hv, V, K] with V == K == D. Gates are natural-log decay;
    beta is the already-activated update weight. Scale is D**-0.5.
    N == B for dense input; for explicit packed input B == 1 and int32
    cu_seqlens has N+1 offsets spanning T. Packed offsets are synchronously
    validated; the dense route does not read GPU metadata on the host.

    With normalization enabled, normalize q/k before the FP16 conversion.
    Pass False for already-normalized q/k. Output has v.dtype; final carry
    has initial_state.dtype or FP32 when initial_state is None (zero carry).
    Contiguous FP32 initial_state is overwritten in-place, even if the final
    carry is not requested. Clone it first when the old state must survive.
    """
    _validate_inputs(q, k, v, g, beta, initial_state, cu_seqlens)
    ext = load_flashqla_sm75()
    if use_qk_l2norm_in_kernel:
        q, k = _l2norm(q), _l2norm(k)

    state = None if initial_state is None else initial_state.to(torch.float32).contiguous()
    output, final_state = ext.gdn_forward(
        q.to(torch.float16).contiguous(),
        k.to(torch.float16).contiguous(),
        v.to(torch.float16).contiguous(),
        g.to(torch.float32).contiguous(),
        beta.to(torch.float32).contiguous(),
        state,
        q.shape[-1] ** -0.5,
        None if cu_seqlens is None else cu_seqlens.contiguous(),
    )
    if output_final_state:
        state_dtype = torch.float32 if initial_state is None else initial_state.dtype
        return output.to(v.dtype), final_state.to(state_dtype)
    return output.to(v.dtype), None
