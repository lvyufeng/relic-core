# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM75 single-lane GDN prefill convolution (no decode dispatch)."""

from __future__ import annotations

import torch

__all__ = ["causal_conv_prefill"]

_BLOCK_M = 8
_BLOCK_N = 256


def _kernel():
    try:
        from .qwen4_gdn_conv_sm75_kernels import _causal_conv1d_fwd_kernel
    except ModuleNotFoundError as exc:
        if exc.name in ("triton", "triton.language"):
            raise RuntimeError("Qwen4 GDN prefill convolution requires Triton") from exc
        raise
    return _causal_conv1d_fwd_kernel


def _require_sm75(device: torch.device) -> None:
    if (device.type != "cuda" or torch.version.hip is not None
            or torch.cuda.get_device_capability(device) != (7, 5)):
        raise RuntimeError("Qwen4 GDN prefill convolution requires NVIDIA CUDA SM75")


def causal_conv_prefill(
    qkv: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    *,
    has_initial_state: bool,
) -> torch.Tensor:
    """Run the pinned bias-free width-four SiLU convolution for 64–4096 tokens.

    CUDA FP16 ``qkv[T,C]`` has unit channel stride; a row stride greater than
    ``C`` is allowed for a QKV slice of a merged QKVZ projection. The weights
    are ``[C,1,4]``, ordered from the oldest tap to the current-token tap.
    ``conv_state[1,C,3]`` holds raw QKV history, oldest to newest. Its
    contiguous channel-major and token-major layouts are supported in place.
    ``has_initial_state=False`` supplies zero history even if the cache is
    dirty. On success the same cache allocation holds the last three raw
    input rows, compatible with ordinary decode. The contiguous ``[T,C]``
    FP16 result is a new allocation; no input projection is overwritten.

    This op uses the prefill kernel's FP16 tap products and ordered FP32
    accumulation, then applies SiLU before its final FP16 store. It does not
    implement output gating, decode, cache-slot indexing or state logging.
    """
    if type(has_initial_state) is not bool:
        raise TypeError("has_initial_state must be a Python bool")
    for name, tensor in (("qkv", qkv), ("weight", weight), ("conv_state", conv_state)):
        if (tensor.layout != torch.strided or tensor.dtype != torch.float16
                or tensor.device != qkv.device):
            raise ValueError(f"{name} must be a strided FP16 tensor on the same device as qkv")
        if torch.is_grad_enabled() and tensor.requires_grad:
            raise ValueError("Qwen4 GDN prefill convolution is forward-only")
    if qkv.ndim != 2:
        raise ValueError("qkv must have shape [T, C]")
    rows, channels = qkv.shape
    if not 64 <= rows <= 4096 or not 1 <= channels <= 65535 * _BLOCK_N:
        raise ValueError("Qwen4 GDN prefill convolution needs 64–4096 rows and a valid channel count")
    if qkv.stride(1) != 1 or qkv.stride(0) < channels:
        raise ValueError("qkv must have nonoverlapping rows and contiguous features")
    if (weight.shape != (channels, 1, 4)
            or not (weight.is_contiguous() or (weight.stride(0), weight.stride(2)) == (1, channels))):
        raise ValueError("weight must be packed [C, 1, 4]")
    if (conv_state.shape != (1, channels, 3)
            or not (conv_state.is_contiguous() or (conv_state.stride(1), conv_state.stride(2)) == (1, channels))):
        raise ValueError("conv_state must be packed [1, C, 3]")
    # A mutable state may not share storage with the raw projection or filter;
    # interior CTAs must see the original input, not another CTA's state store.
    state_storage = conv_state.untyped_storage().data_ptr()
    if state_storage in (qkv.untyped_storage().data_ptr(), weight.untyped_storage().data_ptr()):
        raise ValueError("conv_state must not share storage with qkv or weight")
    _require_sm75(qkv.device)

    output = qkv.new_empty((rows, channels))
    grid = ((rows + _BLOCK_M - 1) // _BLOCK_M, (channels + _BLOCK_N - 1) // _BLOCK_N)
    with torch.cuda.device(qkv.device):
        _kernel()[grid](
            qkv, weight, conv_state, output, rows, has_initial_state,
            channels, qkv.stride(0), weight.stride(0), weight.stride(2),
            conv_state.stride(1), conv_state.stride(2), output.stride(0),
            NP2_STATELEN=4, BLOCK_M=_BLOCK_M, BLOCK_N=_BLOCK_N,
            num_warps=4, num_stages=2,
        )
    return output
