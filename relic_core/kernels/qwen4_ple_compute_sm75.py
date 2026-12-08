# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for relic-core: standalone single-request FP16 prefill API.
"""Pinned Qwen4 SM75 PLE compute only; the caller owns projections and state.

See qwen4_ple_compute_sm75_kernels.py for exact source and image provenance.
Triton is loaded on first nonempty CUDA use, never during module import.
"""

from __future__ import annotations

import math
from numbers import Real

import torch


__all__ = ["ple_gate", "ple_conv_prefill"]
_BLOCK_C = 512
_NUM_WARPS = 4
_MAX_PREFILL_ROWS = 4096


def _kernels():
    try:
        from . import qwen4_ple_compute_sm75_kernels
    except ModuleNotFoundError as exc:
        if exc.name == "triton":
            raise RuntimeError("Qwen4 PLE compute requires Triton") from exc
        raise
    return qwen4_ple_compute_sm75_kernels


def _matrix(tensor: torch.Tensor, name: str) -> None:
    if tensor.ndim != 2 or not tensor.shape[1] or tensor.stride(1) != 1:
        raise ValueError(f"Qwen4 PLE {name} must be a 2D tensor with unit inner stride")
    if tensor.dtype != torch.float16:
        raise ValueError(f"Qwen4 PLE {name} must be FP16")
    if tensor.shape[0] > _MAX_PREFILL_ROWS:
        raise ValueError(f"Qwen4 PLE prefill supports at most {_MAX_PREFILL_ROWS} rows")


def _device(first: torch.Tensor, *others: torch.Tensor) -> None:
    if any(t.device != first.device for t in others):
        raise ValueError("Qwen4 PLE tensors must share one device")
    if not first.is_cuda or torch.version.hip is not None:
        raise RuntimeError("Qwen4 PLE prefill requires NVIDIA CUDA")


def ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous FP16 ``(gated, normalized)`` with shape [T, HC*H].

    ``key`` and ``hidden`` have shape ``[T, HC*H]`` and ``value`` is ``[T,H]``.
    All three are FP16 with unit inner strides; key/value can be split views
    of a merged projection. Norm weights are contiguous FP16 or FP32 with
    ``HC*H`` elements in stream order. ``eps`` is a positive finite host
    scalar. The gate preserves the pinned kernel's FP16 rounding of norms,
    products, sum, scaled dot, signed-root magnitude, sigmoid and gated value.
    """
    for tensor, name in ((key, "key"), (value, "value"), (hidden, "hidden")):
        _matrix(tensor, name)
    rows, width = hidden.shape
    h = value.shape[1]
    if key.shape != hidden.shape or value.shape[0] != rows or width % h:
        raise ValueError("Qwen4 PLE expects key/hidden [T,HC*H] and value [T,H]")
    for weight in (norm_key_w, norm_query_w, norm_conv_w):
        if not weight.is_contiguous() or weight.numel() != width:
            raise ValueError("Qwen4 PLE norm weights must be contiguous with HC*H elements")
        if weight.dtype not in (torch.float16, torch.float32):
            raise ValueError("Qwen4 PLE norm weights must be FP16 or FP32")
    if not isinstance(eps, Real) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Qwen4 PLE eps must be a positive finite host scalar")
    _device(hidden, key, value, norm_key_w, norm_query_w, norm_conv_w)
    gated, normalized = hidden.new_empty(hidden.shape), hidden.new_empty(hidden.shape)
    if rows:
        hc = width // h
        kernels = _kernels()
        with torch.cuda.device(hidden.device):
            kernels._ple_gate_kernel[(rows, hc)](
                key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, gated, normalized,
                key.stride(0), value.stride(0), hidden.stride(0), float(eps),
                H=h, HC=hc, BLOCK_H=kernels.triton.next_power_of_2(h), num_warps=_NUM_WARPS,
            )
    return gated, normalized


def ple_conv_prefill(
    normalized: torch.Tensor,
    gated: torch.Tensor,
    outer_hidden: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    dilation: int,
) -> torch.Tensor:
    """Overwrite and return ``gated`` with the FP16 PLE update plus outer residual.

    Activations are FP16 ``[T,C]`` with unit inner strides. ``gated`` must
    have nonoverlapping rows and must not overlap the read-only inputs or
    state. Weights are contiguous FP16 ``[C,1,K]`` and ``dilation`` is a host
    positive integer. ``conv_state`` is the caller's contiguous FP16 buffer
    ``[1,C,W]`` (zero-initialized at request start). The first ``(K-1)*dilation``
    state columns hold the oldest-to-newest input history; extra columns are
    untouched. The new state is the tail of ``old_state | normalized``, also
    for chunks shorter than the window. For a zero-width window no writeback
    is needed. Two same-stream kernels maintain read-before-write order; no
    auxiliary metadata tensor, blocking read or device allocation is needed.
    """
    for tensor, name in ((normalized, "normalized"), (gated, "gated"),
                         (outer_hidden, "outer hidden")):
        _matrix(tensor, name)
    rows, channels = normalized.shape
    if gated.shape != normalized.shape or outer_hidden.shape != normalized.shape:
        raise ValueError("Qwen4 PLE convolution activations must share shape [T,C]")
    if rows > 1 and gated.stride(0) < channels:
        raise ValueError("Qwen4 PLE gated output must have nonoverlapping rows")
    if type(dilation) is not int or dilation <= 0:
        raise ValueError("Qwen4 PLE dilation must be a positive host integer")
    if (conv_weight.ndim != 3 or conv_weight.shape[:2] != (channels, 1)
            or not conv_weight.shape[2] or not conv_weight.is_contiguous()
            or conv_weight.dtype != torch.float16):
        raise ValueError("Qwen4 PLE convolution weights must be contiguous FP16 [C,1,K]")
    k = conv_weight.shape[-1]
    state_len = (k - 1) * dilation
    if (conv_state.ndim != 3 or conv_state.shape[:2] != (1, channels)
            or conv_state.shape[-1] < state_len or not conv_state.is_contiguous()
            or conv_state.dtype != torch.float16):
        raise ValueError(f"Qwen4 PLE state must be contiguous FP16 [1,C,W] with W >= {state_len}")
    _device(normalized, gated, outer_hidden, conv_state, conv_weight)
    if not rows:
        return gated

    kernels = _kernels()
    tiles = (channels + _BLOCK_C - 1) // _BLOCK_C
    with torch.cuda.device(normalized.device):
        kernels._ple_conv_kernel[(rows, tiles)](
            normalized, conv_state, conv_weight, gated, outer_hidden,
            normalized.stride(0), gated.stride(0), outer_hidden.stride(0), conv_state.stride(1),
            C=channels, BLOCK_C=_BLOCK_C, STATE_LEN=state_len, DILATION=dilation,
            KERNEL_SIZE=k, num_warps=_NUM_WARPS,
        )
        if state_len:
            kernels._ple_conv_writeback_kernel[(1, tiles)](
                normalized, conv_state, normalized.stride(0), conv_state.stride(1), rows,
                C=channels, BLOCK_C=_BLOCK_C, STATE_LEN=state_len, num_warps=_NUM_WARPS,
            )
    return gated
