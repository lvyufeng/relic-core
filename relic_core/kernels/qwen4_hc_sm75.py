# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for relic-core: remove vLLM dispatch and make the SM75 path standalone.
"""Standalone Qwen4 SM75 prefill HyperConnection ops, without projections.

See qwen4_hc_sm75_kernels.py for the pinned image and upstream source. The ABI
matches the five unfused-projection wrappers in vLLM's ops/hc.py. Activations
use [rows, branches * hidden] with hidden features contiguous. These ops keep
FP32 intermediates and narrow at the same boundaries as the image's FP16 path.
"""

from __future__ import annotations

import math
from numbers import Real

import torch


__all__ = ["grouped_gemma_rmsnorm", "hc_silu", "hc_gate_mix", "hc_combine", "hc_combine_norm"]
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_BLOCK_SIZE = 512
_NUM_WARPS = 4


def _kernels():
    try:
        from . import qwen4_hc_sm75_kernels
    except ModuleNotFoundError as exc:
        if exc.name == "triton":
            raise RuntimeError("Qwen4 HyperConnection prefill requires Triton") from exc
        raise
    return qwen4_hc_sm75_kernels


def _matrix(tensor: torch.Tensor, name: str) -> None:
    if tensor.ndim != 2 or tensor.shape[1] == 0 or tensor.stride(1) != 1:
        raise ValueError(f"Qwen4 HC {name} must be a 2D tensor with unit inner stride")
    if tensor.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"Qwen4 HC {name} must be FP16, BF16 or FP32")


def _positive_groups(groups: int) -> None:
    if type(groups) is not int or groups <= 0:
        raise ValueError("Qwen4 HC needs a positive integer group count")


def _group_width(width: int, groups: int) -> int:
    _positive_groups(groups)
    if width % groups:
        raise ValueError("Qwen4 HC tensor width must be divisible by its group count")
    return width // groups


def _device(first: torch.Tensor, *others: torch.Tensor | None) -> None:
    if any(t is not None and t.device != first.device for t in others):
        raise ValueError("Qwen4 HC tensors must be on the same device")
    if not first.is_cuda or torch.version.hip is not None:
        raise RuntimeError("Qwen4 HyperConnection prefill requires NVIDIA CUDA")


def _norm_args(weight: torch.Tensor, width: int, group_width: int, eps: float) -> float:
    if not weight.is_contiguous() or weight.numel() not in (group_width, width):
        raise ValueError("Qwen4 HC norm weight must be contiguous and shared or per-branch")
    if weight.dtype not in _FLOAT_DTYPES:
        raise ValueError("Qwen4 HC norm weight must be FP16, BF16 or FP32")
    if not isinstance(eps, Real) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Qwen4 HC eps must be a positive finite host float")
    return float(eps)


def _combine_args(residual, block_output, injection_logits, hc_count):
    _matrix(residual, "residual")
    _matrix(block_output, "block output")
    rows, width = residual.shape
    hc_dim = _group_width(width, hc_count)
    if block_output.shape != (rows, hc_dim):
        raise ValueError("Qwen4 HC block output must be [rows, hidden]")
    if injection_logits is not None:
        _matrix(injection_logits, "injection logits")
        if injection_logits.shape != (rows, hc_count):
            raise ValueError("Qwen4 HC injection logits must be [rows, branches]")
    return rows, hc_dim, 0 if injection_logits is None else injection_logits.stride(0)


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    """Per-stream RMSNorm with Gemma's (1 + weight) affine and one final cast."""
    _matrix(x, "input")
    rows, width = x.shape
    group_width = _group_width(width, num_groups)
    eps = _norm_args(weight, width, group_width, eps)
    _device(x, weight)
    y = x.new_empty(x.shape)
    if rows:
        with torch.cuda.device(x.device):
            _kernels()._grouped_gemma_rmsnorm_kernel[(rows * num_groups,)](
                x, weight, y, x.stride(0), y.stride(0), width, num_groups,
                W_SHARED=weight.numel() == group_width, EPS=eps, num_warps=_NUM_WARPS,
            )
    return y


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    """Apply SiLU to FP32(x) / hc_count, then return in the input dtype."""
    _matrix(x, "low-rank input")
    _positive_groups(hc_count)
    _device(x)
    rows, width = x.shape
    output = x.new_empty(x.shape)
    if rows:
        with torch.cuda.device(x.device):
            _kernels()._hc_silu_kernel[(rows,)](
                x, output, x.stride(0), output.stride(0), DIM=width, HC=hc_count,
                num_warps=_NUM_WARPS,
            )
    return output


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    """Average gated streams using already materialized (unscaled) gate logits."""
    _matrix(x, "input")
    _matrix(gate, "gate logits")
    if x.shape != gate.shape:
        raise ValueError("Qwen4 HC gate logits must match the input shape")
    rows, width = x.shape
    hc_dim = _group_width(width, hc_count)
    _device(x, gate)
    out = x.new_empty(rows, hc_dim)
    if rows:
        tiles = (hc_dim + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        with torch.cuda.device(x.device):
            _kernels()._hc_gate_mix_kernel[(rows, tiles)](
                x, gate, out, x.stride(0), gate.stride(0), out.stride(0),
                width, hc_count, _BLOCK_SIZE, num_warps=_NUM_WARPS,
            )
    return out


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    """Add block output to each stream, optionally weighted by 2*sigmoid(logits/HC)."""
    rows, hc_dim, stride_injection = _combine_args(residual, block_output, injection_logits, hc_count)
    _device(residual, block_output, injection_logits)
    out = residual.new_empty(residual.shape)
    if rows:
        tiles = (hc_dim + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        with torch.cuda.device(residual.device):
            _kernels()._hc_combine_kernel[(rows, tiles)](
                block_output, residual, injection_logits, out, block_output.stride(0),
                residual.stride(0), stride_injection, out.stride(0), hc_dim, hc_count,
                _BLOCK_SIZE, num_warps=_NUM_WARPS,
            )
    return out


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (combined, normalized); RMSNorm reads the rounded combine result."""
    rows, hc_dim, stride_injection = _combine_args(residual, block_output, injection_logits, hc_count)
    eps = _norm_args(norm_weight, residual.shape[1], hc_dim, eps)
    _device(residual, block_output, injection_logits, norm_weight)
    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    if rows:
        with torch.cuda.device(residual.device):
            _kernels()._hc_combine_norm_kernel[(rows * hc_count,)](
                block_output, residual, injection_logits, norm_weight, out, y,
                block_output.stride(0), residual.stride(0), stride_injection,
                out.stride(0), y.stride(0), hc_dim, hc_count,
                W_SHARED=norm_weight.numel() == hc_dim, EPS=eps, BLOCK_SIZE=_BLOCK_SIZE,
                num_warps=_NUM_WARPS,
            )
    return out, y
