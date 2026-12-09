# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for relic-core: standalone FP16 text launcher and position bounds.
"""Standalone Qwen4 QSA FP16 RMSNorm + RoPE + gate prefill, without a KV writer.

See qwen4_qsa_rope_sm75_kernels.py for the pinned image and exact source.
Triton is loaded only on first nonempty CUDA use.
"""

from __future__ import annotations

import math
from numbers import Real

import torch


__all__ = ["fused_qk_rmsnorm_rope_gate"]


def _kernels():
    try:
        from . import qwen4_qsa_rope_sm75_kernels
    except ModuleNotFoundError as exc:
        if exc.name == "triton":
            raise RuntimeError("Qwen4 QSA RoPE requires Triton") from exc
        raise
    return qwen4_qsa_rope_sm75_kernels


def fused_qk_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor | None,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    norm_beta: float = 1.0,
    *,
    contiguous_text_positions: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run FP16 text Q/K head RMSNorm and partial NeoX RoPE in one launch.

    ``q_gate`` is ``[T, 2*Hq*D]`` in per-head ``[q | gate]`` order; ``k`` is
    ``[T, Hkv*D]``. Both have FP16 elements and unit inner strides (including
    merged projection views). ``q_weight`` and ``k_weight`` are ``[D]`` and
    use the same dtype; the affine is ``weight + norm_beta``. The packed cache
    is ``[P, rotary_dim]`` in ``[cos | sin]`` order with a unit inner stride.
    The weights and cache may be FP16 or FP32. RMSNorm uses all D features
    and rounds to FP16 before rotation of the first ``rotary_dim`` elements.

    Pass exactly one source of text positions. With int32/int64 CUDA
    ``positions[T]``, out-of-range entries produce NaNs in Q/K rotary lanes
    only; no cache access is attempted for those entries. For consecutive
    text positions use ``positions=None, contiguous_text_positions=(past_len,
    T)``. The host validates that interval against P, so this specialization
    does not read device position metadata or apply a dynamic bounds mask.

    Returns newly allocated contiguous FP16 ``(q, k, gate)`` with shapes
    ``[T,Hq*D]``, ``[T,Hkv*D]``, and ``[T,Hq*D]``. The gate is copied verbatim,
    not sigmoid-transformed. All tensors must be on the same NVIDIA device.
    """
    geometry = (num_q_heads, num_kv_heads, head_dim, rotary_dim)
    if any(type(value) is not int or value <= 0 for value in geometry):
        raise ValueError("Qwen4 QSA RoPE head counts and dimensions must be positive host integers")
    if rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("Qwen4 QSA RoPE rotary_dim must be even and <= head_dim")
    if head_dim > 2048:
        raise ValueError("Qwen4 QSA RoPE head_dim exceeds the 32-warp block limit")
    if num_q_heads + num_kv_heads > 65535:
        raise ValueError("Qwen4 QSA RoPE head count exceeds the launch grid limit")
    if not isinstance(eps, Real) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Qwen4 QSA RoPE eps must be a positive finite host scalar")
    if not isinstance(norm_beta, Real) or not math.isfinite(norm_beta):
        raise ValueError("Qwen4 QSA RoPE norm_beta must be a finite host scalar")

    q_width, k_width = num_q_heads * head_dim, num_kv_heads * head_dim
    if q_gate.ndim != 2 or q_gate.shape[1] != 2 * q_width or q_gate.stride(1) != 1:
        raise ValueError("Qwen4 QSA RoPE q_gate must be [T, 2*Hq*D] with unit inner stride")
    rows = q_gate.shape[0]
    if k.shape != (rows, k_width) or k.stride(1) != 1:
        raise ValueError("Qwen4 QSA RoPE k must be [T, Hkv*D] with unit inner stride")
    if q_gate.dtype != torch.float16 or k.dtype != torch.float16:
        raise ValueError("Qwen4 QSA RoPE q_gate and k must be FP16")
    for name, weight in (("q_weight", q_weight), ("k_weight", k_weight)):
        if weight.shape != (head_dim,) or weight.stride(0) != 1:
            raise ValueError(f"Qwen4 QSA RoPE {name} must be contiguous [head_dim]")
        if weight.dtype not in (torch.float16, torch.float32):
            raise ValueError(f"Qwen4 QSA RoPE {name} must be FP16 or FP32")
    if q_weight.dtype != k_weight.dtype:
        raise ValueError("Qwen4 QSA RoPE q_weight and k_weight must have the same dtype")
    if (cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != rotary_dim
            or cos_sin_cache.stride(1) != 1
            or cos_sin_cache.dtype not in (torch.float16, torch.float32)):
        raise ValueError("Qwen4 QSA RoPE cache must be FP16 or FP32 [P, rotary_dim] with unit inner stride")
    cache_rows = cos_sin_cache.shape[0]
    if rows and not cache_rows:
        raise ValueError("Qwen4 QSA RoPE needs at least one cache row for a nonempty input")

    past_len = 0
    if contiguous_text_positions is not None:
        if positions is not None:
            raise ValueError("Qwen4 QSA RoPE accepts exactly one position source")
        if (not isinstance(contiguous_text_positions, tuple) or len(contiguous_text_positions) != 2
                or any(type(value) is not int for value in contiguous_text_positions)):
            raise ValueError("Qwen4 QSA RoPE contiguous_text_positions must be a host (past_len, T) tuple")
        past_len, count = contiguous_text_positions
        if count != rows or past_len < 0 or past_len + count > cache_rows:
            raise ValueError("Qwen4 QSA RoPE contiguous position interval must match T and lie within the cache")
    elif (positions is None or positions.shape != (rows,)
          or positions.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Qwen4 QSA RoPE positions must be int32 or int64 text positions [T]")

    device = q_gate.device
    if any(t is not None and t.device != device for t in (k, q_weight, k_weight, cos_sin_cache, positions)):
        raise ValueError("Qwen4 QSA RoPE tensors must share one device")
    if not q_gate.is_cuda or torch.version.hip is not None:
        raise RuntimeError("Qwen4 QSA RoPE requires NVIDIA CUDA")

    q_out = q_gate.new_empty((rows, q_width))
    k_out = k.new_empty((rows, k_width))
    gate_out = q_gate.new_empty((rows, q_width))
    if rows:
        kernels = _kernels()
        half_rotary = rotary_dim // 2
        head_block = kernels.triton.next_power_of_2(head_dim)
        rot_half_block = kernels.triton.next_power_of_2(half_rotary)
        # A constexpr branch drops the dummy pointer completely for intervals.
        with torch.cuda.device(device):
            kernels._fused_qk_rmsnorm_rope_gate_kernel[(rows, num_q_heads + num_kv_heads)](
                q_gate, k, q_out, k_out, gate_out, q_weight, k_weight, cos_sin_cache, positions,
                q_gate.stride(0), k.stride(0), q_out.stride(0), k_out.stride(0), gate_out.stride(0),
                cos_sin_cache.stride(0), 0 if positions is None else positions.stride(0),
                past_len, cache_rows,
                num_q_heads, num_kv_heads, head_dim, rotary_dim, half_rotary, float(eps),
                norm_beta=float(norm_beta), INPUT_DTYPE=kernels.tl.float16, HEAD_BLOCK=head_block,
                ROT_HALF_BLOCK=rot_half_block, HAS_PASS=rotary_dim < head_dim,
                CONTIGUOUS_POSITIONS=positions is None,
                num_warps=max(1, head_block // 64), num_stages=2,
            )
    return q_out, k_out, gate_out
