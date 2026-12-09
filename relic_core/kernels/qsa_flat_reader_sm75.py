# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for relic-core: standalone launcher and SM75-only tuning table.
# For the exact image source and build provenance, see _qsa_sparse_paged_attention_kernels.py.
"""Standalone Qwen4 sparse paged GQA prefill; Torch and optional Triton only."""

from __future__ import annotations

import math
from numbers import Real

import torch


__all__ = ["qsa_sparse_paged_attention"]


def _select_config(
    num_rows: int, num_kv_heads: int, topk: int, is_fp8: bool
) -> tuple[int, int, int, int]:
    """Return (block_n, num_warps, num_tiles, num_splits) for SM75 prefill."""
    base_programs = num_rows * num_kv_heads
    # The image's _select_config, restricted to use_prefill_config and SM75.
    # N64 at D=256 exceeds Turing's 64 KiB shared-memory budget per CTA.
    block_n = 32
    if base_programs > 2048:
        target_splits, num_warps = 1, 2
        if is_fp8:
            block_n = 16
    elif base_programs <= 24:
        target_splits, num_warps = 64, 4
    elif base_programs <= 32:
        target_splits, num_warps = 16, 1
    elif base_programs <= 64:
        target_splits, num_warps = 8, 1
    elif base_programs <= 128:
        target_splits, num_warps = 4, 1
    elif base_programs <= 256:
        target_splits, num_warps = 8, 1
    elif base_programs <= 512:
        target_splits, num_warps = 4, 2
    else:
        target_splits, num_warps = 1, 2
    num_tiles = (topk + block_n - 1) // block_n
    return block_n, num_warps, num_tiles, min(target_splits, num_tiles)


def _host_scale(value: float | None, name: str) -> float:
    if not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"raw uint8 E4M3 requires a positive finite host float for {name}")
    return float(value)


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    output_gate: torch.Tensor | None = None,
    valid_counts: torch.Tensor | None = None,
    preserve_fp8_nan: bool = False,
    identity_owned: bool = False,
    trial_warps: int = 0,
    trial_stages: int = 2,
) -> torch.Tensor:
    """Run inference-only sparse GQA directly over the caller's paged cache.

    ``q`` and the returned tensor have shape ``[tokens, query_heads, head_dim]``
    and dtype FP16 or BF16. ``k_cache`` and ``v_cache`` have the same shape
    ``[blocks, page_size, kv_heads, head_dim]`` and the same dtype (FP16, BF16,
    or raw ``uint8`` E4M3). Contiguous groups of query heads share one KV head.
    Operands are narrowed to FP16 in registers for Turing tensor cores; the
    online softmax, accumulators and any split-K merge use FP32.

    ``logical_indices`` is int32 ``[tokens, topk]``: selected absolute token IDs
    within the request's logical cache, not offsets relative to a query chunk.
    For a selected ID ``i``, the kernel loads offset ``i % page_size`` from
    physical block ``block_table[request, i // page_size]``. ``block_table`` is
    int32 ``[requests, logical_pages]`` (or ``[logical_pages]`` for one request).
    ``token_to_req`` is int32 ``[tokens]`` or omitted for a single request.
    Negative IDs (including ``-1``), unmapped pages and invalid requests are
    ignored anywhere in a row; duplicate selections contribute repeatedly.
    No additional causal mask is applied. A row with no valid IDs yields zeros.

    Optional int32 ``valid_counts[t]`` is a prefix length, clamped to
    ``[0, topk]``; only the first that many selection columns may contribute.
    It can be a strided view of the upstream packed buffer's trailing count
    column if the selections are compacted. Without counts, the whole width is
    scanned: there is no extra packing, reduction, or device-to-host read.

    For raw E4M3, pass positive finite host ``k_scale`` and ``v_scale`` (one
    dequant scale per tensor, not CUDA tensors); omit them for FP16/BF16 caches.
    The attention scale is ``head_dim**-0.5``. BF16 inputs must stay within
    FP16 range. Inputs must otherwise be finite, except that for raw E4M3
    ``preserve_fp8_nan=True`` interprets 0x7f and 0xff as NaNs. A selected
    NaN key propagates to all output features of its query head group; a
    selected NaN value propagates to its output feature. Masked or unselected
    cache entries have no effect. This runs entirely in the existing kernels
    with no host read. The default retains the image's finite decode for
    these bytes (``+/-480`` before scaling).

    ``output_gate`` optionally multiplies the rounded attention output by its
    FP32 sigmoid, fused into the final store. It has Q's shape or is contiguous
    ``[tokens, query_heads * head_dim]``, with an FP16, BF16 or FP32 dtype.
    Optional ``out`` must match Q's shape, dtype and device and not overlap any
    input. All tensors must reside on the same NVIDIA CUDA device; inner
    dimensions must have unit stride, except the optional ``valid_counts`` view.
    The SM75 kernel requires a Triton build with Turing support.
    """
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA expects Q [tokens, heads, dim] and matching paged K/V")
    rows, query_heads, head_dim = q.shape
    blocks, page_size, kv_heads, cache_dim = k_cache.shape
    if not page_size or not kv_heads or not query_heads or query_heads % kv_heads:
        raise ValueError("QSA requires a positive page size and valid grouped-query heads")
    if head_dim != cache_dim or not 16 <= head_dim <= 256 or head_dim & (head_dim - 1):
        raise ValueError("QSA head_dim must match K/V and be a power of two from 16 to 256")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("QSA Q must be FP16 or BF16")
    if k_cache.dtype != v_cache.dtype or k_cache.dtype not in (
        torch.float16, torch.bfloat16, torch.uint8
    ):
        raise ValueError("QSA K/V must have the same dtype: FP16, BF16 or uint8 E4M3")
    is_fp8 = k_cache.dtype == torch.uint8
    if not isinstance(preserve_fp8_nan, bool):
        raise ValueError("QSA preserve_fp8_nan must be a host bool")
    if preserve_fp8_nan and not is_fp8:
        raise ValueError("QSA preserve_fp8_nan requires raw uint8 E4M3 caches")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != rows:
        raise ValueError("QSA logical_indices must be [tokens, topk]")
    if block_table.ndim == 1:
        block_table = block_table.unsqueeze(0)
    if block_table.ndim != 2 or not block_table.shape[0]:
        raise ValueError("QSA block_table must be [requests, logical_pages] or [logical_pages]")
    if logical_indices.dtype != torch.int32 or block_table.dtype != torch.int32:
        raise ValueError("QSA logical_indices and block_table must be int32")
    if token_to_req is None:
        if block_table.shape[0] != 1:
            raise ValueError("QSA token_to_req is required for multiple requests")
    elif (
        token_to_req.shape != (rows,)
        or token_to_req.dtype != torch.int32
        or token_to_req.stride(0) != 1
    ):
        raise ValueError("QSA token_to_req must be contiguous int32 [tokens]")
    if valid_counts is not None and (
        valid_counts.shape != (rows,) or valid_counts.dtype != torch.int32
    ):
        raise ValueError("QSA valid_counts must be int32 [tokens]")
    if not (
        q.stride(2) == k_cache.stride(3) == v_cache.stride(3)
        == logical_indices.stride(1) == block_table.stride(1) == 1
    ):
        raise ValueError("QSA requires unit inner strides for Q/K/V, indices and table")
    if output_gate is not None:
        if output_gate.shape == (rows, query_heads * head_dim) and output_gate.is_contiguous():
            output_gate = output_gate.view_as(q)
        if (
            output_gate.shape != q.shape
            or output_gate.stride(2) != 1
            or output_gate.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            raise ValueError("QSA output_gate must match Q's shape and have a unit inner stride")
    if out is not None and (out.shape != q.shape or out.dtype != q.dtype or out.stride(2) != 1):
        raise ValueError("QSA out must match Q's shape and dtype and have a unit inner stride")
    if any(
        t is not None and t.device != q.device
        for t in (k_cache, v_cache, logical_indices, block_table, token_to_req,
                  output_gate, valid_counts, out)
    ):
        raise ValueError("QSA tensors must be on the same device")
    if not q.is_cuda or torch.version.hip is not None:
        raise RuntimeError("QSA sparse paged attention requires NVIDIA CUDA (SM75 or newer)")

    topk = logical_indices.shape[1]
    softmax_scale = head_dim**-0.5
    output_scale = 1.0
    if is_fp8:
        # The unchanged byte decoder returns x * 2^-8. Restore each scale
        # outside the dot products, without per-element multiplies.
        softmax_scale *= _host_scale(k_scale, "k_scale") * 256.0
        output_scale = _host_scale(v_scale, "v_scale") * 256.0
    elif k_scale is not None or v_scale is not None:
        raise ValueError("QSA dequantization scales apply only to raw uint8 E4M3 caches")

    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if not rows:
        return out
    if not topk or not blocks or not block_table.shape[1]:
        return out.zero_()

    try:
        from ._qsa_flat_reader_kernels import (
            _qsa_merge_splitk_kernel,
            _qsa_sparse_paged_gqa_splitk_kernel,
            triton,
        )
    except ModuleNotFoundError as exc:
        if exc.name == "triton":
            raise RuntimeError("QSA sparse paged attention requires Triton") from exc
        raise

    group_size = query_heads // kv_heads
    block_m = triton.next_power_of_2(group_size)
    block_n, partial_warps, num_tiles, num_splits = _select_config(rows, kv_heads, topk, is_fp8)
    if identity_owned and (blocks != 1 or block_table.shape != (1, 1) or token_to_req is not None):
        raise ValueError('identity fast path needs a single owned identity page')
    if trial_warps:
        assert trial_warps in (1, 2, 4, 8)
        partial_warps = trial_warps
    if num_splits == 1:
        # The compiled single-split path stores directly to out; no workspace.
        partial_output = partial_lse = out
    else:
        partial_output = torch.empty((num_splits, *q.shape), dtype=torch.float32, device=q.device)
        partial_lse = torch.empty(
            (num_splits, rows, query_heads), dtype=torch.float32, device=q.device
        )

    # Dummy pointers for absent arguments are never dereferenced; the branches
    # are constexpr-specialized, so there are no metadata setup launches.
    gate_view = q if output_gate is None else output_gate
    indices_metadata = logical_indices if valid_counts is None else valid_counts
    requests_metadata = logical_indices if token_to_req is None else token_to_req
    with torch.cuda.device(q.device):
        _qsa_sparse_paged_gqa_splitk_kernel[(rows, kv_heads, num_splits)](
            q,
            k_cache,
            v_cache,
            logical_indices,
            indices_metadata,
            block_table,
            requests_metadata,
            partial_output,
            partial_lse,
            out,
            softmax_scale,
            output_scale,
            gate_view,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            logical_indices.stride(0),
            indices_metadata.stride(0),
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            gate_view.stride(0),
            gate_view.stride(1),
            rows,
            blocks,
            block_table.shape[0],
            TOPK=topk,
            PAGE_SIZE=page_size,
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=query_heads,
            NUM_SPLITS=num_splits,
            FLAT_IDENTITY=identity_owned,
            HAS_COUNTS=valid_counts is not None,
            HAS_REQUESTS=token_to_req is not None,
            APPLY_GATE=output_gate is not None,
            PRESERVE_FP8_NAN=preserve_fp8_nan,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=partial_warps,
            num_stages=trial_stages,
        )
        if num_splits > 1:
            _qsa_merge_splitk_kernel[(rows, query_heads)](
                partial_output,
                partial_lse,
                out,
                gate_view,
                out.stride(0),
                out.stride(1),
                gate_view.stride(0),
                gate_view.stride(1),
                rows,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=query_heads,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                APPLY_GATE=output_gate is not None,
                PRESERVE_FP8_NAN=preserve_fp8_nan,
                num_warps=2,
                num_stages=1,
            )
    return out
