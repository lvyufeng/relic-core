# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for relic-core: standalone SM75 prefill over logical indices;
# added optional count/request metadata, gate and E4M3 NaN preservation, and
# FP16 dots for BF16 input.
"""Port of the sparse GQA kernels in the vllm-2080ti:0.3.4-post1-vllm0.34.0 image.

Exact source: /usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa.py
Image digest: sha256:70d49e19a084bf6c971dc4b43e92545914dc4abef9f935711044619fb2b4823d
Source SHA256: eb3f6ea18a276918a3ba7769e32a89c33e49914f5a5eb2cbcc5237097324d844
Build tag: weicj/vLLM-2080Ti-Definitive v0.3.4-post1 (a7009b18fedbe0bbe69ff560c27bd4fd005cd066)
https://github.com/weicj/vLLM-2080Ti-Definitive/blob/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/docker/sm75/qwen4/qsa-sm75.patch
The build patch above changes the indexer/warmup; the installed qsa.py is
canonical for the attention kernels. See LICENSE-APACHE for the license.
"""

import triton
import triton.language as tl


@triton.jit
def _maybe_dequant(tile, PRESERVE_FP8_NAN: tl.constexpr):
    if tile.dtype == tl.uint8:
        # e4m3 bytes below sm_89 (no Triton fp8e4nv pointer type): sign to bit
        # 15, exp+mantissa to bits 13..7 gives the fp16 of x * 2^-8. Exact for
        # every finite code; the two NaN codes decode to +-480 after the host
        # scale instead of NaN. Decodes four bytes per 32-bit register: the
        # rotate moves each byte's bits 6..1 to 5..0 and its bit 0 to bit 7 of
        # the byte below, lop3 restores the sign bits, prmt pairs high and low
        # bytes, and the mask clears the sign copy at bit 14 and bits 6..0.
        # pack=4 puts element k in byte k of $2 and half k of ($0, $1), the
        # same lane mapping as Triton's own sm<89 fp8 -> fp16 asm.
        decoded = tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b32 rot, high;
            shf.r.wrap.b32 rot, $2, $2, 1;
            lop3.b32 high, $2, rot, 0x80808080, 0xE4;
            prmt.b32 $0, rot, high, 0x5043;
            prmt.b32 $1, rot, high, 0x7261;
            and.b32 $0, $0, 0xBF80BF80;
            and.b32 $1, $1, 0xBF80BF80;
            }
            """,
            constraints="=r,=r,r",
            args=[tile],
            dtype=tl.float16,
            is_pure=True,
            pack=4,
        )
        if PRESERVE_FP8_NAN:
            is_nan = (tile & 0x7F) == 0x7F
            decoded = tl.where(is_nan, tl.full((), float("nan"), tl.float16), decoded)
        return decoded
    else:
        return tile


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    valid_counts_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_valid_counts,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    FLAT_IDENTITY: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
    HAS_REQUESTS: tl.constexpr,
    APPLY_GATE: tl.constexpr,
    PRESERVE_FP8_NAN: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if HAS_REQUESTS:
        request = tl.load(token_to_req_ptr + row)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
        valid_request = (request >= 0) & (request < num_requests)
    else:
        safe_request = 0
        valid_request = True

    if HAS_COUNTS:
        valid_count = tl.load(valid_counts_ptr + row * stride_valid_counts)
        valid_count = tl.minimum(tl.maximum(valid_count, 0), TOPK)
        tile_end = tl.minimum(NUM_TILES, tl.cdiv(valid_count, BLOCK_N))
    else:
        valid_count = TOPK
        tile_end = NUM_TILES

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    ).to(tl.float16)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    score_scale = softmax_scale * 1.4426950408889634

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < valid_count,
            other=-1,
        )
        if FLAT_IDENTITY:
            # Caller owns a single physical page at block zero. No divides,
            # table loads, or 64-bit block offsets; still mask every invalid ID.
            valid = (logical_token >= 0) & (logical_token < PAGE_SIZE)
            page_offset = tl.maximum(logical_token, 0)
            safe_page = tl.full((BLOCK_N,), 0, tl.int32)
        else:
            safe_token = tl.maximum(logical_token, 0)
            logical_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid = valid_request & (logical_token >= 0) & (logical_page < PAGE_TABLE_WIDTH)
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
            valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
            # physical_page * block stride can overflow int32 for large caches.
            safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        # Turing has FP16, not BF16, tensor cores. The E4M3 byte decode already
        # produces FP16; BF16 cache input narrows in registers, not in Torch.
        keys = _maybe_dequant(keys, PRESERVE_FP8_NAN).to(tl.float16)
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        # P <= 1 (online softmax), so FP16 has the range and its wider mantissa
        # makes it more accurate than BF16 for the PV dot.
        values = _maybe_dequant(values, PRESERVE_FP8_NAN).to(tl.float16)
        scores = tl.dot(query, keys)
        # For raw FP8 caches the K dequant scale is folded into softmax_scale.
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for FP16/BF16) into a
    # per-row reciprocal normalizer; the split-K LSE uses the unscaled one.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    if PRESERVE_FP8_NAN:
        # The default max reduction may ignore a NaN score, but its exp2 and
        # the FP32 probability sum still carry it. Don't mistake a NaN
        # normalizer for an empty selection (NaN > 0 is false).
        nan_scores = normalizer != normalizer
        normalized_output = tl.where(nan_scores[:, None], float("nan"), normalized_output)
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        if APPLY_GATE:
            # Preserve the unfused path's output rounding before applying the
            # gate in FP32, including when the external dtype is BF16.
            normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
            output_gate = tl.load(
                output_gate_ptr
                + row * stride_output_gate_row
                + (first_head + head_offsets[:, None]) * stride_output_gate_head
                + dim_offsets[None, :],
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
            normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        if PRESERVE_FP8_NAN:
            # A NaN LSE marks a poisoned split, distinct from -inf (empty).
            partial_lse = tl.where(nan_scores, float("nan"), partial_lse)
        partial_row = split_id.to(tl.int64) * num_rows + row
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    APPLY_GATE: tl.constexpr,
    PRESERVE_FP8_NAN: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    lse = tl.load(
        partial_lse_ptr + split_rows * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    if PRESERVE_FP8_NAN:
        nan_lse = lse != lse
        nan_scores = tl.sum(nan_lse.to(tl.int32), axis=0) != 0
        lse = tl.where(nan_lse, -float("inf"), lse)
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    if PRESERVE_FP8_NAN:
        # A NaN key in any split poisons the head even when every other split
        # is empty. NaN value features already propagate through the FP32 sum.
        merged = tl.where(nan_scores, float("nan"), merged)
    if APPLY_GATE:
        # Match the unfused path's rounded output before applying the gate.
        merged = merged.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + head * stride_output_gate_head
            + dim_offsets
        ).to(tl.float32)
        merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )
