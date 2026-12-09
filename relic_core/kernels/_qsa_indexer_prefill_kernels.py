# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for relic-core: single request, contiguous compressed cache, FP16
# tensor-core operands, and row metadata derived from the absolute past length.
"""Score and expand QSA indices for Turing prefill.

Derived from vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py (lines 112–277)
inside /usr/local/lib/python3.12/dist-packages in the image
vllm-2080ti:0.3.4-post1-vllm0.34.0.
Image digest: sha256:70d49e19a084bf6c971dc4b43e92545914dc4abef9f935711044619fb2b4823d
Source SHA256: 8c9b1d958193c074788078a34c3464f971585ea1350defd65e2f889f297fd584
Build: weicj/vLLM-2080Ti-Definitive v0.3.4-post1 (a7009b18fedbe0bbe69ff560c27bd4fd005cd066)
https://github.com/weicj/vLLM-2080Ti-Definitive/blob/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/docker/sm75/qwen4/qsa-sm75.patch
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_rows", "query_offset", "past_len"])
def _qsa_mqa_paged_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    logits_ptr,
    visible_blocks_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_token,
    logits_width,
    num_rows,
    query_offset,
    past_len,
    COMPRESS_RATIO: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    # One request and one contiguous logical prefix; no page table or explicit
    # position array is needed. num_rows and logits rows are local to the chunk.
    row_start = tl.program_id(0) * TILE_R
    rows = row_start + tl.arange(0, TILE_R)
    valid_rows = rows < num_rows
    visible = (past_len + query_offset + rows + 1) // COMPRESS_RATIO
    visible = tl.where(valid_rows, visible, 0)
    if tl.program_id(1) == 0:
        # Emit the exact per-row prefix lengths needed by persistent_topk.
        tl.store(visible_blocks_ptr + rows, visible, mask=valid_rows)
    max_visible = tl.max(visible, axis=0)
    k_tile_start = tl.program_id(1) * K_TILES
    if k_tile_start * BLOCK_N >= max_visible:
        return
    k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(logits_width, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
    q_row_offsets = m // NUM_HEADS_PADDED
    q_rows = row_start + q_row_offsets
    heads = m % NUM_HEADS_PADDED
    query = tl.load(
        q_ptr
        + (query_offset + q_rows[None, :]) * stride_q_row
        + heads[None, :] * stride_q_head
        + dims[:, None],
        mask=(heads[None, :] < NUM_HEADS)
        & (q_rows[None, :] < num_rows)
        & (dims[:, None] < HEAD_DIM),
        other=0.0,
    ).to(tl.float16)
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        keys = tl.load(
            k_cache_ptr + columns[:, None] * stride_cache_token + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float16)
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.reshape(scores, (BLOCK_N, TILE_R, NUM_HEADS_PADDED))
        score = tl.sum(tl.maximum(scores, 0.0), axis=2)
        store_mask = (
            valid_rows[None, :]
            & (columns[:, None] < visible[None, :])
            & (columns[:, None] < logits_width)
        )
        tl.store(
            logits_ptr + rows[None, :].to(tl.int64) * logits_width + columns[:, None],
            score,
            mask=store_mask,
        )


@triton.jit(do_not_specialize=["past_len"])
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    output_ptr,
    stride_blocks_row,
    stride_output_row,
    past_len,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    HAS_SELECTION: tl.constexpr,
    REFERENCE_SELECTION: tl.constexpr,
) -> None:
    OUTPUT_WIDTH: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = past_len + row
    visible_blocks = (query_position + 1) // COMPRESS_RATIO
    complete_blocks = tl.minimum(visible_blocks, BLOCK_TOPK)
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    if REFERENCE_SELECTION:
        # The native within-budget branch emits chronological group IDs. Like the
        # reference, consume that output too instead of rebuilding those IDs here.
        safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
        block = tl.load(block_indices_ptr + row.to(tl.int64) * stride_blocks_row + safe_rank,
                        mask=is_expanded, other=-1)
    elif HAS_SELECTION:
        safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
        selected = tl.load(
            block_indices_ptr + row.to(tl.int64) * stride_blocks_row + safe_rank,
            mask=is_expanded & (visible_blocks > BLOCK_TOPK),
            other=-1,
        )
        block = tl.where(visible_blocks > BLOCK_TOPK, selected, block_rank)
    else:
        # Native persistent_topk returns 0..visible_blocks-1 in this case.
        block = block_rank
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (columns < OUTPUT_WIDTH) & (is_expanded | is_tail) & (token >= 0)
    row_ptr = output_ptr + row.to(tl.int64) * stride_output_row
    tl.store(row_ptr + columns, tl.where(valid, token, -1), mask=columns < OUTPUT_WIDTH)
    # The final column is a count, not a selected token ID.
    if tl.program_id(1) == 0:
        tl.store(row_ptr + OUTPUT_WIDTH, expanded_count + tail_count)
