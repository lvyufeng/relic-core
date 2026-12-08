# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Extracted from the installed vLLM v0.34.0 image; the two kernels are unchanged.
# See csrc/qwen4_ple_sm75/README.md for the exact sources and cutset.
"""Pinned vLLM Qwen4 n-gram hash and raw UVA lookup Triton kernels."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_tokens", "num_reqs", "binary_search_iters"])
def _ple_ngram_ids_kernel(
    input_ids_ptr,
    qsl_ptr,
    ctx_ptr,
    multipliers_ptr,
    sizes_ptr,
    offsets_ptr,
    out_ptr,
    num_tokens,
    num_reqs,
    eos_token_id,
    binary_search_iters,
    NGRAM_CONTEXT_LEN: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    NGRAM_HEADS: tl.constexpr = NGRAM_CONTEXT_LEN * HEADS_PER_NGRAM
    BLOCK_H: tl.constexpr = triton.next_power_of_2(NGRAM_HEADS)
    pid = tl.program_id(0)
    token_offsets = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = token_offsets < num_tokens

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # A flattened token offset does not identify its request when query chunks
    # have different lengths. Binary-search the request boundaries instead.
    p_lo = tl.full([BLOCK_T], 1, tl.int32)
    p_hi = tl.full([BLOCK_T], num_reqs + 1, tl.int32)
    for _ in range(binary_search_iters):
        mid = (p_lo + p_hi) // 2
        qmid = tl.load(qsl_ptr + mid, mask=token_mask & (mid <= num_reqs), other=0)
        pred = qmid <= token_offsets
        p_lo = tl.where(pred, mid + 1, p_lo)
        p_hi = tl.where(pred, p_hi, mid)
    req = tl.minimum(p_lo - 1, num_reqs - 1).to(tl.int64)
    request_start = tl.load(qsl_ptr + req, mask=token_mask, other=0)
    chunk_pos = token_offsets - request_start

    # Initialize every head with the current-token term.
    current_token = tl.load(input_ids_ptr + token_offsets, mask=token_mask, other=0).to(
        tl.int64
    )
    current_multiplier = tl.load(multipliers_ptr)
    mixed = current_token[:, None] * current_multiplier

    g = tl.arange(0, BLOCK_H)
    head_mask = g < NGRAM_HEADS
    ngram_order = g // HEADS_PER_NGRAM + 2

    # Walk predecessors from newest to oldest. At chunk boundaries they come
    # from ngram_context; otherwise they come from this step's input_ids.
    crossed = tl.zeros([BLOCK_T], tl.int1)
    for shift in tl.static_range(1, NGRAM_CONTEXT_LEN + 1):
        in_step = chunk_pos >= shift
        ctx_col = NGRAM_CONTEXT_LEN - shift + chunk_pos
        step_token = tl.load(
            input_ids_ptr + token_offsets - shift,
            mask=token_mask & in_step,
            other=0,
        )
        context_token = tl.load(
            ctx_ptr + req * NGRAM_CONTEXT_LEN + ctx_col,
            mask=token_mask & (~in_step),
            other=0,
        )
        candidate = tl.where(in_step, step_token, context_token).to(tl.int64)
        # Older positions remain behind the first EOS boundary.
        candidate = tl.where(crossed, eos_token_id, candidate)
        crossed = crossed | (candidate == eos_token_id)
        multiplier = tl.load(multipliers_ptr + shift)
        term = candidate[:, None] * multiplier
        mixed = mixed ^ tl.where((ngram_order > shift)[None, :], term, 0)

    # Map each hash into its embedding-table partition.
    sizes = tl.load(sizes_ptr + g, mask=head_mask, other=1)[None, :]
    head_offsets = tl.load(offsets_ptr + g, mask=head_mask, other=0)[None, :]
    # Hash products may overflow int64; preserve torch.remainder semantics.
    remainders = mixed % sizes
    remainders = tl.where(remainders < 0, remainders + sizes, remainders)
    ids = remainders + head_offsets
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(
        out_ptr + token_offsets[:, None] * NGRAM_HEADS + g[None, :],
        ids,
        mask=token_mask[:, None] & head_mask[None, :],
    )


@triton.jit
def _lookup_ple_embedding_from_pinned_kernel(
    weight_ptr: tl.pointer_type(tl.uint8),  # type: ignore[valid-type]
    ids_ptr,
    output_ptr: tl.pointer_type(tl.uint8),  # type: ignore[valid-type]
    row_bytes,
    tp_vocab_start,
    tp_vocab_end,
    BLOCK_D: tl.constexpr,
):
    """Copy TP-owned PLE rows as raw bytes from a CUDA view of pinned host memory.

    Byte pointers keep the storage dtype out of the kernel signature, so
    dtypes Triton cannot lower on the GPU (FP8 E4M3FN before SM89) still work.
    """
    row_id = tl.program_id(0).to(tl.int64)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    store_mask = offsets < row_bytes
    load_mask = store_mask & in_range
    values = tl.load(
        weight_ptr + local_idx * row_bytes + offsets,
        mask=load_mask,
        other=0,
    )
    tl.store(
        output_ptr + row_id * row_bytes + offsets,
        values,
        mask=store_mask,
    )
