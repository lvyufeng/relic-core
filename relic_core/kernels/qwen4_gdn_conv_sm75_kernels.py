# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao.
# Adapted from https://github.com/Dao-AILab/causal-conv1d/blob/main/causal_conv1d/causal_conv1d_interface.py
"""The pinned vLLM prefill convolution specialized to one lane and width four.

Source: installed vllm-2080ti:0.3.4-post1-vllm0.34.0 (manager commit
`a7009b18fedbe0bbe69ff560c27bd4fd005cd066`; vLLM base commit
`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`), in
`vllm/model_executor/layers/mamba/ops/causal_conv1d.py`, Git blob
`d440fd07bc43a34a4b365dbd08a753dd58a3b01e`, installed SHA-256
`e0561add6ebfe68827dfe3c1506e9960d1427d86a74f7dd52528c5f48d6db7e8`.

Relic changes: omit scheduler pointers, padding/cache indices, bias, other
widths, short-input writeback branches, and dependent launch. Read the
single lane's window directly and retain the SM75 CTA's K=4 operation order,
interior history loads, writeback barrier and fused SiLU expression.
"""

import triton
import triton.language as tl

# Causal-conv1d's original BSD 3-Clause License:
# Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


@triton.jit(do_not_specialize=["seqlen", "has_initial_state"])
def _causal_conv1d_fwd_kernel(
    x_ptr,
    w_ptr,
    conv_states_ptr,
    o_ptr,
    seqlen,
    has_initial_state,
    dim: tl.constexpr,
    stride_x_token: tl.int64,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_conv_state_dim: tl.constexpr,
    stride_conv_state_tok: tl.constexpr,
    stride_o_token: tl.int64,
    NP2_STATELEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # The single sequence has start index and state slot zero. The first
    # program in each feature stripe reads/writes that stripe's state.
    state_len: tl.constexpr = 3
    chunk_offset = tl.program_id(0)
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    token_offset = BLOCK_M * chunk_offset
    segment_len = min(BLOCK_M, seqlen - token_offset)
    x_base = x_ptr + idx_feats
    conv_states_base = conv_states_ptr + idx_feats * stride_conv_state_dim
    w_base = w_ptr + idx_feats * stride_w_dim
    mask_w = idx_feats < dim

    if chunk_offset == 0:
        if has_initial_state:
            prior_tokens = conv_states_base + (state_len - 1) * stride_conv_state_tok
            col2 = tl.load(prior_tokens, mask_w, 0.0)
            col1 = tl.load(prior_tokens - stride_conv_state_tok, mask_w, 0.0)
            col0 = tl.load(prior_tokens - 2 * stride_conv_state_tok, mask_w, 0.0)
        else:
            col0 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            col1 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            col2 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)

        # Prefill length is greater than the window width: save the final
        # three *raw* QKV rows after reading the preceding window.
        idx_tokens_last = (seqlen - state_len) + tl.arange(0, NP2_STATELEN)
        x_ptrs = x_ptr + (idx_tokens_last * stride_x_token)[:, None] + idx_feats[None, :]
        mask_x = (
            (idx_tokens_last >= 0)[:, None]
            & (idx_tokens_last < seqlen)[:, None]
            & (idx_feats < dim)[None, :]
        )
        loaded_x = tl.load(x_ptrs, mask_x, 0.0)
        idx_tokens_conv = tl.arange(0, NP2_STATELEN)
        conv_states_ptrs_target = (
            conv_states_base[None, :] + (idx_tokens_conv * stride_conv_state_tok)[:, None]
        )
        mask = (idx_tokens_conv < state_len)[:, None] & (idx_feats < dim)[None, :]
        tl.debug_barrier()  # Keep the reference load-before-write ordering.
        tl.store(conv_states_ptrs_target, loaded_x, mask)
    else:
        # Interior CTAs must read from the original QKV projection, not the
        # state being written by the first CTA or from activated outputs.
        prior_tokens = x_base + (token_offset - 1) * stride_x_token
        col2 = tl.load(prior_tokens, mask_w, 0.0, cache_modifier=".ca")
        col1 = tl.load(prior_tokens - stride_x_token, mask_w, 0.0, cache_modifier=".ca")
        col0 = tl.load(prior_tokens - 2 * stride_x_token, mask_w, 0.0, cache_modifier=".ca")

    acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)
    x_base_1d = x_base + token_offset * stride_x_token
    w_col0 = tl.load(w_base + (0 * stride_w_width), mask_w, other=0.0)
    w_col1 = tl.load(w_base + (1 * stride_w_width), mask_w, other=0.0)
    w_col2 = tl.load(w_base + (2 * stride_w_width), mask_w, other=0.0)
    w_col3 = tl.load(w_base + (3 * stride_w_width), mask_w, other=0.0)

    for idx_token in range(segment_len):
        acc = acc_preload
        matrix_w = w_col0
        matrix_x = col0
        for j in tl.static_range(4):
            if j == 1:
                matrix_w = w_col1
                matrix_x = col1
            elif j == 2:
                matrix_w = w_col2
                matrix_x = col2
            elif j == 3:
                matrix_w = w_col3
                x_ptrs_1d = x_base_1d + idx_token * stride_x_token
                matrix_x = tl.load(x_ptrs_1d, mask=mask_w)

            acc += matrix_x * matrix_w  # FP16 product, then FP32 addition.

        col0 = col1
        col1 = col2
        col2 = matrix_x
        acc = acc / (1 + tl.exp(-acc))
        mask_1d = (idx_token < segment_len) & (idx_feats < dim)
        o_ptrs = o_ptr + (token_offset + idx_token) * stride_o_token + idx_feats
        tl.store(o_ptrs, acc, mask=mask_1d)
