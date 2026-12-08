# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for relic-core: text positions only, a host-validated contiguous
# position specialization, and masked cache reads for arbitrary positions.
"""Pinned QSA Q/K RMSNorm, partial NeoX RoPE and gate copy for SM75.

Exact installed source (lines 16–136):
/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_qk_norm_rope.py
SHA256: 9b3cd5555142a76de9b9feea278e584d8b4720cd9627f5907bdf9b2b1a216533
Image: vllm-2080ti:0.3.4-post1-vllm0.34.0
Image digest: sha256:70d49e19a084bf6c971dc4b43e92545914dc4abef9f935711044619fb2b4823d
Build: https://github.com/weicj/vLLM-2080Ti-Definitive/tree/a7009b18fedbe0bbe69ff560c27bd4fd005cd066
Byte-identical upstream source:
https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_qk_norm_rope.py
See LICENSE-APACHE for the license.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["past_len", "num_cache_positions"])
def _fused_qk_rmsnorm_rope_gate_kernel(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    q_gate_stride_t,
    k_stride_t,
    q_out_stride_t,
    k_out_stride_t,
    gate_out_stride_t,
    cache_stride_p,
    positions_stride_t,
    past_len,
    num_cache_positions,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    eps: tl.constexpr,
    norm_beta: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    HAS_PASS: tl.constexpr,
    CONTIGUOUS_POSITIONS: tl.constexpr,
):
    # int64 so that token * stride does not overflow int32 for large batches.
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    is_k = head >= num_q_heads
    local_head = tl.where(is_k, head - num_q_heads, head)

    if is_k:
        in_base = k_ptr + token * k_stride_t + local_head * head_dim
        w_ptr = k_weight_ptr
        out_base = k_out_ptr + token * k_out_stride_t + local_head * head_dim
    else:
        in_base = q_gate_ptr + token * q_gate_stride_t + local_head * 2 * head_dim
        w_ptr = q_weight_ptr
        out_base = q_out_ptr + token * q_out_stride_t + local_head * head_dim

    # RMSNorm: variance over the full head_dim.
    head_offs = tl.arange(0, HEAD_BLOCK)
    head_mask = head_offs < head_dim
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / head_dim
    inv_rms = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32) + norm_beta
    # Materialize the normalized head in FP16 before applying RoPE.
    x_norm = (x * inv_rms * w).to(INPUT_DTYPE).to(tl.float32)

    if HAS_PASS:
        pass_mask = head_mask & (head_offs >= rotary_dim)
        tl.store(out_base + head_offs, x_norm, mask=pass_mask)

    # Retain the pinned narrow RoPE reload instead of changing the layout of
    # the full-head reduction above.
    rot_offs = tl.arange(0, ROT_HALF_BLOCK)
    rot_mask = rot_offs < half_rotary
    x_rot1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    x_rot2 = tl.load(in_base + half_rotary + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    w_rot1 = (
        tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32) + norm_beta
    )
    w_rot2 = (
        tl.load(w_ptr + half_rotary + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        + norm_beta
    )
    x_rot1 = (x_rot1 * inv_rms * w_rot1).to(INPUT_DTYPE).to(tl.float32)
    x_rot2 = (x_rot2 * inv_rms * w_rot2).to(INPUT_DTYPE).to(tl.float32)

    if CONTIGUOUS_POSITIONS:
        # The wrapper has already validated [past_len, past_len + T). There
        # is no device metadata read, position predicate, or extra launch.
        pos = past_len + token
        cache_mask = rot_mask
        cache_other: tl.constexpr = 0.0
    else:
        pos = tl.load(positions_ptr + token * positions_stride_t).to(tl.int64)
        in_range = (pos >= 0) & (pos < num_cache_positions)
        # Sanitize even before the address multiply: positions may be int64
        # extrema. An invalid row reports NaN only in Q/K rotary lanes.
        pos = tl.where(in_range, pos, 0)
        cache_mask = rot_mask & in_range
        cache_other: tl.constexpr = float("nan")
    cache_offset = pos * cache_stride_p
    cos = tl.load(
        cos_sin_cache_ptr + cache_offset + rot_offs, mask=cache_mask, other=cache_other
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_offset + half_rotary + rot_offs,
        mask=cache_mask,
        other=cache_other,
    ).to(tl.float32)

    o1 = x_rot1 * cos - x_rot2 * sin
    o2 = x_rot2 * cos + x_rot1 * sin
    tl.store(out_base + rot_offs, o1, mask=rot_mask)
    tl.store(out_base + half_rotary + rot_offs, o2, mask=rot_mask)

    if not is_k:
        gate_in_base = in_base + head_dim
        gate_out_base = gate_out_ptr + token * gate_out_stride_t + local_head * head_dim
        g = tl.load(gate_in_base + head_offs, mask=head_mask, other=0.0)
        tl.store(gate_out_base + head_offs, g, mask=head_mask)
