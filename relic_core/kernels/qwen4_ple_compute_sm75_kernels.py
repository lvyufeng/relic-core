# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified for relic-core: single-request SM75 prefill, no PDL or scheduler
# metadata, one always-valid state slot, and explicit row strides.
"""Qwen4 PLE compute from the pinned SM75 image (not hashing or lookup).

Installed source: /usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/common/ops/ple.py
SHA256: 7ba7049f04e5566449ee7088c04b80067a618f35630d8b0db32ffa16e038de6a
Image: vllm-2080ti:0.3.4-post1-vllm0.34.0
Image digest: sha256:70d49e19a084bf6c971dc4b43e92545914dc4abef9f935711044619fb2b4823d
Build: https://github.com/weicj/vLLM-2080Ti-Definitive/tree/a7009b18fedbe0bbe69ff560c27bd4fd005cd066
Upstream: https://github.com/vllm-project/vllm/blob/a289c722dd59a0e74bf77e005a7077676c320f5c/vllm/models/qwen4_exp/common/ops/ple.py
Ported regions of the installed source: gate 184–239, convolution 284–430,
and writeback 456–537. See LICENSE-APACHE for the license.
"""

import triton
import triton.language as tl


@triton.jit
def _ple_gate_kernel(
    key_ptr,
    value_ptr,
    hidden_ptr,
    nk_ptr,
    nq_ptr,
    ncw_ptr,
    gated_ptr,
    normed_ptr,
    key_rs,
    value_rs,
    hidden_rs,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    lanes = tl.arange(0, BLOCK_H)
    mask = lanes < H
    offs = s * H + lanes
    dtype: tl.constexpr = key_ptr.dtype.element_ty

    k = tl.load(key_ptr + t * key_rs + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.load(hidden_ptr + t * hidden_rs + offs, mask=mask, other=0.0).to(tl.float32)
    nk = tl.load(nk_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    nq = tl.load(nq_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Match eager materialization at each intermediate tensor boundary.
    k_n = (k * tl.rsqrt(tl.sum(k * k) / H + eps) * (1.0 + nk)).to(dtype)
    q_n = (q * tl.rsqrt(tl.sum(q * q) / H + eps) * (1.0 + nq)).to(dtype)
    products = (k_n.to(tl.float32) * q_n.to(tl.float32)).to(dtype)
    dot = tl.sum(products.to(tl.float32)).to(dtype).to(tl.float32)
    d = dot / tl.sqrt(float(H))
    d = d.to(dtype).to(tl.float32)
    sign = tl.where(d < 0, -1.0, 0.0)
    sign = tl.where(d > 0, 1.0, sign)
    magnitude = tl.sqrt(tl.maximum(tl.abs(d), 1e-6)).to(dtype)
    g = tl.sigmoid(sign * magnitude)
    g = g.to(dtype).to(tl.float32)

    v = tl.load(value_ptr + t * value_rs + lanes, mask=mask, other=0.0).to(tl.float32)
    gated = (g * v).to(dtype)
    gf = gated.to(tl.float32)
    ncw = tl.load(ncw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    normed = gf * tl.rsqrt(tl.sum(gf * gf) / H + eps) * (1.0 + ncw)

    tl.store(gated_ptr + t * HC * H + offs, gated, mask=mask)
    tl.store(normed_ptr + t * HC * H + offs, normed, mask=mask)


@triton.jit
def _ple_conv_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    x_rs,
    residual_rs,
    outer_rs,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
):
    t = tl.program_id(0)
    output_t = t.to(tl.int64)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    # Specialize MODE=prefill, HAS_INIT=True, q_start=0, j=t, slot_off=0.
    # All rows are real; conv_state's sole slot is intrinsically valid (unlike
    # upstream's reserved null slot 0). Its oldest sample is at offset zero.
    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = t + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.load(
            state_ptr + h + c_offs * state_cs,
            mask=c_mask & from_state,
            other=0.0,
        )
        input_t = (h - STATE_LEN).to(tl.int64)
        input_tap = tl.load(
            x_ptr + input_t * x_rs + c_offs,
            mask=c_mask & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(
            w_ptr + c_offs * KERNEL_SIZE + k,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    # F.conv1d materializes its output dtype before SiLU.
    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = y.to(residual_ptr.dtype.element_ty)
    residual = tl.load(
        residual_ptr + output_t * residual_rs + c_offs,
        mask=c_mask,
        other=0.0,
    )
    # First round gated + convolution to FP16, then add the outer residual.
    ple_output = (residual + conv_output).to(residual_ptr.dtype.element_ty)
    outer_residual = tl.load(
        outer_residual_ptr + output_t * outer_rs + c_offs,
        mask=c_mask,
        other=0.0,
    )
    ple_output = outer_residual.to(tl.float32) + ple_output.to(tl.float32)
    tl.store(residual_ptr + output_t * residual_rs + c_offs, ple_output, mask=c_mask)


# Separate launch: every prefill row must finish reading the old state first.
@triton.jit(do_not_specialize=["qlen"])
def _ple_conv_writeback_kernel(
    x_ptr,
    state_ptr,
    x_rs,
    state_cs,
    qlen,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
):
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    # Copy the final STATE_LEN columns of [old state | normalized inputs].
    # This forward in-place copy is safe for 0 < qlen < STATE_LEN: an old
    # source m = qlen + i is strictly newer than destination i.
    for i in tl.static_range(0, STATE_LEN):
        m = qlen + i
        from_state = m <= STATE_LEN - 1
        state_value = tl.load(
            state_ptr + m + c_offs * state_cs,
            mask=c_mask & from_state,
            other=0.0,
        )
        input_t = (m - STATE_LEN).to(tl.int64)
        input_value = tl.load(
            x_ptr + input_t * x_rs + c_offs,
            mask=c_mask & (~from_state),
            other=0.0,
        )
        value = tl.where(from_state, state_value, input_value)
        tl.store(state_ptr + i + c_offs * state_cs, value, mask=c_mask)
