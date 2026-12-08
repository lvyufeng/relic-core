# SPDX-License-Identifier: Apache-2.0
"""Predecode of the live Qwen4 TP2 KV prefix into FP16 on SM75.

This produces the reference's internal FP16 representation of raw E4M3 bytes. It is
**not** ordinary dequantization: the bytes are reinterpreted with the same bit
manipulation the pinned reader's packed SM75 path uses, so the caller must keep the
original FP8 launch configuration and both x256 post-dot scales. Nothing here keeps a
persistent shadow cache or any model state; the result is a scratch buffer for one call.

``PRESERVE_NAN`` is a separate switch because the default scaled representation decodes
the two NaN codes to finite values, and that is what the reference reader does.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["eligible", "predecode_prefix"]


@triton.jit
def _qsa_predecode_kv_sm75(key, value, out, k_pitch, v_pitch,
                           LIVE: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr,
                           PRESERVE_NAN: tl.constexpr):
    offs = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, dim = offs // D, offs % D
    mask = row < LIVE
    # Bit-for-bit scalar form of the packed SM75 _maybe_dequant PTX. Ordinary integer ops
    # suffice for this one linear pass over K and V; signed zeros and all subnormals
    # require no floating-point operations. The two NaN codes 0x7f and 0xff decode to the
    # finite +/-1.875 of the default scaled representation.
    for which in tl.static_range(2):
        if which == 0:
            raw = tl.load(key + row.to(tl.int64) * k_pitch + dim, mask=mask, other=0)
        else:
            raw = tl.load(value + row.to(tl.int64) * v_pitch + dim, mask=mask, other=0)
        bits = raw.to(tl.uint16)
        decoded = (((bits & 128) << 8) | ((bits & 127) << 7)).to(tl.uint16).to(tl.float16, bitcast=True)
        if PRESERVE_NAN:
            decoded = tl.where((raw & 127) == 127, tl.full((), float('nan'), tl.float16), decoded)
        tl.store(out + which * LIVE * D + offs, decoded, mask=mask)


def eligible(q, key, value, selected, block_table, token_to_req, mode):
    """Metadata-only cutset for the measured prefill spans; returns False rather than adapting.

    ``selected`` values and ``block_table`` are never inferred: a caller that cannot
    supply exactly the measured layout is told no, not served a different path.
    """
    if mode not in ('first', 'tail', 'both'):
        return False
    if q.ndim != 3 or q.shape[1:] != (8, 256) or q.dtype != torch.float16 or not q.is_cuda:
        return False
    rows = q.shape[0]
    if rows == 2048 and mode != 'tail':
        live = 2048
    elif rows == 1984 and mode != 'first':
        live = 4096
    else:
        return False
    if (key.shape != (1, live, 1, 256) or key.dtype != torch.uint8
            or value.shape != key.shape or value.dtype != torch.uint8 or key.stride(3) != 1
            or value.stride(3) != 1 or key.device != q.device or value.device != q.device
            or selected.shape != (rows, 2051) or block_table.numel() != 1 or token_to_req is not None):
        return False
    return torch.version.hip is None and torch.cuda.get_device_capability(q.device) == (7, 5)


def predecode_prefix(key, value, preserve_nan):
    """Decode the whole live prefix once, returning the K and V views in FP16.

    The result keeps the reference's scaled-bit representation, so a caller that dots
    against it must apply the same x256 factors the pinned reader applies.
    """
    live = key.shape[1]
    with torch.cuda.device(key.device):
        scratch = torch.empty((2, 1, live, 1, 256), dtype=torch.float16, device=key.device)
        _qsa_predecode_kv_sm75[(triton.cdiv(live * 256, 256),)](
            key, value, scratch, key.stride(1), value.stride(1), LIVE=live, D=256,
            TILE=256, PRESERVE_NAN=preserve_nan, num_warps=4, num_stages=1)
    return scratch.unbind(0)
