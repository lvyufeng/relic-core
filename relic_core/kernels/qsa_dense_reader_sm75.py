"""Dense tensor-core QSA reader with true sparse membership, for SM75 prefill.

This reader replaces the sparse gather with two dense contractions over a
predecoded FP16 view of the whole live KV prefix, then scatters softmax
probabilities through the caller's own selected list. Membership therefore still
comes from the indexer: rows outside the selected set keep probability zero, and
the selected list is never replaced or inferred.

It is **not** numerically the pinned reader. The dense contractions accumulate in
FP32 and the softmax is taken over the gathered subset, so its rounding differs
from the reference reader's tile order. That is why it is opt-in and why its
tokens are audited rather than assumed equal.

Shape contract, asserted rather than adapted: this reader is built for the
Qwen4-35B-A3B TP2 prefill shapes measured in the paired study — 8 query heads of
256, one KV head of 256, `token_topk` 2051, and row counts in {64, 1984, 2048}.
Anything else raises instead of silently taking a different path.

**The caller owns the fallback.** An assertion here means the caller dispatched a shape
this reader was never measured on, and it must check the row count *before* choosing this
reader and keep the pinned sparse reader otherwise. A prompt one token short of 4096 gives
a last span of 1983 or 1981 rather than 1984; an earlier caller let that reach this
assertion and both TP ranks exited, which turned an ordinary long prompt into an HTTP 503.
A shape assertion is a programming error in the caller, never a user-facing failure.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .qsa_predecode_sm75 import predecode_prefix

__all__ = ["dense"]


@triton.jit
def _gather_softmax_scatter(score, prob, indices, counts, row0, pitch, cnt_pitch,
                            L: tl.constexpr, TOP: tl.constexpr, D: tl.constexpr, N: tl.constexpr):
    # Probabilities outside the actual selected set stay zero.
    rid = tl.program_id(0)
    r = row0 + rid // 8
    c = tl.arange(0, N)
    n = tl.load(counts + r * cnt_pitch)
    ids = tl.load(indices + r.to(tl.int64) * pitch + c, mask=(c < TOP) & (c < n), other=-1)
    ok = (ids >= 0) & (ids < L)
    x = tl.load(score + rid.to(tl.int64) * L + ids, mask=ok, other=-float('inf'))
    # Scaled-bit K is x/256, so the QK score is multiplied by 256/sqrt(D).
    x *= 16.0
    m = tl.max(x, axis=0)
    active = tl.sum(ok.to(tl.int32), axis=0) > 0
    x = tl.where(ok, tl.exp(x - tl.where(active, m, 0.)), 0.)
    z = tl.sum(x, axis=0)
    tl.store(prob + rid.to(tl.int64) * L + ids, x / tl.where(active, z, 1.), mask=ok)


@triton.jit
def _finish(pv, gate, out, row0, gs0, gs1, count: tl.constexpr, T: tl.constexpr):
    idx = tl.program_id(0) * T + tl.arange(0, T)
    r = idx // (8 * 256)
    h = (idx // 256) % 8
    d = idx % 256
    y = tl.load(pv + idx, mask=idx < count, other=0.) * 256.
    y = y.to(tl.float16).to(tl.float32)
    g = tl.load(gate + (r + row0).to(tl.int64) * gs0 + h * gs1 + d, mask=idx < count, other=0.).to(tl.float32)
    tl.store(out + row0.to(tl.int64) * (8 * 256) + idx, y * tl.sigmoid(g), mask=idx < count)


@torch.inference_mode()
def dense(q, key, value, ids, table, *, valid_counts, output_gate, k_scale, v_scale, **unused):
    """Read the selected KV rows through dense contractions.

    ``key``/``value`` are the raw E4M3 bytes of the live prefix; they are decoded
    with the reference's own internal FP16 representation by
    :func:`qsa_predecode_sm75.predecode_prefix`, keeping both x256 post-dot
    scales. ``ids`` and ``valid_counts`` are the indexer's output and are used
    as given.
    """
    rows = q.shape[0]
    L = key.shape[1]
    assert (rows in (64, 1984, 2048) and q.shape == (rows, 8, 256) and q.dtype == torch.float16
            and key.shape == (1, L, 1, 256) and key.dtype == torch.uint8
            and value.shape == key.shape and ids.shape == (rows, 2051)
            and valid_counts.shape == (rows,) and output_gate.shape == q.shape
            and k_scale == v_scale == 1.0 and table.shape == (1, 1)), (
        "the dense QSA reader is built for the measured Qwen4 TP2 prefill shapes only"
    )
    k, v = predecode_prefix(key, value, False)
    k = k.view(L, 256)
    v = v.view(L, 256)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    # One tile bounds the temporary score/probability memory at 128 rows.
    for a in range(0, rows, 128):
        tail = min(rows - a, 128)
        query = q[a:a + tail].reshape(-1, 256)
        score = torch.mm(query, k.T, out_dtype=torch.float32)
        prob = torch.zeros(score.shape, dtype=torch.float16, device=q.device)
        _gather_softmax_scatter[(tail * 8,)](
            score, prob, ids, valid_counts, a, ids.stride(0), valid_counts.stride(0),
            L, 2051, 256, 4096, num_warps=4)
        pv = torch.mm(prob, v, out_dtype=torch.float32)
        _finish[(triton.cdiv(pv.numel(), 256),)](
            pv, output_gate, out, a, output_gate.stride(0), output_gate.stride(1),
            pv.numel(), 256, num_warps=4)
    return out
