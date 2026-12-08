"""Independent Torch and optional exact-reference checks for SM75 QSA RoPE."""

import hashlib
import importlib.util
import os
from pathlib import Path

import pytest
import torch

from relic_core.kernels.qwen4_qsa_rope_sm75 import fused_qk_rmsnorm_rope_gate


@pytest.fixture(scope="module")
def cuda():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("needs NVIDIA CUDA")
    if torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("needs SM75 or newer")
    pytest.importorskip("triton")
    return torch.device("cuda")


def _torch_oracle(q_gate, k, qw, kw, cache, positions, eps, hq, hk, dim, rotary, beta):
    """Full-head normalization, explicit FP16 boundary, then dense NeoX RoPE."""
    rows = q_gate.shape[0]
    q, gate = q_gate.reshape(rows, hq, 2, dim).unbind(dim=2)
    k = k.reshape(rows, hk, dim)
    valid = (positions >= 0) & (positions < cache.shape[0])
    cache_rows = cache[positions.masked_fill(~valid, 0).long()].float()
    cos, sin = cache_rows[:, None, :].chunk(2, dim=-1)

    def norm_rotate(value, weight):
        x = value.float()
        norm = x / (x.square().mean(dim=-1, keepdim=True) + eps).sqrt()
        rounded = (norm * (weight.float() + beta)).half()
        left, right = rounded[..., :rotary].float().chunk(2, dim=-1)
        rot = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
        rot[~valid] = float("nan")
        return torch.cat((rot.half(), rounded[..., rotary:]), dim=-1).flatten(1)

    return norm_rotate(q, qw), norm_rotate(k, kw), gate.flatten(1)


def _inputs(rows, hq, hk, dim, rotary, cache_rows, *, weight_dtype=torch.float16):
    gen = torch.Generator().manual_seed(103)
    widths = (2 * hq * dim, hk * dim, hk * dim)
    projection = torch.randn(rows, sum(widths), generator=gen).half() * 0.25
    qw = torch.randn(dim, generator=gen).to(weight_dtype) * 0.2
    kw = torch.randn(dim, generator=gen).to(weight_dtype) * 0.3
    theta = torch.randn(cache_rows, rotary // 2, generator=gen)
    cache = torch.cat((theta.cos(), theta.sin(), torch.zeros(cache_rows, 8)), dim=1).half()
    return projection, widths, qw, kw, cache


def test_invalid_metadata_rejected_before_importing_triton():
    projection, widths, qw, kw, cache = _inputs(3, 2, 1, 16, 8, 4)
    qg, k, _ = projection.split(widths, dim=1)
    cache = cache[:, :8]
    pos = torch.arange(3)

    def op(qg=qg, k=k, q_weight=qw, k_weight=kw, table=cache, pos=pos,
           eps=1e-6, hq=2, hk=1, dim=16, rotary=8, **kwds):
        return fused_qk_rmsnorm_rope_gate(
            qg, k, q_weight, k_weight, table, pos, eps, hq, hk, dim, rotary, **kwds,
        )

    with pytest.raises(ValueError, match="positive host integers"):
        op(hq=0)
    with pytest.raises(ValueError, match="rotary_dim must be even"):
        op(rotary=7)
    with pytest.raises(ValueError, match="q_gate.*unit inner stride"):
        op(qg=projection[:, ::2])
    with pytest.raises(ValueError, match="k must be .*unit inner stride"):
        op(k=k[:, :-1])
    with pytest.raises(ValueError, match="q_gate and k must be FP16"):
        op(k=k.bfloat16())
    with pytest.raises(ValueError, match="same dtype"):
        op(q_weight=qw.float())
    with pytest.raises(ValueError, match="cache must be"):
        op(table=cache[:, ::2])
    with pytest.raises(ValueError, match="at least one cache row"):
        op(table=cache[:0])
    with pytest.raises(ValueError, match="int32 or int64 text positions"):
        op(pos=pos.float())
    with pytest.raises(ValueError, match="int32 or int64 text positions"):
        op(pos=pos.reshape(1, -1).expand(3, -1))
    with pytest.raises(ValueError, match="exactly one position source"):
        op(contiguous_text_positions=(0, 3))
    with pytest.raises(ValueError, match="must be a host .* tuple"):
        op(pos=None, contiguous_text_positions=(torch.tensor(0), 3))
    for interval in ((-1, 3), (0, 2), (2, 3)):
        with pytest.raises(ValueError, match="position interval"):
            op(pos=None, contiguous_text_positions=interval)
    with pytest.raises(ValueError, match="positive finite host scalar"):
        op(eps=torch.tensor(1e-6))
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA"):
        op()


@pytest.mark.parametrize("rows,hq,hk,dim,rotary,beta,pos_dtype", [
    (64, 8, 1, 256, 64, 1.0, torch.int64),
    (5, 3, 2, 24, 14, 0.0, torch.int32),
    (6, 2, 1, 64, 64, 0.3, torch.int64),
])
def test_merged_strides_reference_math_and_text_interval(cuda, rows, hq, hk, dim, rotary, beta, pos_dtype):
    eps, past = 1e-6, 17
    proj, widths, qw, kw, cache_storage = _inputs(
        rows, hq, hk, dim, rotary, past + rows, weight_dtype=torch.float32 if beta == 0.0 else torch.float16,
    )
    qg, k, _ = proj.split(widths, dim=1)
    # Copy gates verbatim, including negative zero, rather than applying sigmoid.
    qg.view(torch.int16)[0, dim] = -32768
    cache = cache_storage[:, :rotary]
    pos_storage = torch.full((rows, 3), -99, dtype=pos_dtype)
    pos_storage[:, 1] = torch.arange(past, past + rows, dtype=pos_dtype)
    expected = _torch_oracle(qg, k, qw, kw, cache, pos_storage[:, 1], eps, hq, hk, dim, rotary, beta)

    qg_dev, k_dev, _ = proj.to(cuda).split(widths, dim=1)
    args = (qg_dev, k_dev, qw.to(cuda), kw.to(cuda), cache_storage.to(cuda)[:, :rotary])
    suffix = (eps, hq, hk, dim, rotary, beta)
    interval = fused_qk_rmsnorm_rope_gate(*args, None, *suffix, contiguous_text_positions=(past, rows))
    explicit = fused_qk_rmsnorm_rope_gate(*args, pos_storage.to(cuda)[:, 1], *suffix)
    for i, (a, b, ref) in enumerate(zip(interval, explicit, expected, strict=True)):
        assert a.dtype == b.dtype == torch.float16
        assert a.is_contiguous() and b.is_contiguous()
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
        if i == 2:
            assert torch.equal(a.cpu().view(torch.int16), ref.view(torch.int16))
        else:
            torch.testing.assert_close(a.cpu(), ref, atol=6e-4, rtol=0.0011)


def test_invalid_position_masks_cache_but_keeps_tail_and_gate(cuda):
    rows, hq, hk, dim, rotary, cache_len = 7, 2, 1, 16, 8, 11
    proj, widths, qw, kw, cache = _inputs(rows, hq, hk, dim, rotary, cache_len)
    qg, k, _ = proj.split(widths, dim=1)
    args = (qg, k, qw, kw, cache[:, :rotary])
    positions = torch.tensor([cache_len - 1, -1, 0, cache_len, 4, -2**63, 2**63 - 1])
    suffix = (1e-6, hq, hk, dim, rotary, 1.0)
    expected = _torch_oracle(*args, positions, *suffix)
    actual = fused_qk_rmsnorm_rope_gate(*(t.to(cuda) for t in args), positions.to(cuda), *suffix)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a.isnan().cpu(), b.isnan())
        torch.testing.assert_close(a.cpu(), b, atol=6e-4, rtol=0.0011, equal_nan=True)


def test_empty_call_returns_contiguous_shapes(cuda):
    qg = torch.empty(0, 64, dtype=torch.float16, device=cuda)
    k = torch.empty(0, 16, dtype=torch.float16, device=cuda)
    weight = torch.zeros(16, dtype=torch.float16, device=cuda)
    cache = torch.empty(0, 8, dtype=torch.float16, device=cuda)
    out = fused_qk_rmsnorm_rope_gate(qg, k, weight, weight, cache, None, 1e-6, 2, 1, 16, 8,
                                     contiguous_text_positions=(0, 0))
    assert [tuple(t.shape) for t in out] == [(0, 32), (0, 16), (0, 32)]
    assert all(t.is_contiguous() and t.dtype == torch.float16 for t in out)


def test_bitwise_against_pinned_triton_reference(cuda, tmp_path):
    # Optional on the target: point to the read-only image extract; never
    # import or install vLLM. Only the shim import is replaced.
    source_path = os.getenv("RELIC_TEST_QWEN4_QSA_ROPE_REFERENCE")
    if source_path is None:
        pytest.skip("set RELIC_TEST_QWEN4_QSA_ROPE_REFERENCE to the pinned source file")
    source = Path(source_path).read_bytes()
    assert hashlib.sha256(source).hexdigest() == "9b3cd5555142a76de9b9feea278e584d8b4720cd9627f5907bdf9b2b1a216533"
    staged = tmp_path / "_exact_qsa_rope_reference.py"
    staged.write_bytes(source.replace(b"from vllm.triton_utils import tl, triton",
                                       b"import triton\nimport triton.language as tl", 1))
    spec = importlib.util.spec_from_file_location("_exact_qsa_rope_reference", staged)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)

    rows, hq, hk, dim, rotary, past = 64, 8, 1, 256, 64, 99
    proj, widths, qw, kw, cache = _inputs(rows, hq, hk, dim, rotary, past + rows)
    qg, k, _ = proj.to(cuda).split(widths, dim=1)
    weights = (qw.to(cuda), kw.to(cuda))
    cache = cache.to(cuda)[:, :rotary]
    pos = torch.arange(past, past + rows, device=cuda)
    args, geometry = (qg, k, *weights, cache), (1e-6, hq, hk, dim, rotary)
    expected = ref.fused_qk_rmsnorm_rope_gate(*args, pos, *geometry, norm_beta=1.0)
    actual = fused_qk_rmsnorm_rope_gate(*args, None, *geometry, contiguous_text_positions=(past, rows))
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
