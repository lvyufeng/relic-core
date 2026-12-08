"""Standalone Marlin layout/oracle tests and explicitly opted-in SM75 kernel checks."""

import itertools
import os

import pytest
import torch

from relic_core.kernels import qwen4_marlin_sm75 as marlin


def _known_case():
    experts, hidden, inter = 2, 256, 128
    # Only K=0 is nonzero. Low nibble 0x3 is +1.5; the high nibble in byte 0
    # is -6, which must not contribute when X[K=1] is zero.
    gate_up = torch.zeros((experts, 2 * inter, hidden // 2), dtype=torch.uint8)
    gate_up[..., 0] = 0xF3
    down = torch.zeros((experts, hidden, inter // 2), dtype=torch.uint8)
    down[..., 0] = 0x01
    gate_s = torch.full((experts, 2 * inter, hidden // 16), 0x38, dtype=torch.uint8)
    down_s = torch.full((experts, hidden, inter // 16), 0x38, dtype=torch.uint8)
    # One out channel must be exactly zero after Marlin's subnormal handling.
    down_s[:, 0, 0] = 0x07
    gu_global = torch.tensor([[1., 1.], [.5, .5]], dtype=torch.float32)
    down_global = torch.tensor([.125, .25], dtype=torch.float32)
    x = torch.zeros((3, hidden), dtype=torch.float16)
    x[:, 0] = torch.tensor([1., -1., 2.])
    ids = torch.tensor([[0, 3], [3, 1], [1, -1]], dtype=torch.int64)
    weights = torch.tensor([[.25, .75], [.5, float('nan')], [float('nan'), float('nan')]])
    expert_map = torch.tensor([1, -1, -1, 0], dtype=torch.int32)
    return (x, gate_up, gate_s, gu_global, down, down_s, down_global, weights, ids, expert_map)


def test_scale_permutation_and_half_byte_encoding():
    # Independent scalar FP16 bit oracle for byte order. Transposed 8x8 columns
    # are additionally interleaved 0,2,1,3 before storing the encoded scale.
    import struct

    row = torch.arange(64, dtype=torch.uint8).repeat(2, 1, 1).transpose(-1, -2).contiguous()
    row = row.expand(2, 64, 3).contiguous()
    result = marlin._marlin_scale_bytes(row)
    expected = []
    order = [i + 8 * j for i in range(8) for j in range(8)]
    for k in range(0, 64, 4):
        for j in (0, 2, 1, 3):
            raw = order[k + j]
            exponent, mantissa = divmod(raw, 8)
            value = (1 + mantissa / 8) * (2 ** exponent) if exponent else 0
            bits, = struct.unpack('<H', struct.pack('<e', value))
            expected.append(((bits << 1) & 0xFFFF) >> 8)
    assert result.dtype is torch.uint8 and result.is_contiguous()
    assert result.shape == (2, 3, 64)
    assert all(values.tolist() == expected for values in result.view(-1, 64))


def test_reference_reads_original_nibbles_and_skips_foreign_nan_weights():
    x, gate_up, gscale, gg, down, dscale, dg, weights, ids, expert_map = _known_case()
    got = marlin.reference_nvfp4_moe(x, gate_up, gscale, gg, down, dscale, dg, weights, ids, expert_map)
    want = torch.zeros_like(x)
    for row, routes in enumerate((((1, .25), (0, .75)), ((0, .5),), ())):
        out = torch.zeros((), dtype=torch.float32)
        for expert, weight in routes:
            val = (x[row, 0].float() * (1.5 * gg[expert, 0])).half()
            silu = (val.float() / (1 + torch.exp(-val.float()))).half()
            mid = (silu * val).float()
            reduced = (mid * (0.5 / 128)).half() * (dg[expert] * 128 * weight).half()
            out += reduced.float()
        want[row, 1:] = out.half()
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_reject_unsupported_scale_values_and_equal_gate_contract(monkeypatch):
    monkeypatch.setattr(marlin, "load_extension", lambda: pytest.fail("CPU input tried to build CUDA"))
    args = list(_known_case())
    args[3][0, 1] = 2
    with pytest.raises(ValueError, match="equal gate and up"):
        marlin.reference_nvfp4_moe(*args)
    args[3][0, 1] = args[3][0, 0]
    args[2][0, 0, 0] = 0x7F
    with pytest.raises(ValueError, match="finite, nonnegative"):
        marlin.reference_nvfp4_moe(*args)
    with pytest.raises(ValueError, match="CUDA SM75"):
        marlin.prepare_nvfp4_moe(*args[1:7])


def _device():
    if os.environ.get("RELIC_TEST_QWEN4_MARLIN_SM75") != "1":
        pytest.skip("set RELIC_TEST_QWEN4_MARLIN_SM75=1 to build and run on GPU")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("CUDA SM75 required")
    return torch.device("cuda", torch.cuda.current_device())


def test_sm75_known_masked_case():
    device = _device()
    case = _known_case()
    want = marlin.reference_nvfp4_moe(*case)
    x, gu, gs, gg, dn, ds, dg, w, ids, emap = (t.to(device) for t in case)
    packed = marlin.prepare_nvfp4_moe(gu, gs, gg, dn, ds, dg)
    got = marlin.nvfp4_moe_forward(x, packed, w, ids, emap)
    torch.testing.assert_close(got.cpu(), want, rtol=2e-3, atol=2e-4)
    assert not got[-1].any().item()
    assert (got[:, 0] == 0).all().item()
    all_foreign = marlin.nvfp4_moe_forward(x, packed, w, torch.full_like(ids, -1), emap)
    assert not all_foreign.any().item()


@pytest.mark.parametrize("experts,inter,rows", [(64, 256, 64), (16, 512, 257)])
def test_sm75_random_routes_exercise_both_traced_tiles(experts, inter, rows):
    device = _device()
    torch.manual_seed(417)
    hidden = 256
    gu = torch.randint(0, 256, (experts, 2 * inter, hidden // 2), dtype=torch.uint8)
    gs = torch.randint(0, 64, (experts, 2 * inter, hidden // 16), dtype=torch.uint8)
    gg = (torch.rand(experts) + .5) / 32
    dn = torch.randint(0, 256, (experts, hidden, inter // 2), dtype=torch.uint8)
    ds = torch.randint(0, 64, (experts, hidden, inter // 16), dtype=torch.uint8)
    dg = (torch.rand(experts) + .5) / 32
    x = (torch.randn(rows, hidden) / 8).half()
    ids = torch.randint(0, experts, (rows, 8), dtype=torch.int32)
    w = torch.rand(rows, 8).softmax(dim=-1)
    want = marlin.reference_nvfp4_moe(x, gu, gs, gg, dn, ds, dg, w, ids)
    packed = marlin.prepare_nvfp4_moe(*(t.to(device) for t in (gu, gs, gg, dn, ds, dg)))
    got = marlin.nvfp4_moe_forward(x.to(device), packed, w.to(device), ids.to(device)).cpu()
    torch.testing.assert_close(got, want, rtol=3e-3, atol=4e-4)
