"""Independent Torch checks for the pinned SM75 HyperConnection prefill boundaries."""

import pytest
import torch

from relic_core.kernels.qwen4_hc_sm75 import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)


@pytest.fixture(scope="module")
def cuda():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("needs NVIDIA CUDA")
    if torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("needs SM75 or newer")
    pytest.importorskip("triton")
    return torch.device("cuda")


def _rms_fp32(x, weight, eps, branches):
    rows, width = x.shape
    h = width // branches
    streams = x.reshape(rows, branches, h).float()
    affine = weight.reshape(1, -1, h).float()
    scaled = streams / (streams.square().mean(dim=-1, keepdim=True) + eps).sqrt()
    return (scaled * (1 + affine)).reshape_as(x)


def _combine_fp32(residual, block_output, injection, branches):
    rows, hidden = block_output.shape
    scale = 1.0 if injection is None else 2 * (injection.float() / branches).sigmoid().unsqueeze(-1)
    return (residual.reshape(rows, branches, hidden).float() +
            block_output[:, None, :].float() * scale).reshape_as(residual)


def _padded(rows, columns, pad, generator, scale=1):
    return torch.randn((rows, columns + pad), generator=generator).half().mul_(scale)


def test_bad_layout_count_weight_and_cpu_rejected():
    x = torch.zeros(6, 28, dtype=torch.float16)
    with pytest.raises(ValueError, match="unit inner stride"):
        hc_silu(x[:, ::2], 4)
    with pytest.raises(ValueError, match="positive integer"):
        hc_silu(x, 0)
    with pytest.raises(ValueError, match="divisible"):
        hc_gate_mix(x, x, 3)
    with pytest.raises(ValueError, match="per-branch"):
        grouped_gemma_rmsnorm(x, x[0, :8], 1e-6, 4)
    with pytest.raises(ValueError, match="injection logits"):
        hc_combine(x, x[:, :7], x[:, :2], 4)
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA"):
        hc_combine_norm(x, x[:, :7], None, x[0, :7], 1e-6, 4)


@pytest.mark.parametrize("weight_shared,branches,h", [(True, 4, 2048), (False, 3, 519)])
def test_grouped_gemma_rmsnorm(cuda, weight_shared, branches, h):
    rows, eps = 11, 1e-6
    gen = torch.Generator().manual_seed(29)
    backing = _padded(rows, branches * h, 19, gen)
    x = backing[:, :branches * h]
    x[0, :h].zero_()  # One zero stream leaves the other streams untouched.
    weight = torch.randn(h if weight_shared else branches * h, generator=gen).half() * 0.25
    expected = _rms_fp32(x, weight, eps, branches).half()
    actual = grouped_gemma_rmsnorm(backing.to(cuda)[:, :branches * h], weight.to(cuda), eps, branches).cpu()
    assert actual.shape == x.shape and actual.dtype == x.dtype
    torch.testing.assert_close(actual, expected, rtol=1.1e-3, atol=1e-5)
    assert not actual[0, :h].count_nonzero()


def test_hc_silu_reads_a_split_projection_view(cuda):
    rows, rank, branches = 19, 320, 4
    gen = torch.Generator().manual_seed(63)
    # A slice of the padded, merged low-rank + injection GEMM result.
    projection = _padded(rows, rank, 16, gen, scale=10)
    expected = torch.nn.functional.silu(projection[:, :rank].float() / branches).half()
    actual = hc_silu(projection.to(cuda)[:, :rank], branches).cpu()
    torch.testing.assert_close(actual, expected, rtol=1.1e-3, atol=1e-5)


def test_hc_gate_mix_uses_unscaled_logits_and_hidden_tail(cuda):
    rows, branches, h = 17, 4, 531
    gen = torch.Generator().manual_seed(110)
    x = _padded(rows, branches * h, 4, gen)
    gate = _padded(rows, branches * h, 11, gen, scale=3)
    x[0, :branches * h].fill_(1)
    gate[0, :branches * h].fill_(4)
    x_view, gate_view = x[:, :branches * h], gate[:, :branches * h]
    expected = (
        x_view.reshape(rows, branches, h).float() *
        gate_view.reshape(rows, branches, h).float().sigmoid()
    ).mean(dim=1).half()
    actual = hc_gate_mix(x.to(cuda)[:, :branches * h], gate.to(cuda)[:, :branches * h], branches).cpu()
    assert actual.shape == (rows, h)
    torch.testing.assert_close(actual, expected, rtol=1.1e-3, atol=2e-5)
    assert (actual[0] > 0.97).all()  # sigmoid(4), not sigmoid(4 / HC).


@pytest.mark.parametrize("with_injection,weight_shared,branches,h", [
    (False, True, 4, 2048), (True, False, 4, 2048), (True, True, 3, 519),
])
def test_combine_and_fused_norm_against_rounded_torch_oracle(cuda, with_injection, weight_shared, branches, h):
    rows, eps = 13, 1e-6
    gen = torch.Generator().manual_seed(101)
    residual = _padded(rows, branches * h, 8, gen, scale=2)
    block = _padded(rows, h, 11, gen)
    lowrank = 320
    projection = _padded(rows, lowrank + branches, 12, gen, scale=5)
    injection = projection[:, lowrank:lowrank + branches] if with_injection else None
    weight = torch.randn(h if weight_shared else branches * h, generator=gen).half() * 0.3
    expected_combine = _combine_fp32(residual[:, :branches * h], block[:, :h], injection, branches).half()
    expected_norm = _rms_fp32(expected_combine, weight, eps, branches).half()
    args = (residual.to(cuda)[:, :branches * h], block.to(cuda)[:, :h],
            projection.to(cuda)[:, lowrank:lowrank + branches] if with_injection else None)
    combined, normalized = hc_combine_norm(*args, weight.to(cuda), eps, branches)
    separate = hc_combine(*args, branches)
    torch.testing.assert_close(combined.cpu(), expected_combine, rtol=1.1e-3, atol=2e-5)
    torch.testing.assert_close(separate.cpu(), expected_combine, rtol=1.1e-3, atol=2e-5)
    torch.testing.assert_close(normalized.cpu(), expected_norm, rtol=1.4e-3, atol=2e-5)
    if not with_injection:
        assert torch.equal(combined.cpu(), expected_combine)  # FP32 add then one cast.


def test_combine_norm_really_narrows_before_norm(cuda):
    # x+0.00024 rounds back to x for most of this deliberately sensitive FP16
    # row. FP32 normalization directly after the add gives different half bits.
    h, branches, eps = 17, 4, 1e-6
    residual = torch.cat((torch.linspace(0.5, 2.0, h - 1), torch.tensor([0.1]))).repeat(1, branches).half()
    block = torch.tensor([0.00024, -0.00028], dtype=torch.float16).repeat(9)[:h].reshape(1, h)
    weight = torch.zeros(h, dtype=torch.float16)
    unrounded = _combine_fp32(residual, block, None, branches)
    expected = _rms_fp32(unrounded.half(), weight, eps, branches).half()
    broken = _rms_fp32(unrounded, weight, eps, branches).half()
    assert not torch.equal(expected, broken)
    actual_combined, actual_norm = hc_combine_norm(
        residual.to(cuda), block.to(cuda), None, weight.to(cuda), eps, branches,
    )
    assert torch.equal(actual_combined.cpu(), unrounded.half())
    assert torch.equal(actual_norm.cpu(), expected)


def test_empty_rows(cuda):
    x = torch.empty((0, 36), dtype=torch.float16, device=cuda)
    weight = torch.empty((9,), dtype=torch.float16, device=cuda)
    block = torch.empty((0, 9), dtype=torch.float16, device=cuda)
    assert grouped_gemma_rmsnorm(x, weight, 1e-6, 4).shape == (0, 36)
    assert hc_silu(x, 4).shape == (0, 36)
    assert hc_gate_mix(x, x, 4).shape == (0, 9)
    assert hc_combine(x, block, None, 4).shape == (0, 36)
    assert all(t.shape == (0, 36) for t in hc_combine_norm(x, block, None, weight, 1e-6, 4))
