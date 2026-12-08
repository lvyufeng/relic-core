"""Independent Torch oracles for pinned SM75 PLE gate and convolution."""

import math

import pytest
import torch
import torch.nn.functional as F

from relic_core.kernels.qwen4_ple_compute_sm75 import ple_conv_prefill, ple_gate


@pytest.fixture(scope="module")
def cuda():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("needs NVIDIA CUDA")
    if torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("needs SM75 or newer")
    pytest.importorskip("triton")
    return torch.device("cuda")


def _gate_oracle(key, value, hidden, nk, nq, nc, eps):
    """Dense operations with explicit eager FP16 materialization boundaries."""
    rows, h = value.shape
    width = hidden.shape[1]
    groups = width // h

    def norm(x, weight):
        stream = x.reshape(rows, groups, h).float()
        denom = (stream.square().mean(dim=-1, keepdim=True) + eps).sqrt()
        return (stream / denom * (1 + weight.reshape(groups, h).float())).half()

    product = (norm(key, nk).float() * norm(hidden, nq).float()).half()
    dot = product.float().sum(dim=-1).half()
    score = (dot.float() * (1 / math.sqrt(h))).half()
    root = score.float().abs().clamp_min(1e-6).sqrt().half()
    gate = (score.sign().float() * root.float()).sigmoid().half()
    gated = (gate.float().unsqueeze(-1) * value.float().unsqueeze(1)).half().flatten(1)
    return gated, norm(gated, nc).flatten(1)


def _conv_oracle(normalized, gated, outer, state, weight, dilation):
    """Dense Torch depthwise cross-correlation over old history plus new rows."""
    channels, _, taps = weight.shape
    span = (taps - 1) * dilation
    history = torch.cat([state[..., :span], normalized.T.unsqueeze(0)], dim=-1)
    conv = F.conv1d(history.float(), weight.float(), dilation=dilation, groups=channels)
    conv = conv[0].T.half()
    activated = F.silu(conv.float()).half()
    inner = (gated.float() + activated.float()).half()
    output = (outer.float() + inner.float()).half()
    updated = state.clone()
    updated[..., :span] = history[..., history.shape[-1] - span:]
    return output, updated


def test_rejects_wrong_dtype_metadata_and_cpu_without_loading_triton():
    t = torch.empty((3, 8), dtype=torch.float16)
    value = t[:, :4]
    w = torch.empty(8, dtype=t.dtype)
    with pytest.raises(ValueError, match="unit inner stride"):
        ple_gate(t[:, ::2], value, t, w, w, w, 1e-6)
    with pytest.raises(ValueError, match=r"HC\*H elements"):
        ple_gate(t, value, t, w[:4], w, w, 1e-6)
    with pytest.raises(ValueError, match="positive finite host scalar"):
        ple_gate(t, value, t, w, w, w, torch.tensor(1e-6))
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA"):
        ple_gate(t, value, t, w, w, w, 1e-6)

    state = torch.empty((1, 8, 6), dtype=t.dtype)
    conv = torch.empty((8, 1, 4), dtype=t.dtype)
    with pytest.raises(ValueError, match="FP16"):
        ple_conv_prefill(t.float(), t, t, state, conv, 2)
    with pytest.raises(ValueError, match="nonoverlapping rows"):
        ple_conv_prefill(t, t[:1].expand_as(t), t, state, conv, 2)
    with pytest.raises(ValueError, match="positive host integer"):
        ple_conv_prefill(t, t, t, state, conv, torch.tensor(2))
    with pytest.raises(ValueError, match="W >= 9"):
        ple_conv_prefill(t, t, t, state, conv, 3)
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA"):
        ple_conv_prefill(t, t, t, state, conv, 2)


@pytest.mark.parametrize("rows,h,hc", [(13, 23, 3), (64, 2048, 4)])
def test_gate_merged_projection_row_strides_and_rounding(cuda, rows, h, hc):
    rng = torch.Generator().manual_seed(44)
    width, eps = hc * h, 1e-6
    merged = torch.randn(rows, width + h, generator=rng).half() * 0.8
    hidden_storage = torch.randn(rows, width + 8, generator=rng).half() * 0.9
    key, value = merged.split((width, h), dim=1)
    hidden = hidden_storage[:, :width]
    key[0].zero_()  # Exactly zero dot -> gate 0.5, even with magnitude clamp.
    hidden[1] = key[1]
    hidden[2] = -key[2]
    weights = [torch.randn(width, generator=rng).half() * 0.12 for _ in range(3)]
    expected = _gate_oracle(key, value, hidden, *weights, eps)

    key_dev, value_dev = merged.to(cuda).split((width, h), dim=1)
    gated, normalized = ple_gate(
        key_dev, value_dev, hidden_storage.to(cuda)[:, :width],
        *(w.to(cuda) for w in weights), eps,
    )
    assert gated.dtype == normalized.dtype == torch.float16
    assert gated.is_contiguous() and normalized.is_contiguous()
    torch.testing.assert_close(gated.cpu(), expected[0], atol=8e-5, rtol=0.0025)
    torch.testing.assert_close(normalized.cpu(), expected[1], atol=8e-5, rtol=0.003)
    assert torch.equal(gated[0].cpu(), (value[0] * 0.5).repeat(hc))


@pytest.mark.parametrize("dilation,chunks", [(1, (2, 13)), (3, (2, 5, 64)), (5, (8, 19))])
def test_conv_retains_old_suffix_on_short_chunk_and_appends_new(cuda, dilation, chunks):
    channels, taps = 519, 4  # Exercise masked channel tail after the first 512.
    span = (taps - 1) * dilation
    rng = torch.Generator().manual_seed(203)
    state = torch.zeros(1, channels, span + 2, dtype=torch.float16)
    state[..., -2:] = 37  # Capacity beyond the active window is inert.
    state_dev = state.to(cuda)
    weight = torch.randn(channels, 1, taps, generator=rng).half() * 0.2
    weight_dev = weight.to(cuda)
    for rows in chunks:
        storage_x = torch.randn(rows, channels + 8, generator=rng).half()
        storage_g = torch.randn(rows, channels + 4, generator=rng).half()
        storage_o = torch.randn(rows, channels + 2, generator=rng).half()
        expected, next_state = _conv_oracle(
            storage_x[:, :channels], storage_g[:, :channels], storage_o[:, :channels],
            state, weight, dilation,
        )
        x = storage_x.to(cuda)[:, :channels]
        backing_g = storage_g.to(cuda)
        g = backing_g[:, :channels]
        outer = storage_o.to(cuda)[:, :channels]
        actual = ple_conv_prefill(x, g, outer, state_dev, weight_dev, dilation)
        assert actual is g
        torch.testing.assert_close(actual.cpu(), expected, atol=0.002, rtol=0.0025)
        assert torch.equal(state_dev.cpu(), next_state)
        assert torch.equal(backing_g[:, channels:].cpu(), storage_g[:, channels:])
        state = next_state


def test_conv_rounds_inner_sum_before_outer_residual(cuda):
    # conv=0.015625 yields a small positive FP16 SiLU. The two rounded
    # residual additions differ from fusing all three operands in FP32.
    state = torch.empty((1, 1, 0), device=cuda, dtype=torch.float16)
    normalized = torch.tensor([[0.015625]], device=cuda, dtype=torch.float16)
    gated = torch.tensor([[1.0]], device=cuda, dtype=torch.float16)
    outer = torch.tensor([[-1.0]], device=cuda, dtype=torch.float16)
    weight = torch.ones((1, 1, 1), device=cuda, dtype=torch.float16)
    inner = (1 + F.silu(torch.tensor(0.015625)).half().float()).half().float()
    expected = (inner - 1).half()
    assert expected != F.silu(torch.tensor(0.015625)).half()
    assert ple_conv_prefill(normalized, gated, outer, state, weight, 3).cpu().item() == expected.item()


def test_empty_prefill_preserves_state(cuda):
    h, hc = 31, 4
    width = h * hc
    hidden = torch.empty(0, width, dtype=torch.float16, device=cuda)
    value = torch.empty(0, h, dtype=hidden.dtype, device=cuda)
    weights = torch.zeros(width, dtype=hidden.dtype, device=cuda)
    gated, norm = ple_gate(hidden, value, hidden, weights, weights, weights, 1e-6)
    state = torch.full((1, width, 3), 17, dtype=hidden.dtype, device=cuda)
    weight = torch.ones(width, 1, 2, dtype=hidden.dtype, device=cuda)
    assert ple_conv_prefill(norm, gated, hidden, state, weight, 3) is gated
    assert gated.shape == norm.shape == (0, width)
    assert torch.all(state == 17)
