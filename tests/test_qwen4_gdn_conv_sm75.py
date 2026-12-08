"""Launch, rounding, and cache checks for the single-lane SM75 prefill convolution.

Real kernel tests are opt-in: RELIC_TEST_QWEN4_GDN_CONV_SM75=1 for an SM75 GPU,
or TRITON_INTERPRET=1 for the CPU Triton interpreter.
"""

import contextlib
import os
import subprocess
import sys

import pytest
import torch

from relic_core.kernels import qwen4_gdn_conv_sm75 as conv


def _inputs(rows=65, channels=273, *, token_major_state=False):
    random = torch.Generator().manual_seed(327)
    packed = torch.randn((rows, channels + 31), generator=random).half()
    weight = torch.randn((channels, 1, 4), generator=random).half()
    state = torch.randn((1, channels, 3), generator=random).half()
    if token_major_state:
        state = state.transpose(1, 2).contiguous().transpose(1, 2)
    # QKV is a slice of a wider projection, with a nonzero storage offset.
    return packed[:, 3:3 + channels], weight, state


def _accumulator(qkv, weight, state, initial, *, round_products=True):
    history = state[0].T if initial else torch.zeros_like(state[0].T)
    windows = torch.cat((history, qkv)).unfold(0, 4, 1)
    products = windows.float() * weight[:, 0].float()
    if round_products:
        products = products.half().float()
    acc = torch.zeros_like(qkv, dtype=torch.float32)
    for tap in products.unbind(-1):
        acc = acc + tap
    return acc


def _silu(acc):
    return (acc / (1 + (-acc).exp())).half()


def _rounding_sentinels(qkv, weight, state):
    # Channel 0: first product rounds to match the negative second product.
    # Multiplying in FP32 or fusing multiply-add would leave a nonzero result.
    state[0, 0] = torch.tensor([1 + 2**-10, -(1 + 2**-9), 0])
    weight[0, 0] = torch.tensor([1 + 2**-10, 1, 1, 1])
    qkv[0, 0] = 0
    # Channel 1: the second tap is lost when added to the first, before tap
    # three cancels it. Reassociation would preserve the second tap.
    state[0, 1] = torch.tensor([32768, 2**-10, -32768])
    weight[1, 0] = 1
    qkv[0, 1] = 2**-8
    # Channel 2: rounding the FP32 sum to half before SiLU is observable.
    state[0, 2] = torch.tensor([0.5, 2**-12, 0])
    weight[2, 0] = 1
    qkv[0, 2] = 0


def test_oracle_distinguishes_product_accumulation_order_and_silu_rounding():
    qkv, weight, state = _inputs()
    _rounding_sentinels(qkv, weight, state)
    acc = _accumulator(qkv, weight, state, True)
    torch.testing.assert_close(acc[0, :3], torch.tensor([0, 2**-8, 0.5 + 2**-12]), atol=0, rtol=0)
    assert _accumulator(qkv, weight, state, True, round_products=False)[0, 0] == 2**-20
    grouped_channel_1 = torch.tensor(2**-8 + 2**-10)
    assert _silu(acc[0, 1]) != _silu(grouped_channel_1)
    assert _silu(acc[0, 2]).item() == 0.3115234375
    assert _silu(acc.half().float())[0, 2].item() == 0.311279296875


def test_import_is_lazy():
    subprocess.run([sys.executable, "-c", """
import sys
sys.modules['triton'] = None
from relic_core.kernels import qwen4_gdn_conv_sm75
assert 'relic_core.kernels.qwen4_gdn_conv_sm75_kernels' not in sys.modules
"""], check=True)


def test_contract_errors_precede_kernel_import(monkeypatch):
    qkv, weight, state = _inputs()
    monkeypatch.setattr(conv, "_kernel", lambda: pytest.fail("imported Triton"))
    with pytest.raises(RuntimeError, match="NVIDIA CUDA SM75"):
        conv.causal_conv_prefill(qkv, weight, state, has_initial_state=True)
    with pytest.raises(TypeError, match="Python bool"):
        conv.causal_conv_prefill(qkv, weight, state, has_initial_state=torch.tensor(True))
    with pytest.raises(ValueError, match="64–4096"):
        conv.causal_conv_prefill(qkv[:63], weight, state, has_initial_state=True)
    with pytest.raises(ValueError, match="64–4096"):
        conv.causal_conv_prefill(qkv[:1].expand(4097, -1), weight, state, has_initial_state=False)
    with pytest.raises(ValueError, match="forward-only"):
        conv.causal_conv_prefill(qkv.detach().requires_grad_(), weight, state, has_initial_state=False)
    with pytest.raises(ValueError, match="nonoverlapping rows"):
        conv.causal_conv_prefill(qkv[:1].expand(64, -1), weight, state, has_initial_state=False)
    with pytest.raises(ValueError, match="contiguous features"):
        conv.causal_conv_prefill(qkv[:, ::2], weight[::2], state[:, ::2], has_initial_state=True)
    with pytest.raises(ValueError, match="weight must be packed"):
        conv.causal_conv_prefill(qkv, weight[..., :3], state, has_initial_state=True)
    with pytest.raises(ValueError, match="conv_state must be packed"):
        conv.causal_conv_prefill(qkv, weight, state[:, :, :2], has_initial_state=True)
    with pytest.raises(ValueError, match="strided FP16"):
        conv.causal_conv_prefill(qkv, weight, state.float(), has_initial_state=True)
    contiguous = qkv.contiguous()
    with pytest.raises(ValueError, match="must not share storage"):
        conv.causal_conv_prefill(contiguous, weight, contiguous[:3].T[None], has_initial_state=True)


def test_launch_uses_pinned_geometry_and_projection_stride(monkeypatch):
    qkv, weight, state = _inputs(token_major_state=True)
    flags = []
    monkeypatch.setattr(conv, "_require_sm75", lambda _: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())

    class MockKernel:
        def __getitem__(self, grid):
            assert grid == (9, 2)  # ceil(65 / 8) x ceil(273 / 256)
            return self.run

        def run(self, x, w, state_arg, y, rows, initial, *strides, **meta):
            assert x is qkv and w is weight and state_arg is state
            assert rows == 65 and type(initial) is bool
            assert strides == (273, 304, 4, 1, 1, 273, 273)
            assert meta == dict(NP2_STATELEN=4, BLOCK_M=8, BLOCK_N=256, num_warps=4, num_stages=2)
            assert y.is_contiguous() and y.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            y.zero_()
            flags.append(initial)

    monkeypatch.setattr(conv, "_kernel", MockKernel)
    for initial in (False, True):
        result = conv.causal_conv_prefill(qkv, weight, state, has_initial_state=initial)
        assert result.shape == qkv.shape and result.dtype == torch.float16
    assert flags == [False, True]


@pytest.fixture(params=["interpret", "sm75"])
def target(request, monkeypatch):
    if request.param == "sm75":
        if os.getenv("RELIC_TEST_QWEN4_GDN_CONV_SM75") != "1":
            pytest.skip("set RELIC_TEST_QWEN4_GDN_CONV_SM75=1 for the SM75 kernel")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
            pytest.skip("requires CUDA SM75")
        return torch.device("cuda", torch.cuda.current_device())

    if os.getenv("TRITON_INTERPRET") != "1":
        pytest.skip("set TRITON_INTERPRET=1 for the CPU interpreter")
    pytest.importorskip("triton")
    np = pytest.importorskip("numpy")
    if np.lib.NumpyVersion(np.__version__) >= "2.4.0":
        pytest.skip("this Triton interpreter needs NumPy's pre-2.4 scalar array conversion")
    interpreter = conv._kernel()

    class InterpretedKernel:
        def __getitem__(self, grid):
            def run(x, w, state, out, rows, initial, *strides, **meta):
                # Triton 3.6's interpreter cannot wrap a Python bool as i1.
                interpreter[grid](x, w, state, out, rows, int(initial), *strides, **meta)

            return run

    monkeypatch.setattr(conv, "_require_sm75", lambda _: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(conv, "_kernel", InterpretedKernel)
    return torch.device("cpu")


def _assert_within_one_fp16_ulp(actual, expected):
    # CUDA's exp approximation may straddle a half rounding boundary.
    lower = torch.nextafter(expected, torch.full_like(expected, -torch.inf))
    upper = torch.nextafter(expected, torch.full_like(expected, torch.inf))
    assert ((actual >= lower) & (actual <= upper)).all()


@pytest.mark.parametrize("initial", [False, True])
def test_actual_kernel_padding_cache_and_rounding(target, initial):
    qkv, weight, state = _inputs(token_major_state=initial)
    _rounding_sentinels(qkv, weight, state)
    if not initial:
        state.fill_(float("nan"))  # a fresh prefill must not read stale state
    expected = _silu(_accumulator(qkv, weight, state, initial))
    qkv, weight, state = (x.to(target, copy=True) for x in (qkv, weight, state)) if target.type == "cuda" else (
        qkv, weight, state,
    )
    # to() may compact a non-dense padded view. Recreate it on the test device.
    if qkv.stride(0) != qkv.shape[1] + 31:
        padded = qkv.new_empty((qkv.shape[0], qkv.shape[1] + 31))
        padded[:, 3:3 + qkv.shape[1]].copy_(qkv)
        qkv = padded[:, 3:3 + qkv.shape[1]]
    original = qkv.clone()
    pointer = state.data_ptr()
    actual = conv.causal_conv_prefill(qkv, weight, state, has_initial_state=initial)
    assert actual.device == target and actual.is_contiguous() and actual.dtype == torch.float16
    assert state.data_ptr() == pointer and torch.equal(qkv, original)
    assert torch.equal(state, qkv[-3:].T[None])
    actual = actual.cpu()
    _assert_within_one_fp16_ulp(actual, expected)
    if initial:
        torch.testing.assert_close(actual[0, :3], expected[0, :3], atol=0, rtol=0)


def test_actual_kernel_reactivation_after_decode_compatible_state_update(target):
    source, weight, state = _inputs(rows=131)
    channels = source.shape[1]
    # Keep a padded QKV projection on-device without first compacting QKV.
    merged = torch.empty((131, channels + 31), dtype=torch.float16, device=target)
    qkv = merged[:, 3:3 + channels]
    qkv.copy_(source)
    weight, state = weight.to(target), state.to(target)
    whole_state = state.clone()
    whole = conv.causal_conv_prefill(qkv, weight, whole_state, has_initial_state=False)
    pointer = state.data_ptr()
    prefix = conv.causal_conv_prefill(qkv[:65], weight, state, has_initial_state=False)
    assert torch.equal(state, qkv[62:65].T[None])
    # Normal decode slides the same raw window by one token. Emulate only
    # this writeback, not decode's convolution or its rounding.
    state[:, :, :-1].copy_(state[:, :, 1:].clone())
    state[0, :, -1].copy_(qkv[65])
    suffix = conv.causal_conv_prefill(qkv[66:], weight, state, has_initial_state=True)
    torch.testing.assert_close(prefix, whole[:65], atol=0, rtol=0)
    torch.testing.assert_close(suffix, whole[66:], atol=0, rtol=0)
    assert state.data_ptr() == pointer and torch.equal(state, whole_state)
