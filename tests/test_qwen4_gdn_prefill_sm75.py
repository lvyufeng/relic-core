"""Launch-contract and independent numerical tests for Qwen4 GDN prefill."""

import contextlib
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from relic_core.kernels import qwen4_gdn_prefill_sm75 as gdn


def _prep_inputs(tokens, device="cpu"):
    gen = torch.Generator().manual_seed(56)
    # Match TP2 head counts; use a padded QKV row and merged [b,a] projection
    # views to exercise the upstream row-stride arguments directly.
    qkv_storage = torch.randn(tokens, 4096 + 32, generator=gen).to(device, torch.float16)
    conv = qkv_storage[:, 16:-16]
    ba = torch.randn(tokens, 32, generator=gen).to(device, torch.float16)
    b, a = ba.split(16, dim=1)
    a_log = torch.linspace(-0.5, 0.75, 16, device=device)
    bias = torch.linspace(0, 0.375, 16, device=device, dtype=torch.float16)
    if tokens:
        conv[0, :128] = 0
        conv[0, 8 * 128:9 * 128] = 2**-12
        a[0, :2] = a.new_tensor([-24, 21])
        b[0, :2] = b.new_tensor([-7, 7])
    return conv, a, b, a_log, bias


def _prep_oracle(conv, a, b, a_log, bias):
    tokens = conv.shape[0]
    q, k, v = (x.reshape(tokens, heads, 128) for x, heads in zip(
        conv.split((1024, 1024, 2048), dim=1), (8, 8, 16),
    ))

    def normalize(d):
        d = d.double()
        length = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
        return (d / (length.square() + 1e-6).sqrt()).half()

    # Stable Torch softplus is mathematically the same, but the pinned kernel's
    # log(1 + exp(x)) can round to 0 in FP32 on the extreme negative tail.
    g = -a_log.double().exp() * F.softplus(a.double() + bias.double(), threshold=20)
    beta = torch.special.expit(b.double())
    return normalize(q), normalize(k), v, g.float(), beta.float()


def _norm_oracle(x, z, weight, eps):
    x = x.double()
    length = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    normalized = x * math.sqrt(128) / (length.square() + 128 * eps).sqrt()
    return (normalized * weight.double() * torch.special.expit(z.double())).half()


def test_independent_oracles_on_known_rows():
    conv = torch.zeros(1, 4096, dtype=torch.float16)
    conv[0, 0] = 4
    conv[0, 1025] = -2
    conv[0, 2049] = 5
    a, b = torch.zeros(1, 16, dtype=torch.float16), torch.zeros(1, 16, dtype=torch.float16)
    q, k, v, g, beta = _prep_oracle(conv, a, b, torch.zeros(16), torch.zeros(16))
    assert q[0, 0, 0] == 1 and k[0, 0, 1] == -1 and v[0, 0, 1] == 5
    assert q.count_nonzero() == k.count_nonzero() == v.count_nonzero() == 1
    torch.testing.assert_close(g, torch.full_like(g, -math.log(2.0)))
    assert (beta == 0.5).all()

    x = torch.ones(2, 128, dtype=torch.float16)
    z = torch.zeros_like(x)
    z[1] = 5
    y = _norm_oracle(x, z, torch.full((128,), 2), 1e-6)
    # z=0 gives one-half gating, unlike SiLU; pre-gating would normalize it away.
    assert (y[0] == 1).all()
    assert ((1.98 < y[1]) & (y[1] < 2)).all()


def test_import_does_not_load_triton():
    subprocess.run([sys.executable, "-c", """
import sys
sys.modules['triton'] = None
from relic_core.kernels import qwen4_gdn_prefill_sm75
assert 'relic_core.kernels.qwen4_gdn_prefill_sm75_kernels' not in sys.modules
"""], check=True)


def test_cpu_unsupported_and_validation_precede_triton(monkeypatch):
    monkeypatch.setattr(gdn, "_kernels", lambda: pytest.fail("unexpected Triton import"))
    prep = _prep_inputs(1)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA SM75"):
        gdn.fused_post_conv_prep(*prep, 8)
    with pytest.raises(ValueError, match="contiguous features"):
        gdn.fused_post_conv_prep(prep[0][:, ::2], *prep[1:], 8)
    with pytest.raises(ValueError, match="a must be a 2D FP16 tensor"):
        gdn.fused_post_conv_prep(prep[0], prep[1].float(), *prep[2:], 8)
    x = torch.empty(1, 128, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA SM75"):
        gdn.gated_rms_norm(x, x, torch.ones(128))
    with pytest.raises(ValueError, match="must be a positive finite"):
        gdn.gated_rms_norm(x, x, torch.ones(128), float("nan"))
    with pytest.raises(ValueError, match="forward-only"):
        gdn.gated_rms_norm(x.requires_grad_(), x, torch.ones(128))


class _Launch:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def record(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
        return record


@pytest.fixture
def capture_launches(monkeypatch):
    prep, norm = _Launch(), _Launch()
    kernels = SimpleNamespace(_fused_post_conv_kernel=prep, layer_norm_fwd_kernel=norm)
    monkeypatch.setattr(gdn, "_kernels", lambda: kernels)
    monkeypatch.setattr(gdn, "_sm_count", lambda _: 68)
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    return prep.calls, norm.calls


@pytest.mark.parametrize("tokens", [256, 1792, 2048])
def test_traced_grids_flags_and_layouts(capture_launches, tokens):
    prep_calls, norm_calls = capture_launches
    conv, a, b, a_log, bias = _prep_inputs(tokens)
    q, k, v, g, beta = gdn.fused_post_conv_prep(conv, a, b, a_log, bias, 8)
    assert q.shape == k.shape == (tokens, 8, 128) and v.shape == (tokens, 16, 128)
    assert q.dtype == k.dtype == v.dtype == torch.float16
    assert g.shape == beta.shape == (tokens, 16) and g.dtype == beta.dtype == torch.float32
    assert all(t.is_contiguous() for t in (q, k, v, g, beta))
    (grid, args, kw), = prep_calls
    assert grid == (tokens // 16, 24) and not args
    assert kw["mixed_qkv_ptr"] is conv and kw["a_ptr"] is a and kw["b_ptr"] is b
    assert (kw["stride_x_tok"], kw["stride_a_tok"], kw["stride_b_tok"]) == (4128, 32, 32)
    assert {key: kw[key] for key in (
        "K", "V", "BK", "BV", "BLOCK_T", "APPLY_L2NORM", "L2NORM_EPS", "OUTPUT_G_EXP",
        "SOFTPLUS_THRESHOLD", "num_warps", "num_stages",
    )} == dict(K=128, V=128, BK=128, BV=128, BLOCK_T=16, APPLY_L2NORM=True,
              L2NORM_EPS=1e-6, OUTPUT_G_EXP=False, SOFTPLUS_THRESHOLD=20.0,
              num_warps=4, num_stages=2)

    rows = tokens * 16
    x = v.reshape(rows, 128)
    z = torch.empty(rows, 130, dtype=torch.float16)[:, :128]
    weight = torch.empty(256, dtype=torch.float16)[::2]
    out = gdn.gated_rms_norm(x, z, weight)
    (grid, args, kw), = norm_calls
    assert grid == (rows // 4, 1)
    assert args[0] is x and args[1] is out and args[2].is_contiguous() and args[3] is None
    assert args[4].is_contiguous() and args[5] is None
    assert args[6].shape == (rows,) and args[6].dtype == torch.float32
    assert args[7:] == (128, 128, 128, rows, 128, 1e-6)
    assert kw == dict(BLOCK_N=128, ROWS_PER_BLOCK=4, HAS_BIAS=False, HAS_Z=True,
                      NORM_BEFORE_GATE=True, IS_RMS_NORM=True, ACTIVATION="sigmoid", num_warps=1)
    assert out.shape == x.shape and out.dtype == x.dtype


def test_empty_calls_allocate_without_launch_and_row_selector_matches_source(capture_launches):
    prep_calls, norm_calls = capture_launches
    q, k, v, g, beta = gdn.fused_post_conv_prep(*_prep_inputs(0), 8)
    assert q.shape == k.shape == (0, 8, 128) and v.shape == (0, 16, 128)
    assert g.shape == beta.shape == (0, 16)
    x = torch.empty(0, 128, dtype=torch.float16)
    with torch.no_grad():
        assert gdn.gated_rms_norm(x, x, torch.ones(128, requires_grad=True)).shape == x.shape
    assert not prep_calls and not norm_calls
    assert [gdn._norm_rows_per_block(m, 68) for m in (1, 136, 137, 272, 273, 4096)] == [1, 1, 2, 2, 4, 4]


@pytest.fixture(scope="module")
def sm75():
    if os.environ.get("RELIC_TEST_QWEN4_GDN_PREFILL_SM75") != "1":
        pytest.skip("set RELIC_TEST_QWEN4_GDN_PREFILL_SM75=1 to run Triton kernels on GPU")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("requires a CUDA SM75 device")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("tokens", [33, 256, 1792, 2048])
def test_sm75_post_conv_prep_against_fp64_oracle(sm75, tokens):
    args = _prep_inputs(tokens, sm75)
    expected = _prep_oracle(*(x.cpu() for x in args))
    q, k, v, g, beta = gdn.fused_post_conv_prep(*args, 8)
    torch.testing.assert_close(q.cpu(), expected[0], atol=2e-5, rtol=1e-3)
    torch.testing.assert_close(k.cpu(), expected[1], atol=2e-5, rtol=1e-3)
    torch.testing.assert_close(v.cpu(), expected[2], atol=0, rtol=0)
    torch.testing.assert_close(g.cpu(), expected[3], atol=5e-7, rtol=2e-6)
    torch.testing.assert_close(beta.cpu(), expected[4], atol=4e-7, rtol=5e-7)
    assert g[0, 0].item() == 0.0  # Keep the pinned FP32 log(1 + exp(x)) behavior.
    assert beta[0, 1].item() != args[2][0, 1].sigmoid().float().item()
    assert not q[0, 0].count_nonzero().item()


@pytest.mark.parametrize("rows", [1, 4096, 28673, 32768])
def test_sm75_norm_first_then_sigmoid_gate_against_fp64_oracle(sm75, rows):
    gen = torch.Generator().manual_seed(122)
    x = torch.randn(rows, 128, generator=gen).half()
    z = torch.randn(rows, 128, generator=gen).half() * 3
    x[0].fill_(1)
    z[0].zero_()
    weight = torch.randn(128, generator=gen).half()
    expected = _norm_oracle(x, z, weight, 1e-6)
    y = gdn.gated_rms_norm(x.to(sm75), z.to(sm75), weight.to(sm75))
    assert y.dtype == torch.float16 and y.shape == x.shape
    torch.testing.assert_close(y.cpu(), expected, atol=6e-5, rtol=1.2e-3)
    torch.testing.assert_close(y[0].cpu(), weight * 0.5, atol=0, rtol=0)
