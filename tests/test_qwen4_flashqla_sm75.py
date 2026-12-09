"""Independent Torch oracle and opt-in CUDA SM75 checks for FlashQLA prefill."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from relic_core.kernels import qwen4_flashqla_sm75 as flashqla


def _case(dim, *, batch=1, tokens=13, hq=2, hv=6, dtype=torch.bfloat16):
    gen = torch.Generator().manual_seed(717 + dim)
    q = torch.randn(batch, tokens, hq, dim * 2, generator=gen).to(dtype)[..., ::2]
    k = torch.randn(batch, tokens, hq, dim, generator=gen).to(dtype)
    v = torch.randn(batch, tokens, hv, dim, generator=gen).to(dtype)
    g = -torch.rand(batch, tokens, hv, generator=gen) * 0.6
    beta = torch.rand(batch, hv, tokens, generator=gen).transpose(1, 2)
    state = torch.randn(batch, hv, dim, dim, generator=gen) * 0.06
    return q, k, v, g, beta, state


def _normalized_input(x):
    # Independent FP64 norm, then round to the source dtype before FP16.
    x64 = x.double()
    sum_sq = torch.linalg.vector_norm(x64, dim=-1, keepdim=True).square()
    return (x64 / (sum_sq + 1e-6).sqrt()).to(x.dtype)


def _rounded_input(x, normalize):
    return (_normalized_input(x) if normalize else x).half().double()


def _oracle(q, k, v, g, beta, state, *, normalize):
    """Serial matrix recurrence, storing state in [K, V] rather than [V, K]."""
    batch, tokens, hv, dim = v.shape
    groups = hv // q.shape[2]
    qd = _rounded_input(q, normalize).repeat_interleave(groups, dim=2)
    kd = _rounded_input(k, normalize).repeat_interleave(groups, dim=2)
    vd = v.half().double()
    decay = g.float().double().exp()
    beta = beta.float().double()
    state_dtype = torch.float32 if state is None else state.dtype
    s = (torch.zeros(batch, hv, dim, dim, dtype=torch.float64) if state is None
         else state.float().double().transpose(-1, -2))
    out = torch.empty_like(v)
    for t in range(tokens):
        q_t, k_t = qd[:, t, :, None, :], kd[:, t, :, None, :]
        prior = s * decay[:, t, :, None, None]
        surprise = (vd[:, t] - (k_t @ prior).squeeze(-2)) * beta[:, t, :, None]
        s = prior + k_t.transpose(-1, -2) @ surprise.unsqueeze(-2)
        out[:, t] = ((q_t @ s).squeeze(-2) / dim**0.5).half().to(v.dtype)
    return out, s.transpose(-1, -2).float().to(state_dtype)


def _first_output_case():
    # Non-symmetric carry in [V, K]. The first output must use both the
    # carried state and the same-token update; the second isolates layout.
    q = torch.zeros(1, 2, 1, 16, dtype=torch.float16)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    q[0, 0, 0, 3] = k[0, 0, 0, 3] = 1
    q[0, 1, 0, 1] = k[0, 1, 0, 4] = 1
    v[0, 0, 0, 7], v[0, 0, 0, 1] = 7, -3
    g = torch.tensor([[[0.5], [1.0]]]).log()
    beta = torch.tensor([[[0.25], [0.0]]])
    carry = torch.zeros(1, 1, 16, 16)
    carry[0, 0, 7, 3] = 6
    carry[0, 0, 1, 3] = 2
    carry[0, 0, 7, 1] = 10
    expected_out = torch.zeros_like(v)
    expected_out[0, :, 0, 7] = torch.tensor([1.0, 1.25])
    expected_carry = torch.zeros_like(carry)
    expected_carry[0, 0, 7, 3] = 4
    expected_carry[0, 0, 7, 1] = 5
    return (q, k, v, g, beta, carry), (expected_out, expected_carry)


def test_independent_oracle_matches_analytic_first_output_and_carry():
    args, (expected_out, expected_state) = _first_output_case()
    out, state = _oracle(*args, normalize=False)
    torch.testing.assert_close(out, expected_out, atol=0, rtol=0)
    torch.testing.assert_close(state, expected_state, atol=1e-7, rtol=0)


def test_import_does_not_probe_cuda_or_load_the_compiler():
    subprocess.run(
        [sys.executable, "-c", """
import builtins
import torch

original_import = builtins.__import__
def reject_compiler_import(name, *args, **kwargs):
    if name == 'torch.utils.cpp_extension':
        raise AssertionError('compiler imported before explicit request')
    return original_import(name, *args, **kwargs)
def reject_cuda(*args, **kwargs):
    raise AssertionError('CUDA queried before explicit request')
builtins.__import__ = reject_compiler_import
torch.cuda.is_available = reject_cuda
torch.cuda.get_device_capability = reject_cuda
from relic_core.kernels import qwen4_flashqla_sm75
assert qwen4_flashqla_sm75._EXTENSION is None
"""],
        check=True,
    )


def test_cpu_input_rejected_before_build(monkeypatch):
    def fail():
        pytest.fail("attempted to load the extension for CPU inputs")

    monkeypatch.setattr(flashqla, "load_flashqla_sm75", fail)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        flashqla.flashqla_legacy_chunk_gated_delta_rule(*_case(16))


def test_compile_cuts_only_sm75_and_does_not_modify_environment(monkeypatch):
    from torch.utils import cpp_extension

    calls = []
    result = SimpleNamespace(gdn_forward=object())

    def fake_load(**kwargs):
        calls.append(kwargs)
        return result

    monkeypatch.setattr(flashqla, "_EXTENSION", None)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(cpp_extension, "load", fake_load)
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.9")
    assert flashqla.load_flashqla_sm75() is result
    assert flashqla.load_flashqla_sm75() is result
    assert len(calls) == 1
    (call,) = calls
    assert call["extra_cuda_cflags"] == ["-O3", "-gencode=arch=compute_75,code=sm_75"]
    assert {os.path.basename(path) for path in call["sources"]} == {"bindings.cpp", "gdn_forward.cu"}
    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.9"


@pytest.mark.parametrize("normalize", [False, True])
def test_wrapper_casts_in_reference_order_before_launch(monkeypatch, normalize):
    # Only the native launch is mocked; check the actual wrapper's staging
    # against an independently expressed formula, including BF16 rounding.
    args = list(_case(32, tokens=3))
    args[0][0, 0].zero_()
    args[1][0, 0].mul_(2**-12)
    args[-1] = args[-1].bfloat16()
    q_orig, k_orig, v_orig, g_orig, beta_orig, state_orig = args
    q_cast = _rounded_input(q_orig, normalize).half()
    k_cast = _rounded_input(k_orig, normalize).half()
    if normalize:
        # This seed distinguishes normalization to BF16 then FP16 from an
        # implementation rounding only once directly from FP32 to FP16.
        assert not torch.equal(q_cast, _rounded_input(q_orig.float(), True).half())

    def fake_forward(q, k, v, g, beta, state, scale, offsets):
        for actual, expected in zip((q, k, v, g, beta, state), (
            q_cast, k_cast, v_orig.half(), g_orig.float(), beta_orig.float(), state_orig.float(),
        )):
            assert actual.is_contiguous()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert scale == 32**-0.5
        assert offsets is None
        return v, state

    monkeypatch.setattr(flashqla, "_validate_inputs", lambda *_: None)
    monkeypatch.setattr(flashqla, "load_flashqla_sm75", lambda: SimpleNamespace(gdn_forward=fake_forward))
    out, final = flashqla.flashqla_legacy_chunk_gated_delta_rule(
        *args, use_qk_l2norm_in_kernel=normalize,
    )
    torch.testing.assert_close(out, v_orig.half().to(v_orig.dtype), atol=0, rtol=0)
    torch.testing.assert_close(final, state_orig, atol=0, rtol=0)
    _, final = flashqla.flashqla_legacy_chunk_gated_delta_rule(
        *args, output_final_state=False, use_qk_l2norm_in_kernel=normalize,
    )
    assert final is None


@pytest.fixture(scope="module")
def sm75():
    if os.environ.get("RELIC_TEST_QWEN4_FLASHQLA_SM75") != "1":
        pytest.skip("set RELIC_TEST_QWEN4_FLASHQLA_SM75=1 to build and run on GPU")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("requires a CUDA SM75 device")
    flashqla.load_flashqla_sm75()
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("normalize", [False, True])
def test_sm75_first_output_uses_and_overwrites_carry(sm75, normalize):
    args, (expected_out, expected_state) = _first_output_case()
    gpu = [x.to(sm75) for x in args]
    if normalize:
        # One-hot Q/K become exactly unit vectors after normalization and the
        # output cast. Different unnormalized norms catch skipped prep.
        gpu[0].mul_(2)
        gpu[1].mul_(3)
    out, final = flashqla.flashqla_legacy_chunk_gated_delta_rule(
        *gpu, use_qk_l2norm_in_kernel=normalize,
    )
    assert final.data_ptr() == gpu[-1].data_ptr()
    # The scan uses CUDA __expf, so cancellation can leave a FP16 subnormal.
    torch.testing.assert_close(out.cpu(), expected_out, atol=1.2e-7, rtol=0)
    torch.testing.assert_close(gpu[-1].cpu(), expected_state, atol=1e-6, rtol=0)
    gpu[-1].copy_(args[-1])
    _, final = flashqla.flashqla_legacy_chunk_gated_delta_rule(
        *gpu, output_final_state=False, use_qk_l2norm_in_kernel=normalize,
    )
    assert final is None
    torch.testing.assert_close(gpu[-1].cpu(), expected_state, atol=1e-6, rtol=0)


@pytest.mark.parametrize("dim,dtype", [
    (16, torch.float16), (32, torch.bfloat16), (64, torch.float32),
    (128, torch.bfloat16), (128, torch.float16),
])
def test_sm75_dense_grouped_heads_against_sequential_oracle(sm75, dim, dtype):
    q, k, v, g, beta, state = _case(dim, batch=2, dtype=dtype)
    # Reproduce the image's pre-normalized route. Stage once on the CPU so
    # the scan comparison does not conflate FP16 ties in different norm reductions.
    args = _normalized_input(q), _normalized_input(k), v, g, beta, state
    expected_out, expected_state = _oracle(*args, normalize=False)
    out, state = flashqla.flashqla_legacy_chunk_gated_delta_rule(
        *(x.to(sm75) for x in args), use_qk_l2norm_in_kernel=False,
    )
    out_rtol = 8e-3 if dtype == torch.bfloat16 else 1.1e-3
    torch.testing.assert_close(out.cpu(), expected_out, atol=7e-5, rtol=out_rtol)
    torch.testing.assert_close(state.cpu(), expected_state, atol=3e-6, rtol=4e-5)


def test_sm75_fp32_carry_preserves_traced_4k_chunk_boundaries(sm75):
    # The real prefill trace processed 2048, then 256, then 1792 tokens. This
    # checks split continuity, not benchmark timing or model-level parity.
    q, k, v, g, beta, _ = _case(128, tokens=4096, hq=8, hv=16, dtype=torch.float16)
    data = tuple(x.to(sm75) for x in (_normalized_input(q), _normalized_input(k), v, g, beta))
    run = flashqla.flashqla_legacy_chunk_gated_delta_rule
    whole, whole_state = run(*data, use_qk_l2norm_in_kernel=False)
    pieces, carry, start = [], None, 0
    for end in (2048, 2304, 4096):
        piece, carry = run(
            *(x[:, start:end] for x in data), carry, use_qk_l2norm_in_kernel=False,
        )
        pieces.append(piece)
        start = end
    assert carry.dtype == torch.float32
    torch.testing.assert_close(torch.cat(pieces, dim=1), whole, atol=0, rtol=0)
    torch.testing.assert_close(carry, whole_state, atol=0, rtol=0)


def test_sm75_packed_varlen_preserves_independent_carries(sm75):
    data = _case(32, tokens=13)[:5]
    state = _case(32, batch=3)[-1].to(torch.bfloat16).transpose(-1, -2)
    packed_starts = [0, 4, 4, 13]
    want_outputs, want_states = [], []
    for i, (start, end) in enumerate(zip(packed_starts, packed_starts[1:])):
        o, s = _oracle(*(x[:, start:end] for x in data), state[i:i + 1], normalize=True)
        want_outputs.append(o)
        want_states.append(s)
    offsets = torch.tensor(packed_starts, device=sm75, dtype=torch.int32)
    state_input = state.to(sm75)
    out, final = flashqla.flashqla_legacy_chunk_gated_delta_rule(
        *(x.to(sm75) for x in data), state_input, cu_seqlens=offsets,
    )
    torch.testing.assert_close(out.cpu(), torch.cat(want_outputs, dim=1), atol=7e-5, rtol=8e-3)
    torch.testing.assert_close(final.cpu(), torch.cat(want_states), atol=5e-6, rtol=8e-3)
    torch.testing.assert_close(state_input.cpu(), state, atol=0, rtol=0)
    torch.testing.assert_close(final[1].cpu(), state[1], atol=0, rtol=0)


@pytest.mark.parametrize("offsets,match", [
    ([1, 4, 13], "start at 0"), ([0, 4, 12], "end at T"), ([0, 12, 3, 13], "nondecreasing"),
])
def test_sm75_invalid_packed_offsets_never_reach_device_scan(sm75, offsets, match):
    data = [x.to(sm75) for x in _case(16)[:5]]
    with pytest.raises(RuntimeError, match=match):
        flashqla.flashqla_legacy_chunk_gated_delta_rule(
            *data, cu_seqlens=torch.tensor(offsets, device=sm75, dtype=torch.int32),
            use_qk_l2norm_in_kernel=False,
        )
