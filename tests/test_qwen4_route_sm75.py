"""Independent reference tests for the standalone Qwen4 SM75 router."""

import os
from types import SimpleNamespace

import pytest
import torch

from relic_core.kernels import qwen4_route_sm75 as router


def _orbit_reduce(values, combine):
    # Each lane's XOR butterfly has the same five levels. Retain every lane's
    # value rather than substituting torch.sum's unknown reduction topology.
    lanes = torch.arange(32)
    for mask in (16, 8, 4, 2, 1):
        values = combine(values, values[:, lanes ^ mask])
    return values


def _oracle(logits):
    """CPU FP32 arithmetic with the traced lane geometry; stable sort selects routes."""
    chunks = logits.float().reshape(-1, 32, 8)
    maxima = _orbit_reduce(chunks.nan_to_num(nan=float("-inf"), posinf=float("inf"),
                                              neginf=float("-inf")).amax(dim=-1), torch.maximum)
    exp = (chunks - maxima.unsqueeze(-1)).exp()
    local_sum = torch.zeros_like(exp[..., 0])
    for column in exp.unbind(dim=-1):
        local_sum = local_sum + column
    denominator = _orbit_reduce(local_sum, torch.add)
    probs = (exp * (1.0 / denominator).unsqueeze(-1)).reshape(-1, 256)
    probs = probs.nan_to_num(nan=0, posinf=0, neginf=0)
    # Independent stable sort gives the same tie ordering as repeated warp argmax.
    ids = probs.argsort(dim=-1, descending=True, stable=True)[:, :8]
    selected = probs.gather(-1, ids)
    mass = torch.zeros_like(selected[:, 0])
    for scores in selected.unbind(dim=-1):
        mass = mass + scores
    return selected * (1.0 / torch.where(mass > 0, mass, 1.0)).unsqueeze(-1), ids.int()


def _edge_cases():
    cases = torch.full((7, 256), -110.0, dtype=torch.float16)
    cases[0].fill_(1)  # Every lane, every element ties.
    ties = [6, 7, 8, 9, 30, 31, 32, 127, 128, 255]
    cases[1, ties] = 0.0
    cases[2, 200] = 0.0
    # All other probabilities have underflowed, including seven less negative
    # logits with larger IDs. Selecting eight logits *before* softmax is wrong.
    cases[2, 140:147] = -106.0
    cases[3, 55] = float("nan")
    cases[4].fill_(float("-inf"))
    cases[5, 100] = float("inf")
    cases[-1, :8] = torch.tensor([3, 3, 2, 2, 1, 0, -1, -2])
    expected_ids = torch.tensor([
        list(range(8)), ties[:8], [200, 0, 1, 2, 3, 4, 5, 6],
        list(range(8)), list(range(8)), list(range(8)), list(range(8)),
    ], dtype=torch.int32)
    return cases, expected_ids


def test_oracle_picks_stable_ids_even_after_underflow_or_nonfinite_inputs():
    logits, expected_ids = _edge_cases()
    weights, ids = _oracle(logits)
    torch.testing.assert_close(ids, expected_ids, atol=0, rtol=0)
    assert weights.dtype == torch.float32
    torch.testing.assert_close(weights[0], torch.full((8,), 1 / 8), atol=0, rtol=0)
    # Ten equally likely experts, then eight-way renormalization can round one
    # ULP below 1/8. Tied weights are equal to each other, not necessarily 1/8.
    torch.testing.assert_close(weights[1], weights[1, 0].expand(8), atol=0, rtol=0)
    torch.testing.assert_close(weights[1], torch.full((8,), 1 / 8), atol=8e-9, rtol=0)
    assert weights[2].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    assert weights[3:6].count_nonzero() == 0
    torch.testing.assert_close(weights[-1], logits[-1, :8].float().softmax(dim=0))


def test_cpu_input_is_rejected_before_build(monkeypatch):
    def fail():
        pytest.fail("attempted to build for CPU input")

    monkeypatch.setattr(router, "load_qwen4_route_sm75", fail)
    with pytest.raises(ValueError, match="CUDA logits"):
        router.qwen4_route_sm75(torch.empty(6, 256, dtype=torch.float16))


def test_loader_builds_only_sm75_and_caches(monkeypatch):
    from torch.utils import cpp_extension

    calls = []
    ext = SimpleNamespace(route=object())

    def load(**kwargs):
        calls.append(kwargs)
        return ext

    monkeypatch.setattr(router, "_EXTENSION", None)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(cpp_extension, "load", load)
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.9")
    assert router.load_qwen4_route_sm75() is router.load_qwen4_route_sm75() is ext
    (flags,) = calls
    assert flags["extra_cuda_cflags"] == ["-O3", "-gencode=arch=compute_75,code=sm_75"]
    assert {os.path.basename(p) for p in flags["sources"]} == {"bindings.cpp", "topk_softmax.cu"}
    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.9"


@pytest.mark.parametrize("layout", ["packed", "padded", "unaligned"])
def test_wrapper_passes_packed_aligned_half_in_reference_output_order(monkeypatch, layout):
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    if layout == "padded":
        logits = torch.arange(3 * 260, dtype=torch.float16).reshape(3, 260)[:, :256]
    elif layout == "unaligned":
        logits = torch.arange(3 * 256 + 1, dtype=torch.float16)[1:].view(3, 256)
        assert logits.is_contiguous() and logits.data_ptr() % 16 == 2
    else:
        logits = torch.arange(3 * 256, dtype=torch.float16).view(3, 256)
    weights = torch.empty(3, 8, dtype=torch.float32)
    ids = torch.empty(3, 8, dtype=torch.int32)

    def fake_route(x):
        assert x.data_ptr() % 16 == 0 and x.is_contiguous()
        assert (x.data_ptr() == logits.data_ptr()) == (layout == "packed")
        torch.testing.assert_close(x, logits, atol=0, rtol=0)
        return weights, ids

    monkeypatch.setattr(router, "load_qwen4_route_sm75", lambda: SimpleNamespace(route=fake_route))
    got_weights, got_ids = router.qwen4_route_sm75(logits)
    assert got_weights is weights and got_ids is ids


@pytest.fixture(scope="module")
def sm75():
    if os.environ.get("RELIC_TEST_QWEN4_ROUTE_SM75") != "1":
        pytest.skip("set RELIC_TEST_QWEN4_ROUTE_SM75=1 to build and run on GPU")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("requires a CUDA SM75 device")
    return torch.device("cuda", torch.cuda.current_device())


def test_sm75_route_exact_edge_ids_and_normalization(sm75):
    logits, expected_ids = _edge_cases()
    expected_weights, _ = _oracle(logits)
    weights, ids = router.qwen4_route_sm75(logits.to(sm75))
    torch.testing.assert_close(ids.cpu(), expected_ids, atol=0, rtol=0)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    torch.testing.assert_close(weights.cpu(), expected_weights, atol=6e-8, rtol=5e-7)
    # Uniform, all-zero invalid, and a single surviving probability are exact.
    torch.testing.assert_close(weights[:1].cpu(), expected_weights[:1], atol=0, rtol=0)
    torch.testing.assert_close(weights[2:6].cpu(), expected_weights[2:6], atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [256, 1792, 2048])
def test_sm75_route_traced_batch_sizes_match_cpu_oracle(sm75, tokens):
    gen = torch.Generator().manual_seed(17 + tokens)
    logits = (torch.randn(tokens, 256, generator=gen) * 2.2).half()
    expected_weights, expected_ids = _oracle(logits)
    weights, ids = router.qwen4_route_sm75(logits.to(sm75))
    torch.testing.assert_close(ids.cpu(), expected_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights.cpu(), expected_weights, atol=8e-8, rtol=6e-7)


def test_sm75_route_empty_input(sm75):
    weights, ids = router.qwen4_route_sm75(torch.empty(0, 256, device=sm75, dtype=torch.float16))
    assert weights.shape == ids.shape == (0, 8)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
