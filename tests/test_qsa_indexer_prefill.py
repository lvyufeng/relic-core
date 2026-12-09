"""QSA compressed prefill indexing checked against dense Torch scores and expansion."""

import os

import pytest
import torch

from relic_core.kernels import qsa_indexer_prefill as indexer
from relic_core.kernels.qsa_indexer_prefill import qsa_indexer_prefill


@pytest.fixture(scope="module")
def cuda():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("needs NVIDIA CUDA")
    if torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("needs SM75 or newer")
    pytest.importorskip("triton")
    return torch.device("cuda")


def _oracle(q, keys, past_len, token_topk):
    """Compute selected block sets and full causal token IDs without kernel code."""
    keys = keys.reshape(-1, 128).half().float()
    q = q.half().float()
    block_budget = token_topk // 4
    selected = []
    for row, query in enumerate(q):
        position = past_len + row
        complete_groups = (position + 1) // 4
        if complete_groups <= block_budget:
            groups = list(range(complete_groups))
        else:
            scores = (query @ keys[:complete_groups].T).relu().sum(dim=0).tolist()
            groups = sorted(range(complete_groups), key=lambda i: (-scores[i], i))[:block_budget]
        tail = list(range(complete_groups * 4, position + 1))
        selected.append((groups, tail, complete_groups <= block_budget))
    return selected


def _assert_packed(packed, selected, width):
    assert packed.shape == (len(selected), width + 1) and packed.dtype == torch.int32
    for actual, (expected_groups, tail, chronological) in zip(packed.tolist(), selected):
        count = len(expected_groups) * 4 + len(tail)
        assert actual[-1] == count
        assert actual[count:-1] == [-1] * (width - count)
        groups = actual[:len(expected_groups) * 4]
        actual_groups = [first // 4 for first in groups[::4]]
        assert groups == [group * 4 + offset for group in actual_groups for offset in range(4)]
        if chronological:
            assert actual_groups == expected_groups
        else:
            assert sorted(actual_groups) == sorted(expected_groups)
        assert actual[len(groups):count] == tail


def test_rejects_incomplete_cache_and_nonreference_native_budget_before_cuda():
    q = torch.empty((8, 4, 128), dtype=torch.bfloat16)
    k = torch.empty((1, 128), dtype=q.dtype)
    with pytest.raises(ValueError, match="all completed groups"):
        qsa_indexer_prefill(q, k, 2)
    k = torch.empty((2, 128), dtype=q.dtype)
    with pytest.raises(ValueError, match="requires token_topk=2048"):
        qsa_indexer_prefill(q, k, 0, 4)
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA"):
        qsa_indexer_prefill(q, k, 0, 4, topk_backend="torch")


@pytest.mark.parametrize("past_len,rows", [(0, 0), (0, 3), (3, 9), (102, 3)])
def test_within_budget_chronological_and_causal_tail(cuda, past_len, rows):
    q = torch.zeros((rows, 4, 128), dtype=torch.float16)
    groups = (past_len + rows) // 4
    keys = torch.empty((groups, 1, 128), dtype=q.dtype)
    out = torch.empty((rows, 132), dtype=torch.int32, device=cuda)
    actual = qsa_indexer_prefill(q.to(cuda), keys.to(cuda), past_len, 128, out=out)
    assert actual is out
    _assert_packed(actual.cpu(), _oracle(q, keys, past_len, 128), width=131)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_torch_intermediate_chunked_over_budget_scores_and_expansion(cuda, dtype):
    rows, past_len, token_topk = 21, 10, 12
    q_storage = torch.zeros((rows, 8, 128), dtype=dtype)
    q = q_storage[:, ::2]
    q[:, :, 0] = torch.tensor([1, -2, 3, 4], dtype=dtype)
    q[1::2].neg_()
    key_storage = torch.zeros((10, 2, 128), dtype=dtype)
    keys = key_storage[:, 0]
    keys[:, 0] = torch.tensor([-3, 7, 1, 4, -1, 10, 3, 79, 100, 111], dtype=dtype)
    expected = _oracle(q, keys, past_len, token_topk)
    actual = qsa_indexer_prefill(
        q_storage.to(cuda)[:, ::2], key_storage.to(cuda)[:, 0], past_len, token_topk,
        topk_backend="torch", max_logits_bytes=120,  # force internal three-row chunks
    ).cpu()
    _assert_packed(actual, expected, width=token_topk + 3)


@pytest.fixture(scope="module")
def native_topk(cuda):
    if torch.cuda.get_device_capability(cuda) != (7, 5):
        pytest.skip("needs CUDA SM75")
    if os.getenv("RELIC_TEST_QWEN4_INDEXER_SM75") != "1":
        pytest.skip("set RELIC_TEST_QWEN4_INDEXER_SM75=1 to build and test the isolated extension")
    from relic_core.kernels.qwen4_indexer_sm75 import load_extension

    return load_extension().persistent_short_topk


def test_external_native_selector_is_required_outside_the_cutset(monkeypatch):
    monkeypatch.setattr(torch.ops._C, "persistent_topk", None, raising=False)
    with pytest.raises(RuntimeError, match="at most 1024 visible compressed columns"):
        indexer._registered_persistent_topk()
    native = object()
    monkeypatch.setattr(torch.ops._C, "persistent_topk", native)
    assert indexer._registered_persistent_topk() is native


@pytest.mark.parametrize("width,offset", [(512, 0), (576, 2), (1024, 1), (1024, 0)])
def test_native_lengths_exact_pivot_ties_and_atomic_output_partitions(cuda, native_topk, width, offset):
    rows = 179  # Exceeds the number of resident groups on an RTX 2080 Ti.
    # Use views that force the vector-4, vector-2 and scalar dispatch arms.
    host = torch.empty((rows, width + (4 if offset else 0)), dtype=torch.float32)
    logits = host[:, offset:offset + width]
    lengths = torch.tensor([-17, 0, 509, 512, 513, 515, width, width + 13], dtype=torch.int32)
    lengths = lengths.repeat((rows + len(lengths) - 1) // len(lengths))[:rows].contiguous()
    col = torch.arange(width, dtype=torch.float32)
    for row in range(rows):
        if row % 3 == 0:
            logits[row].zero_()  # Extreme tie: any 512 of the causal positions.
        elif row % 3 == 1:
            logits[row] = (col + row) % 17 - 8
        else:
            # Differences in low mantissa bits force radix refinement.
            logits[row] = 1 + ((col * 17 + row) % (width + 13)) * 2**-22
    gpu_logits = host.to(cuda)[:, offset:offset + width]
    out = torch.full((rows, 512), -999, dtype=torch.int32, device=cuda)
    native_topk(gpu_logits, lengths.to(cuda), out, width)
    for row, ids in enumerate(out.cpu()):
        end = min(width, max(0, int(lengths[row])))
        if end <= 512:
            assert ids.tolist() == list(range(end)) + [-1] * (512 - end)
            continue
        prefix = logits[row, :end]
        pivot = prefix.kthvalue(end - 512 + 1).values
        strict = (prefix > pivot).nonzero().flatten()
        ids = ids.long()
        assert ids.unique().numel() == 512
        assert bool(((0 <= ids) & (ids < end)).all())
        assert torch.equal(ids[:len(strict)].sort().values, strict)
        assert bool((prefix[ids[len(strict):]] == pivot).all())


@pytest.mark.parametrize("past_len,rows,capacity", [(2039, 24, 576), (4077, 19, 1024)])
def test_sm75_native_persistent_topk_across_past_chunk_boundary(
    cuda, native_topk, past_len, rows, capacity, monkeypatch,
):
    def no_external_operator():
        raise AssertionError("the 4K domain must use the standalone extension")

    monkeypatch.setattr(indexer, "_registered_persistent_topk", no_external_operator)
    q = torch.zeros((rows, 4, 128), dtype=torch.float16)
    q[:, 0, 0] = 1
    keys = torch.zeros((capacity, 128), dtype=q.dtype)
    keys[:, 0] = torch.arange(capacity, dtype=q.dtype)
    # The first case crosses the within-budget threshold inside a chunk and
    # both test absolute logical IDs and tail counts through internal chunks.
    actual = qsa_indexer_prefill(
        q.to(cuda), keys.to(cuda), past_len, max_logits_bytes=capacity * 4 * 7,
    ).cpu()
    _assert_packed(actual, _oracle(q, keys, past_len, 2048), width=2051)


@pytest.mark.parametrize("past_len,rows,expected_width", [(0, 64, 64), (2048, 64, 576)])
def test_reference_launch_scores_within_budget_and_uses_padded_logits(cuda, native_topk, monkeypatch,
                                                                     past_len, rows, expected_width):
    from relic_core.kernels import qwen4_indexer_sm75
    from types import SimpleNamespace

    calls = []
    def checked(logits, lengths, ids, width):
        calls.append((tuple(logits.shape), logits.stride(0), width))
        return native_topk(logits, lengths, ids, width)

    monkeypatch.setattr(qwen4_indexer_sm75, "load_extension", lambda: SimpleNamespace(persistent_short_topk=checked))
    q = torch.zeros((rows, 4, 128), dtype=torch.float16)
    q[:, 0, 0] = 1
    keys = torch.zeros(((past_len + rows) // 4, 128), dtype=q.dtype)
    keys[:, 0] = torch.arange(keys.shape[0], dtype=q.dtype)
    result = qsa_indexer_prefill(q.to(cuda), keys.to(cuda), past_len, reference_dispatch=True)
    _assert_packed(result.cpu(), _oracle(q, keys, past_len, 2048), width=2051)
    assert calls == [((rows, expected_width), expected_width, expected_width)]


def test_native_persistent_topk_when_explicitly_registered(cuda):
    if getattr(torch.ops._C, "persistent_topk", None) is None:
        pytest.skip("needs caller-registered pinned native persistent_topk")
    # Out of standalone range even on SM75; use only the caller registration.
    rows, past_len = 8, 4092
    q = torch.zeros((rows, 4, 128), dtype=torch.float16)
    q[:, 0, 0] = 1
    num_groups = (past_len + rows) // 4
    keys = torch.zeros((num_groups, 128), dtype=q.dtype)
    keys[:, 0] = torch.arange(num_groups, dtype=q.dtype)
    actual = qsa_indexer_prefill(q.to(cuda), keys.to(cuda), past_len).cpu()
    _assert_packed(actual, _oracle(q, keys, past_len, 2048), width=2051)
