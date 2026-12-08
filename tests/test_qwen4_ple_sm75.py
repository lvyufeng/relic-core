"""CPU-mocked launch contracts and opt-in numerical checks for the PLE port."""

import contextlib
import functools
import operator
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from relic_core.kernels import qwen4_ple_sm75 as ple


def _hash_case(dtype=torch.int64):
    return (
        torch.tensor([31, 7, 23, 46, 41, 17, 39, 7, 19, 7, 42], dtype=dtype),
        torch.tensor([0, 4, 4, 7, 11, 11], dtype=torch.int32),
        torch.tensor([[51, 7, 4], [91, 93, 97], [5, 13, 7], [3, 7, 11], [7, 7, 7]], dtype=dtype),
        torch.tensor([(1 << 62) - 1, -(1 << 61) + 7, (1 << 61) + 3, -67]),
        torch.tensor([43, 47, 53, 59, 61, 67]),
        torch.tensor([0, 43, 90, 143, 202, 263]),
        7,
        2,
    )


def _hash_oracle(tokens, starts, context, multipliers, sizes, offsets, eos, heads_per_ngram):
    """Scalar Python reference: construct each suffix and reinterpret its XOR as int64."""
    result = []
    tokens, starts = tokens.tolist(), starts.tolist()
    multipliers, sizes, offsets = multipliers.tolist(), sizes.tolist(), offsets.tolist()
    for begin, end, prefix in zip(starts[:-1], starts[1:], context.tolist(), strict=True):
        history = prefix + tokens[begin:end]
        for t in range(len(prefix), len(history)):
            ids = []
            for head, (size, offset) in enumerate(zip(sizes, offsets, strict=True)):
                order = 2 + head // heads_per_ngram
                suffix = history[t - order + 1:t + 1]
                previous_eos = max((i for i, token in enumerate(suffix[:-1]) if token == eos), default=-1)
                if previous_eos > 0:
                    suffix[:previous_eos] = [eos] * previous_eos
                bits = functools.reduce(operator.xor, (
                    (token * scale) & ((1 << 64) - 1)
                    for token, scale in zip(reversed(suffix), multipliers)
                ), 0)
                signed = int.from_bytes(bits.to_bytes(8, "little"), "little", signed=True)
                ids.append(offset + signed % size)
            result.append(ids)
    return torch.tensor(result, dtype=torch.int64).reshape(len(tokens), len(sizes))


def test_independent_hash_oracle_on_eos_and_signed_overflow():
    tokens = torch.tensor([2, 3, 7, 4])
    starts = torch.tensor([0, 4])
    context = torch.tensor([[21, 7]])
    mul = torch.tensor([1 << 62, 3, 5])
    sizes, offsets = torch.tensor([11, 13]), torch.tensor([0, 11])
    # First token's current term wraps to INT64_MIN; the older 21 is
    # invalidated by EOS=7. The token after EOS also must not see older 3.
    expected = torch.tensor([[2, 18], [2, 18], [5, 23], [10, 13]])
    torch.testing.assert_close(
        _hash_oracle(tokens, starts, context, mul, sizes, offsets, 7, 1), expected,
        atol=0, rtol=0,
    )


def test_import_is_lazy_on_cpu():
    subprocess.run([sys.executable, "-c", """
import builtins
import torch
original = builtins.__import__
def guarded(name, *args, **kwargs):
    assert not name.startswith('triton') and name != 'torch.utils.cpp_extension', name
    return original(name, *args, **kwargs)
def no_query(*args, **kwargs):
    raise AssertionError('CUDA queried on package import')
builtins.__import__ = guarded
torch.cuda.is_available = torch.cuda.get_device_capability = no_query
from relic_core.kernels import qwen4_ple_sm75
assert qwen4_ple_sm75._EXTENSION is None
"""], check=True)


def test_mapper_rejects_raw_addresses_unpinned_and_partial_allocations(monkeypatch):
    monkeypatch.setattr(ple, "_load_uva_extension", lambda: pytest.fail("unexpected load"))
    with pytest.raises(TypeError, match="PyTorch Tensor"):
        ple.cuda_pinned_u8_view(1234, "cuda:0")
    weight = torch.empty((4, 7), dtype=torch.uint8)
    with pytest.raises(ValueError, match="pinned CPU memory"):
        ple.cuda_pinned_u8_view(weight, "cuda:0")
    for partial in (weight[:2], weight[2:]):
        with pytest.raises(ValueError, match="full owned allocation"):
            ple.cuda_pinned_u8_view(partial, "cuda:0")
    with pytest.raises(ValueError, match="contiguous rank-2"):
        ple.cuda_pinned_u8_view(weight.T, "cuda:0")
    with pytest.raises(ValueError, match="contiguous rank-2"):
        ple.cuda_pinned_u8_view(weight.float(), "cuda:0")
    with pytest.raises(ValueError, match="nonempty CPU uint8"):
        ple.cuda_pinned_u8_view(torch.empty((0, 7), dtype=torch.uint8), "cuda:0")


def test_cuda_alias_resolves_the_requested_device_without_changing_host_tensor(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    weight = torch.empty((4, 7), dtype=torch.uint8)
    alias = object()
    seen = []

    def native(owner, index):
        assert owner is weight
        seen.append(index)
        return alias

    monkeypatch.setattr(ple, "_load_uva_extension", lambda: SimpleNamespace(cuda_pinned_u8_view=native))
    assert ple.cuda_pinned_u8_view(weight, torch.device("cuda:2")) is alias
    assert ple.cuda_pinned_u8_view(weight, "cuda") is alias
    assert ple.cuda_pinned_u8_view(weight, 1) is alias
    assert seen == [2, 3, 1]
    with pytest.raises(RuntimeError, match="NVIDIA CUDA SM75"):
        ple.cuda_pinned_u8_view(weight, "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 6))
    with pytest.raises(RuntimeError, match="NVIDIA CUDA SM75"):
        ple.cuda_pinned_u8_view(weight, "cuda:0")


def test_loader_builds_only_cpp_and_preserves_arch_environment(monkeypatch):
    from torch.utils import cpp_extension

    calls = []
    ext = object()

    def load(**kwargs):
        calls.append(kwargs)
        return ext

    monkeypatch.setattr(ple, "_EXTENSION", None)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(cpp_extension, "load", load)
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.9")
    assert ple._load_uva_extension() is ple._load_uva_extension() is ext
    (kwargs,) = calls
    assert kwargs["with_cuda"] and kwargs["name"] == "relic_core_qwen4_ple_sm75_uva"
    assert {Path(source).name for source in kwargs["sources"]} == {"bindings.cpp", "cuda_view.cpp"}
    assert kwargs["extra_cuda_cflags"] == ["-gencode=arch=compute_75,code=sm_75"]
    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.9"


def test_hash_and_lookup_validate_metadata_before_loading_gpu_code(monkeypatch):
    monkeypatch.setattr(ple, "_load_uva_extension", lambda: pytest.fail("unexpected host binding"))
    monkeypatch.setattr(ple, "_kernels", lambda: pytest.fail("unexpected Triton import"))
    args = _hash_case()
    with pytest.raises(RuntimeError, match="NVIDIA CUDA SM75"):
        ple.ple_ngram_ids(*args)
    with pytest.raises(ValueError, match="one more element"):
        ple.ple_ngram_ids(args[0], args[1][:-1], *args[2:])
    with pytest.raises(ValueError, match="vector lengths"):
        ple.ple_ngram_ids(*args[:4], args[4][:-1], *args[5:])
    with pytest.raises(ValueError, match="signed int64"):
        ple.ple_ngram_ids(*args[:6], 1 << 63, args[7])
    with pytest.raises(ValueError, match="contiguous rank-1"):
        ple.ple_ngram_ids(args[0][::2], *args[1:])
    table = torch.empty((4, 7), dtype=torch.uint8)
    ids = torch.zeros((2, 3), dtype=torch.int64)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA SM75"):
        ple.ple_lookup_pinned(table, ids, 10, 14)
    with pytest.raises(ValueError, match="within the mapped local rows"):
        ple.ple_lookup_pinned(table, ids, 10, 15)
    with pytest.raises(ValueError, match="contiguous rank-2"):
        ple.ple_lookup_pinned(table, ids.int(), 10, 14)


class _Launch:
    def __init__(self, on_launch):
        self.on_launch = on_launch

    def __getitem__(self, grid):
        return functools.partial(self.on_launch, grid)


@pytest.fixture
def mocked_device(monkeypatch):
    monkeypatch.setattr(ple, "_require_sm75", lambda _: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())


def test_hash_dispatch_passes_the_pinned_launch_metadata(monkeypatch, mocked_device):
    args = _hash_case(torch.int32)
    expected = _hash_oracle(*args)
    calls = []

    def hash_launch(grid, *actual, **options):
        for got, want in zip(actual[:6], args[:6], strict=True):
            assert got is want
        assert actual[7:] == (11, 5, args[6])
        assert grid == (2,)
        assert options == dict(binary_search_iters=3, NGRAM_CONTEXT_LEN=3, HEADS_PER_NGRAM=2,
                               BLOCK_T=8, launch_pdl=False, num_warps=4)
        out = actual[6]
        assert out.shape == (11, 6) and out.dtype == torch.int64 and out.is_contiguous()
        out.copy_(expected)
        calls.append(grid)

    monkeypatch.setattr(ple, "_kernels", lambda: SimpleNamespace(_ple_ngram_ids_kernel=_Launch(hash_launch)))
    torch.testing.assert_close(ple.ple_ngram_ids(*args), expected, atol=0, rtol=0)
    starts = torch.zeros(1, dtype=torch.int32)
    empty = ple.ple_ngram_ids(args[0][:0], starts, args[2][:0], *args[3:])
    assert empty.shape == (0, 6) and calls == [(2,)]


def test_lookup_records_owner_before_native_launch_and_passes_rank_bounds(monkeypatch, mocked_device):
    table = torch.arange(28, dtype=torch.uint8).reshape(4, 7)
    ids = torch.tensor([[9, 10, 12], [13, 8, 10]])
    expected = torch.stack((torch.stack((torch.zeros(7, dtype=torch.uint8), table[0], table[2])),
                            torch.stack((torch.zeros(7, dtype=torch.uint8), torch.zeros(7, dtype=torch.uint8), table[0]))))
    events = []

    def record(alias):
        assert alias is table
        events.append("record")

    def lookup(grid, weight, flat_ids, out, width, begin, end, **kwargs):
        assert events == ["record"]
        assert grid == (6,) and kwargs == {"BLOCK_D": 8}
        assert weight is table and (width, begin, end) == (7, 10, 13)
        assert flat_ids.shape == (6,) and flat_ids.data_ptr() == ids.data_ptr()
        assert out.shape == (2, 3, 7) and out.dtype == torch.uint8 and out.is_contiguous()
        out.copy_(expected)
        events.append("launch")

    monkeypatch.setattr(ple, "_load_uva_extension", lambda: SimpleNamespace(record_pinned_u8_stream=record))
    monkeypatch.setattr(ple, "_kernels", lambda: SimpleNamespace(_lookup_ple_embedding_from_pinned_kernel=_Launch(lookup)))
    torch.testing.assert_close(ple.ple_lookup_pinned(table, ids, 10, 13), expected, atol=0, rtol=0)
    assert events == ["record", "launch"]
    assert ple.ple_lookup_pinned(table, ids[:0], 10, 13).shape == (0, 3, 7)
    assert events == ["record", "launch", "record"]


@pytest.fixture(scope="module")
def sm75():
    if os.environ.get("RELIC_TEST_QWEN4_PLE_SM75") != "1":
        pytest.skip("set RELIC_TEST_QWEN4_PLE_SM75=1 to run CUDA/Triton tests")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("requires a CUDA SM75 device")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_sm75_hash_preserves_ragged_eos_and_signed_overflow(sm75, dtype):
    args = _hash_case(dtype)
    want = _hash_oracle(*args)
    got = ple.ple_ngram_ids(*(x.to(sm75) for x in args[:6]), *args[6:])
    assert got.device == sm75 and got.is_contiguous()
    torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)


def test_sm75_zero_copy_alias_owns_the_buffer_and_lookup_zeros_nonowners(sm75):
    # Include high bits/NaN encodings: no FP8 decoding must happen here.
    pinned = torch.empty((4, 7), dtype=torch.uint8, pin_memory=True)
    pinned.copy_(torch.arange(28, dtype=torch.uint8).reshape(4, 7) + 228)
    view = ple.cuda_pinned_u8_view(pinned, sm75)
    assert view.device == sm75 and view.shape == (4, 7) and view.dtype == torch.uint8
    # A host write before any readers must be visible through the alias.
    pinned[2, 3] = 255
    want_rows = pinned.clone()
    del pinned
    # If the alias failed to retain ownership this can reuse the freed pinned allocation.
    pressure = torch.empty((4, 7), dtype=torch.uint8, pin_memory=True).zero_()
    start = (1 << 33) + 21
    ids = torch.tensor([[start - 1, start, start + 2], [start + 3, -1, start]], device=sm75)
    expected = torch.zeros((2, 3, 7), dtype=torch.uint8)
    expected[0, 1] = expected[1, 2] = want_rows[0]
    expected[0, 2] = want_rows[2]
    side = torch.cuda.Stream(device=sm75)
    side.wait_stream(torch.cuda.current_stream(sm75))
    with torch.cuda.stream(side):
        actual = ple.ple_lookup_pinned(view, ids, start, start + 3)
    del view
    torch.cuda.current_stream(sm75).wait_stream(side)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    assert not pressure.count_nonzero()


def test_sm75_native_guards_reject_unpinned_and_nonmapped_storage(sm75):
    ext = ple._load_uva_extension()
    plain = torch.empty((4, 7), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="owned PyTorch CUDA-pinned"):
        ext.cuda_pinned_u8_view(plain, sm75.index)
    with pytest.raises(RuntimeError, match="full alias from cuda_pinned_u8_view"):
        ple.ple_lookup_pinned(plain.to(sm75), torch.zeros((1, 2), device=sm75, dtype=torch.int64), 0, 4)
