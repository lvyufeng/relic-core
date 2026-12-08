"""Standalone Qwen4 SM75 sparse prefill against an independent dense Torch oracle."""

import pytest
import torch

from relic_core.kernels.qsa_sparse_paged_attention import (
    _select_config,
    qsa_sparse_paged_attention,
)


def _e4m3_bytes_to_float(raw, *, preserve_nan=False):
    """Arithmetic decode, not the kernel's packed PTX bit manipulations."""
    b = raw.to(torch.int32)
    exponent = (b >> 3) & 15
    mantissa = (b & 7).float() / 8
    magnitude = torch.where(
        exponent == 0, mantissa * 2**-6, (1 + mantissa) * 2.0 ** (exponent - 7)
    )
    decoded = torch.where(b & 128 != 0, -magnitude, magnitude)
    # The default reproduces the reference decoder's finite +/-480 exception.
    return decoded.masked_fill((b & 127) == 127, float("nan")) if preserve_nan else decoded


def _torch_oracle(q, keys, values, indices, table, requests=None, *, counts=None,
                  gate=None, k_scale=1.0, v_scale=1.0, preserve_fp8_nan=False):
    """Resolve sparse rows in Python and compute ordinary FP32 softmax attention."""
    table = table.reshape(1, -1) if table.ndim == 1 else table
    if keys.dtype == torch.uint8:
        keys = _e4m3_bytes_to_float(keys, preserve_nan=preserve_fp8_nan) * k_scale
        values = _e4m3_bytes_to_float(values, preserve_nan=preserve_fp8_nan) * v_scale
    else:
        keys, values = keys.half().float(), values.half().float()
    query = q.half().float()
    _, heads, dim = q.shape
    blocks, page_size, kv_heads, _ = keys.shape
    group = heads // kv_heads
    result = torch.zeros_like(q)
    for row, selected in enumerate(indices.tolist()):
        req = 0 if requests is None else int(requests[row])
        if not 0 <= req < table.shape[0]:
            continue
        if counts is not None:
            selected = selected[:max(int(counts[row]), 0)]
        physical_pages, page_offsets = [], []
        for token in selected:
            logical_page, offset = divmod(token, page_size)
            if token < 0 or logical_page >= table.shape[1]:
                continue
            physical_page = int(table[req, logical_page])
            if 0 <= physical_page < blocks:
                physical_pages.append(physical_page)
                page_offsets.append(offset)
        if not physical_pages:
            continue
        k = keys[physical_pages, page_offsets].permute(1, 2, 0)
        v = values[physical_pages, page_offsets].transpose(0, 1)
        scores = (query[row].reshape(kv_heads, group, dim) @ k) * dim**-0.5
        result[row] = (scores.softmax(dim=-1) @ v).reshape(heads, dim)
    if gate is not None:
        result = (result.float() * gate.reshape(q.shape).float().sigmoid()).to(q.dtype)
    return result


@pytest.fixture(scope="module")
def cuda():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("needs NVIDIA CUDA")
    if torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("needs SM75 or newer")
    pytest.importorskip("triton")
    return torch.device("cuda")


def test_sm75_prefill_launch_config():
    assert _select_config(4096, 1, 2051, True) == (16, 2, 129, 1)
    assert _select_config(4096, 1, 2051, False) == (32, 2, 65, 1)
    assert _select_config(32, 2, 65, False) == (32, 1, 3, 3)


def test_invalid_metadata_is_rejected_without_loading_triton():
    q = torch.zeros(3, 8, 16, dtype=torch.float16)
    kv = torch.zeros(1, 7, 1, 16, dtype=torch.float16)
    selected = torch.full((3, 2), -1, dtype=torch.int32)
    table = torch.zeros(2, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="int32"):
        qsa_sparse_paged_attention(q, kv, kv, selected.long(), table)
    with pytest.raises(ValueError, match="token_to_req is required"):
        qsa_sparse_paged_attention(q, kv, kv, selected, table)
    with pytest.raises(ValueError, match="valid_counts"):
        qsa_sparse_paged_attention(q, kv, kv, selected, table[0], valid_counts=selected)
    with pytest.raises(ValueError, match="preserve_fp8_nan requires raw uint8"):
        qsa_sparse_paged_attention(q, kv, kv, selected, table[0], preserve_fp8_nan=True)
    with pytest.raises(ValueError, match="preserve_fp8_nan must be a host bool"):
        qsa_sparse_paged_attention(q, kv, kv, selected, table[0], preserve_fp8_nan=torch.tensor(True))
    with pytest.raises(RuntimeError, match="requires NVIDIA CUDA"):
        qsa_sparse_paged_attention(q, kv, kv, selected, table[0])


@pytest.mark.parametrize("q_dtype,cache_dtype", [
    (torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.bfloat16),
])
def test_multirequest_splitk_with_absolute_ids_padding_and_unmapped_pages(cuda, q_dtype, cache_dtype):
    gen = torch.Generator().manual_seed(11)
    q = torch.randn((5, 6, 256), generator=gen).to(q_dtype) * 0.5
    keys = torch.randn((6, 7, 2, 256), generator=gen).to(cache_dtype) * 0.5
    values = torch.randn((6, 7, 2, 256), generator=gen).to(cache_dtype)
    indices = torch.full((5, 69), -1, dtype=torch.int32)
    indices[0, :9] = torch.tensor([0, -1, 8, 8, 18, 22, 32, 98, -2])
    indices[0, 68] = 34  # Valid following two mostly/all padding tiles.
    indices[1, 33:39] = torch.tensor([19, 1, 22, -1, 28, 7])
    indices[3, 0] = 1  # Its request is invalid.
    indices[4, 0] = 14  # The requested logical page is unmapped.
    table = torch.tensor([[3, 1, -1, 0, 5], [4, 0, 2, 3, 9]], dtype=torch.int32)
    requests = torch.tensor([0, 1, 0, -1, 0], dtype=torch.int32)
    expected = _torch_oracle(q, keys, values, indices, table, requests)
    actual = qsa_sparse_paged_attention(
        q.to(cuda), keys.to(cuda), values.to(cuda), indices.to(cuda), table.to(cuda), requests.to(cuda)
    ).cpu()
    assert actual.shape == q.shape and actual.dtype == q_dtype
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.009)
    assert not actual[2:].count_nonzero()


def test_packed_count_view_and_fused_gate_with_strided_buffers(cuda):
    gen = torch.Generator().manual_seed(17)
    q = torch.randn((4, 8, 256), generator=gen, dtype=torch.bfloat16) * 0.25
    shadow = torch.randn((113, 2, 1, 256), generator=gen, dtype=torch.bfloat16)
    keys, values = shadow.unbind(1)
    keys, values = keys.unsqueeze(0), values.unsqueeze(0)
    # The count is a view of the trailing column, never itself a logical ID.
    packed = torch.full((4, 70), -1, dtype=torch.int32)
    packed[0, :4] = torch.tensor([100, -1, 104, 9])
    packed[0, 39] = 2
    packed[1, :2] = torch.tensor([90, -1])
    packed[1, 68] = 59
    packed[2, :2] = torch.tensor([100, 108])
    packed[3, :2] = torch.tensor([9, 91])
    packed[:, -1] = torch.tensor([3, 1000, 0, -19])
    indices, counts = packed[:, :-1], packed[:, -1]
    table = torch.zeros(1, dtype=torch.int32)
    gate = torch.randn((4, 8 * 256), generator=gen, dtype=torch.bfloat16)
    expected = _torch_oracle(q, keys, values, indices, table, counts=counts, gate=gate)

    k_cuda, v_cuda = shadow.to(cuda).unbind(1)
    packed_cuda = packed.to(cuda)
    args = (q.to(cuda), k_cuda.unsqueeze(0), v_cuda.unsqueeze(0), packed_cuda[:, :-1], table.to(cuda))
    raw = qsa_sparse_paged_attention(*args, valid_counts=packed_cuda[:, -1])
    out = torch.empty((8, 4, 256), device=cuda, dtype=q.dtype).transpose(0, 1)
    actual = qsa_sparse_paged_attention(
        *args, out=out, valid_counts=packed_cuda[:, -1], output_gate=gate.to(cuda)
    )
    assert actual is out
    actual = actual.cpu()
    torch.testing.assert_close(actual, expected, atol=0.0016, rtol=0.009)
    torch.testing.assert_close(
        actual, (raw.cpu().float() * gate.reshape(q.shape).float().sigmoid()).to(q.dtype),
        atol=0.001, rtol=0.008,
    )
    assert not actual[2:].count_nonzero()


def test_raw_e4m3_with_distinct_kv_scales(cuda):
    gen = torch.Generator().manual_seed(47)
    q = torch.randn((3, 8, 256), generator=gen, dtype=torch.float16) * 0.25
    bytes_ = torch.arange(256, dtype=torch.uint8)
    keys = torch.randint(0, 256, (4, 17, 1, 256), generator=gen, dtype=torch.uint8)
    values = torch.randint(0, 256, keys.shape, generator=gen, dtype=torch.uint8)
    values[2, 0, 0] = bytes_  # A singleton selection exposes the whole decoder codebook.
    indices = torch.full((3, 67), -1, dtype=torch.int32)
    indices[0, 66] = 17
    indices[1, 3:16] = torch.arange(43, 56)
    indices[1, 35:65] = torch.arange(8, 38)
    table = torch.tensor([0, 2, 1, 3], dtype=torch.int32)
    k_scale, v_scale = 0.0078125, 0.015625
    expected = _torch_oracle(q, keys, values, indices, table, k_scale=k_scale, v_scale=v_scale)
    actual = qsa_sparse_paged_attention(
        q.to(cuda), keys.to(cuda), values.to(cuda), indices.to(cuda), table.to(cuda),
        k_scale=k_scale, v_scale=v_scale,
    ).cpu()
    assert torch.equal(actual[0], expected[0])
    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.003)


@pytest.mark.parametrize("rows", [7, 2049])
def test_preserve_fp8_nan_respects_paged_selection_and_splits(cuda, rows):
    # At these shapes the launch table uses three splits or one split,
    # respectively. Exercise a poisoned split when the others have no values.
    q = torch.full((rows, 4, 256), 0.5, dtype=torch.float16)
    k = torch.zeros((3, 4, 2, 256), dtype=torch.uint8)
    v = torch.full_like(k, 0x38)  # 1.0
    k[0, 0, 0, 8] = 0x7F  # Logical ID 4; poisons KV head 0 only.
    v[1, 1, 1, 7] = 0xFF  # Logical ID 9; poisons these two features of KV head 1.
    v[1, 1, 1, 13] = 0x7F
    table = torch.tensor([2, 0, 1, -1, 9], dtype=torch.int32)
    choices = torch.full((rows, 67), -1, dtype=torch.int32)
    counts = torch.zeros(rows, dtype=torch.int32)
    requests = torch.zeros(rows, dtype=torch.int32)
    choices[0, [0, 33]] = torch.tensor([0, 4], dtype=torch.int32)  # NaN key plus a finite split.
    choices[1, 66] = 4  # The only selected token is a NaN key in the last split.
    choices[2, [0, 33]] = torch.tensor([0, 9], dtype=torch.int32)
    choices[3, [0, 33]] = torch.tensor([0, 4], dtype=torch.int32)  # Second ID outside the prefix.
    choices[4, 0] = 4
    requests[4] = -1  # Invalid request should not read its clamped page table row.
    choices[5, :5] = torch.tensor([-1, 12, 16, 20, -2])  # All masked, some clamp to physical 0.
    choices[6, 0] = 0  # Finite selection despite NaN bytes elsewhere in the same cache.
    counts[:7] = torch.tensor([67, 67, 67, 1, 1, 5, 1])
    gate = torch.zeros_like(q)  # Also check the fused FP32 sigmoid gate.
    expected = _torch_oracle(
        q[:7], k, v, choices[:7], table, requests[:7], counts=counts[:7],
        gate=gate[:7], preserve_fp8_nan=True,
    )
    args = [t.to(cuda) for t in (q, k, v, choices, table, requests)]
    kwargs = dict(k_scale=1.0, v_scale=1.0, valid_counts=counts.to(cuda), output_gate=gate.to(cuda))
    actual = qsa_sparse_paged_attention(*args, **kwargs, preserve_fp8_nan=True)[:7].cpu()
    legacy = qsa_sparse_paged_attention(*args, **kwargs)[:7].cpu()
    assert torch.equal(actual.isnan(), expected.isnan())
    torch.testing.assert_close(actual, expected, equal_nan=True, atol=0, rtol=0)
    assert torch.isfinite(legacy).all()
    assert torch.equal(legacy[3:], actual[3:])


def test_preserve_fp8_nan_finite_codebook_is_bitwise_unchanged(cuda):
    q = torch.full((1, 8, 256), 0.5, dtype=torch.float16, device=cuda)
    codes = torch.tensor([b for b in range(256) if b & 0x7F != 0x7F] + [0, 128], dtype=torch.uint8)
    cache = codes.reshape(1, 1, 1, 256).to(cuda)
    selected = torch.zeros((1, 1), dtype=torch.int32, device=cuda)
    table = torch.zeros(1, dtype=torch.int32, device=cuda)
    args = (q, cache, cache, selected, table)
    legacy = qsa_sparse_paged_attention(*args, k_scale=0.125, v_scale=0.25)
    preserved = qsa_sparse_paged_attention(*args, k_scale=0.125, v_scale=0.25, preserve_fp8_nan=True)
    assert torch.equal(legacy.view(torch.int16), preserved.view(torch.int16))
    assert torch.equal(preserved[0, 0].cpu(), (_e4m3_bytes_to_float(codes) * 0.25).half())


def test_full_prefill_single_launch_geometry(cuda):
    gen = torch.Generator().manual_seed(64)
    q = torch.randn((4096, 8, 256), generator=gen, dtype=torch.float16) * 0.25
    keys = torch.randint(0, 255, (4, 17, 1, 256), generator=gen, dtype=torch.uint8)
    values = torch.randint(0, 255, keys.shape, generator=gen, dtype=torch.uint8)
    indices = torch.full((4096, 2051), -1, dtype=torch.int32)
    indices[:, :33] = torch.arange(23, 56)
    indices[-1, 2050] = 7  # Final, partial N16 tile must be visible.
    indices[-2].fill_(-1)
    table = torch.tensor([3, 1, 2, 0], dtype=torch.int32)
    counts = torch.full((4096,), 33, dtype=torch.int32)
    counts[-1] = 2051
    counts[-2] = 0
    gate = torch.randn((4096, 8, 256), generator=gen, dtype=torch.float16)
    sample = [0, 1000, 2048, 4094, 4095]
    expected = _torch_oracle(
        q[sample], keys, values, indices[sample], table, gate=gate[sample],
        k_scale=0.0125, v_scale=0.01,
    )
    actual = qsa_sparse_paged_attention(
        q.to(cuda), keys.to(cuda), values.to(cuda), indices.to(cuda), table.to(cuda),
        k_scale=0.0125, v_scale=0.01, valid_counts=counts.to(cuda), output_gate=gate.to(cuda),
    )
    assert actual.shape == q.shape and actual.dtype == q.dtype
    torch.testing.assert_close(actual[sample].cpu(), expected, atol=0.002, rtol=0.005)


@pytest.mark.parametrize("rows,topk,blocks,pages", [(0, 2, 1, 1), (2, 0, 1, 1),
                                                    (2, 3, 0, 1), (2, 3, 1, 0)])
def test_empty_rows_selection_or_cache(cuda, rows, topk, blocks, pages):
    q = torch.empty((rows, 8, 256), dtype=torch.float16, device=cuda)
    kv = torch.zeros((blocks, 11, 1, 256), dtype=q.dtype, device=cuda)
    indices = torch.zeros((rows, topk), dtype=torch.int32, device=cuda)
    table = torch.zeros((1, pages), dtype=torch.int32, device=cuda)
    out = torch.full_like(q, 100)
    assert qsa_sparse_paged_attention(q, kv, kv, indices, table, out=out) is out
    assert not out.count_nonzero()
