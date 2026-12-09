# SPDX-License-Identifier: Apache-2.0
"""Standalone SM75 Qwen4 n-gram hashing and pinned FP8 byte lookup.

This module does not allocate, copy, or quantize the table. It does not own
prefetch scheduling, tensor-parallel reduction, or embedding dequantization.
The host binding and Triton are loaded only by an explicit call.
"""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from types import ModuleType

import torch

__all__ = ["cuda_pinned_u8_view", "ple_ngram_ids", "ple_lookup_pinned"]

_SOURCE_DIR = Path(__file__).resolve().parents[1] / "csrc" / "qwen4_ple_sm75"
_EXTENSION: ModuleType | None = None
_BUILD_LOCK = Lock()
_TOKEN_DTYPES = (torch.int32, torch.int64)
_BLOCK_T = 8
_INT32_MAX = (1 << 31) - 1
_INT64_MAX = (1 << 63) - 1


def _load_uva_extension() -> ModuleType:
    global _EXTENSION
    with _BUILD_LOCK:
        if _EXTENSION is None:
            if torch.version.cuda is None or torch.version.hip is not None:
                raise RuntimeError("Qwen4 PLE UVA mapping needs an NVIDIA CUDA build of PyTorch")
            sources = [_SOURCE_DIR / name for name in ("bindings.cpp", "cuda_view.cpp")]
            if not all(path.is_file() for path in sources):
                raise RuntimeError(f"Qwen4 PLE UVA sources are missing from {_SOURCE_DIR}")
            from torch.utils.cpp_extension import load

            # Both files are host code. with_cuda links ATen CUDA and cudart;
            # the explicit arch only prevents Torch from probing visible GPUs
            # to generate unused nvcc flags for this host-only extension.
            _EXTENSION = load(
                name="relic_core_qwen4_ple_sm75_uva",
                sources=[str(path) for path in sources],
                extra_cflags=["-O3"],
                extra_cuda_cflags=["-gencode=arch=compute_75,code=sm_75"],
                with_cuda=True,
            )
        return _EXTENSION


def _kernels():
    try:
        from . import qwen4_ple_sm75_kernels
    except ModuleNotFoundError as exc:
        if exc.name in ("triton", "triton.language"):
            raise RuntimeError("Qwen4 PLE SM75 hashing/lookup requires Triton") from exc
        raise
    return qwen4_ple_sm75_kernels


def _require_sm75(device: torch.device) -> None:
    if (device.type != "cuda" or torch.version.hip is not None
            or torch.cuda.get_device_capability(device) != (7, 5)):
        raise RuntimeError("Qwen4 PLE requires NVIDIA CUDA SM75")


def _packed(x: torch.Tensor, name: str, rank: int, dtypes: tuple[torch.dtype, ...]) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a PyTorch Tensor")
    if (x.layout != torch.strided or x.ndim != rank or x.dtype not in dtypes
            or not x.is_contiguous()):
        raise ValueError(f"{name} must be a contiguous rank-{rank} tensor of dtype {dtypes}")


def cuda_pinned_u8_view(
    pinned_u8_2d: torch.Tensor, device: torch.device | str | int,
) -> torch.Tensor:
    """Return a read-only-use CUDA alias of a full pinned CPU ``uint8`` matrix.

    Allocate the source with Torch's CUDA pinned host allocator (e.g.
    ``torch.empty((rows, D), dtype=torch.uint8, pin_memory=True)``). Externally
    registered memory, partial allocations, empty matrices, and unpinned input
    are rejected, not copied. The alias's storage retains the CPU owner. Do
    not resize or mutate that storage while a device reader can access it.
    """
    _packed(pinned_u8_2d, "pinned_u8_2d", 2, (torch.uint8,))
    if pinned_u8_2d.device.type != "cpu" or not pinned_u8_2d.numel():
        raise ValueError("pinned_u8_2d must be a nonempty CPU uint8 matrix")
    if (pinned_u8_2d.storage_offset() != 0
            or pinned_u8_2d.untyped_storage().nbytes() != pinned_u8_2d.numel()):
        raise ValueError("pinned_u8_2d must cover its full owned allocation, not a slice")
    if not pinned_u8_2d.is_pinned():
        raise ValueError("pinned_u8_2d must be allocated in PyTorch CUDA-pinned CPU memory")
    device = torch.device("cuda", device) if type(device) is int else torch.device(device)
    _require_sm75(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _load_uva_extension().cuda_pinned_u8_view(pinned_u8_2d, index)


def ple_ngram_ids(
    input_ids_1d: torch.Tensor,
    query_start_loc: torch.Tensor,
    context_2d: torch.Tensor,
    multipliers: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
) -> torch.Tensor:
    """Hash packed int32/int64 token IDs into CUDA int64 ``[T, ngram_heads]``.

    All tensors are contiguous on the same SM75 device. The scheduler supplies
    nondecreasing cumulative request starts ``[R+1]`` spanning ``[0,T]`` and
    ``context_2d[R, C]`` (oldest to newest per lane). The metadata values are
    trusted: checking them would copy device data back to the host. Sizes must
    be positive; multipliers/sizes/offsets are int64 with lengths ``C+1``,
    ``C * heads_per_ngram`` and ``C * heads_per_ngram`` respectively. The
    original EOS cutoff and wrapped signed-int64 XOR/remainder are retained.
    """
    for name, x, rank in (
        ("input_ids_1d", input_ids_1d, 1), ("query_start_loc", query_start_loc, 1),
        ("context_2d", context_2d, 2),
    ):
        _packed(x, name, rank, _TOKEN_DTYPES)
    for name, x in (("multipliers", multipliers), ("sizes", sizes), ("offsets", offsets)):
        _packed(x, name, 1, (torch.int64,))
    device = input_ids_1d.device
    if any(x.device != device for x in (query_start_loc, context_2d, multipliers, sizes, offsets)):
        raise ValueError("Qwen4 PLE hash tensors must be on the same CUDA device")
    if type(heads_per_ngram) is not int or heads_per_ngram <= 0:
        raise ValueError("heads_per_ngram must be a positive integer")
    if type(eos_token_id) is not int or not -(1 << 63) <= eos_token_id <= _INT64_MAX:
        raise ValueError("eos_token_id must fit signed int64")
    tokens = input_ids_1d.numel()
    requests, context_len = context_2d.shape
    heads = context_len * heads_per_ngram
    if query_start_loc.numel() != requests + 1 or (tokens and requests == 0):
        raise ValueError("query_start_loc must have one more element than the context has rows")
    if (context_len <= 0 or multipliers.numel() != context_len + 1
            or sizes.numel() != heads or offsets.numel() != heads):
        raise ValueError("Qwen4 PLE hash vector lengths must match the context length and heads")
    # The unchanged kernel uses int32 token/head indexing and int32 bisection.
    padded_tokens = ((tokens + _BLOCK_T - 1) // _BLOCK_T) * _BLOCK_T
    if (padded_tokens * heads > _INT32_MAX or requests > (_INT32_MAX - 2) // 2
            or _BLOCK_T * (1 << (heads - 1).bit_length()) > (1 << 20)):
        raise ValueError("Qwen4 PLE hash dimensions exceed the reference kernel's index limits")
    _require_sm75(device)
    ids = input_ids_1d.new_empty((tokens, heads), dtype=torch.int64)
    if tokens:
        with torch.cuda.device(device):
            _kernels()._ple_ngram_ids_kernel[(padded_tokens // _BLOCK_T,)](
                input_ids_1d, query_start_loc, context_2d, multipliers, sizes, offsets, ids,
                tokens, requests, eos_token_id, binary_search_iters=requests.bit_length(),
                NGRAM_CONTEXT_LEN=context_len, HEADS_PER_NGRAM=heads_per_ngram,
                BLOCK_T=_BLOCK_T, launch_pdl=False, num_warps=4,
            )
    return ids


def ple_lookup_pinned(
    view_u8_2d: torch.Tensor, ids_gpu_2d: torch.Tensor, vocab_start: int, vocab_end: int,
) -> torch.Tensor:
    """Gather local raw bytes, zero-fill other IDs, on the current CUDA stream.

    ``view_u8_2d`` is the full alias returned by ``cuda_pinned_u8_view``;
    ``[vocab_start, vocab_end)`` is its owned vocabulary range, excluding any
    table padding. ``ids_gpu_2d`` is CUDA int64 ``[T, heads]``. Output is packed
    CUDA uint8 ``[T, heads, row_bytes]``. The backing pinned allocation is
    tracked on the launch stream for eager calls. Keep the alias alive through
    any CUDA graph replays and order cross-stream callers explicitly.
    """
    _packed(view_u8_2d, "view_u8_2d", 2, (torch.uint8,))
    _packed(ids_gpu_2d, "ids_gpu_2d", 2, (torch.int64,))
    device = view_u8_2d.device
    if ids_gpu_2d.device != device:
        raise ValueError("Qwen4 PLE lookup tensors must be on the same CUDA device")
    rows, row_bytes = view_u8_2d.shape
    if rows == 0 or not 1 <= row_bytes <= (1 << 20) or not ids_gpu_2d.shape[1]:
        raise ValueError("Qwen4 PLE lookup requires nonempty table rows, row bytes, and heads")
    if (type(vocab_start) is not int or type(vocab_end) is not int
            or not 0 <= vocab_start <= vocab_end <= _INT64_MAX
            or vocab_end - vocab_start > rows):
        raise ValueError("[vocab_start, vocab_end) must fit within the mapped local rows")
    if ids_gpu_2d.numel() > _INT32_MAX:
        raise ValueError("Qwen4 PLE lookup count exceeds the grid limit")
    _require_sm75(device)
    with torch.cuda.device(device):
        _load_uva_extension().record_pinned_u8_stream(view_u8_2d)
        output = view_u8_2d.new_empty((*ids_gpu_2d.shape, row_bytes))
        if ids_gpu_2d.numel():
            _kernels()._lookup_ple_embedding_from_pinned_kernel[(ids_gpu_2d.numel(),)](
                view_u8_2d, ids_gpu_2d.view(-1), output,
                row_bytes, vocab_start, vocab_end, BLOCK_D=1 << (row_bytes - 1).bit_length(),
            )
    return output
