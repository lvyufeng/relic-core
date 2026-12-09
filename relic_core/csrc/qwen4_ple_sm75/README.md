# Qwen4 SM75 pinned PLE lookup

An optional port of the n-gram hash and pinned FP8 byte lookup used by
`vllm-2080ti:0.3.4-post1-vllm0.34.0` (manager commit
`a7009b18fedbe0bbe69ff560c27bd4fd005cd066`). The vLLM base is pinned at
[`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).

- The hash and lookup device bodies were copied unchanged from the installed
  [`common/ops/ple.py`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen4_exp/common/ops/ple.py)
  (Git blob `915a42982f355537547e3eba3034a832d439fe4d`) and
  [`common/ngram_embedding.py`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen4_exp/common/ngram_embedding.py)
  (`8dbefee09d9b9bd3db9785d30e1f0bacae03d4ed`). At SM75 the hash uses 8
  tokens/CTA, 4 warps, and no programmatic dependent launch. The lookup uses
  one CTA per requested row with `BLOCK_D = next_power_of_2(row_bytes)` and
  Triton's default warp/stage arguments, like the image.
- [cuda_view.cpp](cuda_view.cpp) adapts the already-pinned path of
  [`csrc/cuda_view.cu`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/cuda_view.cu)
  (`7bf8267470ec43e4befb267f4e8a51f86a1a2c4a`) to ordinary ATen. It does
  not include the source's allocating/copying fallback. Upstream notices and
  the [Apache-2.0 license](LICENSE-APACHE) are retained.

## ABI and ownership

```python
from relic_core.kernels.qwen4_ple_sm75 import (
    cuda_pinned_u8_view, ple_ngram_ids, ple_lookup_pinned,
)

# `pinned` is a whole, Torch-owned contiguous CPU uint8 allocation.
view = cuda_pinned_u8_view(pinned, device)
ids = ple_ngram_ids(input_ids_1d, query_start_loc, context_2d,
                    multipliers, sizes, offsets, eos_token_id, heads_per_ngram)
codes = ple_lookup_pinned(view, ids, vocab_start, vocab_end)
```

- `cuda_pinned_u8_view` only aliases a nonempty, full allocation made by
  PyTorch's CUDA pinned host allocator. It refuses ordinary host RAM, slices,
  and external allocations; it never takes a user pointer, registers memory,
  or allocates a device copy of the table. The alias holds a CPU tensor owner
  in its storage context. Treat the alias as read-only and do not resize the
  host storage or change its data while device work may read it.
- `ple_ngram_ids` accepts packed CUDA int32/int64 token IDs, cumulative
  request starts and `[requests, context_len]` predecessor tokens, plus
  CUDA int64 hash vectors. Output is contiguous CUDA int64 `[tokens, heads]`;
  EOS only truncates older predecessors in its own request. Multiplication
  wraps at signed int64 and the remainder is normalized to `[0,size)`. As
  upstream, cumulative offsets and positive vocab sizes are trusted scheduler
  metadata, not values copied back to the CPU for validation.
- `ple_lookup_pinned` reads only `[vocab_start,vocab_end)` from the matching
  local table and writes zero bytes for every other ID. The result is CUDA
  uint8 `[tokens, heads, row_bytes]`. FP8 bytes are not upcast or scaled here.
  Use only the full alias from `cuda_pinned_u8_view`, not an ordinary CUDA
  tensor. The lookup records the pinned allocation with Torch's host allocator
  on the actual launch stream so eager deletion cannot recycle it prematurely.
- Both kernels enqueue on the current stream of their tensors. The caller
  owns cross-stream dependencies, tensor-parallel reduction and dequantization.
  Keep the alias live until all graph replays finish if using CUDA graphs.
  Merely handing the alias to another CUDA op does not register host allocator
  stream use; that protection applies to `ple_lookup_pinned` only.

The binding is a host-only C++ extension linked against the active Torch CUDA
and CUDA runtime libraries; it uses the Torch extension cache. It needs the
CUDA toolkit headers and libraries, Ninja and a host compiler, but has no
nvcc translation units. Hashing and lookup separately require Triton. There
is no build, Triton import, device query, or CPU fallback at module import.

```sh
python -m pytest tests/test_qwen4_ple_sm75.py -q
RELIC_TEST_QWEN4_PLE_SM75=1 python -m pytest tests/test_qwen4_ple_sm75.py -q
```
