# Standalone SM75 short persistent top-k

This opt-in CUDA extension implements the 4K Qwen4 QSA indexer's `k=512`
selection over up to 1024 visible compressed columns. It uses the local Torch
ABI and does not import or link vLLM or affect `cuda_kernel`.

## Exact source

The image `vllm-2080ti:0.3.4-post1-vllm0.34.0` labels the upstream binary as
vLLM v0.34.0, commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`. The build's
[QSA patch](<https://github.com/weicj/vLLM-2080Ti-Definitive/blob/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/docker/sm75/qwen4/qsa-sm75.patch>)
tunes the Python indexer, not this native CUDA kernel. The following are the
exact upstream inputs for the narrowed CUDA cutset; the port is available under
[Apache 2.0](<LICENSE-APACHE>).

| Pinned upstream region | Used here for |
| --- | --- |
| [topk.cu:18–129](<https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/topk.cu#L18-L129>), [134–249](<https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/topk.cu#L134-L249>) | FP32 vector-size, occupancy and dispatch for Turing |
| [persistent_topk.cuh:616–714](<https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/persistent_topk.cuh#L616-L714>) | One-CTA groups, round-robin row schedule, length clamp and chronological short circuit |
| [topk_histogram_4096.cuh:71–113](<https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/topk_histogram_4096.cuh#L71-L113>), [196–225](<https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/topk_histogram_4096.cuh#L196-L225>) | FP32 bitwise key and the SM75 warp shuffle scans |
| [topk_histogram_4096_overflow.cuh:11–248](<https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/topk_histogram_4096_overflow.cuh#L11-L248>) | Three-pass (11+11+10 bits) histogram rescan and atomic collection; specialized to the initial, non-staging cold path |

The port keeps the 1024-thread launch, 35,968 bytes of dynamic shared memory,
vector lane mapping and scalar tail. With this width there are no multi-CTA
groups and no row ever touches the original cooperative state, so this cutset
removes the workspace and its zeroing. `<=512` visible columns give
chronological IDs followed by `-1`. Above that, strictly greater scores occupy
a prefix, and enough equal-to-pivot scores fill the remaining slots, as in
upstream. Atomic arrival order is **not** a stable sort; do not assume a
bit-identical array or the same subset of tied IDs across builds or schedules.

## Build and qualify

Use a source checkout and compatible CUDA Torch, a toolkit with SM75 support,
a supported host compiler and Ninja. Nothing builds at import. Explicitly
prebuild in the target interpreter before graph capture or serving, preferably
with `TORCH_EXTENSIONS_DIR` pointing to a private experiment cache:

```bash
python -c 'from relic_core.kernels.qwen4_indexer_sm75 import load_extension; print(load_extension().__file__)'
RELIC_TEST_QWEN4_INDEXER_SM75=1 python -m pytest tests/test_qsa_indexer_prefill.py -q
```

The [indexer](<../../kernels/qsa_indexer_prefill.py>) uses the extension
for the default persistent backend within this domain, building it on first
applicable use if it was not prebuilt. This cutset does not change the main
build or wheel. A wider context or a different architecture requires a
caller-registered upstream operator, otherwise exact mode reports an error.
The explicit `topk_backend="torch"` comparison path is not a native substitute.
