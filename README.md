# relic-core

Shared **torch operator library for older accelerators**: CUDA `sm_75` (RTX 2080 Ti) and CPU host
ops used by the offload path. It holds **no model code and no engine** — it is the operator layer
that [RelicLLM](https://github.com/lvyufeng/RelicLLM) and
[PocketLLM](https://github.com/lvyufeng/PocketLLM) both depend on.

## Layout

| Path | What it is |
|---|---|
| `relic_core/csrc/` | C++/CUDA sources, built into the extension modules |
| `relic_core/kernels/` | the Python op layer (`ops.py` dispatch, `cuda_loader.py` extension lookup) |

Where the boundary with the model side runs — in particular why the GGUF op wrapper is *not* here —
is in [`docs/split_boundary.md`](docs/split_boundary.md), with the greps that check it.

## Build

```bash
pip install -e . --no-build-isolation --no-deps
```

Both flags matter, for different reasons.

`--no-build-isolation` is required because `setup.py` imports `torch.utils.cpp_extension` at module
level: a Torch resolved fresh into an isolated build env is not the one the extensions must link
against.

`--no-deps` is required because Torch is resolved from the environment, not from PyPI — the
dependency is `torch>=2.0` with no upper bound, and the box this is developed on runs a torch newer
than any pin would pick. Without the flag pip may reinstall a *different* torch and rebuild every
kernel in the tree against the wrong ABI. Install it explicitly first if the environment has none.

`TORCH_CUDA_ARCH_LIST` defaults to `7.5;8.6;8.9`, which serves the RTX 2080 Ti this library was
written for, the RTX 3090, and the RTX 4090 that runs the same sources through sm_89 device code; do
not drop the sm_75-specific kernel paths, and do not drop `7.5` from the default. Volta is not in the
list on purpose: CUDA 13 removed offline compilation for it, so a V100 artifact is a second build from
a CUDA 12.x toolkit rather than an entry here.

If the environment's torch is built against a CUDA version with no matching toolkit on the box,
point the build at the nearest one that exists rather than the one torch names — `torch` does not
check the minor version, but `nvcc` must be on `PATH` ahead of any other toolkit:

```bash
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
```

Three extensions are produced, under their original names so downstream loaders keep working:
`cuda_kernel`, `deepseek_cpu_moe_ext`, `moe_dispatch_cuda_ext`.

## Provenance

Extracted with `git-filter-repo` from the PocketLLM monorepo (`src/csrc/`, `src/kernels/`),
history preserved. The package was renamed `src.kernels` → `relic_core.kernels` so it cannot
collide with a runtime's own `src` package on `sys.path`.

The [Qwen4 sparse paged GQA op](relic_core/kernels/qsa_sparse_paged_attention.py) ports the
SM75 prefill implementation installed in `vllm-2080ti:0.3.4-post1-vllm0.34.0`. Its
[kernel source](relic_core/kernels/_qsa_sparse_paged_attention_kernels.py) records the exact
image digest, source hash and build commit. The port retains the vLLM copyright and
[Apache 2.0 license](LICENSE-APACHE).

Other optional prefill operators from the same image:

- [Short persistent QSA indexer](relic_core/csrc/qwen4_indexer_sm75/README.md) and [packed NVFP4 Marlin MoE](relic_core/csrc/qwen4_marlin_sm75/README.md).
- [FP16 router with FP32 route weights](relic_core/csrc/qwen4_route_sm75/README.md) and [hyperconnection kernels](relic_core/kernels/qwen4_hc_sm75.py).
- [QSA head RMSNorm and text RoPE](relic_core/kernels/qwen4_qsa_rope_sm75.py), matching the separate FP16 preparation kernel on SM75, not a fused FP8 cache writer.
- [FlashQLA legacy GDN scan](relic_core/csrc/qwen4_flashqla_sm75/README.md), [four-tap causal convolution](relic_core/kernels/qwen4_gdn_conv_sm75.py), and [GDN preparation and gated RMSNorm](relic_core/kernels/qwen4_gdn_prefill_sm75.py).
- [PLE hashing and mapped host lookup](relic_core/kernels/qwen4_ple_sm75.py) and [PLE gate and dilated convolution](relic_core/kernels/qwen4_ple_compute_sm75.py).

The CUDA extensions build on explicit use in the caller's Torch ABI. Upstream notices are
retained alongside the sources. A passing operator test does not establish end-to-end token
or throughput parity.

### Opt-in stable selection and readers

Three additions are opt-in and none of them is a default.

- [`qsa_indexer_prefill`](relic_core/kernels/qsa_indexer_prefill.py) gains a branch, taken only
  with `reference_dispatch=True`, that replaces the native atomic top-k insertion with a stable
  descending sort. Equal scores then break ties by ascending logical group, so both membership
  and order are fixed across runs. The native path is unchanged and stays the default.
- [`qsa_dense_reader_sm75`](relic_core/kernels/qsa_dense_reader_sm75.py) reads the selected rows
  through dense tensor-core contractions over a predecoded FP16 view of the live prefix. It keeps
  the indexer's selected list as given — rows outside it keep probability zero — but its
  accumulation and softmax order differ from the pinned reader, so its tokens are audited rather
  than assumed equal.
- [`qsa_flat_reader_sm75`](relic_core/kernels/qsa_flat_reader_sm75.py) is the sparse reader with
  a tunable tile configuration, and
  [`qsa_predecode_sm75`](relic_core/kernels/qsa_predecode_sm75.py) produces the reference's
  internal FP16 form of raw E4M3 bytes rather than ordinary dequantization.

The dense and flat readers assert the measured Qwen4-35B-A3B TP2 prefill shapes and refuse
anything else instead of adapting.
