# Standalone SM75 NVFP4 Marlin MoE

This directory ports the narrow FP16/E2M1/E4M3, group-16 Marlin MoE arm from
[vLLM v0.34.0 (`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`)](<https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca>).
It is the upstream commit pinned by
[vLLM 2080 Ti Definitive v0.3.4-post1 (`a7009b18fedbe0bbe69ff560c27bd4fd005cd066`)](<https://github.com/weicj/vLLM-2080Ti-Definitive/blob/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/PROJECT_RELEASE.env>),
whose official CUDA image digest is
`sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484`.
The fork's Dockerfile layers Qwen4 registration and Python patches onto that
binary; it does not replace these Marlin CUDA kernels. The code is Apache-2.0;
see [LICENSE](<LICENSE>). Existing Marlin, Neural Magic and vLLM notices are retained.

| Source here | Pinned upstream `csrc/` input or derivation |
| --- | --- |
| `kernel.h`, `marlin_template.h` | `moe/marlin_moe_wna16/{kernel.h,marlin_template.h}`; unchanged apart from SPDX headers |
| `quantization/marlin/{marlin.cuh,marlin_dtypes.cuh,dequant.h,marlin_mma.h}` | Same paths upstream; unchanged apart from SPDX headers |
| `core/scalar_type.hpp` | Same path upstream; replaces Torch's stable header/check with `c10` and `TORCH_CHECK` |
| `repack_kernel.cuh` | CUDA device body from `quantization/marlin/gptq_marlin_repack.cu`, omits the stable-ABI launcher and registration |
| `standalone.cu`, `repack.cu`, `bindings.cpp` | New narrowed ATen/c10/pybind launchers; routing/alignment contract from `moe/moe_align_sum_kernels.cu`, tile/workspace contract from `moe/marlin_moe_wna16/ops.cu` |

Upstream [generation](<https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/quantization/marlin/generate_kernels.py>)
uses `generate_kernels.py 7.5 <moe-dir>` and outputs `sm75_kernel_float16_fe2m1f_float16.cu`
and `kernel_selector.h`. The standalone TU instantiates only the two NVFP4 shapes
observed in CUDA traces on RTX 2080 Ti: `(threads, M/16, N/16, K/16)` of
`(128,1,8,4)` and `(256,4,16,4)`, each two-stage, without M8 or zero-points. This
covers the reference 256/1,792/2,048-row spans and the target 4,096-row span,
but is not a faithful tuning table for arbitrary intermediate shapes and batch sizes.
The device GEMM and repack are pinned; alignment and FP16 epilogues are local.

## Use and qualify

`relic_core.kernels.qwen4_marlin_sm75` builds nothing at import. First explicit
`load_extension()` or `prepare_nvfp4_moe()` uses PyTorch's local C++ extension
cache with an ABI/source-qualified name. Use the target Torch (2.9.1+cu128 on the
serving host), a supported C++17 host compiler, Ninja, and an SM75-capable CUDA
12.x toolkit compatible with that installation (prefer 12.8 for cu128). The
compile flags emit only SM75 SASS and no PTX. A newer stable-ABI vLLM image binary
is not used or required. Set `TORCH_EXTENSIONS_DIR` to a writable experiment
cache; prebuild before starting both workers under any service readiness timeout.
This checkout's original `cuda_kernel` is not changed or replaced.

`prepare_nvfp4_moe(...)` takes one layer of serialized GPU codes, E4M3 group
scales and FP32 `weight_scale_2` globals, then returns a byte-size-preserving
packed bank. Concatenate all gate rows then all up rows before passing the first
projection. Gate/up globals must match per expert; `[E,2]` enforces that check
and `[E]` is an explicit already-checked common global. This path is unclipped
SwiGLU only. As upstream, it drops E4M3 subnormal group scales for FP16 and
applies a factor of 128 to the global scale to offset the fragment encoding.
Neither `input_scale` nor activation quantization is used. Free the original
projection tensors after each repack if the packed bank replaces them. Keeping
an 8.44 GiB raw bank beside a full replacement bank is not a viable 22 GiB plan.

`nvfp4_moe_forward(x, packed, route_weights, route_ids, expert_map=None)` takes
contiguous FP16 `[rows,H]`, top-k FP32 route weights and int32/int64 IDs. It returns
FP16 routed-only outputs: the caller owns shared-expert computation, final cast
and TP all-reduce. IDs may be global with a contiguous int32 `expert_map` or local
without a map. Invalid or foreign routes are skipped; all-foreign rows are zero.
This first cut supports up to 4,096 rows and top-k up to 8, with `H % 256 == 0`
and `I % 128 == 0`. It is eager-only, requires one non-overlapping serving stream
per device, and is not a bit-exact replacement for grouped FP16/FP32 or native
exact rows. The standalone adapter does not change whether experts are owned
whole or sliced across ranks.

`reference_nvfp4_moe(...)` independently decodes the original tensors and uses
Torch FP32 matrix multiplies with the same FP16 storage/epilogue boundaries. Run
CPU `tests/test_qwen4_marlin_sm75.py` first. To build and check the standalone
entry on a real SM75 card, run that test module with
`RELIC_TEST_QWEN4_MARLIN_SM75=1` (opt-in, not run during source review). Before
serving: check unequal globals/subnormal counts on the actual checkpoint,
validate both partition geometries and masked routes, run `/ready` on both ranks,
check resident and peak memory, and compare complete greedy outputs against a
pinned baseline. None of these GPU/serving checks are implied by a CPU pass.
