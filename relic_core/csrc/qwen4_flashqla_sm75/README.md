# FlashQLA legacy SM75 Gated DeltaNet prefill

This is the `flashqla_legacy` GDN forward scan shipped in
[vLLM-2080Ti-Definitive v0.3.4-post1](https://github.com/weicj/vLLM-2080Ti-Definitive/tree/a7009b18fedbe0bbe69ff560c27bd4fd005cd066),
not the modern FlashQLA kernel or the RelicLLM recurrent kernel. It is an
explicit opt-in, forward-only op. It does not implement decode, per-token
state snapshots, post-convolution gating, cache management, or scheduling.

## Provenance

- Manager commit `a7009b18fedbe0bbe69ff560c27bd4fd005cd066`, tag `v0.3.4-post1`.
  The pinned
  [`gdn_forward.cu`](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/tools/flashqla_sm75_patches/gdn_forward.cu)
  Git blob is `ef8c1e8f63e8c3c3ca3c23bc886c9ccf35b0d724`;
  [`sm_legacy.py`](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/tools/flashqla_sm75_patches/sm_legacy.py)
  is `c736d11b0d09860fa7851d1c132a8963f7b75869`. Both copies were read with `git show` at the pin.
- Reference image: `vllm-2080ti:0.3.4-post1-vllm0.34.0`, local image ID
  `sha256:70d49e19a084bf6c971dc4b43e92545914dc4abef9f935711044619fb2b4823d`.
  Upstream vLLM image build commit is `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`.
  The installed `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`
  SHA-256 is `fadc706b0108c092559edb04800326b31059da3f2ac9fe040c7203877f345b57`.
  The FlashQLA adapter hunks are in
  [`0001-sm75-flashqla.patch`](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/a7009b18fedbe0bbe69ff560c27bd4fd005cd066/docker/sm75/patches/0001-sm75-flashqla.patch).
- The pinned Dockerfile ships **both** the manager/vLLM Apache-2.0 license
  ([LICENSE-APACHE](LICENSE-APACHE)) and FlashQLA's MIT notice, Copyright (c)
  2026 Qwen, Alibaba ([LICENSE-MIT](LICENSE-MIT)). Both license texts are copied
  from the pin. The installed vLLM Python adapter carries vLLM's Apache-2.0
  contributor notice; the lower-level `sm_legacy.py` identifies its Qwen MIT
  origin. The FlashQLA device code is not relicensed Apache-only here.
- The device helpers and `gdn_forward_kernel` in [gdn_forward.cu](gdn_forward.cu)
  are byte-for-byte from the manager CUDA source (SHA-256
  `5fe2469606c19c74b002335dc0886202cd8780f8983dc52e914c751a2c2312c1` for that
  section). The launch helper changes only `torch::Tensor` to `at::Tensor`.
  For D=128 this is the original `(COLS=4, WIDTH=16)` tile with eight warps per
  block. The host instantiates just four dimensions with the image adapter's
  `(FP16 data, FP32 gate/beta, FP32 state)` types. [bindings.cpp](bindings.cpp)
  keeps Python headers out of nvcc. There is no tile tuning or fast-math flag.

## ABI

```python
from relic_core.kernels.qwen4_flashqla_sm75 import (
    flashqla_legacy_chunk_gated_delta_rule,
    load_flashqla_sm75,
)

# Optional: compile/load ahead of the first request.
load_flashqla_sm75()
output, carry = flashqla_legacy_chunk_gated_delta_rule(
    q, k, v, g, beta, initial_state=carry,
    use_qk_l2norm_in_kernel=True,
)
```

- `q`, `k`: `[B,T,Hq,D]`; `v`: `[B,T,Hv,D]`; `g`, `beta`: `[B,T,Hv]`.
  `Hv` is an integer multiple of `Hq`, with consecutive value heads mapped to
  each key head. `K == V == D`, one of `16, 32, 64, 128`. All inputs are on the
  same SM75 device, with FP16, BF16, or FP32 floating inputs and carry. The
  wrapper makes the converted tensors contiguous.
- `g` is **natural-log decay**, not `exp(g)`; `beta` is already activated, not
  a logit. The image's [fused post-conv preparation](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/third_party/flash_linear_attention/ops/fused_gdn_prefill_post_conv.py)
  supplies both in FP32, including `sigmoid(b.float())`. Converting an already
  rounded BF16 beta in the adapter cannot restore those bits.
- With optional normalization, use FP32 `x * rsqrt(sum(x*x) + 1e-6)`, round
  to the original Q/K dtype as in vLLM's
  [FLA norm](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/third_party/flash_linear_attention/ops/l2norm.py),
  then cast to FP16. When given Q/K already normalized by the upstream
  fused preparation, pass `use_qk_l2norm_in_kernel=False`, as the image does.
  The Torch reduction here matches the formula and cast order, not Triton's
  reduction tree; a rounding-boundary value need not be bit-identical.
- State is `[N,Hv,V,K]`, **not** the `[N,Hv,K,V]` of the current
  [Relic native op](../qwen4_exp_gated_delta.cu). Transpose the two inner axes
  before handing a Relic state to FlashQLA and transpose back before handing
  a FlashQLA state to the existing Relic recurrence. A contiguous FP32 carry is
  updated **in place**, including with `output_final_state=False`; use a clone
  if the old state must survive. For lower-precision or noncontiguous carry,
  the update goes to the contiguous FP32 working copy. `None` initializes the
  scan to zero and yields FP32 carry; otherwise final carry is cast back to the
  input state dtype. Output `[B,T,Hv,D]` is produced in FP16 and then cast back to
  `v.dtype`. Keep carry in FP32 to avoid an extra quantization at chunk boundaries.
- Dense inputs use `N == B` and `cu_seqlens=None`, with no CPU read on the scan
  path. Packed inputs use `B == 1`, CUDA int32 `cu_seqlens` of length `N+1`, and
  one state per span. The port validates packed offsets with a synchronous read
  (start at 0, end at `T`, nondecreasing; empty spans are allowed). This guards
  the unchanged CUDA code against invalid device indexing. One span selects the
  same dense scan as the installed adapter. The packed checked path is not
  suitable for CUDA graph capture.

For a value-by-key matrix `S` at one token, the recurrence is:

```
a = exp(g)
delta = beta * (v - a * (S @ k))
S = a * S + delta[:, None] * k[None, :]
y = (S @ q) * D**-0.5
```

The readout uses the updated state even for the first token of a chunk. The
upstream accumulation and `__expf`/`fmaf` are retained. Compared with the
existing Relic native recurrence, this port uses the upstream FP16 Q/K/V and
FP32 beta instead of FP32 normalized Q/K and BF16 V/beta, the opposite state
layout, distinct warp scheduling, and no per-token output states. Outputs are
not expected to be bitwise identical to the existing Relic op.

## Build and verification

Importing the wrapper neither probes CUDA nor invokes a compiler. The first
explicit load/call uses PyTorch's lazy extension cache (`TORCH_EXTENSIONS_DIR`
can override its location). It builds one CUDA translation unit and one small
C++ binding with `-O3` and `sm_75` SASS only. It does not change the ordinary
Relic build or require Triton, TileLang, or vLLM. Build prerequisites are a CUDA
Torch, a compatible host C++ compiler, nvcc, and Ninja. Although the reference
image uses CUDA 13.0.2, this port needs no CUDA 13 API: compile, link, and import
were verified with Torch `2.9.1+cu128` and nvcc `12.4.131` with all GPUs masked.

The supplied 4,096-token, video-free TP2 reference trace used FP16 activations,
FP32 recurrent carry and `D=128` (`Hq=8`, `Hv=16` per rank). Each GPU recorded
90 `gdn_forward_kernel<Half,float,float,128,4,16>` launches (30 layers over
`2048 -> 256 -> 1792` tokens); the sums were 170.266 and 172.653 ms. These are
reference scan timings, not measurements or performance claims for this port.

From the repository root:

```sh
python -m pytest tests/test_qwen4_flashqla_sm75.py -q
RELIC_TEST_QWEN4_FLASHQLA_SM75=1 python -m pytest tests/test_qwen4_flashqla_sm75.py -q
```

The second command opts in to NVIDIA SM75 kernel tests against an independent
serial Torch oracle. It also checks FP32 carry continuity on the traced split.
