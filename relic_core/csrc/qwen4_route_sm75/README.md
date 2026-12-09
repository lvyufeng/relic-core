# Qwen4 SM75 E256/top-8 softmax router

This optional operator ports the single `topkGating<8,256,4,16,32,int,__half,SCORING_SOFTMAX>`
specialization observed in the 4,096-token Qwen4 reference prefill. It does not perform
router projection, expert dispatch, bias correction, or expert-parallel ID mapping.

## Provenance and observed path

- Source: [vLLM v0.34.0, commit `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca),
  [`csrc/moe/topk_softmax_kernels.cu`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/moe/topk_softmax_kernels.cu),
  Git blob `b9e8b319b4623e45f31ef84b06e19e631f703874`. The copied device section is
  byte-for-byte unchanged (SHA-256 `6b43a76cd6252cdd1b5c0c26947bc08d9381fdf584261b2c5277c84b6b9b980b`).
  Its header credits the vLLM team and NVIDIA's TensorRT-LLM v0.7.1; both notices and the
  upstream [Apache-2.0 license](LICENSE-APACHE) are retained. The CUDA shuffle macro is from
  the same commit's [`csrc/core/cuda_compat.h`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/core/cuda_compat.h).
- The patched image `vllm-2080ti:0.3.4-post1-vllm0.34.0` uses `Qwen4ExpSparseMoeBlock`,
  which inherits [`Qwen3NextSparseMoeBlock`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen3_next.py).
  The traced checkpoint specifies 256 experts and eight routes; it does not override
  `norm_topk_prob`, so `getattr(config, "norm_topk_prob", True)` enables renormalization.
  The no-bias default [`FusedTopKRouter`](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py)
  passes that flag to the CUDA op and returns the weights directly. The CUDA softmax
  dispatch fixes the routed scaling factor to 1.0. There is no additional quotient op.
- Reference Nsight Systems SQLite shows 120 calls per GPU: 40 each at grid X = 512,
  64, and 448 (2,048, 256, and 1,792 tokens), with `(32,4,1)` threads per block.
  The specialization appears with 34 registers per thread; summed kernel time is
  1.768 ms / 1.816 ms across the two ranks. These are reference measurements, not
  benchmark or parity claims for the port.

## Arithmetic and ABI

```python
from relic_core.kernels.qwen4_route_sm75 import qwen4_route_sm75

weights, expert_ids = qwen4_route_sm75(logits)
```

`logits` is FP16 `[T,256]` on one SM75 device. `weights` and `expert_ids` are
`[T,8]` on that device, FP32 and int32 respectively. The wrapper copies
noncontiguous or misaligned input to packed, 16-byte-aligned storage; it does
not round FP32 or BF16 logits to FP16. The dense ABI has no finished or padding
mask. The original source-row output is internal scratch, as the vLLM router
does not return it to expert dispatch.

Each lane converts eight contiguous logits to FP32 and computes a local max and
exponential sum. Warp reductions use XOR offsets `16,8,4,2,1`. After multiplying
all 256 exponentials by the FP32 reciprocal sum, the kernel clamps nonfinite
probabilities to zero. It then selects eight probabilities in score order,
resolving equal scores toward lower expert IDs even across lanes, and adds the
selected probabilities serially in rank order. The final weights are multiplied
by the reciprocal of that sum (or 1 if it is zero). Do not replace this with
softmax over eight selected logits or divide through an external sum: it would
change the selection of underflow ties and the FP32 rounding points.

## Build and tests

Importing the wrapper does not probe CUDA or compile. An explicit prewarm
(`load_qwen4_route_sm75()`) or the first supported call builds one CUDA
translation unit and one binding through Torch's extension cache. It targets
SM75 SASS only and does not use Torch's newer stable ABI headers or enable
fast math. Use an existing CUDA Torch, nvcc, host C++ compiler, and Ninja.

```sh
python -m pytest tests/test_qwen4_route_sm75.py -q
RELIC_TEST_QWEN4_ROUTE_SM75=1 python -m pytest tests/test_qwen4_route_sm75.py -q
```
