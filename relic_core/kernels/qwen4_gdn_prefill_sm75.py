# SPDX-License-Identifier: Apache-2.0
"""Standalone FP16 SM75 prefill preparation and gated output normalization.

The kernels are copied from the vLLM v0.34.0 image build at
62d4bc3c7e33b1b6c906e233e6af2d3506c482ca, shipped by vLLM-2080Ti-Definitive
v0.3.4-post1 (manager a7009b18fedbe0bbe69ff560c27bd4fd005cd066). Sources in
vllm/third_party/flash_linear_attention/ops:

- fused_gdn_prefill_post_conv.py, Git blob 2975ea15722f8a2131e611393f59fc3fe7c640c7;
- layernorm_guard.py, Git blob b51bcdabcb983eed262189ce68d992f0fa38d62b.

The pinned Qwen4 checkpoint uses sigmoid output gating, head dimension 128,
and FP32 recurrent state. The traced image ran FP16 activations with 8 Q/K and
16 V heads per TP2 rank. Prep used 16 tokens per CTA (4 warps, 2 stages); norm
used 4 flattened head rows per CTA (1 warp). Neither op touches the recurrent
state or represents a convolution, projection, or decode operation. Importing
this wrapper does not require Triton; the kernels are imported on first use.
"""

from __future__ import annotations

import math
from numbers import Real

import torch

__all__ = ["fused_post_conv_prep", "gated_rms_norm"]

_HEAD_DIM = 128
_PREP_BLOCK_T = 16
_PREP_EPS = 1e-6


def _kernels():
    try:
        from . import qwen4_gdn_prefill_sm75_kernels
    except ModuleNotFoundError as exc:
        if exc.name in ("triton", "triton.language"):
            raise RuntimeError("Qwen4 FP16 GDN prefill requires Triton") from exc
        raise
    return qwen4_gdn_prefill_sm75_kernels


def _tensors(first: torch.Tensor, *rest: torch.Tensor) -> None:
    if any(t.layout != torch.strided or t.device != first.device for t in (first, *rest)):
        raise ValueError("Qwen4 GDN prefill tensors must be strided and on the same device")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (first, *rest)):
        raise ValueError("Qwen4 GDN prefill is forward-only; use inference mode or detach inputs")


def _sm_count(device: torch.device) -> int:
    if device.type != "cuda" or torch.version.hip is not None:
        raise RuntimeError("Qwen4 FP16 GDN prefill requires NVIDIA CUDA SM75")
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (7, 5):
        raise RuntimeError("Qwen4 FP16 GDN prefill requires NVIDIA CUDA SM75")
    return props.multi_processor_count


def _fp16_matrix(x: torch.Tensor, name: str) -> None:
    if x.ndim != 2 or x.dtype != torch.float16:
        raise ValueError(f"{name} must be a 2D FP16 tensor")


def _weight(x: torch.Tensor, name: str) -> None:
    if x.ndim != 1 or x.dtype not in (torch.float16, torch.float32):
        raise ValueError(f"{name} must be a vector of FP16 or FP32 weights")


def fused_post_conv_prep(
    conv_output: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare the inputs for the legacy FlashQLA prefill scan in one launch.

    ``conv_output`` is post-activation FP16 ``[T, (2*Hq + Hv)*128]`` in
    contiguous-feature Q/K/V order. ``a`` and ``b`` are FP16, nonactivated
    ``[T, Hv]`` logits. These three inputs allow row stride but must have
    contiguous features. ``A_log`` and ``dt_bias`` are contiguous ``[Hv]``
    weight vectors. The returned Q/K/V are FP16 ``[T, heads, 128]``; Q/K
    are already L2-normalized. The FP32 ``[T, Hv]`` outputs are natural-log
    decay ``g`` and activated ``beta``. Add a batch axis for the scan and
    pass ``use_qk_l2norm_in_kernel=False`` there.
    """
    _tensors(conv_output, a, b, A_log, dt_bias)
    for name, x in (("conv_output", conv_output), ("a", a), ("b", b)):
        _fp16_matrix(x, name)
        if x.stride(-1) != 1:
            raise ValueError(f"{name} must have contiguous features")
    for name, x in (("A_log", A_log), ("dt_bias", dt_bias)):
        _weight(x, name)
        if x.stride(0) != 1:
            raise ValueError(f"{name} must be contiguous")
    hq, hv = num_k_heads, A_log.numel()
    if type(hq) is not int or hq <= 0 or hv == 0 or hv % hq:
        raise ValueError("Hq and Hv must be positive, and Hv must be divisible by Hq")
    tokens, width = conv_output.shape
    if width != (2 * hq + hv) * _HEAD_DIM:
        raise ValueError("conv_output must be [T, (2*Hq + Hv)*128]")
    if a.shape != (tokens, hv) or b.shape != a.shape or dt_bias.shape != A_log.shape:
        raise ValueError("a and b must be [T, Hv]; A_log and dt_bias must be [Hv]")
    _sm_count(conv_output.device)

    q = conv_output.new_empty((tokens, hq, _HEAD_DIM))
    k = conv_output.new_empty(q.shape)
    v = conv_output.new_empty((tokens, hv, _HEAD_DIM))
    g = conv_output.new_empty((tokens, hv), dtype=torch.float32)
    beta = conv_output.new_empty(g.shape, dtype=torch.float32)
    if tokens:
        blocks = (tokens + _PREP_BLOCK_T - 1) // _PREP_BLOCK_T
        with torch.cuda.device(conv_output.device):
            _kernels()._fused_post_conv_kernel[(blocks, hq + hv)](
                mixed_qkv_ptr=conv_output,
                a_ptr=a, b_ptr=b, A_log_ptr=A_log, dt_bias_ptr=dt_bias,
                q_ptr=q, k_ptr=k, v_ptr=v, g_ptr=g, beta_ptr=beta,
                stride_x_tok=conv_output.stride(0),
                stride_a_tok=a.stride(0), stride_b_tok=b.stride(0),
                stride_q_tok=q.stride(0), stride_k_tok=k.stride(0), stride_v_tok=v.stride(0),
                L=tokens, H=hq, HV=hv, K=_HEAD_DIM, V=_HEAD_DIM,
                APPLY_L2NORM=True, L2NORM_EPS=_PREP_EPS,
                OUTPUT_G_EXP=False, SOFTPLUS_THRESHOLD=20.0,
                BLOCK_T=_PREP_BLOCK_T, BK=_HEAD_DIM, BV=_HEAD_DIM,
                num_warps=4, num_stages=2,
            )
    return q, k, v, g, beta


def _norm_rows_per_block(rows: int, sm_count: int) -> int:
    # Upstream calc_rows_per_block, capped at four. The traced long shapes
    # select four; retaining the selector also permits tail and empty tests.
    rows_per_tile = (rows + 2 * sm_count - 1) // (2 * sm_count)
    return min(1 << max(0, (rows_per_tile - 1).bit_length()), 4)


def gated_rms_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply per-head RMSNorm before sigmoid gating for the traced checkpoint.

    ``x`` is the FP16 output of the scan, ``z`` the raw FP16 gate logits,
    both flattened to ``[T*Hv, 128]``. ``weight`` is shared over heads and
    has shape ``[128]``. RMS, multiply by weight, and multiply by
    ``sigmoid(z)`` are FP32, with a single final store to FP16. This does
    not apply SiLU, pre-multiply by the gate, or use ``1 + weight``.
    """
    _tensors(x, z, weight)
    _fp16_matrix(x, "x")
    _fp16_matrix(z, "z")
    _weight(weight, "weight")
    rows, width = x.shape
    if width != _HEAD_DIM or z.shape != x.shape or weight.shape != (width,):
        raise ValueError("x and z must be [rows, 128]; weight must be [128]")
    if not isinstance(eps, Real) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite host float")
    sm_count = _sm_count(x.device)

    # Upstream input_guard makes these contiguous before the launch.
    x, z, weight = x.contiguous(), z.contiguous(), weight.contiguous()
    y = torch.empty_like(x)
    if rows:
        # Keep the upstream FP32 Rstd write even though inference discards it.
        rstd = x.new_empty((rows,), dtype=torch.float32)
        rows_per_block = _norm_rows_per_block(rows, sm_count)
        blocks = (rows + rows_per_block - 1) // rows_per_block
        with torch.cuda.device(x.device):
            _kernels().layer_norm_fwd_kernel[(blocks, 1)](
                x, y, weight, None, z, None, rstd,
                x.stride(0), y.stride(0), z.stride(0), rows, width, float(eps),
                BLOCK_N=_HEAD_DIM, ROWS_PER_BLOCK=rows_per_block,
                HAS_BIAS=False, HAS_Z=True, NORM_BEFORE_GATE=True,
                IS_RMS_NORM=True, ACTIVATION="sigmoid", num_warps=1,
            )
    return y
