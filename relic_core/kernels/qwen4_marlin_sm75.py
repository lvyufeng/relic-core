# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Layout and scale preparation adapted from vLLM 62d4bc3c, see the standalone source README.
"""Optional SM75 ModelOpt NVFP4 MoE. Importing this module does not build CUDA code."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

__all__ = ["PackedNvfp4MoE", "load_extension", "prepare_nvfp4_moe", "nvfp4_moe_forward", "reference_nvfp4_moe"]

_SOURCE = Path(__file__).resolve().parents[1] / "csrc" / "qwen4_marlin_sm75"
_INPUTS = ("bindings.cpp", "repack.cu", "standalone.cu")


@dataclass(frozen=True)
class PackedNvfp4MoE:
    """Read-only Marlin tiles; no reference to the original ModelOpt tensors."""

    gate_up: torch.Tensor
    gate_up_scale_bytes: torch.Tensor
    gate_up_global: torch.Tensor
    down: torch.Tensor
    down_scale_bytes: torch.Tensor
    down_global: torch.Tensor


def _require_sm75(device: torch.device) -> None:
    if device.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(device) != (7, 5):
        raise ValueError("NVFP4 Marlin requires a CUDA SM75 device")


@lru_cache(maxsize=1)
def load_extension():
    """Compile once on explicit use, against the importing process's Torch ABI."""
    from torch.utils.cpp_extension import CUDA_HOME, load

    if not torch.version.cuda or torch.version.hip or CUDA_HOME is None:
        raise RuntimeError("NVFP4 Marlin needs CUDA Torch and a CUDA compiler toolkit (CUDA_HOME)")
    if any(not (_SOURCE / name).is_file() for name in _INPUTS):
        raise RuntimeError(f"NVFP4 Marlin CUDA sources are missing from {_SOURCE}")
    # The extension has its own name/cache entry, never replaces relic-core's cuda_kernel,
    # and is built against the local Torch headers and libraries, not vLLM's stable ABI.
    digest = hashlib.sha256(str(torch.__version__).encode())
    if hasattr(torch, "compiled_with_cxx11_abi"):
        digest.update(str(torch.compiled_with_cxx11_abi()).encode())
    for source in sorted(_SOURCE.rglob("*")):
        if source.is_file() and source.suffix in {".h", ".hpp", ".cuh", ".cu", ".cpp"}:
            digest.update(source.relative_to(_SOURCE).as_posix().encode())
            digest.update(source.read_bytes())
    return load(
        name=f"relic_qwen4_marlin_sm75_{digest.hexdigest()[:12]}",
        sources=[str(_SOURCE / name) for name in _INPUTS],
        extra_include_paths=[str(_SOURCE)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3", "--expt-relaxed-constexpr", "-gencode=arch=compute_75,code=sm_75",
            "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        with_cuda=True,
    )


def _group_bytes(scales: torch.Tensor, expected: tuple[int, ...], device: torch.device) -> torch.Tensor:
    if (scales.dtype not in (torch.uint8, torch.float8_e4m3fn) or scales.device != device
            or tuple(scales.shape) != expected or not scales.is_contiguous()):
        raise ValueError(f"group scales must be contiguous raw E4M3 bytes on {device}, shape {expected}")
    raw = scales.view(torch.uint8)
    if bool((raw >= 0x7F).any().item()):
        raise ValueError("NVFP4 group scales must be finite, nonnegative E4M3 values")
    return raw


def _checked_global(value: torch.Tensor, experts: int, device: torch.device, *, gate_up: bool) -> torch.Tensor:
    if value.device != device or value.dtype is not torch.float32:
        raise ValueError(f"global weight scales must use FP32 on {device}")
    if gate_up and tuple(value.shape) == (experts, 2):
        if not torch.equal(value[:, 0], value[:, 1]):
            raise ValueError("shared Marlin gate/up requires equal gate and up globals for each expert")
        value = value[:, 0]
    if tuple(value.shape) != (experts,):
        raise ValueError("global weight scales must be [experts], or equal [experts, 2] for gate/up")
    if not bool((torch.isfinite(value) & (value > 0) & (value <= torch.finfo(torch.float32).max / 128)).all().item()):
        raise ValueError("global NVFP4 weight scales must stay positive and finite after the factor 128")
    return value.contiguous()


def _marlin_scale_bytes(raw: torch.Tensor) -> torch.Tensor:
    """Pinned group-16 scale permutation and FP16-target unsigned scale encoding."""
    experts, n, groups = raw.shape
    # Relative to E4M3[expert, output, input_group], transpose to [expert, group, output],
    # transpose each 8x8 output slice, then interleave every four lanes as 0, 2, 1, 3.
    order = torch.arange(64, device=raw.device).reshape(8, 8).t().reshape(16, 4)
    order = order[:, [0, 2, 1, 3]].reshape(-1)
    ordered = raw.transpose(-1, -2).reshape(-1, 64).index_select(1, order)
    scales = ordered.view(torch.float8_e4m3fn).to(torch.float16).mul_(128)
    scales.masked_fill_(scales < 2, 0)
    # The Marlin fragment loader shifts these bytes right one bit to get half2 scales.
    return (scales.view(torch.int16).bitwise_left_shift(1).view(torch.uint8)[:, 1::2]
            .contiguous().view(experts, groups, n))


def _check_serialized(
    gate_up_codes, gate_up_scales, gate_up_global, down_codes, down_scales, down_global,
):
    if gate_up_codes.ndim != 3 or down_codes.ndim != 3:
        raise ValueError("ModelOpt gate/up and down codes must be rank-three uint8 tensors")
    experts, twice_inter, half_hidden = gate_up_codes.shape
    if twice_inter % 2:
        raise ValueError("gate/up output must contain two equal-width projections")
    inter, hidden = twice_inter // 2, half_hidden * 2
    device = gate_up_codes.device
    if (tuple(down_codes.shape) != (experts, hidden, inter // 2)
            or any(t.dtype is not torch.uint8 or t.device != device or not t.is_contiguous()
                   for t in (gate_up_codes, down_codes))
            or not 1 <= experts <= 992 or not 0 < hidden <= 8192 or not 0 < inter <= 4096
            or hidden % 256 or inter % 128):
        raise ValueError("unsupported ModelOpt geometry (hidden % 256, intermediate % 128)")
    raw_gu = _group_bytes(gate_up_scales, (experts, 2 * inter, hidden // 16), device)
    raw_dn = _group_bytes(down_scales, (experts, hidden, inter // 16), device)
    gu = _checked_global(gate_up_global, experts, device, gate_up=True)
    dn = _checked_global(down_global, experts, device, gate_up=False)
    return raw_gu, raw_dn, gu, dn


@torch.inference_mode()
def prepare_nvfp4_moe(
    gate_up_codes: torch.Tensor, gate_up_scales: torch.Tensor, gate_up_global: torch.Tensor,
    down_codes: torch.Tensor, down_scales: torch.Tensor, down_global: torch.Tensor,
) -> PackedNvfp4MoE:
    """Repack one layer once on SM75 from serialized ModelOpt W4A16 tensors.

    Codes are contiguous uint8 ``[E, 2*I, H/2]`` (all gate rows, then all up rows)
    and ``[E, H, I/2]`` with low nibble first. Group scales store positive or zero
    E4M3 ``[E, 2*I, H/16]`` and ``[E, H, I/16]``. Globals are raw, *multiplicative*
    ``weight_scale_2`` values; ``input_scale`` is not used. This path does not
    support SwiGLU clipping or differing gate/up globals. It intentionally
    zeros E4M3 subnormals (<2**-6) as the pinned FP16-target Marlin path does.
    """
    _require_sm75(gate_up_codes.device)
    raw_gu, raw_dn, gu, dn = _check_serialized(
        gate_up_codes, gate_up_scales, gate_up_global, down_codes, down_scales, down_global,
    )
    ops = load_extension()
    return PackedNvfp4MoE(
        ops.repack_projection(gate_up_codes), _marlin_scale_bytes(raw_gu), gu * 128,
        ops.repack_projection(down_codes), _marlin_scale_bytes(raw_dn), dn * 128,
    )


@torch.inference_mode()
def nvfp4_moe_forward(
    x: torch.Tensor, packed: PackedNvfp4MoE, route_weights: torch.Tensor,
    route_ids: torch.Tensor, expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return this rank's routed-only FP16 output. Caller owns any shared expert/TP sum.

    ``x`` is contiguous FP16 ``[rows,H]``. Routes are FP32 weights and int32 or
    int64 IDs, both ``[rows,top_k]``. Unsupported IDs are ignored; if provided,
    contiguous int32 ``expert_map[global_id]`` gives a local packed row or -1.
    Expert ownership and TP slicing are application decisions. This eager probe
    accepts 1..4096 rows and top-k <= 8. Use one serving stream per device; do not
    overlap persistent Marlin launches across streams or capture CUDA graphs.
    """
    _require_sm75(x.device)
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("standalone NVFP4 Marlin does not support CUDA graph capture")
    return load_extension().forward(
        x, packed.gate_up, packed.gate_up_scale_bytes, packed.gate_up_global,
        packed.down, packed.down_scale_bytes, packed.down_global,
        route_weights, route_ids, expert_map,
    )


def _decode_projector(codes: torch.Tensor, scale_bytes: torch.Tensor) -> torch.Tensor:
    """Independent unpacker: decode original nibbles/scales, not Marlin permutations."""
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=codes.device)
    lo, hi = codes.bitwise_and(15), codes.bitwise_right_shift(4)
    nibbles = torch.stack((lo, hi), dim=-1).flatten(-2).long()
    values = levels[nibbles.bitwise_and(7)]
    values = torch.where(nibbles >= 8, -values, values)
    # E4M3's normalized branch: magnitude=(1+mantissa/8)*2**(exponent-7).
    raw = scale_bytes.int()
    exponent = raw.bitwise_right_shift(3)
    mantissa = raw.bitwise_and(7)
    scales = torch.ldexp(1.0 + mantissa.float() / 8.0, exponent - 7)
    scales.masked_fill_(exponent == 0, 0.0)  # The pinned SM75 E4M3 scale conversion drops subnormals.
    return (values * scales.repeat_interleave(16, dim=-1) / 128).half().float()


@torch.inference_mode()
def reference_nvfp4_moe(
    x: torch.Tensor,
    gate_up_codes: torch.Tensor, gate_up_scales: torch.Tensor, gate_up_global: torch.Tensor,
    down_codes: torch.Tensor, down_scales: torch.Tensor, down_global: torch.Tensor,
    route_weights: torch.Tensor, route_ids: torch.Tensor, expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Small correctness oracle with explicit FP16 boundaries and FP32 Torch matmuls.

    This decodes serialized tensors independently of repack and CUDA and is not
    a performance fallback. CPU is recommended to avoid TF32 on newer CUDA GPUs.
    """
    raw_gu, raw_dn, gu, dn = _check_serialized(
        gate_up_codes, gate_up_scales, gate_up_global, down_codes, down_scales, down_global,
    )
    device = gate_up_codes.device
    experts = raw_gu.shape[0]
    hidden = down_codes.size(1)
    if (x.device != device or x.dtype is not torch.float16 or x.ndim != 2 or x.size(1) != hidden
            or route_ids.ndim != 2 or route_ids.size(0) != x.size(0)
            or not 1 <= route_ids.size(1) <= 8 or route_ids.shape != route_weights.shape
            or route_ids.dtype not in (torch.int32, torch.int64) or route_weights.dtype is not torch.float32
            or route_ids.device != device or route_weights.device != device):
        raise ValueError("invalid reference activations or routes")
    rows, topk = route_ids.shape
    ids = route_ids.long().flatten()
    if expert_map is not None:
        if (expert_map.dtype is not torch.int32 or expert_map.device != device or expert_map.ndim != 1
                or not experts <= expert_map.numel() <= 992):
            raise ValueError("invalid reference expert map")
        valid = (ids >= 0) & (ids < expert_map.numel())
        mapped = expert_map[ids.clamp(0, expert_map.numel() - 1)]
        ids = torch.where(valid, mapped, -1)
    route_w = route_weights.flatten()
    partials = torch.zeros((rows * topk, hidden), dtype=torch.float16, device=device)
    for expert in range(experts):
        route = (ids == expert).nonzero().flatten()
        if not route.numel():
            continue
        tokens = torch.div(route, topk, rounding_mode="floor")
        a = x.index_select(0, tokens).float()
        g, u = ((a @ _decode_projector(gate_up_codes[expert], raw_gu[expert]).T)
                * (gu[expert] * 128)).half().chunk(2, dim=-1)
        mid = (F.silu(g.float()).half().float() * u.float()).half().float()
        y = (mid @ _decode_projector(down_codes[expert], raw_dn[expert]).T).half()
        # The Marlin GEMM2 weights terminal FP16 values by an FP16 global/router factor.
        weighted = y * (route_w[route, None] * (dn[expert] * 128)).half()
        partials.index_copy_(0, route, weighted)
    slots = partials.view(rows, topk, hidden)
    out = torch.zeros((rows, hidden), dtype=torch.float32, device=device)
    for slot in range(topk):
        out.add_(slots[:, slot].float())
    return out.half()
