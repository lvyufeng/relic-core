// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Modified for relic-core: restricted to FP32, K=512, width <=1024, and
// the single-CTA-per-group short path; no inter-CTA radix state.
// Exact upstream line ranges and license are documented in README.md.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace relic_core::qwen4_indexer_sm75 {

constexpr uint32_t kTopK = 512;
constexpr uint32_t kMaxVisible = 1024;
constexpr uint32_t kThreadsPerBlock = 1024;
constexpr uint32_t kWarpSize = 32;
// Retain the original persistent launch's minimum dynamic shared memory.
constexpr size_t kSmemMedium = 35968;
static_assert(kThreadsPerBlock == kWarpSize * kWarpSize);

// Float32 score -> ordered key, including the source's bitwise sign handling.
__device__ __forceinline__ uint32_t convert_to_uint32_v2(float x) {
  // Read the bits through an opaque move: otherwise nvcc can lower
  // `bits | 0x80000000u` to a floating point op and canonicalize NaN.
  uint32_t bits;
  asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(x));
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ uint32_t warp_inclusive_sum(uint32_t lane,
                                                       uint32_t v) {
#pragma unroll
  for (uint32_t o = 1; o < 32; o *= 2) {
    uint32_t n = __shfl_up_sync(0xFFFFFFFF, v, o);
    if (lane >= o) v += n;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_reduce_sum_full(uint32_t v) {
#pragma unroll
  for (uint32_t mask = kWarpSize >> 1; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFF, v, mask);
  }
  return v;
}

// Preserve the source's aligned vector scan, lane mapping and scalar tail.
template <uint32_t VecSize, typename Visit>
__device__ __forceinline__ void scan_scores(const float* __restrict__ scores,
                                            uint32_t length, Visit visit) {
  static_assert(VecSize == 1 || VecSize == 2 || VecSize == 4);
  const uint32_t tx = threadIdx.x;
  if constexpr (VecSize == 1) {
    for (uint32_t idx = tx; idx < length; idx += kThreadsPerBlock) {
      visit(idx, scores[idx]);
    }
  } else {
    const uint32_t aligned_length = length - length % VecSize;
    for (uint32_t base = tx * VecSize; base < aligned_length;
         base += kThreadsPerBlock * VecSize) {
      if constexpr (VecSize == 4) {
        const float4 values = *reinterpret_cast<const float4*>(scores + base);
        visit(base, values.x);
        visit(base + 1, values.y);
        visit(base + 2, values.z);
        visit(base + 3, values.w);
      } else {
        const float2 values = *reinterpret_cast<const float2*>(scores + base);
        visit(base, values.x);
        visit(base + 1, values.y);
      }
    }
    for (uint32_t idx = aligned_length + tx; idx < length;
         idx += kThreadsPerBlock) {
      visit(idx, scores[idx]);
    }
  }
}

// Wide radix layout: 11 + 11 + 10 bits over the ordered FP32 key.
struct ExactRadixTraits {
  static constexpr uint32_t kBins = 2048;
  static constexpr uint32_t kRounds = 3;

  __device__ static constexpr uint32_t shift(uint32_t round) {
    return round == 0 ? 21 : (round == 1 ? 10 : 0);
  }

  __device__ static constexpr uint32_t digit_mask(uint32_t round) {
    return round < 2 ? 0x7FFu : 0x3FFu;
  }

  __device__ static constexpr uint32_t prefix_mask(uint32_t round) {
    return round == 0 ? 0u : (round == 1 ? 0xFFE00000u : 0xFFFFFC00u);
  }
};

// Upstream exact_topk_rescan specialized to StartRound=0 and
// FinalCandidateCapacity=0 (the short cold path used by persistent_topk).
template <uint32_t VecSize>
__device__ void exact_topk_rescan(const float* __restrict__ scores,
                                  int32_t* __restrict__ output,
                                  uint32_t length, void* _smem) {
  using Radix = ExactRadixTraits;
  constexpr uint32_t kHistogramBins = Radix::kBins;
  static_assert(kHistogramBins % kThreadsPerBlock == 0);
  struct ExactSmem {
    uint32_t histogram[kHistogramBins];
    uint32_t warp_sum[kThreadsPerBlock / kWarpSize];
    uint32_t prefix;
    uint32_t remaining;
    uint32_t output_counter;
  };
  static_assert(sizeof(ExactSmem) <= kSmemMedium);
  auto* smem = static_cast<ExactSmem*>(_smem);
  const uint32_t tx = threadIdx.x;

  if (tx == 0) {
    smem->prefix = 0;
    smem->remaining = kTopK;
  }
  __syncthreads();

#pragma unroll
  for (uint32_t round = 0; round < Radix::kRounds; ++round) {
    for (uint32_t bin = tx; bin < kHistogramBins; bin += kThreadsPerBlock) {
      smem->histogram[bin] = 0;
    }
    __syncthreads();

    const uint32_t shift = Radix::shift(round);
    const uint32_t digit_mask = Radix::digit_mask(round);
    const uint32_t prefix_mask = Radix::prefix_mask(round);
    const uint32_t prefix = smem->prefix;
    scan_scores<VecSize>(scores, length, [&](uint32_t, float score) {
      const uint32_t ordered = convert_to_uint32_v2(score);
      const uint32_t ordered_prefix = ordered & prefix_mask;
      if (ordered_prefix == prefix) {
        atomicAdd(&smem->histogram[(ordered >> shift) & digit_mask], 1);
      }
    });
    __syncthreads();

    constexpr uint32_t kBinsPerThread = kHistogramBins / kThreadsPerBlock;
    uint32_t counts[kBinsPerThread];
    uint32_t local_sum = 0;
#pragma unroll
    for (uint32_t i = 0; i < kBinsPerThread; ++i) {
      counts[i] = smem->histogram[tx * kBinsPerThread + i];
      local_sum += counts[i];
    }

    // Snapshot remaining first; the barrier below precedes every update.
    const uint32_t remaining = smem->remaining;
    const uint32_t lane = tx % kWarpSize;
    const uint32_t warp = tx / kWarpSize;
    const uint32_t warp_inclusive = warp_inclusive_sum(lane, local_sum);
    if (lane == kWarpSize - 1) smem->warp_sum[warp] = warp_inclusive;
    __syncthreads();
    const uint32_t warp_total = smem->warp_sum[lane];
    uint32_t count_above =
        warp_reduce_sum_full(lane > warp ? warp_total : 0) +
        __shfl_sync(0xFFFFFFFFu, warp_inclusive, kWarpSize - 1) -
        warp_inclusive;
#pragma unroll
    for (int i = static_cast<int>(kBinsPerThread) - 1; i >= 0; --i) {
      const uint32_t count = counts[i];
      if (count_above < remaining && count_above + count >= remaining) {
        const uint32_t bin = tx * kBinsPerThread + i;
        smem->remaining = remaining - count_above;
        smem->prefix = prefix | (bin << shift);
      }
      count_above += count;
    }
    __syncthreads();
  }

  const uint32_t pivot = smem->prefix;
  if (tx == 0) {
    smem->output_counter = 0;
    smem->histogram[0] = 0;
  }
  __syncthreads();

  const uint32_t equal_count = smem->remaining;
  const uint32_t equal_base = kTopK - equal_count;
  scan_scores<VecSize>(scores, length, [&](uint32_t idx, float score) {
    const uint32_t ordered = convert_to_uint32_v2(score);
    if (ordered > pivot) {
      const uint32_t pos = atomicAdd(&smem->output_counter, 1);
      output[pos] = static_cast<int32_t>(idx);
    } else if (ordered == pivot) {
      const uint32_t pos = atomicAdd(&smem->histogram[0], 1);
      if (pos < equal_count) {
        output[equal_base + pos] = static_cast<int32_t>(idx);
      }
    }
  });
  __syncthreads();
}

template <uint32_t VecSize>
__device__ __noinline__ void exact_topk_rescan_cold(
    const float* __restrict__ scores, int32_t* __restrict__ output,
    uint32_t length, void* smem) {
  exact_topk_rescan<VecSize>(scores, output, length, smem);
}

struct PersistentTopKParams {
  const float* __restrict__ input;
  int32_t* __restrict__ output;
  const int32_t* __restrict__ lengths;
  uint32_t num_rows;
  uint32_t stride;
  uint32_t max_seq_len;
};

template <uint32_t VecSize>
__global__ void __launch_bounds__(kThreadsPerBlock, 2)
    persistent_topk_kernel(PersistentTopKParams params) {
  const uint32_t tx = threadIdx.x;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  // At the supported row widths upstream has ctas_per_group=1; keep its
  // static round-robin row assignment, with no unreachable barrier state.
  const uint32_t group_id = blockIdx.x;
  const uint32_t num_groups = gridDim.x;
  const uint32_t total_iters = (params.num_rows + num_groups - 1) / num_groups;
  for (uint32_t iter = 0; iter < total_iters; ++iter) {
    const uint32_t row_idx = group_id + iter * num_groups;
    if (row_idx >= params.num_rows) break;
    const int32_t raw_len = params.lengths[row_idx];
    const uint32_t row_bound =
        params.stride < params.max_seq_len ? params.stride : params.max_seq_len;
    const uint32_t non_negative_len = raw_len > 0 ? static_cast<uint32_t>(raw_len) : 0u;
    const uint32_t seq_len = non_negative_len < row_bound ? non_negative_len : row_bound;
    int32_t* row_output = params.output + static_cast<size_t>(row_idx) * kTopK;
    const float* row_input = params.input + static_cast<size_t>(row_idx) * params.stride;
    if (seq_len <= kTopK) {
      for (uint32_t i = tx; i < kTopK; i += kThreadsPerBlock) {
        row_output[i] = i < seq_len ? static_cast<int32_t>(i) : -1;
      }
    } else {
      exact_topk_rescan_cold<VecSize>(row_input, row_output, seq_len, smem_raw);
    }
  }
}

}  // namespace relic_core::qwen4_indexer_sm75
