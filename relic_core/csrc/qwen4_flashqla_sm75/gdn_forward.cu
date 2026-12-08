// SPDX-License-Identifier: Apache-2.0 AND MIT
// FlashQLA portions: Copyright (c) 2026 Qwen, Alibaba.
// Imported from vLLM-2080Ti-Definitive v0.3.4-post1, commit
// a7009b18fedbe0bbe69ff560c27bd4fd005cd066, tools/flashqla_sm75_patches/gdn_forward.cu.
// Relic changes are confined to ATen host glue and the instantiated dtype set.
// See README.md, LICENSE-MIT, and LICENSE-APACHE in this directory.

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Half.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>

namespace {

__device__ __forceinline__ float subgroup_sum_lane0(float value,
                                                    int width) {
  constexpr unsigned mask = 0xffffffffU;
  for (int offset = width / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(mask, value, offset, width);
  }
  return value;
}

__device__ __forceinline__ float subgroup_broadcast_lane0(float value,
                                                          int width) {
  return __shfl_sync(0xffffffffU, value, 0, width);
}

template <typename scalar_t, typename gate_t, typename state_t, int D, int COLS, int WIDTH>
__global__ void gdn_forward_kernel(const scalar_t* __restrict__ q,
                                   const scalar_t* __restrict__ k,
                                   const scalar_t* __restrict__ v,
                                   const gate_t* __restrict__ gate,
                                   const gate_t* __restrict__ beta,
                                   const state_t* __restrict__ initial_state,
                                   scalar_t* __restrict__ output,
                                   state_t* __restrict__ final_state,
                                   int batch,
                                   int tokens,
                                   int q_heads,
                                   int v_heads,
                                   int64_t q_stride_b,
                                   int64_t q_stride_t,
                                   int64_t q_stride_h,
                                   int64_t q_stride_d,
                                   int64_t k_stride_b,
                                   int64_t k_stride_t,
                                   int64_t k_stride_h,
                                   int64_t k_stride_d,
                                   int64_t v_stride_b,
                                   int64_t v_stride_t,
                                   int64_t v_stride_h,
                                   int64_t v_stride_d,
                                   int64_t gate_stride_b,
                                   int64_t gate_stride_t,
                                   int64_t gate_stride_h,
                                   int64_t beta_stride_b,
                                   int64_t beta_stride_t,
                                   int64_t beta_stride_h,
                                   int64_t state_stride_b,
                                   int64_t state_stride_h,
                                   int64_t state_stride_row,
                                   int64_t state_stride_col,
                                   float scale,
                                   const int32_t* cu_seqlens,
                                   int input_batch) {
  static_assert(D % (COLS * (32 / WIDTH)) == 0);
  constexpr int subgroups_per_warp = 32 / WIDTH;
  constexpr int rows_per_lane = (D + WIDTH - 1) / WIDTH;

  const int hv = blockIdx.x;
  const int b = blockIdx.y;
  const int seq_start = cu_seqlens == nullptr ? 0 : cu_seqlens[b];
  const int seq_end = cu_seqlens == nullptr ? tokens : cu_seqlens[b + 1];
  const int seq_tokens = seq_end - seq_start;
  const int subgroup = threadIdx.x / WIDTH;
  const int lane = threadIdx.x % WIDTH;
  const int group_base =
      (blockIdx.z * blockDim.y + threadIdx.y) * subgroups_per_warp + subgroup;
  const int col_base = group_base * COLS;
  const int hq = hv / (v_heads / q_heads);

  float state_shard[COLS][rows_per_lane];

#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    const int col = col_base + c;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      const int row = r * WIDTH + lane;
      float value = 0.0F;
      if (row < D) {
        const auto state_index =
            static_cast<int64_t>(b) * state_stride_b +
            static_cast<int64_t>(hv) * state_stride_h +
            static_cast<int64_t>(col) * state_stride_row +
            static_cast<int64_t>(row) * state_stride_col;
        value = initial_state == nullptr
                    ? 0.0F
                    : static_cast<float>(initial_state[state_index]);
      }
      state_shard[c][r] = value;
    }
  }

  for (int t = 0; t < seq_tokens; ++t) {
    const auto gate_index =
        static_cast<int64_t>(input_batch == 1 ? 0 : b) * gate_stride_b +
        static_cast<int64_t>(seq_start + t) * gate_stride_t +
        static_cast<int64_t>(hv) * gate_stride_h;
    const auto beta_index =
        static_cast<int64_t>(input_batch == 1 ? 0 : b) * beta_stride_b +
        static_cast<int64_t>(seq_start + t) * beta_stride_t +
        static_cast<int64_t>(hv) * beta_stride_h;
    float gate_value = 0.0F;
    float beta_value = 0.0F;
    if (threadIdx.x == 0) {
      gate_value = __expf(static_cast<float>(gate[gate_index]));
      beta_value = static_cast<float>(beta[beta_index]);
    }
    gate_value = __shfl_sync(0xffffffffU, gate_value, 0);
    beta_value = __shfl_sync(0xffffffffU, beta_value, 0);

    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
    float kv_partial[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      kv_partial[c] = 0.0F;
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      const int row = r * WIDTH + lane;
      float q_value = 0.0F;
      float k_value = 0.0F;
      if (row < D) {
        const auto qk_index =
            static_cast<int64_t>(input_batch == 1 ? 0 : b) * q_stride_b +
            static_cast<int64_t>(seq_start + t) * q_stride_t +
            static_cast<int64_t>(hq) * q_stride_h +
            static_cast<int64_t>(row) * q_stride_d;
        const auto kk_index =
            static_cast<int64_t>(input_batch == 1 ? 0 : b) * k_stride_b +
            static_cast<int64_t>(seq_start + t) * k_stride_t +
            static_cast<int64_t>(hq) * k_stride_h +
            static_cast<int64_t>(row) * k_stride_d;
        q_value = static_cast<float>(q[qk_index]);
        k_value = static_cast<float>(k[kk_index]);
      }
      q_reg[r] = q_value;
      k_reg[r] = k_value;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        kv_partial[c] += state_shard[c][r] * k_value;
      }
    }

    float delta[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const float kv_col = subgroup_sum_lane0(kv_partial[c], WIDTH);
      float delta_value = 0.0F;
      if (lane == 0) {
        const auto v_index =
            static_cast<int64_t>(input_batch == 1 ? 0 : b) * v_stride_b +
            static_cast<int64_t>(seq_start + t) * v_stride_t +
            static_cast<int64_t>(hv) * v_stride_h +
            static_cast<int64_t>(col_base + c) * v_stride_d;
        delta_value =
            (static_cast<float>(v[v_index]) - gate_value * kv_col) *
            beta_value;
      }
      delta[c] = subgroup_broadcast_lane0(delta_value, WIDTH);
    }

    float attn_partial[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      attn_partial[c] = 0.0F;
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        const float new_state =
            fmaf(k_reg[r], delta[c], gate_value * state_shard[c][r]);
        state_shard[c][r] = new_state;
        attn_partial[c] += new_state * q_reg[r];
      }
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      attn_partial[c] = subgroup_sum_lane0(attn_partial[c], WIDTH);
    }

    if (lane == 0) {
      const auto out_base =
          (((static_cast<int64_t>(input_batch == 1 ? seq_start : b * tokens) +
             t) * v_heads + hv) * D);
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        output[out_base + col_base + c] =
            static_cast<scalar_t>(attn_partial[c] * scale);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    const int col = col_base + c;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      const int row = r * WIDTH + lane;
      if (row < D) {
        const auto state_index =
            static_cast<int64_t>(b) * state_stride_b +
            static_cast<int64_t>(hv) * state_stride_h +
            static_cast<int64_t>(col) * state_stride_row +
            static_cast<int64_t>(row) * state_stride_col;
        final_state[state_index] = static_cast<state_t>(state_shard[c][r]);
      }
    }
  }
}

template <typename scalar_t, typename gate_t, typename state_t, int D>
void launch_gdn_forward(const scalar_t* q,
                        const scalar_t* k,
                        const scalar_t* v,
                        const gate_t* gate,
                        const gate_t* beta,
                        const state_t* initial_state,
                        scalar_t* output,
                        state_t* final_state,
                        int batch,
                        int tokens,
                        int q_heads,
                        int v_heads,
                        const at::Tensor& q_tensor,
                        const at::Tensor& k_tensor,
                        const at::Tensor& v_tensor,
                        const at::Tensor& gate_tensor,
                        const at::Tensor& beta_tensor,
                        const at::Tensor& final_state_tensor,
                        float scale,
                        cudaStream_t stream,
                        const int32_t* cu_seqlens = nullptr,
                        int input_batch = -1) {
  constexpr int cols = D == 128 ? 4 : 1;
  constexpr int width = D == 128 ? 16 : 32;
  constexpr int groups_per_warp = 32 / width;
  constexpr int column_groups_per_block = 8;
  const dim3 block(32, column_groups_per_block);
  const int groups = D / cols;
  const int z = (groups + column_groups_per_block * groups_per_warp - 1) /
                (column_groups_per_block * groups_per_warp);
  const dim3 grid(v_heads, batch, z);
  gdn_forward_kernel<scalar_t, gate_t, state_t, D, cols, width>
      <<<grid, block, 0, stream>>>(q,
                                   k,
                                   v,
                                   gate,
                                   beta,
                                   initial_state,
                                   output,
                                   final_state,
                                   batch,
                                   tokens,
                                   q_heads,
                                   v_heads,
                                   q_tensor.stride(0),
                                   q_tensor.stride(1),
                                   q_tensor.stride(2),
                                   q_tensor.stride(3),
                                   k_tensor.stride(0),
                                   k_tensor.stride(1),
                                   k_tensor.stride(2),
                                   k_tensor.stride(3),
                                   v_tensor.stride(0),
                                   v_tensor.stride(1),
                                   v_tensor.stride(2),
                                   v_tensor.stride(3),
                                   gate_tensor.stride(0),
                                   gate_tensor.stride(1),
                                   gate_tensor.stride(2),
                                   beta_tensor.stride(0),
                                   beta_tensor.stride(1),
                                   beta_tensor.stride(2),
                                   final_state_tensor.stride(0),
                                   final_state_tensor.stride(1),
                                   final_state_tensor.stride(2),
                                   final_state_tensor.stride(3),
                                   scale,
                                   cu_seqlens,
                                   input_batch < 0 ? batch : input_batch);
}

constexpr int64_t kMaxGridY = 65535;

void validate_tensor(const at::Tensor& tensor, const at::Tensor& q,
                     at::ScalarType dtype, int64_t rank, const char* name) {
  TORCH_CHECK(tensor.is_cuda() && tensor.device() == q.device(), name,
              " must be on the same CUDA device as q");
  TORCH_CHECK(tensor.scalar_type() == dtype && tensor.dim() == rank &&
                  tensor.is_contiguous(),
              name, " has the wrong dtype, rank, or layout (must be contiguous)");
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> flashqla_gdn_forward(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& g, const at::Tensor& beta,
    const std::optional<at::Tensor>& initial_state, double scale,
    const std::optional<at::Tensor>& cu_seqlens) {
  validate_tensor(q, q, at::kHalf, 4, "q");
  validate_tensor(k, q, at::kHalf, 4, "k");
  validate_tensor(v, q, at::kHalf, 4, "v");
  validate_tensor(g, q, at::kFloat, 3, "g");
  validate_tensor(beta, q, at::kFloat, 3, "beta");
  const c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(q.sizes() == k.sizes(), "q and k must have the same shape");
  const auto input_batch = q.size(0);
  const auto tokens = q.size(1);
  const auto q_heads = q.size(2);
  const auto dim = q.size(3);
  const auto v_heads = v.size(2);
  TORCH_CHECK(dim == 16 || dim == 32 || dim == 64 || dim == 128,
              "D must be one of 16, 32, 64, or 128");
  constexpr auto kMaxInt = std::numeric_limits<int>::max();
  TORCH_CHECK(v_heads > 0 && q_heads > 0 && v_heads <= kMaxInt &&
                  v_heads % q_heads == 0,
              "Hv and Hq must be positive, and Hv divisible by Hq");
  TORCH_CHECK(v.size(0) == input_batch && v.size(1) == tokens &&
                  v.size(3) == dim,
              "v must have shape [B, T, Hv, D] matching q/k");
  const at::IntArrayRef gate_shape = v.sizes().slice(0, 3);
  TORCH_CHECK(g.sizes() == gate_shape && beta.sizes() == gate_shape,
              "g and beta must have shape [B, T, Hv]");
  // The upstream device expression b * tokens is evaluated as int.
  TORCH_CHECK(input_batch > 0 && input_batch <= kMaxGridY &&
                  tokens <= kMaxInt / input_batch,
              "batch or token dimension exceeds the legacy kernel's limits");

  const bool ragged = cu_seqlens.has_value();
  auto batch = input_batch;
  const int32_t* offsets_ptr = nullptr;
  if (ragged) {
    const auto& offsets = *cu_seqlens;
    validate_tensor(offsets, q, at::kInt, 1, "cu_seqlens");
    TORCH_CHECK(input_batch == 1 && offsets.numel() >= 2 &&
                    offsets.numel() <= kMaxGridY + 1,
                "packed varlen needs batch dimension 1 and cu_seqlens [N + 1]");
    batch = offsets.numel() - 1;
    // Do not let malformed offsets reach the unchanged device code. Dense
    // callers pass no offsets and do not perform this device-to-host read.
    const auto host_offsets = offsets.to(at::kCPU);
    const auto* span = host_offsets.const_data_ptr<int32_t>();
    TORCH_CHECK(span[0] == 0 && span[batch] == tokens,
                "cu_seqlens must start at 0 and end at T");
    for (int64_t i = 1; i <= batch; ++i) {
      TORCH_CHECK(span[i] >= span[i - 1], "cu_seqlens must be nondecreasing");
    }
    // The installed adapter uses the dense route for a single sequence.
    if (batch != 1) {
      offsets_ptr = offsets.const_data_ptr<int32_t>();
    }
  }

  const int64_t state_shape[] = {batch, v_heads, dim, dim};
  if (initial_state) {
    validate_tensor(*initial_state, q, at::kFloat, 4, "initial_state");
    TORCH_CHECK(initial_state->sizes() == at::IntArrayRef(state_shape),
                "initial_state must have shape [N, Hv, D, D] in [V, K] order");
  }
  auto output = at::empty(v.sizes(), v.options());
  // As in the upstream op, a supplied native FP32 carry is also its output.
  // When no carry is supplied, use the same FP32 state type and null input.
  auto final_state = initial_state ? *initial_state : at::empty(state_shape, g.options());
  const auto* initial_ptr = initial_state ? initial_state->const_data_ptr<float>() : nullptr;
  const auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
  const auto launch = [&](auto head_dim) {
    launch_gdn_forward<at::Half, float, float, decltype(head_dim)::value>(
        q.const_data_ptr<at::Half>(), k.const_data_ptr<at::Half>(),
        v.const_data_ptr<at::Half>(), g.const_data_ptr<float>(),
        beta.const_data_ptr<float>(), initial_ptr, output.mutable_data_ptr<at::Half>(),
        final_state.mutable_data_ptr<float>(), static_cast<int>(batch),
        static_cast<int>(tokens), static_cast<int>(q_heads),
        static_cast<int>(v_heads), q, k, v, g, beta, final_state,
        static_cast<float>(scale), stream, offsets_ptr,
        static_cast<int>(input_batch));
  };
  switch (dim) {
    case 16: launch(std::integral_constant<int, 16>{}); break;
    case 32: launch(std::integral_constant<int, 32>{}); break;
    case 64: launch(std::integral_constant<int, 64>{}); break;
    case 128: launch(std::integral_constant<int, 128>{}); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, final_state};
}
