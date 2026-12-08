// SPDX-License-Identifier: Apache-2.0
// Device Marlin template: vLLM 62d4bc3c, see README.md. This translation unit
// specializes exactly the two SM75 NVFP4 variants present in the reference trace.
#include "standalone.h"

#include <algorithm>
#include <cstdint>
#include <cub/block/block_scan.cuh>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "kernel.h"
#include "marlin_template.h"

namespace relic_core::qwen4_marlin_sm75 {
namespace {

constexpr int kAlignThreads = 1024;
constexpr int kThreads = 256;
constexpr int kMaxExperts = 992;
constexpr int kMaxRows = 4096;
constexpr int kMaxTopk = 8;
constexpr int kMaxDim = 8192;

// Contract follows vLLM moe_align_sum_kernels.cu: flatten (token, slot), then
// pad each expert at its tail with the sentinel num_routes. The route count
// and aligned IDs stay on-device. This specialized version validates mapped
// bounds on-device and saves local IDs for mask-aware activation and sum.
template <typename Id>
__global__ void align_routes(const Id* ids, const int* expert_map,
                             int global_e, int local_e, int num_routes, int block_m,
                             int capacity, int* local_ids, int* sorted_ids,
                             int* block_ids, int* num_padded, int* starts) {
  if (blockIdx.x == 1) {
    for (int i = threadIdx.x; i < capacity; i += blockDim.x) sorted_ids[i] = num_routes;
    return;
  }
  extern __shared__ int counts[];
  const int t = threadIdx.x;
  if (t < local_e) counts[t] = 0;
  __syncthreads();
  for (int r = t; r < num_routes; r += blockDim.x) {
    const int64_t id = ids[r];
    int e = -1;
    if (id >= 0 && id < global_e) e = expert_map ? expert_map[id] : static_cast<int>(id);
    if (e < 0 || e >= local_e) e = -1;
    local_ids[r] = e;
    if (e >= 0) atomicAdd(counts + e, 1);
  }
  __syncthreads();
  const int count = t < local_e ? counts[t] : 0;
  const int padded = ((count + block_m - 1) / block_m) * block_m;
  using Scan = cub::BlockScan<int, kAlignThreads>;
  __shared__ typename Scan::TempStorage storage;
  int prefix;
  Scan(storage).ExclusiveSum(padded, prefix);
  if (t < local_e) {
    starts[t] = prefix;
    for (int i = prefix / block_m; i < (prefix + padded) / block_m; ++i) block_ids[i] = t;
  } else if (t == local_e) {
    *num_padded = prefix;
  }
}

__global__ void scatter_routes(const int* local_ids, int count, int* starts, int* sorted_ids) {
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < count; r += blockDim.x * gridDim.x) {
    const int e = local_ids[r];
    if (e >= 0) sorted_ids[atomicAdd(starts + e, 1)] = r;
  }
}

// vLLM's packed silu_and_mul rounds SiLU to FP16 before the final product.
// Skipped slots remain unread, even if their scratch contains NaN or garbage.
__global__ void swiglu_half(const half2* w13, half2* act, const int* local_ids, int inter) {
  const int route = blockIdx.x;
  if (local_ids[route] < 0) return;
  const auto* gate = w13 + static_cast<int64_t>(route) * inter;
  const auto* up = gate + inter / 2;
  auto* out = act + static_cast<int64_t>(route) * (inter / 2);
  for (int col = threadIdx.x; col < inter / 2; col += blockDim.x) {
    const float2 g = __half22float2(gate[col]);
    const half2 silu = __floats2half2_rn(g.x / (1.0f + expf(-g.x)),
                                       g.y / (1.0f + expf(-g.y)));
    out[col] = __hmul2(silu, up[col]);
  }
}

struct alignas(16) Half8 { half value[8]; };

template <int Topk = 0>
__global__ void sum_routes(const Half8* routed, Half8* out, const int* local_ids,
                           int rows, int topk, int hidden_vecs) {
  const int limit = rows * hidden_vecs;
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < limit;
       index += blockDim.x * gridDim.x) {
    const int row = index / hidden_vecs;
    const int col = index % hidden_vecs;
    const int first = row * topk;
    float accum[8]{};
#pragma unroll
    for (int i = 0; i < (Topk ? Topk : topk); ++i) {
      if (local_ids[first + i] < 0) continue;
      const Half8 in = routed[static_cast<int64_t>(first + i) * hidden_vecs + col];
#pragma unroll
      for (int lane = 0; lane < 8; ++lane) accum[lane] += __half2float(in.value[lane]);
    }
    Half8 result;
#pragma unroll
    for (int lane = 0; lane < 8; ++lane) result.value[lane] = __float2half_rn(accum[lane]);
    out[index] = result;
  }
}

using Kernel = void (*)(MARLIN_KERNEL_PARAMS);

struct Tile { Kernel kernel; int threads; int blocks_per_sm; int shared_bytes; };

Tile select_tile(int block_m, int max_shared) {
  using marlin_moe_wna16::Marlin;
  constexpr auto a = vllm::kFloat16.id();
  constexpr auto b = vllm::kFE2M1f.id();
  constexpr auto s = vllm::kFE4M3fn.id();
  // Parameter order: threads, M/16, N/16, K/16, M==8, stages, group_blocks, float_zp.
  const Kernel large = Marlin<a, b, a, s, 256, 4, 16, 4, false, 2, 1, false>;
  const Kernel small = Marlin<a, b, a, s, 128, 1, 8, 4, false, 2, 1, false>;
  const int threads = block_m == 64 ? 256 : 128;
  const auto kernel = block_m == 64 ? large : small;
  // Match the trace on SM75. Different compilers can change register use;
  // cap the persistent split-K launch to concurrently resident blocks. Keep
  // the opt-in limit fixed so concurrent streams cannot lower it mid-launch.
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_shared));
  for (int blocks = block_m == 64 ? 1 : 3; blocks > 0; --blocks) {
    const int shmem = blocks == 1 ? max_shared : max_shared / blocks - 1024;
    int possible = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&possible, kernel, threads, shmem));
    if (possible >= blocks) return {kernel, threads, blocks, shmem};
  }
  TORCH_CHECK(false, "Marlin requires a resident CTA on SM75");
  return {};
}

void check_tensor(const at::Tensor& t, const at::Device& device, at::ScalarType dtype,
                  const char* label, int byte_alignment = 1) {
  TORCH_CHECK(t.device() == device && t.scalar_type() == dtype && t.is_contiguous(),
              label, " must be contiguous on ", device, " with dtype ", dtype);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.const_data_ptr()) % byte_alignment == 0,
              label, " pointer must be ", byte_alignment, "-byte aligned");
}

void launch_gemm(const Tile& tile, int sms, cudaStream_t stream,
                 const at::Tensor& a, const at::Tensor& packed,
                 const at::Tensor& scales, const at::Tensor& global,
                 const at::Tensor& output, const at::Tensor& fp32_scratch,
                 const at::Tensor& locks, const at::Tensor& sorted_ids,
                 const at::Tensor& block_ids, const at::Tensor& count,
                 const at::Tensor& weights, int topk, bool apply_router) {
  const auto kernel = tile.kernel;
  kernel<<<sms * tile.blocks_per_sm, tile.threads, tile.shared_bytes, stream>>>(
      reinterpret_cast<const int4*>(a.const_data_ptr()),
      reinterpret_cast<const int4*>(packed.const_data_ptr()),
      reinterpret_cast<int4*>(output.data_ptr()),
      reinterpret_cast<int4*>(fp32_scratch.data_ptr()),
      nullptr, reinterpret_cast<const int4*>(scales.const_data_ptr()),
      global.data_ptr<float>(), nullptr, sorted_ids.data_ptr<int>(), block_ids.data_ptr<int>(),
      count.data_ptr<int>(), weights.data_ptr<float>(), topk, apply_router,
      a.size(0), output.size(1), a.size(1), locks.data_ptr<int>(), false, false, true);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

at::Tensor forward(const at::Tensor& x, const at::Tensor& gate_up,
                   const at::Tensor& gate_up_scales, const at::Tensor& gate_up_global,
                   const at::Tensor& down, const at::Tensor& down_scales,
                   const at::Tensor& down_global, const at::Tensor& weights,
                   const at::Tensor& ids, const std::optional<at::Tensor>& expert_map) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "Marlin activation must be CUDA [rows, hidden]");
  const auto device = x.device();
  check_tensor(x, device, at::kHalf, "activation", 16);
  TORCH_CHECK(gate_up.dim() == 3 && down.dim() == 3, "packed Marlin projections must be rank 3");
  const int64_t rows = x.size(0), hidden = x.size(1), experts = gate_up.size(0);
  TORCH_CHECK(down.size(1) <= kMaxDim / 16, "Marlin intermediate dimension exceeds limit");
  const int64_t inter = down.size(1) * 16;
  TORCH_CHECK(rows >= 1 && rows <= kMaxRows && hidden > 0 && hidden <= kMaxDim &&
                  inter > 0 && inter <= kMaxDim / 2 && !(hidden % 256) && !(inter % 128) &&
                  experts >= 1 && experts <= kMaxExperts,
              "unsupported Marlin geometry (SM75, 1..4096 rows, hidden % 256, intermediate % 128)");
  TORCH_CHECK(gate_up.sizes() == at::IntArrayRef({experts, hidden / 16, inter * 4}) &&
                  down.sizes() == at::IntArrayRef({experts, inter / 16, hidden * 2}) &&
                  gate_up_scales.sizes() == at::IntArrayRef({experts, hidden / 16, inter * 2}) &&
                  down_scales.sizes() == at::IntArrayRef({experts, inter / 16, hidden}) &&
                  gate_up_global.sizes() == at::IntArrayRef({experts}) &&
                  down_global.sizes() == at::IntArrayRef({experts}),
              "invalid Marlin packed weights or scales geometry");
  check_tensor(gate_up, device, at::kInt, "packed gate/up", 16);
  check_tensor(down, device, at::kInt, "packed down", 16);
  check_tensor(gate_up_scales, device, at::kByte, "gate/up scale bytes", 16);
  check_tensor(down_scales, device, at::kByte, "down scale bytes", 16);
  check_tensor(gate_up_global, device, at::kFloat, "gate/up global scales");
  check_tensor(down_global, device, at::kFloat, "down global scales");
  TORCH_CHECK(ids.dim() == 2 && ids.size(0) == rows && ids.size(1) >= 1 &&
                  ids.size(1) <= kMaxTopk && weights.sizes() == ids.sizes(),
              "route IDs/weights must have shape [rows, top_k], 1 <= top_k <= 8");
  check_tensor(weights, device, at::kFloat, "route weights");
  TORCH_CHECK(ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong,
              "route IDs must be int32 or int64");
  check_tensor(ids, device, ids.scalar_type(), "route IDs");
  int global_e = experts;
  const int* map = nullptr;
  if (expert_map) {
    check_tensor(*expert_map, device, at::kInt, "expert_map");
    TORCH_CHECK(expert_map->dim() == 1 && expert_map->numel() >= experts &&
                    expert_map->numel() <= kMaxExperts,
                "expert_map must map global IDs to local packed rows or -1");
    global_e = expert_map->numel();
    map = expert_map->data_ptr<int>();
  }

  const c10::cuda::CUDAGuard guard(device);
  const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
  cudaDeviceProp props{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(&props, x.get_device()));
  TORCH_CHECK(props.major == 7 && props.minor == 5 && props.sharedMemPerBlockOptin >= 65536,
              "Marlin requires SM75 with 64 KiB opt-in shared memory");
  const int topk = ids.size(1);
  const int routes = rows * topk;
  // The exact trace uses M16 on the 256-token span and M64 on 1,792/2,048.
  // Other widths use one of those two variants rather than instantiating more kernels.
  const int block_m = 10 * routes < 9 * 16 * global_e ? 16 : 64;
  const int capacity = ((routes + std::min<int>(routes, experts) * (block_m - 1) + block_m - 1)
                         / block_m) * block_m;
  const auto iopts = x.options().dtype(at::kInt);
  auto local_ids = at::empty({routes}, iopts);
  auto sorted_ids = at::empty({capacity}, iopts);
  auto block_ids = at::empty({capacity / block_m}, iopts);
  auto count = at::empty({1}, iopts);
  auto starts = at::empty({experts}, iopts);
  const size_t align_smem = experts * sizeof(int);
#define ALIGN_ROUTE_IDS(T)                                                                   \
  align_routes<T><<<2, kAlignThreads, align_smem, stream>>>(                                   \
      ids.data_ptr<T>(), map, global_e, experts, routes, block_m, capacity,                    \
      local_ids.data_ptr<int>(), sorted_ids.data_ptr<int>(), block_ids.data_ptr<int>(),       \
      count.data_ptr<int>(), starts.data_ptr<int>())
  if (ids.scalar_type() == at::kInt) { ALIGN_ROUTE_IDS(int32_t); }
  else { ALIGN_ROUTE_IDS(int64_t); }
#undef ALIGN_ROUTE_IDS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  scatter_routes<<<(routes + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      local_ids.data_ptr<int>(), routes, starts.data_ptr<int>(), sorted_ids.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const auto tile = select_tile(block_m, props.sharedMemPerBlockOptin);
  auto locks = at::zeros({props.multiProcessorCount * 4}, iopts);
  const auto reusable_width = std::max(hidden, 2 * inter);
  const auto tmp_size = std::min<int64_t>(reusable_width * capacity,
                                         props.multiProcessorCount * 4 * block_m * 256);
  auto fp32_scratch = at::empty({tmp_size}, x.options().dtype(at::kFloat));
  auto reusable = at::empty({routes * reusable_width}, x.options());
  auto gu_out = reusable.narrow(0, 0, routes * 2 * inter).view({routes, 2 * inter});
  auto act = at::empty({routes, inter}, x.options());
  launch_gemm(tile, props.multiProcessorCount, stream, x, gate_up, gate_up_scales,
              gate_up_global, gu_out, fp32_scratch, locks, sorted_ids, block_ids,
              count, weights, topk, false);
  swiglu_half<<<routes, std::min<int>(kThreads, inter / 2), 0, stream>>>(
      reinterpret_cast<const half2*>(gu_out.const_data_ptr()),
      reinterpret_cast<half2*>(act.data_ptr()), local_ids.data_ptr<int>(), inter);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  auto routed = reusable.narrow(0, 0, routes * hidden).view({routes, hidden});
  launch_gemm(tile, props.multiProcessorCount, stream, act, down, down_scales,
              down_global, routed, fp32_scratch, locks, sorted_ids, block_ids,
              count, weights, 1, true);
  auto out = at::empty_like(x);
  const int vecs = hidden / 8;
  const int sum_blocks = (rows * vecs + kThreads - 1) / kThreads;
  const auto* in = reinterpret_cast<const Half8*>(routed.const_data_ptr());
  auto* result = reinterpret_cast<Half8*>(out.data_ptr());
  if (topk == 8) {
    sum_routes<8><<<sum_blocks, kThreads, 0, stream>>>(in, result, local_ids.data_ptr<int>(), rows, topk, vecs);
  } else {
    sum_routes<><<<sum_blocks, kThreads, 0, stream>>>(in, result, local_ids.data_ptr<int>(), rows, topk, vecs);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace relic_core::qwen4_marlin_sm75
