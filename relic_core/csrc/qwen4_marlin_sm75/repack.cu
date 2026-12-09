// SPDX-License-Identifier: Apache-2.0
// Device repack from vLLM 62d4bc3c; this file replaces its Torch stable-ABI host wrapper.
#include "standalone.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "repack_kernel.cuh"

namespace relic_core::qwen4_marlin_sm75 {

at::Tensor repack_projection(const at::Tensor& codes) {
  TORCH_CHECK(codes.is_cuda() && codes.scalar_type() == at::kByte &&
                  codes.is_contiguous() && codes.dim() == 3,
              "NVFP4 codes must be contiguous CUDA uint8 [experts, out, in/2]");
  const auto e = codes.size(0);
  const auto n = codes.size(1);
  const auto k = 2 * codes.size(2);
  TORCH_CHECK(e > 0 && e <= 992 && n > 0 && n <= 8192 && k > 0 && k <= 8192 &&
                  !(k % marlin::tile_k_size) && !(n % marlin::tile_n_size),
              "unsupported Marlin repack geometry");
  TORCH_CHECK(codes.storage_offset() % 4 == 0,
              "NVFP4 codes must start at an int32-aligned storage offset");
  const c10::cuda::CUDAGuard guard(codes.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(codes.get_device());
  cudaDeviceProp props{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(&props, codes.get_device()));
  TORCH_CHECK(props.major == 7 && props.minor == 5, "Marlin extension requires CUDA SM75");

  // Same size as the serialized uint8 input. Pack one expert at a time to bound load scratch.
  auto out = at::empty({e, k / marlin::tile_size, n * 2}, codes.options().dtype(at::kInt));
  const auto kernel = marlin::gptq_marlin_repack_kernel<marlin::repack_threads, 4>;
  const int shmem = props.sharedMemPerBlockOptin;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem));
  const auto words = codes.view(at::kInt);
  for (int64_t expert = 0; expert < e; ++expert) {
    const auto transposed = words[expert].transpose(0, 1).contiguous();
    const auto target = out[expert];
    kernel<<<props.multiProcessorCount, marlin::repack_threads, shmem, stream>>>(
        reinterpret_cast<const uint32_t*>(transposed.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(target.data_ptr<int32_t>()), k, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

}  // namespace relic_core::qwen4_marlin_sm75
