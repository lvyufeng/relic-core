// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from the pinned-input branch of vLLM csrc/cuda_view.cu at
// 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca. Relic restricts the storage/device
// contract, uses ordinary ATen, and tracks the lookup stream on the pinned owner.

#include <ATen/Context.h>
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

struct PinnedOwner {
  // Keep a separate TensorImpl sharing the allocation. Rebinding the source
  // Tensor's metadata must not release the storage under this mapped view.
  at::Tensor tensor;
  const void* host_ptr;
};

void delete_pinned_owner(void* context) {
  delete static_cast<PinnedOwner*>(context);
}

}  // namespace

at::Tensor cuda_pinned_u8_view(const at::Tensor& pinned, int64_t device_index) {
  TORCH_CHECK(pinned.device().is_cpu() && pinned.layout() == at::kStrided &&
                  pinned.scalar_type() == at::kByte && pinned.dim() == 2 &&
                  pinned.numel() > 0 && pinned.is_contiguous(),
              "Qwen4 PLE mapping requires a nonempty contiguous CPU uint8 matrix");
  const auto storage = pinned.storage();
  TORCH_CHECK(pinned.storage_offset() == 0 &&
                  storage.nbytes() == static_cast<std::size_t>(pinned.numel()),
              "Qwen4 PLE mapping requires the full owned allocation, not a slice");
  TORCH_CHECK(device_index >= 0 &&
                  device_index <= std::numeric_limits<c10::DeviceIndex>::max(),
              "Qwen4 PLE mapping requires an explicit valid CUDA device index");
  const c10::Device device(at::kCUDA, static_cast<c10::DeviceIndex>(device_index));
  const c10::cuda::CUDAGuard guard(device);
  auto& context = at::globalContext();
  // is_pinned by itself accepts externally registered, non-owned memory.
  TORCH_CHECK(storage.allocator() == context.getPinnedMemoryAllocator(at::kCUDA) &&
                  storage.allocator() == at::getHostAllocator(at::kCUDA),
              "Qwen4 PLE mapping requires an owned PyTorch CUDA-pinned CPU allocation");
  const void* host = pinned.const_data_ptr<uint8_t>();
  TORCH_CHECK(context.isPinnedPtr(host, at::kCUDA),
              "Qwen4 PLE mapping requires a CUDA-pinned CPU allocation");
  cudaDeviceProp properties;
  C10_CUDA_CHECK(cudaGetDeviceProperties(&properties, device.index()));
  TORCH_CHECK(properties.major == 7 && properties.minor == 5 &&
                  properties.unifiedAddressing && properties.canMapHostMemory,
              "Qwen4 PLE mapping requires an SM75 device with mapped host memory and UVA");

  void* device_ptr = nullptr;
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&device_ptr, const_cast<void*>(host), 0));
  TORCH_CHECK(device_ptr != nullptr, "Qwen4 PLE mapping returned a null CUDA pointer");
  // Pass the target device explicitly. CUDA pointer attributes for pinned host
  // storage don't identify the CUDA device this read-only alias is intended for.
  return at::for_blob(device_ptr, pinned.sizes())
      .strides(pinned.strides())
      .context(new PinnedOwner{pinned.detach(), host}, delete_pinned_owner)
      .options(at::TensorOptions().dtype(at::kByte).device(device))
      .target_device(device)
      .make_tensor();
}

void record_pinned_u8_stream(const at::Tensor& view) {
  TORCH_CHECK(view.is_cuda() && view.layout() == at::kStrided &&
                  view.scalar_type() == at::kByte && view.dim() == 2 &&
                  view.numel() > 0 && view.is_contiguous(),
              "Qwen4 PLE lookup requires a contiguous mapped CUDA uint8 matrix");
  const auto storage = view.storage();
  const auto* owner = storage.data_ptr().cast_context<PinnedOwner>(delete_pinned_owner);
  TORCH_CHECK(owner != nullptr && view.storage_offset() == 0 &&
                  view.sizes() == owner->tensor.sizes() && view.device() == storage.device(),
              "Qwen4 PLE lookup requires the full alias from cuda_pinned_u8_view");
  const auto host_storage = owner->tensor.storage();
  const auto& host_data = host_storage.data_ptr();
  TORCH_CHECK(host_data.get() == owner->host_ptr && host_storage.nbytes() == storage.nbytes(),
              "Qwen4 PLE pinned backing storage was resized after mapping");
  // Unlike a device allocation this storage cannot use Tensor.record_stream.
  // Track the pinned allocation on the lookup's actual stream, so dropping
  // the alias immediately after an eager launch cannot recycle that memory.
  const auto stream = c10::cuda::getCurrentCUDAStream(view.get_device());
  TORCH_CHECK(at::getHostAllocator(at::kCUDA)->record_event(
                  host_data.get(), host_data.get_context(), stream.unwrap()),
              "Qwen4 PLE lookup could not track its pinned owner on the CUDA stream");
}
