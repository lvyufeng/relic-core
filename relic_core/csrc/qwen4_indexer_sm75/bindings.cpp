#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <limits>

#include "launcher.h"

namespace {

void persistent_short_topk(const at::Tensor& logits, const at::Tensor& lengths,
                           at::Tensor output, int64_t max_seq_len) {
  TORCH_CHECK(logits.is_cuda() && lengths.device() == logits.device() &&
                  output.device() == logits.device(),
              "QSA native top-k tensors must share one CUDA device");
  TORCH_CHECK(logits.dim() == 2 && logits.scalar_type() == at::kFloat &&
                  logits.stride(1) == 1 && logits.stride(0) >= logits.size(1) &&
                  logits.stride(0) <= std::numeric_limits<uint32_t>::max() &&
                  logits.size(1) >= 1 && logits.size(1) <= 1024,
              "QSA native top-k expects FP32 [rows, 1..1024] logits with unit column stride");
  TORCH_CHECK(max_seq_len >= 0 && max_seq_len <= logits.size(1),
              "QSA native top-k max_seq_len must be in [0, logits width]");
  const int64_t rows = logits.size(0);
  TORCH_CHECK(rows <= std::numeric_limits<int32_t>::max(),
              "QSA native top-k row count must fit int32");
  TORCH_CHECK(lengths.dim() == 1 && lengths.size(0) == rows &&
                  lengths.scalar_type() == at::kInt && lengths.is_contiguous(),
              "QSA native top-k lengths must be contiguous int32 [rows]");
  TORCH_CHECK(output.dim() == 2 && output.size(0) == rows && output.size(1) == 512 &&
                  output.scalar_type() == at::kInt && output.is_contiguous(),
              "QSA native top-k output must be contiguous int32 [rows, 512]");
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 5,
              "QSA native short top-k extension requires CUDA SM75");
  C10_CUDA_CHECK(relic_core::qwen4_indexer_sm75::launch_persistent_topk(
      logits.const_data_ptr<float>(), lengths.const_data_ptr<int32_t>(),
      output.mutable_data_ptr<int32_t>(), static_cast<uint32_t>(rows),
      static_cast<uint32_t>(logits.stride(0)), static_cast<uint32_t>(max_seq_len),
      props->multiProcessorCount, at::cuda::getCurrentCUDAStream(logits.get_device()).stream()));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("persistent_short_topk", &persistent_short_topk,
        "SM75 persistent top-k for FP32 logits with up to 1024 visible columns");
}
