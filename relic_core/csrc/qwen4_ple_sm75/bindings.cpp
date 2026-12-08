// SPDX-License-Identifier: Apache-2.0
#include <torch/csrc/utils/pybind.h>

#include <cstdint>

at::Tensor cuda_pinned_u8_view(const at::Tensor& pinned, int64_t device_index);
void record_pinned_u8_stream(const at::Tensor& view);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cuda_pinned_u8_view", &cuda_pinned_u8_view,
        "Make an SM75 CUDA alias of an owned pinned CPU uint8 matrix");
  m.def("record_pinned_u8_stream", &record_pinned_u8_stream,
        "Track an SM75 UVA lookup on the current stream before launching it");
}
