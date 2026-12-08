// SPDX-License-Identifier: Apache-2.0
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

#include <tuple>

std::tuple<at::Tensor, at::Tensor> qwen4_route_sm75_forward(const at::Tensor& logits);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("route", &qwen4_route_sm75_forward, "Qwen4 SM75 E256 top-8 softmax route");
}
