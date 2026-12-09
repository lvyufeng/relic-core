// SPDX-License-Identifier: Apache-2.0
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

#include <optional>
#include <tuple>

std::tuple<at::Tensor, at::Tensor> flashqla_gdn_forward(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& g, const at::Tensor& beta,
    const std::optional<at::Tensor>& initial_state, double scale,
    const std::optional<at::Tensor>& cu_seqlens);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdn_forward", &flashqla_gdn_forward, "FlashQLA legacy SM75 GDN prefill");
}
