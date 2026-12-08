// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <optional>

namespace relic_core::qwen4_marlin_sm75 {

at::Tensor repack_projection(const at::Tensor& codes);

at::Tensor forward(const at::Tensor& x, const at::Tensor& gate_up,
                   const at::Tensor& gate_up_scales, const at::Tensor& gate_up_global,
                   const at::Tensor& down, const at::Tensor& down_scales,
                   const at::Tensor& down_global, const at::Tensor& weights,
                   const at::Tensor& ids, const std::optional<at::Tensor>& expert_map);

}  // namespace relic_core::qwen4_marlin_sm75
