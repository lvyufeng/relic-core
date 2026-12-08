// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

#include "standalone.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("repack_projection", &relic_core::qwen4_marlin_sm75::repack_projection,
        "Pack serialized ModelOpt NVFP4 codes into the Marlin input layout");
  m.def("forward", &relic_core::qwen4_marlin_sm75::forward,
        "SM75 FP16/NVFP4 gate-up GEMM, SwiGLU, down GEMM and route sum");
}
