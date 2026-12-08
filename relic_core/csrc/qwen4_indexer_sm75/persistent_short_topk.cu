// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Modified for relic-core: raw-pointer launcher for the SM75 short path only.
#include "launcher.h"
#include "persistent_short_topk.cuh"

#include <algorithm>

namespace relic_core::qwen4_indexer_sm75 {
namespace {

template <uint32_t VecSize>
cudaError_t launch(const PersistentTopKParams& params, int num_sms,
                   cudaStream_t stream) {
  auto kernel = &persistent_topk_kernel<VecSize>;
  // At these widths the upstream chunk always fits in kSmemMedium. Its
  // launch policy is min(rows, num_sms * occupancy); no cooperative headroom
  // or per-group state/memset is needed by the short kernel.
  int occupancy = 0;
  cudaError_t status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &occupancy, kernel, kThreadsPerBlock, kSmemMedium);
  if (status != cudaSuccess) return status;
  status = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemMedium);
  if (status != cudaSuccess) return status;
  const auto max_resident = static_cast<uint32_t>(num_sms * std::max(1, occupancy));
  const uint32_t groups = std::min(params.num_rows, max_resident);
  kernel<<<groups, kThreadsPerBlock, kSmemMedium, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_persistent_topk(const float* logits, const int32_t* lengths,
                                   int32_t* output, uint32_t rows, uint32_t stride,
                                   uint32_t max_seq_len, int num_sms,
                                   cudaStream_t stream) {
  if (!rows) return cudaSuccess;
  const PersistentTopKParams params{logits, output, lengths, rows, stride, max_seq_len};
  // Match the reference when a caller's view shifts the base address.
  const auto base = reinterpret_cast<uintptr_t>(logits);
  if (stride % 4 == 0 && base % 16 == 0) return launch<4>(params, num_sms, stream);
  if (stride % 2 == 0 && base % 8 == 0) return launch<2>(params, num_sms, stream);
  return launch<1>(params, num_sms, stream);
}

}  // namespace relic_core::qwen4_indexer_sm75
