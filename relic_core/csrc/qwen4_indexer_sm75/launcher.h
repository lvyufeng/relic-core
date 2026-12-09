#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace relic_core::qwen4_indexer_sm75 {

cudaError_t launch_persistent_topk(const float* logits, const int32_t* lengths,
                                   int32_t* output, uint32_t rows, uint32_t stride,
                                   uint32_t max_seq_len, int num_sms,
                                   cudaStream_t stream);

}  // namespace relic_core::qwen4_indexer_sm75
