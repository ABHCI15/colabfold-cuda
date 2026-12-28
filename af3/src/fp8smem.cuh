#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <mutex>

// The FP8 launchers live outside common.cuh. Return setup errors to CK in the calling port.
// A thread stays on one device. Each launch form caches its own request, but the function's
// limit is shared across threads and callers, so a smaller request must never lower it.
namespace lf_fp8 {
inline std::mutex attrMu;
template <class K>
inline cudaError_t smemOnce(K kernel, size_t& ready, size_t bytes) {
  if (ready >= bytes) return cudaSuccess;
  std::lock_guard<std::mutex> hold(attrMu);
  cudaFuncAttributes now{};
  cudaError_t status = cudaFuncGetAttributes(&now, (const void*)kernel);
  if (status != cudaSuccess) return status;
  if (now.maxDynamicSharedSizeBytes < (int)bytes) {
    status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (status != cudaSuccess) return status;
  }
  ready = bytes;
  return cudaSuccess;
}
}  // namespace lf_fp8
