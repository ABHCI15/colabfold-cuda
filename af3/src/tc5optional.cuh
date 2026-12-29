// Optional two-CTA kernels share a nonfatal encoder lookup in the main TU.
// A rejected probe may fall through. A submitted in-place update may not.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <string>

namespace tc5opt {

inline bool probe(cudaError_t status) {
  if (status == cudaSuccess) return true;
  // Callers check for a pre-existing error before a capability query.
  if (cudaPeekAtLastError() == status) (void)cudaGetLastError();
  return false;
}

inline auto encoder() -> decltype(tc5a::encoder()) {
  static LF_TLS auto fn = []() -> decltype(tc5a::encoder()) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const auto rc = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const auto rc = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (!probe(rc) || q != cudaDriverEntryPointSuccess || !p) return nullptr;
    return reinterpret_cast<decltype(tc5a::encoder())>(p);
  }();
  return fn;
}

inline void check(cudaError_t e, const char* op) {
  if (e != cudaSuccess) {
    if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
    lfFailJob(std::string(op) + " failed: " + cudaGetErrorString(e));
  }
}

}  // namespace tc5opt
