// Host lookup shared by flash and GEMM launchers. The caller supplies CK, lfExit and LF_TLS
// from its own driver so a failed lookup still completes a served job.
#pragma once
#include <cuda.h>

namespace tc5a {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline EncodeFn encoder() {
  static LF_TLS EncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
#else
    CK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q));
#endif
    if (!p || q != cudaDriverEntryPointSuccess) { fprintf(stderr, "cuTensorMapEncodeTiled: not found\n"); lfExit(1); }
    fn = (EncodeFn)p;
  }
  return fn;
}
}  // namespace tc5a
