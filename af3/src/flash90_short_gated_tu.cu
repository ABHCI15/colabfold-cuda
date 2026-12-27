// Separate translation unit for Hopper short-length (129..256, qt1=3,4) gated D=32 attention (exact FP32 PV).
#include "flash90_short_gated_kern.cuh"

namespace fl90 {

#if LF_FLASH90_GATED_SHORT

bool launchShortGated32TU(bool e8, int outKind, const half* qkvg, const half* bias, int stride,
                          void* out, int n, int heads, size_t rows, float scale,
                          size_t ors, size_t ops, float outSc, int sms,
                          cudaStream_t stream, bool usePdl) {
  return dispatchShortGated32<false>(e8, outKind, qkvg, bias, stride, out, n, heads, rows, scale,
                                     ors, ops, outSc, nullptr, sms, stream, usePdl);
}

#else

bool launchShortGated32TU(bool, int, const half*, const half*, int, void*, int, int, size_t, float,
                          size_t, size_t, float, int, cudaStream_t, bool) {
  return false;
}

#endif  // LF_FLASH90_GATED_SHORT

}  // namespace fl90
