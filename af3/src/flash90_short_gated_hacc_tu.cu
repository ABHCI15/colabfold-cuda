// Separate translation unit for Hopper short-length (129..256, qt1=3,4) gated D=32 attention (--approx HACC32 PV).
#include "flash90_short_gated_kern.cuh"

namespace fl90 {

#if LF_FLASH90_GATED_SHORT && LF_FLASH90_GATED_HACC

bool launchShortGated32HaccTU(bool e8, int outKind, const half* qkvg, const half* bias, int stride,
                              void* out, int n, int heads, size_t rows, float scale,
                              size_t ors, size_t ops, float outSc, unsigned* pvOvf, int sms,
                              cudaStream_t stream, bool usePdl) {
  return dispatchShortGated32<true>(e8, outKind, qkvg, bias, stride, out, n, heads, rows, scale,
                                    ors, ops, outSc, pvOvf, sms, stream, usePdl);
}

#else

bool launchShortGated32HaccTU(bool, int, const half*, const half*, int, void*, int, int, size_t, float,
                              size_t, size_t, float, unsigned*, int, cudaStream_t, bool) {
  return false;
}

#endif  // LF_FLASH90_GATED_SHORT && LF_FLASH90_GATED_HACC

}  // namespace fl90
