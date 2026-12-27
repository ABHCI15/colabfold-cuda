// Separate translation unit for Hopper medium-length (257..512, qt1=5..8) gated D=32 attention (exact FP32 PV).
#include "flash90_med_gated_kern.cuh"

namespace fl90 {

#if LF_FLASH90_GATED_MED

bool launchMedGated32TU(bool e8, int outKind, const half* qkvg, const half* bias, int stride,
                        void* out, int n, int heads, size_t rows, float scale,
                        size_t ors, size_t ops, float outSc, int sms,
                        cudaStream_t stream, bool usePdl) {
  return dispatchMedGated32<false>(e8, outKind, qkvg, bias, stride, out, n, heads, rows, scale,
                                   ors, ops, outSc, nullptr, sms, stream, usePdl);
}

#else

bool launchMedGated32TU(bool, int, const half*, const half*, int, void*, int, int, size_t, float,
                        size_t, size_t, float, int, cudaStream_t, bool) {
  return false;
}

#endif  // LF_FLASH90_GATED_MED

}  // namespace fl90
