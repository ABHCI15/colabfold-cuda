// Separate translation unit for Hopper medium-length (257..320, qt=5) ungated D=32 attention (LF_FLASH90_NOGATE_MED).
#define LF_FLASH90_TU 1
#include "flash90_nogate_kern.cuh"

namespace fl90 {

#if LF_FLASH90_NOGATE_MED

bool launchMedNogate32TU(bool e8, bool useHacc, const half* qkvg, const half* bias, int stride,
                         half* out, int n, int heads, size_t rows, float scale,
                         size_t ors, size_t ops, unsigned* pvOvf, int sms,
                         cudaStream_t stream, bool usePdl) {
  return ng32::launchNogateQt<5>(e8, useHacc, qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, pvOvf, sms, stream, usePdl);
}

#else

bool launchMedNogate32TU(bool, bool, const half*, const half*, int, half*, int, int, size_t, float,
                         size_t, size_t, unsigned*, int, cudaStream_t, bool) {
  return false;
}

#endif  // LF_FLASH90_NOGATE_MED

}  // namespace fl90
