// Separate translation unit for Hopper short-length (129..192, qt=3) ungated D=32 attention (LF_FLASH90_NOGATE_SHORT).
// Handles F16 exact, F16 --approx (HACC32), and --fp8 --approx (HACC32); --fp8 exact stays on resident 1Q x 4R flash90K.
#define LF_FLASH90_TU 1
#include "flash90_nogate_kern.cuh"

namespace fl90 {

#if LF_FLASH90_NOGATE_SHORT

bool launchShortNogate32TU(bool e8, bool useHacc, const half* qkvg, const half* bias, int stride,
                           half* out, int n, int heads, size_t rows, float scale,
                           size_t ors, size_t ops, unsigned* pvOvf, int sms,
                           cudaStream_t stream, bool usePdl) {
  return ng32::launchNogateQt<3, false>(e8, useHacc, qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, pvOvf, sms, stream, usePdl);
}

#else

bool launchShortNogate32TU(bool, bool, const half*, const half*, int, half*, int, int, size_t, float,
                           size_t, size_t, unsigned*, int, cudaStream_t, bool) {
  return false;
}

#endif  // LF_FLASH90_NOGATE_SHORT

}  // namespace fl90
