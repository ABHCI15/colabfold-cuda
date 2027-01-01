// Match the AF3 driver's includes, options and extern templates through
// structural.cuh. The device pass stays empty, as in the other host drivers.
#ifndef __CUDA_ARCH__
#define LF_HOST_UNIT 3
#define LF_AF3_HEADS_TU 1
#define LF_AF3_HEADS_SPLIT 1
#include "af3.cu"
#include "heads_driver.h"

namespace lfheads {
ConfidenceOut confidenceHead(const float* trunkPair, const float* trunkSingle, const float* targetFeat,
                             const float* pseudoBeta, const float* seqMask, const float* pairMask, int n,
                             bool consumeTrunkPair, const std::function<void()>& trunkPairRead,
                             bool needPde) {
  return ::confidenceHead(trunkPair, trunkSingle, targetFeat, pseudoBeta, seqMask, pairMask, n, consumeTrunkPair,
                          trunkPairRead, needPde);
}
ConfidenceOut confidenceSharded(const mg::Shared& trunkZ, int lo, int rowsHere, const float* trunkSingle,
                                const float* targetFeat, const float* pseudoBeta, const float* seqMask,
                                const float* pairMask, int n, bool consume, bool needPde) {
  return ::confidenceSharded(trunkZ, lo, rowsHere, trunkSingle, targetFeat, pseudoBeta, seqMask, pairMask, n,
                             consume, needPde);
}
Structural expandStructural(const float* trunkSingle, const float* trunkPair, const float* targetFeat, int nRes,
                            bool fast, float** parkTrunk, size_t parkBytes, cudaEvent_t expanded) {
  return ::expandStructural(trunkSingle, trunkPair, targetFeat, nRes, fast, parkTrunk, parkBytes, expanded);
}
DdeConfidence ddeConfidence(const float* refinedPair, const float* refinedSingle, const float* sInputs,
                            const float* coords, const float* seqMask, const float* pairMask, const float* bias,
                            int n, int dense, int tmTokens, bool consume, bool residueTokens,
                            bool needPde, bool pair16, bool srcPair16) {
  return ::ddeConfidence(refinedPair, refinedSingle, sInputs, coords, seqMask, pairMask, bias, n, dense, tmTokens,
                         consume, residueTokens, needPde, pair16, srcPair16);
}
AffinityResult affinityHead(const float* trunkPair, const float* sInputs, const float* rep, const float* binder,
                            const float* receptor, int n, const AffinityTap& tap) {
  return ::affinityHead(trunkPair, sInputs, rep, binder, receptor, n, tap);
}
}  // namespace lfheads
#endif
