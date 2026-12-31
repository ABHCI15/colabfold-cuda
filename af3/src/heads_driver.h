#pragma once
// The output heads launch kernels owned by the existing parts. Compile their
// host callers once, outside foldMain. A part compiled with implicit forms
// still needs the original call graph to instantiate its kernel templates.
namespace lfheads {
#if defined(LF_AF3_HEADS_SPLIT) && LF_AF3_HEADS_SPLIT && LF_KSHARD == 0
ConfidenceOut confidenceHead(const float* trunkPair, const float* trunkSingle, const float* targetFeat,
                             const float* pseudoBeta, const float* seqMask, const float* pairMask, int n,
                             bool consumeTrunkPair = false, const std::function<void()>& trunkPairRead = {},
                             bool needPde = true);
ConfidenceOut confidenceSharded(const mg::Shared& trunkZ, int lo, int rowsHere, const float* trunkSingle,
                                const float* targetFeat, const float* pseudoBeta, const float* seqMask,
                                const float* pairMask, int n, bool consume = false, bool needPde = true);
Structural expandStructural(const float* trunkSingle, const float* trunkPair, const float* targetFeat, int nRes,
                            bool fast, float** parkTrunk = nullptr, size_t parkBytes = 0, cudaEvent_t expanded = nullptr);
DdeConfidence ddeConfidence(const float* refinedPair, const float* refinedSingle, const float* sInputs,
                            const float* coords, const float* seqMask, const float* pairMask, const float* bias,
                            int n, int dense, int tmTokens, bool consume = false, bool residueTokens = false,
                            bool needPde = true, bool pair16 = false, bool srcPair16 = false);
AffinityResult affinityHead(const float* trunkPair, const float* sInputs, const float* rep, const float* binder,
                            const float* receptor, int n, const AffinityTap& tap = {});
#else
using ::confidenceHead;
using ::confidenceSharded;
using ::expandStructural;
using ::ddeConfidence;
using ::affinityHead;
#endif
}  // namespace lfheads
