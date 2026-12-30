// st90.cuh - Hopper (sm_90a) single-track attention (D=24, H=16) with half pair logits (pre-scaled by log2e).
// 1 WG/CTA (128 threads), 64 query rows, 3 stages by TMA: the bias {64,64,1} SW128, K and V {24,64} into SW64 [64][32],
// K[:,24..31]=0, V[:,24..31]=1.0h so m64n32k16 computes O[24] and softmax denominator l in one WGMMA.
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Opt in to the same half-logit path for rows that cannot be read by TMA.
// 1 admits unaligned lengths at --approx=2. For a same-math byte control,
// 2 also uses direct loads at aligned lengths that normally use bias TMA.
// The head stride is still padded to 16 bytes by each producer.
#ifndef LF_ST90_RAGGED
#define LF_ST90_RAGGED 0
#endif
#if LF_ST90_RAGGED < 0 || LF_ST90_RAGGED > 3
#error "LF_ST90_RAGGED must be 0, 1, 2 or 3"
#endif

namespace st90 {

void tu_run(const half* qkvg, const float* qBias, const half* pl, size_t plHead, half* out,
            int n, int heads, float scale, float gateBias, cudaStream_t stream, bool usePdl);
// LF_ST90_RAG (with LF_ST90_RAGGED=3): 0 = stock fallback at n%8, 1 = direct kernel at every ragged n,
// 3 = even ragged n direct, odd n pad copy + TMA (the default when built with LF_ST90_RAGGED=3)
inline int ragMode() { static const int r = getenv("LF_ST90_RAG") ? atoi(getenv("LF_ST90_RAG")) : (LF_ST90_RAGGED == 3 ? 3 : 0); return r; }

#if !defined(LF_ST90_TU)
inline bool run(const half* qkvg, const float* qBias, const half* pl, size_t plHead, half* out,
                int n, int heads, float scale, float gateBias) {
  if (heads != 16 || (!LF_ST90_RAGGED && (n & 7) != 0) || (plHead & 7) != 0 || n < 64 || n > 4096) return false;
#if LF_ST90_RAGGED == 3
  if ((n & 7) && ragMode() == 0) return false;
#endif
#if LF_ST90_RAGGED
  if (plHead < (size_t)n * n) return false;
#endif
  const bool usePdl = ((trunkPdlMask() & (1 << 6)) != 0) && pdlUse();
  tu_run(qkvg, qBias, pl, plHead, out, n, heads, scale, gateBias, STREAM, usePdl);
  return true;
}
#endif

}  // namespace st90
