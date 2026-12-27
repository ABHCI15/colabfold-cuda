// opta48_sm12.h - Blackwell (sm_120a / sm_121a) Diffusion Token Attention Option A (BN=48, BQ_sel=64)
// Sparse+Coarse exact-partition (zero overlap, zero dropped keys) kernel for --approx.
//
// Default-OFF (-DLF_DIFF_OPTA12=0): compiles completely out with 0 SASS / struct / host diff.
// When -DLF_DIFF_OPTA12=1:
//   - Strictly gated behind --approx (lfmath::allowApprox()), cc >= 120, H == 16, D == 48, N >= LF_DIFF_OPTA12_MINN.
//   - 100% per-step-fresh (refresh_every = 1), zero cross-step state, S=1 == S=5 bit-exact, 0 float atomics,
//     CUDA-Graph safe (all per-step decisions live in device memory; 0 host syncs during steps).
//   - Fold-static bias prepare (once per logical block on step 0 or prepareTransformer):
//       * Strict j < N tail mask before LSE_2 and d_TV (KITE #8125947554)
//       * Greedy adaptive F_tile <= F_MAX ranked by R_tile(b) = max_q [p_bias(q,b) * d_TV(q,b)] until E_tile <= tau_V
//       * KITE #8126250176 necessary-intersection 1-swap rescue at F_MAX, else dense-tile fallback
//       * Bias_c = LSE_2(B(q, I_b)) (-1e4f on fine blocks of each BQ_sel=64 half)
//   - Per-step-fresh coalesced (K_c, V_c) pooling + exact WARP Gram Frobenius ms_exact bypass (gated strictly
//     among sparse_frac > 0 heads, catching multi-chain Block 0 Head 0 spikes).
#pragma once
#ifndef LF_DIFF_OPTA12
#define LF_DIFF_OPTA12 0
#endif
#ifndef LF_DIFF_OPTA12_MINN
#define LF_DIFF_OPTA12_MINN 1400
#endif
#ifndef LF_DIFF_OPTA12_TAU_V_MILLE
#define LF_DIFF_OPTA12_TAU_V_MILLE 50
#endif
#ifndef LF_DIFF_OPTA12_TAU_MS_MILLE
#define LF_DIFF_OPTA12_TAU_MS_MILLE 3500
#endif
#ifndef LF_DIFF_OPTA12_FMAX
#define LF_DIFF_OPTA12_FMAX 12
#endif
#ifndef LF_DIFF_OPTA12_MIN_SAVE_MILLE
#define LF_DIFF_OPTA12_MIN_SAVE_MILLE 150
#endif

#if LF_DIFF_OPTA12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace opta48_sm12 {
constexpr int H = 16;
constexpr int D = 48;
constexpr int BN = 48;
constexpr int BQ_SEL = 64;
constexpr int WARPS = 4;
constexpr int MT = 2;
constexpr int BQ = 16 * MT * WARPS;                                  // 128 queries/CTA (two BQ_SEL=64 halves)
constexpr int BK = BN;                                               // 48 keys/tile (1:1 fg2r48l2 native)
constexpr int MINB = 2;                                              // 2 CTAs/SM in 100 KB SMEM
constexpr int MAX_M = 128;                                           // supports up to N = 6,144 tokens
constexpr int F_MAX = LF_DIFF_OPTA12_FMAX;
constexpr float TAU_V = (float)LF_DIFF_OPTA12_TAU_V_MILLE * 1e-3f;
constexpr float TAU_MS = (float)LF_DIFF_OPTA12_TAU_MS_MILLE * 1e-3f;
constexpr float MIN_SAVE_FRAC = (float)LF_DIFF_OPTA12_MIN_SAVE_MILLE * 1e-3f;
constexpr int GRAM_SPLIT_K = 4;

constexpr size_t KV_BYTES = (size_t)BK * D * 2;                      // 4,608 B
constexpr size_t STAGE = 2 * KV_BYTES + (size_t)BQ * BK * 2;         // 21,504 B
constexpr size_t SCHED_BYTES = 512;                                  // tile schedule + flags in free SMEM headroom
constexpr size_t SMEM = 2 * STAGE + SCHED_BYTES;                     // 43,520 B (42.5 KB <= 48 KB -> 2 CTAs/SM)

inline constexpr size_t align256(size_t b) { return (b + 255u) & ~size_t(255u); }
inline constexpr int numKeyBlocks(int n) { return (n + BN - 1) / BN; }
inline constexpr int numKeyBlocksPad(int n) { return ((numKeyBlocks(n) + BN - 1) / BN) * BN; }
inline constexpr int numQTiles64(int n) { return (n + BQ_SEL - 1) / BQ_SEL; }

inline bool eligible(int cc, int n, int heads, int dim) {
  return (cc == 120 || cc == 121) && heads == H && dim == D &&
         n >= LF_DIFF_OPTA12_MINN && numKeyBlocks(n) <= MAX_M;
}

// Per-block persistent fold-static byte footprint (biasC + masks + denseTile + headHasSparse).
inline size_t blockPersistBytes(int n) {
  const size_t mPad = (size_t)numKeyBlocksPad(n);
  const size_t nq64 = (size_t)numQTiles64(n);
  size_t off = 0;
  off += align256((size_t)H * (size_t)n * mPad * sizeof(half));      // biasC [H, N, M_pad]
  off += align256((size_t)H * nq64 * sizeof(uint64_t));              // fineMaskLo [H, NQ64]
  off += align256((size_t)H * nq64 * sizeof(uint64_t));              // fineMaskHi [H, NQ64]
  off += align256((size_t)H * nq64 * sizeof(uint8_t));               // denseTile  [H, NQ64]
  off += align256((size_t)H * sizeof(uint8_t));                      // headHasSparse [H]
  return off;
}

inline size_t totalPersistBytes(int nblocks, int n) {
  return (size_t)nblocks * blockPersistBytes(n);
}

// Scratch bytes needed once during prepareBlock (eRow + lse2Tmp + rowBad).
inline size_t prepTmpBytes(int n) {
  const size_t m = (size_t)numKeyBlocks(n);
  size_t off = 0;
  off += align256((size_t)H * (size_t)n * m * sizeof(float));        // eRow [H, N, M]
  off += align256((size_t)H * (size_t)n * m * sizeof(float));        // lse2Tmp [H, N, M]
  off += align256((size_t)H * (size_t)n * sizeof(uint8_t));          // rowBad [H, N] (NaN/+Inf guard)
  return off;
}

// Per-step temporary scratch bytes (kc, vc, partGH, headBypass) — shared across all blocks, 0 cross-step state!
inline size_t stepTmpBytes(int ns, int n) {
  const size_t mPad = (size_t)numKeyBlocksPad(n);
  size_t off = 0;
  off += align256((size_t)ns * (size_t)H * mPad * (size_t)D * sizeof(half)); // K_c [NS, H, M_pad, D]
  off += align256((size_t)ns * (size_t)H * mPad * (size_t)D * sizeof(half)); // V_c [NS, H, M_pad, D]
  off += align256((size_t)ns * (size_t)H * (size_t)GRAM_SPLIT_K * 3072u * sizeof(float)); // split-K G/H partials
  off += align256((size_t)ns * (size_t)H * sizeof(uint8_t));                 // headBypass [NS, H]
  return off;
}

// Verifies sm_120+ device code (binaryVersion >= 120, ptxVersion >= 120) and raises dynamic SMEM. Call once outside capture.
bool ready(int cc);

// Builds fold-static Option A tables for one logical block from its FP16 log2(e)-scaled bias [H, N, biasStride].
void prepareBlock(const half* biasHalf, int biasStride, int n, uint8_t* blockPersist, uint8_t* prepTmp,
                  cudaStream_t stream);

// Runs per-step-fresh (K_c, V_c) pooling + exact WARP ms_exact Gram bypass + sparse+coarse attention.
// Writes uint8_t E4M3 x2 (launchOut8) or half (launchHalf). 100% CUDA-Graph safe, S=1 == S=5 deterministic.
void launchOut8(bool useA16, const half* qkvg, const half* biasHalf, int biasStride,
                const uint8_t* blockPersist, uint8_t* stepTmp, uint8_t* out,
                int n, float scale, const float* qBias, size_t rows,
                unsigned* pvOvf, cudaStream_t stream);

void launchHalf(bool useA16, const half* qkvg, const half* biasHalf, int biasStride,
                const uint8_t* blockPersist, uint8_t* stepTmp, half* out,
                int n, float scale, const float* qBias, size_t rows,
                unsigned* pvOvf, cudaStream_t stream);
}  // namespace opta48_sm12
#endif
