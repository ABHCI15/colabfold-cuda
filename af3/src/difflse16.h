// difflse16.h - Opt-in Volta (sm_70) Pure-Exact (BG=0, zero token merging) Evolved DiffLSE16
// Diffusion Token Attention (D=48, H=16, QB=64/32, BK=16).
//
// Discovered by 120,000-eval unshackled 2D MAP-Elites evolution (Chokyotager/CuBeans@570a9ce
// pareto_front) on real OpenBind-0 diffusion dumps (N=896, ligand slice, 5x metal/ligand spikes).
//
// Key Discovery (100% static across all 200 denoising steps -> 0.000 ms/step!):
//   B_eff[h, qw, kb] = 0.998*B_lse + 1.577*B_mean - 0.352*B_std - 0.285*B_qmax - 0.367*B_kmax
//   S[s, h, qw, kb]  = B_eff[h, qw, kb] + 1.350*(Q_mean . K_mid) + 0.445*(|Q_mean| . K_half)
//   keep(s, h, qb, kb) = exists w: S >= tau * log2(sum 2^{S/tau}) - delta OR kb in {qw, NK-1, cf}
//                        OR !finite(Q, K, V, B)   (row-isolated dense fallback!)
//
// Formal Bean spec (beanc verified): af3/src/bean/difflse16.bean.
// Strictly OFF by default (LF_DIFFLSE16=0 -> 0-byte diff). Pure exact kept keys (zero merging).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_DIFFLSE16
#define LF_DIFFLSE16 0
#endif

// Opt-in DiffLSE16 v2 (ID43_ns_pure: 6-term static bias with B_lse2 + entropy-adaptive margin).
// Enable both LF_DIFFLSE16=1 and LF_DIFFLSE16_V2=1. The runtime gate below
// requires sm_70, so Ada and newer cards only exercise the fallback.
// Zero new workspace bytes, zero new kernels, zero CUDA-Graph step scalars.
// Default 0 -> exact 0-byte parity with PR #1661 DiffLSE16.
#ifndef LF_DIFFLSE16_V2
#define LF_DIFFLSE16_V2 0
#endif
#if LF_DIFFLSE16_V2 != 0 && LF_DIFFLSE16_V2 != 1
#error "LF_DIFFLSE16_V2 must be 0 or 1"
#endif

#ifndef LF_DIFFLSE16_MIN_N
#define LF_DIFFLSE16_MIN_N 769
#endif

// Compile-time evolved parameters (v2 default: ID43_ns_pure; v1 default: PR #1661 id=171/201)
#if LF_DIFFLSE16_V2
#ifndef LF_DIFFLSE16_TAU_MILLI
#define LF_DIFFLSE16_TAU_MILLI 2375
#endif
// In #1956, 16855 kept more exact keys and reduced held-out dump errors.
// The V100 timing table compares 14000 to v1 and OFF. It does not time 16855.
#ifndef LF_DIFFLSE16_DELTA_MILLI
#define LF_DIFFLSE16_DELTA_MILLI 14000
#endif
#ifndef LF_DIFFLSE16_WMID_MILLI
#define LF_DIFFLSE16_WMID_MILLI 1210
#endif
#ifndef LF_DIFFLSE16_WHALF_MILLI
#define LF_DIFFLSE16_WHALF_MILLI 761
#endif
#ifndef LF_DIFFLSE16_BLSE_MILLI
#define LF_DIFFLSE16_BLSE_MILLI 1032
#endif
#ifndef LF_DIFFLSE16_BLSE2_MILLI
#define LF_DIFFLSE16_BLSE2_MILLI 832
#endif
#ifndef LF_DIFFLSE16_BMEAN_MILLI
#define LF_DIFFLSE16_BMEAN_MILLI 599
#endif
#ifndef LF_DIFFLSE16_BSTD_MILLI
#define LF_DIFFLSE16_BSTD_MILLI -1269
#endif
#ifndef LF_DIFFLSE16_BQMAX_MILLI
#define LF_DIFFLSE16_BQMAX_MILLI -52
#endif
#ifndef LF_DIFFLSE16_BKMAX_MILLI
#define LF_DIFFLSE16_BKMAX_MILLI -114
#endif
#ifndef LF_DIFFLSE16_CENT_MILLI
#define LF_DIFFLSE16_CENT_MILLI 394
#endif
#else
#ifndef LF_DIFFLSE16_TAU_MILLI
#define LF_DIFFLSE16_TAU_MILLI 2155
#endif
#ifndef LF_DIFFLSE16_DELTA_MILLI
#define LF_DIFFLSE16_DELTA_MILLI 16500
#endif
#ifndef LF_DIFFLSE16_WMID_MILLI
#define LF_DIFFLSE16_WMID_MILLI 1350
#endif
#ifndef LF_DIFFLSE16_WHALF_MILLI
#define LF_DIFFLSE16_WHALF_MILLI 445
#endif
// Evolved 5-term static bias summary weights (milli-units):
#ifndef LF_DIFFLSE16_BLSE_MILLI
#define LF_DIFFLSE16_BLSE_MILLI 998
#endif
#ifndef LF_DIFFLSE16_BLSE2_MILLI
#define LF_DIFFLSE16_BLSE2_MILLI 0
#endif
#ifndef LF_DIFFLSE16_BMEAN_MILLI
#define LF_DIFFLSE16_BMEAN_MILLI 1577
#endif
#ifndef LF_DIFFLSE16_BSTD_MILLI
#define LF_DIFFLSE16_BSTD_MILLI -352
#endif
#ifndef LF_DIFFLSE16_BQMAX_MILLI
#define LF_DIFFLSE16_BQMAX_MILLI -285
#endif
#ifndef LF_DIFFLSE16_BKMAX_MILLI
#define LF_DIFFLSE16_BKMAX_MILLI -367
#endif
#ifndef LF_DIFFLSE16_CENT_MILLI
#define LF_DIFFLSE16_CENT_MILLI 0
#endif
#endif

#if LF_DIFFLSE16
namespace difflse16 {

static constexpr int D_HEAD     = 48;
static constexpr int HEADS_MAX  = 16;
static constexpr int QB         = 64;
static constexpr int BK         = 16;
static constexpr int MAX_NK     = 256; // N up to 4096
static constexpr int MAX_N      = MAX_NK * BK;
static constexpr int MASK_WORDS = 4;   // 256 bits = 4 x uint64_t

inline size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }

inline thread_local bool ON = false;
inline thread_local uint64_t CHAIN_FLOOR[MASK_WORDS] = {0ull, 0ull, 0ull, 0ull};

inline void clearChainFloor() {
  for (int i = 0; i < MASK_WORDS; ++i) CHAIN_FLOOR[i] = 0ull;
}

// Per-device TLS readiness check: cc == 70, native sm_70 cubin (rejects lower-PTX stubs). Capture-safe.
#if defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70
inline bool ready() { return false; }
#else
bool ready();
#endif

inline bool eligible(int cc, int n, int heads, int d, int ns) {
  if (!ON || cc != 70 || heads <= 0 || heads > HEADS_MAX || d != D_HEAD || ns <= 0) return false;
  if (ns > 65535 / heads) return false;  // launchStep uses one grid slice per sample and head
  if (n < LF_DIFFLSE16_MIN_N || n > MAX_N) return false;
  return true;
}

// Static per-block B_eff buffer bytes (computed ONCE per fold before step 1 -> 0.000 ms/step!)
inline size_t bEffBytes(int n, int heads) {
  const size_t nk = (size_t)(n + BK - 1) / BK;
  return align16((size_t)heads * nk * nk * sizeof(float));
}

struct StepLayout {
  size_t offQMean;
  size_t offKMid;
  size_t offKHalf;
  size_t offRowBad;
  size_t offMask;
  size_t totalBytes;
};

inline StepLayout stepLayout(int n, int heads, int ns) {
  const size_t nk   = (size_t)(n + BK - 1) / BK;
  const size_t nq64 = (size_t)(n + QB - 1) / QB;
  const size_t qkB  = (size_t)ns * (size_t)heads * nk * (size_t)D_HEAD * sizeof(half);
  StepLayout w{};
  size_t cur = 0;
  w.offQMean  = cur; cur = align16(cur + qkB);
  w.offKMid   = cur; cur = align16(cur + qkB);
  w.offKHalf  = cur; cur = align16(cur + qkB);
  w.offRowBad = cur; cur = align16(cur + (size_t)ns * sizeof(unsigned));
  w.offMask   = cur; cur = align16(cur + (size_t)ns * (size_t)heads * nq64 * (size_t)MASK_WORDS * sizeof(uint64_t));
  w.totalBytes = cur;
  return w;
}

inline size_t stepBytes(int n, int heads, int ns) {
  return stepLayout(n, heads, ns).totalBytes;
}

#if defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70
inline bool prepStaticBias(const half*, int, float*, int, int, cudaStream_t) { return false; }
inline bool launchStep(const half*, const half*, int, const float*,
                       half*, int, int, int, float,
                       const float*, const uint64_t*,
                       void*, cudaStream_t, cudaError_t* = nullptr) { return false; }
#else
// Stage 1 (called ONCE per block per fold during trunk cache build — NOT inside step loop!).
// Computes evolved 5-term static bias summary B_eff[h, qw, kb] and flags nonfinite B via NaN.
bool prepStaticBias(const half* bias, int stride, float* bEff,
                    int n, int heads, cudaStream_t stream);

// Stages 2-4 (called per diffusion step; capture-safe, zero allocations, zero host syncs!).
// Row-isolated NaN/Inf fallback: any poisoned sample row forces dense ONLY on that sample row.
bool launchStep(const half* qkvg, const half* bias, int stride, const float* bEff,
                half* out, int n, int heads, int ns, float scale,
                const float* qBias, const uint64_t* chainFloor4,
                void* stepWork, cudaStream_t stream, cudaError_t* outErr = nullptr);
#endif

}  // namespace difflse16
#endif  // LF_DIFFLSE16
