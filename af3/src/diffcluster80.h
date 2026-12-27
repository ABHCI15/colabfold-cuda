// diffcluster80.h - Evolved DiffCluster48 O(N * K) diffusion token attention (D=48, H=16) for Ampere/Ada (sm_80..89).
//
// Off by default (LF_DIFF_CLUSTER80=0); build with --define=LF_DIFF_CLUSTER80=1 to enable opt-in under --approx
// (lfmath::allowApprox()). Default --approx=0 and --f32 are completely untouched.
// Separate translation unit (diffcluster80_tu.cu) with zero runtime env vars, zero dlopen, and zero global pointer maps.
// All persistent & scratch memory lives inside cf-af3's scratch arena (gated by upfront roomFor() check).
//
// Algorithm (discovered by open-ended evolution in CuBeans/pfkernels/open_ended_diff_v2.py):
//   - Refresh steps (step % 40 == 0, 5 out of 200 steps, run eagerly outside CUDA Graph):
//       1. Exact Tensor-Core multi-sample block mass stats & V norms averaged with equal weight across ALL S samples
//          (same-order repeat deterministic; FP32 sample-order accumulation, so not bitwise permutation-invariant)
//          ranked by p_sum + 0.30 * pv_sum at QB=16, BK=8.
//       2. 3-iter parallel weighted k-means on [K/stdK, 0.5*V/stdV] (w = p_key^0.75) -> M=48 super-tokens
//          (cluster assignment cid uses sample 0's K/V geometry; per-step fast pooling computes each sample's own Kc/Vc).
//       3. Static mean cluster bias Bc_eff[h, q, c] = mean_{j in c}(Bias_log2[h, q, j]) + log2(unm_cnt[qt, c]).
//   - Fast steps (195 out of 200 steps, captured inside cf-af3's CUDA Graph):
//       1. Zero-atomic vectorized half2 SMEM scatter-pool of Kc[s], Vc[s] per sample weighted by sqrt(p_key).
//       2. RS=5/4/1 zero-waste Shared-Bias Tensor Core kernel (1..2 fine tiles + 0..1 contiguous super-token tile).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_DIFF_CLUSTER80
#define LF_DIFF_CLUSTER80 0
#endif

#ifndef LF_DIFF_CLUSTER80_MIN_N
#define LF_DIFF_CLUSTER80_MIN_N 640
#endif

#ifndef LF_DIFF_CLUSTER80_REFRESH
#define LF_DIFF_CLUSTER80_REFRESH 40
#endif

#if LF_DIFF_CLUSTER80
namespace diffcluster80 {

static constexpr int HEADS           = 16;
static constexpr int D_HEAD          = 48;
static constexpr int QB              = 16;
static constexpr int BK_SUB          = 8;
static constexpr int M_CLUST         = 48;
static constexpr int MAX_FINE_SUBS   = 12;
static constexpr int MAX_NK          = 512;  // supports up to N = 4096
static constexpr int REFRESH_CADENCE = LF_DIFF_CLUSTER80_REFRESH;

inline size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }

inline bool eligible(int cc, int n, int heads, int dHead) {
  if (cc < 80 || cc >= 90) return false;
  if (heads != HEADS || dHead != D_HEAD) return false;
  if (n < LF_DIFF_CLUSTER80_MIN_N || n > MAX_NK * BK_SUB) return false;
  return true;
}

struct BlockLayout {
  size_t offBidx, offMode, offCid, offWp, offBc, offCnt;
  size_t blockBytes;
};

inline BlockLayout blockLayout(int n) {
  const size_t nq = (size_t)(n + QB - 1) / QB;
  BlockLayout l{};
  size_t cur = 0;
  l.offBidx = cur; cur = align16(cur + (size_t)HEADS * nq * MAX_FINE_SUBS * sizeof(uint16_t));
  l.offMode = cur; cur = align16(cur + (size_t)HEADS * nq * sizeof(uint8_t));
  l.offCid  = cur; cur = align16(cur + (size_t)HEADS * n * sizeof(uint8_t));
  l.offWp   = cur; cur = align16(cur + (size_t)HEADS * n * sizeof(half));
  l.offBc   = cur; cur = align16(cur + (size_t)HEADS * n * M_CLUST * sizeof(half));
  l.offCnt  = cur; cur = align16(cur + (size_t)HEADS * M_CLUST * sizeof(int));
  l.blockBytes = cur;
  return l;
}

inline size_t persistBytes(int nBlocks, int n) {
  return (size_t)nBlocks * blockLayout(n).blockBytes;
}

struct TmpLayout {
  size_t offVnBlk, offPBlk, offHeadInv, offC, offCnew, offWsum, offKc, offVc;
  size_t totalBytes;
};

inline TmpLayout tmpLayout(int rows, int n) {
  const size_t nk = (size_t)(n + BK_SUB - 1) / BK_SUB;
  TmpLayout t{};
  size_t cur = 0;
  t.offVnBlk   = cur; cur = align16(cur + (size_t)HEADS * nk * sizeof(float));
  t.offPBlk    = cur; cur = align16(cur + (size_t)HEADS * nk * sizeof(float));
  t.offHeadInv = cur; cur = align16(cur + (size_t)HEADS * 2 * sizeof(float));
  t.offC       = cur; cur = align16(cur + (size_t)HEADS * M_CLUST * 96 * sizeof(float));
  t.offCnew    = cur; cur = align16(cur + (size_t)HEADS * M_CLUST * 96 * sizeof(float));
  t.offWsum    = cur; cur = align16(cur + (size_t)HEADS * M_CLUST * sizeof(float));
  t.offKc      = cur; cur = align16(cur + (size_t)rows * HEADS * M_CLUST * D_HEAD * sizeof(half));
  t.offVc      = cur; cur = align16(cur + (size_t)rows * HEADS * M_CLUST * D_HEAD * sizeof(half));
  t.totalBytes = cur;
  return t;
}

inline size_t tmpBytes(int rows, int n) { return tmpLayout(rows, n).totalBytes; }

// True iff compiled binary has sm_80+ code and dynamic SMEM attributes succeed. Call outside capture.
bool ready();

// Refresh persistent tables for block b (call eagerly on step % REFRESH_CADENCE == 0 before dense attention).
void refresh(const half* qkvg, const half* bias, int stride, int n, int rows,
             float scale, const float* qBias, int blockIdx, void* persistBuf, void* tmpBuf, cudaStream_t stream);

// Fast path for block b (CUDA-Graph capture/replay safe).
void runFast(const half* qkvg, const half* bias, int stride, half* out, int n, int rows,
             float scale, const float* qBias, int blockIdx, void* persistBuf, void* tmpBuf, cudaStream_t stream);

}  // namespace diffcluster80
#endif
