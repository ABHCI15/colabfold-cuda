// trimul_chroute_q4_tu.cu - Separate translation unit for LF_TRI_CHROUTE_Q4
// (CuBeans-Evolved Dynamic Channel-Routed Mixed-Precision BF16 + Micro-Scaled BK=128
// Rademacher-Had64 INT4 Triangle Multiplication for sm_80/86/89).
//
// Formal Bean spec: af3/src/bean/trimul_chroute_q4.bean.
#include "trimul_chroute_q4.h"

#include <cmath>
#include <cstdint>

// Exact BF16 channel fraction = LF_TRI_CHROUTE_Q4_EXACT_NUM / 16
// (e.g., 4 -> 32/128, 3 -> 24/128, 2 -> 16/128, 0 -> 0/128 uniform Q4-RHad64).
// Kept in this TU (not the header) so dev/fastcc reuses af3.cu across sweeps!
#ifndef LF_TRI_CHROUTE_Q4_EXACT_NUM
#define LF_TRI_CHROUTE_Q4_EXACT_NUM 4
#endif

namespace trimul_chroute_q4 {

static constexpr int kTilesPerCh = 16;
static constexpr int kMaxC = 512;

static inline size_t align256(size_t x) {
  return (x + 255u) & ~size_t(255u);
}

static inline int computeCExact(int C) {
  const int num = LF_TRI_CHROUTE_Q4_EXACT_NUM;
  if (num <= 0) return 0;
  if (num >= 16) return C - 1;
  int cEx = (C * num) / 16;
  if (cEx < 1) cEx = 1;
  if (cEx >= C) cEx = C - 1;
  return cEx;
}

static inline int computeKB128(int np) {
  return (np + 127) / 128;
}

#if LF_TRI_CHROUTE_Q4

__device__ __forceinline__ float warpReduceSum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ int warpReduceOr(int v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v |= __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float murmurSign(int k) {
  uint32_t h = (uint32_t)(k + 1337) * 2654435761u;
  h = (h ^ (h >> 16)) * 2246822519u;
  return (h & 1u) ? 1.0f : -1.0f;
}

// 8-thread H_64 butterfly: each thread sub8 in 0..7 holds 8 consecutive elements v[0..7].
// Stages 0..2 (strides 1, 2, 4) are pure register butterflies; stages 3..5 use 3 warp XOR shuffles.
__device__ __forceinline__ void had64_8t(float v[8], int sub8) {
  #pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const float a = v[i] + v[i + 1];
    const float b = v[i] - v[i + 1];
    v[i] = a;
    v[i + 1] = b;
  }
  #pragma unroll
  for (int i = 0; i < 8; i += 4) {
    const float a0 = v[i] + v[i + 2];
    const float b0 = v[i] - v[i + 2];
    const float a1 = v[i + 1] + v[i + 3];
    const float b1 = v[i + 1] - v[i + 3];
    v[i] = a0;
    v[i + 2] = b0;
    v[i + 1] = a1;
    v[i + 3] = b1;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float a = v[i] + v[i + 4];
    const float b = v[i] - v[i + 4];
    v[i] = a;
    v[i + 4] = b;
  }
  #pragma unroll
  for (int mask = 1; mask <= 4; mask <<= 1) {
    const bool hi = (sub8 & mask) != 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float p = __shfl_xor_sync(0xffffffffu, v[i], mask);
      v[i] = hi ? (p - v[i]) : (v[i] + p);
    }
  }
}

__device__ __forceinline__ uint32_t pack8LocalS4(const float v[8], float inv) {
  if (inv == 0.f) return 0u;
  uint32_t w = 0u;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = __float2int_rn(v[i] * inv);
    if (q > 7) q = 7;
    if (q < -7) q = -7;
    w |= ((uint32_t)(q & 0xF)) << (i * 4);
  }
  return w;
}

// Score every row, including the tail. Both directions use the same Frobenius norm.
__global__ void __launch_bounds__(256)
chroute_q4_score_k(const __nv_bfloat16* __restrict__ A,
                   const __nv_bfloat16* __restrict__ B,
                   float* __restrict__ partA,
                   float* __restrict__ partB,
                   int* __restrict__ partNf,
                   int np, int ldA, size_t csA) {
  const int c    = (int)blockIdx.y;
  const int tid  = (int)blockIdx.x;
  const int tx   = (int)threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;

  const __nv_bfloat16* aCh = A + (size_t)c * csA;
  const __nv_bfloat16* bCh = B + (size_t)c * csA;

  const bool vec8Ok = ((np & 7) == 0) && ((ldA & 7) == 0) && ((csA & 7) == 0) &&
                      ((((uintptr_t)A | (uintptr_t)B) & 15u) == 0u);
  const int np8 = np >> 3;

  float sA = 0.0f;
  float sB = 0.0f;
  int nf = 0;

  const int rowStep = kTilesPerCh * 8;
  for (int i = tid * 8 + warp; i < np; i += rowStep) {
    const __nv_bfloat16* ar = aCh + (size_t)i * (size_t)ldA;
    const __nv_bfloat16* br = bCh + (size_t)i * (size_t)ldA;
    if (vec8Ok) {
      const uint4* ar4 = reinterpret_cast<const uint4*>(ar);
      const uint4* br4 = reinterpret_cast<const uint4*>(br);
      for (int m = lane; m < np8; m += 32) {
        const uint4 ua = ar4[m];
        const uint4 ub = br4[m];
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&ua);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ub);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          const float2 fa = __bfloat1622float2(a2[t]);
          const float2 fb = __bfloat1622float2(b2[t]);
          sA += fa.x * fa.x + fa.y * fa.y;
          sB += fb.x * fb.x + fb.y * fb.y;
          if (!isfinite(fa.x) || !isfinite(fa.y) || !isfinite(fb.x) || !isfinite(fb.y)) nf = 1;
        }
      }
    } else {
      for (int k = lane; k < np; k += 32) {
        const float av = __bfloat162float(ar[k]);
        const float bv = __bfloat162float(br[k]);
        sA += av * av;
        sB += bv * bv;
        if (!isfinite(av) || !isfinite(bv)) nf = 1;
      }
    }
  }

  sA = warpReduceSum(sA);
  sB = warpReduceSum(sB);
  nf = warpReduceOr(nf);

  __shared__ float smA[8];
  __shared__ float smB[8];
  __shared__ int   smNf[8];
  if (lane == 0) {
    smA[warp]  = sA;
    smB[warp]  = sB;
    smNf[warp] = nf;
  }
  __syncthreads();

  if (tx == 0) {
    float totA = 0.0f;
    float totB = 0.0f;
    int totNf = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      totA += smA[w];
      totB += smB[w];
      totNf |= smNf[w];
    }
    const int outIdx = c * kTilesPerCh + tid;
    partA[outIdx]  = totA;
    partB[outIdx]  = totB;
    partNf[outIdx] = totNf;
  }
}

// Deterministic single-CTA ranker: top cExact -> exact BF16 ptrs, rest -> q4Idx[].
__global__ void __launch_bounds__(256)
chroute_q4_rank_k(const float* __restrict__ partA,
                  const float* __restrict__ partB,
                  const int* __restrict__ partNf,
                  const __nv_bfloat16* A,
                  const __nv_bfloat16* B,
                  __nv_bfloat16* Pout,
                  void** __restrict__ aExPtrs,
                  void** __restrict__ bExPtrs,
                  void** __restrict__ pExPtrs,
                  int* __restrict__ q4Idx,
                  size_t csA, size_t csC,
                  int C, int cExact, float alpha, unsigned* overflow) {
  __shared__ float sScore[kMaxC];
  __shared__ int   sNf[kMaxC];

  const int tx = (int)threadIdx.x;
  for (int c = tx; c < C; c += 256) {
    float sA = 0.0f;
    float sB = 0.0f;
    int nf = 0;
    const int base = c * kTilesPerCh;
    #pragma unroll
    for (int t = 0; t < kTilesPerCh; ++t) {
      sA += partA[base + t];
      sB += partB[base + t];
      nf |= partNf[base + t];
    }
    const float score = sqrtf(sA) * sqrtf(sB);
    // A 128-element quantized vector has norm at most
    // (1 + sqrt(128)/14) times its input norm. Leave ample headroom for
    // both sides, the FP32 reduction and the final BF16 conversion.
    const bool bad = nf || !isfinite(sA) || !isfinite(sB) || !isfinite(score) ||
                     !isfinite(alpha) || score * fmaxf(1.f, fabsf(alpha)) > 1.e37f;
    if (bad) atomicExch(overflow, 1u);
    sNf[c] = bad ? 1 : 0;
    sScore[c] = bad ? INFINITY : score;
  }
  if (!cExact) return;  // Uniform INT4 still needs the range check.
  __syncthreads();

  for (int c = tx; c < C; c += 256) {
    const float sc = sScore[c];
    const int nfc = sNf[c];
    int rank = 0;
    for (int j = 0; j < C; ++j) {
      if (j == c) continue;
      const int nfj = sNf[j];
      const float sj = sScore[j];
      const bool jWins = (nfj != nfc) ? (nfj > nfc) : ((sj > sc) || (sj == sc && j < c));
      if (jWins) ++rank;
    }
    if (rank < cExact) {
      aExPtrs[rank] = const_cast<__nv_bfloat16*>(A + (size_t)c * csA);
      bExPtrs[rank] = const_cast<__nv_bfloat16*>(B + (size_t)c * csA);
      pExPtrs[rank] = Pout + (size_t)c * csC;
    } else {
      q4Idx[rank - cExact] = c;
    }
  }
}

// Fast 16-thread-per-(row, kb) outgoing Rademacher-Had64 + BK=128 symmetric INT4 quantizer.
// Uses 128-bit uint4 coalesced loads, 3-shuffle H_64, 0 packing shuffles, 64B coalesced writes.
// Grid: (KB128, (np + 15) / 16, C_q4), Block: 256 (16 half-warps = 16 rows per CTA).
__global__ void __launch_bounds__(256)
quant_rhad64_s4_out_k(const __nv_bfloat16* __restrict__ A,
                      const __nv_bfloat16* __restrict__ B,
                      const int* __restrict__ q4Idx,
                      uint32_t* __restrict__ Aq,
                      float* __restrict__ As,
                      uint32_t* __restrict__ Bq,
                      float* __restrict__ Bs,
                      int np, int ldA, size_t csA, int KB128) {
  const int cq    = (int)blockIdx.z;
  const int row   = (int)blockIdx.y * 16 + ((int)threadIdx.x >> 4);
  const int kb    = (int)blockIdx.x;
  const int sub16 = (int)threadIdx.x & 15;
  const int sub8  = sub16 & 7;
  const bool rowValid = (row < np);

  const int origC = q4Idx ? q4Idx[cq] : cq;
  const int k0 = kb * 128 + sub16 * 8;
  const bool vecOk = rowValid && (k0 + 8 <= np) && ((ldA & 7) == 0) && ((csA & 7) == 0) &&
                     ((((uintptr_t)A | (uintptr_t)B) & 15u) == 0u);

  float sg[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    sg[i] = murmurSign(k0 + i);
  }

  auto quantOne = [&](const __nv_bfloat16* X, uint32_t* Xq, float* Xs) {
    const __nv_bfloat16* xr = X + (size_t)origC * csA + (size_t)(rowValid ? row : 0) * (size_t)ldA;
    float v[8];
    if (vecOk) {
      const uint4 u = *reinterpret_cast<const uint4*>(xr + k0);
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&u);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const float2 f = __bfloat1622float2(x2[t]);
        v[2 * t]     = f.x * sg[2 * t];
        v[2 * t + 1] = f.y * sg[2 * t + 1];
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = (rowValid && (k0 + i < np)) ? (__bfloat162float(xr[k0 + i]) * sg[i]) : 0.0f;
      }
    }
    int nf = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (!isfinite(v[i])) nf = 1;
    }

    // All 32 lanes in warp participate unconditionally in warp shuffles (never deadlock on odd np!).
    had64_8t(v, sub8);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (!isfinite(v[i])) nf = 1;
      amax = fmaxf(amax, fabsf(v[i]));
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      nf |= __shfl_xor_sync(0xffffffffu, nf, off);
    }

    if (rowValid) {
      const float inv = (amax > 1e-30f && !nf) ? (7.0f / amax) : 0.0f;
      const float sc  = nf ? NAN : (amax * (0.125f / 7.0f));

      uint32_t* dst = Xq + (((size_t)cq * (size_t)np + (size_t)row) * (size_t)KB128 + (size_t)kb) * 16u;
      dst[sub16] = pack8LocalS4(v, inv);
      if (sub16 == 0) {
        Xs[((size_t)cq * (size_t)np + (size_t)row) * (size_t)KB128 + (size_t)kb] = sc;
      }
    }
  };

  quantOne(A, Aq, As);
  quantOne(B, Bq, Bs);
}

// Fast 128(k) x 64(j) full cache-line incoming transpose + Rademacher-Had64 + BK=128 INT4 quantizer.
// Grid: (KB128, (np + 63) / 64, C_q4), Block: 256 (16 half-warps, 4 cols per half-warp).
__global__ void __launch_bounds__(256)
quant_rhad64_s4_in_k(const __nv_bfloat16* __restrict__ A,
                     const __nv_bfloat16* __restrict__ B,
                     const int* __restrict__ q4Idx,
                     uint32_t* __restrict__ Atq,
                     float* __restrict__ Ats,
                     uint32_t* __restrict__ Btq,
                     float* __restrict__ Bts,
                     int np, int ldA, size_t csA, int KB128) {
  const int cq    = (int)blockIdx.z;
  const int j0    = (int)blockIdx.y * 64;
  const int kb    = (int)blockIdx.x;
  const int tx    = (int)threadIdx.x;
  const int hw    = tx >> 4;
  const int sub16 = tx & 15;
  const int sub8  = sub16 & 7;

  const int origC = q4Idx ? q4Idx[cq] : cq;
  const int kBase = kb * 128;

  // 128 x 65 bf16 = 16,640 B SMEM (padded stride 65 -> zero bank conflicts on transposed read)
  __shared__ __nv_bfloat16 smTile[128][65];

  const bool vecOk = ((ldA & 7) == 0) && ((csA & 7) == 0) && (j0 + 64 <= np) &&
                     ((((uintptr_t)A | (uintptr_t)B) & 15u) == 0u);

  const int k0 = kBase + sub16 * 8;
  float sg[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    sg[i] = murmurSign(k0 + i);
  }

  auto quantOneIn = [&](const __nv_bfloat16* X, uint32_t* Xq, float* Xs) {
    const __nv_bfloat16* xCh = X + (size_t)origC * csA;
    if (vecOk) {
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int idx  = tx + u * 256;
        const int kLoc = idx >> 3;
        const int jGrp = (idx & 7) * 8;
        const int gk   = kBase + kLoc;
        const uint4 v4 = (gk < np)
            ? *reinterpret_cast<const uint4*>(xCh + (size_t)gk * (size_t)ldA + (size_t)(j0 + jGrp))
            : make_uint4(0u, 0u, 0u, 0u);
        const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&v4);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          smTile[kLoc][jGrp + t] = vp[t];
        }
      }
    } else {
      const int jLoc = tx & 63;
      const int gj   = j0 + jLoc;
      #pragma unroll
      for (int r = 0; r < 32; ++r) {
        const int kLoc = r * 4 + (tx >> 6);
        const int gk   = kBase + kLoc;
        smTile[kLoc][jLoc] = (gk < np && gj < np) ? xCh[(size_t)gk * (size_t)ldA + (size_t)gj]
                                                  : __float2bfloat16(0.0f);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int jl  = hw * 4 + iter;
      const int col = j0 + jl;
      const bool colValid = (col < np);
      float v[8];
      int nf = 0;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float val = colValid ? (__bfloat162float(smTile[sub16 * 8 + i][jl]) * sg[i]) : 0.0f;
        v[i] = val;
        if (!isfinite(val)) nf = 1;
      }
      // Unconditional warp shuffles across all 32 lanes (prevents deadlock when hw=0 active, hw=1 OOB).
      had64_8t(v, sub8);

      float amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
          if (!isfinite(v[i])) nf = 1;
        amax = fmaxf(amax, fabsf(v[i]));
      }
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        nf |= __shfl_xor_sync(0xffffffffu, nf, off);
      }

      if (colValid) {
        const float inv = (amax > 1e-30f && !nf) ? (7.0f / amax) : 0.0f;
        const float sc  = nf ? NAN : (amax * (0.125f / 7.0f));

        uint32_t* dst = Xq + (((size_t)cq * (size_t)np + (size_t)col) * (size_t)KB128 + (size_t)kb) * 16u;
        dst[sub16] = pack8LocalS4(v, inv);
        if (sub16 == 0) {
          Xs[((size_t)cq * (size_t)np + (size_t)col) * (size_t)KB128 + (size_t)kb] = sc;
        }
      }
    }
    __syncthreads();
  };

  quantOneIn(A, Atq, Ats);
  quantOneIn(B, Btq, Bts);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
__device__ __forceinline__ void cpAsync16(void* smemPtr, const void* globPtr, bool pred) {
  const unsigned smemAddr = static_cast<unsigned>(__cvta_generic_to_shared(smemPtr));
  if (pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smemAddr), "l"(globPtr) : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(smemAddr), "l"(globPtr) : "memory");
  }
}
#endif

// 2-stage cp.async XOR-swizzled BK=128 micro-scaled INT4 MMA GEMM (sm_80/86/89).
__global__ void __launch_bounds__(256)
gemm_s4_bk128_micro_k(const uint32_t* __restrict__ L,
                      const float* __restrict__ sL,
                      const uint32_t* __restrict__ R,
                      const float* __restrict__ sR,
                      const int* __restrict__ q4Idx,
                      __nv_bfloat16* __restrict__ P,
                      int np, int ldC, size_t csC, int KB128, float alpha) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
  const int cq   = (int)blockIdx.z;
  const int bm   = (int)blockIdx.y * 128;
  const int bn   = (int)blockIdx.x * 128;
  const int tx   = (int)threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int wm   = (warp >> 1) * 32;
  const int wn   = (warp & 1) * 64;

  __shared__ __align__(16) uint32_t smL[2][128][16];
  __shared__ __align__(16) uint32_t smR[2][128][16];
  __shared__ float    smSL[2][128];
  __shared__ float    smSR[2][128];

  float facc[2][8][4];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        facc[i][j][r] = 0.0f;
      }
    }
  }

  const size_t strideQ = (size_t)np * (size_t)KB128 * 16u;
  const size_t strideS = (size_t)np * (size_t)KB128;
  const uint32_t* lCh = L + (size_t)cq * strideQ;
  const uint32_t* rCh = R + (size_t)cq * strideQ;
  const float* slCh   = sL + (size_t)cq * strideS;
  const float* srCh   = sR + (size_t)cq * strideS;

  auto issueStage = [&](int kb, int st) {
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tx + u * 256;
      const int row = idx >> 2;
      const int ch  = idx & 3;
      const int swz = ch ^ (row & 3);
      const int gm  = bm + row;
      const int gn  = bn + row;
      cpAsync16(&smL[st][row][swz * 4],
                lCh + ((size_t)(gm < np ? gm : 0) * (size_t)KB128 + (size_t)kb) * 16u + (size_t)(ch * 4),
                gm < np);
      cpAsync16(&smR[st][row][swz * 4],
                rCh + ((size_t)(gn < np ? gn : 0) * (size_t)KB128 + (size_t)kb) * 16u + (size_t)(ch * 4),
                gn < np);
    }
    if (tx < 128) {
      smSL[st][tx] = (bm + tx < np) ? slCh[(size_t)(bm + tx) * (size_t)KB128 + (size_t)kb] : 0.0f;
      smSR[st][tx] = (bn + tx < np) ? srCh[(size_t)(bn + tx) * (size_t)KB128 + (size_t)kb] : 0.0f;
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (KB128 > 0) issueStage(0, 0);

  const int gRow = lane >> 2;
  const int gK   = lane & 3;

  for (int kb = 0; kb < KB128; ++kb) {
    if (kb + 1 < KB128) {
      issueStage(kb + 1, (kb + 1) & 1);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const int cur = kb & 1;
    int d[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          d[mi][ni][r] = 0;
        }
      }
    }

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int cLo = sub * 2;
      const int cHi = sub * 2 + 1;
      uint32_t ra[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = wm + mi * 16 + gRow;
        const int r1 = r0 + 8;
        ra[mi][0] = smL[cur][r0][(cLo ^ (r0 & 3)) * 4 + gK];
        ra[mi][1] = smL[cur][r1][(cLo ^ (r1 & 3)) * 4 + gK];
        ra[mi][2] = smL[cur][r0][(cHi ^ (r0 & 3)) * 4 + gK];
        ra[mi][3] = smL[cur][r1][(cHi ^ (r1 & 3)) * 4 + gK];
      }
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int rn = wn + ni * 8 + gRow;
        const uint32_t rb0 = smR[cur][rn][(cLo ^ (rn & 3)) * 4 + gK];
        const uint32_t rb1 = smR[cur][rn][(cHi ^ (rn & 3)) * 4 + gK];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d[mi][ni][0]), "+r"(d[mi][ni][1]), "+r"(d[mi][ni][2]), "+r"(d[mi][ni][3])
            : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]), "r"(rb0), "r"(rb1)
          );
        }
      }
    }

    float fa0[2], fa1[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = wm + mi * 16 + gRow;
      fa0[mi] = smSL[cur][r0];
      fa1[mi] = smSL[cur][r0 + 8];
    }
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c0 = wn + ni * 8 + (lane & 3) * 2;
      const float fb0 = smSR[cur][c0];
      const float fb1 = smSR[cur][c0 + 1];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        facc[mi][ni][0] += (float)d[mi][ni][0] * (fa0[mi] * fb0);
        facc[mi][ni][1] += (float)d[mi][ni][1] * (fa0[mi] * fb1);
        facc[mi][ni][2] += (float)d[mi][ni][2] * (fa1[mi] * fb0);
        facc[mi][ni][3] += (float)d[mi][ni][3] * (fa1[mi] * fb1);
      }
    }
    __syncthreads();
  }

  const int origC = q4Idx ? q4Idx[cq] : cq;
  __nv_bfloat16* pCh = P + (size_t)origC * csC;
  const bool vec2Ok = ((ldC & 1) == 0) && ((csC & 1) == 0) && (((uintptr_t)P & 3u) == 0u);
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = bm + wm + mi * 16 + gRow;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c0 = bn + wn + ni * 8 + (lane & 3) * 2;
      if (vec2Ok && c0 + 1 < np) {
        if (r0 < np) {
          *reinterpret_cast<__nv_bfloat162*>(pCh + (size_t)r0 * (size_t)ldC + (size_t)c0) =
              __floats2bfloat162_rn(alpha * facc[mi][ni][0], alpha * facc[mi][ni][1]);
        }
        if (r1 < np) {
          *reinterpret_cast<__nv_bfloat162*>(pCh + (size_t)r1 * (size_t)ldC + (size_t)c0) =
              __floats2bfloat162_rn(alpha * facc[mi][ni][2], alpha * facc[mi][ni][3]);
        }
      } else {
        if (r0 < np) {
          if (c0 < np)     pCh[(size_t)r0 * (size_t)ldC + (size_t)c0]     = __float2bfloat16(alpha * facc[mi][ni][0]);
          if (c0 + 1 < np) pCh[(size_t)r0 * (size_t)ldC + (size_t)(c0 + 1)] = __float2bfloat16(alpha * facc[mi][ni][1]);
        }
        if (r1 < np) {
          if (c0 < np)     pCh[(size_t)r1 * (size_t)ldC + (size_t)c0]     = __float2bfloat16(alpha * facc[mi][ni][2]);
          if (c0 + 1 < np) pCh[(size_t)r1 * (size_t)ldC + (size_t)(c0 + 1)] = __float2bfloat16(alpha * facc[mi][ni][3]);
        }
      }
    }
  }
#else
  (void)L; (void)sL; (void)R; (void)sR; (void)q4Idx; (void)P;
  (void)np; (void)ldC; (void)csC; (void)KB128; (void)alpha;
#endif
}

#endif  // LF_TRI_CHROUTE_Q4

bool ready() {
#if LF_TRI_CHROUTE_Q4
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, gemm_s4_bk128_micro_k) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return attr.sharedSizeBytes > 0 && attr.ptxVersion >= 80 && attr.ptxVersion < 90;
#else
  return false;
#endif
}

bool eligible(int cc, int np, int ldA, size_t csA, int ldC, size_t csC, int C) {
#if LF_TRI_CHROUTE_Q4
  if (cc != 80 && cc != 86 && cc != 89) return false;
  if (np < 256 || C < 32 || C > kMaxC) return false;
  if ((np + 15LL) / 16 > 65535) return false;  // grid.y of the outgoing packer
  if (ldA < np || ldC < np) return false;
  if (csA < (size_t)np * (size_t)ldA || csC < (size_t)np * (size_t)ldC) return false;
  return true;
#else
  (void)cc; (void)np; (void)ldA; (void)csA; (void)ldC; (void)csC; (void)C;
  return false;
#endif
}

size_t scratchBytes(int np, int C) {
  const int cEx = computeCExact(C);
  const int cQ4 = C - cEx;
  const int KB128 = computeKB128(np);
  const size_t qBytes     = align256((size_t)cQ4 * (size_t)np * (size_t)KB128 * 64u);
  const size_t sBytes     = align256((size_t)cQ4 * (size_t)np * (size_t)KB128 * sizeof(float));
  const size_t partFBytes = align256((size_t)C * kTilesPerCh * sizeof(float));
  const size_t partIBytes = align256((size_t)C * kTilesPerCh * sizeof(int));
  const size_t ptrBytes   = align256((size_t)3 * (size_t)C * sizeof(void*));
  const size_t idxBytes   = align256((size_t)C * sizeof(int));
  return 2u * qBytes + 2u * sBytes + 2u * partFBytes + partIBytes + ptrBytes + idxBytes;
}

cublasStatus_t run(cublasHandle_t H, cudaStream_t stream,
                   bool outgoing, int np, int ldA, size_t csA,
                   int ldC, size_t csC, int C, float alpha,
                   const __nv_bfloat16* a, const __nv_bfloat16* b,
                   __nv_bfloat16* p, unsigned char* work, unsigned* overflow) {
#if LF_TRI_CHROUTE_Q4
  const int cEx = computeCExact(C);
  const int cQ4 = C - cEx;
  const int KB128 = computeKB128(np);

  const size_t qBytes     = align256((size_t)cQ4 * (size_t)np * (size_t)KB128 * 64u);
  const size_t sBytes     = align256((size_t)cQ4 * (size_t)np * (size_t)KB128 * sizeof(float));
  const size_t partFBytes = align256((size_t)C * kTilesPerCh * sizeof(float));
  const size_t partIBytes = align256((size_t)C * kTilesPerCh * sizeof(int));
  const size_t ptrBytes   = align256((size_t)3 * (size_t)C * sizeof(void*));

  unsigned char* ptr = work;
  uint32_t* aQ4  = reinterpret_cast<uint32_t*>(ptr); ptr += qBytes;
  uint32_t* bQ4  = reinterpret_cast<uint32_t*>(ptr); ptr += qBytes;
  float*    sA   = reinterpret_cast<float*>(ptr);    ptr += sBytes;
  float*    sB   = reinterpret_cast<float*>(ptr);    ptr += sBytes;
  float*    pA   = reinterpret_cast<float*>(ptr);    ptr += partFBytes;
  float*    pB   = reinterpret_cast<float*>(ptr);    ptr += partFBytes;
  int*      pNf  = reinterpret_cast<int*>(ptr);      ptr += partIBytes;
  void**    ptrs = reinterpret_cast<void**>(ptr);    ptr += ptrBytes;
  int*      qIdx = reinterpret_cast<int*>(ptr);

  void** aExPtrs = ptrs;
  void** bExPtrs = ptrs + C;
  void** pExPtrs = ptrs + 2 * C;

  const int* qIdxArg = cEx > 0 ? qIdx : nullptr;
  const dim3 sGrid(kTilesPerCh, (unsigned)C);
  chroute_q4_score_k<<<sGrid, 256, 0, stream>>>(a, b, pA, pB, pNf, np, ldA, csA);
  chroute_q4_rank_k<<<1, 256, 0, stream>>>(
      pA, pB, pNf, a, b, p, aExPtrs, bExPtrs, pExPtrs, qIdx, csA, csC, C, cEx, alpha, overflow);
  if (cEx > 0) {

    const float zero = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
    if (outgoing) {
      st = cublasGemmBatchedEx(
          H, CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, &alpha,
          (const void* const*)bExPtrs, CUDA_R_16BF, ldA,
          (const void* const*)aExPtrs, CUDA_R_16BF, ldA,
          &zero, pExPtrs, CUDA_R_16BF, ldC,
          cEx, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
      st = cublasGemmBatchedEx(
          H, CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, &alpha,
          (const void* const*)aExPtrs, CUDA_R_16BF, ldA,
          (const void* const*)bExPtrs, CUDA_R_16BF, ldA,
          &zero, pExPtrs, CUDA_R_16BF, ldC,
          cEx, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    if (st != CUBLAS_STATUS_SUCCESS) return st;
  }

  if (cQ4 > 0) {
    if (outgoing) {
      const dim3 qGrid((unsigned)KB128, (unsigned)((np + 15) / 16), (unsigned)cQ4);
      quant_rhad64_s4_out_k<<<qGrid, 256, 0, stream>>>(
          a, b, qIdxArg, aQ4, sA, bQ4, sB, np, ldA, csA, KB128);
      const dim3 gGrid((unsigned)((np + 127) / 128), (unsigned)((np + 127) / 128), (unsigned)cQ4);
      gemm_s4_bk128_micro_k<<<gGrid, 256, 0, stream>>>(
          aQ4, sA, bQ4, sB, qIdxArg, p, np, ldC, csC, KB128, alpha);
    } else {
      const dim3 qGrid((unsigned)KB128, (unsigned)((np + 63) / 64), (unsigned)cQ4);
      quant_rhad64_s4_in_k<<<qGrid, 256, 0, stream>>>(
          a, b, qIdxArg, aQ4, sA, bQ4, sB, np, ldA, csA, KB128);
      // Incoming: P[i,j] = sum_k B[k,i]*A[k,j] = sum_k Bt[i,k]*At[j,k] -> LHS=bQ4, RHS=aQ4!
      const dim3 gGrid((unsigned)((np + 127) / 128), (unsigned)((np + 127) / 128), (unsigned)cQ4);
      gemm_s4_bk128_micro_k<<<gGrid, 256, 0, stream>>>(
          bQ4, sB, aQ4, sA, qIdxArg, p, np, ldC, csC, KB128, alpha);
    }
  }
  return CUBLAS_STATUS_SUCCESS;
#else
  (void)H; (void)stream; (void)outgoing; (void)np; (void)ldA; (void)csA;
  (void)overflow;
  (void)ldC; (void)csC; (void)C; (void)alpha; (void)a; (void)b; (void)p; (void)work;
  return CUBLAS_STATUS_NOT_SUPPORTED;
#endif
}

}  // namespace trimul_chroute_q4
