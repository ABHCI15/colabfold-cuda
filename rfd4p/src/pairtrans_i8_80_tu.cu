// Standalone translation unit for Ampere (sm_80..sm_88) INT8 IMMA + RHad64 fused PairTransition
// (RFD4-Proteina: P=384, H=768, ReLU, optional b1/b2, optional stats or inline 2-pass LN, optional pairMask).
//
// V2.1 Architecture (0 B spills, 16 warps/SM on sm_80, BK=128 RHad64 per-block scaling):
//   - Zero-spill kernel pairTransI8K<64, 8, 3, 2> guarded to N >= 192 (rows >= 36,864) sharing ONE packed
//     weight slab (594,432 B): BM=64, 8 warps (256 thr, 4x2 grid, 16 rows/warp x 64 cols/warp),
//     register-resident xa[12][4] (48 regs, 0 LDSM(A) in Up), 3-stage BK=64 (8 KB) cp.async W ring,
//     warp-local 2-SHFL-round RHad64(64) with shared BK=128 block scale (halves Phase-3 I2F/FFMA + sScaleH SMEM),
//     3-pass BN_OUT=128 Down with zero-SMEM coalesced 16B uint4 LDG/STG epilogue via nperm32.
//     SMEM = 73.5 KB dynamic (48 KB sH + 24 KB 3x8KB W ring + 1.5 KB float sScaleH) + 0.5 KB static sMaxPair
//     -> 2 CTAs/SM = 16 warps/SM on 164 KB sm_80!
//   - Rule-1 non-finite propagation: uMax >= 0x7f800000u stores quiet NaN scale (0x7fc00000) in both weight
//     packing and dynamic activation quantization; zero/tiny (<= 0x0d800000u) stores 0.f; NaN-safe ReLU.
//   - Deterministic (zero float atomicAdd), 0 B stack/spills across sm_75..sm_120a, explicit CUDA types.
#include "pairtrans_i8_80.h"
#include <cstdio>

namespace rfd4p {
namespace trans_i8_80 {

#if LF_RFD4P_I8_TRANS_ANY

namespace {

constexpr uint64_t RHAD64_SIGNS = 0x9669A55AC33C5AA5ULL;

// Dynamic SMEM: sH[BM*768] + STAGES*8192 + sScaleH[BM*6*4]
// BM64, STAGES=3: 49,152 + 24,576 + 1,536 = 75,264 B (73.5 KB + 0.5 KB static sMaxPair -> 2 CTAs/SM on sm_80)
[[maybe_unused]] constexpr size_t SMEM_BM64 = 49152u + 24576u + 1536u;

__host__ __device__ __forceinline__ int nperm32(int c) {
  const int b = c & ~31, p = c & 31, nt = p >> 3, tig = (p >> 1) & 3, e = p & 1;
  return b + (tig << 3) + (nt << 1) + e;
}

__host__ __device__ __forceinline__ int kphysToCol64(int kp) {
  const int tig = kp >> 4, nt = (kp >> 1) & 7, e = kp & 1;
  return (nt << 3) + (tig << 1) + e;
}

__device__ __forceinline__ uint32_t absBits(float x) {
  return __float_as_uint(x) & 0x7fffffffu;
}

__device__ __forceinline__ float qnanF() {
  return __int_as_float(0x7fc00000);
}

#if defined(__CUDA_ARCH__) && ((LF_RFD4P_I8_TRANS80 && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_RFD4P_TRANS8_SM89 && __CUDA_ARCH__ == 890))
__device__ __forceinline__ float reluNanSafe(float x) {
  return (x <= 0.f) ? 0.f : x;
}

__device__ __forceinline__ uint32_t smU32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int sw32b(int row, int c16) {
  return row * 32 + (c16 ^ (((row >> 2) & 1) << 4));
}

__device__ __forceinline__ int sw64b(int row, int c16) {
  return row * 64 + (c16 ^ (((row >> 1) & 3) << 4));
}

__device__ __forceinline__ uint32_t q4s8(float a, float b, float c, float d, float qs) {
  const uint32_t b0 = __float_as_uint(__fmaf_rn(a, qs, 12582912.f));
  const uint32_t b1 = __float_as_uint(__fmaf_rn(b, qs, 12582912.f));
  const uint32_t b2 = __float_as_uint(__fmaf_rn(c, qs, 12582912.f));
  const uint32_t b3 = __float_as_uint(__fmaf_rn(d, qs, 12582912.f));
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}

__device__ __forceinline__ void wht8_reg(float (&v)[8]) {
  auto bf = [](float& a, float& b) { const float t = a + b; b = a - b; a = t; };
  bf(v[0], v[1]); bf(v[2], v[3]); bf(v[4], v[5]); bf(v[6], v[7]);
  bf(v[0], v[2]); bf(v[1], v[3]); bf(v[4], v[6]); bf(v[5], v[7]);
  bf(v[0], v[4]); bf(v[1], v[5]); bf(v[2], v[6]); bf(v[3], v[7]);
}

__device__ __forceinline__ void rhad64_16x4(float (&v)[8][2], int tig) {
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = (nt << 3) + (tig << 1);
    if (((RHAD64_SIGNS >> c0) & 1ULL) == 0ULL) v[nt][0] = -v[nt][0];
    if (((RHAD64_SIGNS >> (c0 + 1)) & 1ULL) == 0ULL) v[nt][1] = -v[nt][1];
    const float s = v[nt][0] + v[nt][1];
    const float d = v[nt][0] - v[nt][1];
    v[nt][0] = s;
    v[nt][1] = d;
  }
  #pragma unroll
  for (int e = 0; e < 2; ++e) {
    float t[8] = { v[0][e], v[1][e], v[2][e], v[3][e], v[4][e], v[5][e], v[6][e], v[7][e] };
    wht8_reg(t);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) v[nt][e] = t[nt];
  }
  #pragma unroll
  for (int m = 1; m <= 2; m <<= 1) {
    const bool hi = (tig & m) != 0;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float o0 = __shfl_xor_sync(0xffffffffu, v[nt][0], m);
      const float o1 = __shfl_xor_sync(0xffffffffu, v[nt][1], m);
      v[nt][0] = hi ? (o0 - v[nt][0]) : (v[nt][0] + o0);
      v[nt][1] = hi ? (o1 - v[nt][1]) : (v[nt][1] + o1);
    }
  }
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    v[nt][0] *= 0.125f;
    v[nt][1] *= 0.125f;
  }
}

__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

__global__ void __launch_bounds__(64)
packPairTransI8K(PackParams p) {
  const int bidx = (int)blockIdx.x;
  const int t = (int)threadIdx.x;
  __shared__ float sBuf[12][64];
  __shared__ uint32_t sMax[64];

  const bool isW1 = (bidx < PT_H);
  const int nBlks = isW1 ? (PT_P / 64) : (PT_H / 64);
  const int outCol = isW1 ? bidx : nperm32(bidx - PT_H);
  const float* srcRow = isW1 ? (p.w1 + (size_t)outCol * PT_P) : (p.w2 + (size_t)outCol * PT_H);

  uint32_t uMax = 0u;
  for (int blk = 0; blk < nBlks; ++blk) {
    float v = srcRow[blk * 64 + t];
    if (((RHAD64_SIGNS >> t) & 1ULL) == 0ULL) v = -v;
    sBuf[blk][t] = v;
    __syncthreads();
    #pragma unroll
    for (int step = 1; step < 64; step <<= 1) {
      const float other = sBuf[blk][t ^ step];
      const float cur = sBuf[blk][t];
      __syncthreads();
      sBuf[blk][t] = (t & step) ? (other - cur) : (cur + other);
      __syncthreads();
    }
    const float rot = sBuf[blk][t] * 0.125f;
    sBuf[blk][t] = rot;
    uMax = max(uMax, absBits(rot));
  }
  sMax[t] = uMax;
  __syncthreads();
  #pragma unroll
  for (int step = 32; step > 0; step >>= 1) {
    if (t < step) sMax[t] = max(sMax[t], sMax[t + step]);
    __syncthreads();
  }
  const uint32_t rowUmax = sMax[0];
  const bool nonFin = (rowUmax >= 0x7f800000u);
  const bool valid = (!nonFin && rowUmax > 0x0d800000u);
  const float mx = __uint_as_float(rowUmax);
  const float qs = valid ? __fdiv_rn(127.f, mx) : 0.f;
  const float sc = nonFin ? qnanF() : (valid ? (mx * (1.f / 127.f)) : 0.f);

  if (isW1) {
    const int hc = bidx >> 7;
    const int n128 = bidx & 127;
    int8_t* w1q = reinterpret_cast<int8_t*>(p.packed);
    for (int blk = 0; blk < 6; ++blk) {
      const float rot = sBuf[blk][t];
      const int8_t qv = valid ? (int8_t)max(-127, min(127, __float2int_rn(rot * qs))) : (int8_t)0;
      w1q[(((size_t)hc * 6 + blk) * 128 + n128) * 64 + t] = qv;
    }
    if (t == 0) reinterpret_cast<float*>(p.packed + OFF_SW1)[bidx] = sc;
  } else {
    const int cPerm = bidx - PT_H;
    const int op = cPerm >> 7;
    const int n128 = cPerm & 127;
    int8_t* w2q = reinterpret_cast<int8_t*>(p.packed + OFF_W2Q);
    for (int blk = 0; blk < 12; ++blk) {
      const int srcCol64 = kphysToCol64(t);
      const float rot = sBuf[blk][srcCol64];
      const int8_t qv = valid ? (int8_t)max(-127, min(127, __float2int_rn(rot * qs))) : (int8_t)0;
      w2q[(((size_t)op * 12 + blk) * 128 + n128) * 64 + t] = qv;
    }
    if (t == 0) reinterpret_cast<float*>(p.packed + OFF_SW2)[cPerm] = sc;
  }
}

template <int BM, int WARPS, int STAGES, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB)
pairTransI8K(RunParams p) {
#if defined(__CUDA_ARCH__) && ((LF_RFD4P_I8_TRANS80 && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_RFD4P_TRANS8_SM89 && __CUDA_ARCH__ == 890))
  static_assert(BM == WARPS * 8 && (WARPS == 4 || WARPS == 8) && (STAGES == 2 || STAGES == 3), "bad config");
  constexpr int NTH = WARPS * 32;
  constexpr size_t SH_BYTES = (size_t)BM * PT_H;
  constexpr size_t SW_BYTES = (size_t)STAGES * 8192u;
  constexpr size_t OFF_SW   = SH_BYTES;
  constexpr size_t OFF_SC   = SH_BYTES + SW_BYTES;   // float sScaleH[BM][6] (BK=128)

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = smU32(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * BM;
  if (row0 >= p.rows) return;

  // --------------------------------------------------------------------------
  // Phase 1: Vectorized LN (stats or 2-pass inline) + RHad64(6x64) + per-row s8
  // --------------------------------------------------------------------------
  uint32_t xa[12][4];
  float rScaleX0, rScaleX1;
  float* sScaleX = reinterpret_cast<float*>(smem + OFF_SC);

  {
    const int g8 = lane & 7;
    const int blk4 = lane >> 3;
    const uint32_t s8 = (uint32_t)((RHAD64_SIGNS >> (g8 * 8)) & 0xFFu);
    const bool hasStats = (p.stats != nullptr);
    #pragma unroll 1
    for (int r = warp; r < BM; r += WARPS) {
      const size_t row = row0 + r;
      const bool validRow = (row < p.rows);
      // Prefetch stats in parallel with z loads so stats path has zero extra latency.
      const float2 stPref = (hasStats && validRow) ? __ldg(p.stats + row) : make_float2(0.f, 0.f);
      float v0[8], v1[8];
      float sum = 0.f;
      if (validRow) {
        const half* zr = p.z + row * PT_P;
        {
          const uint4 u = *reinterpret_cast<const uint4*>(zr + blk4 * 64 + g8 * 8);
          const half2* h2 = reinterpret_cast<const half2*>(&u);
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(h2[e]);
            v0[2 * e] = f.x; v0[2 * e + 1] = f.y;
            if (!hasStats) sum += f.x + f.y;
          }
        }
        if (blk4 < 2) {
          const uint4 u = *reinterpret_cast<const uint4*>(zr + (4 + blk4) * 64 + g8 * 8);
          const half2* h2 = reinterpret_cast<const half2*>(&u);
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(h2[e]);
            v1[2 * e] = f.x; v1[2 * e + 1] = f.y;
            if (!hasStats) sum += f.x + f.y;
          }
        } else {
          #pragma unroll
          for (int e = 0; e < 8; ++e) v1[e] = 0.f;
        }
      } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) { v0[e] = 0.f; v1[e] = 0.f; }
      }

      float mean, inv;
      if (hasStats) {
        mean = stPref.x;
        inv = stPref.y;
      } else {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        mean = sum * (1.f / 384.f);
        float var = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v0[e] - mean; var += d * d; }
        if (blk4 < 2) {
          #pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v1[e] - mean; var += d * d; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
        inv = rsqrtf(var * (1.f / 384.f) + 1e-5f);
      }

      auto normAndRhad = [&](float (&v)[8], int blkIdx, bool active) {
        if (active && validRow) {
          const int ch = blkIdx * 64 + g8 * 8;
          const float4 w0 = p.lnW ? __ldg(reinterpret_cast<const float4*>(p.lnW + ch))     : make_float4(1.f, 1.f, 1.f, 1.f);
          const float4 w1 = p.lnW ? __ldg(reinterpret_cast<const float4*>(p.lnW + ch + 4)) : make_float4(1.f, 1.f, 1.f, 1.f);
          const float4 o0 = p.lnB ? __ldg(reinterpret_cast<const float4*>(p.lnB + ch))     : make_float4(0.f, 0.f, 0.f, 0.f);
          const float4 o1 = p.lnB ? __ldg(reinterpret_cast<const float4*>(p.lnB + ch + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
          v[0] = fmaf((v[0] - mean) * inv, w0.x, o0.x);
          v[1] = fmaf((v[1] - mean) * inv, w0.y, o0.y);
          v[2] = fmaf((v[2] - mean) * inv, w0.z, o0.z);
          v[3] = fmaf((v[3] - mean) * inv, w0.w, o0.w);
          v[4] = fmaf((v[4] - mean) * inv, w1.x, o1.x);
          v[5] = fmaf((v[5] - mean) * inv, w1.y, o1.y);
          v[6] = fmaf((v[6] - mean) * inv, w1.z, o1.z);
          v[7] = fmaf((v[7] - mean) * inv, w1.w, o1.w);
          #pragma unroll
          for (int e = 0; e < 8; ++e) if (((s8 >> e) & 1u) == 0u) v[e] = -v[e];
        } else {
          #pragma unroll
          for (int e = 0; e < 8; ++e) v[e] = 0.f;
        }
        wht8_reg(v);
        #pragma unroll
        for (int m = 1; m <= 4; m <<= 1) {
          const bool hi = (g8 & m) != 0;
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e] = hi ? (o - v[e]) : (v[e] + o);
          }
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) v[e] *= 0.125f;
      };
      normAndRhad(v0, blk4, true);
      normAndRhad(v1, 4 + blk4, blk4 < 2);

      uint32_t uMax = 0u;
      if (validRow) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) uMax = max(uMax, absBits(v0[e]));
        if (blk4 < 2) {
          #pragma unroll
          for (int e = 0; e < 8; ++e) uMax = max(uMax, absBits(v1[e]));
        }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, o));
      const bool nonFin = validRow && (uMax >= 0x7f800000u);
      const bool ok = validRow && (!nonFin && uMax > 0x0d800000u);
      const float mx = __uint_as_float(uMax);
      const float qs = ok ? __fdiv_rn(127.f, mx) : 0.f;
      if (lane == 0) sScaleX[r] = nonFin ? qnanF() : (ok ? (mx * (1.f / 127.f)) : 0.f);

      auto storeBlk = [&](const float (&v)[8], int blkIdx) {
        uint2 q2;
        q2.x = ok ? q4s8(v[0], v[1], v[2], v[3], qs) : 0u;
        q2.y = ok ? q4s8(v[4], v[5], v[6], v[7], qs) : 0u;
        const int ks = blkIdx * 2 + (g8 >> 2);
        const int inK = (g8 & 3) * 8;
        const int c16 = inK & 16, sub8 = inK & 8;
        *reinterpret_cast<uint2*>(smem + (size_t)ks * (BM * 32) + sw32b(r, c16) + sub8) = q2;
      };
      storeBlk(v0, blk4);
      if (blk4 < 2) storeBlk(v1, 4 + blk4);
    }
    __syncthreads();

    const int rBase = wm * 16;
    const int r16 = lane & 15, c16 = (lane >> 4) << 4;
    rScaleX0 = sScaleX[rBase + g];
    rScaleX1 = sScaleX[rBase + g + 8];
    const uint32_t aOff = (uint32_t)sw32b(rBase + r16, c16);
    #pragma unroll
    for (int ks = 0; ks < 12; ++ks) {
      ldsm4(xa[ks], smBase + (uint32_t)(ks * (BM * 32)) + aOff);
    }
    __syncthreads();
  }

  // --------------------------------------------------------------------------
  // Phase 2: Up GEMM (BM x 768, 6 chunks of BN_H = 128) + b1 + NaN-safe ReLU
  //          + RHad64(64) + shared BK=128 per-block s8 quant -> sH[12 blk64][BM][64]
  // --------------------------------------------------------------------------
  const int8_t* w1q = reinterpret_cast<const int8_t*>(p.packed);
  const float* sW1  = reinterpret_cast<const float*>(p.packed + OFF_SW1);
  float* sScaleH    = reinterpret_cast<float*>(smem + OFF_SC);

  constexpr int CP_ITERS = 512 / NTH;
  constexpr int CP_RSTEP = 128 / CP_ITERS;
  const int cpRow0 = tid >> 2;
  const int cpC16  = (tid & 3) << 4;
  const uint32_t cpDst0 = (uint32_t)sw64b(cpRow0, cpC16);
  const size_t cpSrc0   = (size_t)cpRow0 * 64 + cpC16;

  auto issue8KB = [&](int slot, const int8_t* srcStage) {
    const uint32_t dst = smBase + (uint32_t)OFF_SW + (uint32_t)(slot * 8192);
    #pragma unroll
    for (int it = 0; it < CP_ITERS; ++it) {
      cp16(dst + cpDst0 + (uint32_t)(it * CP_RSTEP * 64), srcStage + cpSrc0 + (size_t)it * CP_RSTEP * 64);
    }
    cpCommit();
  };

  auto slotOf = [](int idx) {
    if constexpr (STAGES == 2) return idx & 1;
    else return idx % 3;
  };

  #pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) issue8KB(i, w1q + (size_t)i * 8192);
  int w1Issued = STAGES - 1, w1Cur = 0;

  const int bRow0 = (lane & 7) + 8 * (lane >> 4);
  const int bC16  = ((lane >> 3) & 1) << 4;
  const uint32_t ldB0 = (uint32_t)sw64b(wn * 64 + bRow0, bC16);
  const uint32_t ldB1 = ldB0 ^ 32u;

  // Per-row max reduction across the two wn halves of each BK=128 chunk (512 B static SMEM).
  __shared__ uint32_t sMaxPair[BM][2];

  #pragma unroll 1
  for (int hc = 0; hc < 6; ++hc) {
    int acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0;

    #pragma unroll
    for (int blk = 0; blk < 6; ++blk) {
      cpWait<STAGES - 2>();
      __syncthreads();
      const uint32_t stBase = smBase + (uint32_t)OFF_SW + (uint32_t)(slotOf(w1Cur) * 8192);
      const int ks0 = blk * 2, ks1 = blk * 2 + 1;
      uint32_t bf[2][4];
      ldsm4(bf[0], stBase + ldB0);
      ldsm4(bf[1], stBase + ldB0 + 1024u);
      mmaS8(acc[0], xa[ks0], bf[0][0], bf[0][1]); mmaS8(acc[1], xa[ks0], bf[0][2], bf[0][3]);
      ldsm4(bf[0], stBase + ldB0 + 2048u);
      mmaS8(acc[2], xa[ks0], bf[1][0], bf[1][1]); mmaS8(acc[3], xa[ks0], bf[1][2], bf[1][3]);
      ldsm4(bf[1], stBase + ldB0 + 3072u);
      mmaS8(acc[4], xa[ks0], bf[0][0], bf[0][1]); mmaS8(acc[5], xa[ks0], bf[0][2], bf[0][3]);
      ldsm4(bf[0], stBase + ldB1);
      mmaS8(acc[6], xa[ks0], bf[1][0], bf[1][1]); mmaS8(acc[7], xa[ks0], bf[1][2], bf[1][3]);
      ldsm4(bf[1], stBase + ldB1 + 1024u);
      mmaS8(acc[0], xa[ks1], bf[0][0], bf[0][1]); mmaS8(acc[1], xa[ks1], bf[0][2], bf[0][3]);
      ldsm4(bf[0], stBase + ldB1 + 2048u);
      mmaS8(acc[2], xa[ks1], bf[1][0], bf[1][1]); mmaS8(acc[3], xa[ks1], bf[1][2], bf[1][3]);
      ldsm4(bf[1], stBase + ldB1 + 3072u);
      if (w1Issued < 36) {
        issue8KB(slotOf(w1Issued), w1q + (size_t)w1Issued * 8192);
        ++w1Issued;
      } else {
        cpCommit();
      }
      mmaS8(acc[4], xa[ks1], bf[0][0], bf[0][1]); mmaS8(acc[5], xa[ks1], bf[0][2], bf[0][3]);
      mmaS8(acc[6], xa[ks1], bf[1][0], bf[1][1]); mmaS8(acc[7], xa[ks1], bf[1][2], bf[1][3]);
      ++w1Cur;
    }

    // Dequant + b1 + NaN-safe ReLU + warp-local RHad64(64) + shared BK=128 scale -> sH
    const int blk64 = hc * 2 + wn;
    const int colBase = blk64 * 64;
    unsigned char* sHBlk = smem + (size_t)blk64 * (BM * 64);
    const int rBase = wm * 16;
    #pragma unroll
    for (int halfRow = 0; halfRow < 2; ++halfRow) {
      const int rl = rBase + g + halfRow * 8;
      const bool validRow = (row0 + rl < p.rows);
      const float rx = (halfRow == 0) ? rScaleX0 : rScaleX1;
      float v[8][2];
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c = colBase + nt * 8 + tig * 2;
        const float2 ws = __ldg(reinterpret_cast<const float2*>(sW1 + c));
        const float2 bv = p.b1 ? __ldg(reinterpret_cast<const float2*>(p.b1 + c)) : make_float2(0.f, 0.f);
        const float a0 = (float)acc[nt][halfRow * 2 + 0];
        const float a1 = (float)acc[nt][halfRow * 2 + 1];
        v[nt][0] = validRow ? reluNanSafe(fmaf(a0, rx * ws.x, bv.x)) : 0.f;
        v[nt][1] = validRow ? reluNanSafe(fmaf(a1, rx * ws.y, bv.y)) : 0.f;
      }
      rhad64_16x4(v, tig);

      uint32_t uMax = 0u;
      if (validRow) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          uMax = max(uMax, absBits(v[nt][0]));
          uMax = max(uMax, absBits(v[nt][1]));
        }
      }
      uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 1));
      uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 2));
      if (tig == 0) sMaxPair[rl][wn] = uMax;
      __syncthreads();
      const uint32_t uMax128 = max(sMaxPair[rl][0], sMaxPair[rl][1]);
      const bool nonFin = validRow && (uMax128 >= 0x7f800000u);
      const bool ok = validRow && (!nonFin && uMax128 > 0x0d800000u);
      const float mx = __uint_as_float(uMax128);
      const float qs = ok ? __fdiv_rn(127.f, mx) : 0.f;
      if (wn == 0 && tig == 0) sScaleH[rl * 6 + hc] = nonFin ? qnanF() : (ok ? (mx * (1.f / 127.f)) : 0.f);

      uint4 q4;
      if (ok) {
        q4.x = q4s8(v[0][0], v[0][1], v[1][0], v[1][1], qs);
        q4.y = q4s8(v[2][0], v[2][1], v[3][0], v[3][1], qs);
        q4.z = q4s8(v[4][0], v[4][1], v[5][0], v[5][1], qs);
        q4.w = q4s8(v[6][0], v[6][1], v[7][0], v[7][1], qs);
      } else {
        q4 = make_uint4(0u, 0u, 0u, 0u);
      }
      *reinterpret_cast<uint4*>(sHBlk + sw64b(rl, tig * 16)) = q4;
    }
  }
  cpWait<0>();
  __syncthreads();

  // --------------------------------------------------------------------------
  // Phase 3: Down GEMM (BM x 384, 3 passes of BN_OUT=128, 6 BK=128 blocks!)
  // Accumulates 2 blk64 (32 IMMAs) per dequant -> HALF the I2F & FFMA!
  // --------------------------------------------------------------------------
  const int8_t* w2q = reinterpret_cast<const int8_t*>(p.packed + OFF_W2Q);
  const float* sW2  = reinterpret_cast<const float*>(p.packed + OFF_SW2);

  #pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) issue8KB(i, w2q + (size_t)i * 8192);
  int w2Issued = STAGES - 1, w2Cur = 0;

  const int rBase = wm * 16;
  const int r16 = lane & 15, c16 = (lane >> 4) << 4;
  const uint32_t hOff0 = (uint32_t)sw64b(rBase + r16, c16);
  const uint32_t hOff1 = hOff0 ^ 32u;

  #pragma unroll 1
  for (int op = 0; op < 3; ++op) {
    float accOut[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) accOut[nt][0] = accOut[nt][1] = accOut[nt][2] = accOut[nt][3] = 0.f;

    #pragma unroll 1
    for (int hc = 0; hc < 6; ++hc) {
      int accTmp[8][4];
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) accTmp[nt][0] = accTmp[nt][1] = accTmp[nt][2] = accTmp[nt][3] = 0;

      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int blk = hc * 2 + sub;
        const uint32_t sHBlkBase = smBase + (uint32_t)(blk * (BM * 64));
        uint32_t af0[4], af1[4];
        ldsm4(af0, sHBlkBase + hOff0);
        ldsm4(af1, sHBlkBase + hOff1);

        cpWait<STAGES - 2>();
        __syncthreads();
        const uint32_t stBase = smBase + (uint32_t)OFF_SW + (uint32_t)(slotOf(w2Cur) * 8192);
        uint32_t bf[2][4];
        ldsm4(bf[0], stBase + ldB0);
        ldsm4(bf[1], stBase + ldB0 + 1024u);
        mmaS8(accTmp[0], af0, bf[0][0], bf[0][1]); mmaS8(accTmp[1], af0, bf[0][2], bf[0][3]);
        ldsm4(bf[0], stBase + ldB0 + 2048u);
        mmaS8(accTmp[2], af0, bf[1][0], bf[1][1]); mmaS8(accTmp[3], af0, bf[1][2], bf[1][3]);
        ldsm4(bf[1], stBase + ldB0 + 3072u);
        mmaS8(accTmp[4], af0, bf[0][0], bf[0][1]); mmaS8(accTmp[5], af0, bf[0][2], bf[0][3]);
        ldsm4(bf[0], stBase + ldB1);
        mmaS8(accTmp[6], af0, bf[1][0], bf[1][1]); mmaS8(accTmp[7], af0, bf[1][2], bf[1][3]);
        ldsm4(bf[1], stBase + ldB1 + 1024u);
        mmaS8(accTmp[0], af1, bf[0][0], bf[0][1]); mmaS8(accTmp[1], af1, bf[0][2], bf[0][3]);
        ldsm4(bf[0], stBase + ldB1 + 2048u);
        mmaS8(accTmp[2], af1, bf[1][0], bf[1][1]); mmaS8(accTmp[3], af1, bf[1][2], bf[1][3]);
        ldsm4(bf[1], stBase + ldB1 + 3072u);
        if (w2Issued < 36) {
          issue8KB(slotOf(w2Issued), w2q + (size_t)w2Issued * 8192);
          ++w2Issued;
        } else {
          cpCommit();
        }
        mmaS8(accTmp[4], af1, bf[0][0], bf[0][1]); mmaS8(accTmp[5], af1, bf[0][2], bf[0][3]);
        mmaS8(accTmp[6], af1, bf[1][0], bf[1][1]); mmaS8(accTmp[7], af1, bf[1][2], bf[1][3]);
        ++w2Cur;
      }

      const float sh0 = sScaleH[(rBase + g) * 6 + hc];
      const float sh1 = sScaleH[(rBase + g + 8) * 6 + hc];
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        accOut[nt][0] = fmaf((float)accTmp[nt][0], sh0, accOut[nt][0]);
        accOut[nt][1] = fmaf((float)accTmp[nt][1], sh0, accOut[nt][1]);
        accOut[nt][2] = fmaf((float)accTmp[nt][2], sh1, accOut[nt][2]);
        accOut[nt][3] = fmaf((float)accTmp[nt][3], sh1, accOut[nt][3]);
      }
    }

    // Zero-SMEM coalesced 16B uint4 epilogue
    const int cPermBase = op * 128 + wn * 64;
    #pragma unroll
    for (int grp32 = 0; grp32 < 2; ++grp32) {
      const int col = cPermBase + grp32 * 32 + tig * 8;
      float ws[8], bv[8];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int cp = cPermBase + grp32 * 32 + nt * 8 + tig * 2;
        const float2 w2s = __ldg(reinterpret_cast<const float2*>(sW2 + cp));
        ws[2 * nt] = w2s.x; ws[2 * nt + 1] = w2s.y;
      }
      if (p.b2) {
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.b2 + col));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.b2 + col + 4));
        bv[0] = b0.x; bv[1] = b0.y; bv[2] = b0.z; bv[3] = b0.w;
        bv[4] = b1.x; bv[5] = b1.y; bv[6] = b1.z; bv[7] = b1.w;
      } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) bv[e] = 0.f;
      }
      #pragma unroll
      for (int halfRow = 0; halfRow < 2; ++halfRow) {
        const size_t row = row0 + (size_t)(rBase + g + halfRow * 8);
        if (row < p.rows && (!p.pairMask || __ldg(p.pairMask + row) != 0.f)) {
          half* zp = p.z + row * PT_P + col;
          const uint4 zraw = *reinterpret_cast<const uint4*>(zp);
          const half2* zh = reinterpret_cast<const half2*>(&zraw);
          uint4 out4;
          half2* oh = reinterpret_cast<half2*>(&out4);
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const float2 z2 = __half22float2(zh[nt]);
            const float y0 = fmaf(accOut[grp32 * 4 + nt][halfRow * 2 + 0], ws[2 * nt],     bv[2 * nt]);
            const float y1 = fmaf(accOut[grp32 * 4 + nt][halfRow * 2 + 1], ws[2 * nt + 1], bv[2 * nt + 1]);
            oh[nt] = __floats2half2_rn(z2.x + y0, z2.y + y1);
          }
          *reinterpret_cast<uint4*>(zp) = out4;
        }
      }
    }
  }
  cpWait<0>();
#else
  (void)p;
  __trap();
#endif
}

int maxSmemPerSmPt() {
  static thread_local int v = -1;
  if (v < 0) {
    int dev = 0, smem = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess) {
      v = smem;
    } else {
      cudaGetLastError();
      v = 0;
    }
  }
  return v;
}

}  // namespace

bool kernelReady() {
  static thread_local int ready = -1;
  if (ready < 0) {
    cudaFuncAttributes a64{}, a1{};
    if (cudaFuncGetAttributes(&a64, pairTransI8K<64, 8, 3, 2>) != cudaSuccess ||
        cudaFuncGetAttributes(&a1, pairTransI8K<64, 8, 3, 1>) != cudaSuccess) {
      cudaGetLastError();
      ready = 0;
    } else {
      auto attrOk = [](const cudaFuncAttributes& a) {
        const bool verOk = (LF_RFD4P_I8_TRANS80 && a.ptxVersion >= 80 && a.ptxVersion < 89 &&
                            a.binaryVersion >= 80 && a.binaryVersion < 89) ||
                           (LF_RFD4P_TRANS8_SM89 && a.ptxVersion == 89 && a.binaryVersion == 89);
        return verOk && a.maxThreadsPerBlock >= 256 && a.numRegs >= 32 && a.sharedSizeBytes <= 1024u;
      };
      ready = (attrOk(a64) && attrOk(a1)) ? 1 : 0;
    }
  }
  return ready == 1;
}

void packWeights(const PackParams& p, cudaStream_t stream) {
  packPairTransI8K<<<PT_H + PT_P, 64, 0, stream>>>(p);
}

static bool streamCapturingPt(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
    cudaGetLastError();
    return true;
  }
  return st != cudaStreamCaptureStatusNone;
}

bool launch(const RunParams& p, cudaStream_t stream) {
  if (p.rows < PT_MIN_ROWS || !kernelReady()) return false;
  const bool twoCta = maxSmemPerSmPt() >= 152576;
  const unsigned grid = (unsigned)((p.rows + 63u) / 64u);
  if (twoCta) {
    static thread_local int attr64 = 0;
    if (attr64 == 0) {
      if (streamCapturingPt(stream)) return false;
      if (cudaFuncSetAttribute(pairTransI8K<64, 8, 3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)SMEM_BM64) != cudaSuccess) {
        cudaGetLastError();
        attr64 = -1;
      } else {
        attr64 = 1;
      }
    }
    if (attr64 < 0) return false;
    pairTransI8K<64, 8, 3, 2><<<grid, 256, SMEM_BM64, stream>>>(p);
    return true;
  }
  static thread_local int attr64_1 = 0;
  if (attr64_1 == 0) {
    if (streamCapturingPt(stream)) return false;
    if (cudaFuncSetAttribute(pairTransI8K<64, 8, 3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_BM64) != cudaSuccess) {
      cudaGetLastError();
      attr64_1 = -1;
    } else {
      attr64_1 = 1;
    }
  }
  if (attr64_1 < 0) return false;
  pairTransI8K<64, 8, 3, 1><<<grid, 256, SMEM_BM64, stream>>>(p);
  return true;
}

#else

bool kernelReady() { return false; }
void packWeights(const PackParams&, cudaStream_t) {}
bool launch(const RunParams&, cudaStream_t) { return false; }

#endif

}  // namespace trans_i8_80
}  // namespace rfd4p
