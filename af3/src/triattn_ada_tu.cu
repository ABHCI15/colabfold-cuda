// triattn_ada_tu.cu - Ada Lovelace (sm_89) fused wide-pair attention kernels (--approx ONLY, R02-compliant).
// Dedicated translation unit for fast incremental builds and zero register-pressure leakage.
//
// License: Beer-Ware Rev. 42 (adapted from sokrypton/colabfold-cuda; Sergey Ovchinnikov et al.).
// On with --define=LF_TRIATTN_ADA=1
#include "triattn_ada.h"
#if LF_TRIATTN_ADA || LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16
#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace ada {

[[maybe_unused]] constexpr float LOG2E = 1.4426950408889634f;
[[maybe_unused]] constexpr uint32_t ONES_H2 = 0x3C003C00u;

// ---------------------------------------------------------------- PTX helpers
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 800)
#define ADA_CP_DEVICE 1
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4A(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4tA(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d1, d3;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};"
               : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  (void)d1; (void)d3;
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t d;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(x));
  return d;
}
#else
#define ADA_CP_DEVICE 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define ADA_FP8_DEVICE 1
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) {
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h));
  return d;
}
#else
#define ADA_FP8_DEVICE 0
#endif

__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t asU32(__half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ uint32_t pack2f(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ uint32_t pack2bf(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t mulH2(uint32_t u, __half2 s) { return asU32(__hmul2(asH2(u), s)); }
__device__ __forceinline__ bool badH2(uint32_t u) {
  return (u & 0x7C00u) == 0x7C00u || (u & 0x7C000000u) == 0x7C000000u;
}
__device__ __forceinline__ float sigmF(float x) { return 1.f / (1.f + __expf(-x)); }

// Fast 7-instruction HFMA2-pipe minimax exp2 for E4M3 softmax (runs parallel to MUFU.EX2 SFU).
// Clamps x >= -11.0h (2^-11 < 0.5 * E4M3_min_subnormal -> rounds to exact 0x00 in E4M3).
__device__ __forceinline__ uint32_t exp2FmaH2_e4m3(uint32_t xu) {
  const __half2 x = __hmax2(asH2(xu), asH2(0xC980C980u));
  const __half2 t = __hadd2(x, asH2(0x660B660Bu));
  const __half2 f = __hsub2(x, __hsub2(t, asH2(0x660B660Bu)));
  __half2 p = __hfma2(asH2(0x07B007B0u), f, asH2(0x0D8D0D8Du));
  p = __hfma2(p, f, asH2(0x10011001u));
  return asU32(p) + ((asU32(t) & 0x001F001Fu) << 10);
}

#if LF_TRIATTN_ADA
// ---------------------------------------------------------------- Weight packing kernel
// Pack Wqkvg [C, 4*C] Q/K/V quarters (cols 0..3*C-1) -> W8 [3*C, C] E4M3 (K-contiguous)
__global__ void packQkvE4K(const half* __restrict__ Wqkvg, uint8_t* __restrict__ W8,
                           int C, float s0, float s1, float s2) {
  const size_t total = (size_t)3 * C * C;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  const int o = (int)(t / C);
  const int k = (int)(t % C);
  const int q = o / C;
  const float s = (q == 0) ? s0 : (q == 1) ? s1 : s2;
  const float v = __half2float(Wqkvg[(size_t)k * (4 * C) + o]) * s;
  W8[t] = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

// ============================================================================
// KERNEL 2: gridInWide8H16AdaK<C, WARPS, PT> (sm_89, C=256 48KB 2 blk/SM, C=384 96KB 1 blk/SM)
// Exact FP32 Bias (mma16816) + Exact FP16 Gate (mma16816h) + 733 TFLOPS mma8h Q/K/V + inline VT16.
// ============================================================================
template <int C>
__device__ __forceinline__ int swX16(int r, int c8) { return r * C + ((c8 ^ (r & 7)) << 3); }
__device__ __forceinline__ int swW16(int k, int c8) { return k * 16 + ((c8 ^ ((k >> 2) & 1)) << 3); }
template <int C>
__device__ __forceinline__ int swW8(int r, int c16) { return r * C + ((c16 ^ (r & 7)) << 4); }
__device__ __forceinline__ int swY64(int r, int c8) { return r * 64 + ((c8 ^ (r & 7)) << 3); }

template <int C, int WARPS>
constexpr size_t gridInWide8H16Smem() {
  constexpr size_t ST8 = (size_t)64 * C;                     // 16 KB (C=256), 24 KB (C=384)
  constexpr size_t XS = (size_t)WARPS * 16 * C * 2;          // 32 KB (C=256,4w), 72 KB (C=384,6w)
  constexpr size_t YS = (size_t)WARPS * 16 * 64 * 2;         // 8 KB (4w), 12 KB (6w)
  constexpr size_t p1 = ST8 + XS;                            // 48 KB (C=256), 96 KB (C=384)
  constexpr size_t p2 = 2 * ST8 + YS;                        // 40 KB (C=256), 60 KB (C=384)
  return p1 > p2 ? p1 : p2;
}

template <int C, int WARPS, class PT>
__global__ void __launch_bounds__(WARPS * 32, C == 256 ? 2 : 1)
gridInWide8H16AdaK(const float* __restrict__ pair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                   const uint8_t* __restrict__ W8, const half* __restrict__ Wq, float inv0, float inv1, float inv2,
                   const half* __restrict__ Wb, const float* __restrict__ qb,
                   half* __restrict__ qgOut, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
                   half* __restrict__ bias, int n, int heads, int stride,
                   unsigned q0, unsigned rows, bool tr, bool swap, unsigned wlo, unsigned wRows,
                   unsigned* __restrict__ pvOvf) {
#if ADA_FP8_DEVICE
  constexpr int NTH = WARPS * 32, KS16 = C / 16, KS32 = C / 32;
  constexpr size_t ST16 = (size_t)16 * C * 2;  // 8 KB (C=256), 12 KB (C=384)
  constexpr size_t ST8 = (size_t)64 * C;       // 16 KB (C=256), 24 KB (C=384) = 2 * ST16
  extern __shared__ __align__(16) uint8_t smem[];

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned per = ((unsigned)n + 15u) / 16u;
  const unsigned numGridRows = rows / (unsigned)n;
  const unsigned nk = ((unsigned)n + 63u) & ~63u;

  auto tileInfo = [&](unsigned wIdx, unsigned& grOut, unsigned& p0Out, unsigned& lenOut) {
    const unsigned T = blockIdx.x * (unsigned)WARPS + wIdx;
    const unsigned gr = T / per;
    const unsigned p0 = (T - gr * per) * 16u;
    grOut = gr; p0Out = p0;
    lenOut = (gr >= numGridRows) ? 0u : ((p0 + 16u <= (unsigned)n) ? 16u : ((unsigned)n - p0));
  };

  unsigned myGr, myP0, myLen;
  tileInfo((unsigned)warp, myGr, myP0, myLen);
  const unsigned myRow0 = myGr * (unsigned)n + myP0;

  unsigned b0Gr, b0P0, b0Len, bLGr, bLP0, bLLen;
  tileInfo(0u, b0Gr, b0P0, b0Len);
  tileInfo((unsigned)(WARPS - 1), bLGr, bLP0, bLLen);
  const unsigned blkRowStart = b0Gr * (unsigned)n + b0P0;
  const unsigned blkRowEnd = (bLGr < numGridRows) ? (bLGr * (unsigned)n + bLP0 + bLLen) : rows;
  const bool inWin = (blkRowStart < wlo + wRows) && (blkRowEnd > wlo);
  if (!inWin && !bias) return;

  // Stage helper for 16-col FP16 weight chunk (Gate or Bias) into [0, ST16) or [ST16, 2*ST16)
  auto issueGate = [&](int j, int st) {
    half* dst = reinterpret_cast<half*>(smem + (size_t)st * ST16);
    const half* src = Wq + (size_t)3 * C + j * 16;
    constexpr int TOTAL = C * 2;  // C rows x 2 chunks of 8 halves
    for (int u = tid; u < TOTAL; u += NTH) {
      const int k = u >> 1, c8 = u & 1;
      cpAsync16(dst + swW16(k, c8), src + (size_t)k * (4 * C) + c8 * 8, true);
    }
    cpCommit();
  };
  auto issueW8 = [&](int quarter, int j64, int st) {
    uint8_t* dst = smem + (size_t)st * ST8;
    const uint8_t* src = W8 + ((size_t)quarter * C + (size_t)j64 * 64) * C;
    constexpr int TOTAL = 64 * (C / 16);
    for (int u = tid; u < TOTAL; u += NTH) {
      const int nn = u / (C / 16), c16 = u % (C / 16);
      cpAsync16(dst + swW8<C>(nn, c16), src + (size_t)nn * C + c16 * 16, true);
    }
    cpCommit();
  };

  if (inWin) issueGate(0, 0);

  // Prologue: LayerNorm this warp's 16 rows into Xs (FP16) at smem + ST8
  half* Xs = reinterpret_cast<half*>(smem + ST8);
  {
    constexpr int K = C / 32;  // 8 (C=256) or 12 (C=384)
    constexpr int VEC = (K == 8) ? 8 : 4;
    constexpr int KK = K / VEC;
    float sc[K], of[K];
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      const int ch = (lane + 32 * kk) * VEC;
      *reinterpret_cast<float4*>(sc + kk * VEC) = *reinterpret_cast<const float4*>(lnScale + ch);
      *reinterpret_cast<float4*>(of + kk * VEC) = *reinterpret_cast<const float4*>(lnOffset + ch);
      if constexpr (VEC == 8) {
        *reinterpret_cast<float4*>(sc + kk * VEC + 4) = *reinterpret_cast<const float4*>(lnScale + ch + 4);
        *reinterpret_cast<float4*>(of + kk * VEC + 4) = *reinterpret_cast<const float4*>(lnOffset + ch + 4);
      }
    }
#pragma unroll 1
    for (int r = 0; r < 16; ++r) {
      float v[K];
      if ((unsigned)r < myLen) {
        const unsigned Q = q0 + myRow0 + (unsigned)r;
        const size_t pRow = !tr ? (size_t)Q : ((size_t)(Q - (Q / (unsigned)n) * (unsigned)n) * (unsigned)n + (Q / (unsigned)n));
        const PT* xp = reinterpret_cast<const PT*>(pair) + pRow * C;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          const int ch = (lane + 32 * kk) * VEC;
          if constexpr (std::is_same_v<PT, float>) {
            const float4 f0 = *reinterpret_cast<const float4*>(xp + ch);
            v[kk * VEC + 0] = f0.x; v[kk * VEC + 1] = f0.y; v[kk * VEC + 2] = f0.z; v[kk * VEC + 3] = f0.w;
            if constexpr (VEC == 8) {
              const float4 f1 = *reinterpret_cast<const float4*>(xp + ch + 4);
              v[kk * VEC + 4] = f1.x; v[kk * VEC + 5] = f1.y; v[kk * VEC + 6] = f1.z; v[kk * VEC + 7] = f1.w;
            }
          } else {
            if constexpr (VEC == 8) {
              const uint4 raw = *reinterpret_cast<const uint4*>(xp + ch);
              const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
              const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
              const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
              const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
              v[0] = a0.x; v[1] = a0.y; v[2] = a1.x; v[3] = a1.y;
              v[4] = a2.x; v[5] = a2.y; v[6] = a3.x; v[7] = a3.y;
            } else {
              const uint2 raw = *reinterpret_cast<const uint2*>(xp + ch);
              const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
              const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
              v[kk * VEC + 0] = a0.x; v[kk * VEC + 1] = a0.y; v[kk * VEC + 2] = a1.x; v[kk * VEC + 3] = a1.y;
            }
          }
        }
      } else {
#pragma unroll
        for (int k = 0; k < K; ++k) v[k] = 0.f;
      }
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) s += v[k];
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s * (1.f / (float)C);
      float qsum = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { const float d = v[k] - mean; qsum += d * d; }
      for (int o = 16; o; o >>= 1) qsum += __shfl_xor_sync(~0u, qsum, o);
      const float rstd = rsqrtf(qsum * (1.f / (float)C) + 1e-5f);
      const int sr = warp * 16 + r;
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        const int ch = (lane + 32 * kk) * VEC;
        const int c8 = ch >> 3;
        const int rem = ch & 7;
        const uint32_t h0 = pack2f((v[kk * VEC + 0] - mean) * rstd * sc[kk * VEC + 0] + of[kk * VEC + 0],
                                   (v[kk * VEC + 1] - mean) * rstd * sc[kk * VEC + 1] + of[kk * VEC + 1]);
        const uint32_t h1 = pack2f((v[kk * VEC + 2] - mean) * rstd * sc[kk * VEC + 2] + of[kk * VEC + 2],
                                   (v[kk * VEC + 3] - mean) * rstd * sc[kk * VEC + 3] + of[kk * VEC + 3]);
        if constexpr (VEC == 8) {
          const uint32_t h2 = pack2f((v[4] - mean) * rstd * sc[4] + of[4], (v[5] - mean) * rstd * sc[5] + of[5]);
          const uint32_t h3 = pack2f((v[6] - mean) * rstd * sc[6] + of[6], (v[7] - mean) * rstd * sc[7] + of[7]);
          *reinterpret_cast<uint4*>(Xs + swX16<C>(sr, c8)) = make_uint4(h0, h1, h2, h3);
        } else {
          *reinterpret_cast<uint2*>(Xs + swX16<C>(sr, c8) + rem) = make_uint2(h0, h1);
        }
      }
    }
  }
  if (inWin) cpWait<0>();
  __syncthreads();

  const bool warpInWin = (myLen > 0u) && (myRow0 >= wlo) && (myRow0 - wlo < wRows);
  bool ovf = false;

  // Phase 1: Exact FP16 Gate (double-buffered 16-col chunks in [0, 2*ST16), mma16816h)
  if (inWin) {
    constexpr int GCH = C / 16;  // 16 (C=256), 24 (C=384)
    if (1 < GCH) issueGate(1, 1);
    const int xRow = warp * 16 + (lane & 15), xHalf = lane >> 4;
    const int wkRow = ((lane >> 3) & 1) * 8 + (lane & 7), wkCh = lane >> 4;
#pragma unroll 1
    for (int j = 0; j < GCH; ++j) {
      const int st = j & 1;
      if (j > 0) {
        cpWait<0>();
        __syncthreads();
        if (j + 1 < GCH) issueGate(j + 1, st ^ 1);
      }
      const half* wg = reinterpret_cast<const half*>(smem + (size_t)st * ST16);
      uint32_t acc[2][2] = {{0u, 0u}, {0u, 0u}};
      uint32_t xa[4], fb[4];
#pragma unroll
      for (int ks = 0; ks < KS16; ++ks) {
        ldsm4(xa, Xs + swX16<C>(xRow, ks * 2 + xHalf));
        ldsm4t(fb, wg + swW16(ks * 16 + wkRow, wkCh));
        mma16816h(acc[0], xa, fb[0], fb[1]);
        mma16816h(acc[1], xa, fb[2], fb[3]);
      }
      if (warpInWin) {
        const int col = j * 16;
        __half2 qb0 = qb ? __floats2half2_rn(qb[col + tig * 2], qb[col + tig * 2 + 1]) : __float2half2_rn(0.f);
        __half2 qb1 = qb ? __floats2half2_rn(qb[col + 8 + tig * 2], qb[col + 8 + tig * 2 + 1]) : __float2half2_rn(0.f);
        if (qb) {
          acc[0][0] = asU32(__hadd2(asH2(acc[0][0]), qb0));
          acc[0][1] = asU32(__hadd2(asH2(acc[0][1]), qb0));
          acc[1][0] = asU32(__hadd2(asH2(acc[1][0]), qb1));
          acc[1][1] = asU32(__hadd2(asH2(acc[1][1]), qb1));
        }
        if ((unsigned)g < myLen) {
          if (badH2(acc[0][0]) || badH2(acc[1][0])) ovf = true;
          const size_t wr = (size_t)(myRow0 + (unsigned)g - wlo);
          *reinterpret_cast<uint32_t*>(qgOut + wr * (2 * (size_t)C) + C + col + tig * 2) = acc[0][0];
          *reinterpret_cast<uint32_t*>(qgOut + wr * (2 * (size_t)C) + C + col + 8 + tig * 2) = acc[1][0];
        }
        if ((unsigned)(g + 8) < myLen) {
          if (badH2(acc[0][1]) || badH2(acc[1][1])) ovf = true;
          const size_t wr = (size_t)(myRow0 + (unsigned)(g + 8) - wlo);
          *reinterpret_cast<uint32_t*>(qgOut + wr * (2 * (size_t)C) + C + col + tig * 2) = acc[0][1];
          *reinterpret_cast<uint32_t*>(qgOut + wr * (2 * (size_t)C) + C + col + 8 + tig * 2) = acc[1][1];
        }
      }
    }
  }

  // Phase 2: Exact FP32 Bias (mma16816, reading Wb [C, heads] via __ldg - tiny 6-9 KB L1 hit!)
  if (bias) {
    float bacc[2][4] = {};
    const int xRow = warp * 16 + (lane & 15), xHalf = lane >> 4;
    auto bf = [&](int k, int col) -> uint32_t {
      if (col >= heads) return 0u;
      const unsigned short lo = __ldg(reinterpret_cast<const unsigned short*>(Wb + (size_t)k * heads + col));
      const unsigned short hi = __ldg(reinterpret_cast<const unsigned short*>(Wb + (size_t)(k + 1) * heads + col));
      return (uint32_t)lo | ((uint32_t)hi << 16);
    };
#pragma unroll
    for (int ks = 0; ks < KS16; ++ks) {
      uint32_t xa[4];
      ldsm4(xa, Xs + swX16<C>(xRow, ks * 2 + xHalf));
      mma16816(bacc[0], xa, bf(ks * 16 + 2 * tig, g), bf(ks * 16 + 8 + 2 * tig, g));
      if (heads > 8) mma16816(bacc[1], xa, bf(ks * 16 + 2 * tig, 8 + g), bf(ks * 16 + 8 + 2 * tig, 8 + g));
    }
    if (myLen > 0u) {
      const unsigned qa = q0 / (unsigned)n + myGr;
      const size_t hStep = (size_t)n * (size_t)stride;
      if (swap == tr) {
        // Coalesced write via smem[0..ST16) (Gate finished! wait only needed if inWin -> sync below before Phase 3)
        // Write directly to bias (each lane owns 2 heads of 2 rows -> 4 stores; total bias writes are tiny 2 MB!)
#pragma unroll
        for (int half8 = 0; half8 < 2; ++half8) {
          const unsigned r = (unsigned)(g + half8 * 8);
          if (r >= myLen) continue;
          const size_t base = (size_t)qa * (size_t)stride + (myP0 + r);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            if (nt == 1 && heads <= 8) break;
            const int h0 = nt * 8 + tig * 2;
            if (h0 < heads) bias[(size_t)h0 * hStep + base] = __float2half(LOG2E * bacc[nt][half8 * 2]);
            if (h0 + 1 < heads) bias[(size_t)(h0 + 1) * hStep + base] = __float2half(LOG2E * bacc[nt][half8 * 2 + 1]);
          }
        }
      } else {
#pragma unroll
        for (int half8 = 0; half8 < 2; ++half8) {
          const unsigned r = (unsigned)(g + half8 * 8);
          if (r >= myLen) continue;
          const size_t base = (size_t)(myP0 + r) * (size_t)stride + qa;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            if (nt == 1 && heads <= 8) break;
            const int h0 = nt * 8 + tig * 2;
            if (h0 < heads) bias[(size_t)h0 * hStep + base] = __float2half(LOG2E * bacc[nt][half8 * 2]);
            if (h0 + 1 < heads) bias[(size_t)(h0 + 1) * hStep + base] = __float2half(LOG2E * bacc[nt][half8 * 2 + 1]);
          }
        }
      }
    }
  }
  if (!inWin) return;

  // Phase 3: Convert Xs FP16 -> xa8[KS32][4] E4M3 directly in registers (ZERO warp shuffles!)
  uint32_t xa8[KS32][4];
  {
    const int r0 = warp * 16 + g, r1 = r0 + 8;
    const int cSub = (tig >> 1), cRem = (tig & 1) * 4;  // tig 0,1 -> chunk +0 rem 0,4; tig 2,3 -> chunk +1 rem 0,4
    auto load4e = [&](int r, int c8) -> uint32_t {
      const uint2 u = *reinterpret_cast<const uint2*>(Xs + swX16<C>(r, c8) + cRem);
      return e4m3x2(u.x) | (e4m3x2(u.y) << 16);
    };
#pragma unroll
    for (int ks = 0; ks < KS32; ++ks) {
      xa8[ks][0] = load4e(r0, ks * 4 + cSub);
      xa8[ks][1] = load4e(r1, ks * 4 + cSub);
      xa8[ks][2] = load4e(r0, ks * 4 + 2 + cSub);
      xa8[ks][3] = load4e(r1, ks * 4 + 2 + cSub);
    }
  }
  __syncthreads();  // Xs is now dead; [0, 2*ST8) holds double-buffered W8, [2*ST8, +YS) holds Ys!

  // Phase 4: Q, K, V on 733 TFLOPS mma8h (64-col E4M3 chunks)
  constexpr int QCH = C / 64;        // 4 (C=256), 6 (C=384)
  constexpr int TOT_CH = 3 * QCH;    // 12 (C=256), 18 (C=384)
  issueW8(0, 0, 0);
  half* Ys = reinterpret_cast<half*>(smem + 2 * ST8) + warp * 16 * 64;

  const int bNn = (lane & 7) + ((lane >> 4) << 3);  // 0..7 or 8..15
  const int bC16 = (lane >> 3) & 1;                 // 0 or 1 (two 16B halves of 32B K-step)

#pragma unroll 1
  for (int step = 0; step < TOT_CH; ++step) {
    const int st = step & 1;
    const int quarter = step / QCH;     // 0=Q, 1=K, 2=V
    const int j64 = step - quarter * QCH;
    const int col = j64 * 64;
    cpWait<0>();
    __syncthreads();
    if (step + 1 < TOT_CH) {
      const int nq = (step + 1) / QCH, nj = (step + 1) - nq * QCH;
      issueW8(nq, nj, st ^ 1);
    }
    const uint8_t* w = smem + (size_t)st * ST8;
    const __half2 iv = __float2half2_rn(quarter == 0 ? inv0 : (quarter == 1 ? inv1 : inv2));
    uint32_t acc[8][2];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t][0] = acc[t][1] = 0u;

#pragma unroll
    for (int ks = 0; ks < KS32; ++ks) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t fb[4];
        ldsm4(fb, w + swW8<C>(p * 16 + bNn, ks * 2 + bC16));
        mma8h(acc[2 * p], xa8[ks], fb[0], fb[1]);
        mma8h(acc[2 * p + 1], xa8[ks], fb[2], fb[3]);
      }
    }

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      *reinterpret_cast<uint32_t*>(Ys + swY64(g, nt) + tig * 2) = acc[nt][0];
      *reinterpret_cast<uint32_t*>(Ys + swY64(g + 8, nt) + tig * 2) = acc[nt][1];
    }
    __syncwarp();

    if (warpInWin) {
      if (quarter == 2) {
        const unsigned wr0 = myRow0 - wlo, grW = wr0 / (unsigned)n, p0W = wr0 - grW * (unsigned)n;
        uint32_t b[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const uint32_t x = mulH2(*reinterpret_cast<const uint32_t*>(Ys + swY64(i, lane >> 2) + (lane & 3) * 2), iv);
          const bool in = (unsigned)i < myLen;
          if (in && badH2(x)) ovf = true;
          b[i] = in ? e4m3x2(x) : 0u;
        }
        uint32_t w0[4], w1[4];
#pragma unroll
        for (int ww = 0; ww < 4; ++ww) {
          const uint32_t x0 = b[2 * ww], x1 = b[2 * ww + 1], x2 = b[2 * ww + 8], x3 = b[2 * ww + 9];
          w0[ww] = (x0 & 0xFF) | (x1 & 0xFF) << 8 | (x2 & 0xFF) << 16 | (x3 & 0xFF) << 24;
          w1[ww] = (x0 >> 8 & 0xFF) | (x1 >> 8 & 0xFF) << 8 | (x2 >> 8 & 0xFF) << 16 | (x3 >> 8 & 0xFF) << 24;
        }
        uint8_t* cl = vt8 + ((size_t)grW * C + (size_t)(col + lane * 2)) * nk;
        *reinterpret_cast<uint4*>(cl + p0W) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
        *reinterpret_cast<uint4*>(cl + nk + p0W) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
        if (p0W + 16u >= (unsigned)n)
          for (unsigned q = p0W + 16u; q < nk; q += 16u) {
            *reinterpret_cast<uint4*>(cl + q) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(cl + nk + q) = make_uint4(0u, 0u, 0u, 0u);
          }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = i * 4 + (lane >> 3), c8 = lane & 7;
          if ((unsigned)r >= myLen) continue;
          uint4 h = *reinterpret_cast<const uint4*>(Ys + swY64(r, c8));
          h.x = mulH2(h.x, iv); h.y = mulH2(h.y, iv); h.z = mulH2(h.z, iv); h.w = mulH2(h.w, iv);
          if (badH2(h.x) || badH2(h.y) || badH2(h.z) || badH2(h.w)) { ovf = true; continue; }
          const size_t wr = (size_t)(myRow0 + (unsigned)r - wlo);
          if (quarter == 1) {
            *reinterpret_cast<uint2*>(k8 + wr * C + col + c8 * 8) =
                make_uint2(e4m3x2(h.x) | (e4m3x2(h.y) << 16), e4m3x2(h.z) | (e4m3x2(h.w) << 16));
          } else {
            *reinterpret_cast<uint4*>(qgOut + wr * (2 * (size_t)C) + col + c8 * 8) = h;
          }
        }
      }
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#endif
}
#endif

#if LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16
// ============================================================================
// KERNEL 2b: gridInWide16AdaK<C, WARPS, PT, QKV_F32> (142-SM sm_89, C=256 48KB 2 blk/SM, C=384 96KB 1 blk/SM)
// Exact FP32 Bias (mma16816) + Exact FP16 Gate (mma16816h) + Exact FP16-input/FP16-weight Q/K/V
// (QKV_F32=true: exact FP32-accum mma16816; QKV_F32=false: FP16-accum mma16816h) + inline E4M3 K/VT16.
// ============================================================================
template <int C>
__device__ __forceinline__ int swX16_b(int r, int c8) { return r * C + ((c8 ^ (r & 7)) << 3); }
__device__ __forceinline__ int swW16_b(int k, int c8) { return k * 16 + ((c8 ^ ((k >> 2) & 1)) << 3); }
__device__ __forceinline__ int swW32_b(int k, int c8) { return k * 32 + ((c8 ^ ((k >> 1) & 3)) << 3); }
__device__ __forceinline__ int swY32_b(int r, int c8) { return r * 32 + ((c8 ^ ((r >> 1) & 3)) << 3); }

template <int C, int WARPS>
constexpr size_t gridInWide16AdaSmem() {
  constexpr size_t ST32 = (size_t)32 * C * 2;                // 16 KB (C=256), 24 KB (C=384) = 2 * ST16
  constexpr size_t XS = (size_t)WARPS * 16 * C * 2;          // 32 KB (C=256,4w), 72 KB (C=384,6w)
  constexpr size_t YS = (size_t)WARPS * 16 * 32 * 2;         // 4 KB (4w), 6 KB (6w)
  constexpr size_t p1 = ST32 + XS;                           // 48 KB (C=256), 96 KB (C=384)
  constexpr size_t p2 = 2 * ST32 + YS;                       // 36 KB (C=256), 54 KB (C=384)
  return p1 > p2 ? p1 : p2;
}

template <int C, int WARPS, class PT, bool QKV_F32>
__global__ void __launch_bounds__(WARPS * 32, C == 256 ? 2 : 1)
gridInWide16AdaK(const float* __restrict__ pair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                 const half* __restrict__ Wq, const half* __restrict__ Wb, const float* __restrict__ qb,
                 half* __restrict__ qgOut, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
                 half* __restrict__ bias, int n, int heads, int stride,
                 unsigned q0, unsigned rows, bool tr, bool swap, unsigned wlo, unsigned wRows,
                 unsigned* __restrict__ pvOvf) {
#if ADA_FP8_DEVICE
  constexpr int NTH = WARPS * 32, KS16 = C / 16;
  constexpr size_t ST16 = (size_t)16 * C * 2;  // 8 KB (C=256), 12 KB (C=384)
  constexpr size_t ST32 = (size_t)32 * C * 2;  // 16 KB (C=256), 24 KB (C=384) = 2 * ST16
  extern __shared__ __align__(16) uint8_t smem[];

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned per = ((unsigned)n + 15u) / 16u;
  const unsigned numGridRows = rows / (unsigned)n;
  const unsigned nk = ((unsigned)n + 63u) & ~63u;

  auto tileInfo = [&](unsigned wIdx, unsigned& grOut, unsigned& p0Out, unsigned& lenOut) {
    const unsigned T = blockIdx.x * (unsigned)WARPS + wIdx;
    const unsigned gr = T / per;
    const unsigned p0 = (T - gr * per) * 16u;
    grOut = gr; p0Out = p0;
    lenOut = (gr >= numGridRows) ? 0u : ((p0 + 16u <= (unsigned)n) ? 16u : ((unsigned)n - p0));
  };

  unsigned myGr, myP0, myLen;
  tileInfo((unsigned)warp, myGr, myP0, myLen);
  const unsigned myRow0 = myGr * (unsigned)n + myP0;

  unsigned b0Gr, b0P0, b0Len, bLGr, bLP0, bLLen;
  tileInfo(0u, b0Gr, b0P0, b0Len);
  tileInfo((unsigned)(WARPS - 1), bLGr, bLP0, bLLen);
  const unsigned blkRowStart = b0Gr * (unsigned)n + b0P0;
  const unsigned blkRowEnd = (bLGr < numGridRows) ? (bLGr * (unsigned)n + bLP0 + bLLen) : rows;
  const bool inWin = (blkRowStart < wlo + wRows) && (blkRowEnd > wlo);
  if (!inWin && !bias) return;

  auto issueGate = [&](int j, int st) {
    half* dst = reinterpret_cast<half*>(smem + (size_t)st * ST16);
    const half* src = Wq + (size_t)3 * C + j * 16;
    constexpr int TOTAL = C * 2;
    for (int u = tid; u < TOTAL; u += NTH) {
      const int k = u >> 1, c8 = u & 1;
      cpAsync16(dst + swW16_b(k, c8), src + (size_t)k * (4 * C) + c8 * 8, true);
    }
    cpCommit();
  };
  auto issueW16 = [&](int quarter, int j32, int st) {
    half* dst = reinterpret_cast<half*>(smem + (size_t)st * ST32);
    const half* src = Wq + (size_t)quarter * C + (size_t)j32 * 32;
    constexpr int TOTAL = C * 4;
#pragma unroll
    for (int u = tid; u < TOTAL; u += NTH) {
      const int k = u >> 2, c8 = u & 3;
      cpAsync16(dst + swW32_b(k, c8), src + (size_t)k * (4 * C) + c8 * 8, true);
    }
    cpCommit();
  };

  if (inWin) issueGate(0, 0);

  half* Xs = reinterpret_cast<half*>(smem + ST32);
  {
    constexpr int K = C / 32;
    constexpr int VEC = (K == 8) ? 8 : 4;
    constexpr int KK = K / VEC;
    float sc[K], of[K];
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      const int ch = (lane + 32 * kk) * VEC;
      *reinterpret_cast<float4*>(sc + kk * VEC) = *reinterpret_cast<const float4*>(lnScale + ch);
      *reinterpret_cast<float4*>(of + kk * VEC) = *reinterpret_cast<const float4*>(lnOffset + ch);
      if constexpr (VEC == 8) {
        *reinterpret_cast<float4*>(sc + kk * VEC + 4) = *reinterpret_cast<const float4*>(lnScale + ch + 4);
        *reinterpret_cast<float4*>(of + kk * VEC + 4) = *reinterpret_cast<const float4*>(lnOffset + ch + 4);
      }
    }
#pragma unroll 1
    for (int r = 0; r < 16; ++r) {
      float v[K];
      if ((unsigned)r < myLen) {
        const unsigned Q = q0 + myRow0 + (unsigned)r;
        const size_t pRow = !tr ? (size_t)Q : ((size_t)(Q - (Q / (unsigned)n) * (unsigned)n) * (unsigned)n + (Q / (unsigned)n));
        const PT* xp = reinterpret_cast<const PT*>(pair) + pRow * C;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          const int ch = (lane + 32 * kk) * VEC;
          if constexpr (std::is_same_v<PT, float>) {
            const float4 f0 = *reinterpret_cast<const float4*>(xp + ch);
            v[kk * VEC + 0] = f0.x; v[kk * VEC + 1] = f0.y; v[kk * VEC + 2] = f0.z; v[kk * VEC + 3] = f0.w;
            if constexpr (VEC == 8) {
              const float4 f1 = *reinterpret_cast<const float4*>(xp + ch + 4);
              v[kk * VEC + 4] = f1.x; v[kk * VEC + 5] = f1.y; v[kk * VEC + 6] = f1.z; v[kk * VEC + 7] = f1.w;
            }
          } else {
            if constexpr (VEC == 8) {
              const uint4 raw = *reinterpret_cast<const uint4*>(xp + ch);
              const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
              const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
              const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
              const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
              v[0] = a0.x; v[1] = a0.y; v[2] = a1.x; v[3] = a1.y;
              v[4] = a2.x; v[5] = a2.y; v[6] = a3.x; v[7] = a3.y;
            } else {
              const uint2 raw = *reinterpret_cast<const uint2*>(xp + ch);
              const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
              const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
              v[kk * VEC + 0] = a0.x; v[kk * VEC + 1] = a0.y; v[kk * VEC + 2] = a1.x; v[kk * VEC + 3] = a1.y;
            }
          }
        }
      } else {
#pragma unroll
        for (int k = 0; k < K; ++k) v[k] = 0.f;
      }
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) s += v[k];
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s * (1.f / (float)C);
      float qsum = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { const float d = v[k] - mean; qsum += d * d; }
      for (int o = 16; o; o >>= 1) qsum += __shfl_xor_sync(~0u, qsum, o);
      const float rstd = rsqrtf(qsum * (1.f / (float)C) + 1e-5f);
      const int sr = warp * 16 + r;
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        const int ch = (lane + 32 * kk) * VEC;
        const int c8 = ch >> 3;
        const int rem = ch & 7;
        const uint32_t h0 = pack2f((v[kk * VEC + 0] - mean) * rstd * sc[kk * VEC + 0] + of[kk * VEC + 0],
                                   (v[kk * VEC + 1] - mean) * rstd * sc[kk * VEC + 1] + of[kk * VEC + 1]);
        const uint32_t h1 = pack2f((v[kk * VEC + 2] - mean) * rstd * sc[kk * VEC + 2] + of[kk * VEC + 2],
                                   (v[kk * VEC + 3] - mean) * rstd * sc[kk * VEC + 3] + of[kk * VEC + 3]);
        if constexpr (VEC == 8) {
          const uint32_t h2 = pack2f((v[4] - mean) * rstd * sc[4] + of[4], (v[5] - mean) * rstd * sc[5] + of[5]);
          const uint32_t h3 = pack2f((v[6] - mean) * rstd * sc[6] + of[6], (v[7] - mean) * rstd * sc[7] + of[7]);
          *reinterpret_cast<uint4*>(Xs + swX16_b<C>(sr, c8)) = make_uint4(h0, h1, h2, h3);
        } else {
          *reinterpret_cast<uint2*>(Xs + swX16_b<C>(sr, c8) + rem) = make_uint2(h0, h1);
        }
      }
    }
  }
  if (inWin) cpWait<0>();
  __syncthreads();

  const bool warpInWin = (myLen > 0u) && (myRow0 >= wlo) && (myRow0 - wlo < wRows);
  bool ovf = false;

  if (inWin) {
    constexpr int GCH = C / 16;
    if (1 < GCH) issueGate(1, 1);
    const int xRow = warp * 16 + (lane & 15), xHalf = lane >> 4;
    const int wkRow = ((lane >> 3) & 1) * 8 + (lane & 7), wkCh = lane >> 4;
#pragma unroll 1
    for (int j = 0; j < GCH; ++j) {
      const int st = j & 1;
      if (j > 0) {
        cpWait<0>();
        __syncthreads();
        if (j + 1 < GCH) issueGate(j + 1, st ^ 1);
      }
      const half* wg = reinterpret_cast<const half*>(smem + (size_t)st * ST16);
      uint32_t acc[2][2] = {{0u, 0u}, {0u, 0u}};
      uint32_t xa[4], fb[4];
#pragma unroll
      for (int ks = 0; ks < KS16; ++ks) {
        ldsm4(xa, Xs + swX16_b<C>(xRow, ks * 2 + xHalf));
        ldsm4t(fb, wg + swW16_b(ks * 16 + wkRow, wkCh));
        mma16816h(acc[0], xa, fb[0], fb[1]);
        mma16816h(acc[1], xa, fb[2], fb[3]);
      }
      if (warpInWin) {
        const int col = j * 16;
        __half2 qb0 = qb ? __floats2half2_rn(qb[col + tig * 2], qb[col + tig * 2 + 1]) : __float2half2_rn(0.f);
        __half2 qb1 = qb ? __floats2half2_rn(qb[col + 8 + tig * 2], qb[col + 8 + tig * 2 + 1]) : __float2half2_rn(0.f);
        if (qb) {
          acc[0][0] = asU32(__hadd2(asH2(acc[0][0]), qb0));
          acc[0][1] = asU32(__hadd2(asH2(acc[0][1]), qb0));
          acc[1][0] = asU32(__hadd2(asH2(acc[1][0]), qb1));
          acc[1][1] = asU32(__hadd2(asH2(acc[1][1]), qb1));
        }
        if ((unsigned)g < myLen) {
          if (badH2(acc[0][0]) || badH2(acc[1][0])) ovf = true;
          const size_t wr = (size_t)(myRow0 + (unsigned)g - wlo);
          *reinterpret_cast<uint32_t*>(qgOut + wr * (2 * (size_t)C) + C + col + tig * 2) = acc[0][0];
          *reinterpret_cast<uint32_t*>(qgOut + wr * (2 * (size_t)C) + C + col + 8 + tig * 2) = acc[1][0];
        }
        if ((unsigned)(g + 8) < myLen) {
          if (badH2(acc[0][1]) || badH2(acc[1][1])) ovf = true;
          const size_t wr = (size_t)(myRow0 + (unsigned)(g + 8) - wlo);
          *reinterpret_cast<uint32_t*>(qgOut + wr * (2 * (size_t)C) + C + col + tig * 2) = acc[0][1];
          *reinterpret_cast<uint32_t*>(qgOut + wr * (2 * (size_t)C) + C + col + 8 + tig * 2) = acc[1][1];
        }
      }
    }
  }

  if (bias) {
    float bacc[2][4] = {};
    const int xRow = warp * 16 + (lane & 15), xHalf = lane >> 4;
    auto bf = [&](int k, int col) -> uint32_t {
      if (col >= heads) return 0u;
      const unsigned short lo = __ldg(reinterpret_cast<const unsigned short*>(Wb + (size_t)k * heads + col));
      const unsigned short hi = __ldg(reinterpret_cast<const unsigned short*>(Wb + (size_t)(k + 1) * heads + col));
      return (uint32_t)lo | ((uint32_t)hi << 16);
    };
#pragma unroll
    for (int ks = 0; ks < KS16; ++ks) {
      uint32_t xa[4];
      ldsm4(xa, Xs + swX16_b<C>(xRow, ks * 2 + xHalf));
      mma16816(bacc[0], xa, bf(ks * 16 + 2 * tig, g), bf(ks * 16 + 8 + 2 * tig, g));
      if (heads > 8) mma16816(bacc[1], xa, bf(ks * 16 + 2 * tig, 8 + g), bf(ks * 16 + 8 + 2 * tig, 8 + g));
    }
    if (myLen > 0u) {
      const unsigned qa = q0 / (unsigned)n + myGr;
      const size_t hStep = (size_t)n * (size_t)stride;
      if (swap == tr) {
#pragma unroll
        for (int half8 = 0; half8 < 2; ++half8) {
          const unsigned r = (unsigned)(g + half8 * 8);
          if (r >= myLen) continue;
          const size_t base = (size_t)qa * (size_t)stride + (myP0 + r);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            if (nt == 1 && heads <= 8) break;
            const int h0 = nt * 8 + tig * 2;
            if (h0 < heads) bias[(size_t)h0 * hStep + base] = __float2half(LOG2E * bacc[nt][half8 * 2]);
            if (h0 + 1 < heads) bias[(size_t)(h0 + 1) * hStep + base] = __float2half(LOG2E * bacc[nt][half8 * 2 + 1]);
          }
        }
      } else {
#pragma unroll
        for (int half8 = 0; half8 < 2; ++half8) {
          const unsigned r = (unsigned)(g + half8 * 8);
          if (r >= myLen) continue;
          const size_t base = (size_t)(myP0 + r) * (size_t)stride + qa;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            if (nt == 1 && heads <= 8) break;
            const int h0 = nt * 8 + tig * 2;
            if (h0 < heads) bias[(size_t)h0 * hStep + base] = __float2half(LOG2E * bacc[nt][half8 * 2]);
            if (h0 + 1 < heads) bias[(size_t)(h0 + 1) * hStep + base] = __float2half(LOG2E * bacc[nt][half8 * 2 + 1]);
          }
        }
      }
    }
  }
  if (!inWin) return;

  // Phase 3: Load Xs FP16 -> xa16[KS16][4] directly into registers (ZERO activation quantization!)
  uint32_t xa16[KS16][4];
  {
    const int xRow = warp * 16 + (lane & 15), xHalf = lane >> 4;
#pragma unroll
    for (int ks = 0; ks < KS16; ++ks) {
      ldsm4(xa16[ks], Xs + swX16_b<C>(xRow, ks * 2 + xHalf));
    }
  }
  __syncthreads();

  // Phase 4: Exact FP16-input/weight Q, K, V in 32-col chunks + inline E4M3 K and VT16 V transpose
  constexpr int QCH = C / 32;
  constexpr int TOT_CH = 3 * QCH;
  issueW16(0, 0, 0);
  half* Ys = reinterpret_cast<half*>(smem + 2 * ST32) + warp * 16 * 32;
  const int wkRow = ((lane >> 3) & 1) * 8 + (lane & 7), wkCh = lane >> 4;

#pragma unroll 1
  for (int step = 0; step < TOT_CH; ++step) {
    const int st = step & 1;
    const int quarter = step / QCH;
    const int j32 = step - quarter * QCH;
    const int col = j32 * 32;
    cpWait<0>();
    __syncthreads();
    if (step + 1 < TOT_CH) {
      const int nq = (step + 1) / QCH, nj = (step + 1) - nq * QCH;
      issueW16(nq, nj, st ^ 1);
    }
    const half* w = reinterpret_cast<const half*>(smem + (size_t)st * ST32);
    if constexpr (QKV_F32) {
      float acc[4][4] = {};
#pragma unroll
      for (int ks = 0; ks < KS16; ++ks) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          uint32_t fb[4];
          ldsm4t(fb, w + swW32_b(ks * 16 + wkRow, p * 2 + wkCh));
          mma16816(acc[2 * p], xa16[ks], fb[0], fb[1]);
          mma16816(acc[2 * p + 1], xa16[ks], fb[2], fb[3]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        *reinterpret_cast<uint32_t*>(Ys + swY32_b(g, nt) + tig * 2) = pack2f(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<uint32_t*>(Ys + swY32_b(g + 8, nt) + tig * 2) = pack2f(acc[nt][2], acc[nt][3]);
      }
    } else {
      uint32_t acc[4][2] = {};
#pragma unroll
      for (int ks = 0; ks < KS16; ++ks) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          uint32_t fb[4];
          ldsm4t(fb, w + swW32_b(ks * 16 + wkRow, p * 2 + wkCh));
          mma16816h(acc[2 * p], xa16[ks], fb[0], fb[1]);
          mma16816h(acc[2 * p + 1], xa16[ks], fb[2], fb[3]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        *reinterpret_cast<uint32_t*>(Ys + swY32_b(g, nt) + tig * 2) = acc[nt][0];
        *reinterpret_cast<uint32_t*>(Ys + swY32_b(g + 8, nt) + tig * 2) = acc[nt][1];
      }
    }
    __syncwarp();

    if (warpInWin) {
      if (quarter == 2) {
        const unsigned wr0 = myRow0 - wlo, grW = wr0 / (unsigned)n, p0W = wr0 - grW * (unsigned)n;
        const int pairIdx = lane & 15, hi = lane >> 4;
        const int c8 = pairIdx >> 2, sub = pairIdx & 3;
        uint32_t b[8];
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          const int r0 = hi ? (8 + i + 1) : i;
          const int r1 = hi ? (8 + i) : (i + 1);
          const uint32_t x0 = *reinterpret_cast<const uint32_t*>(Ys + swY32_b(r0, c8) + sub * 2);
          const uint32_t x1 = *reinterpret_cast<const uint32_t*>(Ys + swY32_b(r1, c8) + sub * 2);
          const bool in0 = (unsigned)r0 < myLen, in1 = (unsigned)r1 < myLen;
          if ((in0 && badH2(x0)) || (in1 && badH2(x1))) ovf = true;
          const uint32_t e0 = in0 ? e4m3x2(x0) : 0u, e1 = in1 ? e4m3x2(x1) : 0u;
          b[i] = hi ? e1 : e0;
          b[i + 1] = hi ? e0 : e1;
        }
        const uint32_t a_lo = (b[0] & 0xFFu) | ((b[1] & 0xFFu) << 8) | ((b[2] & 0xFFu) << 16) | ((b[3] & 0xFFu) << 24);
        const uint32_t a_hi = (b[4] & 0xFFu) | ((b[5] & 0xFFu) << 8) | ((b[6] & 0xFFu) << 16) | ((b[7] & 0xFFu) << 24);
        const uint32_t b_lo = ((b[0] >> 8) & 0xFFu) | (((b[1] >> 8) & 0xFFu) << 8) | (((b[2] >> 8) & 0xFFu) << 16) | (((b[3] >> 8) & 0xFFu) << 24);
        const uint32_t b_hi = ((b[4] >> 8) & 0xFFu) | (((b[5] >> 8) & 0xFFu) << 8) | (((b[6] >> 8) & 0xFFu) << 16) | (((b[7] >> 8) & 0xFFu) << 24);
        const uint32_t s_lo = __shfl_xor_sync(0xFFFFFFFFu, hi ? a_lo : b_lo, 16);
        const uint32_t s_hi = __shfl_xor_sync(0xFFFFFFFFu, hi ? a_hi : b_hi, 16);
        const uint32_t r07_03 = hi ? s_lo : a_lo, r07_47 = hi ? s_hi : a_hi;
        const uint32_t r8f_03 = hi ? b_lo : s_lo, r8f_47 = hi ? b_hi : s_hi;
        const uint32_t w0 = (r07_03 & 0xFFFFu) | ((r8f_03 & 0xFFFFu) << 16);
        const uint32_t w1 = (r07_03 >> 16) | (r8f_03 & 0xFFFF0000u);
        const uint32_t w2 = (r07_47 & 0xFFFFu) | ((r8f_47 & 0xFFFFu) << 16);
        const uint32_t w3 = (r07_47 >> 16) | (r8f_47 & 0xFFFF0000u);
        uint8_t* cl = vt8 + ((size_t)grW * C + (size_t)(col + pairIdx * 2 + hi)) * nk;
        *reinterpret_cast<uint4*>(cl + p0W) = make_uint4(w0, w1, w2, w3);
        if (p0W + 16u >= (unsigned)n)
          for (unsigned q = p0W + 16u; q < nk; q += 16u)
            *reinterpret_cast<uint4*>(cl + q) = make_uint4(0u, 0u, 0u, 0u);
      } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = i * 8 + (lane >> 2), c8 = lane & 3;
          if ((unsigned)r >= myLen) continue;
          const uint4 h = *reinterpret_cast<const uint4*>(Ys + swY32_b(r, c8));
          if (badH2(h.x) || badH2(h.y) || badH2(h.z) || badH2(h.w)) { ovf = true; continue; }
          const size_t wr = (size_t)(myRow0 + (unsigned)r - wlo);
          if (quarter == 1) {
            *reinterpret_cast<uint2*>(k8 + wr * C + col + c8 * 8) =
                make_uint2(e4m3x2(h.x) | (e4m3x2(h.y) << 16), e4m3x2(h.z) | (e4m3x2(h.w) << 16));
          } else {
            *reinterpret_cast<uint4*>(qgOut + wr * (2 * (size_t)C) + col + c8 * 8) = h;
          }
        }
      }
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#endif
}
#endif

// ============================================================================
// KERNEL 3: flash8hAdaV2K<RR, FMA_EXP, OT, TR_OUT, Q_COMPACT> (sm_89, D=32)
// Zero-spill RR=3 (40 KB) & RR=4 (48 KB), packed running ptrs, ldsm4 swizzled Bs,
// every-4-tile overflow guard, optional 75% FMA / 25% SFU hybrid exp2.
// ============================================================================
template <int RR, bool FMA_EXP, class OT, bool TR_OUT, bool Q_COMPACT>
__global__ void __launch_bounds__(2 * RR * 32, 2)
flash8hAdaV2K(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
              const half* __restrict__ bias, int biasStride, OT* __restrict__ out,
              int n, int NK, int heads, size_t rows, float scale, const float* __restrict__ qBias,
              int sw, unsigned* __restrict__ pvOvf) {
#if ADA_FP8_DEVICE
  constexpr int MT = 2, BK = 64, D = 32, BQ = 64, NTR = 64, NT = 2 * RR * 32;
  constexpr int Q_MULT = Q_COMPACT ? 2 : 4;
  constexpr int G_QUART = Q_COMPACT ? 1 : 3;
  constexpr int SB = BQ * BK * 2 + RR * (BK * 32 + 32 * BK);
  extern __shared__ __align__(16) uint8_t f8Sm[];

  const int tid = (int)threadIdx.x, lane = tid & 31, rg = tid / NTR, tr = tid % NTR;
  const int wq = tr >> 5, g = lane >> 2, t = lane & 3, mi = lane >> 3, l7 = lane & 7;
  const size_t perHead = (rows + RR - 1) / RR;

  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
    const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * sw + within % gsz;
    qt = within / gsz;
  }
  const int h = (int)(b / (unsigned)perHead), q0 = (int)qt * BQ;
  const size_t row0 = (size_t)(b % (unsigned)perHead) * RR;
  const int W = heads * D;
  const bool warpLive = q0 + wq * 32 < n;

  auto mulU = [&](uint32_t a, uint32_t b2) -> uint32_t { return asU32(__hmul2(asH2(a), asH2(b2))); };
  auto maxU = [&](uint32_t a, uint32_t b2) -> uint32_t { return asU32(__hmax2(asH2(a), asH2(b2))); };
  auto kOff = [](int key, int half16) { return key * 32 + ((half16 ^ ((key >> 2) & 1)) << 4); };
  auto vOff = [](int dim, int q16) { return dim * BK + ((q16 ^ ((dim >> 1) & 3)) << 4); };
  auto bOff = [](int r, int c8) { return r * BK * 2 + ((c8 ^ (r & 7)) << 4); };

  // Block-uniform base pointers (allocated to UR uniform regs -> frees 6 vector regs -> 0 spills on RR=4!)
  const uint8_t* K8H = K8 + h * 32;
  const uint8_t* Vt8H = Vt8 + (size_t)(h * 32) * NK;
  const half* biasH = bias + (size_t)h * n * biasStride;

  auto issue = [&](int j0, uint8_t* S) {
    uint8_t* Ks = S + BQ * BK * 2 + rg * (BK * 32 + 32 * BK);
    uint8_t* Vs = Ks + BK * 32;
    const size_t rx = (row0 + rg < rows) ? (row0 + rg) : (rows - 1);
    const int kJj0 = tr >> 1, kC = tr & 1;
    const int vDm0 = tr >> 2, vC = tr & 3;
    const bool ok0 = j0 + kJj0 < n, ok1 = j0 + kJj0 + 32 < n, okv = j0 + vC * 16 < NK;
    cpAsync16(Ks + kOff(kJj0, kC), ok0 ? (K8H + (rx * n + j0 + kJj0) * (size_t)W + kC * 16) : K8H, ok0);
    cpAsync16(Ks + kOff(kJj0 + 32, kC), ok1 ? (K8H + (rx * n + j0 + kJj0 + 32) * (size_t)W + kC * 16) : K8H, ok1);
    cpAsync16(Vs + vOff(vDm0, vC), okv ? (Vt8H + (rx * W + vDm0) * (size_t)NK + j0 + vC * 16) : Vt8H, okv);
    cpAsync16(Vs + vOff(vDm0 + 16, vC), okv ? (Vt8H + (rx * W + vDm0 + 16) * (size_t)NK + j0 + vC * 16) : Vt8H, okv);
#pragma unroll 1
    for (int u = tid; u < BQ * 8; u += NT) {
      const int qi = u >> 3, c8 = u & 7, qr = q0 + qi;
      const bool ok = (qr < n) && (j0 + c8 * 8 < n);
      cpAsync16(S + bOff(qi, c8), ok ? (biasH + (size_t)qr * biasStride + j0 + c8 * 8) : biasH, ok);
    }
    cpCommit();
  };
  issue(0, f8Sm);

  uint32_t qa[MT][4], o[MT][4][2], lh[MT][2];
  __half2 mx[MT];
  {
    const size_t row = (row0 + rg < rows) ? (row0 + rg) : (rows - 1);
    const float qs = scale * LOG2E;
    auto q4 = [&](int qi, int e) -> uint32_t {
      if (qi >= n) return 0u;
      const half* p = qkvg + ((row * n + qi) * (size_t)(Q_MULT * W)) + h * 32 + e;
      float2 a = __half22float2(*reinterpret_cast<const half2*>(p));
      float2 c = __half22float2(*reinterpret_cast<const half2*>(p + 2));
      if (qBias) {
        a.x += qBias[h * 32 + e];     a.y += qBias[h * 32 + e + 1];
        c.x += qBias[h * 32 + e + 2]; c.y += qBias[h * 32 + e + 3];
      }
      return e4m3x2(pack2f(a.x * qs, a.y * qs)) | (e4m3x2(pack2f(c.x * qs, c.y * qs)) << 16);
    };
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      int qb = q0 + (wq * MT + m) * 16 + g;
      qa[m][0] = q4(qb, 4 * t);      qa[m][1] = q4(qb + 8, 4 * t);
      qa[m][2] = q4(qb, 16 + 4 * t); qa[m][3] = q4(qb + 8, 16 + 4 * t);
      lh[m][0] = lh[m][1] = 0u;
      mx[m] = asH2(0xF800F800u);
#pragma unroll
      for (int d = 0; d < 4; ++d) o[m][d][0] = o[m][d][1] = 0u;
    }
  }

  for (int jb = 0, j0 = 0; j0 < n; ++jb, j0 += BK) {
    uint8_t* S = f8Sm + (jb & 1) * SB;
    cpWait<0>(); __syncthreads();
    if (j0 + BK < n) issue(j0 + BK, f8Sm + ((jb + 1) & 1) * SB);
    if (!warpLive) continue;

    const int bRowOff = ((lane & 7) + ((lane >> 3) & 1) * 8) * (BK * 2);
    const int kLane = (((mi >> 1) * 8 + l7) << 5) + (((mi & 1) ^ (l7 >> 2)) << 4);
    const uint8_t* Ks = S + BQ * BK * 2 + rg * (BK * 32 + 32 * BK) + kLane;
    const uint8_t* Vs = S + BQ * BK * 2 + rg * (BK * 32 + 32 * BK) + BK * 32;

    uint32_t s[MT][8][2];
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t kb[4];
      ldsm4(kb, Ks + np * 512);
      const int bSw = (((np * 2 + (lane >> 4)) ^ (lane & 7)) << 4);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint32_t r4[4];
        ldsm4(r4, S + (wq * MT + m) * 16 * BK * 2 + bRowOff + bSw);
        s[m][np * 2][0] = r4[0];     s[m][np * 2][1] = r4[1];
        s[m][np * 2 + 1][0] = r4[2]; s[m][np * 2 + 1][1] = r4[3];
        mma8h(s[m][np * 2], qa[m], kb[0], kb[1]);
        mma8h(s[m][np * 2 + 1], qa[m], kb[2], kb[3]);
      }
    }
    if (j0 + BK > n) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        int kk = j0 + nt * 8 + 2 * t;
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            if (kk >= n) s[m][nt][r] = 0xFC00FC00u;
            else if (kk + 1 >= n) s[m][nt][r] = (s[m][nt][r] & 0xFFFFu) | 0xFC000000u;
          }
      }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
      uint32_t a = s[m][0][0], b2 = s[m][0][1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { a = maxU(a, s[m][nt][0]); b2 = maxU(b2, s[m][nt][1]); }
      uint32_t bm = maxU(__byte_perm(a, b2, 0x5410u), __byte_perm(a, b2, 0x7632u));
      const bool need = (jb == 0) || (asU32(__hgt2(asH2(bm), __hadd2(mx[m], asH2(0x38003800u)))) != 0u);
      if (__any_sync(0xFFFFFFFFu, need)) {
        bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
        bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
        const __half2 nm = __hmax2(mx[m], asH2(bm));
        const uint32_t sc = (jb == 0) ? 0u : ex2h2(asU32(__hsub2(mx[m], nm)));
        mx[m] = nm;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
          lh[m][r] = mulU(lh[m][r], sr);
#pragma unroll
          for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
        }
      }
    }

    auto exp2E4_sfu = [&](uint32_t s0, uint32_t s1, uint32_t hnp) -> uint32_t {
      return e4m3x2(ex2h2(asU32(__hsub2(asH2(s0), asH2(hnp))))) |
             (e4m3x2(ex2h2(asU32(__hsub2(asH2(s1), asH2(hnp))))) << 16);
    };
    auto exp2E4_fma = [&](uint32_t s0, uint32_t s1, uint32_t hnp) -> uint32_t {
      return e4m3x2(exp2FmaH2_e4m3(asU32(__hsub2(asH2(s0), asH2(hnp))))) |
             (e4m3x2(exp2FmaH2_e4m3(asU32(__hsub2(asH2(s1), asH2(hnp))))) << 16);
    };

#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint32_t bq = asU32(__hsub2(mx[m], asH2(0x44004400u)));
        const uint32_t hn0 = __byte_perm(bq, bq, 0x1010u), hn1 = __byte_perm(bq, bq, 0x3232u);
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          const uint32_t s0 = s[m][kt * 4 + (x & 2)][x & 1];
          const uint32_t s1 = s[m][kt * 4 + (x & 2) + 1][x & 1];
          const uint32_t hp = (x & 1) ? hn1 : hn0;
          if constexpr (FMA_EXP) pa[m][x] = (x != 0) ? exp2E4_fma(s0, s1, hp) : exp2E4_sfu(s0, s1, hp);
          else pa[m][x] = exp2E4_sfu(s0, s1, hp);
        }
        mma8h(lh[m], pa[m], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        const int r = et * 8 + (mi >> 1) * 8 + l7, c = kt * 2 + (mi & 1);
        uint32_t vb[4];
        ldsm4(vb, Vs + r * BK + ((c ^ ((r >> 1) & 3)) << 4));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma8h(o[m][et], pa[m], vb[0], vb[1]);
          mma8h(o[m][et + 1], pa[m], vb[2], vb[3]);
        }
      }
    }

    // Active overflow guard every 4 tiles (75% lower overhead, mathematically safe + epilogue sentinel)
    if (((jb & 3) == 3) && j0 + BK < n) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint32_t om0 = o[m][0][0] & 0x7FFF7FFFu, om1 = o[m][0][1] & 0x7FFF7FFFu;
#pragma unroll
        for (int d = 1; d < 4; ++d) {
          om0 = maxU(om0, o[m][d][0] & 0x7FFF7FFFu);
          om1 = maxU(om1, o[m][d][1] & 0x7FFF7FFFu);
        }
        const uint32_t om = maxU(__byte_perm(om0, om1, 0x5410u), __byte_perm(om0, om1, 0x7632u));
        const uint32_t kf = asU32(__hmax2(__hgt2(asH2(__byte_perm(lh[m][0], lh[m][1], 0x5410u)), asH2(0x64006400u)),
                                          __hgt2(asH2(om), asH2(0x70007000u))));
        if (__any_sync(0xFFFFFFFFu, kf != 0u)) {
          uint32_t kr = maxU(kf, __shfl_xor_sync(0xFFFFFFFFu, kf, 1));
          kr = maxU(kr, __shfl_xor_sync(0xFFFFFFFFu, kr, 2));
          mx[m] = __hfma2(asH2(kr), asH2(0x40004000u), mx[m]);
          const uint32_t sc = asU32(__hfma2(asH2(kr), asH2(0xBA00BA00u), asH2(0x3C003C00u)));
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
            lh[m][r] = mulU(lh[m][r], sr);
#pragma unroll
            for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
          }
        }
      }
    }
  }
  __syncthreads();
  const size_t row = row0 + rg;
  if (row >= rows || !warpLive) return;

  uint8_t* Os = f8Sm + (size_t)(tid >> 5) * (MT * 16 * 64);
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t lu = lh[m][r];
      const float inv = ((lu & 0x7C00u) == 0x7C00u) ? __int_as_float(0x7FC00000) : (1.f / __low2float(asH2(lu)));
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float2 ov = __half22float2(asH2(o[m][d][r]));
        *reinterpret_cast<uint32_t*>(Os + (m * 16 + g + r * 8) * 64 + d * 16 + t * 4) = pack2f(ov.x * inv, ov.y * inv);
      }
    }
  __syncwarp();

  auto gatePack = [&](uint32_t v, uint32_t gt) -> uint32_t {
    const float2 a = __half22float2(asH2(v)), f = __half22float2(asH2(gt));
    const float y0 = a.x * sigmF(f.x), y1 = a.y * sigmF(f.y);
    if constexpr (std::is_same_v<OT, half>) return pack2f(y0, y1);
    else return pack2bf(y0, y1);
  };

  uint32_t bad = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = lane + 32 * i, rw = idx >> 2, c = idx & 3, q = q0 + wq * 32 + rw;
    if (q < n) {
      uint4 v = *reinterpret_cast<const uint4*>(Os + rw * 64 + c * 16);
      bad |= badH2(v.x) | badH2(v.y) | badH2(v.z) | badH2(v.w);
      const uint4 gt = *reinterpret_cast<const uint4*>(
          qkvg + ((row * n + q) * (size_t)(Q_MULT * W)) + (size_t)G_QUART * W + h * 32 + c * 8);
      v.x = gatePack(v.x, gt.x); v.y = gatePack(v.y, gt.y);
      v.z = gatePack(v.z, gt.z); v.w = gatePack(v.w, gt.w);
      const size_t outIdx = TR_OUT ? ((size_t)q * rows + row) : (row * (size_t)n + (size_t)q);
      *reinterpret_cast<uint4*>(out + outIdx * (size_t)W + h * 32 + c * 8) = v;
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#endif
}


// ---------------------------------------------------------------- Host launchers
// Outside the switches: launchFlash8hAdaV2 below has none.
template <class K>
static inline void setSmemForDevice(K kernel, int& cachedDev, size_t bytes, const char* name) {
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: cudaGetDevice failed: %s\n", name, cudaGetErrorString(e));
    std::exit(1);
  }
  if (cachedDev != dev) {
    e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) {
      std::fprintf(stderr, "%s: cudaFuncSetAttribute(%zu) failed: %s\n", name, bytes, cudaGetErrorString(e));
      std::exit(1);
    }
    cachedDev = dev;
  }
}

#if LF_TRIATTN_ADA
void launchPackQkvE4(int C, const half* Wqkvg, uint8_t* W8,
                     float inv0, float inv1, float inv2, cudaStream_t stream) {
  const size_t total = (size_t)3 * C * C;
  packQkvE4K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(
      Wqkvg, W8, C, 1.f / inv0, 1.f / inv1, 1.f / inv2);
}

void launchGridInWide8H16(int C,
                          const float* pair, const float* lnScale, const float* lnOffset,
                          const uint8_t* W8, const half* Wq, float inv0, float inv1, float inv2,
                          const half* Wb, const float* qb,
                          half* qgOut, uint8_t* k8, uint8_t* vt8, half* bias,
                          int n, int heads, int stride,
                          unsigned q0, unsigned rows, bool tr, bool swap,
                          unsigned wlo, unsigned wRows, unsigned* pvOvf, cudaStream_t stream) {
  const unsigned per = ((unsigned)n + 15u) / 16u;
  const unsigned totalTiles = (rows / (unsigned)n) * per;
  auto go = [&](auto cTag, auto wTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int WW = decltype(wTag)::value;
    constexpr size_t sm = gridInWide8H16Smem<CC, WW>();
    static thread_local int attrDev = -1;
    setSmemForDevice(gridInWide8H16AdaK<CC, WW, __nv_bfloat16>, attrDev, sm, "gridInWide8H16AdaK");
    const unsigned grid = (totalTiles + (unsigned)WW - 1u) / (unsigned)WW;
    gridInWide8H16AdaK<CC, WW, __nv_bfloat16><<<grid, WW * 32, sm, stream>>>(
        pair, lnScale, lnOffset, W8, Wq, inv0, inv1, inv2, Wb, qb,
        qgOut, k8, vt8, bias, n, heads, stride, q0, rows, tr, swap, wlo, wRows, pvOvf);
  };
  if (C == 256)      go(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{});
  else if (C == 384) go(std::integral_constant<int, 384>{}, std::integral_constant<int, 6>{});
}
#endif

#if LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16
void launchGridInWide16Ada(bool qkvF32, int C,
                           const float* pair, const float* lnScale, const float* lnOffset,
                           const half* Wq, const half* Wb, const float* qb,
                           half* qgOut, uint8_t* k8, uint8_t* vt8, half* bias,
                           int n, int heads, int stride,
                           unsigned q0, unsigned rows, bool tr, bool swap,
                           unsigned wlo, unsigned wRows, unsigned* pvOvf, cudaStream_t stream) {
  const unsigned per = ((unsigned)n + 15u) / 16u;
  const unsigned totalTiles = (rows / (unsigned)n) * per;
  auto go = [&](auto cTag, auto wTag, auto f32Tag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int WW = decltype(wTag)::value;
    constexpr bool F32 = decltype(f32Tag)::value;
    constexpr size_t sm = gridInWide16AdaSmem<CC, WW>();
    static thread_local int attrDev = -1;
    setSmemForDevice(gridInWide16AdaK<CC, WW, __nv_bfloat16, F32>, attrDev, sm, "gridInWide16AdaK");
    const unsigned grid = (totalTiles + (unsigned)WW - 1u) / (unsigned)WW;
    gridInWide16AdaK<CC, WW, __nv_bfloat16, F32><<<grid, WW * 32, sm, stream>>>(
        pair, lnScale, lnOffset, Wq, Wb, qb,
        qgOut, k8, vt8, bias, n, heads, stride, q0, rows, tr, swap, wlo, wRows, pvOvf);
  };
  auto goC = [&](auto f32Tag) {
    if (C == 256)      go(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, f32Tag);
    else if (C == 384) go(std::integral_constant<int, 384>{}, std::integral_constant<int, 6>{}, f32Tag);
  };
#if LF_TRIATTN_ADA_FP16IN && LF_TRIATTN_ADA_FP16IN_H16
  if (qkvF32) goC(std::true_type{});
  else        goC(std::false_type{});
#elif LF_TRIATTN_ADA_FP16IN
  (void)qkvF32;
  goC(std::true_type{});
#else
  (void)qkvF32;
  goC(std::false_type{});
#endif
}
#endif

void launchFlash8hAdaV2(bool trOut, int rr, bool fmaExp,
                        const half* qg, const uint8_t* K8, const uint8_t* Vt8,
                        const half* bias, int biasStride, __nv_bfloat16* out,
                        int n, int NK, int heads, size_t rows, float scale,
                        int sw, unsigned* pvOvf, cudaStream_t stream) {
  auto go = [&](auto rrTag, auto fmaTag, auto trTag) {
    constexpr int RR = decltype(rrTag)::value;
    constexpr bool FMA = decltype(fmaTag)::value;
    constexpr bool TR = decltype(trTag)::value;
    constexpr int BQ = 64;
    constexpr int SM = 2 * (BQ * 64 * 2 + RR * 4096);
    static thread_local int attrDev = -1;
    setSmemForDevice(flash8hAdaV2K<RR, FMA, __nv_bfloat16, TR, true>, attrDev, (size_t)SM, "flash8hAdaV2K");
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((rows + RR - 1) / RR) * (size_t)heads));
    flash8hAdaV2K<RR, FMA, __nv_bfloat16, TR, true><<<grid, 2 * RR * 32, SM, stream>>>(
        qg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, scale, nullptr, sw, pvOvf);
  };
  auto goTr = [&](auto rrTag, auto fmaTag) {
    if (trOut) go(rrTag, fmaTag, std::true_type{});
    else       go(rrTag, fmaTag, std::false_type{});
  };
  if (rr == 3) {
    if (fmaExp) goTr(std::integral_constant<int, 3>{}, std::true_type{});
    else        goTr(std::integral_constant<int, 3>{}, std::false_type{});
  } else {
    if (fmaExp) goTr(std::integral_constant<int, 4>{}, std::true_type{});
    else        goTr(std::integral_constant<int, 4>{}, std::false_type{});
  }
}

}  // namespace ada
#endif
