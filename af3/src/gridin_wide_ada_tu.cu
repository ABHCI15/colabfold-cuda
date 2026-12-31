// gridin_wide_ada_tu.cu - Dedicated translation unit for Ada Lovelace (sm_89) wide-pair FP8
// Grid-Attention Input Projection (--approx ONLY, CUDA >= 12.4, 0 B stack/spills).
// Compiled to empty when LF_GRIDIN_WIDE_ADA == 0 or LF_PAIR_FP16 != 0.
#include "gridin_wide_ada.h"

#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>

namespace gridwa {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204)
#define GRIDWA_DEV 1
#else
#define GRIDWA_DEV 0
#endif

static __global__ void __launch_bounds__(32) gridWaProbeK() {}

#if GRIDWA_DEV
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ uint32_t smu(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16_cg(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smu(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16_cg_z(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smu(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp16_ca_z(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(smu(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smu(p)) : "memory");
}
__device__ __forceinline__ void mmaF16F32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mmaE8F32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#if LF_GRIDIN_WIDE_ADA_I8
__device__ __forceinline__ void mmaI8S32(int32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack4_s8(float a, float b, float c, float d, float qsc) {
  const uint32_t b0 = __float_as_uint(fmaf(a, qsc, 12582912.f));
  const uint32_t b1 = __float_as_uint(fmaf(b, qsc, 12582912.f));
  const uint32_t b2 = __float_as_uint(fmaf(c, qsc, 12582912.f));
  const uint32_t b3 = __float_as_uint(fmaf(d, qsc, 12582912.f));
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}
__device__ __forceinline__ uint8_t quantS8(float v, float qsc) {
  const int q = __float2int_rn(fminf(fmaxf(v * qsc, -127.f), 127.f));
  return (uint8_t)(int8_t)q;
}
#endif
__device__ __forceinline__ uint32_t e4m3x2h(uint32_t h) {
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h));
  return (uint32_t)d;
}
__device__ __forceinline__ uint32_t e4m3x2f(float a, float b) {
  uint16_t h;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h) : "f"(a), "f"(b));
  return (uint32_t)h;
}
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ bool badH2(uint32_t u) {
  return (u & 0x7C00u) == 0x7C00u || (u & 0x7C000000u) == 0x7C000000u;
}
__device__ __forceinline__ int sw64B(int r, int c16) {
  return r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4);
}
template <int C>
__device__ __forceinline__ int swX16(int r, int c8) {
  return r * C + ((c8 ^ (r & 7)) << 3);
}
__device__ __forceinline__ int swY64(int r, int c8) {
  return r * 64 + ((c8 ^ (r & 7)) << 3);
}
#endif

// ============================================================================
// Direct 4-weight load-time packer:
//   Wq [C, C] (tr=1), Wk [C, C] (tr=1), Wv [C, C] (tr=0), Wg [C, C] (tr=1)
//   -> W8 [4*C/64][C/64][64 N][64 K] (E4M3) + colInv [4*C] (FP32).
// Strict KITE pre-fmaxf !isfinite check: poisons colInv=NaN & W8=0x7F and traps *ovf if non-null.
// ============================================================================
template <int C>
__global__ void __launch_bounds__(256)
packQkvgDirectK(const half* __restrict__ Wq, const half* __restrict__ Wk,
                const half* __restrict__ Wv, const half* __restrict__ Wg,
                uint8_t* __restrict__ W8, float* __restrict__ colInv,
                unsigned* __restrict__ ovf) {
#if GRIDWA_DEV
  const int col = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
  const int lane = (int)threadIdx.x & 31;
  if (col >= 4 * C) return;

  const int qtr = col / C;
  const int cIn = col - qtr * C;
  const half* src = (qtr == 0) ? Wq : (qtr == 1) ? Wk : (qtr == 2) ? Wv : Wg;
  const bool tr = (qtr != 2);  // matches pairtrack.cuh:qkvgWeight(..., transposedQkg=true): vProjection is false

  constexpr int KPL = C / 32;
  float v[KPL];
  float mx = 0.f;
  bool bad = false;
#pragma unroll
  for (int i = 0; i < KPL; ++i) {
    const int k = i * 32 + lane;
    const half hw = tr ? src[(size_t)cIn * (size_t)C + (size_t)k]
                       : src[(size_t)k * (size_t)C + (size_t)cIn];
    const float w = __half2float(hw);
    if (!isfinite(w)) bad = true;
    v[i] = w;
    mx = fmaxf(mx, fabsf(w));
  }
  bad = __any_sync(0xFFFFFFFFu, bad);
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));

  const int step = col >> 6;
  const int nl = col & 63;
  uint8_t* base = W8 + (size_t)step * (size_t)C * 64u;

  if (bad) {
    if (lane == 0) {
      colInv[col] = __uint_as_float(0x7FC00000u);
      if (ovf) atomicExch(ovf, 1u);
    }
#pragma unroll
    for (int i = 0; i < KPL; ++i) {
      const int k = i * 32 + lane;
#if LF_GRIDIN_WIDE_ADA_I8
      base[(size_t)(k >> 6) * 4096u + (size_t)nl * 64u + (k & 63)] = 0x00u;
#else
      base[(size_t)(k >> 6) * 4096u + (size_t)nl * 64u + (k & 63)] = 0x7Fu;
#endif
    }
    return;
  }

#if LF_GRIDIN_WIDE_ADA_I8
  const float qsc = (mx > 1e-30f) ? (127.f / mx) : 0.f;
  if (lane == 0) colInv[col] = (mx > 1e-30f) ? (mx * (1.f / 127.f)) : 0.f;
#pragma unroll
  for (int i = 0; i < KPL; ++i) {
    const int k = i * 32 + lane;
    base[(size_t)(k >> 6) * 4096u + (size_t)nl * 64u + (k & 63)] = quantS8(v[i], qsc);
  }
#else
  const float qsc = (mx > 1e-30f) ? (448.f / mx) : 0.f;
  if (lane == 0) colInv[col] = (mx > 1e-30f) ? (mx * (1.f / 448.f)) : 0.f;
#pragma unroll
  for (int i = 0; i < KPL; ++i) {
    const int k = i * 32 + lane;
    const uint8_t q = (uint8_t)__nv_cvt_float_to_fp8(v[i] * qsc, __NV_SATFINITE, __NV_E4M3);
    base[(size_t)(k >> 6) * 4096u + (size_t)nl * 64u + (k & 63)] = q;
  }
#endif
#else
  (void)Wq; (void)Wk; (void)Wv; (void)Wg; (void)W8; (void)colInv; (void)ovf;
#endif
}

// ============================================================================
// MODE A: Single-Kernel Fused Compact GridIn (C in {256, 384}, OpenDDE / Protenix-2)
//   4 warps (128t), MT=2 (128 rows/CTA = 8 strips of 16 pairs), 2 CTAs/SM (32.5..48.5 KB SMEM).
//   Exact FP32 LN + exact FP32 mma16816 Bias (with inline [n..stride) zero-pad)
//   + 362 TFLOPS mma.m16n8k32.f32.e4m3.e4m3 (NC=64, BK=64, ST=3) -> qgOut, k8, vt8.
// ============================================================================
template <int C>
__global__ void __launch_bounds__(128, 2)
gridInCompactAdaK(const __nv_bfloat16* __restrict__ pair,
                  const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                  const uint8_t* __restrict__ W8, const float* __restrict__ colInv,
                  const half* __restrict__ Wb, const float* __restrict__ qb,
                  half* __restrict__ qgOut, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
                  half* __restrict__ bias, int n, int heads, int stride,
                  bool tr, bool swap, unsigned* __restrict__ pvOvf) {
#if GRIDWA_DEV
  static_assert(C == 256 || C == 384, "Compact mode supports C in {256, 384}");
  constexpr int MT = 2, KS16 = C / 16, KS32 = C / 32, KC64 = C / 64, N8 = C / 8, ST = 3;
  extern __shared__ __align__(16) uint8_t smem[];
  float* sRowInv = reinterpret_cast<float*>(smem);
  half* Xs16 = reinterpret_cast<half*>(smem + 512u);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const unsigned per16 = ((unsigned)n + 15u) / 16u;
  const unsigned nk = ((unsigned)n + 63u) & ~63u;

  auto tileInfo = [&](unsigned sIdx, unsigned& grOut, unsigned& p0Out, unsigned& lenOut) {
    const unsigned gr = sIdx / per16;
    const unsigned p0 = (sIdx - gr * per16) * 16u;
    grOut = gr; p0Out = p0;
    lenOut = (gr >= (unsigned)n) ? 0u : ((p0 + 16u <= (unsigned)n) ? 16u : ((unsigned)n - p0));
  };

  unsigned myGr[MT], myP0[MT], myLen[MT], myRow0[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    tileInfo(blockIdx.x * 8u + (unsigned)(warp * MT + mt), myGr[mt], myP0[mt], myLen[mt]);
    myRow0[mt] = myGr[mt] * (unsigned)n + myP0[mt];
  }
  const bool blkLive = __syncthreads_or(myLen[0] > 0u || myLen[1] > 0u);
  if (!blkLive) return;

  float sc0[8], of0[8], sc1[8], of1[8];
  if (lane < N8) {
    const int c = lane * 8;
    *reinterpret_cast<float4*>(sc0 + 0) = __ldg(reinterpret_cast<const float4*>(lnScale + c));
    *reinterpret_cast<float4*>(sc0 + 4) = __ldg(reinterpret_cast<const float4*>(lnScale + c + 4));
    *reinterpret_cast<float4*>(of0 + 0) = __ldg(reinterpret_cast<const float4*>(lnOffset + c));
    *reinterpret_cast<float4*>(of0 + 4) = __ldg(reinterpret_cast<const float4*>(lnOffset + c + 4));
  }
  if constexpr (N8 > 32) {
    if (lane + 32 < N8) {
      const int c = (lane + 32) * 8;
      *reinterpret_cast<float4*>(sc1 + 0) = __ldg(reinterpret_cast<const float4*>(lnScale + c));
      *reinterpret_cast<float4*>(sc1 + 4) = __ldg(reinterpret_cast<const float4*>(lnScale + c + 4));
      *reinterpret_cast<float4*>(of1 + 0) = __ldg(reinterpret_cast<const float4*>(lnOffset + c));
      *reinterpret_cast<float4*>(of1 + 4) = __ldg(reinterpret_cast<const float4*>(lnOffset + c + 4));
    }
  } else {
    (void)sc1; (void)of1;
  }

  uint32_t xa8[MT][KS32][4];
  bool ovf = false;

  // Phase 1+2: exact FP32 LN + exact FP32 mma16816 Bias + per-row dynamic E4M3 -> xa8 (fully unrolled -> 0 B stack!)
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const unsigned mGr = myGr[mt], mP0 = myP0[mt], mLen = myLen[mt], mRow0 = myRow0[mt];
#pragma unroll 1
    for (int r = 0; r < 16; ++r) {
      const int sr = warp * 16 + r;
      if ((unsigned)r >= mLen) {
        if (lane < N8) *reinterpret_cast<uint4*>(Xs16 + swX16<C>(sr, lane)) = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (N8 > 32) {
          if (lane + 32 < N8) *reinterpret_cast<uint4*>(Xs16 + swX16<C>(sr, lane + 32)) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane == 0) sRowInv[(warp * MT + mt) * 16 + r] = 0.f;
        continue;
      }
      float v0[8], v1[8], sum = 0.f;
      const unsigned Q = mRow0 + (unsigned)r;
      const size_t pRow = !tr ? (size_t)Q
                              : ((size_t)(mP0 + (unsigned)r) * (size_t)n + (size_t)mGr);
      const uint4* xr = reinterpret_cast<const uint4*>(pair + pRow * (size_t)C);
      auto unp = [](uint4 u, float (&v)[8]) {
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
          v[2 * i] = f.x; v[2 * i + 1] = f.y; ss += f.x + f.y;
        }
        return ss;
      };
      if (lane < N8) sum += unp(xr[lane], v0);
      if constexpr (N8 > 32) { if (lane + 32 < N8) sum += unp(xr[lane + 32], v1); } else { (void)v1; }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
      const float mean = sum * (1.f / (float)C);
      float qsum = 0.f;
      if (lane < N8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qsum += d * d; }
      }
      if constexpr (N8 > 32) {
        if (lane + 32 < N8) {
#pragma unroll
          for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qsum += d * d; }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, o);
      const float rstd = (qsum == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qsum * (1.f / (float)C) + 1e-5f);

      float mx = 0.f;
      // Guard non-finite mean/qsum before rsqrtf(+Inf) == 0 collapses the row to pure offset.
      bool bad = !isfinite(mean) || !isfinite(qsum);
      if (lane < N8) {
        uint4 u; half2* h = reinterpret_cast<half2*>(&u);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float y = fmaf((v0[i] - mean) * rstd, sc0[i], of0[i]);
          if (!(fabsf(y) <= 65504.f)) bad = true;
          v0[i] = y;
          mx = fmaxf(mx, fabsf(y));
        }
        h[0] = __floats2half2_rn(v0[0], v0[1]); h[1] = __floats2half2_rn(v0[2], v0[3]);
        h[2] = __floats2half2_rn(v0[4], v0[5]); h[3] = __floats2half2_rn(v0[6], v0[7]);
        *reinterpret_cast<uint4*>(Xs16 + swX16<C>(sr, lane)) = u;
      }
      if constexpr (N8 > 32) {
        if (lane + 32 < N8) {
          uint4 u; half2* h = reinterpret_cast<half2*>(&u);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float y = fmaf((v1[i] - mean) * rstd, sc1[i], of1[i]);
            if (!(fabsf(y) <= 65504.f)) bad = true;
            v1[i] = y;
            mx = fmaxf(mx, fabsf(y));
          }
          h[0] = __floats2half2_rn(v1[0], v1[1]); h[1] = __floats2half2_rn(v1[2], v1[3]);
          h[2] = __floats2half2_rn(v1[4], v1[5]); h[3] = __floats2half2_rn(v1[6], v1[7]);
          *reinterpret_cast<uint4*>(Xs16 + swX16<C>(sr, lane + 32)) = u;
        }
      }
      bad = __any_sync(0xFFFFFFFFu, bad);
#pragma unroll
      for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
#if LF_GRIDIN_WIDE_ADA_I8
      if (mx > 1e-30f && mx < (127.f / 65504.f)) bad = true;
      if (bad) ovf = true;
      if (lane == 0) {
        sRowInv[(warp * MT + mt) * 16 + r] = bad ? __uint_as_float(0x7FC00000u)
                                                 : ((mx > 1e-30f) ? (mx * (1.f / 127.f)) : 0.f);
      }
#else
      // The compact packer multiplies by 448/mx in half. An infinite multiplier
      // can turn every nonzero lane into +/-448 without leaving a nonfinite output.
      if (mx > 1e-30f && mx < (448.f / 65504.f)) bad = true;
      if (bad) ovf = true;
      if (lane == 0) {
        sRowInv[(warp * MT + mt) * 16 + r] = bad ? __uint_as_float(0x7FC00000u)
                                                 : ((mx > 1e-30f) ? (mx * (1.f / 448.f)) : 0.f);
      }
#endif
    }
    __syncwarp();

    if (bias && mLen > 0u) {
      float bacc[2][4] = {};
      const int xRow = warp * 16 + (lane & 15), xHalf = lane >> 4;
      auto bf = [&](int k, int col) -> uint32_t {
        if (col >= heads) return 0u;
        return (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(Wb + (size_t)k * heads + col)) |
               ((uint32_t)__ldg(reinterpret_cast<const unsigned short*>(Wb + (size_t)(k + 1) * heads + col)) << 16);
      };
#pragma unroll
      for (int ks = 0; ks < KS16; ++ks) {
        uint32_t xa[4];
        ldsm4(xa, Xs16 + swX16<C>(xRow, ks * 2 + xHalf));
        mmaF16F32(bacc[0], xa, bf(ks * 16 + 2 * tig, g), bf(ks * 16 + 8 + 2 * tig, g));
        if (heads > 8) mmaF16F32(bacc[1], xa, bf(ks * 16 + 2 * tig, 8 + g), bf(ks * 16 + 8 + 2 * tig, 8 + g));
      }
      const size_t hStep = (size_t)n * (size_t)stride;
      const bool rowMajorB = (swap == tr);
#pragma unroll
      for (int half8 = 0; half8 < 2; ++half8) {
        const unsigned r = (unsigned)(g + half8 * 8);
        if (r >= mLen) continue;
        const unsigned pCol = mP0 + r;
        const size_t base = rowMajorB ? ((size_t)mGr * (size_t)stride + (size_t)pCol)
                                      : ((size_t)pCol * (size_t)stride + (size_t)mGr);
        const unsigned padCol = rowMajorB ? pCol : mGr;
        const bool doPad = (stride > n) && (padCol + 1u == (unsigned)n);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          if (nt == 1 && heads <= 8) break;
          const int h0 = nt * 8 + tig * 2;
          const float bv0 = LOG2E * bacc[nt][half8 * 2];
          const float bv1 = LOG2E * bacc[nt][half8 * 2 + 1];
          if (h0 < heads) {
            if (!(fabsf(bv0) <= 65504.f)) ovf = true;
            half* d0 = bias + (size_t)h0 * hStep + base;
            *d0 = __float2half(bv0);
            if (doPad) {
              for (int z = n; z < stride; ++z) d0[z - (int)padCol] = __float2half(0.f);
            }
          }
          if (h0 + 1 < heads) {
            if (!(fabsf(bv1) <= 65504.f)) ovf = true;
            half* d1 = bias + (size_t)(h0 + 1) * hStep + base;
            *d1 = __float2half(bv1);
            if (doPad) {
              for (int z = n; z < stride; ++z) d1[z - (int)padCol] = __float2half(0.f);
            }
          }
        }
      }
    }

    // Both strips feed MMA, including an empty strip on the last CTA.
    // Its Xs16 and sRowInv were zeroed above.
    {
      __syncwarp();
      const float ri0 = sRowInv[(warp * MT + mt) * 16 + g];
      const float ri1 = sRowInv[(warp * MT + mt) * 16 + g + 8];
#if LF_GRIDIN_WIDE_ADA_I8
      const float q0 = (isfinite(ri0) && ri0 > 0.f) ? (1.f / ri0) : 0.f;
      const float q1 = (isfinite(ri1) && ri1 > 0.f) ? (1.f / ri1) : 0.f;
      const int sr0 = warp * 16 + g, sr1 = sr0 + 8, c4_lo = tig * 4;
#pragma unroll
      for (int ks = 0; ks < KS32; ++ks) {
        auto pack4 = [&](int sr, int c8Idx, int sub4, float q) -> uint32_t {
          const uint2 u = *reinterpret_cast<const uint2*>(Xs16 + swX16<C>(sr, c8Idx) + sub4);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
          return pack4_s8(f0.x, f0.y, f1.x, f1.y, q);
        };
        const int c8_0 = ks * 4 + (c4_lo >> 3);
        const int c8_1 = ks * 4 + 2 + (c4_lo >> 3);
        const int sub4 = c4_lo & 4;
        xa8[mt][ks][0] = pack4(sr0, c8_0, sub4, q0);
        xa8[mt][ks][1] = pack4(sr1, c8_0, sub4, q1);
        xa8[mt][ks][2] = pack4(sr0, c8_1, sub4, q0);
        xa8[mt][ks][3] = pack4(sr1, c8_1, sub4, q1);
      }
#else
      const __half2 hq0 = __float2half2_rn((isfinite(ri0) && ri0 > 0.f) ? (1.f / ri0) : 0.f);
      const __half2 hq1 = __float2half2_rn((isfinite(ri1) && ri1 > 0.f) ? (1.f / ri1) : 0.f);
      const int sr0 = warp * 16 + g, sr1 = sr0 + 8, c4_lo = tig * 4;
#pragma unroll
      for (int ks = 0; ks < KS32; ++ks) {
        auto pack4 = [&](int sr, int c8Idx, int sub4, __half2 hq) -> uint32_t {
          const uint2 u = *reinterpret_cast<const uint2*>(Xs16 + swX16<C>(sr, c8Idx) + sub4);
          const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&u.x), hq);
          const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&u.y), hq);
          return e4m3x2h(*reinterpret_cast<const uint32_t*>(&p0)) |
                 (e4m3x2h(*reinterpret_cast<const uint32_t*>(&p1)) << 16);
        };
        const int c8_0 = ks * 4 + (c4_lo >> 3);
        const int c8_1 = ks * 4 + 2 + (c4_lo >> 3);
        const int sub4 = c4_lo & 4;
        xa8[mt][ks][0] = pack4(sr0, c8_0, sub4, hq0);
        xa8[mt][ks][1] = pack4(sr1, c8_0, sub4, hq1);
        xa8[mt][ks][2] = pack4(sr0, c8_1, sub4, hq0);
        xa8[mt][ks][3] = pack4(sr1, c8_1, sub4, hq1);
      }
#endif
    }
    __syncthreads();
  }

  // Phase 3: NC=64, BK=64, ST=3 (12 KB W8 ring + 8 KB Ys = 20.5 KB SMEM!)
  uint8_t* Wbuf = smem + 512u;
  half* Ys = reinterpret_cast<half*>(Wbuf + 3u * 4096u) + warp * 16 * 64;
  constexpr int QCH = C / 64;
  constexpr int TOT_CH = 4 * QCH;
  constexpr int TOT_SL = TOT_CH * KC64;

  const int cpR = tid >> 2, cpC16 = tid & 3;
  const int dW0 = sw64B(cpR, cpC16), dW1 = sw64B(cpR + 32, cpC16);
  auto issueSlice = [&](int sl) {
    if (sl >= TOT_SL) return;
    uint8_t* dst = Wbuf + (size_t)(sl % ST) * 4096u;
    const uint8_t* src = W8 + (size_t)sl * 4096u + (size_t)tid * 16u;
    cp16_cg(dst + dW0, src);
    cp16_cg(dst + dW1, src + 2048u);
    cpCommit();
  };
  issueSlice(0);
  issueSlice(1);

  const int bRow = ((lane >> 4) ? 8 : 0) + (lane & 7);
  const int bC16 = (lane >> 3) & 1;

#pragma unroll 1
  for (int step = 0; step < TOT_CH; ++step) {
#if LF_GRIDIN_WIDE_ADA_I8
    int32_t acc[MT][8][4] = {};
#else
    float acc[MT][8][4] = {};
#endif
#pragma unroll
    for (int kc = 0; kc < KC64; ++kc) {
      const int sl = step * KC64 + kc;
      if (sl + 1 < TOT_SL) cpWait<1>();
      else cpWait<0>();
      __syncthreads();
      issueSlice(sl + 2);
      const uint8_t* w = Wbuf + (size_t)(sl % ST) * 4096u;
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const int ks = kc * 2 + kh;
        const int c16 = bC16 + kh * 2;
        uint32_t fb[2][4];
        ldsm4(fb[0], w + sw64B(bRow, c16));
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int cur = p & 1;
          if (p + 1 < 4) ldsm4(fb[cur ^ 1], w + sw64B((p + 1) * 16 + bRow, c16));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
#if LF_GRIDIN_WIDE_ADA_I8
            mmaI8S32(acc[mt][2 * p],     xa8[mt][ks], fb[cur][0], fb[cur][1]);
            mmaI8S32(acc[mt][2 * p + 1], xa8[mt][ks], fb[cur][2], fb[cur][3]);
#else
            mmaE8F32(acc[mt][2 * p],     xa8[mt][ks], fb[cur][0], fb[cur][1]);
            mmaE8F32(acc[mt][2 * p + 1], xa8[mt][ks], fb[cur][2], fb[cur][3]);
#endif
          }
        }
      }
    }

    const int colAbs = step * 64;
    const int quarter = step / QCH;
    const int col = (step - quarter * QCH) * 64;
    float2 cSc[8], qbV[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      cSc[nt] = __ldg(reinterpret_cast<const float2*>(colInv + colAbs + nt * 8 + tig * 2));
      if (quarter == 3 && qb) qbV[nt] = __ldg(reinterpret_cast<const float2*>(qb + col + nt * 8 + tig * 2));
      else qbV[nt] = make_float2(0.f, 0.f);
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const unsigned mLen = myLen[mt];
      if (mLen == 0u) continue;
      const unsigned mRow0 = myRow0[mt];
      const float rSc0 = sRowInv[(warp * MT + mt) * 16 + g];
      const float rSc1 = sRowInv[(warp * MT + mt) * 16 + g + 8];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<uint32_t*>(Ys + swY64(g, nt) + tig * 2) =
            packH2(fmaf((float)acc[mt][nt][0], rSc0 * cSc[nt].x, qbV[nt].x),
                   fmaf((float)acc[mt][nt][1], rSc0 * cSc[nt].y, qbV[nt].y));
        *reinterpret_cast<uint32_t*>(Ys + swY64(g + 8, nt) + tig * 2) =
            packH2(fmaf((float)acc[mt][nt][2], rSc1 * cSc[nt].x, qbV[nt].x),
                   fmaf((float)acc[mt][nt][3], rSc1 * cSc[nt].y, qbV[nt].y));
      }
      __syncwarp();
      if (quarter == 2) {
        const unsigned grW = myGr[mt], p0W = myP0[mt];
        const int pairIdx = lane & 15, hi = lane >> 4;
#pragma unroll
        for (int half32 = 0; half32 < 2; ++half32) {
          const int c8 = half32 * 4 + (pairIdx >> 2), sub = pairIdx & 3;
          uint32_t b[8];
#pragma unroll
          for (int i = 0; i < 8; i += 2) {
            const int r0 = hi ? (8 + i + 1) : i, r1 = hi ? (8 + i) : (i + 1);
            const uint32_t x0 = *reinterpret_cast<const uint32_t*>(Ys + swY64(r0, c8) + sub * 2);
            const uint32_t x1 = *reinterpret_cast<const uint32_t*>(Ys + swY64(r1, c8) + sub * 2);
            const bool in0 = (unsigned)r0 < mLen, in1 = (unsigned)r1 < mLen;
            if ((in0 && badH2(x0)) || (in1 && badH2(x1))) ovf = true;
            const uint32_t e0 = in0 ? e4m3x2h(x0) : 0u, e1 = in1 ? e4m3x2h(x1) : 0u;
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
          uint8_t* cl = vt8 + ((size_t)grW * (size_t)C + (size_t)(col + half32 * 32 + pairIdx * 2 + hi)) * (size_t)nk;
          *reinterpret_cast<uint4*>(cl + p0W) = make_uint4(
              (r07_03 & 0xFFFFu) | ((r8f_03 & 0xFFFFu) << 16), (r07_03 >> 16) | (r8f_03 & 0xFFFF0000u),
              (r07_47 & 0xFFFFu) | ((r8f_47 & 0xFFFFu) << 16), (r07_47 >> 16) | (r8f_47 & 0xFFFF0000u));
          if (p0W + 16u >= (unsigned)n) {
            for (unsigned q = p0W + 16u; q < nk; q += 16u)
              *reinterpret_cast<uint4*>(cl + q) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      } else {
        const int c8 = lane & 7, rL = lane >> 3;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int r = k * 4 + rL;
          if ((unsigned)r >= mLen) continue;
          const uint4 h = *reinterpret_cast<const uint4*>(Ys + swY64(r, c8));
          if (badH2(h.x) || badH2(h.y) || badH2(h.z) || badH2(h.w)) { ovf = true; continue; }
          const size_t wr = (size_t)(mRow0 + (unsigned)r);
          if (quarter == 1) {
            *reinterpret_cast<uint2*>(k8 + wr * (size_t)C + (size_t)(col + c8 * 8)) =
                make_uint2(e4m3x2h(h.x) | (e4m3x2h(h.y) << 16), e4m3x2h(h.z) | (e4m3x2h(h.w) << 16));
          } else {
            *reinterpret_cast<uint4*>(qgOut + wr * (2 * (size_t)C) + (size_t)((quarter == 3 ? C : 0) + col + c8 * 8)) = h;
          }
        }
      }
      __syncwarp();
    }
  }
  cpWait<0>();
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)pair; (void)lnScale; (void)lnOffset; (void)W8; (void)colInv; (void)Wb; (void)qb;
  (void)qgOut; (void)k8; (void)vt8; (void)bias; (void)n; (void)heads; (void)stride;
  (void)tr; (void)swap; (void)pvOvf;
#endif
}

// ============================================================================
// MODE B1: L2-Hot Fused LN + Exact-FP32 mma16816 Bias -> Linear E4M3 x8 + rowInv
//   No sWb in SMEM (__ldg L1-resident Wb -> zero __syncthreads()), swX16<C> bank-free SMEM,
//   B=4 pipelined global loads (4x DRAM latency hiding on tr=true strided reads):
//   32/40/24/28/32 KB SMEM -> 2-4 CTAs/SM (6-12 warps/SM) for ALL C in {256..512}!
// ============================================================================
template <int C>
__global__ void __launch_bounds__((C <= 320 ? 128 : 64), (C <= 320 ? 2 : 3))
lnBiasFullAdaK(const __nv_bfloat16* __restrict__ pair,
               const float* __restrict__ sc, const float* __restrict__ of,
               const half* __restrict__ Wb,
               uint8_t* __restrict__ x8, float* __restrict__ rowInv, half* __restrict__ bias,
               int n, int heads, int stride, unsigned gr0, unsigned nStrips, unsigned per16,
               bool tr, bool swap, bool writeX8, unsigned* __restrict__ pvOvf) {
#if GRIDWA_DEV
  constexpr int LW = (C <= 320) ? 4 : 2;
  constexpr int N8 = C / 8;
  constexpr int KS16 = C / 16;
  constexpr int B = 4;
  extern __shared__ __align__(16) uint8_t smem[];
  half* sX = reinterpret_cast<half*>(smem);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const unsigned s = blockIdx.x * (unsigned)LW + (unsigned)warp;
  if (s >= nStrips) return;
  const unsigned grLoc = s / per16;
  const unsigned p0 = (s - grLoc * per16) * 16u;
  const unsigned gr = gr0 + grLoc;
  const unsigned len = (p0 + 16u <= (unsigned)n) ? 16u : ((unsigned)n - p0);
  half* wX = sX + (size_t)warp * 16u * (size_t)C;

  float sc0[8], of0[8], sc1[8], of1[8];
  if (lane < N8) {
    const int c = lane * 8;
    *reinterpret_cast<float4*>(sc0 + 0) = __ldg(reinterpret_cast<const float4*>(sc + c));
    *reinterpret_cast<float4*>(sc0 + 4) = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
    *reinterpret_cast<float4*>(of0 + 0) = __ldg(reinterpret_cast<const float4*>(of + c));
    *reinterpret_cast<float4*>(of0 + 4) = __ldg(reinterpret_cast<const float4*>(of + c + 4));
  }
  if constexpr (N8 > 32) {
    if (lane + 32 < N8) {
      const int c = (lane + 32) * 8;
      *reinterpret_cast<float4*>(sc1 + 0) = __ldg(reinterpret_cast<const float4*>(sc + c));
      *reinterpret_cast<float4*>(sc1 + 4) = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
      *reinterpret_cast<float4*>(of1 + 0) = __ldg(reinterpret_cast<const float4*>(of + c));
      *reinterpret_cast<float4*>(of1 + 4) = __ldg(reinterpret_cast<const float4*>(of + c + 4));
    }
  } else {
    (void)sc1; (void)of1;
  }

  bool ovf = false;
#pragma unroll 1
  for (unsigned r0 = 0; r0 < 16u; r0 += B) {
    uint4 raw0[B], raw1[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const unsigned r = r0 + (unsigned)b;
      if (r < len) {
        const size_t pRow = !tr ? ((size_t)gr * (size_t)n + (size_t)(p0 + r))
                                : ((size_t)(p0 + r) * (size_t)n + (size_t)gr);
        const uint4* xr = reinterpret_cast<const uint4*>(pair + pRow * (size_t)C);
        if (lane < N8) raw0[b] = xr[lane];
        if constexpr (N8 > 32) { if (lane + 32 < N8) raw1[b] = xr[lane + 32]; } else { (void)raw1; }
      } else {
        raw0[b] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (N8 > 32) raw1[b] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const unsigned r = r0 + (unsigned)b;
      if (r >= len) {
        if (bias) {
          if (lane < N8) *reinterpret_cast<uint4*>(wX + swX16<C>((int)r, lane)) = make_uint4(0u, 0u, 0u, 0u);
          if constexpr (N8 > 32) {
            if (lane + 32 < N8) *reinterpret_cast<uint4*>(wX + swX16<C>((int)r, lane + 32)) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        continue;
      }
      float v0[8], v1[8], sum = 0.f, ssq = 0.f;
      auto unp = [](uint4 u, float (&v)[8], float& s, float& ss) {
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
          v[2 * i] = f.x; v[2 * i + 1] = f.y;
          s += f.x + f.y;
          ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
      };
      if (lane < N8) unp(raw0[b], v0, sum, ssq);
      if constexpr (N8 > 32) { if (lane + 32 < N8) unp(raw1[b], v1, sum, ssq); } else { (void)v1; }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
        ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, o);
      }
      const float mean = sum * (1.f / (float)C);
      const float rawVar = ssq * (1.f / (float)C) - mean * mean;
      const float inv = rsqrtf(fmaxf(rawVar, 0.f) + 1e-5f);

      float mx = 0.f;
      bool bad = !isfinite(mean) || !isfinite(rawVar) || !isfinite(inv);
      if (lane < N8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float y = fmaf((v0[i] - mean) * inv, sc0[i], of0[i]);
          if (!(fabsf(y) <= 65504.f)) bad = true;
          v0[i] = y;
          mx = fmaxf(mx, fabsf(y));
        }
      }
      if constexpr (N8 > 32) {
        if (lane + 32 < N8) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float y = fmaf((v1[i] - mean) * inv, sc1[i], of1[i]);
            if (!(fabsf(y) <= 65504.f)) bad = true;
            v1[i] = y;
            mx = fmaxf(mx, fabsf(y));
          }
        }
      }
      bad = __any_sync(0xFFFFFFFFu, bad);
      if (bad) ovf = true;

      if (writeX8) {
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
#if LF_GRIDIN_WIDE_ADA_I8
        const float qsc = (!bad && mx > 1e-30f) ? (127.f / mx) : 0.f;
        const size_t locRow = (size_t)grLoc * (size_t)n + (size_t)(p0 + r);
        if (lane == 0) {
          rowInv[locRow] = bad ? __uint_as_float(0x7FC00000u)
                               : ((mx > 1e-30f) ? (mx * (1.f / 127.f)) : 0.f);
        }
        uint2* y8 = reinterpret_cast<uint2*>(x8 + locRow * (size_t)C);
        if (lane < N8) {
          y8[lane] = make_uint2(
              pack4_s8(v0[0], v0[1], v0[2], v0[3], qsc),
              pack4_s8(v0[4], v0[5], v0[6], v0[7], qsc));
        }
        if constexpr (N8 > 32) {
          if (lane + 32 < N8) {
            y8[lane + 32] = make_uint2(
                pack4_s8(v1[0], v1[1], v1[2], v1[3], qsc),
                pack4_s8(v1[4], v1[5], v1[6], v1[7], qsc));
          }
        }
#else
        const float qsc = (!bad && mx > 1e-30f) ? (448.f / mx) : 0.f;
        const size_t locRow = (size_t)grLoc * (size_t)n + (size_t)(p0 + r);
        if (lane == 0) {
          rowInv[locRow] = bad ? __uint_as_float(0x7FC00000u)
                               : ((mx > 1e-30f) ? (mx * (1.f / 448.f)) : 0.f);
        }
        uint2* y8 = reinterpret_cast<uint2*>(x8 + locRow * (size_t)C);
        if (lane < N8) {
          y8[lane] = make_uint2(
              e4m3x2f(v0[0] * qsc, v0[1] * qsc) | (e4m3x2f(v0[2] * qsc, v0[3] * qsc) << 16),
              e4m3x2f(v0[4] * qsc, v0[5] * qsc) | (e4m3x2f(v0[6] * qsc, v0[7] * qsc) << 16));
        }
        if constexpr (N8 > 32) {
          if (lane + 32 < N8) {
            y8[lane + 32] = make_uint2(
                e4m3x2f(v1[0] * qsc, v1[1] * qsc) | (e4m3x2f(v1[2] * qsc, v1[3] * qsc) << 16),
                e4m3x2f(v1[4] * qsc, v1[5] * qsc) | (e4m3x2f(v1[6] * qsc, v1[7] * qsc) << 16));
          }
        }
#endif
      }
      if (bias) {
        if (lane < N8) {
          uint4 u; half2* h = reinterpret_cast<half2*>(&u);
          h[0] = __floats2half2_rn(v0[0], v0[1]); h[1] = __floats2half2_rn(v0[2], v0[3]);
          h[2] = __floats2half2_rn(v0[4], v0[5]); h[3] = __floats2half2_rn(v0[6], v0[7]);
          *reinterpret_cast<uint4*>(wX + swX16<C>((int)r, lane)) = u;
        }
        if constexpr (N8 > 32) {
          if (lane + 32 < N8) {
            uint4 u; half2* h = reinterpret_cast<half2*>(&u);
            h[0] = __floats2half2_rn(v1[0], v1[1]); h[1] = __floats2half2_rn(v1[2], v1[3]);
            h[2] = __floats2half2_rn(v1[4], v1[5]); h[3] = __floats2half2_rn(v1[6], v1[7]);
            *reinterpret_cast<uint4*>(wX + swX16<C>((int)r, lane + 32)) = u;
          }
        }
      }
    }
  }

  if (bias) {
    __syncwarp();
    float bacc[2][4] = {};
    const int xRow = lane & 15, xHalf = lane >> 4;
    auto bf = [&](int k, int col) -> uint32_t {
      if (col >= heads) return 0u;
      return (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(Wb + (size_t)k * heads + col)) |
             ((uint32_t)__ldg(reinterpret_cast<const unsigned short*>(Wb + (size_t)(k + 1) * heads + col)) << 16);
    };
#pragma unroll
    for (int ks = 0; ks < KS16; ++ks) {
      uint32_t xa[4];
      ldsm4(xa, wX + swX16<C>(xRow, ks * 2 + xHalf));
      mmaF16F32(bacc[0], xa, bf(ks * 16 + 2 * tig, g), bf(ks * 16 + 8 + 2 * tig, g));
      if (heads > 8) mmaF16F32(bacc[1], xa, bf(ks * 16 + 2 * tig, 8 + g), bf(ks * 16 + 8 + 2 * tig, 8 + g));
    }
    const size_t hStep = (size_t)n * (size_t)stride;
    const bool rowMajorB = (swap == tr);
#pragma unroll
    for (int half8 = 0; half8 < 2; ++half8) {
      const unsigned r = (unsigned)(g + half8 * 8);
      if (r >= len) continue;
      const unsigned pCol = p0 + r;
      const size_t base = rowMajorB ? ((size_t)gr * (size_t)stride + (size_t)pCol)
                                    : ((size_t)pCol * (size_t)stride + (size_t)gr);
      const unsigned padCol = rowMajorB ? pCol : gr;
      const bool doPad = (stride > n) && (padCol + 1u == (unsigned)n);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if (nt == 1 && heads <= 8) break;
        const int h0 = nt * 8 + tig * 2;
        const float bv0 = LOG2E * bacc[nt][half8 * 2];
        const float bv1 = LOG2E * bacc[nt][half8 * 2 + 1];
        if (h0 < heads) {
          if (!(fabsf(bv0) <= 65504.f)) ovf = true;
          half* d0 = bias + (size_t)h0 * hStep + base;
          *d0 = __float2half(bv0);
          if (doPad) {
            for (int z = n; z < stride; ++z) d0[z - (int)padCol] = __float2half(0.f);
          }
        }
        if (h0 + 1 < heads) {
          if (!(fabsf(bv1) <= 65504.f)) ovf = true;
          half* d1 = bias + (size_t)(h0 + 1) * hStep + base;
          *d1 = __float2half(bv1);
          if (doPad) {
            for (int z = n; z < stride; ++z) d1[z - (int)padCol] = __float2half(0.f);
          }
        }
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)pair; (void)sc; (void)of; (void)Wb; (void)x8; (void)rowInv; (void)bias;
  (void)n; (void)heads; (void)stride; (void)gr0; (void)nStrips; (void)per16;
  (void)tr; (void)swap; (void)writeX8; (void)pvOvf;
#endif
}

// ============================================================================
// MODE B2: 128x128x64 ST=2 (32 KB SMEM, 2 CTAs/SM) 362 TFLOPS mma8f -> FP16 qkvgOut
//   Reads shared [4*C/64][C/64][64N][64K] W8 layout directly (2 adjacent 64x64 halves per 128-col tile).
// ============================================================================
template <int C>
__global__ void __launch_bounds__(128, 2)
gridInFullE8F32K(const uint8_t* __restrict__ x8, const float* __restrict__ rowInv,
                 const uint8_t* __restrict__ W8, const float* __restrict__ colInv,
                 const float* __restrict__ qb, half* __restrict__ qkvgOut,
                 size_t cntRows, size_t outRowBase, unsigned* __restrict__ pvOvf) {
#if GRIDWA_DEV
  constexpr int KC = C / 64;
  constexpr size_t STG = 128u * 64u + 128u * 64u;  // 16 KB/stage -> 32 KB total
  extern __shared__ __align__(16) uint8_t smem[];

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1, g = lane >> 2, tig = lane & 3;
  const int t = (int)blockIdx.x;
  const size_t row0 = (size_t)blockIdx.y * 128u;
  const int colAbs = t * 128;

  auto As = [&](int s) { return smem + (size_t)s * STG; };
  auto Bs = [&](int s) { return As(s) + 128u * 64u; };

  const int c16 = tid & 3, r0_cp = tid >> 2;
  const int dAB = sw64B(r0_cp, c16);
  const uint8_t* sA[4];
  bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const size_t q = row0 + (size_t)r0_cp + 32u * i;
    okA[i] = q < cntRows;
    sA[i] = x8 + (okA[i] ? q : 0u) * (size_t)C + c16 * 16;
  }
  const uint8_t* sBTop = W8 + (size_t)(2 * t) * (size_t)C * 64u + (size_t)r0_cp * 64u + c16 * 16;
  const uint8_t* sBBot = W8 + (size_t)(2 * t + 1) * (size_t)C * 64u + (size_t)r0_cp * 64u + c16 * 16;

  auto issue = [&](int kc) {
    if (kc >= KC) return;
    const int s = kc & 1;
    uint8_t *A = As(s), *B = Bs(s);
    const uint8_t* bt = sBTop + (size_t)kc * 4096u;
    const uint8_t* bb = sBBot + (size_t)kc * 4096u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      cp16_ca_z(A + dAB + i * 2048, sA[i] + kc * 64, okA[i]);
      const uint8_t* bsrc = (i < 2) ? (bt + (size_t)i * 2048u) : (bb + (size_t)(i - 2) * 2048u);
      cp16_cg(B + dAB + i * 2048, bsrc);
    }
    cpCommit();
  };
  issue(0);

  const int l4 = lane >> 4, ar = wm * 64 + (lane & 15);
  const int br = wn * 64 + (lane & 7) + ((lane >> 4) ? 8 : 0);
  const int bHalf = (lane >> 3) & 1;
  const int aBase = sw64B(ar, l4);
  const int bBase = sw64B(br, bHalf);

  float acc[4][8][4] = {};
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int kc, int ks) {
    const int s = kc & 1;
    const uint8_t *A = As(s), *B = Bs(s);
    const int kOff = ks * 32;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) ldsm4(af[buf][mi], A + (aBase ^ kOff) + mi * 1024);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) ldsm4(bf[buf][nj], B + (bBase ^ kOff) + nj * 1024);
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        mmaE8F32(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        mmaE8F32(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  cpWait<0>();
  __syncthreads();
  issue(1);
  load(0, 0, 0);
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    load(1, kc, 1);
    mmas(0);
    if (kc + 1 < KC) {
      cpWait<0>();
      __syncthreads();
      issue(kc + 2);
      load(0, kc + 1, 0);
    }
    mmas(1);
  }
  cpWait<0>();
  __syncthreads();

  constexpr int LDO = 72;
  half* Ys = reinterpret_cast<half*>(smem) + (size_t)warp * 16u * LDO;
  const int colBase = colAbs + wn * 64;
  float2 cSc[8], qbV[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c = colBase + j * 8 + tig * 2;
    cSc[j] = __ldg(reinterpret_cast<const float2*>(colInv + c));
    if (qb && c >= 3 * C) qbV[j] = __ldg(reinterpret_cast<const float2*>(qb + (c - 3 * C)));
    else qbV[j] = make_float2(0.f, 0.f);
  }

  bool ovf = false;
  const int c8 = (lane & 7) * 8, rL = lane >> 3;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const size_t rA = row0 + (size_t)(wm * 64 + mi * 16 + g);
    const size_t rB = rA + 8u;
    const float rSc0 = (rA < cntRows) ? rowInv[rA] : 0.f;
    const float rSc1 = (rB < cntRows) ? rowInv[rB] : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Ys + g * LDO + col) =
          packH2(fmaf(acc[mi][j][0], rSc0 * cSc[j].x, qbV[j].x),
                 fmaf(acc[mi][j][1], rSc0 * cSc[j].y, qbV[j].y));
      *reinterpret_cast<uint32_t*>(Ys + (g + 8) * LDO + col) =
          packH2(fmaf(acc[mi][j][2], rSc1 * cSc[j].x, qbV[j].x),
                 fmaf(acc[mi][j][3], rSc1 * cSc[j].y, qbV[j].y));
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int rr = k * 4 + rL;
      const size_t loc = row0 + (size_t)(wm * 64 + mi * 16 + rr);
      if (loc >= cntRows) continue;
      const uint4 h = *reinterpret_cast<const uint4*>(Ys + rr * LDO + c8);
      if (badH2(h.x) || badH2(h.y) || badH2(h.z) || badH2(h.w)) { ovf = true; continue; }
      *reinterpret_cast<uint4*>(qkvgOut + (outRowBase + loc) * (4 * (size_t)C) + (size_t)(colBase + c8)) = h;
    }
    if (mi < 3) __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)x8; (void)rowInv; (void)W8; (void)colInv; (void)qb; (void)qkvgOut;
  (void)cntRows; (void)outRowBase; (void)pvOvf;
#endif
}

#if LF_GRIDIN_WIDE_ADA_I8
// ============================================================================
// MODE B2 (INT8 IMMA): 128x128x64 ST=3 (48 KB SMEM, 8 warps, 2 CTAs/SM)
// 660-TOPS mma.m16n8k32.s32.s8.s8.s32 -> FP16 qkvgOut.
// ============================================================================
template <int C>
__global__ void __launch_bounds__(256, 2)
gridInFullI8K(const uint8_t* __restrict__ x8, const float* __restrict__ rowInv,
              const uint8_t* __restrict__ W8, const float* __restrict__ colInv,
              const float* __restrict__ qb, half* __restrict__ qkvgOut,
              size_t cntRows, size_t outRowBase, unsigned* __restrict__ pvOvf) {
#if GRIDWA_DEV
  constexpr int KC = C / 64;
  constexpr size_t STG = 128u * 64u + 128u * 64u;  // 16 KB/stage -> 48 KB total
  extern __shared__ __align__(16) uint8_t smem[];

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wy = warp >> 1, wx = warp & 1, g = lane >> 2, tig = lane & 3;
  const int t = (int)blockIdx.x;
  const size_t row0 = (size_t)blockIdx.y * 128u;
  const int colAbs = t * 128;

  auto As = [&](int s) { return smem + (size_t)s * STG; };
  auto Bs = [&](int s) { return As(s) + 128u * 64u; };

  const int r0_cp = tid >> 2, c16 = tid & 3;
  const int dAB0 = sw64B(r0_cp, c16);
  const int dAB1 = sw64B(r0_cp + 64, c16);
  const size_t q0 = row0 + (size_t)r0_cp;
  const size_t q1 = q0 + 64u;
  const bool okA0 = q0 < cntRows;
  const bool okA1 = q1 < cntRows;
  const uint8_t* sA0 = x8 + (okA0 ? q0 : 0u) * (size_t)C + c16 * 16;
  const uint8_t* sA1 = x8 + (okA1 ? q1 : 0u) * (size_t)C + c16 * 16;
  const uint8_t* sB0 = W8 + (size_t)(2 * t) * (size_t)C * 64u + (size_t)r0_cp * 64u + c16 * 16;
  const uint8_t* sB1 = W8 + (size_t)(2 * t + 1) * (size_t)C * 64u + (size_t)r0_cp * 64u + c16 * 16;

  auto issue = [&](int kc) {
    if (kc >= KC) return;
    const int s = kc % 3;
    uint8_t *A = As(s), *B = Bs(s);
    cp16_ca_z(A + dAB0, sA0 + kc * 64, okA0);
    cp16_ca_z(A + dAB1, sA1 + kc * 64, okA1);
    cp16_cg(B + dAB0, sB0 + (size_t)kc * 4096u);
    cp16_cg(B + dAB1, sB1 + (size_t)kc * 4096u);
    cpCommit();
  };

  const int l4 = lane >> 4, ar = wy * 32 + (lane & 15);
  const int br = wx * 64 + (lane & 7) + ((lane >> 4) ? 8 : 0);
  const int bHalf = (lane >> 3) & 1;
  const int aBase = sw64B(ar, l4);
  const int bBase = sw64B(br, bHalf);

  int32_t acc[2][8][4] = {};
  uint32_t af[2][2][4], bf[2][4][4];
  auto load = [&](int buf, const uint8_t* A, const uint8_t* B, int ks) {
    const int kOff = ks * 32;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) ldsm4(af[buf][mi], A + (aBase ^ kOff) + mi * 1024);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) ldsm4(bf[buf][nj], B + (bBase ^ kOff) + nj * 1024);
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        mmaI8S32(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        mmaI8S32(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };

  issue(0);
  issue(1);
#pragma unroll 1
  for (int kc = 0; kc < KC; ++kc) {
    if (kc + 2 < KC) { issue(kc + 2); cpWait<2>(); }
    else if (kc + 1 < KC) cpWait<1>();
    else cpWait<0>();
    __syncthreads();
    const int s = kc % 3;
    const uint8_t *A = As(s), *B = Bs(s);
    load(0, A, B, 0);
    load(1, A, B, 1);
    mmas(0);
    mmas(1);
    __syncthreads();
  }
  cpWait<0>();

  constexpr int LDO = 72;
  half* Ys = reinterpret_cast<half*>(smem) + (size_t)warp * 16u * LDO;
  const int colBase = colAbs + wx * 64;
  float2 cSc[8], qbV[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c = colBase + j * 8 + tig * 2;
    cSc[j] = __ldg(reinterpret_cast<const float2*>(colInv + c));
    if (qb && c >= 3 * C) qbV[j] = __ldg(reinterpret_cast<const float2*>(qb + (c - 3 * C)));
    else qbV[j] = make_float2(0.f, 0.f);
  }

  bool ovf = false;
  const int c8 = (lane & 7) * 8, rL = lane >> 3;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const size_t rA = row0 + (size_t)(wy * 32 + mi * 16 + g);
    const size_t rB = rA + 8u;
    const float rSc0 = (rA < cntRows) ? rowInv[rA] : 0.f;
    const float rSc1 = (rB < cntRows) ? rowInv[rB] : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Ys + g * LDO + col) =
          packH2(fmaf((float)acc[mi][j][0], rSc0 * cSc[j].x, qbV[j].x),
                 fmaf((float)acc[mi][j][1], rSc0 * cSc[j].y, qbV[j].y));
      *reinterpret_cast<uint32_t*>(Ys + (g + 8) * LDO + col) =
          packH2(fmaf((float)acc[mi][j][2], rSc1 * cSc[j].x, qbV[j].x),
                 fmaf((float)acc[mi][j][3], rSc1 * cSc[j].y, qbV[j].y));
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int rr = k * 4 + rL;
      const size_t loc = row0 + (size_t)(wy * 32 + mi * 16 + rr);
      if (loc >= cntRows) continue;
      const uint4 h = *reinterpret_cast<const uint4*>(Ys + rr * LDO + c8);
      if (badH2(h.x) || badH2(h.y) || badH2(h.z) || badH2(h.w)) { ovf = true; continue; }
      *reinterpret_cast<uint4*>(qkvgOut + (outRowBase + loc) * (4 * (size_t)C) + (size_t)(colBase + c8)) = h;
    }
    if (mi < 1) __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)x8; (void)rowInv; (void)W8; (void)colInv; (void)qb; (void)qkvgOut;
  (void)cntRows; (void)outRowBase; (void)pvOvf;
#endif
}
#endif

// ============================================================================
// Host API (ready, packQkvgDirect, launchCompact, launchFull)
// ============================================================================
static bool setSmem(const void* fn, size_t bytes) {
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool ready() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, gridWaProbeK) != cudaSuccess) { cudaGetLastError(); return false; }
  if (a.ptxVersion < 84) return false;
  bool ok = true;
  ok = ok && setSmem((const void*)gridInCompactAdaK<256>, compactSmem(256));
  ok = ok && setSmem((const void*)gridInCompactAdaK<384>, compactSmem(384));
  ok = ok && setSmem((const void*)lnBiasFullAdaK<256>, lnBiasFullSmem(256));
  ok = ok && setSmem((const void*)lnBiasFullAdaK<320>, lnBiasFullSmem(320));
  ok = ok && setSmem((const void*)lnBiasFullAdaK<384>, lnBiasFullSmem(384));
  ok = ok && setSmem((const void*)lnBiasFullAdaK<448>, lnBiasFullSmem(448));
  ok = ok && setSmem((const void*)lnBiasFullAdaK<512>, lnBiasFullSmem(512));
#if LF_GRIDIN_WIDE_ADA_I8
  ok = ok && setSmem((const void*)gridInFullI8K<256>, fullGemmSmem());
  ok = ok && setSmem((const void*)gridInFullI8K<320>, fullGemmSmem());
  ok = ok && setSmem((const void*)gridInFullI8K<384>, fullGemmSmem());
  ok = ok && setSmem((const void*)gridInFullI8K<448>, fullGemmSmem());
  ok = ok && setSmem((const void*)gridInFullI8K<512>, fullGemmSmem());
#else
  ok = ok && setSmem((const void*)gridInFullE8F32K<256>, fullGemmSmem());
  ok = ok && setSmem((const void*)gridInFullE8F32K<320>, fullGemmSmem());
  ok = ok && setSmem((const void*)gridInFullE8F32K<384>, fullGemmSmem());
  ok = ok && setSmem((const void*)gridInFullE8F32K<448>, fullGemmSmem());
  ok = ok && setSmem((const void*)gridInFullE8F32K<512>, fullGemmSmem());
#endif
  return ok;
}

void packQkvgDirect(int C, const half* Wq, const half* Wk, const half* Wv, const half* Wg,
                    uint8_t* W8, float* colInv, unsigned* ovf, cudaStream_t stream) {
  const unsigned blocks = (unsigned)((4 * C + 7) / 8);
  switch (C) {
    case 256: packQkvgDirectK<256><<<blocks, 256, 0, stream>>>(Wq, Wk, Wv, Wg, W8, colInv, ovf); break;
    case 320: packQkvgDirectK<320><<<blocks, 256, 0, stream>>>(Wq, Wk, Wv, Wg, W8, colInv, ovf); break;
    case 384: packQkvgDirectK<384><<<blocks, 256, 0, stream>>>(Wq, Wk, Wv, Wg, W8, colInv, ovf); break;
    case 448: packQkvgDirectK<448><<<blocks, 256, 0, stream>>>(Wq, Wk, Wv, Wg, W8, colInv, ovf); break;
    case 512: packQkvgDirectK<512><<<blocks, 256, 0, stream>>>(Wq, Wk, Wv, Wg, W8, colInv, ovf); break;
    default: break;
  }
}

bool launchCompact(int C,
                   const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                   const uint8_t* W8, const float* colInv, const half* Wb, const float* qb,
                   half* qgOut, uint8_t* k8, uint8_t* vt8, half* bias,
                   int n, int heads, int stride, bool tr, bool swap,
                   unsigned* pvOvf, cudaStream_t stream) {
  if (C != 256 && C != 384) return false;
  const unsigned per16 = ((unsigned)n + 15u) / 16u;
  const unsigned grid = ((unsigned)n * per16 + 7u) / 8u;
  if (C == 256) {
    gridInCompactAdaK<256><<<grid, 128, compactSmem(256), stream>>>(
        pair, lnScale, lnOffset, W8, colInv, Wb, qb, qgOut, k8, vt8, bias,
        n, heads, stride, tr, swap, pvOvf);
  } else {
    gridInCompactAdaK<384><<<grid, 128, compactSmem(384), stream>>>(
        pair, lnScale, lnOffset, W8, colInv, Wb, qb, qgOut, k8, vt8, bias,
        n, heads, stride, tr, swap, pvOvf);
  }
  return true;
}

template <int C>
static bool launchFullImpl(const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                           const uint8_t* W8, const float* colInv, const half* Wb, const float* qb,
                           uint8_t* x8Scratch, float* rowInvScratch, size_t maxChunkRows,
                           half* qkvgOut, half* bias,
                           int n, int heads, int stride, int r0, int rows, bool tr, bool swap,
                           unsigned* pvOvf, cudaStream_t stream) {
  constexpr int LW = (C <= 320) ? 4 : 2;
  constexpr int NTH = LW * 32;
  constexpr size_t smLn = lnBiasFullSmem(C);
  constexpr size_t smGemm = fullGemmSmem();
  constexpr int nColTiles = (4 * C) / 128;

  const unsigned per16 = ((unsigned)n + 15u) / 16u;
  const int gChunkMax = std::max(1, (int)(maxChunkRows / (size_t)n));
  const int nChunks = (rows + gChunkMax - 1) / gChunkMax;
  const int gStep = (rows + nChunks - 1) / nChunks;  // balanced chunks (zero tiny tail wave!)
  const size_t lnDynSmem = bias ? smLn : 0u;

  // Emit QKVG (+ Bias when bias != nullptr) for [r0, r0 + rows) in balanced L2-hot chunks
  for (int grOff = 0; grOff < rows; grOff += gStep) {
    const int gc = std::min(gStep, rows - grOff);
    const unsigned grStart = (unsigned)(r0 + grOff);
    const unsigned nStrips = (unsigned)gc * per16;
    const size_t cntRows = (size_t)gc * (size_t)n;
    const unsigned lnGrid = (nStrips + (unsigned)LW - 1u) / (unsigned)LW;
    lnBiasFullAdaK<C><<<lnGrid, NTH, lnDynSmem, stream>>>(
        pair, lnScale, lnOffset, Wb, x8Scratch, rowInvScratch, bias,
        n, heads, stride, grStart, nStrips, per16, tr, swap, /*writeX8=*/true, pvOvf);
    const size_t rowTiles = (cntRows + 127u) / 128u;
    const dim3 gGrid((unsigned)nColTiles, (unsigned)rowTiles);
#if LF_GRIDIN_WIDE_ADA_I8
    gridInFullI8K<C><<<gGrid, 256, smGemm, stream>>>(
        x8Scratch, rowInvScratch, W8, colInv, qb, qkvgOut,
        cntRows, (size_t)grOff * (size_t)n, pvOvf);
#else
    gridInFullE8F32K<C><<<gGrid, 128, smGemm, stream>>>(
        x8Scratch, rowInvScratch, W8, colInv, qb, qkvgOut,
        cntRows, (size_t)grOff * (size_t)n, pvOvf);
#endif
  }
  // If chunked (r0 == 0 && rows < n) and bias != nullptr, finish bias for remaining grid-rows [rows, n)
  if (bias && r0 == 0 && rows < n) {
    const int remGr = n - rows;
    const unsigned nStrips = (unsigned)remGr * per16;
    const unsigned lnGrid = (nStrips + (unsigned)LW - 1u) / (unsigned)LW;
    lnBiasFullAdaK<C><<<lnGrid, NTH, smLn, stream>>>(
        pair, lnScale, lnOffset, Wb, nullptr, nullptr, bias,
        n, heads, stride, (unsigned)rows, nStrips, per16, tr, swap, /*writeX8=*/false, pvOvf);
  }
  return true;
}

bool launchFull(int C,
                const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                const uint8_t* W8, const float* colInv, const half* Wb, const float* qb,
                uint8_t* x8Scratch, float* rowInvScratch, size_t maxChunkRows,
                half* qkvgOut, half* bias,
                int n, int heads, int stride, int r0, int rows, bool tr, bool swap,
                unsigned* pvOvf, cudaStream_t stream) {
  switch (C) {
    case 256: return launchFullImpl<256>(pair, lnScale, lnOffset, W8, colInv, Wb, qb, x8Scratch, rowInvScratch, maxChunkRows, qkvgOut, bias, n, heads, stride, r0, rows, tr, swap, pvOvf, stream);
    case 320: return launchFullImpl<320>(pair, lnScale, lnOffset, W8, colInv, Wb, qb, x8Scratch, rowInvScratch, maxChunkRows, qkvgOut, bias, n, heads, stride, r0, rows, tr, swap, pvOvf, stream);
    case 384: return launchFullImpl<384>(pair, lnScale, lnOffset, W8, colInv, Wb, qb, x8Scratch, rowInvScratch, maxChunkRows, qkvgOut, bias, n, heads, stride, r0, rows, tr, swap, pvOvf, stream);
    case 448: return launchFullImpl<448>(pair, lnScale, lnOffset, W8, colInv, Wb, qb, x8Scratch, rowInvScratch, maxChunkRows, qkvgOut, bias, n, heads, stride, r0, rows, tr, swap, pvOvf, stream);
    case 512: return launchFullImpl<512>(pair, lnScale, lnOffset, W8, colInv, Wb, qb, x8Scratch, rowInvScratch, maxChunkRows, qkvgOut, bias, n, heads, stride, r0, rows, tr, swap, pvOvf, stream);
    default: return false;
  }
}

}  // namespace gridwa
#endif
