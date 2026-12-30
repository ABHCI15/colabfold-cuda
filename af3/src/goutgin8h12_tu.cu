// goutgin8h12_tu.cu - standalone TU for 0-ULP C=128 fused GridRow Out (go12::gridOutGK) +
// GridCol In (gin8h12::gridIn8hSm12K) + optional 64-token Seer Q/K mean writer on sm_120 --fp8 --approx=2.
#ifndef LF_LN8
#define LF_LN8 1
#endif
#ifndef LF_PAIR_FP16
#define LF_PAIR_FP16 0
#endif
#include "goutgin8h12.h"
#if LF_GOUT_GIN8H_SM12 && !LF_PAIR_FP16
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstring>
#include <mutex>
#include "ln8.cuh"

namespace goutgin8h12 {
namespace {

#if LN8_DEVICE && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
#define GOUTGIN8H12_DEVICE 1
static constexpr float LOG2E = 1.4426950408889634f;
static __device__ __forceinline__ half2 asH2(uint32_t v) { half2 h; memcpy(&h, &v, 4); return h; }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  half2 h = __floats2half2_rn(a, b); uint32_t u; memcpy(&u, &h, 4); return u;
}
static __device__ __forceinline__ float2 p2f(__nv_bfloat162 v) { return __bfloat1622float2(v); }
static __device__ __forceinline__ uint32_t packBf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b); uint32_t u; memcpy(&u, &h, 4); return u;
}
static __device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool pred) {
  const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
  const int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(src), "r"(sz) : "memory");
}
static __device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
static __device__ __forceinline__ void stCsU4(void* dst, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
static __device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> static __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
static __device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
static __device__ __forceinline__ void ldsm4u(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
static __device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
static __device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void mma8h(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t e2(uint32_t u) {
  __half2_raw r2; r2.x = (unsigned short)(u & 0xFFFF); r2.y = (unsigned short)(u >> 16);
  return __nv_cvt_halfraw2_to_fp8x2(r2, __NV_SATFINITE, __NV_E4M3);
}
static __device__ __forceinline__ uint32_t mulH2(uint32_t u, __half2 s) {
  const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&u), s);
  return *reinterpret_cast<const uint32_t*>(&v);
}
static __device__ __forceinline__ bool bad(uint32_t u) {
  return (u & 0x7C00u) == 0x7C00u || (u & 0x7C000000u) == 0x7C000000u;
}
static __device__ __forceinline__ void turn4(uint32_t (&w)[4], int lane) {
  const bool o1 = (lane & 1) != 0, o2 = (lane & 2) != 0;
  const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  const uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  const uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}
#else
#define GOUTGIN8H12_DEVICE 0
#endif

template <bool SWAP, bool SEER>
__global__ void __launch_bounds__(WARPS * 32, 1)
goutGin8h12K(const half* __restrict__ gathered, const half* __restrict__ Wout, const half* __restrict__ WqRow,
             const float* __restrict__ lnScaleRow, const float* __restrict__ lnOffsetRow,
             const float* __restrict__ qbRow, const float* __restrict__ obRow,
             __nv_bfloat16* __restrict__ pair,
             const float* __restrict__ lnScaleCol, const float* __restrict__ lnOffsetCol,
             const uint8_t* __restrict__ W8Col, float inv0, float inv1, float inv2, const half* __restrict__ WbCol,
             half* __restrict__ outQ, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
             half* __restrict__ bias, int n, int heads, int stride, unsigned* __restrict__ pvOvf,
             half* __restrict__ seerQ, half* __restrict__ seerK, float seerQs) {
#if GOUTGIN8H12_DEVICE
  constexpr int NQ = 512, WQ = 128, KS = C / 16;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);

  auto xAt = [](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto wAt = [](int k, int c) { return k * NC * 2 + (((c >> 3) ^ (k & 7)) << 4); };
  auto zOff = [](int jl, int il, int c) -> int {
    const int w2 = jl * 4 + (il >> 4);
    const int r2 = il & 15;
    const int ch = (c >> 3) ^ (r2 & 7) ^ ((jl & 3) << 2);
    return (w2 * 16 + r2) * 256 + (ch << 4) + (c & 7) * 2;
  };
  unsigned char* const sBuf = smem + 2 * STAGE;
  unsigned char* const Xw = sBuf + warp * 4096;

  auto issueW64 = [&](const half* src, int ldSrc, int colOff, int st) {
    const int wk0 = tid >> 3, wc0 = (tid & 7) * 8;
    unsigned char* const d = smem + st * STAGE;
    cpAsync16(d + wAt(wk0, wc0), src + (size_t)wk0 * ldSrc + colOff + wc0, true);
    cpAsync16(d + wAt(wk0 + 64, wc0), src + (size_t)(wk0 + 64) * ldSrc + colOff + wc0, true);
    cpCommit();
  };
  auto issueW8 = [&](int s, int st) {
    const unsigned char* src = W8Col + (size_t)s * STAGE;
    const uint32_t dstBase = sb + (uint32_t)st * (uint32_t)STAGE;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int i = tid + it * 512, r = i >> 3, c = i & 7;
      cp16(dstBase + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)), src + (size_t)r * C + c * 16);
    }
    cpCommit();
  };
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  // ==================== PHASE 1: GridRow Out (64i x 4j) ====================
  issueW64(WqRow, NQ, 3 * C + 0, 0);
  {
    const int j0 = (int)blockIdx.x * 4, i0 = (int)blockIdx.y * 64;
    const int iBase = i0 + warp * 4;
    {
      float4 scR[8], ofR[8];
      ln8Weights(lnScaleRow, lnOffsetRow, lane, scR, ofR);
      ln8Rows8<16, 1>([&](int r) {
        const int iG = iBase + (r >> 2), jG = j0 + (r & 3);
        const bool ok = (iG < n) && (jG < n);
        const __nv_bfloat16* x = pair + (ok ? ((size_t)iG * (size_t)n + (size_t)jG) * C : 0);
        return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
      }, scR, ofR, 0, lane, [&](int r, int c, float4 y) {
        const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
        *reinterpret_cast<uint2*>(Xw + xAt(r, c)) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
      });
    }
    __syncwarp();
    uint32_t la[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(la[ks], Xw + xAt(lane & 15, ks * 16 + (lane >> 4) * 8));
    __syncwarp();
#pragma unroll 1
    for (int it = 0; it < 8; ++it) {
      const int u = it * 32 + lane, r = u >> 4, c = (u & 15) * 8;
      const int iG = iBase + (r >> 2), jG = j0 + (r & 3);
      const bool ok = (iG < n) && (jG < n);
      cpAsync16(Xw + xAt(r, c), gathered + (ok ? ((size_t)iG * (size_t)n + (size_t)jG) * C + c : 0), ok);
    }
    cpCommit();
    cpWait<1>();
    __syncthreads();
    issueW64(WqRow, NQ, 3 * C + 64, 1);

    auto gt = [](uint32_t v, float g0, float g1) {
      const float2 a = __half22float2(asH2(v)), f = __half22float2(__floats2half2_rn(g0, g1));
      return pack2(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y)));
    };
    // Wgs cols 0..63
    {
      const unsigned char* const w = smem + 0 * STAGE;
      float acc[8][4] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], w + wAt(kl, cl));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {
          const int cur = (ks * 4 + n2) & 1;
          if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + wAt(ks * 16 + kl, (n2 + 1) * 16 + cl));
          else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + wAt((ks + 1) * 16 + kl, cl));
          mma16816(acc[2 * n2], la[ks], f[cur][0], f[cur][1]);
          mma16816(acc[2 * n2 + 1], la[ks], f[cur][2], f[cur][3]);
        }
      cpWait<1>();
      __syncwarp();
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c = et * 8 + tig * 2;
        const float2 bv = qbRow ? __ldg(reinterpret_cast<const float2*>(qbRow + c)) : make_float2(0.f, 0.f);
        uint32_t* p0 = reinterpret_cast<uint32_t*>(Xw + xAt(g, c));
        uint32_t* p1 = reinterpret_cast<uint32_t*>(Xw + xAt(g + 8, c));
        *p0 = gt(*p0, acc[et][0] + bv.x, acc[et][1] + bv.y);
        *p1 = gt(*p1, acc[et][2] + bv.x, acc[et][3] + bv.y);
      }
    }
    cpWait<0>();
    __syncthreads();
    issueW64(Wout, C, 0, 0);
    // Wgs cols 64..127 -> reload gated O into la[]
    {
      const unsigned char* const w = smem + 1 * STAGE;
      float acc[8][4] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], w + wAt(kl, cl));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {
          const int cur = (ks * 4 + n2) & 1;
          if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + wAt(ks * 16 + kl, (n2 + 1) * 16 + cl));
          else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + wAt((ks + 1) * 16 + kl, cl));
          mma16816(acc[2 * n2], la[ks], f[cur][0], f[cur][1]);
          mma16816(acc[2 * n2 + 1], la[ks], f[cur][2], f[cur][3]);
        }
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c = 64 + et * 8 + tig * 2;
        const float2 bv = qbRow ? __ldg(reinterpret_cast<const float2*>(qbRow + c)) : make_float2(0.f, 0.f);
        uint32_t* p0 = reinterpret_cast<uint32_t*>(Xw + xAt(g, c));
        uint32_t* p1 = reinterpret_cast<uint32_t*>(Xw + xAt(g + 8, c));
        *p0 = gt(*p0, acc[et][0] + bv.x, acc[et][1] + bv.y);
        *p1 = gt(*p1, acc[et][2] + bv.x, acc[et][3] + bv.y);
      }
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm4(la[ks], Xw + xAt(lane & 15, ks * 16 + (lane >> 4) * 8));
    }
    cpWait<0>();
    __syncthreads();
    issueW64(Wout, C, 64, 1);

    // Wout cols 0..63 and 64..127 -> store transposed BF16 pair into sBuf[jl][il][c]
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (hh == 1) {
        cpWait<0>();
        __syncthreads();
        issueW8(0, 0);
      }
      const unsigned char* const w = smem + hh * STAGE;
      float acc[8][4] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], w + wAt(kl, cl));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {
          const int cur = (ks * 4 + n2) & 1;
          if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + wAt(ks * 16 + kl, (n2 + 1) * 16 + cl));
          else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + wAt((ks + 1) * 16 + kl, cl));
          mma16816(acc[2 * n2], la[ks], f[cur][0], f[cur][1]);
          mma16816(acc[2 * n2 + 1], la[ks], f[cur][2], f[cur][3]);
        }
      const int iA = iBase + (g >> 2), jA = j0 + (g & 3);
      const int iB = iBase + ((g + 8) >> 2), jB = j0 + ((g + 8) & 3);
      const bool liveA = (iA < n) && (jA < n), liveB = (iB < n) && (jB < n);
      const __nv_bfloat16* const pA = pair + (liveA ? ((size_t)iA * (size_t)n + (size_t)jA) * C : 0);
      const __nv_bfloat16* const pB = pair + (liveB ? ((size_t)iB * (size_t)n + (size_t)jB) * C : 0);
#pragma unroll
      for (int b32 = 0; b32 < 2; ++b32) {
        const int cBase = hh * 64 + b32 * 32;
        uint32_t pvA[4], pvB[4];
        if (liveA) {
          const uint4 q = *reinterpret_cast<const uint4*>(pA + cBase + tig * 8);
          pvA[0] = q.x; pvA[1] = q.y; pvA[2] = q.z; pvA[3] = q.w;
        } else {
          pvA[0] = pvA[1] = pvA[2] = pvA[3] = 0u;
        }
        if (liveB) {
          const uint4 q = *reinterpret_cast<const uint4*>(pB + cBase + tig * 8);
          pvB[0] = q.x; pvB[1] = q.y; pvB[2] = q.z; pvB[3] = q.w;
        } else {
          pvB[0] = pvB[1] = pvB[2] = pvB[3] = 0u;
        }
        turn4(pvA, lane);
        turn4(pvB, lane);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int et = b32 * 4 + e, c = cBase + e * 8 + tig * 2;
          const float2 bv = obRow ? __ldg(reinterpret_cast<const float2*>(obRow + c)) : make_float2(0.f, 0.f);
          const float2 vA = p2f(*reinterpret_cast<const __nv_bfloat162*>(&pvA[e]));
          const float2 vB = p2f(*reinterpret_cast<const __nv_bfloat162*>(&pvB[e]));
          pvA[e] = packBf2(vA.x + (acc[et][0] + bv.x), vA.y + (acc[et][1] + bv.y));
          pvB[e] = packBf2(vB.x + (acc[et][2] + bv.x), vB.y + (acc[et][3] + bv.y));
        }
        turn4(pvA, lane);
        turn4(pvB, lane);
        const int cDst = cBase + tig * 8;
        if (liveA) *reinterpret_cast<uint4*>(sBuf + zOff(g & 3, warp * 4 + (g >> 2), cDst)) = make_uint4(pvA[0], pvA[1], pvA[2], pvA[3]);
        if (liveB) *reinterpret_cast<uint4*>(sBuf + zOff((g + 8) & 3, warp * 4 + ((g + 8) >> 2), cDst)) = make_uint4(pvB[0], pvB[1], pvB[2], pvB[3]);
      }
    }
  }
  __syncthreads();

  // Coalesced 256-byte streaming flush of updated pair rows from sBuf -> global pair
  {
    const int j0 = (int)blockIdx.x * 4, i0 = (int)blockIdx.y * 64;
    const int iBase = i0 + warp * 4;
    const int subT = lane >> 4, c8 = (lane & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 2 + subT;
      const int iG = iBase + (r >> 2), jG = j0 + (r & 3);
      if (iG < n && jG < n) {
        const uint4 v = *reinterpret_cast<const uint4*>(sBuf + zOff(r & 3, warp * 4 + (r >> 2), c8));
        stCsU4(pair + ((size_t)iG * (size_t)n + (size_t)jG) * C + c8, v);
      }
    }
  }
  __syncthreads();

  // ==================== PHASE 2: GridCol In (exact gin8h12 + optional 0-ULP Seer) ====================
  const int grp = warp >> 2, sub = warp & 3;
  const int j0 = (int)blockIdx.x * 4, i0 = (int)blockIdx.y * 64;
  const int G = j0 + grp;
  const int p0 = i0 + sub * 16;
  const bool gLive = (G < n);
  const int tileLen = (gLive && p0 < n) ? min(16, n - p0) : 0;
  const int tLen = gLive ? min(64, n - i0) : 0;
  const int t64Cnt = (n + 63) >> 6;
  const unsigned nk = (unsigned)(t64Cnt * 64);

  const int gSwz = (grp & 3) << 2;
  auto xAt2 = [&](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7) ^ gSwz) << 4) + (c & 7) * 2; };
  {
    float4 scC[8], ofC[8];
    ln8Weights(lnScaleCol, lnOffsetCol, lane, scC, ofC);
    ln8Rows8<16, 1>([&](int r) {
      const bool ok = (r < tileLen);
      return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(Xw + xAt2(r, c)) : make_uint2(0u, 0u); };
    }, scC, ofC, 0, lane, [&](int r, int c, float4 y) {
      const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
      *reinterpret_cast<uint2*>(Xw + xAt2(r, c)) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    });
  }
  __syncwarp();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xw + xAt2(lane & 15, ks * 16 + (lane >> 4) * 8));
  __syncwarp();

  // Pair bias accumulation (exact gin8h12 / gridInK, f32 sums of xa x WbCol from L1)
  // Compute bacc first, then convert xa[8][4] (32 regs) -> xa8[4][4] (16 regs) BEFORE the
  // SWAP=true bias store so live register pressure stays well below 128 regs on CUDA 12.9+.
  float bacc[4] = {};
  if (bias) {
    const unsigned short* const wb = reinterpret_cast<const unsigned short*>(WbCol);
    auto bf = [&](int k, int col) -> uint32_t {
      return (uint32_t)__ldg(wb + k * 16 + col) | (uint32_t)__ldg(wb + (k + 1) * 16 + col) << 16;
    };
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) mma16816(bacc, xa[ks], bf(ks * 16 + 2 * tig, g), bf(ks * 16 + 8 + 2 * tig, g));
  }

  // Convert f16 xa[8][4] -> e4m3 xa8[4][4] (last use of xa)
  uint32_t xa8[4][4];
  {
    const int src = (lane & ~3) | ((lane & 1) << 1);
    const uint32_t sel = tig < 2 ? 0x5410u : 0x7632u;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int rg = 0; rg < 2; ++rg) {
        const uint32_t w = e2(xa[ks][rg]) | e2(xa[ks][rg + 2]) << 16;
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w, src), hi = __shfl_sync(0xFFFFFFFFu, w, src | 1);
        xa8[ks >> 1][2 * (ks & 1) + rg] = __byte_perm(lo, hi, sel);
      }
    }
  }

  if (bias) {
    if constexpr (SWAP) {
      half* Bs = reinterpret_cast<half*>(Xw);
      const int h0 = tig * 2;
      Bs[h0 * 20 + g] = __float2half(LOG2E * bacc[0]);
      Bs[(h0 + 1) * 20 + g] = __float2half(LOG2E * bacc[1]);
      Bs[h0 * 20 + g + 8] = __float2half(LOG2E * bacc[2]);
      Bs[(h0 + 1) * 20 + g + 8] = __float2half(LOG2E * bacc[3]);
      __syncwarp();
      const int r = lane & 15;
      if (r < tileLen) {
        const size_t base = (size_t)G * (size_t)stride + (size_t)(p0 + r), hStep = (size_t)n * (size_t)stride;
        for (int h = lane >> 4; h < heads; h += 2) bias[(size_t)h * hStep + base] = Bs[h * 20 + r];
      }
      __syncwarp();
    } else {
#pragma unroll
      for (int half8 = 0; half8 < 2; ++half8) {
        const int r = g + half8 * 8;
        if (r >= tileLen) continue;
        const size_t iDst = (size_t)(p0 + r), jDst = (size_t)G;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int h = tig * 2 + e;
          if (h < heads) bias[((size_t)h * (size_t)n + iDst) * (size_t)stride + jDst] = __float2half(LOG2E * bacc[half8 * 2 + e]);
        }
      }
    }
  }

  cpWait<0>();
  __syncthreads();
  issueW8(1, 1);

  unsigned char* const ys = Xw;
  bool ovf = false;
  const uint32_t bLane8 = (uint32_t)(lane & 7) * 128u + ((uint32_t)((lane >> 3) ^ (lane & 7)) << 4);

  auto emit = [&](uint32_t (&acc)[8][2], int s, int col, __half2 iv) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int off = ((t ^ g) << 4) + tig * 4;
      *reinterpret_cast<uint32_t*>(ys + g * 128 + off) = acc[t][0];
      *reinterpret_cast<uint32_t*>(ys + (g + 8) * 128 + off) = acc[t][1];
    }
    __syncwarp();
    if (s == 2) {
      if (gLive) {
        uint32_t b[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const uint32_t x = mulH2(*reinterpret_cast<const uint32_t*>(ys + i * 128 + (((lane >> 2) ^ (i & 7)) << 4) + (lane & 3) * 4), iv);
          const bool in = i < tileLen;
          if (in && bad(x)) ovf = true;
          b[i] = in ? e2(x) : 0u;
        }
        uint32_t w0[4], w1[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t x0 = b[2 * w], x1 = b[2 * w + 1], x2 = b[2 * w + 8], x3 = b[2 * w + 9];
          w0[w] = (x0 & 0xFF) | (x1 & 0xFF) << 8 | (x2 & 0xFF) << 16 | (x3 & 0xFF) << 24;
          w1[w] = (x0 >> 8 & 0xFF) | (x1 >> 8 & 0xFF) << 8 | (x2 >> 8 & 0xFF) << 16 | (x3 >> 8 & 0xFF) << 24;
        }
        uint8_t* cl = vt8 + ((size_t)G * WQ + col + lane * 2) * nk;
        *reinterpret_cast<uint4*>(cl + p0) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
        *reinterpret_cast<uint4*>(cl + nk + p0) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
      }
      __syncwarp();
      return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = i * 4 + (lane >> 3), c = lane & 7;
      if (r >= tileLen) continue;
      unsigned char* const cell = ys + r * 128 + ((c ^ (r & 7)) << 4);
      uint4 h = *reinterpret_cast<const uint4*>(cell);
      h.x = mulH2(h.x, iv); h.y = mulH2(h.y, iv); h.z = mulH2(h.z, iv); h.w = mulH2(h.w, iv);
      if (bad(h.x) || bad(h.y) || bad(h.z) || bad(h.w)) { ovf = true; continue; }
      const size_t wr = (size_t)G * (size_t)n + (size_t)(p0 + r);
      if (s == 1) {
        const uint2 p8 = make_uint2(e2(h.x) | e2(h.y) << 16, e2(h.z) | e2(h.w) << 16);
        *reinterpret_cast<uint2*>(k8 + wr * WQ + col + c * 8) = p8;
        if constexpr (SEER) { *reinterpret_cast<uint2*>(cell) = p8; }
      } else {
        *reinterpret_cast<uint4*>(outQ + wr * NQ + col + c * 8) = h;
        if constexpr (SEER) { *reinterpret_cast<uint4*>(cell) = h; }
      }
    }
    if constexpr (SEER) {
      __syncthreads();
      float s0 = 0.f, s1 = 0.f;
      if (gLive) {
        const unsigned char* const baseY = sBuf + (size_t)(grp * 4) * 4096u;
        const int col2 = lane * 2, cBlk = col2 >> 3, cSub = col2 & 7;
        if (s == 0) {
#pragma unroll 4
          for (int j = sub; j < tLen; j += 4) {
            const int sW = j >> 4, sR = j & 15;
            const half2 hv = *reinterpret_cast<const half2*>(baseY + (size_t)sW * 4096u + (size_t)sR * 128u + (size_t)((cBlk ^ (sR & 7)) << 4) + (size_t)cSub * 2u);
            const float2 fv = __half22float2(hv);
            s0 += fv.x; s1 += fv.y;
          }
        } else {
#pragma unroll 4
          for (int j = sub; j < tLen; j += 4) {
            const int sW = j >> 4, sR = j & 15;
            const uint16_t e16 = *reinterpret_cast<const uint16_t*>(baseY + (size_t)sW * 4096u + (size_t)sR * 128u + (size_t)((cBlk ^ (sR & 7)) << 4) + (size_t)cSub);
            uint32_t h01;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h01) : "h"(e16));
            const float2 fv = __half22float2(*reinterpret_cast<const half2*>(&h01));
            s0 += fv.x; s1 += fv.y;
          }
        }
      }
      float2* const red = reinterpret_cast<float2*>(sBuf + (size_t)(grp * 4) * 4096u + 2048u);
      if (gLive) red[sub * 32 + lane] = make_float2(s0, s1);
      __syncthreads();
      if (gLive && sub == 0) {
        const float2 a = red[lane], b = red[32 + lane], c = red[64 + lane], d = red[96 + lane];
        const float invLen = 1.f / fmaxf((float)tLen, 1.f);
        const float sc = (s == 0) ? (seerQs * invLen) : invLen;
        const half2 h01 = __floats2half2_rn((a.x + b.x + c.x + d.x) * sc, (a.y + b.y + c.y + d.y) * sc);
        half* const dst = (s == 0) ? seerQ : seerK;
        const size_t outOff = ((size_t)G * (size_t)t64Cnt + (size_t)blockIdx.y) * 128u + (size_t)col + (size_t)(lane * 2);
        *reinterpret_cast<half2*>(dst + outOff) = h01;
      }
      __syncthreads();
    } else {
      __syncwarp();
    }
  };

#pragma unroll 1
  for (int s = 0; s < 3; ++s) {
    if (s > 0) {
      cpWait<0>();
      __syncthreads();
      if (s + 1 < 3) issueW8(s + 1, (s + 1) & 1);
    }
    const uint32_t stAddr = sb + (uint32_t)(s & 1) * (uint32_t)STAGE;
    const __half2 iv = __float2half2_rn(s == 0 ? inv0 : (s == 1 ? inv1 : inv2));
#pragma unroll 1
    for (int hf = 0; hf < 2; ++hf) {
      const uint32_t subAddr = stAddr + (uint32_t)hf * 8192u;
      uint32_t acc[8][2];
#pragma unroll
      for (int t = 0; t < 8; ++t) { acc[t][0] = acc[t][1] = 0u; }
      uint32_t f[2][4];
      ldsm4u(f[0], subAddr + bLane8);
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int cur = (k2 * 8 + nt) & 1;
          if (nt + 1 < 8) ldsm4u(f[cur ^ 1], subAddr + (uint32_t)(nt + 1) * 1024u + (bLane8 ^ ((uint32_t)k2 << 6)));
          else if (k2 + 1 < 2) ldsm4u(f[cur ^ 1], subAddr + (bLane8 ^ ((uint32_t)(k2 + 1) << 6)));
          mma8h(acc[nt], xa8[2 * k2], f[cur][0], f[cur][1]);
          mma8h(acc[nt], xa8[2 * k2 + 1], f[cur][2], f[cur][3]);
        }
      }
      emit(acc, s, hf * 64, iv);
    }
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)gathered; (void)Wout; (void)WqRow; (void)lnScaleRow; (void)lnOffsetRow; (void)qbRow; (void)obRow;
  (void)pair; (void)lnScaleCol; (void)lnOffsetCol; (void)W8Col; (void)inv0; (void)inv1; (void)inv2; (void)WbCol;
  (void)outQ; (void)k8; (void)vt8; (void)bias; (void)n; (void)heads; (void)stride; (void)pvOvf;
  (void)seerQ; (void)seerK; (void)seerQs;
#endif
}

}  // namespace

bool ready() {
  int dev = 0, maj = 0, min = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj != 12 || min != 0 || (size_t)maxSmem < SMEM) return false;
  static std::mutex mu;
  const auto checkOne = [maxSmem](auto k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (a.ptxVersion < 120 || a.numRegs <= 4 || (size_t)a.sharedSizeBytes + SMEM > (size_t)maxSmem) {
      return false;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  return checkOne(goutGin8h12K<true, false>) && checkOne(goutGin8h12K<false, false>) &&
         checkOne(goutGin8h12K<true, true>) && checkOne(goutGin8h12K<false, true>);
}

bool launch(const half* gathered, const half* Wout, const half* WqRow,
            const float* lnScaleRow, const float* lnOffsetRow,
            const float* qbRow, const float* obRow,
            void* pair,
            const float* lnScaleCol, const float* lnOffsetCol,
            const uint8_t* W8Col, const float invCol[3], const half* WbCol,
            half* outQ, uint8_t* k8, uint8_t* vt8, half* bias,
            int n, int heads, int stride, bool swap, unsigned* pvOvf,
            half* seerQ, half* seerK, float seerQs,
            cudaStream_t stream) {
  if (n <= 0 || heads <= 0 || heads > 8 || stride < n || (stride & 7) != 0) return false;
  if (!gathered || !Wout || !WqRow || !lnScaleRow || !lnOffsetRow || !pair ||
      !lnScaleCol || !lnOffsetCol || !W8Col || !invCol || !WbCol || !outQ || !k8 || !vt8 || !bias)
    return false;
  const unsigned gx = ((unsigned)n + 3u) / 4u;
  const unsigned gy = ((unsigned)n + 63u) / 64u;
  if (gx == 0u || gy == 0u || gx > 65535u || gy > 65535u) return false;
  const bool doSeer = (seerQ != nullptr && seerK != nullptr);
  const auto go = [&](auto k) {
    k<<<dim3(gx, gy), WARPS * 32, SMEM, stream>>>(
        gathered, Wout, WqRow, lnScaleRow, lnOffsetRow, qbRow, obRow,
        reinterpret_cast<__nv_bfloat16*>(pair),
        lnScaleCol, lnOffsetCol, W8Col, invCol[0], invCol[1], invCol[2], WbCol,
        outQ, k8, vt8, bias, n, heads, stride, pvOvf, seerQ, seerK, seerQs);
  };
  if (doSeer) {
    if (swap) go(goutGin8h12K<true, true>); else go(goutGin8h12K<false, true>);
  } else {
    if (swap) go(goutGin8h12K<true, false>); else go(goutGin8h12K<false, false>);
  }
  return true;
}

}  // namespace goutgin8h12
#elif LF_GOUT_GIN8H_SM12
namespace goutgin8h12 {
bool ready() { return false; }
bool launch(const half*, const half*, const half*, const float*, const float*, const float*, const float*,
            void*, const float*, const float*, const uint8_t*, const float[3], const half*,
            half*, uint8_t*, uint8_t*, half*, int, int, int, bool, unsigned*, half*, half*, float, cudaStream_t) {
  return false;
}
}  // namespace goutgin8h12
#endif
