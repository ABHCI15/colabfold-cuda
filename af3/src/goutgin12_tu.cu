// goutgin12_tu.cu - standalone TU for 0-ULP C=128 fused GridRow Out + GridCol In on sm_120 plain --fp8.
// Exact 0-ULP parity with go12::gridOutGK (fusedtriangle.cuh) + gp12::gridInPK (gridinp12.cuh, LF_GRID_LINES=1).
#ifndef LF_LN8
#define LF_LN8 1
#endif
#ifndef LF_GRID_LINES
#define LF_GRID_LINES 1
#endif
#include "pair16.h"
#include "goutgin12.h"
#ifndef LF_GOUTGIN_COALBIAS_SM12
#define LF_GOUTGIN_COALBIAS_SM12 0
#endif
#if LF_GOUTGIN_COALBIAS_SM12 != 0 && LF_GOUTGIN_COALBIAS_SM12 != 1
#error "LF_GOUTGIN_COALBIAS_SM12 must be 0 or 1"
#endif
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && !LF_PAIR_FP16
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstring>
#include <mutex>
#include "ln8.cuh"

namespace goutgin12 {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
static constexpr float LOG2E = 1.4426950408889634f;
static __device__ __forceinline__ half2 asH2(uint32_t v) { half2 h; memcpy(&h, &v, 4); return h; }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  half2 h = __floats2half2_rn(a, b); uint32_t u; memcpy(&u, &h, 4); return u;
}
static __device__ __forceinline__ uint32_t packBf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b); uint32_t u; memcpy(&u, &h, 4); return u;
}
static __device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool pred) {
  const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
  const int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(src), "r"(sz) : "memory");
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
static __device__ __forceinline__ void turn4(uint32_t (&w)[4], int lane) {
  const bool o1 = (lane & 1) != 0, o2 = (lane & 2) != 0;
  const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  const uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  const uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}
#endif

// 1-CTA/SM 96 KB (16 warps, 16i x 16j = 256 pairs, NC=64, 0 B spills):
//   Phase 1: GridRow Out (ln8 -> Wgs -> gate(gathered) -> Wout -> sBuf[jl][il][c] + coalesced st.global.cs pair write)
//   Phase 2: GridCol In  (ln8 off SMEM sBuf -> WqCol -> Q8/K8/VT8 in LF_GRID_LINES layout -> WbCol -> bias)
template <bool SWAP>
__global__ void __launch_bounds__(WARPS * 32, 1)
goutGin12K(const half* __restrict__ gathered, const half* __restrict__ Wout, const half* __restrict__ WqRow,
           const float* __restrict__ lnScaleRow, const float* __restrict__ lnOffsetRow,
           const float* __restrict__ qbRow, const float* __restrict__ obRow,
           __nv_bfloat16* __restrict__ pair,
           const float* __restrict__ lnScaleCol, const float* __restrict__ lnOffsetCol,
           const half* __restrict__ WqCol, const half* __restrict__ WbCol,
           uint8_t* __restrict__ outQ8, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
           half* __restrict__ bias, int n, int heads, int stride, float q8s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
  constexpr int NQ = 512, WQ = 128, KS = C / 16;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto xAt = [](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto wAt = [](int k, int c) { return k * NC * 2 + (((c >> 3) ^ (k & 7)) << 4); };
  auto yAt = [](int r, int c) { return r * NC + (((c >> 4) ^ ((r >> 1) & 3)) << 4) + (c & 15); };
  auto zOff = [](int jl, int il, int c) -> int {
    const int ch = (c >> 3) ^ (jl & 7) ^ ((jl & 1) << 2) ^ (il & 7);
    return ((jl * 16 + il) * 16 + ch) * 16 + (c & 7) * 2;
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
  auto issueWb = [&](int st) {
    unsigned char* const d = smem + st * STAGE;
    if (tid < 256) {
      const int k = tid >> 1, c = (tid & 1) * 8;
      cpAsync16(d + k * 48 + c * 2, WbCol + k * 16 + c, true);
    }
    cpCommit();
  };
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  // ==================== PHASE 1: GridRow Out ====================
  issueW64(WqRow, NQ, 3 * C + 0, 0);
  {
    const int j0 = (LF_GOUTGIN_COALBIAS_SM12 && !SWAP ? (int)blockIdx.y : (int)blockIdx.x) * 16, i0 = (LF_GOUTGIN_COALBIAS_SM12 && !SWAP ? (int)blockIdx.x : (int)blockIdx.y) * 16;
    const int iW = i0 + warp;
    const bool iLive = (iW < n);
    const int lenJ = iLive ? ((j0 + 16 > n) ? (n - j0) : 16) : 0;
    const size_t rowBase = iLive ? ((size_t)iW * (size_t)n + (size_t)j0) : 0;

    {
      float4 scR[8], ofR[8];
      ln8Weights(lnScaleRow, lnOffsetRow, lane, scR, ofR);
      ln8Rows8<16, 1>([&](int r) {
        const bool ok = (r < lenJ);
        const __nv_bfloat16* x = pair + (ok ? (rowBase + (size_t)r) * C : 0);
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
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int u = it * 32 + lane, r = u >> 4, c = (u & 15) * 8;
      const bool ok = (r < lenJ);
      cpAsync16(Xw + xAt(r, c), gathered + (ok ? (rowBase + (size_t)r) * C + c : 0), ok);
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

    // Wout cols 0..63 and 64..127 -> store transposed BF16 pair into sBuf[jl][warp][c]
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (hh == 1) {
        cpWait<0>();
        __syncthreads();
        issueW64(WqCol, NQ, 0, 0);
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
      const int j0h = (LF_GOUTGIN_COALBIAS_SM12 && !SWAP ? (int)blockIdx.y : (int)blockIdx.x) * 16, iWh = (LF_GOUTGIN_COALBIAS_SM12 && !SWAP ? (int)blockIdx.x : (int)blockIdx.y) * 16 + warp;
      const bool iLiveH = (iWh < n);
      const int lenJh = iLiveH ? ((j0h + 16 > n) ? (n - j0h) : 16) : 0;
      const size_t rowBaseH = iLiveH ? ((size_t)iWh * (size_t)n + (size_t)j0h) : 0;
      const bool liveA = (g < lenJh), liveB = (g + 8 < lenJh);
      const __nv_bfloat16* const pA = pair + (liveA ? (rowBaseH + (size_t)g) * C : 0);
      const __nv_bfloat16* const pB = pair + (liveB ? (rowBaseH + (size_t)(g + 8)) * C : 0);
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
          // Exact go12::gridOutGK add order: v + (acc + ob)
          pvA[e] = packBf2(vA.x + (acc[et][0] + bv.x), vA.y + (acc[et][1] + bv.y));
          pvB[e] = packBf2(vB.x + (acc[et][2] + bv.x), vB.y + (acc[et][3] + bv.y));
        }
        turn4(pvA, lane);
        turn4(pvB, lane);
        const int cDst = cBase + tig * 8;
        if (liveA) *reinterpret_cast<uint4*>(sBuf + zOff(g, warp, cDst)) = make_uint4(pvA[0], pvA[1], pvA[2], pvA[3]);
        if (liveB) *reinterpret_cast<uint4*>(sBuf + zOff(g + 8, warp, cDst)) = make_uint4(pvB[0], pvB[1], pvB[2], pvB[3]);
      }
    }
  }
  __syncthreads();

  // Coalesced 256-byte streaming flush of updated pair rows from sBuf -> global pair
  {
    const int j0 = (LF_GOUTGIN_COALBIAS_SM12 && !SWAP ? (int)blockIdx.y : (int)blockIdx.x) * 16, i0 = (LF_GOUTGIN_COALBIAS_SM12 && !SWAP ? (int)blockIdx.x : (int)blockIdx.y) * 16;
    const int iW = i0 + warp;
    if (iW < n) {
      const int lenJ = (j0 + 16 > n) ? (n - j0) : 16;
      const size_t rowBase = (size_t)iW * (size_t)n + (size_t)j0;
      const int jSub = lane >> 4, c8 = (lane & 15) * 8;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int jl = it * 2 + jSub;
        if (jl < lenJ) {
          const uint4 v = *reinterpret_cast<const uint4*>(sBuf + zOff(jl, warp, c8));
          stCsU4(pair + (rowBase + (size_t)jl) * C + c8, v);
        }
      }
    }
  }
  __syncthreads();

  // ==================== PHASE 2: GridCol In (exact gp12::gridInPK, LF_GRID_LINES=1) ====================
  // Match zOff(warp, r, c) == warp * 4096 + xAt2(r, c) so each lane's in-place LN emit overwrites ONLY
  // its own already-read bytes (0 intra-warp SMEM race, 0 bank conflicts on ldsm4).
  const int j0 = (LF_GOUTGIN_COALBIAS_SM12 && !SWAP ? (int)blockIdx.y : (int)blockIdx.x) * 16, i0 = (LF_GOUTGIN_COALBIAS_SM12 && !SWAP ? (int)blockIdx.x : (int)blockIdx.y) * 16;
  const int G = j0 + warp;
  const bool live = (G < n) && (i0 < n);
  const int len = live ? ((i0 + 16 > n) ? (n - i0) : 16) : 0;
  const unsigned nk = ((unsigned)n + 63u) & ~63u;
  unsigned char* const Xs = Xw;
  uint8_t* const Ys = Xw;
  const int wSwz = (warp & 7) ^ ((warp & 1) << 2);
  auto xAt2 = [&](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7) ^ wSwz) << 4) + (c & 7) * 2; };
  {
    float4 scC[8], ofC[8];
    ln8Weights(lnScaleCol, lnOffsetCol, lane, scC, ofC);
    ln8Rows8<16, 1>([&](int r) {
      const bool ok = (r < len);
      return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(sBuf + zOff(warp, r, c)) : make_uint2(0u, 0u); };
    }, scC, ofC, 0, lane, [&](int r, int c, float4 y) {
      const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
      *reinterpret_cast<uint2*>(Xs + xAt2(r, c)) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    });
  }
  __syncwarp();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + xAt2(lane & 15, ks * 16 + (lane >> 4) * 8));
  __syncwarp();

  const size_t pos = (size_t)G * (size_t)n + (size_t)i0;
  int st = 0;
  for (int j = 0; j < 6; ++j, st ^= 1) {
    cpWait<0>();
    __syncthreads();
    if (j + 1 < 6) issueW64(WqCol, NQ, (j + 1) * NC, st ^ 1);
    else           issueWb(st ^ 1);
    const unsigned char* const w = smem + st * STAGE;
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
        mma16816(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    const float qs = j * NC < WQ ? q8s : 0.f;
    auto e2 = [&](float a, float b) -> uint32_t {
      half2 h = __floats2half2_rn(a, b);
      if (qs != 0.f) { const float2 x = __half22float2(h); h = __floats2half2_rn(x.x * qs, x.y * qs); }
      return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
    };
    const int cc = (j * NC) % WQ;
    if (j * NC < 2 * WQ) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + tig * 2;
        *reinterpret_cast<uint16_t*>(Ys + yAt(g, c)) = (uint16_t)e2(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<uint16_t*>(Ys + yAt(g + 8, c)) = (uint16_t)e2(acc[nt][2], acc[nt][3]);
      }
      __syncwarp();
      const int c16 = cc + tig * 16;
      const bool isQ = j * NC < WQ;
      const size_t ld = isQ ? WQ : 32;
      uint8_t* const dst = isQ ? outQ8 + pos * WQ + c16
                               : k8 + ((size_t)G * WQ + (c16 & ~31)) * nk + (size_t)i0 * 32 + (c16 & 31);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = i * 8 + g;
        if (r < len) *reinterpret_cast<uint4*>(dst + r * ld) = *reinterpret_cast<const uint4*>(Ys + yAt(r, tig * 16));
      }
    } else {
      const bool odd = g & 1, a = g < len, b = g + 8 < len;
      uint32_t m[8];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint32_t x = a ? e2(acc[nt][0], acc[nt][1]) : 0u;
        const uint32_t y = b ? e2(acc[nt][2], acc[nt][3]) : 0u;
        m[nt] = (x & 0xFFu) | (y & 0xFFu) << 8 | (x & 0xFF00u) << 8 | (y & 0xFF00u) << 16;
      }
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        const uint32_t give = odd ? (m[nt] & 0xFFFFu) | m[nt + 1] << 16
                                  : m[nt] >> 16 | (m[nt + 1] & 0xFFFF0000u);
        const uint32_t got = __shfl_xor_sync(~0u, give, 4);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const uint32_t mine = odd ? m[nt + e] >> 16 : m[nt + e] & 0xFFFFu;
          const uint32_t his = e ? got >> 16 : got & 0xFFFFu;
          const uint32_t lo = odd ? his : mine, hi = odd ? mine : his;
          const uint32_t wd = (lo & 0xFFu) | (hi & 0xFFu) << 8 | (lo & 0xFF00u) << 8 | (hi & 0xFF00u) << 16;
          *reinterpret_cast<uint32_t*>(Ys + ((nt + e) * 8 + tig * 2 + odd) * 16 + (g >> 1) * 4) = wd;
        }
      }
      __syncwarp();
      if (live) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint8_t* const col = vt8 + ((size_t)G * WQ + cc + i * 32) * nk +
                               ((unsigned)i0 & ~63u) * 32 + lane * 64 + ((unsigned)i0 & 63u) - (unsigned)i0;
          *reinterpret_cast<uint4*>(col + (unsigned)i0) = *reinterpret_cast<const uint4*>(Ys + (i * 32 + lane) * 16);
          if ((unsigned)i0 + 16u >= (unsigned)n)
            for (unsigned q = (unsigned)i0 + 16u; q < nk; q += 16)
              *reinterpret_cast<uint4*>(col + q) = make_uint4(0, 0, 0, 0);
        }
      }
    }
    __syncwarp();
  }
  cpWait<0>();
  __syncthreads();
  const half* const wb = reinterpret_cast<const half*>(smem + st * STAGE);
  float bAcc[4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], wb + kl * 24 + cl);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int cur = ks & 1;
    if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], wb + ((ks + 1) * 16 + kl) * 24 + cl);
    mma16816(bAcc, xa[ks], fb[cur][0], fb[cur][1]);
  }
  half* const Bs = reinterpret_cast<half*>(Ys);
  Bs[tig * 40 + g] = __float2half(LOG2E * bAcc[0]);
  Bs[tig * 40 + 20 + g] = __float2half(LOG2E * bAcc[1]);
  Bs[tig * 40 + g + 8] = __float2half(LOG2E * bAcc[2]);
  Bs[tig * 40 + 20 + g + 8] = __float2half(LOG2E * bAcc[3]);
  __syncwarp();
  const int h = lane & 7, e = (lane >> 3) * 4;
  if constexpr (SWAP) {
    if (h < heads && e < len) {
      half* const dst = bias + ((size_t)h * n + G) * stride + i0 + e;
      const half* const src = Bs + h * 20 + e;
      if (e + 4 <= len) {
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
      } else {
        // Normalizing a padded zero row can produce a nonzero offset.
        // Leave [n, stride) at the zeros installed by tryRun.
        dst[0] = src[0];
        if (e + 1 < len) dst[1] = src[1];
        if (e + 2 < len) dst[2] = src[2];
      }
    }
  } else if constexpr (LF_GOUTGIN_COALBIAS_SM12) {
    static_assert(2 * STAGE >= 8 * 16 * 16 * sizeof(half), "bias stage fits in dead W STAGE buffers");
    __syncthreads();
    half* const bStage = reinterpret_cast<half*>(smem);
    if (h < heads && G < n) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (e + k < len) bStage[(h * 16 + e + k) * 16 + warp] = Bs[h * 20 + e + k];
    }
    __syncthreads();
    const int nRows = heads * 16;
    const int fullG = (j0 + 16 <= n) ? 16 : (n > j0 ? n - j0 : 0);
    if (fullG == 16 && ((stride & 7) == 0) && (((uintptr_t)bias & 15u) == 0u) && heads <= 8) {
      const int gl = (tid & 1) * 8, row0 = tid >> 1;
      for (int rr = row0; rr < nRows; rr += 256) {
        const int hh = rr >> 4, il = rr & 15;
        if (i0 + il < n) {
          stCsU4(&bias[((size_t)hh * n + i0 + il) * stride + j0 + gl],
                 *reinterpret_cast<const uint4*>(&bStage[rr * 16 + gl]));
        }
      }
    } else if (heads <= 8) {
      const int gl = tid & 15, row0 = tid >> 4;
      for (int rr = row0; rr < nRows; rr += 32) {
        const int hh = rr >> 4, il = rr & 15;
        if (i0 + il < n && gl < fullG) {
          bias[((size_t)hh * n + i0 + il) * stride + j0 + gl] = bStage[rr * 16 + gl];
        }
      }
    } else if (h < heads && G < n) {
      half* dst = bias + ((size_t)h * n + i0 + e) * stride + G;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (e + k < len) dst[(size_t)k * stride] = Bs[h * 20 + e + k];
    }
  } else if (h < heads && G < n) {
    half* dst = bias + ((size_t)h * n + i0 + e) * stride + G;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (e + k < len) dst[(size_t)k * stride] = Bs[h * 20 + e + k];
  }
#endif
}


#if LF_GRID_STRIP12
// Strip-bounded 1-CTA/SM 96 KB (16 warps, 16i x 16j = 256 pairs, NC=64, 0 B spills):
//   Phase 1: GridRow Out on strip [row0, row0 + rows) (gathered is strip-local rows x n; pair is full n x n)
//   Phase 2: BIAS_ONLY=true Column bias (ln8 off SMEM sBuf -> WbCol -> bias2), skipping all 6 WqCol/Q8/K8/VT8 stages.
template <bool SWAP, bool BIAS_ONLY = true>
__global__ void __launch_bounds__(WARPS * 32, 1)
goutGin12StripK(const half* __restrict__ gathered, const half* __restrict__ Wout, const half* __restrict__ WqRow,
                const float* __restrict__ lnScaleRow, const float* __restrict__ lnOffsetRow,
                const float* __restrict__ qbRow, const float* __restrict__ obRow,
                __nv_bfloat16* __restrict__ pair,
                const float* __restrict__ lnScaleCol, const float* __restrict__ lnOffsetCol,
                const half* __restrict__ WbCol, half* __restrict__ bias2,
                int n, int row0, int rows, int heads, int stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
  static_assert(BIAS_ONLY, "only BIAS_ONLY=true instantiated in Stage 1");
  constexpr int NQ = 512, KS = C / 16;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto xAt = [](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto wAt = [](int k, int c) { return k * NC * 2 + (((c >> 3) ^ (k & 7)) << 4); };
  auto zOff = [](int jl, int il, int c) -> int {
    const int ch = (c >> 3) ^ (jl & 7) ^ ((jl & 1) << 2) ^ (il & 7);
    return ((jl * 16 + il) * 16 + ch) * 16 + (c & 7) * 2;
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
  auto issueWb = [&](int st) {
    unsigned char* const d = smem + st * STAGE;
    if (tid < 256) {
      const int k = tid >> 1, c = (tid & 1) * 8;
      cpAsync16(d + k * 48 + c * 2, WbCol + k * 16 + c, true);
    }
    cpCommit();
  };
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  // ==================== PHASE 1: GridRow Out (strip-local gathered, global row0+iLocalW pair) ====================
  issueW64(WqRow, NQ, 3 * C + 0, 0);
  {
    const int j0 = (int)blockIdx.x * 16, iLocal0 = (int)blockIdx.y * 16;
    const int iLocalW = iLocal0 + warp;
    const int iGlobalW = row0 + iLocalW;
    const bool iLive = (iLocalW < rows) && (iGlobalW < n);
    const int lenJ = iLive ? ((j0 + 16 > n) ? (n - j0) : 16) : 0;
    const size_t pairRowBase = iLive ? ((size_t)iGlobalW * (size_t)n + (size_t)j0) : 0;
    const size_t gathRowBase = iLive ? ((size_t)iLocalW * (size_t)n + (size_t)j0) : 0;

    {
      float4 scR[8], ofR[8];
      ln8Weights(lnScaleRow, lnOffsetRow, lane, scR, ofR);
      ln8Rows8<16, 1>([&](int r) {
        const bool ok = (r < lenJ);
        const __nv_bfloat16* x = pair + (ok ? (pairRowBase + (size_t)r) * C : 0);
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
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int u = it * 32 + lane, r = u >> 4, c = (u & 15) * 8;
      const bool ok = (r < lenJ);
      cpAsync16(Xw + xAt(r, c), gathered + (ok ? (gathRowBase + (size_t)r) * C + c : 0), ok);
    }
    cpCommit();
    cpWait<1>();
    __syncthreads();
    issueW64(WqRow, NQ, 3 * C + 64, 1);

    auto gt = [](uint32_t v, float g0, float g1) {
      const float2 a = __half22float2(asH2(v)), f = __half22float2(__floats2half2_rn(g0, g1));
      return pack2(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y)));
    };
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

#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      if (hh == 1) {
        cpWait<0>();
        __syncthreads();
        issueWb(0);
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
      const bool liveA = (g < lenJ), liveB = (g + 8 < lenJ);
      const __nv_bfloat16* const pA = pair + (liveA ? (pairRowBase + (size_t)g) * C : 0);
      const __nv_bfloat16* const pB = pair + (liveB ? (pairRowBase + (size_t)(g + 8)) * C : 0);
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
        if (liveA) *reinterpret_cast<uint4*>(sBuf + zOff(g, warp, cDst)) = make_uint4(pvA[0], pvA[1], pvA[2], pvA[3]);
        if (liveB) *reinterpret_cast<uint4*>(sBuf + zOff(g + 8, warp, cDst)) = make_uint4(pvB[0], pvB[1], pvB[2], pvB[3]);
      }
    }
  }
  __syncthreads();

  // Coalesced 256-byte streaming flush of updated pair rows from sBuf -> global pair
  {
    const int j0 = (int)blockIdx.x * 16, iLocal0 = (int)blockIdx.y * 16;
    const int iLocalW = iLocal0 + warp;
    const int iGlobalW = row0 + iLocalW;
    if (iLocalW < rows && iGlobalW < n) {
      const int lenJ = (j0 + 16 > n) ? (n - j0) : 16;
      const size_t pairRowBase = (size_t)iGlobalW * (size_t)n + (size_t)j0;
      const int jSub = lane >> 4, c8 = (lane & 15) * 8;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int jl = it * 2 + jSub;
        if (jl < lenJ) {
          const uint4 v = *reinterpret_cast<const uint4*>(sBuf + zOff(jl, warp, c8));
          stCsU4(pair + (pairRowBase + (size_t)jl) * C + c8, v);
        }
      }
    }
  }
  __syncthreads();

  // ==================== PHASE 2: Column Bias Only (ln8 off SMEM sBuf -> WbCol -> bias2) ====================
  const int j0 = (int)blockIdx.x * 16, iLocal0 = (int)blockIdx.y * 16;
  const int iGlobal0 = row0 + iLocal0;
  const int G = j0 + warp;
  const bool live = (G < n) && (iLocal0 < rows) && (iGlobal0 < n);
  const int len = live ? ((iLocal0 + 16 > rows) ? (rows - iLocal0) : 16) : 0;
  unsigned char* const Xs = Xw;
  uint8_t* const Ys = Xw;
  const int wSwz = (warp & 7) ^ ((warp & 1) << 2);
  auto xAt2 = [&](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7) ^ wSwz) << 4) + (c & 7) * 2; };
  {
    float4 scC[8], ofC[8];
    ln8Weights(lnScaleCol, lnOffsetCol, lane, scC, ofC);
    ln8Rows8<16, 1>([&](int r) {
      const bool ok = (r < len);
      return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(sBuf + zOff(warp, r, c)) : make_uint2(0u, 0u); };
    }, scC, ofC, 0, lane, [&](int r, int c, float4 y) {
      const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
      *reinterpret_cast<uint2*>(Xs + xAt2(r, c)) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    });
  }
  __syncwarp();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + xAt2(lane & 15, ks * 16 + (lane >> 4) * 8));
  __syncwarp();
  cpWait<0>();
  __syncthreads();
  const half* const wb = reinterpret_cast<const half*>(smem + 0 * STAGE);
  float bAcc[4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], wb + kl * 24 + cl);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int cur = ks & 1;
    if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], wb + ((ks + 1) * 16 + kl) * 24 + cl);
    mma16816(bAcc, xa[ks], fb[cur][0], fb[cur][1]);
  }
  half* const Bs = reinterpret_cast<half*>(Ys);
  Bs[tig * 40 + g] = __float2half(LOG2E * bAcc[0]);
  Bs[tig * 40 + 20 + g] = __float2half(LOG2E * bAcc[1]);
  Bs[tig * 40 + g + 8] = __float2half(LOG2E * bAcc[2]);
  Bs[tig * 40 + 20 + g + 8] = __float2half(LOG2E * bAcc[3]);
  __syncwarp();
  const int h = lane & 7, e = (lane >> 3) * 4;
  if constexpr (SWAP) {
    if (h < heads && e < len) {
      half* const dst = bias2 + ((size_t)h * n + G) * stride + iGlobal0 + e;
      const half* const src = Bs + h * 20 + e;
      if (e + 4 <= len) {
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
      } else {
        dst[0] = src[0];
        if (e + 1 < len) dst[1] = src[1];
        if (e + 2 < len) dst[2] = src[2];
      }
    }
  } else if (h < heads && G < n && iGlobal0 < n && e < len) {
    half* dst = bias2 + ((size_t)h * n + iGlobal0 + e) * stride + G;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (e + k < len) dst[(size_t)k * stride] = Bs[h * 20 + e + k];
  }
#endif
}
#endif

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
  cudaFuncAttributes a0{}, a1{};
  if (cudaFuncGetAttributes(&a0, goutGin12K<true>) != cudaSuccess ||
      a0.binaryVersion != 120 || a0.ptxVersion < 120 || a0.numRegs <= 4 ||
      cudaFuncGetAttributes(&a1, goutGin12K<false>) != cudaSuccess ||
      a1.binaryVersion != 120 || a1.ptxVersion < 120 || a1.numRegs <= 4) {
    (void)cudaGetLastError();
    return false;
  }
  if ((size_t)a0.sharedSizeBytes + SMEM > (size_t)maxSmem ||
      (size_t)a1.sharedSizeBytes + SMEM > (size_t)maxSmem)
    return false;
  {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (cudaFuncSetAttribute(goutGin12K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
        cudaFuncSetAttribute(goutGin12K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

bool launch(const half* gathered, const half* Wout, const half* WqRow,
            const float* lnScaleRow, const float* lnOffsetRow,
            const float* qbRow, const float* obRow,
            void* pair,
            const float* lnScaleCol, const float* lnOffsetCol,
            const half* WqCol, const half* WbCol,
            uint8_t* outQ8, uint8_t* k8, uint8_t* vt8, half* bias,
            int n, int heads, int stride, bool swap, float q8s,
            cudaStream_t stream) {
  if (n <= 0 || heads <= 0 || heads > 8 || stride < n || (stride & 7) != 0 || q8s == 0.f) return false;
  if (!gathered || !Wout || !WqRow || !lnScaleRow || !lnOffsetRow || !pair ||
      !lnScaleCol || !lnOffsetCol || !WqCol || !WbCol || !outQ8 || !k8 || !vt8 || !bias)
    return false;
  const unsigned tiles = ((unsigned)n + 15u) / 16u;
  if (tiles == 0u || tiles > 65535u) return false;
  if (swap) {
    goutGin12K<true><<<dim3(tiles, tiles), WARPS * 32, SMEM, stream>>>(
        gathered, Wout, WqRow, lnScaleRow, lnOffsetRow, qbRow, obRow,
        reinterpret_cast<__nv_bfloat16*>(pair),
        lnScaleCol, lnOffsetCol, WqCol, WbCol,
        outQ8, k8, vt8, bias, n, heads, stride, q8s);
  } else {
    goutGin12K<false><<<dim3(tiles, tiles), WARPS * 32, SMEM, stream>>>(
        gathered, Wout, WqRow, lnScaleRow, lnOffsetRow, qbRow, obRow,
        reinterpret_cast<__nv_bfloat16*>(pair),
        lnScaleCol, lnOffsetCol, WqCol, WbCol,
        outQ8, k8, vt8, bias, n, heads, stride, q8s);
  }
  return true;
}


#if LF_GRID_STRIP12
bool readyStrip() {
  int dev = 0, maj = 0, min = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj != 12 || min != 0 || (size_t)maxSmem < SMEM) return false;
  cudaFuncAttributes a0{}, a1{};
  if (cudaFuncGetAttributes(&a0, goutGin12StripK<true, true>) != cudaSuccess ||
      a0.binaryVersion != 120 || a0.ptxVersion < 120 || a0.numRegs <= 4 ||
      cudaFuncGetAttributes(&a1, goutGin12StripK<false, true>) != cudaSuccess ||
      a1.binaryVersion != 120 || a1.ptxVersion < 120 || a1.numRegs <= 4) {
    (void)cudaGetLastError();
    return false;
  }
  if ((size_t)a0.sharedSizeBytes + SMEM > (size_t)maxSmem ||
      (size_t)a1.sharedSizeBytes + SMEM > (size_t)maxSmem)
    return false;
  {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (cudaFuncSetAttribute(goutGin12StripK<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
        cudaFuncSetAttribute(goutGin12StripK<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

bool launchStrip(const half* gathered, const half* Wout, const half* WqRow,
                 const float* lnScaleRow, const float* lnOffsetRow,
                 const float* qbRow, const float* obRow,
                 void* pair,
                 const float* lnScaleCol, const float* lnOffsetCol,
                 const half* WbCol, half* bias2,
                 int n, int row0, int rows, int heads, int stride, bool swap,
                 cudaStream_t stream) {
  if (n <= 0 || row0 < 0 || rows <= 0 || row0 + rows > n || (row0 & 15) != 0 ||
      (row0 + rows != n && (rows & 15) != 0))
    return false;
  if (heads <= 0 || heads > 8 || stride < n || (stride & 7) != 0) return false;
  if (!gathered || !Wout || !WqRow || !lnScaleRow || !lnOffsetRow || !pair ||
      !lnScaleCol || !lnOffsetCol || !WbCol || !bias2)
    return false;
  const unsigned gx = ((unsigned)n + 15u) / 16u;
  const unsigned gy = ((unsigned)rows + 15u) / 16u;
  if (gx == 0u || gy == 0u || gx > 65535u || gy > 65535u) return false;
  if (swap) {
    goutGin12StripK<true, true><<<dim3(gx, gy), WARPS * 32, SMEM, stream>>>(
        gathered, Wout, WqRow, lnScaleRow, lnOffsetRow, qbRow, obRow,
        reinterpret_cast<__nv_bfloat16*>(pair),
        lnScaleCol, lnOffsetCol, WbCol, bias2, n, row0, rows, heads, stride);
  } else {
    goutGin12StripK<false, true><<<dim3(gx, gy), WARPS * 32, SMEM, stream>>>(
        gathered, Wout, WqRow, lnScaleRow, lnOffsetRow, qbRow, obRow,
        reinterpret_cast<__nv_bfloat16*>(pair),
        lnScaleCol, lnOffsetCol, WbCol, bias2, n, row0, rows, heads, stride);
  }
  return true;
}
#endif

}  // namespace goutgin12
#elif LF_GOUT_GIN_SM12
namespace goutgin12 {
bool ready() { return false; }
bool launch(const half*, const half*, const half*, const float*, const float*, const float*, const float*,
            void*, const float*, const float*, const half*, const half*,
            uint8_t*, uint8_t*, uint8_t*, half*, int, int, int, bool, float, cudaStream_t) {
  return false;
}
#if LF_GRID_STRIP12
bool readyStrip() { return false; }
bool launchStrip(const half*, const half*, const half*, const float*, const float*, const float*, const float*,
                 void*, const float*, const float*, const half*, half*,
                 int, int, int, int, int, bool, cudaStream_t) {
  return false;
}
#endif
}  // namespace goutgin12
#endif
