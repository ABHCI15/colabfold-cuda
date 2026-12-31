// ef2triout89_tu.cu - Ada Lovelace (sm_89) zero-scratch single-pass exact FP32-accum E4M3 C=256 Triangle Output for cf-ef2.
//
// Replaces FP16-MMA triangleOutK<256> on sm_89 when ef2's FP8 triangle path runs:
//   - Exact FP32-accum mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (CUDA >= 12.4, sm_89).
//   - 4 warps (128 threads), 32,768 B SMEM -> 3 CTAs/SM, 0 B stack / 0 register spills.
//   - Per-row dynamic E4M3 centerNorm(prod) + per-column FP32-packed Wout scales, consuming ef2's E4M3 t2q gate directly.
//   - Pre-fmaxf !isfinite traps on weights, prod, centerNorm, and BF16 residual outputs -> *ovf.
#include "ef2triout89.h"
#if LF_EF2_TRIOUT89
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ef2triout89 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204)
#define EF2TO89_DEV 1
static __global__ void __launch_bounds__(32) probeTriOut89K() {}
#else
#define EF2TO89_DEV 0
static __global__ void probeTriOut89K() {}
#endif

using F8   = __nv_fp8_e4m3;
using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

static_assert((size_t)3 * 64 * 64 <= SMEM, "triOut 3-stage W8 ring fits in Ps overlay");

__device__ __forceinline__ int kperm(int k) {
  const int b = k & ~15, p = k & 15, t = p >> 2, e = p & 3;
  return b + ((e >> 1) << 3) + (t << 1) + (e & 1);
}

__device__ __forceinline__ int nperm32(int c) {
  const int b = c & ~31, p = c & 31, nt = p >> 3, t = (p >> 1) & 3, e = p & 1;
  return b + (t << 3) + (nt << 1) + e;
}

__device__ __forceinline__ int sw64b(int r, int k16) {
  return r * 64 + ((k16 ^ ((r >> 1) & 3)) << 4);
}

__device__ __forceinline__ int sw64_bf16(int c, int p8) {
  return c * 64 + ((p8 ^ (c & 7)) << 3);
}

__device__ __forceinline__ bool packedBf162NonFinite(uint32_t w) {
  return ((w & 0x7F80u) == 0x7F80u) || ((w & 0x7F800000u) == 0x7F800000u);
}

#if EF2TO89_DEV
constexpr float QMAX_E4M3 = 448.0f;
// For 0 < am <= 448 * 2^-126 (0x1.cp-118f, strictly covering <= 0x1.cp-120f),
// am / 448 would be subnormal or flush to 0 and 448 / am can overflow to +Inf.
// Use exact normal power-of-2 scale 2^126 / inv 2^-126 so |v * sc| <= 448
// and both inv and sc remain normal finite FP32 values.
__device__ __forceinline__ void makeE4Scale(float am, float& inv, float& sc) {
  constexpr float TINY_AM = 0x1.cp-118f;
  if (!(am > 0.f)) {
    inv = 0.f;
    sc  = 0.f;
  } else if (am <= TINY_AM) {
    inv = 0x1.0p-126f;
    sc  = 0x1.0p+126f;
  } else {
    inv = am * (1.f / QMAX_E4M3);
    sc  = 1.f / inv;
  }
}

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float2 bf2f(uint32_t w) {
  return __bfloat1622float2(*reinterpret_cast<const B162*>(&w));
}

__device__ __forceinline__ uint32_t packBf162(float a, float b) {
  const B162 v = __floats2bfloat162_rn(a, b);
  uint32_t r;
  memcpy(&r, &v, 4);
  return r;
}

__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__device__ __forceinline__ float2 e4x2ToF2(uint16_t raw) {
  __nv_fp8x2_e4m3 v;
  v.__x = (__nv_fp8x2_storage_t)raw;
  return float2(v);
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// One-time weight packer: Wout[256, 256] FP32 -> tile-major w8[4, 4, 64, 64] E4M3 (kperm on K, nperm32 on N)
// + colInv[256] FP32 in canonical output column order. Elementwise !isfinite checked strictly before fmaxf.
static __global__ void __launch_bounds__(256)
packWout89K(const float* __restrict__ Wout, uint8_t* __restrict__ w8, float* __restrict__ colInv,
            unsigned* __restrict__ ovf) {
#if EF2TO89_DEV
  constexpr int C = C_WIDTH, kbTot = C >> 6;
  const int n_mma = (int)blockIdx.x;
  const int n_canon = nperm32(n_mma);
  const int nb = n_mma >> 6, n_loc = n_mma & 63;
  const int tid = (int)threadIdx.x;

  const float v = Wout[(size_t)kperm(tid) * (size_t)C + n_canon];
  const bool bad = !isfinite(v);
  float am = fabsf(v);

  __shared__ float sAm[8];
  __shared__ unsigned sBad;
  if (tid == 0) sBad = 0u;
  __syncthreads();

  if (__any_sync(~0u, bad) && (tid & 31) == 0) atomicOr(&sBad, 1u);
#pragma unroll
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));
  if ((tid & 31) == 0) sAm[tid >> 5] = am;
  __syncthreads();

  if (tid < 8) {
    float maxAll = sAm[tid];
#pragma unroll
    for (int o = 4; o; o >>= 1) maxAll = fmaxf(maxAll, __shfl_xor_sync(0xFFu, maxAll, o));
    if (tid == 0) sAm[0] = maxAll;
  }
  __syncthreads();

  const float mx = sAm[0];
  const bool colBad = (sBad != 0u) || !isfinite(mx);
  if (colBad && tid == 0 && ovf) atomicExch(ovf, 1u);
  float inv = 0.f, sc = 0.f;
  if (!colBad) makeE4Scale(mx, inv, sc);
  if (tid == 0) colInv[n_canon] = colBad ? __int_as_float(0x7FC00000) : inv;

  const int kb = tid >> 6, k_loc = tid & 63;
  const size_t dstIdx = (((size_t)nb * (size_t)kbTot + (size_t)kb) * 64u + (size_t)n_loc) * 64u + (size_t)k_loc;
  w8[dstIdx] = (colBad || !isfinite(v))
      ? (uint8_t)0x7Fu
      : (uint8_t)__nv_cvt_float_to_fp8(v * sc, __NV_SATFINITE, __NV_E4M3);
#else
  (void)Wout; (void)w8; (void)colInv; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(128, 3)
triOut89K(const uint8_t* __restrict__ w8, const float* __restrict__ colInv,
          const B16* __restrict__ prod, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
          const F8* __restrict__ t2, B16* pair,
          int L, int Lp, RectDesc rm, unsigned* __restrict__ ovf) {
#if EF2TO89_DEV
  constexpr int C = C_WIDTH, NTH = 128, R = 64, NST = 3, W_STG = 64 * 64;
  constexpr int K32_TOT = C / 32, KB_TOT = C / 64, NC_TILES = C / 64;

  extern __shared__ __align__(128) uint8_t smraw[];
  B16* Ps = reinterpret_cast<B16*>(smraw);
  const uint32_t sbase = su(smraw);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)Lp;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R;

  auto pairAt = [&](size_t row) -> size_t {
    if (row >= plane) return SIZE_MAX;
    const unsigned u = (unsigned)row, iq = u / Jr;
    const unsigned i = (unsigned)rm.i0 + iq, j = (unsigned)rm.j0 + (u - iq * Jr);
    return (i < (unsigned)L && j < (unsigned)L) ? (size_t)i * (size_t)L + (size_t)j : SIZE_MAX;
  };

  const size_t rowA = row0 + (size_t)warp * 16u + (size_t)g;
  const size_t rowB = rowA + 8u;
  const size_t peA = pairAt(rowA), peB = pairAt(rowB);
  const bool liveA = (peA != SIZE_MAX), liveB = (peB != SIZE_MAX);

  // Phase 1: Channel-major prod -> swizzled Ps[256][64] -> ldsm4t -> exact FP32 centerNorm -> reg E4M3 xa[8][4]
  uint32_t xa[K32_TOT][4];
  float rowInvA = 0.f, rowInvB = 0.f;
  {
    const int pLoad = tid & 7;
    const int cLoad0 = tid >> 3;
    constexpr int cStep = NTH >> 3;
    const size_t rowL = row0 + (size_t)pLoad * 8u;
    const bool validL = (rowL < plane);
    const size_t srcOff = validL ? rowL : 0;
#pragma unroll
    for (int c = cLoad0; c < C; c += cStep)
      cp16(Ps + sw64_bf16(c, pLoad), prod + (size_t)c * stride + srcOff, validL);
    cpCommit();
    cpWait<0>();
    __syncthreads();

    const int cLdSub = (lane >> 3) * 8 + (lane & 7);
    const int pA = warp * 2, pB = pA + 1;

    float sumA = 0.f, sumB = 0.f;
    bool badA = false, badB = false;
#pragma unroll
    for (int k32 = 0; k32 < K32_TOT; ++k32) {
      uint32_t ra4[4], rb4[4];
      ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
      ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
        sumA += fa.x + fa.y;
        sumB += fb.x + fb.y;
        badA |= (liveA && !(isfinite(fa.x) && isfinite(fa.y)));
        badB |= (liveB && !(isfinite(fb.x) && isfinite(fb.y)));
      }
    }
    sumA += __shfl_xor_sync(~0u, sumA, 1);
    sumA += __shfl_xor_sync(~0u, sumA, 2);
    sumB += __shfl_xor_sync(~0u, sumB, 1);
    sumB += __shfl_xor_sync(~0u, sumB, 2);
    const float meanA = sumA * (1.f / (float)C), meanB = sumB * (1.f / (float)C);

    float varA = 0.f, varB = 0.f;
#pragma unroll
    for (int k32 = 0; k32 < K32_TOT; ++k32) {
      uint32_t ra4[4], rb4[4];
      ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
      ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
        const float da0 = fa.x - meanA, da1 = fa.y - meanA;
        const float db0 = fb.x - meanB, db1 = fb.y - meanB;
        varA = fmaf(da0, da0, fmaf(da1, da1, varA));
        varB = fmaf(db0, db0, fmaf(db1, db1, varB));
      }
    }
    varA += __shfl_xor_sync(~0u, varA, 1);
    varA += __shfl_xor_sync(~0u, varA, 2);
    varB += __shfl_xor_sync(~0u, varB, 1);
    varB += __shfl_xor_sync(~0u, varB, 2);
    badA |= (liveA && (!isfinite(meanA) || !isfinite(varA)));
    badB |= (liveB && (!isfinite(meanB) || !isfinite(varB)));
    const float invA = (varA == 0.f && isfinite(meanA)) ? 0.f : rsqrtf(varA * (1.f / (float)C) + 1e-5f);
    const float invB = (varB == 0.f && isfinite(meanB)) ? 0.f : rsqrtf(varB * (1.f / (float)C) + 1e-5f);

    float amA = 0.f, amB = 0.f;
#pragma unroll
    for (int k32 = 0; k32 < K32_TOT; ++k32) {
      uint32_t ra4[4], rb4[4];
      ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
      ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ch = k32 * 32 + j * 8 + 2 * t;
        const float scx = __ldg(cnScale + ch),  scy = __ldg(cnScale + ch + 1);
        const float ofx = __ldg(cnOffset + ch), ofy = __ldg(cnOffset + ch + 1);
        const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
        const float a0 = fmaf((fa.x - meanA) * invA, scx, ofx);
        const float a1 = fmaf((fa.y - meanA) * invA, scy, ofy);
        const float b0 = fmaf((fb.x - meanB) * invB, scx, ofx);
        const float b1 = fmaf((fb.y - meanB) * invB, scy, ofy);
        badA |= (liveA && !(isfinite(a0) && isfinite(a1)));
        badB |= (liveB && !(isfinite(b0) && isfinite(b1)));
        if (liveA) amA = fmaxf(amA, fmaxf(fabsf(a0), fabsf(a1)));
        if (liveB) amB = fmaxf(amB, fmaxf(fabsf(b0), fabsf(b1)));
      }
    }
    amA = fmaxf(amA, __shfl_xor_sync(~0u, amA, 1));
    amA = fmaxf(amA, __shfl_xor_sync(~0u, amA, 2));
    amB = fmaxf(amB, __shfl_xor_sync(~0u, amB, 1));
    amB = fmaxf(amB, __shfl_xor_sync(~0u, amB, 2));

    unsigned bA = badA ? 1u : 0u, bB = badB ? 1u : 0u;
    bA |= __shfl_xor_sync(~0u, bA, 1); bA |= __shfl_xor_sync(~0u, bA, 2);
    bB |= __shfl_xor_sync(~0u, bB, 1); bB |= __shfl_xor_sync(~0u, bB, 2);
    if (__any_sync(~0u, (bA | bB) != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);

    float iA = 0.f, sA = 0.f;
    float iB = 0.f, sB = 0.f;
    if (liveA && !bA) makeE4Scale(amA, iA, sA);
    if (liveB && !bB) makeE4Scale(amB, iB, sB);
    rowInvA = bA ? __int_as_float(0x7FC00000) : iA;
    rowInvB = bB ? __int_as_float(0x7FC00000) : iB;

#pragma unroll
    for (int k32 = 0; k32 < K32_TOT; ++k32) {
      uint32_t ra4[4], rb4[4];
      ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
      ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
      float yA[8], yB[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ch = k32 * 32 + j * 8 + 2 * t;
        const float scx = __ldg(cnScale + ch),  scy = __ldg(cnScale + ch + 1);
        const float ofx = __ldg(cnOffset + ch), ofy = __ldg(cnOffset + ch + 1);
        const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
        yA[2 * j]     = fmaf((fa.x - meanA) * invA, scx, ofx) * sA;
        yA[2 * j + 1] = fmaf((fa.y - meanA) * invA, scy, ofy) * sA;
        yB[2 * j]     = fmaf((fb.x - meanB) * invB, scx, ofx) * sB;
        yB[2 * j + 1] = fmaf((fb.y - meanB) * invB, scy, ofy) * sB;
      }
      xa[k32][0] = bA ? 0x7F7F7F7Fu : (liveA ? e4x4(yA[0], yA[1], yA[2], yA[3]) : 0u);
      xa[k32][1] = bB ? 0x7F7F7F7Fu : (liveB ? e4x4(yB[0], yB[1], yB[2], yB[3]) : 0u);
      xa[k32][2] = bA ? 0x7F7F7F7Fu : (liveA ? e4x4(yA[4], yA[5], yA[6], yA[7]) : 0u);
      xa[k32][3] = bB ? 0x7F7F7F7Fu : (liveB ? e4x4(yB[4], yB[5], yB[6], yB[7]) : 0u);
    }
    __syncthreads();
  }

  // Phase 2: 3-stage cp.async sw64b Wout (BN=64, BK=64) overlaying Ps + Reg-Resident GEMM + 16B E4M3 Gate + Residual
  constexpr int totalTiles = NC_TILES * KB_TOT;
  const int wR0 = tid >> 2, wK16 = tid & 3;

  auto issueTile = [&](int tIdx, int s) {
    const int nb = tIdx >> 2, kb = tIdx & 3;
    uint8_t* dst = smraw + (size_t)s * (size_t)W_STG;
    const uint8_t* src = w8 + ((size_t)nb * (size_t)KB_TOT + (size_t)kb) * (size_t)W_STG + (wK16 << 4);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = it * 32 + wR0;
      cp16(dst + sw64b(r, wK16), src + (size_t)r * 64u, true);
    }
    cpCommit();
  };

  issueTile(0, 0);
  issueTile(1, 1);

  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  B16* prA = pair + (liveA ? peA * (size_t)C : 0) + t * 8;
  B16* prB = pair + (liveB ? peB * (size_t)C : 0) + t * 8;
  const uint8_t* grA = reinterpret_cast<const uint8_t*>(t2) + (liveA ? rowA * (size_t)C : 0) + t * 8;
  const uint8_t* grB = reinterpret_cast<const uint8_t*>(t2) + (liveB ? rowB * (size_t)C : 0) + t * 8;

  int tileIdx = 0;
  bool badOut = false;
  for (int nb = 0; nb < NC_TILES; ++nb) {
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < KB_TOT; ++kb) {
      if (tileIdx + 1 < totalTiles) cpWait<1>();
      else                          cpWait<0>();
      __syncthreads();
      if (tileIdx + 2 < totalTiles) issueTile(tileIdx + 2, (tileIdx + 2) % NST);

      const uint32_t wT = sbase + (uint32_t)((tileIdx % NST) * W_STG);
      const uint32_t* a0 = xa[kb * 2 + 0];
      const uint32_t* a1 = xa[kb * 2 + 1];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(p * 16, 0));
        ldsm4(b1, wT + offB(p * 16, 1));
        mma8f(acc[2 * p],     a0, b0[0], b0[1]);
        mma8f(acc[2 * p + 1], a0, b0[2], b0[3]);
        mma8f(acc[2 * p],     a1, b1[0], b1[1]);
        mma8f(acc[2 * p + 1], a1, b1[2], b1[3]);
      }
      ++tileIdx;
    }

    uint2 gwA0, gwA1, gwB0, gwB1;
    uint4 pwA0, pwA1, pwB0, pwB1;
    if (liveA) {
      gwA0 = *reinterpret_cast<const uint2*>(grA + nb * 64 + 0);
      gwA1 = *reinterpret_cast<const uint2*>(grA + nb * 64 + 32);
      pwA0 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 0);
      pwA1 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 32);
    }
    if (liveB) {
      gwB0 = *reinterpret_cast<const uint2*>(grB + nb * 64 + 0);
      gwB1 = *reinterpret_cast<const uint2*>(grB + nb * 64 + 32);
      pwB0 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 0);
      pwB1 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 32);
    }

    const float4 c0a = __ldg(reinterpret_cast<const float4*>(colInv + nb * 64 + t * 8 + 0));
    const float4 c0b = __ldg(reinterpret_cast<const float4*>(colInv + nb * 64 + t * 8 + 4));
    const float4 c1a = __ldg(reinterpret_cast<const float4*>(colInv + nb * 64 + 32 + t * 8 + 0));
    const float4 c1b = __ldg(reinterpret_cast<const float4*>(colInv + nb * 64 + 32 + t * 8 + 4));
    const float cw0[8] = {c0a.x, c0a.y, c0a.z, c0a.w, c0b.x, c0b.y, c0b.z, c0b.w};
    const float cw1[8] = {c1a.x, c1a.y, c1a.z, c1a.w, c1b.x, c1b.y, c1b.z, c1b.w};

    auto epil8 = [&](B16* dst8, uint4 pw, uint2 gw, int qBase, int sub, float rInv, const float* cw) {
      const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
      const uint16_t gs[4] = {
        (uint16_t)(gw.x & 0xFFFFu), (uint16_t)(gw.x >> 16),
        (uint16_t)(gw.y & 0xFFFFu), (uint16_t)(gw.y >> 16)
      };
      uint32_t o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 g2 = e4x2ToF2(gs[k]);
        const float2 v  = bf2f(ps[k]);
        const float r0 = fmaf((acc[qBase + k][sub]     * rInv) * cw[2 * k],     sigmH(g2.x), v.x);
        const float r1 = fmaf((acc[qBase + k][sub + 1] * rInv) * cw[2 * k + 1], sigmH(g2.y), v.y);
        o[k] = packBf162(r0, r1);
        badOut |= packedBf162NonFinite(o[k]);
      }
      *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
    };

    if (liveA) {
      epil8(prA + nb * 64 + 0,  pwA0, gwA0, 0, 0, rowInvA, cw0);
      epil8(prA + nb * 64 + 32, pwA1, gwA1, 4, 0, rowInvA, cw1);
    }
    if (liveB) {
      epil8(prB + nb * 64 + 0,  pwB0, gwB0, 0, 2, rowInvB, cw0);
      epil8(prB + nb * 64 + 32, pwB1, gwB1, 4, 2, rowInvB, cw1);
    }
  }
  if (__any_sync(~0u, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)w8; (void)colInv; (void)prod; (void)cnScale; (void)cnOffset; (void)t2; (void)pair;
  (void)L; (void)Lp; (void)rm; (void)ovf;
#endif
}

bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, probeTriOut89K) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (p.maxThreadsPerBlock != 32) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, triOut89K) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (a.binaryVersion != 89 || a.ptxVersion < 89 || a.numRegs <= 4 || a.localSizeBytes != 0) return false;
  if (cudaFuncSetAttribute(triOut89K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void packWout(const float* Wout, uint8_t* w8, float* colInv, unsigned* ovf, cudaStream_t stream) {
  packWout89K<<<(unsigned)C_WIDTH, 256, 0, stream>>>(Wout, w8, colInv, ovf);
}

bool launch(const uint8_t* w8, const float* colInv,
            const B16* prod, const float* cnScale, const float* cnOffset,
            const F8* t2, B16* pair,
            int L, int Lp, RectDesc rm, unsigned* ovf, cudaStream_t stream) {
  size_t rows = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  if (!rm.J && L > 0 && L < Lp) rows = (size_t)(L - 1) * (size_t)Lp + (size_t)L;
  const size_t nb = (rows + 63u) / 64u;
  if (nb == 0 || nb > 0x7FFFFFFFu) return false;
  triOut89K<<<(unsigned)nb, 128, SMEM, stream>>>(
      w8, colInv, prod, cnScale, cnOffset, t2, pair, L, Lp, rm, ovf);
  return true;
}

}  // namespace ef2triout89
#endif
