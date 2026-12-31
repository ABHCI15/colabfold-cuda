// mx8trans12_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 fused SwiGLU pair transition (C=128, I%32==0).
// Uses mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0
// (977.6 TF peak, native FP32 accumulation, 4x the f16.f32 pipe of default-mode fusedTransitionK).
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) so multi-arch builds stay 100% clean.
#include "mx8trans12.h"
#if LF_MXFP8_TRANS_SM12
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>
#include <type_traits>
#include "pair16.h"
#if LF_GOUT_MX8TR_SM12 && !LF_PAIR_FP16
#include "ln8.cuh"
#endif

namespace mx8tr12 {
enum : int {
  WARPS = 8, NTH = 32 * WARPS, R = 16 * WARPS,
  OFF_W1A = 0, OFF_W1B = 4096, OFF_W2 = 8192, OFF_S1A = 12288, OFF_S1B = 12416, OFF_S2 = 12544,
  XLD = 32, XW_BYTES = WARPS * 16 * XLD * 4, SX_BYTES = WARPS * 16 * 4, YLD = 32, NST = 3
};
static_assert(STG == 12672 && OFF_S2 + 128 == STG && NST * STG == SMEM && SMEM <= 50176, "smem layout");
static_assert(STG + XW_BYTES + SX_BYTES <= SMEM && WARPS * 16 * YLD * 4 <= 2 * STG, "overlay layout");
// the pair logits' epilogue: halves a row of the normed rows and of its weight, which sits behind the stages
constexpr int LDX = C + 8, LDH = HEADS + 8;
constexpr size_t SMEM_H = SMEM + C * LDH * 2;      // 44,160 B: still two blocks an SM
static_assert(R * LDX * 2 <= SMEM && HEADS % 16 == 0 && HEADS * 4 <= LDX * 2, "epilogue layout");
// FAT: one block an SM of blockDim.x / 32 warps, 16 at most. Past 12 warps the normed rows outgrow the stages they overlay, and past 8 the
// epilogue's staging with the pair logits does, so that form's logits weight sits behind whichever ends last
__host__ __device__ constexpr size_t fatSmem(int warps, bool heads) {
  const size_t x = STG + (size_t)warps * (16 * XLD * 4 + 16 * 4), y = heads ? (size_t)warps * 16 * LDX * 2 : 0, m = x > y ? x : y;
  return m > SMEM ? m : SMEM;
}
static_assert(fatSmem(WARPS, true) == SMEM && fatSmem(16, true) + C * LDH * 2 <= 100 << 10, "a fat block's layout");

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8TR12_DEV 1
static __global__ void __launch_bounds__(32) mx8tr12ProbeK() {}
#else
#define MX8TR12_DEV 0
static __global__ void mx8tr12ProbeK() {}
#endif

__device__ __forceinline__ int sw64(int n, int k) {
  const int kk = k & 63;
  return (k >> 6) * 2048 + n * 64 + ((((kk >> 4) ^ (n >> 1)) & 3) << 4) + (kk & 15);
}
__device__ __forceinline__ int sw32(int n, int k) {
  return n * 32 + ((((k >> 4) ^ (n >> 2)) & 1) << 4) + (k & 15);
}
// GEMM2 logical k slot -> physical column in chunk produced by GEMM1 D fragment
__device__ __forceinline__ int permK(int k) {
  const int hi = k & 16, kk = k & 15, t = kk >> 2, j = kk & 3;
  return hi + (j < 2 ? 2 * t + j : 8 + 2 * t + (j - 2));
}
// Exact, branch-free UE8M0 code e+127 in [1, 253] with amax / 2^e <= 448 (448 = 1.75 * 2^8).
__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u; memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}
__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23; float f; memcpy(&f, &b, 4); return f;
}

#if MX8TR12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4a(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ float sigmT(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
template <class PT> __device__ __forceinline__ float4 pairLd4(const float* p, size_t i) {
  if constexpr (std::is_same_v<PT, float>) return *reinterpret_cast<const float4*>(p + i);
  else {
    const uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(p) + i);
    const float2 a = p2f(*reinterpret_cast<const P162*>(&w.x));
    const float2 b = p2f(*reinterpret_cast<const P162*>(&w.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
}
// The larger magnitude by its bits: the same as fmaxf for numbers, and a NaN stays (fmaxf drops it).
__device__ __forceinline__ float absMax(float a, float b) {
  const uint32_t x = __float_as_uint(a) & 0x7fffffffu, y = __float_as_uint(b) & 0x7fffffffu;
  return __uint_as_float(x > y ? x : y);
}
// Add one exponent unit in each halfword. Only an all-ones exponent
// reaches the sign bit, and neither sum can carry into the other half.
template <bool F16 = (LF_PAIR_FP16 != 0)>
__device__ __forceinline__ bool packedBad(uint2 v) {
  constexpr uint32_t expMask = F16 ? 0x7c007c00u : 0x7f807f80u;
  constexpr uint32_t step = F16 ? 0x04000400u : 0x00800080u;
  return ((((v.x & expMask) + step) | ((v.y & expMask) + step)) & 0x80008000u) != 0;
}
#endif

// NH: the epilogue, the rows' NH pair logits into hd.out
template <class PT, int NH, bool FAT = false>
__global__ void __launch_bounds__(FAT ? 512 : NTH, FAT ? 1 : 2)
mx8Trans12K(float* __restrict__ xf, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
            const uint8_t* __restrict__ wimg, size_t rows, int I, unsigned* __restrict__ ovf, Heads hd) {
#if MX8TR12_DEV
  extern __shared__ __align__(128) unsigned char sm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const uint32_t sb = su(sm);
  const int nth = FAT ? (int)blockDim.x : (int)NTH, warps = nth >> 5;
  const uint32_t hw = FAT ? (uint32_t)fatSmem(warps, true) : (uint32_t)SMEM;      // the pair logits' weight
  uint32_t* Xw = reinterpret_cast<uint32_t*>(sm + STG) + w * 16 * XLD;
  uint32_t* sX = reinterpret_cast<uint32_t*>(sm + STG + warps * (16 * XLD * 4)) + w * 16;
  const size_t row0 = (size_t)blockIdx.x * (16 * warps) + (size_t)w * 16;
  const bool warpLive = row0 < rows;
  const int nch = I / NC;
  auto issue = [&](int j, int s) {
    const uint8_t* src = wimg + (size_t)j * STG;
    const uint32_t dst = sb + (uint32_t)(s * STG);
    for (int p = tid; p < STG / 16; p += nth) cp16(dst + 16u * p, src + 16 * p);
  };
  if (0 < nch) issue(0, 0);
  if constexpr (NH > 0)
    for (int p = tid; p < C * (NH / 8); p += nth)
      cp16(sb + hw + (uint32_t)((p / (NH / 8)) * LDH + (p % (NH / 8)) * 8) * 2, hd.w + p * 8);
  cpCommit();
  // LayerNorm + per-32 UE8M0 MXFP8 quantization (staged into overlaid stages 1..2)
  {
    float sc[4], of[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { sc[i] = lnScale[4 * lane + i]; of[i] = lnOffset[4 * lane + i]; }
    bool badLn = false;
#pragma unroll 2
    for (int r = 0; r < 16; ++r) {
      uint32_t q = 0u, code = 127u;
      if (row0 + r < rows) {
        const float4 v = pairLd4<PT>(xf, (row0 + r) * C + 4 * lane);
        float s = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / 128.f);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float var = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
        badLn |= !isfinite(var);  // rsqrtf(+Inf) would leave a finite zero.
        const float rstd = rsqrtf(var * (1.f / 128.f) + 1e-5f);
        const float y0 = d0 * rstd * sc[0] + of[0], y1 = d1 * rstd * sc[1] + of[1];
        const float y2 = d2 * rstd * sc[2] + of[2], y3 = d3 * rstd * sc[3] + of[3];
        float m = absMax(absMax(y0, y1), absMax(y2, y3));
        m = absMax(m, __shfl_xor_sync(~0u, m, 1));
        m = absMax(m, __shfl_xor_sync(~0u, m, 2));
        m = absMax(m, __shfl_xor_sync(~0u, m, 4));
        badLn |= !isfinite(m);
        code = ue8m0Of(m);
        const float inv = ue8m0Inv(code);
        q = e4x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
      }
      Xw[r * XLD + (lane ^ ((r & 7) << 2))] = q;
      const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 8);
      const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
      if (lane == 0) sX[r] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    }
    if (__any_sync(~0u, badLn) && lane == 0 && ovf) atomicExch(ovf, 1u);
  }
  __syncwarp();
  uint32_t xa[4][4];
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    xa[kt][0] = Xw[g * XLD + ((8 * kt + t) ^ (g << 2))];
    xa[kt][1] = Xw[(g + 8) * XLD + ((8 * kt + t) ^ (g << 2))];
    xa[kt][2] = Xw[g * XLD + ((8 * kt + 4 + t) ^ (g << 2))];
    xa[kt][3] = Xw[(g + 8) * XLD + ((8 * kt + 4 + t) ^ (g << 2))];
  }
  const uint32_t sfaX = sX[((lane & 1) << 3) + g];
  cpWait<0>();
  __syncthreads();
#pragma unroll
  for (int s = 1; s < NST; ++s) { if (s < nch) issue(s, s); cpCommit(); }
  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  for (int j = 0; j < nch; ++j) {
    if (j > 0) {
      cpWait<NST - 2>();
      __syncthreads();
      if (j + NST - 1 < nch) issue(j + NST - 1, (j + NST - 1) % NST);
      cpCommit();
    }
    if (!warpLive) continue;
    const int s = j % NST;
    const uint32_t S = sb + (uint32_t)(s * STG);
    const unsigned char* Sp = sm + s * STG;
    const uint32_t w1Base = S + (uint32_t)sw64(lane & 7, (lane >> 3) * 16);
    const uint32_t* s1a = reinterpret_cast<const uint32_t*>(Sp + OFF_S1A) + g * 4;
    const uint32_t* s1b = reinterpret_cast<const uint32_t*>(Sp + OFF_S1B) + g * 4;
    float hh[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float ha[4] = {0.f, 0.f, 0.f, 0.f}, hb[4] = {0.f, 0.f, 0.f, 0.f};
      const uint32_t wa = s1a[nt], wb = s1b[nt];
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        uint32_t fa[4], fb[4];
        ldsm4a(fa, w1Base + (uint32_t)(OFF_W1A + k2 * 2048 + nt * 512));
        ldsm4a(fb, w1Base + (uint32_t)(OFF_W1B + k2 * 2048 + nt * 512));
        if (k2 == 0) {
          mx8<0>(ha, xa[0], fa[0], fa[1], sfaX, wa); mx8<1>(ha, xa[1], fa[2], fa[3], sfaX, wa);
          mx8<0>(hb, xa[0], fb[0], fb[1], sfaX, wb); mx8<1>(hb, xa[1], fb[2], fb[3], sfaX, wb);
        } else {
          mx8<2>(ha, xa[2], fa[0], fa[1], sfaX, wa); mx8<3>(ha, xa[3], fa[2], fa[3], sfaX, wa);
          mx8<2>(hb, xa[2], fb[0], fb[1], sfaX, wb); mx8<3>(hb, xa[3], fb[2], fb[3], sfaX, wb);
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float v = ha[e]; hh[nt][e] = v * sigmT(v) * hb[e]; }
    }
    float mlo = 0.f, mhi = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      mlo = absMax(mlo, absMax(hh[nt][0], hh[nt][1]));
      mhi = absMax(mhi, absMax(hh[nt][2], hh[nt][3]));
    }
    mlo = absMax(mlo, __shfl_xor_sync(~0u, mlo, 1)); mlo = absMax(mlo, __shfl_xor_sync(~0u, mlo, 2));
    mhi = absMax(mhi, __shfl_xor_sync(~0u, mhi, 1)); mhi = absMax(mhi, __shfl_xor_sync(~0u, mhi, 2));
    if (__any_sync(~0u, !(isfinite(mlo) && isfinite(mhi))) && lane == 0 && ovf) atomicExch(ovf, 1u);
    const uint32_t clo = ue8m0Of(mlo), chi = ue8m0Of(mhi);
    const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
    uint32_t pa[4];
    pa[0] = e4x4(hh[0][0] * ilo, hh[0][1] * ilo, hh[1][0] * ilo, hh[1][1] * ilo);
    pa[1] = e4x4(hh[0][2] * ihi, hh[0][3] * ihi, hh[1][2] * ihi, hh[1][3] * ihi);
    pa[2] = e4x4(hh[2][0] * ilo, hh[2][1] * ilo, hh[3][0] * ilo, hh[3][1] * ilo);
    pa[3] = e4x4(hh[2][2] * ihi, hh[2][3] * ihi, hh[3][2] * ihi, hh[3][3] * ihi);
    const uint32_t sfaH = ((lane & 1) ? chi : clo) * 0x01010101u;
    const uint4 s2 = *reinterpret_cast<const uint4*>(Sp + OFF_S2 + g * 16);
    const uint32_t w2Base = S + OFF_W2 + (uint32_t)sw32((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) * 16);
#pragma unroll
    for (int ep = 0; ep < 8; ++ep) {
      uint32_t vb[4];
      ldsm4a(vb, w2Base + (uint32_t)(ep * 16 * 32));
      const uint32_t wq = ep < 2 ? s2.x : ep < 4 ? s2.y : ep < 6 ? s2.z : s2.w;
      if ((ep & 1) == 0) { mx8<0>(acc[2 * ep], pa, vb[0], vb[1], sfaH, wq); mx8<1>(acc[2 * ep + 1], pa, vb[2], vb[3], sfaH, wq); }
      else               { mx8<2>(acc[2 * ep], pa, vb[0], vb[1], sfaH, wq); mx8<3>(acc[2 * ep + 1], pa, vb[2], vb[3], sfaH, wq); }
    }
  }
  cpWait<0>();
  __syncthreads();
  if (!warpLive) return;
  // (NH: a warp's staging and its normed rows share a place of its own, so the epilogue needs no barrier)
  float* Ys = reinterpret_cast<float*>(sm + w * 16 * (NH ? LDX * 2 : YLD * 4));
  uint2 kept[NH ? 4 : 1][NH ? 4 : 1] = {};
  bool bad = false;
  // True 0-bank-conflict epilogue (r3-verifier #671):
  // Store: lane (g,t) writes float2 at (e8*8 + 2*t) ^ ((g&3)<<3) -> 4 consecutive g rows hit disjoint 8-bank blocks
  // (0..7, 8..15, 16..23, 24..31), so all 32 banks are hit once per half-warp (0 ST.64 conflicts!).
  // Load:  lane writes float4 at ((lane&7) ^ ((rl&3)<<1)) * 4 -> exact inverse, 16B aligned (0 LD.128 conflicts!).
#pragma unroll
  for (int q = 0; q < 4; ++q) {
#pragma unroll
    for (int e8 = 0; e8 < 4; ++e8) {
      const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
      *reinterpret_cast<float2*>(Ys + g * YLD + c) = make_float2(acc[q * 4 + e8][0], acc[q * 4 + e8][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * YLD + c) = make_float2(acc[q * 4 + e8][2], acc[q * 4 + e8][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
      const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
      const size_t row = row0 + rl;
      if (row < rows) {
        const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * YLD + clSw);
        const size_t at = row * C + q * 32 + cl;
        float4 v = pairLd4<PT>(xf, at);
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
        if constexpr (std::is_same_v<PT, float>) {
          *reinterpret_cast<float4*>(xf + at) = v;
          bad |= !(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w));
        } else {
          const P162 lo = f2p(v.x, v.y), hi = f2p(v.z, v.w);
          uint2 out;
          memcpy(&out.x, &lo, 4); memcpy(&out.y, &hi, 4);
          *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(xf) + at) = out;
          bad |= packedBad(out);
          if constexpr (NH > 0) kept[q][i] = out;
        }
      }
    }
    __syncwarp();
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  if constexpr (NH > 0) {
    // lnHeadsK<128, NH> (fusedtriangle.cuh) on the rows as stored, its sums in the same order: eight lanes a row, four rows at once
    static_assert(NH == HEADS && std::is_same_v<PT, P16>, "");
    half* Xh = reinterpret_cast<half*>(Ys);
    auto tree = [&](const float4& a) {
      float u[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
      for (int o = 4; o; o >>= 1)
#pragma unroll
        for (int k = 0; k < 4; ++k) u[k] += __shfl_xor_sync(~0u, u[k], o);
      return (u[0] + u[2]) + (u[1] + u[3]);
    };
    float4 sc[4], of[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      sc[q] = *reinterpret_cast<const float4*>(hd.scale + q * 32 + (lane & 7) * 4);
      of[q] = *reinterpret_cast<const float4*>(hd.offset + q * 32 + (lane & 7) * 4);
    }
    bool badHead = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float4 v[4], sum = {}, sq = {};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        P162 lo, hi; memcpy(&lo, &kept[q][i].x, 4); memcpy(&hi, &kept[q][i].y, 4);
        const float2 a = p2f(lo), b = p2f(hi);
        v[q] = make_float4(a.x, a.y, b.x, b.y);
        sum.x += a.x; sum.y += a.y; sum.z += b.x; sum.w += b.y;
      }
      const float mean = tree(sum) / C;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[q].x -= mean; v[q].y -= mean; v[q].z -= mean; v[q].w -= mean;
        sq.x = fmaf(v[q].x, v[q].x, sq.x); sq.y = fmaf(v[q].y, v[q].y, sq.y);
        sq.z = fmaf(v[q].z, v[q].z, sq.z); sq.w = fmaf(v[q].w, v[q].w, sq.w);
      }
      const float var = tree(sq) / C;
      const float inv = rsqrtf(var + 1e-5f);
      const bool live = row0 + i * 4 + (lane >> 3) < rows;
      badHead |= live && !(isfinite(mean) && isfinite(var));
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const half2 h[2] = {__floats2half2_rn(v[q].x * inv * sc[q].x + of[q].x, v[q].y * inv * sc[q].y + of[q].y),
                            __floats2half2_rn(v[q].z * inv * sc[q].z + of[q].z, v[q].w * inv * sc[q].w + of[q].w)};
        uint2 bits; memcpy(&bits, h, sizeof(bits));
        *reinterpret_cast<uint2*>(Xh + (i * 4 + (lane >> 3)) * LDX + q * 32 + (lane & 7) * 4) = bits;
        badHead |= live && packedBad<true>(bits);  // Xh is always FP16, including a BF16 pair track.
      }
    }
    if (__any_sync(~0u, badHead) && lane == 0 && ovf) atomicExch(ovf, 1u);
    __syncwarp();
    float ho[NH / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < C / 16; ++ks) {
      uint32_t a[4];
      ldsm4a(a, su(Xh + (lane & 15) * LDX + ks * 16 + (lane >> 4) * 8));
#pragma unroll
      for (int n2 = 0; n2 < NH / 16; ++n2) {
        uint32_t f[4];
        ldsm4t(f, sb + hw + (uint32_t)((ks * 16 + (lane & 15)) * LDH + n2 * 16 + (lane >> 4) * 8) * 2);
        mma16(ho[2 * n2], a, f[0], f[1]); mma16(ho[2 * n2 + 1], a, f[2], f[3]);
      }
    }
    __syncwarp();
    float* Os = reinterpret_cast<float*>(Xh);      // [NH][16 rows]
#pragma unroll
    for (int nt = 0; nt < NH / 8; ++nt) {
      const int h = nt * 8 + t * 2;
      Os[h * 16 + g] = ho[nt][0]; Os[(h + 1) * 16 + g] = ho[nt][1]; Os[h * 16 + g + 8] = ho[nt][2]; Os[(h + 1) * 16 + g + 8] = ho[nt][3];
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < NH * 4 / 32; ++it) {
      const int e = lane + it * 32, h = e >> 2, r4 = (e & 3) * 4;
      const size_t row = row0 + r4;
      if (row + 4 <= rows && !(rows & 3)) *reinterpret_cast<float4*>(hd.out + (size_t)h * rows + row) = *reinterpret_cast<const float4*>(Os + h * 16 + r4);
      else for (int k = 0; k < 4; ++k) if (row + k < rows) hd.out[(size_t)h * rows + row + k] = Os[h * 16 + r4 + k];
    }
  }
#else
  (void)hd; (void)xf; (void)lnScale; (void)lnOffset; (void)wimg; (void)rows; (void)I; (void)ovf;
#endif
}

__global__ void mx8TransPackWK(const half* __restrict__ W1, const half* __restrict__ W2, uint8_t* __restrict__ img, int I, unsigned* __restrict__ ovf) {
#if MX8TR12_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x), nch = I / NC;
  if (idx >= nch * 192) return;
  const int j = idx / 192, e = idx % 192;
  uint8_t* S = img + (size_t)j * STG;
  if (e < 64) {
    const int b = e >> 5, nl = e & 31, col = b * I + j * NC + nl;
    uint32_t word = 0;
    for (int kb = 0; kb < 4; ++kb) {
      // Unsigned half magnitudes sort Inf/NaN above every finite value, even in cached packs.
      uint32_t peak = 0;
      for (int k = kb * 32; k < kb * 32 + 32; ++k)
        peak = max(peak, (uint32_t)__half_as_ushort(W1[(size_t)k * 2 * I + col]) & 0x7fffu);
      const bool nf = peak >= 0x7c00u;
      if (nf && ovf) atomicExch(ovf, 1u);
      const uint32_t code = nf ? 0xffu : ue8m0Of(__half2float(__ushort_as_half((unsigned short)peak)));
      const float inv = nf ? __uint_as_float(0x7fc00000u) : ue8m0Inv(code);
      for (int k = kb * 32; k < kb * 32 + 32; ++k)
        S[(b ? OFF_W1B : OFF_W1A) + sw64(nl, k)] =
            (uint8_t)__nv_cvt_float_to_fp8(__half2float(W1[(size_t)k * 2 * I + col]) * inv, __NV_SATFINITE, __NV_E4M3);
      word |= code << (8 * kb);
    }
    reinterpret_cast<uint32_t*>(S + (b ? OFF_S1B : OFF_S1A))[(nl & 7) * 4 + (nl >> 3)] = word;
  } else {
    const int n = e - 64;
    // Unsigned half magnitudes sort Inf/NaN above every finite value, even in cached packs.
    uint32_t peak = 0;
    for (int k = 0; k < 32; ++k)
      peak = max(peak, (uint32_t)__half_as_ushort(W2[(size_t)(j * NC + permK(k)) * C + n]) & 0x7fffu);
    const bool nf = peak >= 0x7c00u;
    if (nf && ovf) atomicExch(ovf, 1u);
    const uint32_t code = nf ? 0xffu : ue8m0Of(__half2float(__ushort_as_half((unsigned short)peak)));
    const float inv = nf ? __uint_as_float(0x7fc00000u) : ue8m0Inv(code);
    for (int k = 0; k < 32; ++k)
      S[OFF_W2 + sw32(n, k)] =
          (uint8_t)__nv_cvt_float_to_fp8(__half2float(W2[(size_t)(j * NC + permK(k)) * C + n]) * inv, __NV_SATFINITE, __NV_E4M3);
    S[OFF_S2 + (n & 7) * 16 + (n >> 3)] = (uint8_t)code;
  }
#else
  (void)W1; (void)W2; (void)img; (void)I; (void)ovf;
#endif
}

static bool FAT_OK = false;      // (the same answer from every thread that asks)
bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8tr12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  auto fits = [](auto* k, size_t smem) {
    cudaFuncAttributes a{};
    return cudaFuncGetAttributes(&a, k) == cudaSuccess && cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess;
  };
  if (!fits(mx8Trans12K<P16, 0>, SMEM) || !fits(mx8Trans12K<float, 0>, SMEM)
#if LF_MXFP8_TRANS_HEADS
      || !fits(mx8Trans12K<P16, HEADS>, SMEM_H)
#endif
  ) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_MX8TR_WAVES
  FAT_OK = fits(mx8Trans12K<P16, 0, true>, fatSmem(16, false))
#if LF_MXFP8_TRANS_HEADS
           && fits(mx8Trans12K<P16, HEADS, true>, fatSmem(16, true) + C * LDH * 2)
#endif
      ;
  if (!FAT_OK) (void)cudaGetLastError();
#endif
  return true;
}

// A lone block's time is its sixteen weight chunks arriving in turn, whatever its warps, and two blocks on an SM slow each other. Between one
// block an SM and a full wave the 2 x 8 form doubles up some SMs and the launch waits on those, so there the rows go as one block an SM of
// just enough warps: {blocks, warps a block}, or {0, 0} where the 2 x 8 form stays. From two waves on it gains nothing. Timed on 70 SMs only
struct Wave { unsigned blocks = 0; int warps = 0; };
static Wave waveForm(size_t rows, int sms) {
  const size_t tiles = (rows + 15) / 16;
#if LF_MX8TR_WAVES_SM12
  const bool smOk = (sms < 114) || (sms >= 170);
#else
  const bool smOk = (sms < 114);
#endif
  if (!smOk || tiles <= (size_t)sms * WARPS || tiles > (size_t)sms * 16) return {};
  const int warps = (int)((tiles + sms - 1) / sms);
  return {(unsigned)((tiles + warps - 1) / warps), warps};
}

void packWeights(const half* W1, const half* W2, uint8_t* img, int I, cudaStream_t stream, unsigned* ovf) {
  const int n = (I / NC) * 192;
  mx8TransPackWK<<<(unsigned)((n + 127) / 128), 128, 0, stream>>>(W1, W2, img, I, ovf);
}

void launch(bool pairBf16, float* x, const float* lnScale, const float* lnOffset, const uint8_t* wimg,
            size_t rows, int I, unsigned* pvOvf, cudaStream_t stream, const Heads* heads) {
  if (rows == 0 || I <= 0) return;
  const unsigned grid = (unsigned)((rows + R - 1) / R);
  if (FAT_OK && pairBf16) {
    static thread_local int sms = 0;
    if (!sms) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev); }
    if (const Wave f = waveForm(rows, sms); f.warps) {
#if LF_MXFP8_TRANS_HEADS
      if (heads)
        mx8Trans12K<P16, HEADS, true><<<f.blocks, 32 * f.warps, fatSmem(f.warps, true) + C * LDH * 2, stream>>>(x, lnScale, lnOffset, wimg, rows, I, pvOvf, *heads);
      else
#endif
        mx8Trans12K<P16, 0, true><<<f.blocks, 32 * f.warps, fatSmem(f.warps, false), stream>>>(x, lnScale, lnOffset, wimg, rows, I, pvOvf, Heads{});
      return;
    }
  }
#if LF_MXFP8_TRANS_HEADS
  if (heads && pairBf16) {
    mx8Trans12K<P16, HEADS><<<grid, NTH, SMEM_H, stream>>>(x, lnScale, lnOffset, wimg, rows, I, pvOvf, *heads);
    return;
  }
#endif
  if (pairBf16)
    mx8Trans12K<P16, 0><<<grid, NTH, SMEM, stream>>>(x, lnScale, lnOffset, wimg, rows, I, pvOvf, Heads{});
  else
    mx8Trans12K<float, 0><<<grid, NTH, SMEM, stream>>>(x, lnScale, lnOffset, wimg, rows, I, pvOvf, Heads{});
}

#if LF_GOUT_MX8TR_SM12
#if !LF_PAIR_FP16
#if MX8TR12_DEV
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ldsm4p(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ void ldsm4tp(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; memcpy(&h, &u, 4); return h; }
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b); uint32_t u; memcpy(&u, &h, 4); return u;
}
__device__ __forceinline__ void q4Transpose(uint32_t (&w)[4], int lane) {
  const bool o1 = lane & 1, o2 = lane & 2;
  const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  const uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  const uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}
#ifndef LF_SWZ_BANK_FIX2
#define LF_SWZ_BANK_FIX2 0
#endif
__device__ __forceinline__ int sw128(int r, int c) { return r * 128 + (c ^ ((r & 7) << 3)); }
#if LF_SWZ_BANK_FIX2
__device__ __forceinline__ int sw16(int k, int c)  { return k * 16 + (c ^ (((k >> 2) & 1) << 3)); }
#else
__device__ __forceinline__ int sw16(int k, int c)  { return k * 16 + (c ^ ((k & 1) << 3)); }
#endif
// (c in steps of 4 or 8 halves: four neighbouring rows land on different banks for the 16 B and the 8 B accesses alike)
__device__ __forceinline__ int zsw(int r, int c)   { return r * 128 + (c ^ ((r & 1) << 5) ^ ((r & 2) << 3)); }
__device__ __forceinline__ float  ldGblF(const float* p)  { float  r; asm("ld.global.f32 %0, [%1];" : "=f"(r) : "l"(p)); return r; }
__device__ __forceinline__ float2 ldGblF2(const float* p) { float2 r; asm("ld.global.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p)); return r; }
__device__ __forceinline__ float4 ldGblF4(const float* p) { float4 r; asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p)); return r; }
__device__ __forceinline__ uint2  ldGblU2(const void* p)  { uint2  r; asm("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
__device__ __forceinline__ uint4  ldGblU4(const void* p)  { uint4  r; asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
#endif

// Fused GridCol Out (+ optional go12::GATE_OUT12 gate recompute) + MXFP8 SwiGLU pairTransition (+ optional NH=16 lnHeadsK).
// 48 KB SMEM (2 CTAs/SM = 16 warps/SM), 32x4 (rl x j) tile = 128 pairs/CTA, reuses mx8tr12::weights() wimg directly.
// 0-ULP bit-exact to stock go12::gridOutGK/gridOutK(tr=true) + mx8Trans12K<P16, NH> on BF16 pairs (C=128, I%32==0).
template <bool MAKE_GATE, int NH>
__global__ void __launch_bounds__(256, 2)
goutMx8Trans12K(const half* __restrict__ gathered, const half* __restrict__ Wout, const float* __restrict__ ob,
                const half* __restrict__ Wq, const float* __restrict__ goGamma, const float* __restrict__ goBeta, const float* __restrict__ qb,
                float* __restrict__ pairF,
                const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const uint8_t* __restrict__ wimg,
                int n, size_t r0Chunk, size_t rowsChunk, int I, unsigned* __restrict__ pvOvf,
                Heads hd) {
#if MX8TR12_DEV
  static_assert(NH == 0 || NH == HEADS, "NH must be 0 or 16");
  constexpr int KS = 8, RL_TILE = 32, J_TILE = 4;
  constexpr size_t ZBYTES = 32768u;
  constexpr size_t WSTG_OUT = 8192u;
  constexpr uint32_t SM_W1  = 32768u;
  constexpr uint32_t SM_S1A = SM_W1 + 8192u;
  constexpr uint32_t SM_S1B = SM_W1 + 8320u;
  constexpr uint32_t SM_W2  = SM_W1 + 8448u;
  constexpr uint32_t SM_S2  = SM_W2 + 4096u;
  static_assert(SM_S2 + 128u <= GOUT_SMEM && SM_W1 + C * LDH * 2 <= SM_W2, "48 KB SMEM budget");

  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t sb = su(smem);
  P16* const pair = reinterpret_cast<P16*>(pairF);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto idxOf = [&](int r, size_t& gIdx, size_t& pIdx) -> bool {
    const size_t rl = (size_t)blockIdx.x * RL_TILE + (unsigned)(r >> 2);
    const unsigned j = blockIdx.y * (unsigned)J_TILE + (unsigned)(r & 3);
    if (rl >= rowsChunk || j >= nu) { gIdx = 0; pIdx = 0; return false; }
    gIdx = rl * nu + j;
    pIdx = (size_t)j * nu + (r0Chunk + rl);
    return true;
  };

  auto WsStage = [&](int st) { return reinterpret_cast<half*>(smem + ZBYTES + (size_t)st * WSTG_OUT); };
  auto issueOut = [&](int nC, int st) {
    half* w = WsStage(st);
    const int k0 = tid >> 2, c0 = (tid & 3) * 8;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int kk = k0 + it * 64;
#if LF_SWZ_BANK_FIX2
      cpAsync16(w + kk * 32 + (c0 ^ (((kk >> 1) & 3) << 3)), Wout + (size_t)kk * C + nC * 32 + c0, true);
#else
      cpAsync16(w + kk * 32 + (c0 ^ ((kk & 3) << 3)), Wout + (size_t)kk * C + nC * 32 + c0, true);
#endif
    }
    cpCommit();
  };
  auto issueW1 = [&](int j) {
    uint32_t t; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    const uint8_t* src = wimg + (size_t)j * STG;
    cp16(sb + SM_W1 + t * 16u, src + OFF_W1A + (int)t * 16);
    cp16(sb + SM_W1 + 4096u + t * 16u, src + OFF_W1B + (int)t * 16);
    if (t < 16u) cp16(sb + SM_S1A + t * 16u, src + OFF_S1A + (int)t * 16);
    cpCommit();
  };
  auto issueW2 = [&](int j) {
    uint32_t t; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    const uint8_t* src = wimg + (size_t)j * STG;
    cp16(sb + SM_W2 + t * 16u, src + OFF_W2 + (int)t * 16);
    if (t < 8u) cp16(sb + SM_S2 + t * 16u, src + OFF_S2 + (int)t * 16);
    cpCommit();
  };

  P16* Zmid = reinterpret_cast<P16*>(smem);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  // Phase 0: MAKE_GATE (exact go12::gridOutGK) or load gathered into ga[KS][4]
  uint32_t ga[KS][4];
  if constexpr (MAKE_GATE) {
    auto WgStage16 = [&](int st) { return reinterpret_cast<half*>(smem + ZBYTES + (size_t)st * 4096u); };
    auto issueGate16 = [&](int ksG, int st) {
      half* w = WgStage16(st);
      const int kh = tid >> 1, ch = (tid & 1) * 8;
      cpAsync16(w + sw16(kh, ch), Wq + (size_t)kh * (4 * C) + 3 * C + ksG * 16 + ch, true);
      cpCommit();
    };
    half* Ls = reinterpret_cast<half*>(smem);
    issueGate16(0, 0);
// Keep sm_121 on the scalar gate-LN path: LN8_DEVICE adds a local-memory reload in the W1/W2 loop at 128 regs.
#if LN8_DEVICE && __CUDA_ARCH__ != 1210
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = warp * 16 + g + 8 * h;
      size_t gi, pi;
      const bool ok = idxOf(r, gi, pi);
      float4 v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint2 w = ok ? ldGblU2(pair + pi * C + tig * 4 + 16 * i) : make_uint2(0u, 0u);
        const float2 lo = p2f(*reinterpret_cast<const P162*>(&w.x)), hi = p2f(*reinterpret_cast<const P162*>(&w.y));
        v[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
      }
      auto tree = [&](float4* s) {
        float u[4] = { s[0].x + s[1].x, s[0].y + s[1].y, s[0].z + s[1].z, s[0].w + s[1].w };
#pragma unroll
        for (int o = 2; o; o >>= 1)
#pragma unroll
          for (int j = 0; j < 4; ++j) u[j] += __shfl_xor_sync(~0u, u[j], o);
        return (u[0] + u[2]) + (u[1] + u[3]);
      };
      float4 s[2] = { v[0], v[1] };
#pragma unroll
      for (int i = 2; i < 8; ++i) { float4& a = s[i & 1]; a.x += v[i].x; a.y += v[i].y; a.z += v[i].z; a.w += v[i].w; }
      const float mean = tree(s) / 128;
      float4 q[2] = {};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float4& a = q[i & 1];
        const float d0 = v[i].x - mean, d1 = v[i].y - mean, d2 = v[i].z - mean, d3 = v[i].w - mean;
        a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
      }
      const float inv = rsqrtf(tree(q) / 128 + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = tig * 4 + 16 * i;
        const float4 sci = ldGblF4(goGamma + c);
        const float4 ofi = ldGblF4(goBeta + c);
        const uint32_t ulo = packH2((v[i].x - mean) * inv * sci.x + ofi.x, (v[i].y - mean) * inv * sci.y + ofi.y);
        const uint32_t uhi = packH2((v[i].z - mean) * inv * sci.z + ofi.z, (v[i].w - mean) * inv * sci.w + ofi.w);
        *reinterpret_cast<uint2*>(Ls + sw128(r, c)) = make_uint2(ulo, uhi);
      }
    }
#else
    {
      float sc[4], of[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) { sc[k] = ldGblF(goGamma + lane + 32 * k); of[k] = ldGblF(goBeta + lane + 32 * k); }
      for (int r = 0; r < 16; ++r) {
        size_t gi, pi;
        const bool rok = idxOf(warp * 16 + r, gi, pi);
        float v[4], s = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          P16 raw = P16(0.f);
          if (rok) {
            uint16_t u;
            asm("ld.global.u16 %0, [%1];" : "=h"(u) : "l"(pair + pi * C + lane + 32 * k));
            raw = *reinterpret_cast<const P16*>(&u);
          }
          v[k] = __bfloat162float(raw);
          s += v[k];
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s / C;
        float q = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float d = v[k] - mean; q += d * d; }
#pragma unroll
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
        const float inv = rsqrtf(q / C + 1e-5f);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          Ls[sw128(warp * 16 + r, lane + 32 * k)] = __float2half((v[k] - mean) * inv * sc[k] + of[k]);
      }
    }
#endif
    cpWait<0>(); __syncthreads();

    auto gt = [](uint32_t v, float g0, float g1) {
      const float2 a = __half22float2(asH2(v)), f = __half22float2(__floats2half2_rn(g0, g1));
      return packH2(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y)));
    };
    uint4* const gaPark = reinterpret_cast<uint4*>(smem + ZBYTES + WSTG_OUT);
    uint4* const gaPark2 = reinterpret_cast<uint4*>(smem + ZBYTES);
    const int src0 = 4 * g + (tig >> 1), src1 = src0 + 2;
#pragma unroll
    for (int ksG = 0; ksG < 8; ++ksG) {
      if (ksG > 0) { cpWait<0>(); __syncthreads(); }
      if (ksG + 1 < 8) { issueGate16(ksG + 1, (ksG & 1) ^ 1); }
      else { gaPark2[tid] = make_uint4(ga[2][0], ga[2][1], ga[2][2], ga[2][3]); }
      const half* wg = WgStage16(ksG & 1);
      float acc[2][4] = {};
      uint32_t laCur[4], fb[2][4];
      ldsm4p(laCur, Ls + sw128(warp * 16 + (lane & 15), (lane >> 4) * 8));
      ldsm4tp(fb[0], wg + sw16(kl, cl));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) ldsm4tp(fb[cur ^ 1], wg + sw16((ks + 1) * 16 + kl, cl));
        mma16(acc[0], laCur, fb[cur][0], fb[cur][1]);
        mma16(acc[1], laCur, fb[cur][2], fb[cur][3]);
        if (ks + 1 < KS) ldsm4p(laCur, Ls + sw128(warp * 16 + (lane & 15), (ks + 1) * 16 + (lane >> 4) * 8));
      }
      size_t gi0, pi0, gi1, pi1;
      const bool ok0 = idxOf(warp * 16 + g,     gi0, pi0);
      const bool ok1 = idxOf(warp * 16 + g + 8, gi1, pi1);
      const int c4 = ksG * 16 + tig * 4;
      const uint2 gw0 = ok0 ? ldGblU2(gathered + gi0 * C + c4) : make_uint2(0u, 0u);
      const uint2 gw1 = ok1 ? ldGblU2(gathered + gi1 * C + c4) : make_uint2(0u, 0u);
      const uint32_t x00 = __shfl_sync(~0u, gw0.x, src0), x01 = __shfl_sync(~0u, gw0.y, src0);
      const uint32_t x02 = __shfl_sync(~0u, gw0.x, src1), x03 = __shfl_sync(~0u, gw0.y, src1);
      const uint32_t x10 = __shfl_sync(~0u, gw1.x, src0), x11 = __shfl_sync(~0u, gw1.y, src0);
      const uint32_t x12 = __shfl_sync(~0u, gw1.x, src1), x13 = __shfl_sync(~0u, gw1.y, src1);
      const uint32_t q0 = (tig & 1) ? x01 : x00, q1 = (tig & 1) ? x11 : x10;
      const uint32_t q2 = (tig & 1) ? x03 : x02, q3 = (tig & 1) ? x13 : x12;
      const int c0 = ksG * 16 + tig * 2;
      const float2 b0 = qb ? ldGblF2(qb + c0)     : make_float2(0.f, 0.f);
      const float2 b1 = qb ? ldGblF2(qb + c0 + 8) : make_float2(0.f, 0.f);
      const uint4 g4 = make_uint4(gt(q0, acc[0][0] + b0.x, acc[0][1] + b0.y),
                                  gt(q1, acc[0][2] + b0.x, acc[0][3] + b0.y),
                                  gt(q2, acc[1][0] + b1.x, acc[1][1] + b1.y),
                                  gt(q3, acc[1][2] + b1.x, acc[1][3] + b1.y));
      if (ksG < 2) gaPark[ksG * 256 + tid] = g4;
      else { ga[ksG][0] = g4.x; ga[ksG][1] = g4.y; ga[ksG][2] = g4.z; ga[ksG][3] = g4.w; }
    }
    const uint4 g0p = gaPark[tid], g1p = gaPark[256 + tid], g2p = gaPark2[tid];
    ga[0][0] = g0p.x; ga[0][1] = g0p.y; ga[0][2] = g0p.z; ga[0][3] = g0p.w;
    ga[1][0] = g1p.x; ga[1][1] = g1p.y; ga[1][2] = g1p.z; ga[1][3] = g1p.w;
    ga[2][0] = g2p.x; ga[2][1] = g2p.y; ga[2][2] = g2p.z; ga[2][3] = g2p.w;
    __syncthreads();
    issueOut(0, 0);
  } else {
    half* Gs = reinterpret_cast<half*>(smem);
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 16; size_t gi, pi;
      const bool ok = idxOf(r, gi, pi);
      cpAsync16(Gs + sw128(r, c0), gathered + gi * C + c0, ok);
    }
    issueOut(0, 0); cpWait<0>(); __syncthreads();
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4p(ga[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
    __syncthreads();
  }

  // Phase 1: GridCol Out -> Zmid [0..32 KB)
#pragma unroll 1
  for (int nC = 0; nC < 4; ++nC) {
    if (MAKE_GATE || nC > 0) { cpWait<0>(); __syncthreads(); }
    uint4 pw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t gi, pi;
      if (idxOf(warp * 16 + g + 8 * h, gi, pi)) pw[h] = ldGblU4(pair + pi * C + nC * 32 + tig * 8);
    }
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    const half* w = WsStage(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
#if LF_SWZ_BANK_FIX2
    ldsm4tp(fb[0], w + kl * 32 + (cl ^ (((kl >> 1) & 3) << 3)));
#else
    ldsm4tp(fb[0], w + kl * 32 + (cl ^ ((kl & 3) << 3)));
#endif
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) {
        const int nk = ((s + 1) >> 1) * 16 + kl, nc = ((s + 1) & 1) * 16 + cl;
#if LF_SWZ_BANK_FIX2
        ldsm4tp(fb[cur ^ 1], w + nk * 32 + (nc ^ (((nk >> 1) & 3) << 3)));
#else
        ldsm4tp(fb[cur ^ 1], w + nk * 32 + (nc ^ ((nk & 3) << 3)));
#endif
      }
      mma16(acc[m],     ga[s >> 1], fb[cur][0], fb[cur][1]);
      mma16(acc[m + 1], ga[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const int cBase = nC * 32 + tig * 8;
    float4 ob0, ob1;
    if (ob) { ob0 = ldGblF4(ob + cBase); ob1 = ldGblF4(ob + cBase + 4); }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      size_t gi, pi;
      if (!idxOf(warp * 16 + g + 8 * h, gi, pi)) continue;
      const uint32_t ps[4] = { pw[h].x, pw[h].y, pw[h].z, pw[h].w };
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
        if (ob) {                                        // (the bias goes to the product first, as in gridOutK)
          ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
          oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
        }
        const P162 b = f2p(v.x + ox, v.y + oy);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
      }
      *reinterpret_cast<uint4*>(Zmid + zsw(warp * 16 + g + 8 * h, cBase)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  __syncthreads();
  asm volatile("" ::: "memory");

  // Phase 1.5: Prefetch W1(0) while computing exact mx8Trans12K LN + per-32 UE8M0 from Zmid
  const int nch = I / NC;
  if (nch > 0) issueW1(0);

  uint32_t xa[4][4];
  uint32_t sfaX = 0x7F7F7F7Fu;
  {
    uint32_t sfaRow[2] = { 0x7F7F7F7Fu, 0x7F7F7F7Fu };
    bool badLn = false;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t gi, pi;
      const int r = warp * 16 + g + 8 * h;
      const bool ok = idxOf(r, gi, pi);
      float4 v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (ok) {
          const uint2 raw = *reinterpret_cast<const uint2*>(Zmid + zsw(r, 4 * tig + 16 * i));
          const float2 a = p2f(*reinterpret_cast<const P162*>(&raw.x)), b = p2f(*reinterpret_cast<const P162*>(&raw.y));
          v[i] = make_float4(a.x, a.y, b.x, b.y);
        } else {
          v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      auto tree32 = [&](const float* s) {
        float a = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
        a += __shfl_xor_sync(~0u, a, 2);
        return a + __shfl_xor_sync(~0u, a, 1);
      };
      float s[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) s[i] = (v[i].x + v[i].y) + (v[i].z + v[i].w);
      const float mean = tree32(s) * (1.f / 128.f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i].x -= mean; v[i].y -= mean; v[i].z -= mean; v[i].w -= mean;
        s[i] = (v[i].x * v[i].x + v[i].y * v[i].y) + (v[i].z * v[i].z + v[i].w * v[i].w);
      }
      const float var = tree32(s);
      if (ok) badLn |= !isfinite(var);
      const float rstd = rsqrtf(var * (1.f / 128.f) + 1e-5f);
      uint32_t sfWord = 0u;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int c0 = 32 * kb + 4 * tig, c1 = c0 + 16;
        const float4 sc0 = ldGblF4(lnScale + c0), of0 = ldGblF4(lnOffset + c0);
        const float4 sc1 = ldGblF4(lnScale + c1), of1 = ldGblF4(lnOffset + c1);
        const float4& u0 = v[2 * kb]; const float4& u1 = v[2 * kb + 1];
        const float y00 = u0.x * rstd * sc0.x + of0.x, y01 = u0.y * rstd * sc0.y + of0.y;
        const float y02 = u0.z * rstd * sc0.z + of0.z, y03 = u0.w * rstd * sc0.w + of0.w;
        const float y10 = u1.x * rstd * sc1.x + of1.x, y11 = u1.y * rstd * sc1.y + of1.y;
        const float y12 = u1.z * rstd * sc1.z + of1.z, y13 = u1.w * rstd * sc1.w + of1.w;
        float m = absMax(absMax(absMax(y00, y01), absMax(y02, y03)), absMax(absMax(y10, y11), absMax(y12, y13)));
        m = absMax(m, __shfl_xor_sync(~0u, m, 1));
        m = absMax(m, __shfl_xor_sync(~0u, m, 2));
        uint32_t code = 127u, q0 = 0u, q1 = 0u;
        if (ok) {
          badLn |= !isfinite(m);
          code = ue8m0Of(m);
          const float inv = ue8m0Inv(code);
          q0 = e4x4(y00 * inv, y01 * inv, y02 * inv, y03 * inv);
          q1 = e4x4(y10 * inv, y11 * inv, y12 * inv, y13 * inv);
        }
        xa[kb][0 + h] = q0; xa[kb][2 + h] = q1;
        sfWord |= (code << (8 * kb));
      }
      sfaRow[h] = sfWord;
    }
    if (__any_sync(~0u, badLn) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
    sfaX = (lane & 1) ? sfaRow[1] : sfaRow[0];
  }
  asm volatile("" ::: "memory");

  // Phase 2: MXFP8 Transition (W1 ping-ponged against W2 inside [32..48 KB))
  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

  for (int j = 0; j < nch; ++j) {
    cpWait<0>(); __syncthreads();
    issueW2(j);
    uint32_t pa[4];
    uint32_t sfaH;
    {
      uint32_t tid2;
      asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid2));
      const int ln2 = (int)(tid2 & 31u), g2 = ln2 >> 2;
      const uint32_t w1Base = sb + SM_W1 + (uint32_t)sw64(ln2 & 7, (ln2 >> 3) * 16);
      float hh[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float ha[4] = {0.f, 0.f, 0.f, 0.f}, hb[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t wa = reinterpret_cast<const uint32_t*>(smem + SM_S1A)[g2 * 4 + nt];
        const uint32_t wb = reinterpret_cast<const uint32_t*>(smem + SM_S1B)[g2 * 4 + nt];
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          uint32_t f[4];
          ldsm4a(f, w1Base + (uint32_t)(k2 * 2048 + nt * 512));
          if (k2 == 0) { mx8<0>(ha, xa[0], f[0], f[1], sfaX, wa); mx8<1>(ha, xa[1], f[2], f[3], sfaX, wa); }
          else         { mx8<2>(ha, xa[2], f[0], f[1], sfaX, wa); mx8<3>(ha, xa[3], f[2], f[3], sfaX, wa); }
          ldsm4a(f, w1Base + (uint32_t)(4096 + k2 * 2048 + nt * 512));
          if (k2 == 0) { mx8<0>(hb, xa[0], f[0], f[1], sfaX, wb); mx8<1>(hb, xa[1], f[2], f[3], sfaX, wb); }
          else         { mx8<2>(hb, xa[2], f[0], f[1], sfaX, wb); mx8<3>(hb, xa[3], f[2], f[3], sfaX, wb); }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float v = ha[e]; hh[nt][e] = v * sigmT(v) * hb[e]; }
      }
      float mlo = 0.f, mhi = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        mlo = absMax(mlo, absMax(hh[nt][0], hh[nt][1]));
        mhi = absMax(mhi, absMax(hh[nt][2], hh[nt][3]));
      }
      mlo = absMax(mlo, __shfl_xor_sync(~0u, mlo, 1)); mlo = absMax(mlo, __shfl_xor_sync(~0u, mlo, 2));
      mhi = absMax(mhi, __shfl_xor_sync(~0u, mhi, 1)); mhi = absMax(mhi, __shfl_xor_sync(~0u, mhi, 2));
      if (__any_sync(~0u, !(isfinite(mlo) && isfinite(mhi))) && ln2 == 0 && pvOvf) atomicExch(pvOvf, 1u);
      const uint32_t clo = ue8m0Of(mlo), chi = ue8m0Of(mhi);
      const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
      pa[0] = e4x4(hh[0][0] * ilo, hh[0][1] * ilo, hh[1][0] * ilo, hh[1][1] * ilo);
      pa[1] = e4x4(hh[0][2] * ihi, hh[0][3] * ihi, hh[1][2] * ihi, hh[1][3] * ihi);
      pa[2] = e4x4(hh[2][0] * ilo, hh[2][1] * ilo, hh[3][0] * ilo, hh[3][1] * ilo);
      pa[3] = e4x4(hh[2][2] * ihi, hh[2][3] * ihi, hh[3][2] * ihi, hh[3][3] * ihi);
      sfaH = ((ln2 & 1) ? chi : clo) * 0x01010101u;
    }

    cpWait<0>(); __syncthreads();
    if (j + 1 < nch) issueW1(j + 1);

    {
      uint32_t tid3;
      asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid3));
      const int ln3 = (int)(tid3 & 31u), g3 = ln3 >> 2;
      const uint32_t w2Base = sb + SM_W2 + (uint32_t)sw32((ln3 & 7) + ((ln3 >> 4) << 3), ((ln3 >> 3) & 1) * 16);
      const uint4 s2 = *reinterpret_cast<const uint4*>(smem + SM_S2 + g3 * 16);
#pragma unroll
      for (int ep = 0; ep < 8; ++ep) {
        uint32_t vb[4];
        ldsm4a(vb, w2Base + (uint32_t)(ep * 16 * 32));
        const uint32_t wq = ep < 2 ? s2.x : ep < 4 ? s2.y : ep < 6 ? s2.z : s2.w;
        if ((ep & 1) == 0) { mx8<0>(acc[2 * ep], pa, vb[0], vb[1], sfaH, wq); mx8<1>(acc[2 * ep + 1], pa, vb[2], vb[3], sfaH, wq); }
        else               { mx8<2>(acc[2 * ep], pa, vb[0], vb[1], sfaH, wq); mx8<3>(acc[2 * ep + 1], pa, vb[2], vb[3], sfaH, wq); }
      }
    }
  }
  asm volatile("" ::: "memory");

  // Phase 3: Register q4Transpose epilogue -> pair += acc, update Zmid if NH > 0
  // Re-read tid.x here so tid/warp/lane/g/tig/kl/cl are not held live across Phase 2's 64-reg acc[16][4] loop (0 B spills!).
  uint32_t tidE;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidE));
  if constexpr (NH > 0) {
    half* Hs = reinterpret_cast<half*>(smem + SM_W1);
    cpAsync16(Hs + (int)(tidE >> 1) * LDH + (int)(tidE & 1u) * 8, hd.w + (size_t)(tidE >> 1) * 16 + (int)(tidE & 1u) * 8, true);
    cpCommit();
  }
  const int warpE = (int)(tidE >> 5), laneE = (int)(tidE & 31u), gE = laneE >> 2, tigE = laneE & 3;
  bool badOut = false;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int cBase = q * 32 + tigE * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[q * 4 + s][2 * h + e]);
        q4Transpose(ov[e], laneE);
      }
      size_t gi, pi;
      if (!idxOf(warpE * 16 + gE + 8 * h, gi, pi)) continue;
      const int zOff = zsw(warpE * 16 + gE + 8 * h, cBase);
      const uint4 zw = *reinterpret_cast<const uint4*>(Zmid + zOff);
      const uint32_t zs[4] = { zw.x, zw.y, zw.z, zw.w };
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 zv = p2f(*reinterpret_cast<const P162*>(&zs[s]));
        const P162 b = f2p(zv.x + __uint_as_float(ov[0][s]), zv.y + __uint_as_float(ov[1][s]));
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
      }
      const uint4 out4 = make_uint4(o[0], o[1], o[2], o[3]);
      badOut |= packedBad(make_uint2(o[0], o[1])) | packedBad(make_uint2(o[2], o[3]));
      *reinterpret_cast<uint4*>(pair + pi * C + cBase) = out4;
      if constexpr (NH > 0) *reinterpret_cast<uint4*>(Zmid + zOff) = out4;
    }
  }
  if (__any_sync(~0u, badOut) && laneE == 0 && pvOvf) atomicExch(pvOvf, 1u);

  // Phase 4 (optional NH == 16): Exact mx8Trans12K NH=16 lnHeadsK reduction order off Zmid SMEM
  if constexpr (NH > 0) {
    asm volatile("" ::: "memory");
    __syncwarp();
    uint32_t tid4;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid4));
    const int warp4 = (int)(tid4 >> 5), lane4 = (int)(tid4 & 31u), g4 = lane4 >> 2, tig4 = lane4 & 3;
    const int klE = ((lane4 >> 3) & 1) * 8 + (lane4 & 7), clE = (lane4 >> 4) * 8;
    auto reduceMx8H = [&](float (&u)[8]) {
#pragma unroll
      for (int k = 0; k < 8; ++k) u[k] += __shfl_xor_sync(~0u, u[k], 2);
#pragma unroll
      for (int k = 0; k < 8; ++k) u[k] += __shfl_xor_sync(~0u, u[k], 1);
      const float v[4] = { u[0] + u[4], u[1] + u[5], u[2] + u[6], u[3] + u[7] };
      return (v[0] + v[2]) + (v[1] + v[3]);
    };
    float4 sc0[4], sc1[4], of0[4], of1[4];
#pragma unroll
    for (int nC = 0; nC < 4; ++nC) {
      const int cBase = nC * 32 + tig4 * 8;
      sc0[nC] = ldGblF4(hd.scale + cBase);  sc1[nC] = ldGblF4(hd.scale + cBase + 4);
      of0[nC] = ldGblF4(hd.offset + cBase); of1[nC] = ldGblF4(hd.offset + cBase + 4);
    }
    uint32_t xaH[KS][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t gi, pi;
      const int r = warp4 * 16 + g4 + 8 * h;
      const bool live = idxOf(r, gi, pi);
      float2 vf[4][4];
      float su[8] = {};
#pragma unroll
      for (int nC = 0; nC < 4; ++nC) {
        const uint4 zw = live ? *reinterpret_cast<const uint4*>(Zmid + zsw(r, nC * 32 + tig4 * 8)) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t zs[4] = { zw.x, zw.y, zw.z, zw.w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          vf[nC][s] = p2f(*reinterpret_cast<const P162*>(&zs[s]));
          su[2 * s] += vf[nC][s].x; su[2 * s + 1] += vf[nC][s].y;
        }
      }
      const float mn = reduceMx8H(su) / C;
      float qu[8] = {};
#pragma unroll
      for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          vf[nC][s].x -= mn; vf[nC][s].y -= mn;
          qu[2 * s]     = fmaf(vf[nC][s].x, vf[nC][s].x, qu[2 * s]);
          qu[2 * s + 1] = fmaf(vf[nC][s].y, vf[nC][s].y, qu[2 * s + 1]);
        }
      }
      const float inv = rsqrtf(reduceMx8H(qu) / C + 1e-5f);
#pragma unroll
      for (int nC = 0; nC < 4; ++nC) {
        uint32_t hR[4];
        hR[0] = live ? packH2(vf[nC][0].x * inv * sc0[nC].x + of0[nC].x, vf[nC][0].y * inv * sc0[nC].y + of0[nC].y) : 0u;
        hR[1] = live ? packH2(vf[nC][1].x * inv * sc0[nC].z + of0[nC].z, vf[nC][1].y * inv * sc0[nC].w + of0[nC].w) : 0u;
        hR[2] = live ? packH2(vf[nC][2].x * inv * sc1[nC].x + of1[nC].x, vf[nC][2].y * inv * sc1[nC].y + of1[nC].y) : 0u;
        hR[3] = live ? packH2(vf[nC][3].x * inv * sc1[nC].z + of1[nC].z, vf[nC][3].y * inv * sc1[nC].w + of1[nC].w) : 0u;
        q4Transpose(hR, lane4);
        xaH[2 * nC][0 + h]     = hR[0];
        xaH[2 * nC][2 + h]     = hR[1];
        xaH[2 * nC + 1][0 + h] = hR[2];
        xaH[2 * nC + 1][2 + h] = hR[3];
      }
    }
    cpWait<0>(); __syncthreads();
    const half* Hs = reinterpret_cast<const half*>(smem + SM_W1);
    float ho[2][4] = {};
    uint32_t fh[2][4];
    ldsm4tp(fh[0], Hs + klE * LDH + clE);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4tp(fh[cur ^ 1], Hs + ((ks + 1) * 16 + klE) * LDH + clE);
      mma16(ho[0], xaH[ks], fh[cur][0], fh[cur][1]);
      mma16(ho[1], xaH[ks], fh[cur][2], fh[cur][3]);
    }
    float* Os = reinterpret_cast<float*>(smem); // [16 heads][4 j_loc][36 rl_loc] = 9,216 B (16B-aligned per 4-float chunk)
    const int r0w = warp4 * 16 + g4, r1w = r0w + 8;
    const int rl0 = r0w >> 2, j0l = r0w & 3, rl1 = r1w >> 2, j1l = r1w & 3;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int h0 = nt * 8 + tig4 * 2;
      Os[(h0 * 4 + j0l) * 36 + rl0]       = ho[nt][0];
      Os[((h0 + 1) * 4 + j0l) * 36 + rl0] = ho[nt][1];
      Os[(h0 * 4 + j1l) * 36 + rl1]       = ho[nt][2];
      Os[((h0 + 1) * 4 + j1l) * 36 + rl1] = ho[nt][3];
    }
    __syncthreads();
    uint32_t tidW;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidW));
    const int warpW = (int)(tidW >> 5), laneW = (int)(tidW & 31u);
    const size_t totalRows = (size_t)nu * nu;
    const bool vecOk = ((nu & 3u) == 0u) && ((r0Chunk & 3u) == 0u) && ((((uintptr_t)hd.out) & 15u) == 0u);
    if (vecOk) {
      const int rl4 = (laneW & 7) * 4;
      const int sub = laneW >> 3;
      const size_t rl = (size_t)blockIdx.x * RL_TILE + (unsigned)rl4;
      const size_t iGlob = r0Chunk + rl;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = (it * 8 + warpW) * 4 + sub;
        const int hd_i = idx >> 2, j_loc = idx & 3;
        const unsigned jGlob = blockIdx.y * (unsigned)J_TILE + (unsigned)j_loc;
        if (jGlob < nu) {
          if (rl + 4 <= rowsChunk) {
            *reinterpret_cast<float4*>(hd.out + (size_t)hd_i * totalRows + (size_t)jGlob * nu + iGlob) =
                *reinterpret_cast<const float4*>(Os + (hd_i * 4 + j_loc) * 36 + rl4);
          } else {
            for (int k = 0; k < 4; ++k)
              if (rl + k < rowsChunk) hd.out[(size_t)hd_i * totalRows + (size_t)jGlob * nu + iGlob + k] = Os[(hd_i * 4 + j_loc) * 36 + rl4 + k];
          }
        }
      }
    } else {
      const int rl_loc = laneW;
      const size_t rl = (size_t)blockIdx.x * RL_TILE + (unsigned)rl_loc;
      if (rl < rowsChunk) {
        const size_t iGlob = r0Chunk + rl;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
          const int idx = it * 8 + warpW;
          const int hd_i = idx >> 2, j_loc = idx & 3;
          const unsigned jGlob = blockIdx.y * (unsigned)J_TILE + (unsigned)j_loc;
          if (jGlob < nu) hd.out[(size_t)hd_i * totalRows + (size_t)jGlob * nu + iGlob] = Os[(hd_i * 4 + j_loc) * 36 + rl_loc];
        }
      }
    }
  }
#else
  (void)gathered; (void)Wout; (void)ob; (void)Wq; (void)goGamma; (void)goBeta; (void)qb;
  (void)pairF; (void)lnScale; (void)lnOffset; (void)wimg;
  (void)n; (void)r0Chunk; (void)rowsChunk; (void)I; (void)pvOvf; (void)hd;
#endif
}

bool readyGout() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8tr12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  auto fits = [](auto* k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if ((a.ptxVersion == 120 || a.ptxVersion == 121) &&
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GOUT_SMEM) == cudaSuccess) {
      return true;
    }
    (void)cudaGetLastError();
    return false;
  };
  return fits(goutMx8Trans12K<false, 0>) && fits(goutMx8Trans12K<true, 0>)
#if LF_GOUT_MX8TR_HEADS_SM12
         && fits(goutMx8Trans12K<false, HEADS>) && fits(goutMx8Trans12K<true, HEADS>)
#endif
      ;
}

void launchGout(bool makeGate,
                const half* gathered, const half* Wout, const float* ob,
                const half* Wq, const float* goGamma, const float* goBeta, const float* qb,
                float* pair, const float* lnScale, const float* lnOffset,
                const uint8_t* wimg,
                int n, size_t r0Chunk, size_t rowsChunk, int I, unsigned* pvOvf,
                const Heads* heads, cudaStream_t stream) {
  if (rowsChunk == 0 || n <= 0 || I <= 0 || (I % NC) != 0) return;
  const dim3 grid((unsigned)((rowsChunk + 31) / 32), (unsigned)((n + 3) / 4));
  const Heads hd = heads ? *heads : Heads{};
  auto go = [&](auto* k) {
    k<<<grid, 256, GOUT_SMEM, stream>>>(gathered, Wout, ob, Wq, goGamma, goBeta, qb,
                                        pair, lnScale, lnOffset, wimg,
                                        n, r0Chunk, rowsChunk, I, pvOvf, hd);
  };
#if LF_GOUT_MX8TR_HEADS_SM12
  if (hd.out) {
    if (makeGate) go(goutMx8Trans12K<true, HEADS>);
    else          go(goutMx8Trans12K<false, HEADS>);
    return;
  }
#endif
  if (makeGate) go(goutMx8Trans12K<true, 0>);
  else          go(goutMx8Trans12K<false, 0>);
}
#else
bool readyGout() { return false; }
void launchGout(bool, const half*, const half*, const float*, const half*, const float*, const float*, const float*,
                float*, const float*, const float*, const uint8_t*, int, size_t, size_t, int, unsigned*,
                const Heads*, cudaStream_t) {}
#endif  // !LF_PAIR_FP16
#endif  // LF_GOUT_MX8TR_SM12
}  // namespace mx8tr12
#endif
