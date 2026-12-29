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
__device__ __forceinline__ bool packedBad(uint2 v) {
  constexpr uint32_t expMask = LF_PAIR_FP16 ? 0x7c007c00u : 0x7f807f80u;
  constexpr uint32_t step = LF_PAIR_FP16 ? 0x04000400u : 0x00800080u;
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
      const float inv = rsqrtf(tree(sq) / C + 1e-5f);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const half2 h[2] = {__floats2half2_rn(v[q].x * inv * sc[q].x + of[q].x, v[q].y * inv * sc[q].y + of[q].y),
                            __floats2half2_rn(v[q].z * inv * sc[q].z + of[q].z, v[q].w * inv * sc[q].w + of[q].w)};
        *reinterpret_cast<uint2*>(Xh + (i * 4 + (lane >> 3)) * LDX + q * 32 + (lane & 7) * 4) = *reinterpret_cast<const uint2*>(h);
      }
    }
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

__global__ void mx8TransPackWK(const half* __restrict__ W1, const half* __restrict__ W2, uint8_t* __restrict__ img, int I) {
#if MX8TR12_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x), nch = I / NC;
  if (idx >= nch * 192) return;
  const int j = idx / 192, e = idx % 192;
  uint8_t* S = img + (size_t)j * STG;
  if (e < 64) {
    const int b = e >> 5, nl = e & 31, col = b * I + j * NC + nl;
    uint32_t word = 0;
    for (int kb = 0; kb < 4; ++kb) {
      float am = 0.f;
      for (int k = kb * 32; k < kb * 32 + 32; ++k) am = fmaxf(am, fabsf(__half2float(W1[(size_t)k * 2 * I + col])));
      const uint32_t code = ue8m0Of(am); const float inv = ue8m0Inv(code);
      for (int k = kb * 32; k < kb * 32 + 32; ++k)
        S[(b ? OFF_W1B : OFF_W1A) + sw64(nl, k)] =
            (uint8_t)__nv_cvt_float_to_fp8(__half2float(W1[(size_t)k * 2 * I + col]) * inv, __NV_SATFINITE, __NV_E4M3);
      word |= code << (8 * kb);
    }
    reinterpret_cast<uint32_t*>(S + (b ? OFF_S1B : OFF_S1A))[(nl & 7) * 4 + (nl >> 3)] = word;
  } else {
    const int n = e - 64;
    float am = 0.f;
    for (int k = 0; k < 32; ++k) am = fmaxf(am, fabsf(__half2float(W2[(size_t)(j * NC + permK(k)) * C + n])));
    const uint32_t code = ue8m0Of(am); const float inv = ue8m0Inv(code);
    for (int k = 0; k < 32; ++k)
      S[OFF_W2 + sw32(n, k)] =
          (uint8_t)__nv_cvt_float_to_fp8(__half2float(W2[(size_t)(j * NC + permK(k)) * C + n]) * inv, __NV_SATFINITE, __NV_E4M3);
    S[OFF_S2 + (n & 7) * 16 + (n >> 3)] = (uint8_t)code;
  }
#else
  (void)W1; (void)W2; (void)img; (void)I;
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

void packWeights(const half* W1, const half* W2, uint8_t* img, int I, cudaStream_t stream) {
  const int n = (I / NC) * 192;
  mx8TransPackWK<<<(unsigned)((n + 127) / 128), 128, 0, stream>>>(W1, W2, img, I);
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
}  // namespace mx8tr12
#endif
