// gout_trans8h_ada_tu.cu - Ada (sm_89) & Blackwell (sm_120 / sm_121) 0-ULP bit-exact fused GridCol Out + PairTransition8h.
// Guarded strictly by #if LF_GOUT_TRANS8H_ADA || LF_GOUT_TRANS8H_SM12 (empty TU when both 0) and device bodies guarded by
// target arch && CUDA >= 12.8 so multi-arch builds (sm_75,80,86,89,90a,100a,120a,121a) and CUDA 12.4 stay 100% clean.
#include "gout_trans8h_ada.h"
#if LF_GOUT_TRANS8H_ADA || LF_GOUT_TRANS8H_SM12
#include <cuda_bf16.h>
#if LF_GOUT_TRANS8H_SM12
#include "ln8.cuh"
#endif

namespace gout_trans8h_ada {

#if LF_GOUT_TRANS8H_ADA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
#define GOUT_T8H_ADA_DEV 1
#else
#define GOUT_T8H_ADA_DEV 0
#endif

#if LF_GOUT_TRANS8H_SM12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
#define GOUT_T8H_SM12_DEV 1
#else
#define GOUT_T8H_SM12_DEV 0
#endif

#if GOUT_T8H_ADA_DEV || GOUT_T8H_SM12_DEV
using P16  = __nv_bfloat16;
using P162 = __nv_bfloat162;
using F8   = __nv_fp8_e4m3;

__device__ __forceinline__ float2 p2f(P162 v) { return __bfloat1622float2(v); }
__device__ __forceinline__ P162 f2p(float a, float b) { return __floats2bfloat162_rn(a, b); }
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool ok) {
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t swigluH2(uint32_t a, uint32_t b, __half2 hsa, __half2 hsb) {
  const __half2 h05 = __float2half2_rn(0.5f);
  const __half2 va = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&a), hsa), hsb);
  const __half2 vb = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&b), hsa), hsb);
  const __half2 vx = __hmul2(va, h05);
  uint32_t t;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(*reinterpret_cast<const uint32_t*>(&vx)));
  const __half2 sig = __hfma2(h05, *reinterpret_cast<const __half2*>(&t), h05);
  const __half2 res = __hmul2(__hmul2(va, sig), vb);
  return *reinterpret_cast<const uint32_t*>(&res);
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
__device__ __forceinline__ int sw128(int r, int c) { return r * 128 + (c ^ ((r & 7) << 3)); }
// XOR swizzle eliminating shared memory bank conflicts on 16B Zmid reads/writes on Ada sm_89.
__device__ __forceinline__ int zswAda(int r, int c) { return r * 128 + (c ^ (((r & 1) << 5) | ((r & 2) << 3))); }
__device__ __forceinline__ int swx8(int r, int c)  { return r * 128 + ((((c >> 4) ^ (r & 7)) << 4) | (c & 15)); }
__device__ __forceinline__ int w2h(int k, int c)   { return k * 128 + (c ^ ((k & 7) << 3)); }
__device__ __forceinline__ bool badH2(uint32_t u)  { return ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u); }
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
#ifndef LF_SWZ64_BANK_FIX
#define LF_SWZ64_BANK_FIX 1
#endif
#if LF_SWZ64_BANK_FIX
#define GOUT_T8H_WOUT_SW32(k, c) ((k) * 32 + ((c) ^ ((((k) >> 1) & 3) << 3)))
#else
#define GOUT_T8H_WOUT_SW32(k, c) ((k) * 32 + ((c) ^ (((k) & 3) << 3)))
#endif
#endif

#if GOUT_T8H_SM12_DEV
// Coherent global loads (no ld.global.nc / .CONSTANT RO cache hazard under PDL)
__device__ __forceinline__ float ldGblF(const float* p) {
  float r;
  asm("ld.global.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ float2 ldGblF2(const float* p) {
  float2 r;
  asm("ld.global.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ float4 ldGblF4(const float* p) {
  float4 r;
  asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint2 ldGblU2(const void* p) {
  uint2 r;
  asm("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldGblU4(const void* p) {
  uint4 r;
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
// 0-bank-conflict Zmid swizzle for STS.128, LDS.64 (LN8), and LDS.128
__device__ __forceinline__ int zsw(int r, int c) { return r * 128 + (c ^ (((r & 1) << 5) | ((r & 2) << 3))); }
// 0-bank-conflict 4 KB [128][16] half stage swizzle for ldsm4t
__device__ __forceinline__ int sw16(int k, int c) {
  return ((k >> 2) << 6) + (((((k & 3) << 1) | (c >> 3)) ^ ((k >> 2) & 7)) << 3);
}
#endif

#if LF_GOUT_TRANS8H_ADA
template <int NH>
__global__ void __launch_bounds__(256, 2)
goutTrans8hAdaK(const half* __restrict__ gathered, const half* __restrict__ Wout, const float* __restrict__ ob,
                float* __restrict__ pairF,
                const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const __nv_fp8_e4m3* __restrict__ W1t, const half* __restrict__ W2h,
                int n, size_t r0Chunk, size_t rowsChunk, int I, float s1, unsigned* __restrict__ pvOvf
#if LF_GOUT_TRANS8H_HEADS_ADA
                , const float* __restrict__ hScale, const float* __restrict__ hOffset,
                const half* __restrict__ Wh, float* __restrict__ hOut
#endif
                ) {
#if GOUT_T8H_ADA_DEV
  static_assert(NH == 0 || NH == 16, "goutTrans8hAdaK supports NH == 0 or NH == 16");
  constexpr int C = 128, NC = 16, WARPS = 8, KS = 8, R = 16 * WARPS, RL_TILE = R / 8, LDH = 24;
  constexpr size_t ZBYTES = (size_t)R * C * 2;                       // 32,768 B
  constexpr size_t WSTG   = (size_t)2 * NC * C + (size_t)NC * C * 2; //  8,192 B
  static_assert(ZBYTES + 2 * WSTG == SMEM, "exact 48 KB SMEM for 2 blk/SM");
  static_assert((size_t)C * LDH * 2 <= WSTG && (size_t)16 * 8 * 17 * 4 <= ZBYTES, "NH=16 Wh and Os fit dead SMEM");
  extern __shared__ __align__(16) unsigned char smem[];
  P16* const pair = reinterpret_cast<P16*>(pairF);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto idxOf = [&](int r, size_t& gIdx, size_t& pIdx) -> bool {
    const size_t rl = (size_t)blockIdx.y * RL_TILE + (unsigned)(r >> 3);
    const unsigned j = blockIdx.x * 8u + (unsigned)(r & 7);
    if (rl >= rowsChunk || j >= nu) { gIdx = 0; pIdx = 0; return false; }
    gIdx = rl * nu + j;
    pIdx = (size_t)j * nu + (r0Chunk + rl);
    return true;
  };

  half* Gs = reinterpret_cast<half*>(smem);
  auto WsOut = [&](int st) { return reinterpret_cast<half*>(smem + ZBYTES + (size_t)st * WSTG); };
  auto issueOut = [&](int nC, int st) {
    half* w = WsOut(st);
    const int k0 = tid >> 2, c0 = (tid & 3) * 8;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int kk = k0 + it * 64;
      cpAsync16(w + GOUT_T8H_WOUT_SW32(kk, c0), Wout + (size_t)kk * C + nC * 32 + c0, true);
    }
    cpCommit();
  };
  auto issueTr = [&](int c, int st) {
    unsigned char* S = smem + ZBYTES + (size_t)st * WSTG;
    half* S2 = reinterpret_cast<half*>(S + 2 * NC * C);
    // Zero-divergence exact 2 cp.async/thread: warps 0..3 -> W1a, warps 4..7 -> W1b; all 8 warps -> W2
    const int u1 = tid & 127, nn = u1 >> 3, col1 = (u1 & 7) * 16;
    const int isB = tid >> 7;
    cpAsync16(S + isB * (NC * C) + swx8(nn, col1),
              W1t + ((size_t)isB * I + (size_t)c * NC + nn) * C + col1, true);
    const int kk = tid >> 4, col2 = (tid & 15) * 8;
    cpAsync16(S2 + w2h(kk, col2), W2h + ((size_t)c * NC + kk) * C + col2, true);
    cpCommit();
  };
#if LF_GOUT_TRANS8H_HEADS_ADA
  auto issueHeads = [&](int st) {
    half* Hs = WsOut(st);
    const int kh = tid >> 1, ch = (tid & 1) * 8;
    cpAsync16(Hs + kh * LDH + ch, Wh + (size_t)kh * 16 + ch, true);
    cpCommit();
  };
#endif

  // Prologue: load Gs [128][128] + Wout(0)
  {
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 16;
      size_t gi, pi;
      const bool ok = idxOf(r, gi, pi);
      cpAsync16(Gs + sw128(r, c0), gathered + gi * C + c0, ok);
    }
  }
  issueOut(0, 0);
  cpWait<0>(); __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
  __syncthreads(); // Gs [0..32 KB) is now free for Zmid

  P16* Zmid = reinterpret_cast<P16*>(smem);
  size_t gIdx[2], pIdx[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) live[h] = idxOf(warp * 16 + g + 8 * h, gIdx[h], pIdx[h]);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  // Phase 1: GridCol Out -> Zmid in SMEM (4 chunks of 32 columns)
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (live[h]) pw[h] = *reinterpret_cast<const uint4*>(pair + pIdx[h] * C + nC * 32 + tig * 8);
    if (nC > 0) { cpWait<0>(); __syncthreads(); }
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueTr(0, 0); // overlaps Transition stage 0 load behind Wout(3)
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + GOUT_T8H_WOUT_SW32(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) {
        const int nk = ((s + 1) >> 1) * 16 + kl, nc = ((s + 1) & 1) * 16 + cl;
        ldsm4t(fb[cur ^ 1], w + GOUT_T8H_WOUT_SW32(nk, nc));
      }
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const int cBase = nC * 32 + tig * 8;
    float4 ob0, ob1;
    if (ob) {
      ob0 = __ldg(reinterpret_cast<const float4*>(ob + cBase));
      ob1 = __ldg(reinterpret_cast<const float4*>(ob + cBase + 4));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) continue;
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
        if (ob) {
          ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
          oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
        }
        const P162 b = f2p(v.x + ox, v.y + oy);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
      }
      *reinterpret_cast<uint4*>(Zmid + zswAda(warp * 16 + g + 8 * h, cBase)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  __syncwarp();

  // Phase 1.5: Exact sm_89 pairTransition8hK LayerNorm from Zmid SMEM -> E4M3 xa8[4][4]
  // A nonfinite sum of squares can yield a finite zero after rsqrtf.
  bool ovf = false;
  uint32_t xa8[4][4] = {};
  {
    const float4 sv = reinterpret_cast<const float4*>(lnScale)[lane];
    const float4 ov = reinterpret_cast<const float4*>(lnOffset)[lane];
    const float sc[4] = {sv.x, sv.y, sv.z, sv.w};
    const float of[4] = {ov.x, ov.y, ov.z, ov.w};
    const int c4 = 4 * lane;
    const bool rl0Ok = (size_t)blockIdx.y * RL_TILE + (unsigned)(warp * 2) < rowsChunk;
    const bool rl1Ok = (size_t)blockIdx.y * RL_TILE + (unsigned)(warp * 2 + 1) < rowsChunk;
    const unsigned jBase = blockIdx.x * 8u;
#pragma unroll 4
    for (int r = 0; r < 16; ++r) {
      const bool rok = (r < 8 ? rl0Ok : rl1Ok) && (jBase + (unsigned)(r & 7) < nu);
      uint32_t q = 0u;
      if (rok) {
        const uint2 raw = *reinterpret_cast<const uint2*>(Zmid + zswAda(warp * 16 + r, c4));
        const float2 a = p2f(*reinterpret_cast<const P162*>(&raw.x)), b = p2f(*reinterpret_cast<const P162*>(&raw.y));
        float s = (a.x + a.y) + (b.x + b.y);
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / 128.f);
        const float d0 = a.x - mean, d1 = a.y - mean, d2 = b.x - mean, d3 = b.y - mean;
        float var = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
        ovf |= !isfinite(var);
        const float rstd = rsqrtf(var * (1.f / 128.f) + 1e-5f);
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(d0 * rstd * sc[0] + of[0], d1 * rstd * sc[1] + of[1]), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(d2 * rstd * sc[2] + of[2], d3 * rstd * sc[3] + of[3]), __NV_SATFINITE, __NV_E4M3);
        q = lo | (hi << 16);
      }
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const uint32_t wlo = __shfl_sync(0xFFFFFFFFu, q, 8 * kt + tig);
        const uint32_t whi = __shfl_sync(0xFFFFFFFFu, q, 8 * kt + 4 + tig);
        if (r == g)     { xa8[kt][0] = wlo; xa8[kt][2] = whi; }
        if (r == g + 8) { xa8[kt][1] = wlo; xa8[kt][3] = whi; }
      }
    }
  }

  // Phase 2: Exact pairTransition8hK SwiGLU (mma8h W1 + swigluH2 + mma16816h W2, NC=16)
  uint32_t acch[16][2] = {};
  const float sa = s1 < 1e-3f ? 0.015625f : 1.f;
  const __half2 hsa = __float2half2_rn(sa), hsb = __float2half2_rn(s1 / sa);
  const int nch = I / NC;
  for (int c = 0; c < nch; ++c) {
    cpWait<0>(); __syncthreads();
    if (c + 1 < nch) issueTr(c + 1, (c & 1) ^ 1);
#if LF_GOUT_TRANS8H_HEADS_ADA
    else if constexpr (NH > 0) issueHeads((c & 1) ^ 1);
#endif
    const unsigned char* S = smem + ZBYTES + (size_t)(c & 1) * WSTG;
    const half* S2 = reinterpret_cast<const half*>(S + 2 * NC * C);
    uint32_t ha[2][2] = {}, hb[2][2] = {};
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        uint32_t fb[4];
        const int rowB = nt * 8 + (lane & 7), colB = k2 * 64 + (lane >> 3) * 16;
        ldsm4(fb, S + swx8(rowB, colB));
        mma8h(ha[nt], xa8[2 * k2], fb[0], fb[1]); mma8h(ha[nt], xa8[2 * k2 + 1], fb[2], fb[3]);
        ldsm4(fb, S + NC * C + swx8(rowB, colB));
        mma8h(hb[nt], xa8[2 * k2], fb[0], fb[1]); mma8h(hb[nt], xa8[2 * k2 + 1], fb[2], fb[3]);
      }
    }
    uint32_t pa[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      pa[j] = swigluH2(ha[j >> 1][j & 1], hb[j >> 1][j & 1], hsa, hsb);
    uint32_t vb[2][4];
    ldsm4t(vb[0], S2 + w2h(kl, cl));
#pragma unroll
    for (int et = 0; et < 16; et += 2) {
      const int cur = (et >> 1) & 1;
      if (et + 2 < 16) ldsm4t(vb[cur ^ 1], S2 + w2h(kl, (et + 2) * 8 + cl));
      mma16816h(acch[et], pa, vb[cur][0], vb[cur][1]);
      mma16816h(acch[et + 1], pa, vb[cur][2], vb[cur][3]);
    }
  }

  // Phase 3: Register-direct q4Transpose epilogue + Zmid from SMEM -> coalesced uint4 pair stores
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[4] = { acch[nC * 4 + 0][h], acch[nC * 4 + 1][h], acch[nC * 4 + 2][h], acch[nC * 4 + 3][h] };
      q4Transpose(ov, lane);
      if (!live[h]) continue;
      const int zOff = zswAda(warp * 16 + g + 8 * h, cBase);
      if constexpr (NH == 0) {
        if (badH2(ov[0]) || badH2(ov[1]) || badH2(ov[2]) || badH2(ov[3])) { ovf = true; continue; }
        const uint4 zm = *reinterpret_cast<const uint4*>(Zmid + zOff);
        const uint32_t zs[4] = {zm.x, zm.y, zm.z, zm.w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 z = p2f(*reinterpret_cast<const P162*>(&zs[s]));
          const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&ov[s]));
          const P162 b = f2p(z.x + d.x, z.y + d.y);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
        }
        *reinterpret_cast<uint4*>(pair + pIdx[h] * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
      } else {
        const uint4 zm = *reinterpret_cast<const uint4*>(Zmid + zOff);
        const uint32_t zs[4] = {zm.x, zm.y, zm.z, zm.w};
        uint32_t o[4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          if (badH2(ov[2 * u]) || badH2(ov[2 * u + 1])) {
            ovf = true;
            o[2 * u]     = zs[2 * u];
            o[2 * u + 1] = zs[2 * u + 1];
          } else {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int s = 2 * u + e;
              const float2 z = p2f(*reinterpret_cast<const P162*>(&zs[s]));
              const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&ov[s]));
              const P162 b = f2p(z.x + d.x, z.y + d.y);
              o[s] = *reinterpret_cast<const uint32_t*>(&b);
            }
          }
        }
        const uint4 out4 = make_uint4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<uint4*>(pair + pIdx[h] * C + cBase) = out4;
        *reinterpret_cast<uint4*>(Zmid + zOff) = out4;
      }
    }
  }
#if LF_GOUT_TRANS8H_HEADS_ADA
  // Phase 4 (NH == 16): Exact lnHeadsK<128, 16, 8, P16> off Z_new in Zmid SMEM
  if constexpr (NH > 0) {
    __syncwarp();
    auto reduceScalar = [&](float (&u)[8]) {
#pragma unroll
      for (int k = 0; k < 8; ++k) u[k] += __shfl_xor_sync(~0u, u[k], 2);
#pragma unroll
      for (int k = 0; k < 8; ++k) u[k] += __shfl_xor_sync(~0u, u[k], 1);
      const float v[4] = { u[0] + u[4], u[1] + u[5], u[2] + u[6], u[3] + u[7] };
      return (v[0] + v[2]) + (v[1] + v[3]);
    };
    float meanH[2], invH[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool ok = live[h];
      const int r = warp * 16 + g + 8 * h;
      float su[8] = {};
#pragma unroll
      for (int nC = 0; nC < 4; ++nC) {
        const uint4 zw = ok ? *reinterpret_cast<const uint4*>(Zmid + zswAda(r, nC * 32 + tig * 8)) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t zs[4] = { zw.x, zw.y, zw.z, zw.w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 f = p2f(*reinterpret_cast<const P162*>(&zs[s]));
          su[2 * s] += f.x; su[2 * s + 1] += f.y;
        }
      }
      const float mn = reduceScalar(su) / C;
      float qu[8] = {};
#pragma unroll
      for (int nC = 0; nC < 4; ++nC) {
        const uint4 zw = ok ? *reinterpret_cast<const uint4*>(Zmid + zswAda(r, nC * 32 + tig * 8)) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t zs[4] = { zw.x, zw.y, zw.z, zw.w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 f = p2f(*reinterpret_cast<const P162*>(&zs[s]));
          const float dx = f.x - mn, dy = f.y - mn;
          qu[2 * s] += dx * dx; qu[2 * s + 1] += dy * dy;
        }
      }
      meanH[h] = mn;
      const float sumSq = reduceScalar(qu);
      ovf |= ok && !isfinite(sumSq);
      invH[h] = rsqrtf(sumSq / C + 1e-5f);
    }
    uint32_t xaH[KS][4];
#pragma unroll
    for (int nC = 0; nC < 4; ++nC) {
      const int cBase = nC * 32 + tig * 8;
      const uint4 z0 = live[0] ? *reinterpret_cast<const uint4*>(Zmid + zswAda(warp * 16 + g, cBase))     : make_uint4(0u, 0u, 0u, 0u);
      const uint4 z1 = live[1] ? *reinterpret_cast<const uint4*>(Zmid + zswAda(warp * 16 + g + 8, cBase)) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t zs0[4] = { z0.x, z0.y, z0.z, z0.w };
      const uint32_t zs1[4] = { z1.x, z1.y, z1.z, z1.w };
      uint32_t hA[4], hB[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 sc2 = __ldg(reinterpret_cast<const float2*>(hScale + cBase + 2 * s));
        const float2 of2 = __ldg(reinterpret_cast<const float2*>(hOffset + cBase + 2 * s));
        const float2 v0 = p2f(*reinterpret_cast<const P162*>(&zs0[s]));
        const float2 v1 = p2f(*reinterpret_cast<const P162*>(&zs1[s]));
        hA[s] = live[0] ? packH2((v0.x - meanH[0]) * invH[0] * sc2.x + of2.x, (v0.y - meanH[0]) * invH[0] * sc2.y + of2.y) : 0u;
        hB[s] = live[1] ? packH2((v1.x - meanH[1]) * invH[1] * sc2.x + of2.x, (v1.y - meanH[1]) * invH[1] * sc2.y + of2.y) : 0u;
      }
      q4Transpose(hA, lane);
      q4Transpose(hB, lane);
      xaH[2 * nC][0]     = hA[0]; xaH[2 * nC][1]     = hB[0]; xaH[2 * nC][2]     = hA[1]; xaH[2 * nC][3]     = hB[1];
      xaH[2 * nC + 1][0] = hA[2]; xaH[2 * nC + 1][1] = hB[2]; xaH[2 * nC + 1][2] = hA[3]; xaH[2 * nC + 1][3] = hB[3];
    }
    cpWait<0>(); __syncthreads();
    const half* Hs = WsOut(((nch - 1) & 1) ^ 1);
    float ho[2][4] = {};
    uint32_t fh[2][4];
    ldsm4t(fh[0], Hs + kl * LDH + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fh[cur ^ 1], Hs + ((ks + 1) * 16 + kl) * LDH + cl);
      mma16816(ho[0], xaH[ks], fh[cur][0], fh[cur][1]);
      mma16816(ho[1], xaH[ks], fh[cur][2], fh[cur][3]);
    }
    float* Os = reinterpret_cast<float*>(smem); // [16 heads][8 j_loc][17 rl_loc] = 8,704 B
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int h0 = nt * 8 + tig * 2;
      Os[(h0 * 8 + g) * 17 + warp * 2]           = ho[nt][0];
      Os[((h0 + 1) * 8 + g) * 17 + warp * 2]     = ho[nt][1];
      Os[(h0 * 8 + g) * 17 + warp * 2 + 1]       = ho[nt][2];
      Os[((h0 + 1) * 8 + g) * 17 + warp * 2 + 1] = ho[nt][3];
    }
    __syncthreads();
    const size_t totalRows = (size_t)nu * nu;
    const int rl_loc = tid & 15;
    const size_t rl = (size_t)blockIdx.y * RL_TILE + (unsigned)rl_loc;
    if (rl < rowsChunk) {
      const size_t iGlob = r0Chunk + rl;
      const int grp = tid >> 4;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = it * 16 + grp;
        const int hd = idx >> 3, j_loc = idx & 7;
        const unsigned jGlob = blockIdx.x * 8u + (unsigned)j_loc;
        if (jGlob < nu) {
          hOut[(size_t)hd * totalRows + (size_t)jGlob * nu + iGlob] = Os[(hd * 8 + j_loc) * 17 + rl_loc];
        }
      }
    }
  }
#endif
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)gathered; (void)Wout; (void)ob; (void)pairF; (void)lnScale; (void)lnOffset;
  (void)W1t; (void)W2h; (void)n; (void)r0Chunk; (void)rowsChunk; (void)I; (void)s1; (void)pvOvf;
#if LF_GOUT_TRANS8H_HEADS_ADA
  (void)hScale; (void)hOffset; (void)Wh; (void)hOut;
#endif
#endif
}

bool ready() {
#if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
  auto one = [](auto* k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (a.binaryVersion == 89 && a.ptxVersion >= 89 && a.numRegs > 4 && a.maxThreadsPerBlock >= 256 &&
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess)
      return true;
    (void)cudaGetLastError();
    return false;
  };
  return one(goutTrans8hAdaK<0>)
#if LF_GOUT_TRANS8H_HEADS_ADA
         && one(goutTrans8hAdaK<16>)
#endif
      ;
#else
  return false;
#endif
}

void launch(const half* gathered, const half* Wout, const float* ob,
            float* pair, const float* lnScale, const float* lnOffset,
            const __nv_fp8_e4m3* W1t, const half* W2h,
            int n, size_t r0Chunk, size_t rowsChunk, int I, float s1,
            unsigned* pvOvf,
#if LF_GOUT_TRANS8H_HEADS_ADA
            const float* hScale, const float* hOffset, const half* Wh, float* hOut,
#endif
            cudaStream_t stream) {
  if (rowsChunk == 0 || n <= 0) return;
  dim3 grid((unsigned)((n + 7) / 8), (unsigned)((rowsChunk + 15) / 16));
#if LF_GOUT_TRANS8H_HEADS_ADA
  if (hOut) {
    goutTrans8hAdaK<16><<<grid, 256, SMEM, stream>>>(gathered, Wout, ob, pair, lnScale, lnOffset, W1t, W2h,
                                                     n, r0Chunk, rowsChunk, I, s1, pvOvf,
                                                     hScale, hOffset, Wh, hOut);
    return;
  }
  goutTrans8hAdaK<0><<<grid, 256, SMEM, stream>>>(gathered, Wout, ob, pair, lnScale, lnOffset, W1t, W2h,
                                                  n, r0Chunk, rowsChunk, I, s1, pvOvf,
                                                  hScale, hOffset, Wh, hOut);
#else
  goutTrans8hAdaK<0><<<grid, 256, SMEM, stream>>>(gathered, Wout, ob, pair, lnScale, lnOffset, W1t, W2h,
                                                  n, r0Chunk, rowsChunk, I, s1, pvOvf);
#endif
}
#endif  // LF_GOUT_TRANS8H_ADA

#if LF_GOUT_TRANS8H_SM12
template <bool MAKE_GATE, int NH>
__global__ void __launch_bounds__(256, 2)
goutTrans8hSm12K(const half* __restrict__ gathered, const half* __restrict__ Wout, const float* __restrict__ ob,
                 const half* __restrict__ Wq, const float* __restrict__ goGamma, const float* __restrict__ goBeta, const float* __restrict__ qb,
                 float* __restrict__ pairF,
                 const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                 const __nv_fp8_e4m3* __restrict__ W1t, const half* __restrict__ W2h,
                 int n, size_t r0Chunk, size_t rowsChunk, int I, float s1, unsigned* __restrict__ pvOvf,
                 const float* __restrict__ hScale, const float* __restrict__ hOffset, const half* __restrict__ Wh, float* __restrict__ hOut) {
#if GOUT_T8H_SM12_DEV
  static_assert(NH == 0 || NH == 16, "goutTrans8hSm12K supports NH == 0 or NH == 16");
  constexpr int C = 128, NC = 16, WARPS = 8, KS = 8, R = 16 * WARPS, RL_TILE = R / 8, LDH = 24;
  constexpr size_t ZBYTES = (size_t)R * C * 2;                       // 32,768 B
  constexpr size_t WSTG   = (size_t)2 * NC * C + (size_t)NC * C * 2; //  8,192 B
  static_assert(ZBYTES + 2 * WSTG == SMEM, "exact 48 KB SMEM for 2 blk/SM on sm_120/sm_121");
  static_assert((size_t)C * LDH * 2 <= WSTG && (size_t)16 * 8 * 17 * 4 <= ZBYTES, "NH=16 Wh and Os fit dead SMEM");
  extern __shared__ __align__(16) unsigned char smem[];
  P16* const pair = reinterpret_cast<P16*>(pairF);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto idxOf = [&](int r, size_t& gIdx, size_t& pIdx) -> bool {
    const size_t rl = (size_t)blockIdx.y * RL_TILE + (unsigned)(r >> 3);
    const unsigned j = blockIdx.x * 8u + (unsigned)(r & 7);
    if (rl >= rowsChunk || j >= nu) { gIdx = 0; pIdx = 0; return false; }
    gIdx = rl * nu + j;
    pIdx = (size_t)j * nu + (r0Chunk + rl);
    return true;
  };

  auto WsStage = [&](int st) { return reinterpret_cast<half*>(smem + ZBYTES + (size_t)st * WSTG); };
  auto WgStage16 = [&](int st) { return reinterpret_cast<half*>(smem + ZBYTES + (size_t)st * 4096); };
  auto issueGate16 = [&](int ksG, int st) {
    half* w = WgStage16(st);
    const int kh = tid >> 1, ch = (tid & 1) * 8;
    cpAsync16(w + sw16(kh, ch), Wq + (size_t)kh * (4 * C) + 3 * C + ksG * 16 + ch, true);
    cpCommit();
  };
  auto issueOut = [&](int nC, int st) {
    half* w = WsStage(st);
    const int k0 = tid >> 2, c0 = (tid & 3) * 8;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int kk = k0 + it * 64;
      cpAsync16(w + GOUT_T8H_WOUT_SW32(kk, c0), Wout + (size_t)kk * C + nC * 32 + c0, true);
    }
    cpCommit();
  };
  auto issueTr = [&](int c, int st) {
    unsigned char* S = smem + ZBYTES + (size_t)st * WSTG;
    half* S2 = reinterpret_cast<half*>(S + 2 * NC * C);
    const int u1 = tid & 127, nn = u1 >> 3, col1 = (u1 & 7) * 16;
    const int isB = tid >> 7;
    cpAsync16(S + isB * (NC * C) + swx8(nn, col1),
              W1t + ((size_t)isB * I + (size_t)c * NC + nn) * C + col1, true);
    const int kk = tid >> 4, col2 = (tid & 15) * 8;
    cpAsync16(S2 + w2h(kk, col2), W2h + ((size_t)c * NC + kk) * C + col2, true);
    cpCommit();
  };
  auto issueHeads = [&](int st) {
    half* Hs = WsStage(st);
    const int kh = tid >> 1, ch = (tid & 1) * 8;
    cpAsync16(Hs + kh * LDH + ch, Wh + (size_t)kh * 16 + ch, true);
    cpCommit();
  };

  P16* Zmid = reinterpret_cast<P16*>(smem);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  bool ovf = false;
  uint32_t ga[KS][4];
  if constexpr (MAKE_GATE) {
    // Prologue (go12::GATE_OUT12): prefetch Wg(0) while computing exact gridOutGK LN_att(pair) -> Ls [0..32 KB)
    half* Ls = reinterpret_cast<half*>(smem);
    issueGate16(0, 0);
#if LN8_DEVICE
    {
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
          for (int o = 2; o; o >>= 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { u[j] += __shfl_xor_sync(~0u, u[j], o); }
          }
          return (u[0] + u[2]) + (u[1] + u[3]);
        };
        float4 s[2] = { v[0], v[1] };
#pragma unroll
        for (int i = 2; i < 8; ++i) {
          float4& a = s[i & 1];
          a.x += v[i].x; a.y += v[i].y; a.z += v[i].z; a.w += v[i].w;
        }
        const float mean = tree(s) / 128;
        float4 q[2] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float4& a = q[i & 1];
          const float d0 = v[i].x - mean, d1 = v[i].y - mean, d2 = v[i].z - mean, d3 = v[i].w - mean;
          a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
        }
        const float sumSq = tree(q);
        ovf |= ok && !isfinite(sumSq);
        const float inv = rsqrtf(sumSq / 128 + 1e-5f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c = tig * 4 + 16 * i;
          const float4 sci = ldGblF4(goGamma + c);
          const float4 ofi = ldGblF4(goBeta + c);
          const uint32_t ulo = packH2((v[i].x - mean) * inv * sci.x + ofi.x,
                                      (v[i].y - mean) * inv * sci.y + ofi.y);
          const uint32_t uhi = packH2((v[i].z - mean) * inv * sci.z + ofi.z,
                                      (v[i].w - mean) * inv * sci.w + ofi.w);
          *reinterpret_cast<uint2*>(Ls + sw128(r, c)) = make_uint2(ulo, uhi);
        }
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
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); }
        const float mean = s / C;
        float q = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float d = v[k] - mean; q += d * d; }
#pragma unroll
        for (int o = 16; o; o >>= 1) { q += __shfl_xor_sync(~0u, q, o); }
        ovf |= rok && !isfinite(q);
        const float inv = rsqrtf(q / C + 1e-5f);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          Ls[sw128(warp * 16 + r, lane + 32 * k)] = __float2half((v[k] - mean) * inv * sc[k] + of[k]);
        }
      }
    }
#endif
    cpWait<0>(); __syncthreads();

    // Phase 0b: Double-buffered 4 KB Wg stages in [32..40 KB), parking ga[0..1] in [40..48 KB) -> 0 B spills!
    auto gt = [](uint32_t v, float g0, float g1) {
      const float2 a = __half22float2(asH2(v)), f = __half22float2(__floats2half2_rn(g0, g1));
      return packH2(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y)));
    };
    uint4* const gaPark = reinterpret_cast<uint4*>(smem + ZBYTES + WSTG); // [40..48 KB) = 2 x 4 KB
    uint4* const gaPark2 = reinterpret_cast<uint4*>(smem + ZBYTES);       // [32..36 KB), free during ksG == 7
    const int src0 = 4 * g + (tig >> 1), src1 = src0 + 2;
#pragma unroll
    for (int ksG = 0; ksG < 8; ++ksG) {
      if (ksG > 0) { cpWait<0>(); __syncthreads(); }
      if (ksG + 1 < 8) { issueGate16(ksG + 1, (ksG & 1) ^ 1); }
      else { gaPark2[tid] = make_uint4(ga[2][0], ga[2][1], ga[2][2], ga[2][3]); }
      const half* wg = WgStage16(ksG & 1);
      float acc[2][4] = {};
      uint32_t laCur[4], fb[2][4];
      ldsm4(laCur, Ls + sw128(warp * 16 + (lane & 15), (lane >> 4) * 8));
      ldsm4t(fb[0], wg + sw16(kl, cl));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) {
          ldsm4t(fb[cur ^ 1], wg + sw16((ks + 1) * 16 + kl, cl));
        }
        mma16816(acc[0], laCur, fb[cur][0], fb[cur][1]);
        mma16816(acc[1], laCur, fb[cur][2], fb[cur][3]);
        if (ks + 1 < KS) {
          ldsm4(laCur, Ls + sw128(warp * 16 + (lane & 15), (ks + 1) * 16 + (lane >> 4) * 8));
        }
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
      if (ksG < 2) {
        gaPark[ksG * 256 + tid] = g4;
      } else {
        ga[ksG][0] = g4.x; ga[ksG][1] = g4.y; ga[ksG][2] = g4.z; ga[ksG][3] = g4.w;
      }
    }
    const uint4 g0p = gaPark[tid], g1p = gaPark[256 + tid], g2p = gaPark2[tid];
    ga[0][0] = g0p.x; ga[0][1] = g0p.y; ga[0][2] = g0p.z; ga[0][3] = g0p.w;
    ga[1][0] = g1p.x; ga[1][1] = g1p.y; ga[1][2] = g1p.z; ga[1][3] = g1p.w;
    ga[2][0] = g2p.x; ga[2][1] = g2p.y; ga[2][2] = g2p.z; ga[2][3] = g2p.w;
    __syncthreads();
    issueOut(0, 0);
  } else {
    // Already-gated gathered (-DLF_GATE_OUT_SM12=0): load Gs [128][128] + Wout(0)
    half* Gs = reinterpret_cast<half*>(smem);
    {
      const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int r = r0_ + it * 16;
        size_t gi, pi;
        const bool ok = idxOf(r, gi, pi);
        cpAsync16(Gs + sw128(r, c0), gathered + gi * C + c0, ok);
      }
    }
    issueOut(0, 0);
    cpWait<0>(); __syncthreads();
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4(ga[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
    }
    __syncthreads();
  }

  bool live[2];
  {
    size_t giTmp, piTmp;
    live[0] = idxOf(warp * 16 + g,     giTmp, piTmp);
    live[1] = idxOf(warp * 16 + g + 8, giTmp, piTmp);
  }

  // Phase 1: GridCol Out (ga * Wout + ob + Z_old) -> Zmid in SMEM (4 chunks of 32 columns)
#pragma unroll 1
  for (int nC = 0; nC < 4; ++nC) {
    if (MAKE_GATE || nC > 0) { cpWait<0>(); __syncthreads(); }
    uint4 pw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t gi, pi;
      if (idxOf(warp * 16 + g + 8 * h, gi, pi)) { pw[h] = ldGblU4(pair + pi * C + nC * 32 + tig * 8); }
    }
    if (nC + 1 < 4) { issueOut(nC + 1, (nC & 1) ^ 1); }
    else { issueTr(0, 0); } // overlaps Transition stage 0 load behind Wout(3)
    const half* w = WsStage(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + GOUT_T8H_WOUT_SW32(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) {
        const int nk = ((s + 1) >> 1) * 16 + kl, nc = ((s + 1) & 1) * 16 + cl;
        ldsm4t(fb[cur ^ 1], w + GOUT_T8H_WOUT_SW32(nk, nc));
      }
      mma16816(acc[m],     ga[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], ga[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const int cBase = nC * 32 + tig * 8;
    float4 ob0, ob1;
    if (ob) {
      ob0 = ldGblF4(ob + cBase);
      ob1 = ldGblF4(ob + cBase + 4);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) { ov[e][s] = __float_as_uint(acc[s][2 * h + e]); }
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) continue;
      const uint32_t ps[4] = { pw[h].x, pw[h].y, pw[h].z, pw[h].w };
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
        if (ob) {
          ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
          oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
        }
        const P162 b = f2p(v.x + ox, v.y + oy);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
      }
      *reinterpret_cast<uint4*>(Zmid + zsw(warp * 16 + g + 8 * h, cBase)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  __syncwarp();

  // Phase 1.5: Exact sm_120/sm_121 pairTransition8hK LayerNorm from Zmid SMEM -> E4M3 xa8[4][4]
  uint32_t xa8[4][4];
#if LN8_DEVICE
  {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool ok = live[h];
      const int r = warp * 16 + g + 8 * h;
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
      auto tree = [&](const float* s) {
        float a = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
        a += __shfl_xor_sync(~0u, a, 2);
        return a + __shfl_xor_sync(~0u, a, 1);
      };
      float s[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) { s[i] = (v[i].x + v[i].y) + (v[i].z + v[i].w); }
      const float mean = tree(s) * (1.f / 128.f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i].x -= mean; v[i].y -= mean; v[i].z -= mean; v[i].w -= mean;
        s[i] = (v[i].x * v[i].x + v[i].y * v[i].y) + (v[i].z * v[i].z + v[i].w * v[i].w);
      }
      const float sumSq = tree(s);
      ovf |= ok && !isfinite(sumSq);
      const float rstd = rsqrtf(sumSq * (1.f / 128.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t q = 0u;
        if (ok) {
          const int c = 4 * tig + 16 * i;
          const float4 sci = ldGblF4(lnScale + c);
          const float4 ofi = ldGblF4(lnOffset + c);
          const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[i].x * rstd * sci.x + ofi.x, v[i].y * rstd * sci.y + ofi.y), __NV_SATFINITE, __NV_E4M3);
          const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[i].z * rstd * sci.z + ofi.z, v[i].w * rstd * sci.w + ofi.w), __NV_SATFINITE, __NV_E4M3);
          q = lo | (hi << 16);
        }
        xa8[i >> 1][((i & 1) << 1) + h] = q;
      }
    }
  }
#else
  {
    uint32_t z0;
    asm volatile("mov.b32 %0, 0;" : "=r"(z0));
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) { xa8[kt][0] = z0; xa8[kt][1] = z0; xa8[kt][2] = z0; xa8[kt][3] = z0; }
    float sc[4], of[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { sc[i] = ldGblF(lnScale + 4 * lane + i); of[i] = ldGblF(lnOffset + 4 * lane + i); }
    const int c4 = 4 * lane;
    const bool rl0Ok = (size_t)blockIdx.y * RL_TILE + (unsigned)(warp * 2) < rowsChunk;
    const bool rl1Ok = (size_t)blockIdx.y * RL_TILE + (unsigned)(warp * 2 + 1) < rowsChunk;
    const unsigned jBase = blockIdx.x * 8u;
#pragma unroll 4
    for (int r = 0; r < 16; ++r) {
      const bool rok = (r < 8 ? rl0Ok : rl1Ok) && (jBase + (unsigned)(r & 7) < nu);
      uint32_t q = 0u;
      if (rok) {
        const uint2 raw = *reinterpret_cast<const uint2*>(Zmid + zsw(warp * 16 + r, c4));
        const float2 a = p2f(*reinterpret_cast<const P162*>(&raw.x)), b = p2f(*reinterpret_cast<const P162*>(&raw.y));
        float s = (a.x + a.y) + (b.x + b.y);
#pragma unroll
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); }
        const float mean = s * (1.f / 128.f);
        const float d0 = a.x - mean, d1 = a.y - mean, d2 = b.x - mean, d3 = b.y - mean;
        float var = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) { var += __shfl_xor_sync(~0u, var, o); }
        ovf |= !isfinite(var);
        const float rstd = rsqrtf(var * (1.f / 128.f) + 1e-5f);
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(d0 * rstd * sc[0] + of[0], d1 * rstd * sc[1] + of[1]), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(d2 * rstd * sc[2] + of[2], d3 * rstd * sc[3] + of[3]), __NV_SATFINITE, __NV_E4M3);
        q = lo | (hi << 16);
      }
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const uint32_t wlo = __shfl_sync(0xFFFFFFFFu, q, 8 * kt + tig);
        const uint32_t whi = __shfl_sync(0xFFFFFFFFu, q, 8 * kt + 4 + tig);
        if (r == g)     { xa8[kt][0] = wlo; xa8[kt][2] = whi; }
        if (r == g + 8) { xa8[kt][1] = wlo; xa8[kt][3] = whi; }
      }
    }
  }
#endif

  // Phase 2: Exact pairTransition8hK SwiGLU (mma8h W1 + swigluH2 + mma16816h W2, NC=16)
  uint32_t acch[16][2];
  {
    uint32_t z0;
    asm volatile("xor.b32 %0, %1, %1;" : "=r"(z0) : "r"(xa8[0][0]));
#pragma unroll
    for (int et = 0; et < 16; ++et) { acch[et][0] = z0; acch[et][1] = z0; }
  }
  const float sa = s1 < 1e-3f ? 0.015625f : 1.f;
  const __half2 hsa = __float2half2_rn(sa), hsb = __float2half2_rn(s1 / sa);
  const int nch = I / NC;
  for (int c = 0; c < nch; ++c) {
    cpWait<0>(); __syncthreads();
    if (c + 1 < nch) {
      issueTr(c + 1, (c & 1) ^ 1);
    } else if constexpr (NH > 0) {
      issueHeads((c & 1) ^ 1);
    }
    const unsigned char* S = smem + ZBYTES + (size_t)(c & 1) * WSTG;
    const half* S2 = reinterpret_cast<const half*>(S + 2 * NC * C);
    uint32_t ha[2][2] = {}, hb[2][2] = {};
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        uint32_t fb[4];
        const int rowB = nt * 8 + (lane & 7), colB = k2 * 64 + (lane >> 3) * 16;
        ldsm4(fb, S + swx8(rowB, colB));
        mma8h(ha[nt], xa8[2 * k2], fb[0], fb[1]); mma8h(ha[nt], xa8[2 * k2 + 1], fb[2], fb[3]);
        ldsm4(fb, S + NC * C + swx8(rowB, colB));
        mma8h(hb[nt], xa8[2 * k2], fb[0], fb[1]); mma8h(hb[nt], xa8[2 * k2 + 1], fb[2], fb[3]);
      }
    }
    uint32_t pa[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      pa[j] = swigluH2(ha[j >> 1][j & 1], hb[j >> 1][j & 1], hsa, hsb);
    }
    uint32_t vb[2][4];
    ldsm4t(vb[0], S2 + w2h(kl, cl));
#pragma unroll
    for (int et = 0; et < 16; et += 2) {
      const int cur = (et >> 1) & 1;
      if (et + 2 < 16) { ldsm4t(vb[cur ^ 1], S2 + w2h(kl, (et + 2) * 8 + cl)); }
      mma16816h(acch[et], pa, vb[cur][0], vb[cur][1]);
      mma16816h(acch[et + 1], pa, vb[cur][2], vb[cur][3]);
    }
  }

  // Phase 3: Register-direct q4Transpose epilogue + Zmid from SMEM -> coalesced uint4 pair stores
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[4] = { acch[nC * 4 + 0][h], acch[nC * 4 + 1][h], acch[nC * 4 + 2][h], acch[nC * 4 + 3][h] };
      q4Transpose(ov, lane);
      size_t gi, pi;
      if (!idxOf(warp * 16 + g + 8 * h, gi, pi)) continue;
      const int zOff = zsw(warp * 16 + g + 8 * h, cBase);
      const uint4 zm = *reinterpret_cast<const uint4*>(Zmid + zOff);
      const uint32_t zs[4] = { zm.x, zm.y, zm.z, zm.w };
      uint32_t o[4];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (badH2(ov[2 * u]) || badH2(ov[2 * u + 1])) {
          ovf = true;
          o[2 * u]     = zs[2 * u];
          o[2 * u + 1] = zs[2 * u + 1];
        } else {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int s = 2 * u + e;
            const float2 z = p2f(*reinterpret_cast<const P162*>(&zs[s]));
            const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&ov[s]));
            const P162 b = f2p(z.x + d.x, z.y + d.y);
            o[s] = *reinterpret_cast<const uint32_t*>(&b);
          }
        }
      }
      const uint4 out4 = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(pair + pi * C + cBase) = out4;
      if constexpr (NH > 0) {
        *reinterpret_cast<uint4*>(Zmid + zOff) = out4;
      }
    }
  }

  // Phase 4 (optional NH == 16): Exact lnHeadsK<128, 16, 8, P16> off Z_new in Zmid SMEM
  if constexpr (NH > 0) {
    __syncwarp();
    auto reduceScalar = [&](float (&u)[8]) {
#pragma unroll
      for (int k = 0; k < 8; ++k) { u[k] += __shfl_xor_sync(~0u, u[k], 2); }
#pragma unroll
      for (int k = 0; k < 8; ++k) { u[k] += __shfl_xor_sync(~0u, u[k], 1); }
      const float v[4] = { u[0] + u[4], u[1] + u[5], u[2] + u[6], u[3] + u[7] };
      return (v[0] + v[2]) + (v[1] + v[3]);
    };
    float meanH[2], invH[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool ok = live[h];
      const int r = warp * 16 + g + 8 * h;
      float su[8] = {};
#pragma unroll
      for (int nC = 0; nC < 4; ++nC) {
        const uint4 zw = ok ? *reinterpret_cast<const uint4*>(Zmid + zsw(r, nC * 32 + tig * 8)) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t zs[4] = { zw.x, zw.y, zw.z, zw.w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 f = p2f(*reinterpret_cast<const P162*>(&zs[s]));
          su[2 * s] += f.x; su[2 * s + 1] += f.y;
        }
      }
      const float mn = reduceScalar(su) / C;
      float qu[8] = {};
#pragma unroll
      for (int nC = 0; nC < 4; ++nC) {
        const uint4 zw = ok ? *reinterpret_cast<const uint4*>(Zmid + zsw(r, nC * 32 + tig * 8)) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t zs[4] = { zw.x, zw.y, zw.z, zw.w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 f = p2f(*reinterpret_cast<const P162*>(&zs[s]));
          const float dx = f.x - mn, dy = f.y - mn;
          qu[2 * s] += dx * dx; qu[2 * s + 1] += dy * dy;
        }
      }
      meanH[h] = mn;
      const float sumSq = reduceScalar(qu);
      ovf |= ok && !isfinite(sumSq);
      invH[h] = rsqrtf(sumSq / C + 1e-5f);
    }
    uint32_t xaH[KS][4];
#pragma unroll
    for (int nC = 0; nC < 4; ++nC) {
      const int cBase = nC * 32 + tig * 8;
      const uint4 z0 = live[0] ? *reinterpret_cast<const uint4*>(Zmid + zsw(warp * 16 + g, cBase))     : make_uint4(0u, 0u, 0u, 0u);
      const uint4 z1 = live[1] ? *reinterpret_cast<const uint4*>(Zmid + zsw(warp * 16 + g + 8, cBase)) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t zs0[4] = { z0.x, z0.y, z0.z, z0.w };
      const uint32_t zs1[4] = { z1.x, z1.y, z1.z, z1.w };
      uint32_t hA[4], hB[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 sc2 = ldGblF2(hScale + cBase + 2 * s);
        const float2 of2 = ldGblF2(hOffset + cBase + 2 * s);
        const float2 v0 = p2f(*reinterpret_cast<const P162*>(&zs0[s]));
        const float2 v1 = p2f(*reinterpret_cast<const P162*>(&zs1[s]));
        hA[s] = live[0] ? packH2((v0.x - meanH[0]) * invH[0] * sc2.x + of2.x, (v0.y - meanH[0]) * invH[0] * sc2.y + of2.y) : 0u;
        hB[s] = live[1] ? packH2((v1.x - meanH[1]) * invH[1] * sc2.x + of2.x, (v1.y - meanH[1]) * invH[1] * sc2.y + of2.y) : 0u;
      }
      q4Transpose(hA, lane);
      q4Transpose(hB, lane);
      xaH[2 * nC][0]     = hA[0]; xaH[2 * nC][1]     = hB[0]; xaH[2 * nC][2]     = hA[1]; xaH[2 * nC][3]     = hB[1];
      xaH[2 * nC + 1][0] = hA[2]; xaH[2 * nC + 1][1] = hB[2]; xaH[2 * nC + 1][2] = hA[3]; xaH[2 * nC + 1][3] = hB[3];
    }
    cpWait<0>(); __syncthreads(); // Wh landed in Hs, and Zmid [0..32 KB) is now free for Os
    const half* Hs = WsStage(((nch - 1) & 1) ^ 1);
    float ho[2][4] = {};
    uint32_t fh[2][4];
    ldsm4t(fh[0], Hs + kl * LDH + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) { ldsm4t(fh[cur ^ 1], Hs + ((ks + 1) * 16 + kl) * LDH + cl); }
      mma16816(ho[0], xaH[ks], fh[cur][0], fh[cur][1]);
      mma16816(ho[1], xaH[ks], fh[cur][2], fh[cur][3]);
    }
    float* Os = reinterpret_cast<float*>(smem); // [16 heads][8 j_loc][17 rl_loc] = 8,704 B
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int h0 = nt * 8 + tig * 2;
      Os[(h0 * 8 + g) * 17 + warp * 2]           = ho[nt][0];
      Os[((h0 + 1) * 8 + g) * 17 + warp * 2]     = ho[nt][1];
      Os[(h0 * 8 + g) * 17 + warp * 2 + 1]       = ho[nt][2];
      Os[((h0 + 1) * 8 + g) * 17 + warp * 2 + 1] = ho[nt][3];
    }
    __syncthreads();
    const size_t totalRows = (size_t)nu * nu;
    const int rl_loc = tid & 15;
    const size_t rl = (size_t)blockIdx.y * RL_TILE + (unsigned)rl_loc;
    if (rl < rowsChunk) {
      const size_t iGlob = r0Chunk + rl;
      const int grp = tid >> 4;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = it * 16 + grp;
        const int hd = idx >> 3, j_loc = idx & 7;
        const unsigned jGlob = blockIdx.x * 8u + (unsigned)j_loc;
        if (jGlob < nu) {
          hOut[(size_t)hd * totalRows + (size_t)jGlob * nu + iGlob] = Os[(hd * 8 + j_loc) * 17 + rl_loc];
        }
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)gathered; (void)Wout; (void)ob; (void)Wq; (void)goGamma; (void)goBeta; (void)qb;
  (void)pairF; (void)lnScale; (void)lnOffset; (void)W1t; (void)W2h;
  (void)n; (void)r0Chunk; (void)rowsChunk; (void)I; (void)s1; (void)pvOvf;
  (void)hScale; (void)hOffset; (void)Wh; (void)hOut;
#endif
}

bool readySm12() {
#if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
  auto one = [](auto* k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if ((a.binaryVersion == 120 || a.binaryVersion == 121) && a.ptxVersion >= 120 && a.numRegs > 4 &&
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess) {
      return true;
    }
    (void)cudaGetLastError();
    return false;
  };
  return one(goutTrans8hSm12K<false, 0>) && one(goutTrans8hSm12K<true, 0>)
#if LF_GOUT_TRANS8H_HEADS_SM12
         && one(goutTrans8hSm12K<false, 16>) && one(goutTrans8hSm12K<true, 16>)
#endif
      ;
#else
  return false;
#endif
}

void launchSm12(bool makeGate,
                const half* gathered, const half* Wout, const float* ob,
                const half* Wq, const float* goGamma, const float* goBeta, const float* qb,
                float* pair, const float* lnScale, const float* lnOffset,
                const __nv_fp8_e4m3* W1t, const half* W2h,
                int n, size_t r0Chunk, size_t rowsChunk, int I, float s1,
                unsigned* pvOvf,
                const float* hScale, const float* hOffset, const half* Wh, float* hOut,
                cudaStream_t stream) {
  if (rowsChunk == 0 || n <= 0) return;
  dim3 grid((unsigned)((n + 7) / 8), (unsigned)((rowsChunk + 15) / 16));
  auto go = [&](auto* k) {
    k<<<grid, 256, SMEM, stream>>>(gathered, Wout, ob, Wq, goGamma, goBeta, qb,
                                   pair, lnScale, lnOffset, W1t, W2h,
                                   n, r0Chunk, rowsChunk, I, s1, pvOvf,
                                   hScale, hOffset, Wh, hOut);
  };
#if LF_GOUT_TRANS8H_HEADS_SM12
  if (hOut) {
    if (makeGate) { go(goutTrans8hSm12K<true, 16>); }
    else          { go(goutTrans8hSm12K<false, 16>); }
    return;
  }
#endif
  if (makeGate) { go(goutTrans8hSm12K<true, 0>); }
  else          { go(goutTrans8hSm12K<false, 0>); }
}
#endif  // LF_GOUT_TRANS8H_SM12

}  // namespace gout_trans8h_ada
#endif
