// gout_trans8h_ada_tu.cu - Ada (sm_89) 0-ULP bit-exact fused GridCol Out + PairTransition8h (--fp8 --approx, C=128, BF16 pair).
// Guarded strictly by #if LF_GOUT_TRANS8H_ADA (empty TU when 0) and device body guarded by sm_89 && CUDA >= 12.8
// so multi-arch builds (sm_75,80,86,89,90a,100a,120a) and CUDA 12.4 stay 100% clean.
#include "gout_trans8h_ada.h"
#if LF_GOUT_TRANS8H_ADA
#include <cuda_bf16.h>

namespace gout_trans8h_ada {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
#define GOUT_T8H_ADA_DEV 1
#else
#define GOUT_T8H_ADA_DEV 0
#endif

#if GOUT_T8H_ADA_DEV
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
__device__ __forceinline__ int swx8(int r, int c)  { return r * 128 + ((((c >> 4) ^ (r & 7)) << 4) | (c & 15)); }
__device__ __forceinline__ int w2h(int k, int c)   { return k * 128 + (c ^ ((k & 7) << 3)); }
__device__ __forceinline__ bool badH2(uint32_t u)  { return ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u); }
#endif

__global__ void __launch_bounds__(256, 2)
goutTrans8hAdaK(const half* __restrict__ gathered, const half* __restrict__ Wout, const float* __restrict__ ob,
                float* __restrict__ pairF,
                const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const __nv_fp8_e4m3* __restrict__ W1t, const half* __restrict__ W2h,
                int n, size_t r0Chunk, size_t rowsChunk, int I, float s1, unsigned* __restrict__ pvOvf) {
#if GOUT_T8H_ADA_DEV
  constexpr int C = 128, NC = 16, WARPS = 8, KS = 8, R = 16 * WARPS, RL_TILE = R / 8;
  constexpr size_t ZBYTES = (size_t)R * C * 2;                       // 32,768 B
  constexpr size_t WSTG   = (size_t)2 * NC * C + (size_t)NC * C * 2; //  8,192 B
  static_assert(ZBYTES + 2 * WSTG == SMEM, "exact 48 KB SMEM for 2 blk/SM");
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
      cpAsync16(w + kk * 32 + (c0 ^ ((kk & 3) << 3)), Wout + (size_t)kk * C + nC * 32 + c0, true);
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
    ldsm4t(fb[0], w + kl * 32 + (cl ^ ((kl & 3) << 3)));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) {
        const int nk = ((s + 1) >> 1) * 16 + kl, nc = ((s + 1) & 1) * 16 + cl;
        ldsm4t(fb[cur ^ 1], w + nk * 32 + (nc ^ ((nk & 3) << 3)));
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
      *reinterpret_cast<uint4*>(Zmid + sw128(warp * 16 + g + 8 * h, cBase)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  __syncwarp();

  // Phase 1.5: Exact sm_89 pairTransition8hK LayerNorm from Zmid SMEM -> E4M3 xa8[4][4]
  uint32_t xa8[4][4] = {};
  {
    float sc[4], of[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { sc[i] = lnScale[4 * lane + i]; of[i] = lnOffset[4 * lane + i]; }
    const int c4 = 4 * lane;
    const bool rl0Ok = (size_t)blockIdx.y * RL_TILE + (unsigned)(warp * 2) < rowsChunk;
    const bool rl1Ok = (size_t)blockIdx.y * RL_TILE + (unsigned)(warp * 2 + 1) < rowsChunk;
    const unsigned jBase = blockIdx.x * 8u;
#pragma unroll 4
    for (int r = 0; r < 16; ++r) {
      const bool rok = (r < 8 ? rl0Ok : rl1Ok) && (jBase + (unsigned)(r & 7) < nu);
      uint32_t q = 0u;
      if (rok) {
        const uint2 raw = *reinterpret_cast<const uint2*>(Zmid + sw128(warp * 16 + r, c4));
        const float2 a = p2f(*reinterpret_cast<const P162*>(&raw.x)), b = p2f(*reinterpret_cast<const P162*>(&raw.y));
        float s = (a.x + a.y) + (b.x + b.y);
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / 128.f);
        const float d0 = a.x - mean, d1 = a.y - mean, d2 = b.x - mean, d3 = b.y - mean;
        float var = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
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
  bool ovf = false;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[4] = { acch[nC * 4 + 0][h], acch[nC * 4 + 1][h], acch[nC * 4 + 2][h], acch[nC * 4 + 3][h] };
      q4Transpose(ov, lane);
      if (!live[h]) continue;
      if (badH2(ov[0]) || badH2(ov[1]) || badH2(ov[2]) || badH2(ov[3])) { ovf = true; continue; }
      const uint4 zm = *reinterpret_cast<const uint4*>(Zmid + sw128(warp * 16 + g + 8 * h, cBase));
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
    }
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)gathered; (void)Wout; (void)ob; (void)pairF; (void)lnScale; (void)lnOffset;
  (void)W1t; (void)W2h; (void)n; (void)r0Chunk; (void)rowsChunk; (void)I; (void)s1; (void)pvOvf;
#endif
}

bool ready() {
#if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, goutTrans8hAdaK) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (a.ptxVersion == 89 &&
      cudaFuncSetAttribute(goutTrans8hAdaK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess)
    return true;
  (void)cudaGetLastError();
#endif
  return false;
}

void launch(const half* gathered, const half* Wout, const float* ob,
            float* pair, const float* lnScale, const float* lnOffset,
            const __nv_fp8_e4m3* W1t, const half* W2h,
            int n, size_t r0Chunk, size_t rowsChunk, int I, float s1,
            unsigned* pvOvf, cudaStream_t stream) {
  if (rowsChunk == 0 || n <= 0) return;
  dim3 grid((unsigned)((n + 7) / 8), (unsigned)((rowsChunk + 15) / 16));
  goutTrans8hAdaK<<<grid, 256, SMEM, stream>>>(gathered, Wout, ob, pair, lnScale, lnOffset, W1t, W2h,
                                               n, r0Chunk, rowsChunk, I, s1, pvOvf);
}

}  // namespace gout_trans8h_ada
#endif
