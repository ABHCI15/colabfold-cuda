// pair_mla_tu.cu - Separate translation unit for LF_PAIR_MLA (empty TU when LF_PAIR_MLA == 0).
// Multi-arch clean (sm_75, 80, 86, 89, 90a, 100a, 120a):
//   - Solver + 16-bit MLA kernels (toutGin80MlaK, gridIn16MlaK, fg2rl2DqK16K): compiled for sm_80+
//   - 8-bit Ada BFW MLA kernels (gridInP16Q8MlaK, flash8hBfwDqK16K): compiled for sm_89 && CUDA >= 12.8
#include "pair_mla.h"
#if LF_PAIR_MLA
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1108
#include <cuda_fp8.h>
#endif

namespace pair_mla {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define PMLA_SM80 1
#else
#define PMLA_SM80 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
#define PMLA_SM89_F8 1
#else
#define PMLA_SM89_F8 0
#endif

#if PMLA_SM80
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t ONES_H2 = 0x3C003C00u;
#endif

// ============================================================================
// Shared Device Primitives
// ============================================================================
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float2 bf2f(__nv_bfloat162 x) { return __bfloat1622float2(x); }
__device__ __forceinline__ __nv_bfloat162 f2bf(float a, float b) { return __floats2bfloat162_rn(a, b); }

#if PMLA_SM80
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp16Ptr(void* dst, const void* src, bool ok) { cp16(su(dst), src, ok); }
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
__device__ __forceinline__ void ldsm2(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d[2];
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(d[0]), "+f"(d2), "=f"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(d[0]), "f"(d[1]));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u)); return r; }
__device__ __forceinline__ void q4Transpose(uint32_t (&w)[4], int lane) {
  const bool o1 = (lane & 1) != 0, o2 = (lane & 2) != 0;
  const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  const uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  const uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}
__device__ __forceinline__ int sw64(int k, int c) { return k * 64 + (c ^ ((k & 7) << 3)); }
template <int W>
__device__ __forceinline__ int stageSw(int r, int c) {
  if constexpr (W == 32) return r * 32 + (c ^ (((r >> 1) & 3) << 3));
  else return r * 16 + (c ^ (((r >> 2) & 1) << 3));
}
__device__ __forceinline__ int fa2Kv32(int row, int col) { return row * 32 + (((col >> 3) ^ ((row >> 1) & 3)) << 3); }
__device__ __forceinline__ int fa2K16(int row, int col)  { return row * 16 + (((col >> 3) ^ ((row >> 2) & 1)) << 3); }
__device__ __forceinline__ int bSwz32(int row, int c8)   { return (c8 ^ ((row >> 1) & 3)) * 8; }
#endif

#if PMLA_SM89_F8
__device__ __forceinline__ void mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8h_lsum(uint32_t& lhPacked, const uint32_t* a) {
  uint32_t c0 = __byte_perm(lhPacked, lhPacked, 0x1010u);
  uint32_t c1 = __byte_perm(lhPacked, lhPacked, 0x3232u);
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c0), "+r"(c1) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(0x38383838u), "r"(0x38383838u));
  lhPacked = __byte_perm(c0, c1, 0x5410u);
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h2) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2)); return r; }
__device__ __forceinline__ uint32_t mulU(uint32_t a, uint32_t b2) { return asU32(__hmul2(asH2(a), asH2(b2))); }
__device__ __forceinline__ uint32_t maxU(uint32_t a, uint32_t b2) { return asU32(__hmax2(asH2(a), asH2(b2))); }
#endif

// ============================================================================
// 1. Self_Oracle Subspace Solver Kernels (+ Palu Eq. 5 R_16 Rotation)
// ============================================================================
__device__ __forceinline__ float warpSumF(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float wht16(float v, int lane16) {
#pragma unroll
  for (int stride = 1; stride < 16; stride <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, v, stride);
    v = (lane16 & stride) ? (other - v) : (v + other);
  }
  return v * 0.25f;
}

__global__ void pairStdSampleK(const __nv_bfloat16* __restrict__ pair, int n, int nSamp,
                               float* __restrict__ Uout, float* __restrict__ sumPartials) {
  const int c = (int)threadIdx.x;
  float accSum = 0.f;
  __shared__ float red[4], sMean, sInvStd;
  for (int r = (int)blockIdx.x; r < nSamp; r += (int)gridDim.x) {
    // 2D Kronecker-stratified sampling (avoids power-of-2 column aliasing such as n=1024).
    const int si = (int)(((uint64_t)(unsigned)r * (uint64_t)(unsigned)n) >> 12);
    const int sj = (int)((((uint64_t)((2531u * (unsigned)r) & 4095u)) * (uint64_t)(unsigned)n) >> 12);
    const size_t srcRow = (size_t)si * (size_t)n + (size_t)sj;
    const float v = __bfloat162float(pair[srcRow * 128 + c]);
    float s = v;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((c & 31) == 0) red[c >> 5] = s;
    __syncthreads();
    if (c == 0) sMean = (red[0] + red[1] + red[2] + red[3]) * (1.f / 128.f);
    __syncthreads();
    const float dv = v - sMean;
    float q = dv * dv;
    for (int o = 16; o > 0; o >>= 1) q += __shfl_down_sync(0xffffffffu, q, o);
    if ((c & 31) == 0) red[c >> 5] = q;
    __syncthreads();
    if (c == 0) sInvStd = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / 128.f) + 1e-5f);
    __syncthreads();
    const float u = dv * sInvStd;
    Uout[(size_t)r * 128 + c] = u;
    accSum += u;
  }
  sumPartials[(size_t)blockIdx.x * 128 + c] = accSum;
}

__global__ void buildAffineGramK(const float* __restrict__ Graw, const float* __restrict__ sumPartials, float invM,
                                 const float* __restrict__ gam0, const float* __restrict__ bet0,
                                 const float* __restrict__ gam1, const float* __restrict__ bet1,
                                 float* __restrict__ GdirOut) {
  const int dir = (int)blockIdx.x, t = (int)threadIdx.x;
  const float* gam = (dir == 0) ? gam0 : gam1;
  const float* bet = (dir == 0) ? bet0 : bet1;
  __shared__ float sG[128], sB[128], sGM[128], sDiag[128];
  if (t < 128) {
    float s = 0.f;
#pragma unroll 8
    for (int b = 0; b < SAMP_CTAS; ++b) s += sumPartials[(size_t)b * 128 + t];
    const float g = gam[t], b = bet[t], m = s * invM;
    sG[t] = g; sB[t] = b; sGM[t] = g * m;
    sDiag[t] = g * g * Graw[t * 128 + t] + 2.f * g * m * b + b * b;
  }
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) { if (t < s) sDiag[t] += sDiag[t + s]; __syncthreads(); }
  const float reg = fmaxf(1e-6f, 1e-4f * sDiag[0] * (1.f / 128.f));
  float* dst = GdirOut + (size_t)dir * 128 * 128;
  for (int idx = t; idx < 128 * 128; idx += 256) {
    const int i = idx >> 7, j = idx & 127;
    float val = sG[i] * sG[j] * Graw[idx] + sGM[i] * sB[j] + sB[i] * sGM[j] + sB[i] * sB[j];
    if (i == j) val += reg;
    dst[idx] = val;
  }
}

__global__ void extractWqkK(const half* __restrict__ wRow512, const half* __restrict__ wCol512,
                            float* __restrict__ dW2x128x256) {
  const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 2u * 128u * 256u) return;
  const unsigned dir = idx >> 15;
  const unsigned rem = idx & 32767u;
  const unsigned k = rem >> 8, c = rem & 255u;
  const half* src = dir ? wCol512 : wRow512;
  dW2x128x256[idx] = __half2float(src[(size_t)k * 512 + c]);
}

template <int NITER, bool PALU_R16>
__global__ void __launch_bounds__(128)
tiny32SubspaceK(const float* __restrict__ GqkAll, float* __restrict__ TqkOut, int rKeep) {
  __shared__ float sLq[32 * 32], sLk[32 * 32], sCol[32 * 32];
  __shared__ float sC[32 * 32], sZ[32 * 16], sY[32 * 16], sNrm[32];
  __shared__ int   sOrd[32];
  const int dir = (int)blockIdx.x >> 2, h = (int)blockIdx.x & 3;
  const int t = (int)threadIdx.x, warp = t >> 5, lane = t & 31;
  const float* gqPtr = GqkAll + (size_t)(dir * 8 + h) * 1024;
  const float* gkPtr = GqkAll + (size_t)(dir * 8 + 4 + h) * 1024;

  for (int idx = t; idx < 1024; idx += 128) { sLq[idx] = gqPtr[idx]; sLk[idx] = gkPtr[idx]; }
  __syncthreads();

  if (warp < 2) {
    float* M = (warp == 0) ? sLq : sLk;
    const float tr = warpSumF(M[lane * 32 + lane]);
    const float eps = fmaxf(1e-7f, 1e-4f * tr * (1.f / 32.f));
    for (int j = 0; j < 32; ++j) {
      if (lane > j) M[lane * 32 + j] = 0.5f * (M[lane * 32 + j] + M[j * 32 + lane]);
      else if (lane == j) M[j * 32 + j] += eps;   // (the upper half stays as read: a lane still to come averages with it, and nothing below reads it)
    }
    __syncwarp();
    for (int j = 0; j < 32; ++j) {
      if (lane == j) { float diag = M[j * 32 + j]; M[j * 32 + j] = (diag > 1e-20f) ? sqrtf(diag) : 1e-10f; }
      __syncwarp();
      const float invLjj = 1.f / M[j * 32 + j];
      if (lane > j) M[lane * 32 + j] *= invLjj;
      __syncwarp();
      if (lane > j) {
        const float ltj = M[lane * 32 + j];
        for (int k = j + 1; k <= lane; ++k) M[lane * 32 + k] = fmaf(-ltj, M[k * 32 + j], M[lane * 32 + k]);
      }
      __syncwarp();
    }
  }
  __syncthreads();

  for (int c = 0; c < 8; ++c) {
    const int i = warp * 8 + c, j = lane, k0 = (i > j) ? i : j;
    float s = 0.f;
    for (int k = k0; k < 32; ++k) s = fmaf(sLq[k * 32 + i], sLk[k * 32 + j], s);
    sC[i * 32 + j] = s;
  }
  __syncthreads();

  for (int c = 0; c < 8; ++c) {
    const int j = warp * 8 + c;
    const float x = sC[lane * 32 + j];
    const float n2 = warpSumF(x * x);
    if (lane == 0) { sNrm[j] = n2; sOrd[j] = j; }
  }
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 32; ++i) {
      int oi = sOrd[i]; float vi = sNrm[oi]; int j = i - 1;
      while (j >= 0 && sNrm[sOrd[j]] < vi) { sOrd[j + 1] = sOrd[j]; --j; }
      sOrd[j + 1] = oi;
    }
  }
  __syncthreads();

  auto orthoWarpF = [&](float* M) __attribute__((always_inline)) {
    if (warp == 0) {
      for (int j = 0; j < rKeep; ++j) {
        float mj = M[lane * 16 + j];
        for (int p = 0; p < 2; ++p)
          for (int i = 0; i < j; ++i) {
            const float mi = M[lane * 16 + i];
            mj = fmaf(-warpSumF(mi * mj), mi, mj);
          }
        const float nrm = sqrtf(warpSumF(mj * mj));
        M[lane * 16 + j] = (nrm > 1e-7f) ? (mj / nrm) : 0.f;
      }
    }
    __syncthreads();
  };

  for (int idx = t; idx < 32 * rKeep; idx += 128) {
    const int r = idx / rKeep, c = idx % rKeep;
    sZ[r * 16 + c] = sC[r * 32 + sOrd[c]];
  }
  __syncthreads();
  orthoWarpF(sZ);

  for (int it = 0; it < NITER; ++it) {
    for (int idx = t; idx < 32 * rKeep; idx += 128) {
      const int i = idx / rKeep, c = idx % rKeep; float s = 0.f;
#pragma unroll 8
      for (int k = 0; k < 32; ++k) s = fmaf(sC[k * 32 + i], sZ[k * 16 + c], s);
      sY[i * 16 + c] = s;
    }
    __syncthreads(); orthoWarpF(sY);
    for (int idx = t; idx < 32 * rKeep; idx += 128) {
      const int i = idx / rKeep, c = idx % rKeep; float s = 0.f;
#pragma unroll 8
      for (int k = 0; k < 32; ++k) s = fmaf(sC[i * 32 + k], sY[k * 16 + c], s);
      sZ[i * 16 + c] = s;
    }
    __syncthreads(); orthoWarpF(sZ);
  }

  for (int idx = t; idx < 32 * rKeep; idx += 128) {
    const int i = idx / rKeep, c = idx % rKeep; float s = 0.f;
#pragma unroll 8
    for (int k = 0; k < 32; ++k) s = fmaf(sC[k * 32 + i], sZ[k * 16 + c], s);
    sY[i * 16 + c] = s;
  }
  __syncthreads();

  if (warp == 0) {
    float sMax = 0.f;
    for (int c = 0; c < rKeep; ++c) {
      const float y = sY[lane * 16 + c];
      const float nrm = sqrtf(warpSumF(y * y));
      if (c == 0) sMax = nrm;
      const float fl = fmaxf(1e-7f, 1e-4f * sMax);
      if (nrm > fl) { const float rt = sqrtf(nrm); sZ[lane * 16 + c] *= rt; sY[lane * 16 + c] = y / rt; }
      else { sZ[lane * 16 + c] = 0.f; sY[lane * 16 + c] = 0.f; }
    }
  }
  __syncthreads();

  if (t < 2 * rKeep) {
    const bool isK = (t >= rKeep);
    const int c = isK ? (t - rKeep) : t;
    const float* L = isK ? sLk : sLq;
    const float* X = isK ? sY : sZ;
    float* dst = TqkOut + (size_t)(dir * 8 + (isK ? 4 : 0) + h) * (32 * 16);
    float* col = sCol + (size_t)t * 32;
    for (int i = 0; i < 32; ++i) col[i] = X[i * 16 + c];
    for (int i = 31; i >= 0; --i) {
      float s = col[i];
      for (int k = i + 1; k < 32; ++k) s = fmaf(-L[k * 32 + i], col[k], s);
      col[i] = s / L[i * 32 + i];
    }
    for (int i = 0; i < 32; ++i) {
      float val = col[i];
      if constexpr (PALU_R16) val = wht16(val, c);
      dst[i * 16 + c] = val;
    }
  }
}

__global__ void packMlaWeightsK(const float* __restrict__ dWout2x128x128,
                                const half* __restrict__ wRow512, const half* __restrict__ wCol512,
                                half* __restrict__ wRow384, half* __restrict__ wCol384) {
  const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr unsigned PER_DIR = 128u * 384u;
  if (idx >= 2u * PER_DIR) return;
  const unsigned dir = idx / PER_DIR;
  const unsigned rem = idx - dir * PER_DIR;
  const unsigned k = rem / 384u, c = rem - k * 384u;
  half* dst = dir ? wCol384 : wRow384;
  if (c < 128u) {
    dst[rem] = __float2half_rn(dWout2x128x128[(size_t)dir * 128 * 128 + (size_t)k * 128 + c]);
  } else {
    const half* src = dir ? wCol512 : wRow512;
    dst[rem] = src[(size_t)k * 512 + 256u + (c - 128u)];
  }
}

// ============================================================================
// 2. 16-bit Fused TriOut(in) + GridRow QKV(384) + Bias (6 chunks vs stock 8)
// ============================================================================
__global__ void __launch_bounds__(128, 3)
toutGin80MlaK(const __nv_bfloat16* __restrict__ prod, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
              const half* __restrict__ Woutt, const half* __restrict__ t2In, float* __restrict__ pair,
              const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
              const half* __restrict__ Wq384, const half* __restrict__ Wb, const float* __restrict__ qb,
              half* __restrict__ qkvgOut384, half* __restrict__ biasOut,
              int n, int np, size_t cs, int heads, int biasStride) {
#if PMLA_SM80
  constexpr int C = 128, NQ = 384, NCHUNKS = 6, WARPS = 4, R = 64, NTH = 128, KS = 8, LDP = R + 8, NC_G = 64;
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;
  constexpr size_t ST_G   = (size_t)C * NC_G * 2;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(smem + (size_t)C * LDP * sizeof(__nv_bfloat16));

  auto pairAt = [&](size_t q) -> size_t {
    if (q >= cs) return SIZE_MAX;
    const unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    const int c = t / (R / 8), r = (t % (R / 8)) * 8;
    const size_t row = row0 + r;
    cp16Ptr(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit(); cpWait<0>(); __syncthreads();
  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e];
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float x = (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();

  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = Woutt + ((size_t)nC * C + k0) * 32 + c0_;
#pragma unroll
    for (int it = 0; it < 4; ++it) cp16Ptr(w + it * 32 * 32, s + it * 32 * 32, true);
    cpCommit();
  };
  auto WsG = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_G); };
  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = WsG(st);
    const half* s = Wq384 + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 8; ++it) cp16Ptr(w + sw64(k0 + it * 16, c0), s + (size_t)it * 16 * NQ, true);
    cpCommit();
  };
  issueOut(0, 0);

  size_t prIdx[2];
  const __nv_bfloat16* pr2[2];
  const half* gr2[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
    pr2[h] = reinterpret_cast<const __nv_bfloat16*>(pair) + (live[h] ? prIdx[h] : 0) * C + tig * 8;
    gr2[h] = t2In + (live[h] ? row : 0) * C + tig * 8;
  }

  uint32_t zNew[2][4][4];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h] = *reinterpret_cast<const uint4*>(gr2[h] + nC * 32);
        pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + nC * 32);
      }
    }
    cpWait<0>(); __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueG(0, 1);
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], su(w + stageSw<32>(kl, cl)));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], su(w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl)));
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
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
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zNew[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        float2 v = bf2f(*reinterpret_cast<const __nv_bfloat162*>(&ps[s]));
        v.x += __uint_as_float(ov[0][s]) * sigm(g2.x);
        v.y += __uint_as_float(ov[1][s]) * sigm(g2.y);
        const __nv_bfloat162 b = f2bf(v.x, v.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zNew[h][nC][s] = o[s];
        const float2 zf = bf2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(const_cast<__nv_bfloat16*>(pr2[h]) + nC * 32) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 v0 = bf2f(*reinterpret_cast<const __nv_bfloat162*>(&zNew[0][nC][s]));
      const float2 v1 = bf2f(*reinterpret_cast<const __nv_bfloat162*>(&zNew[1][nC][s]));
      const float d0x = v0.x - mean0, d0y = v0.y - mean0, d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y; q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      const float2 v0 = bf2f(*reinterpret_cast<const __nv_bfloat162*>(&zNew[0][nC][s]));
      const float2 v1 = bf2f(*reinterpret_cast<const __nv_bfloat162*>(&zNew[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: GridRow Q(64)|K(64)|V(128)|G(128) = 6 chunks of 64 cols + inline bias
  for (int j = 0; j < NCHUNKS; ++j) {
    const int st = (j & 1) ^ 1;
    float2 qbv[8];
    if (qb && j >= 4) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + (j - 4) * 64 + nt * 8 + tig * 2));
    }
    cpWait<0>(); __syncthreads();
    if (j + 1 < NCHUNKS) issueG(j + 1, st ^ 1);
    else {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = WsG(st ^ 1);
#pragma unroll
      for (int it = 0; it < 2; ++it)
        cp16Ptr(Wbs + stageSw<16>(kb0 + it * 64, cb0), Wb + (size_t)(kb0 + it * 64) * 16 + cb0, true);
      cpCommit();
    }
    const half* w = WsG(st);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], su(w + sw64(kl, cl)));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], su(w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl)));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], su(w + sw64((ks + 1) * 16 + kl, cl)));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (qb && j >= 4) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y;
        acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y;
      }
    }
    if (__any_sync(~0u, live[0] || live[1])) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wA[q] = pack2(acc[h4 * 4 + q][0], acc[h4 * 4 + q][1]);
          wB[q] = pack2(acc[h4 * 4 + q][2], acc[h4 * 4 + q][3]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (live[0]) *reinterpret_cast<uint4*>(qkvgOut384 + prIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgOut384 + prIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
  cpWait<0>(); __syncthreads();
  const half* Wbs = WsG(1);
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], su(Wbs + stageSw<16>(kl, cl)));
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int cur = ks & 1;
    if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], su(Wbs + stageSw<16>((ks + 1) * 16 + kl, cl)));
    mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
  }
  const int h0 = tig * 2;
  if (h0 < heads) {
    auto stB = [&](size_t p, float v0, float v1) {
      if (p == SIZE_MAX) return;
      const unsigned pu = (unsigned)p, pi = pu / nu, pj = pu - pi * nu;
      half* d0 = biasOut + ((size_t)h0 * nu + pi) * biasStride;
      d0[pj] = __float2half(v0 * LOG2E);
      if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasOut + ((size_t)(h0 + 1) * nu + pi) * biasStride;
        d1[pj] = __float2half(v1 * LOG2E);
        if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(prIdx[0], bacc[0][0], bacc[0][1]);
    stB(prIdx[1], bacc[0][2], bacc[0][3]);
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Woutt; (void)t2In; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)Wq384; (void)Wb; (void)qb; (void)qkvgOut384;
  (void)biasOut; (void)n; (void)np; (void)cs; (void)heads; (void)biasStride;
#endif
}

// ============================================================================
// 3. 16-bit 2-CTA/SM GridIn QKV(384) + Bias (6 chunks vs stock 8, 48 KB SMEM)
// ============================================================================
template <bool HACC>
__global__ void __launch_bounds__(256, 2)
gridIn16MlaK(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
             const half* __restrict__ Wq384, half* __restrict__ out384,
             int n, int row0, int rows, int wRows, bool tr,
             const half* __restrict__ Wb, half* __restrict__ bias, int heads, int stride, bool swap,
             unsigned* __restrict__ pvOvf) {
#if PMLA_SM80
  constexpr int WARPS = 8, C = 128, NC = 64, NQ = 384, CHUNKS = 6, KS = 8;
  constexpr size_t STAGE = (size_t)C * NC * 2; // 16 KB (2*STAGE + 16 KB Ys = 48 KB -> wait: 1*STAGE W + Xs? No: ping-pong W takes 2*16=32 KB!)
  // Wait: check SMEM layout carefully!
  // In gridInP16K: STAGE=16 KB, SMEM=48 KB:
  //   [0..16KB)   = W stage 0
  //   [16..32KB)  = W stage 1  (and during LN prologue, Xs sits in [16..48KB) = 8 warps * 16*128*2 = 32 KB!
  //                             Then after ldsm4 into xa[8][4] registers + __syncthreads(), [16..48KB) is FREE!)
  //   [32..48KB)  = Ys (8 warps * 16*64*2 = 16 KB)!
  // TOTAL = 48 KB (2 CTAs/SM)! Exact same reuse trick as gridInP16K!
  const bool hasBias = bias != nullptr;
  const int items = CHUNKS + (hasBias ? 1 : 0);
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Xs = smem + STAGE + (size_t)warp * 16 * C * 2;
  unsigned char* Ys = smem + 2 * STAGE + (size_t)warp * 16 * NC * 2;
  auto xAt = [](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto wAt = [](int k, int c) { return k * NC * 2 + (((c >> 3) ^ (k & 7)) << 4); };
  auto yAt16 = [](int r, int c) { return r * NC * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };

  const unsigned per = ((unsigned)n + 15u) / 16u, tiles = per * (unsigned)rows;
  const bool biasOnlyBlk = ((blockIdx.x * (unsigned)WARPS) / per) >= (unsigned)wRows;
  if (!hasBias && biasOnlyBlk) return;

  const int k0 = tid / (NC / 8), c0 = (tid % (NC / 8)) * 8;
  auto issueW = [&](int j, int st) {
    unsigned char* d = smem + (size_t)st * STAGE;
    if (hasBias && j == CHUNKS) {
      const int k = tid >> 1, c = (tid & 1) * 8;
      cp16(su(d + k * 48 + c * 2), Wb + (size_t)k * 16 + c, true);
    } else {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int k = k0 + it * 32;
        cp16(su(d + wAt(k, c0)), Wq384 + (size_t)k * NQ + j * NC + c0, true);
      }
    }
    cpCommit();
  };

  const unsigned t = blockIdx.x * WARPS + warp;
  const bool live = t < tiles;
  const unsigned gr = live ? t / per : 0u, p0 = live ? (t - gr * per) * 16u : 0u, G = (unsigned)row0 + gr;
  const int len = !live ? 0 : (p0 + 16u > (unsigned)n ? n - (int)p0 : 16);
  const bool inW = live && gr < (unsigned)wRows;
  const int wlen = inW ? len : 0;

  issueW(biasOnlyBlk ? CHUNKS : 0, 0);

  // Two-pass exact LayerNorm of 16x128 bf16 rows -> Xs (in [16..48KB), while W[0] loads into [0..16KB)!)
  const float4 sc = __ldg(reinterpret_cast<const float4*>(lnScale + lane * 4));
  const float4 of = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 4));
  for (int r = 0; r < 16; ++r) {
    float4 y = {0.f, 0.f, 0.f, 0.f};
    if (r < len) {
      const size_t idx = tr ? ((size_t)(p0 + r) * n + G) : ((size_t)G * n + p0 + r);
      const uint2 raw = *reinterpret_cast<const uint2*>(pair + idx * C + lane * 4);
      const float2 lo = bf2f(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
      const float2 hi = bf2f(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
      y = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    float s = y.x + y.y + y.z + y.w;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mn = s * (1.f / 128.f);
    y.x -= mn; y.y -= mn; y.z -= mn; y.w -= mn;
    float q = y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    const float inv = rsqrtf(q * (1.f / 128.f) + 1e-5f);
    const uint32_t h0 = pack2(y.x * inv * sc.x + of.x, y.y * inv * sc.y + of.y);
    const uint32_t h1 = pack2(y.z * inv * sc.z + of.z, y.w * inv * sc.w + of.w);
    *reinterpret_cast<uint2*>(Xs + xAt(r, lane * 4)) = make_uint2(h0, h1);
  }
  __syncwarp();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], su(Xs + xAt(lane & 15, ks * 16 + (lane >> 4) * 8)));

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const size_t pos = (size_t)gr * n + p0;
  int st = 0;
  if (!biasOnlyBlk) {
    const int r_base = lane >> 3, c_out = (lane & 7) * 8;
#pragma unroll 1
    for (int j = 0; j < CHUNKS; ++j, st ^= 1) {
      cpWait<0>(); __syncthreads(); // First iteration sync also ensures ALL warps finished reading Xs!
      if (j + 1 < items) issueW(j + 1, st ^ 1);
      const unsigned char* w = smem + (size_t)st * STAGE;
      using AT = std::conditional_t<HACC, uint32_t, float>;
      AT acc[8][HACC ? 2 : 4] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], su(w + wAt(kl, cl)));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {
          const int cur = (ks * 4 + n2) & 1;
          if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], su(w + wAt(ks * 16 + kl, (n2 + 1) * 16 + cl)));
          else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], su(w + wAt((ks + 1) * 16 + kl, cl)));
          if constexpr (HACC) {
            mma16816h(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
            mma16816h(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
          } else {
            mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
            mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
          }
        }
      }
      if constexpr (HACC) {
        if (pvOvf) {
          uint32_t ca = 0u, cb = 0u, zero = 0u;
          asm volatile("" : "+r"(zero));
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(ca) : "r"(acc[nt][0]), "r"(zero));
            asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(cb) : "r"(acc[nt][1]), "r"(zero));
          }
          if ((g < wlen && (ca & 0x7FFF7FFFu)) || (g + 8 < wlen && (cb & 0x7FFF7FFFu))) atomicExch(pvOvf, 1u);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + tig * 2;
        if constexpr (HACC) {
          *reinterpret_cast<uint32_t*>(Ys + yAt16(g, c))     = acc[nt][0];
          *reinterpret_cast<uint32_t*>(Ys + yAt16(g + 8, c)) = acc[nt][1];
        } else {
          *reinterpret_cast<uint32_t*>(Ys + yAt16(g, c))     = pack2(acc[nt][0], acc[nt][1]);
          *reinterpret_cast<uint32_t*>(Ys + yAt16(g + 8, c)) = pack2(acc[nt][2], acc[nt][3]);
        }
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = i * 4 + r_base;
        if (r < wlen)
          *reinterpret_cast<uint4*>(out384 + (pos + r) * NQ + j * NC + c_out) =
              *reinterpret_cast<const uint4*>(Ys + yAt16(r, c_out));
      }
      __syncwarp();
    }
  }
  if (hasBias) {
    cpWait<0>(); __syncthreads();
    const half* w = reinterpret_cast<const half*>(smem + (size_t)st * STAGE);
    float acc[4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], su(w + kl * 24 + cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(f[cur ^ 1], su(w + ((ks + 1) * 16 + kl) * 24 + cl));
      mma16816(acc, xa[ks], f[cur][0], f[cur][1]);
    }
    if (swap == tr) {
      half* Bs = reinterpret_cast<half*>(Ys);
      Bs[tig * 40 + g] = __float2half(LOG2E * acc[0]); Bs[tig * 40 + 20 + g] = __float2half(LOG2E * acc[1]);
      Bs[tig * 40 + g + 8] = __float2half(LOG2E * acc[2]); Bs[tig * 40 + 20 + g + 8] = __float2half(LOG2E * acc[3]);
      __syncwarp();
      const int h = lane & 7, e = (lane >> 3) * 4;
      if (h < heads && e < len)
        *reinterpret_cast<uint2*>(bias + ((size_t)h * n + G) * stride + p0 + e) = *reinterpret_cast<const uint2*>(Bs + h * 20 + e);
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int h = tig * 2 + (e & 1), r = g + (e >> 1) * 8;
        if (h < heads && r < len) bias[((size_t)h * n + p0 + r) * stride + G] = __float2half(LOG2E * acc[e]);
      }
    }
  }
#else
  (void)pair; (void)lnScale; (void)lnOffset; (void)Wq384; (void)out384;
  (void)n; (void)row0; (void)rows; (void)wRows; (void)tr; (void)Wb; (void)bias;
  (void)heads; (void)stride; (void)swap; (void)pvOvf;
#endif
}

// ============================================================================
// 4. 16-bit D_QK=16, D_V=32 L2-Tiled Flash Attention (BK=32, 2 CTAs/SM, 28 KB SMEM)
//    Exact 1/sqrt(32) scale preserved; 1 QK mma16816h + 2x16 PV halves; 0 spills!
// ============================================================================
// Each masked FP16 exponent is at most 0x7c00. Only an all-ones
// exponent sets bit 15 after adding 0x0400, with no cross-lane carry.
__device__ __forceinline__ uint32_t nonfiniteHalf8(uint4 v) {
  auto mark = [](uint32_t u) { return (u & 0x7c007c00u) + 0x04000400u; };
  return (mark(v.x) | mark(v.y) | mark(v.z) | mark(v.w)) & 0x80008000u;
}

__global__ void __launch_bounds__(256, 2)
fg2rl2DqK16K(const half* __restrict__ qkvg384, const half* __restrict__ bias, int biasStride,
             half* __restrict__ out, int n, int heads, float scale, size_t rowsTotal, int sw,
             unsigned* __restrict__ pvOvf) {
#if PMLA_SM80
  constexpr int WARPS = 4, MT = 2, BK = 32, RR = 2, DQK_ = 16, DV_ = 32, BQ = 128, LDB = 32;
  constexpr int NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr size_t K_BYTES = (size_t)BK * DQK_ * 2;
  constexpr size_t V_BYTES = (size_t)BK * DV_ * 2;
  constexpr size_t KV_BYTES = K_BYTES + V_BYTES;
  constexpr size_t STAGE = (size_t)RR * KV_BYTES + (size_t)BQ * LDB * 2;
  static_assert(2u * STAGE == SMEM_FG2R_DQK16, "fg2r dqk16 smem");
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int rg = (int)threadIdx.x / NTR, tr = (int)threadIdx.x % NTR;
  const int warp = tr >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rowsTotal + RR - 1) / RR;
  size_t b, qt;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, perHeadBlocks = perHead * nq;
    const size_t r = L % perHeadBlocks, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / perHeadBlocks) * perHead + group * sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads; qt = blockIdx.x;
  } else { b = blockIdx.y; qt = blockIdx.x; }
  const int h = (int)(b / perHead);
  size_t rl = (b % perHead) * RR + rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;

  const int Wqk = heads * DQK_, Wv = heads * DV_;
  const size_t posStride = (size_t)(2 * Wqk + 2 * Wv); // 384
  const size_t rowStride = (size_t)n * posStride;
  const size_t outPosStride = (size_t)Wv;
  const size_t outRowStride = (size_t)n * outPosStride;
  const half* rowBase = qkvg384 + rl * rowStride;
  const half* qBase = rowBase + h * DQK_;
  const half* kBase = rowBase + Wqk + h * DQK_;
  const half* vBase = rowBase + 2 * Wqk + h * DV_;
  const half* gBase = rowBase + 2 * Wqk + Wv + h * DV_;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  constexpr int K_CHUNKS = BK * (DQK_ / 8); // 64 (<= NTR=128)
  constexpr int B_CHUNKS = BQ * (BK / 8);   // 512 (== 2*NT)
  constexpr int B_PER = B_CHUNKS / NT;      // 2

  const bool kValid = (tr < K_CHUNKS);
  const int kJj = kValid ? (tr / (DQK_ / 8)) : 0;
  const int kCol = kValid ? ((tr % (DQK_ / 8)) * 8) : 0;
  const int kOff = kValid ? fa2K16(kJj, kCol) * 2 : 0;
  const half* kCur = kBase + (size_t)kJj * posStride + kCol;

  const int vJj = tr / (DV_ / 8), vCol = (tr % (DV_ / 8)) * 8;
  const int vOff = fa2Kv32(vJj, vCol) * 2;
  const half* vCur = vBase + (size_t)vJj * posStride + vCol;

  const half* bCur[B_PER]; int bOff[B_PER], bC[B_PER]; bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    const int u = k * NT + (int)threadIdx.x, qi = u / (BK / 8), c8 = u % (BK / 8), c = c8 * 8, i = q0 + qi;
    bRow[k] = (i < n); bC[k] = c;
    bOff[k] = (qi * LDB + bSwz32(qi, c8)) * 2;
    bCur[k] = biasHead + (size_t)(bRow[k] ? i : 0) * biasStride + c;
  }

  const size_t kvStep = (size_t)BK * posStride;
  const uint32_t kRgOff = (uint32_t)(rg * KV_BYTES);
  const uint32_t bStOff = (uint32_t)(RR * KV_BYTES);
  auto issue = [&](int j0, int st) {
    const uint32_t stBase = sb + (uint32_t)(st * STAGE);
    const uint32_t K = stBase + kRgOff, V = K + (uint32_t)K_BYTES, B = stBase + bStOff;
    const bool last = j0 + BK > n;
    if (!last) {
      if (kValid) { cp16(K + (uint32_t)kOff, kCur, true); kCur += kvStep; }
      cp16(V + (uint32_t)vOff, vCur, true); vCur += kvStep;
#pragma unroll
      for (int k = 0; k < B_PER; ++k) {
        cp16(B + (uint32_t)bOff[k], bRow[k] ? bCur[k] : biasHead, bRow[k]);
        bCur[k] += BK;
      }
      cpCommit(); return;
    }
    if (kValid) { const bool ok = j0 + kJj < n; cp16(K + (uint32_t)kOff, ok ? kCur : kBase, ok); }
    { const bool ok = j0 + vJj < n; cp16(V + (uint32_t)vOff, ok ? vCur : vBase, ok); }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = bRow[k] && j0 + bC[k] < n;
      cp16(B + (uint32_t)bOff[k], ok ? bCur[k] : biasHead, ok);
    }
    cpCommit();
  };
  issue(0, 0);

  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    const float2 f = __half22float2(*reinterpret_cast<const half2*>(qBase + (size_t)i * posStride + e));
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  auto ib = [&](int mt) { return q0 + warp * 16 * MT + mt * 16 + g; };
  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int e = tig * 2;
    qa[mt][0] = q2(ib(mt), e);     qa[mt][1] = q2(ib(mt) + 8, e);
    qa[mt][2] = q2(ib(mt), e + 8); qa[mt][3] = q2(ib(mt) + 8, e + 8);
  }
  uint32_t o[MT][4][2] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bCAdd = lane >> 4;
  const int kLaneRow = ((lane >> 4) * 8) + (lane & 7);
  const int kLaneCol = ((lane >> 3) & 1) * 8;

  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    if (warpLive) {
      const uint32_t stBase = sb + (uint32_t)(st * STAGE);
      const uint32_t K = stBase + kRgOff, V = K + (uint32_t)K_BYTES, B = stBase + bStOff;
      uint32_t sh[MT][4][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int qr = warp * 16 * MT + mt * 16 + bRowL;
#pragma unroll
        for (int nt = 0; nt < 4; nt += 2) {
          uint32_t r4[4];
          ldsm4(r4, B + (uint32_t)((qr * LDB + bSwz32(bRowL, nt + bCAdd)) * 2));
          sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
        }
      }
      uint32_t kb[2][4];
      ldsm4(kb[0], K + (uint32_t)(fa2K16(kLaneRow, kLaneCol) * 2));
      if (tile == tiles - 1) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int jg = tile * BK + nt * 8 + tig * 2;
            if (jg >= n)     { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        const int cur = np & 1;
        if (np + 1 < 2) ldsm4(kb[cur ^ 1], K + (uint32_t)(fa2K16(16 + kLaneRow, kLaneCol) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][2 * np],     qa[mt], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][2 * np + 1], qa[mt], kb[cur][2], kb[cur][3]);
        }
      }
      __half2 hn[MT][2]; float t0_[MT], t1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 4; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      }
      bool full = true;
      if (tile > 0) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) over |= t0_[mt] > mx[mt][0] + 4.f || t1_[mt] > mx[mt][1] + 4.f;
        full = __any_sync(~0u, over);
        if (!full) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0] + 8.f); hn[mt][1] = __float2half2_rn(mx[mt][1] + 8.f); }
        }
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], V + (uint32_t)(fa2Kv32(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
      if (full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          if (tile == 0) {
            const float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
            mx[mt][0] = n0; mx[mt][1] = n1;
            hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1)); }
            lsum0[mt] *= c0; lsum2[mt] *= c1;
            hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
          pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
          pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
          pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
          mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
        }
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int cur = (t * 2 + (et >> 1)) & 1;
          if (et + 2 < 4) ldsm4t(vb[cur ^ 1], V + (uint32_t)(fa2Kv32(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8) * 2));
          else if (t + 1 < 2) ldsm4t(vb[cur ^ 1], V + (uint32_t)(fa2Kv32(16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
            mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
          }
        }
      }
    }
  }
  __syncthreads();
  if (!warpLive || !live) return;
  uint32_t bad = 0u;
  uint8_t* Os = smem + (size_t)(threadIdx.x >> 5) * (16 * 64);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
    const int i0 = ib(mt), i1 = i0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(gBase + (size_t)i0 * posStride + e) : half2{};
      const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(gBase + (size_t)i1 * posStride + e) : half2{};
      const float2 a = __half22float2(ga), b2 = __half22float2(gb);
      const half2 z0 = __floats2half2_rn(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
      const half2 z1 = __floats2half2_rn(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
      *reinterpret_cast<half2*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4) = z0;
      *reinterpret_cast<half2*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = z1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u >> 2, c = u & 3, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i >= n) continue;
      const uint4 v = *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
      bad |= nonfiniteHalf8(v);
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * DV_ + c * 8) = v;
    }
    __syncwarp();
  }
  // The early return is warp-uniform. Vote after the partial row loop.
  if (__any_sync(0xffffffffu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)pvOvf;
  (void)qkvg384; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)rowsTotal; (void)sw;
#endif
}

// ============================================================================
// 5. 8-bit Ada (sm_89) 2-CTA/SM GridIn Q8(64B)+K8(64B)+VT8(128B)+G16(128H)+Bias
//    6 chunks vs stock 8, 48 KB SMEM, pvOvf guarded before saturation.
// ============================================================================
__global__ void __launch_bounds__(256, 2)
gridInP16Q8MlaK(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const half* __restrict__ Wq384, uint8_t* __restrict__ q8Out, half* __restrict__ g16Out,
                uint8_t* __restrict__ k8Out, uint8_t* __restrict__ vt8Out,
                int n, int row0, int rows, int wRows, bool tr,
                const half* __restrict__ Wb, half* __restrict__ bias, int heads, int stride, bool swap,
                float q8s, unsigned* __restrict__ pvOvf
#if LF_VSMOOTH_SM89
                , const float* __restrict__ vCorr = nullptr
#endif
                ) {
#if PMLA_SM89_F8
  constexpr int WARPS = 8, C = 128, NC = 64, NQ = 384, CHUNKS = 6, KS = 8, WQ_V = 128;
  constexpr size_t STAGE = (size_t)C * NC * 2;
  const bool hasBias = bias != nullptr;
  const int items = CHUNKS + (hasBias ? 1 : 0);
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Xs = smem + STAGE + (size_t)warp * 16 * C * 2;
  unsigned char* Ys = smem + 2 * STAGE + (size_t)warp * 16 * NC * 2;
  auto xAt = [](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto wAt = [](int k, int c) { return k * NC * 2 + (((c >> 3) ^ (k & 7)) << 4); };
  auto yAt16 = [](int r, int c) { return r * NC * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto yAt8  = [](int r, int c) { return r * NC + (((c >> 4) ^ ((r >> 1) & 3)) << 4) + (c & 15); };

  const unsigned per = ((unsigned)n + 15u) / 16u, tiles = per * (unsigned)rows, nk = ((unsigned)n + 63u) & ~63u;
  const bool biasOnlyBlk = ((blockIdx.x * (unsigned)WARPS) / per) >= (unsigned)wRows;
  if (!hasBias && biasOnlyBlk) return;

  const int k0 = tid / (NC / 8), c0 = (tid % (NC / 8)) * 8;
  auto issueW = [&](int j, int st) {
    unsigned char* d = smem + (size_t)st * STAGE;
    if (hasBias && j == CHUNKS) {
      const int k = tid >> 1, c = (tid & 1) * 8;
      cp16(su(d + k * 48 + c * 2), Wb + (size_t)k * 16 + c, true);
    } else {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int k = k0 + it * 32;
        cp16(su(d + wAt(k, c0)), Wq384 + (size_t)k * NQ + j * NC + c0, true);
      }
    }
    cpCommit();
  };

  const unsigned t = blockIdx.x * WARPS + warp;
  const bool live = t < tiles;
  const unsigned gr = live ? t / per : 0u, p0 = live ? (t - gr * per) * 16u : 0u, G = (unsigned)row0 + gr;
  const int len = !live ? 0 : (p0 + 16u > (unsigned)n ? n - (int)p0 : 16);
  const bool inW = live && gr < (unsigned)wRows;
  const int wlen = inW ? len : 0;

  issueW(biasOnlyBlk ? CHUNKS : 0, 0);

  const float4 sc = __ldg(reinterpret_cast<const float4*>(lnScale + lane * 4));
  const float4 of = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 4));
  for (int r = 0; r < 16; ++r) {
    float4 y = {0.f, 0.f, 0.f, 0.f};
    if (r < len) {
      const size_t idx = tr ? ((size_t)(p0 + r) * n + G) : ((size_t)G * n + p0 + r);
      const uint2 raw = *reinterpret_cast<const uint2*>(pair + idx * C + lane * 4);
      const float2 lo = bf2f(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
      const float2 hi = bf2f(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
      y = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    float s = y.x + y.y + y.z + y.w;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mn = s * (1.f / 128.f);
    y.x -= mn; y.y -= mn; y.z -= mn; y.w -= mn;
    float q = y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    const float inv = rsqrtf(q * (1.f / 128.f) + 1e-5f);
    const uint32_t h0 = pack2(y.x * inv * sc.x + of.x, y.y * inv * sc.y + of.y);
    const uint32_t h1 = pack2(y.z * inv * sc.z + of.z, y.w * inv * sc.w + of.w);
    *reinterpret_cast<uint2*>(Xs + xAt(r, lane * 4)) = make_uint2(h0, h1);
  }
  __syncwarp();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], su(Xs + xAt(lane & 15, ks * 16 + (lane >> 4) * 8)));

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const size_t pos = (size_t)gr * n + p0;
  int st = 0;
  if (!biasOnlyBlk) {
    auto e2h = [](uint32_t h) -> uint32_t {
      __half2_raw r; r.x = (unsigned short)(h & 0xFFFFu); r.y = (unsigned short)(h >> 16);
      return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
    };
    auto e2qh = [q8s](uint32_t h) -> uint32_t {
      const float2 x = __half22float2(asH2(h));
      const half2 b = __floats2half2_rn(x.x * q8s, x.y * q8s);
      return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&b), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
    };
#pragma unroll 1
    for (int j = 0; j < CHUNKS; ++j, st ^= 1) {
      cpWait<0>(); __syncthreads();
      if (j + 1 < items) issueW(j + 1, st ^ 1);
      const unsigned char* w = smem + (size_t)st * STAGE;
      uint32_t acc[8][2] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], su(w + wAt(kl, cl)));
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {
          const int cur = (ks * 4 + n2) & 1;
          if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], su(w + wAt(ks * 16 + kl, (n2 + 1) * 16 + cl)));
          else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], su(w + wAt((ks + 1) * 16 + kl, cl)));
          mma16816h(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
          mma16816h(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
        }
      }
      if (pvOvf) {
        uint32_t ca = 0u, cb = 0u, zero = 0u;
        asm volatile("" : "+r"(zero));
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(ca) : "r"(acc[nt][0]), "r"(zero));
          asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(cb) : "r"(acc[nt][1]), "r"(zero));
        }
        if ((g < wlen && (ca & 0x7FFF7FFFu)) || (g + 8 < wlen && (cb & 0x7FFF7FFFu))) atomicExch(pvOvf, 1u);
      }
      if (j == 0) {
        // Chunk 0: Q8 (64 bytes/pos contiguous)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c = nt * 8 + tig * 2;
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g, c))     = (uint16_t)e2qh(acc[nt][0]);
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g + 8, c)) = (uint16_t)e2qh(acc[nt][1]);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = i * 8 + g;
          if (r < wlen) *reinterpret_cast<uint4*>(q8Out + (pos + r) * 64u + tig * 16) = *reinterpret_cast<const uint4*>(Ys + yAt8(r, tig * 16));
        }
      } else if (j == 1) {
        // Chunk 1: K8 (64 bytes/pos contiguous)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c = nt * 8 + tig * 2;
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g, c))     = (uint16_t)e2h(acc[nt][0]);
          *reinterpret_cast<uint16_t*>(Ys + yAt8(g + 8, c)) = (uint16_t)e2h(acc[nt][1]);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = i * 8 + g;
          if (r < wlen) *reinterpret_cast<uint4*>(k8Out + (pos + r) * 64u + tig * 16) = *reinterpret_cast<const uint4*>(Ys + yAt8(r, tig * 16));
        }
      } else if (j == 2 || j == 3) {
        // Chunks 2, 3: V8 transposed inline into vt8Out (exact vtPerm64 layout matching flash8hBfw!)
        const int vColOff = (j - 2) * 64;
        const bool odd = (g & 1) != 0, a = g < wlen, b = g + 8 < wlen;
#if LF_VSMOOTH_SM89
        auto e2 = [](float fa, float fb) -> uint32_t {
          const half2 h = __floats2half2_rn(fa, fb);
          return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
        };
#endif
        uint32_t m[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          uint32_t x, y;
#if LF_VSMOOTH_SM89
          if (vCorr) {
            const float2 vc = __ldg(reinterpret_cast<const float2*>(vCorr + vColOff + nt * 8 + tig * 2));
            const float2 f0 = __half22float2(asH2(acc[nt][0]));
            const float2 f1 = __half22float2(asH2(acc[nt][1]));
            x = a ? e2(f0.x - vc.x, f0.y - vc.y) : 0u;
            y = b ? e2(f1.x - vc.x, f1.y - vc.y) : 0u;
          } else
#endif
          {
            x = a ? e2h(acc[nt][0]) : 0u;
            y = b ? e2h(acc[nt][1]) : 0u;
          }
          m[nt] = (x & 0xFFu) | (y & 0xFFu) << 8 | (x & 0xFF00u) << 8 | (y & 0xFF00u) << 16;
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          const uint32_t give = odd ? (m[nt] & 0xFFFFu) | m[nt + 1] << 16 : m[nt] >> 16 | (m[nt + 1] & 0xFFFF0000u);
          const uint32_t got = __shfl_xor_sync(~0u, give, 4);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const uint32_t mine = odd ? m[nt + e] >> 16 : m[nt + e] & 0xFFFFu;
            const uint32_t his  = e ? (got >> 16) : (got & 0xFFFFu);
            const uint32_t lo = odd ? his : mine, hi = odd ? mine : his;
            const uint32_t wd = (lo & 0xFFu) | (hi & 0xFFu) << 8 | (lo & 0xFF00u) << 8 | (hi & 0xFF00u) << 16;
            *reinterpret_cast<uint32_t*>(Ys + ((nt + e) * 8 + tig * 2 + (odd ? 1 : 0)) * 16 + (g >> 1) * 4) = wd;
          }
        }
        __syncwarp();
        if (inW) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            uint8_t* col = vt8Out + ((size_t)gr * WQ_V + vColOff + i * 32 + lane) * nk;
            *reinterpret_cast<uint4*>(col + p0) = *reinterpret_cast<const uint4*>(Ys + (i * 32 + lane) * 16);
            if (p0 + 16u >= (unsigned)n)
              for (unsigned q = p0 + 16u; q < nk; q += 16u) *reinterpret_cast<uint4*>(col + q) = make_uint4(0, 0, 0, 0);
          }
        }
      } else {
        // Chunks 4, 5: Gate16 (128 halves/pos contiguous)
        const int gColOff = (j - 4) * 64;
        const int r_base = lane >> 3, c_out = (lane & 7) * 8;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c = nt * 8 + tig * 2;
          *reinterpret_cast<uint32_t*>(Ys + yAt16(g, c))     = acc[nt][0];
          *reinterpret_cast<uint32_t*>(Ys + yAt16(g + 8, c)) = acc[nt][1];
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = i * 4 + r_base;
          if (r < wlen) *reinterpret_cast<uint4*>(g16Out + (pos + r) * 128u + gColOff + c_out) = *reinterpret_cast<const uint4*>(Ys + yAt16(r, c_out));
        }
      }
      __syncwarp();
    }
  }
  if (hasBias) {
    cpWait<0>(); __syncthreads();
    const half* w = reinterpret_cast<const half*>(smem + (size_t)st * STAGE);
    float acc[4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], su(w + kl * 24 + cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(f[cur ^ 1], su(w + ((ks + 1) * 16 + kl) * 24 + cl));
      mma16816(acc, xa[ks], f[cur][0], f[cur][1]);
    }
    if (swap == tr) {
      half* Bs = reinterpret_cast<half*>(Ys);
      Bs[tig * 40 + g] = __float2half(LOG2E * acc[0]); Bs[tig * 40 + 20 + g] = __float2half(LOG2E * acc[1]);
      Bs[tig * 40 + g + 8] = __float2half(LOG2E * acc[2]); Bs[tig * 40 + 20 + g + 8] = __float2half(LOG2E * acc[3]);
      __syncwarp();
      const int h = lane & 7, e = (lane >> 3) * 4;
      if (h < heads && e < len)
        *reinterpret_cast<uint2*>(bias + ((size_t)h * n + G) * stride + p0 + e) = *reinterpret_cast<const uint2*>(Bs + h * 20 + e);
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int h = tig * 2 + (e & 1), r = g + (e >> 1) * 8;
        if (h < heads && r < len) bias[((size_t)h * n + p0 + r) * stride + G] = __float2half(LOG2E * acc[e]);
      }
    }
  }
#else
  (void)pair; (void)lnScale; (void)lnOffset; (void)Wq384; (void)q8Out; (void)g16Out;
  (void)k8Out; (void)vt8Out; (void)n; (void)row0; (void)rows; (void)wRows; (void)tr;
  (void)Wb; (void)bias; (void)heads; (void)stride; (void)swap; (void)q8s; (void)pvOvf;
#if LF_VSMOOTH_SM89
  (void)vCorr;
#endif
#endif
}

// ============================================================================
// 6. 8-bit Ada (sm_89) D_QK=16, D_V=32 Blocked-FW FP8-FP16acc Flash Attention
//    80 KB SMEM (512t, 128r, 0 spills), halved K8 HBM/L2/SMEM + ldsm2 + pvOvf!
// ============================================================================
#if PMLA_SM89_F8
__device__ __forceinline__ void swizzleBlock8(int sw, size_t perHead, unsigned& b, unsigned& qt) {
  b = blockIdx.y; qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq), left = ph - group * (unsigned)sw;
    const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * (unsigned)sw + within % gsz;
    qt = within / gsz;
  }
}
#endif

__global__ void __launch_bounds__(512, 1)
flash8hBfwDqK16K(const uint8_t* __restrict__ q8, const half* __restrict__ g16,
                 const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
                 const half* __restrict__ bias, int biasStride, half* __restrict__ out,
                 int n, int NK, int heads, size_t rows, int sw, unsigned* __restrict__ pvOvf
#if LF_VSMOOTH_SM89
                 , const float* __restrict__ vCorr = nullptr
#endif
                 ) {
#if PMLA_SM89_F8
  constexpr int WARPS = 2, MT = 4, RR = 8, BQ = 128, BK = 64, DQK_ = 16, D = 32, NT = 8;
  constexpr uint32_t KT = BK * DQK_; // 1024 B
  constexpr uint32_t VT = BK * D;    // 2048 B
  constexpr uint32_t SB = (uint32_t)(BQ * BK * 2 + RR * (KT + VT)); // 40,960 B
  static_assert(2u * SB == SMEM_FLASH8_DQK16 && (size_t)(WARPS * RR) * 1024 <= SMEM_FLASH8_DQK16, "smem layout");
  extern __shared__ __align__(16) uint8_t f8hSm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, mi = lane >> 3, l7 = lane & 7;
  const int rr = warp >> 1, wq = warp & 1, W = heads * D, Wqk = heads * DQK_;
  const unsigned perHead = (unsigned)((rows + RR - 1) / RR);
  unsigned b, qt; swizzleBlock8(sw, perHead, b, qt);
  const int h = (int)(b / perHead), q0 = (int)qt * BQ;
  const unsigned row0 = (b % perHead) * RR;
  const half* const biasH = bias + (size_t)h * n * biasStride;

  auto hRow = [&](unsigned x) -> size_t { return (size_t)(row0 + x) < rows ? (size_t)(row0 + x) : rows - 1; };
  const int wgrp = warp >> 2;
  const uint8_t* const kRow0 = K8 + (hRow((unsigned)wgrp) * n) * (size_t)Wqk + h * DQK_;
  const uint8_t* const kRow1 = K8 + (hRow((unsigned)(wgrp + 4)) * n) * (size_t)Wqk + h * DQK_;
  const uint8_t* const vRow0 = Vt8 + (hRow((unsigned)wgrp) * W + h * 32) * (size_t)NK;
  const uint8_t* const vRow1 = Vt8 + (hRow((unsigned)(wgrp + 4)) * W + h * 32) * (size_t)NK;

  auto load = [&](int j0, uint32_t S) {
    const int br0 = tid >> 3, bc = (tid & 7) * 8;
    const uint32_t bd0 = (uint32_t)(br0 * 128 + (((tid & 7) ^ (br0 & 7)) << 4));
    const bool bOk = (j0 + bc < n);
    const bool q0ok = (q0 + br0 < n) && bOk, q1ok = (q0 + br0 + 64 < n) && bOk;
    const half* const bp = biasH + (size_t)(q0 + br0) * biasStride + bc + j0;
    cp16(S + bd0, q0ok ? bp : biasH, q0ok);
    cp16(S + bd0 + (uint32_t)(64 * 128), q1ok ? bp + (size_t)64 * biasStride : biasH, q1ok);

    // K8 (DQK=16): 128 threads in each warp-group cover BOTH kRow0 (halfG=0) and kRow1 (halfG=1) in 1 cp16!
    const int kx = warp >> 2, kr = tid & 63, halfG = (tid >> 6) & 1;
    const uint32_t kd = (uint32_t)(BQ * 128 + (kx + halfG * 4) * KT + kr * 16);
    const bool kOk = (j0 + kr < n);
    const uint8_t* const kp = halfG ? kRow1 : kRow0;
    cp16(S + kd, kOk ? kp + (size_t)(j0 + kr) * Wqk : K8, kOk);

    const int vc = tid & 3, vr = (tid >> 2) & 31;
    const uint32_t vd0 = (uint32_t)(BQ * 128 + RR * KT + kx * VT + vr * 64 + ((vc ^ ((vr >> 1) & 3)) << 4));
    const uint32_t vOffB = (uint32_t)vr * (uint32_t)NK + (uint32_t)(j0 + vc * 16);
    cp16(S + vd0, vRow0 + vOffB, true);
    cp16(S + vd0 + (uint32_t)(4 * VT), vRow1 + vOffB, true);
    cpCommit();
  };
  load(0, su(f8hSm));

  uint32_t qa[MT][4], o[MT][4][2], lh[MT];
  __half2 mx[MT];
  {
    const size_t row = hRow((unsigned)rr);
    auto q4 = [&](int qi, int e) -> uint32_t {
      if (qi >= n) return 0u;
      return *reinterpret_cast<const uint32_t*>(q8 + (row * n + qi) * (size_t)Wqk + h * DQK_ + e);
    };
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int qb = q0 + (wq * MT + m) * 16 + g;
      qa[m][0] = q4(qb, 4 * t); qa[m][1] = q4(qb + 8, 4 * t);
      qa[m][2] = 0u;            qa[m][3] = 0u;
      lh[m] = 0u; mx[m] = asH2(0xF800F800u);
#pragma unroll
      for (int d = 0; d < 4; ++d) o[m][d][0] = o[m][d][1] = 0u;
    }
  }

  for (int j0 = 0; j0 < n; j0 += BK) {
    const bool last = (j0 + BK >= n);
    const uint32_t st = (uint32_t)((j0 >> 6) & 1);
    const uint32_t S = su(f8hSm) + st * SB;
    cpWait<0>(); __syncthreads();
    if (!last) load(j0 + BK, su(f8hSm) + (st ^ 1u) * SB);
    asm volatile("" ::: "memory");
    if (q0 + wq * 64 >= n) continue;

    const uint32_t kLane = (uint32_t)((lane & 15) * 16);
    const uint32_t bRowOff = (uint32_t)((wq * 64 + l7 + ((lane >> 3) & 1) * 8) * 128);
    const uint32_t Ks = S + (uint32_t)(BQ * 128 + rr * KT) + kLane;
    const uint32_t Vs = S + (uint32_t)(BQ * 128 + RR * KT + rr * VT);

#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m > 0) asm volatile("" ::: "memory");
      uint32_t s[NT][2];
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t kb[2];
        ldsm2(kb, Ks + (uint32_t)(np * 256));
        const uint32_t bSw = (uint32_t)(((np * 2 + (lane >> 4)) ^ l7) << 4);
        uint32_t r4[4];
        ldsm4(r4, S + bRowOff + (uint32_t)(m * 2048) + bSw);
        s[np * 2][0] = r4[0];     s[np * 2][1] = r4[1];
        s[np * 2 + 1][0] = r4[2]; s[np * 2 + 1][1] = r4[3];
        mma8h(s[np * 2],     qa[m], kb[0], 0u);
        mma8h(s[np * 2 + 1], qa[m], kb[1], 0u);
      }
      if (last) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int kk = j0 + nt * 8 + 2 * t;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            if (kk >= n) s[nt][r] = 0xFC00FC00u;
            else if (kk + 1 >= n) s[nt][r] = (s[nt][r] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
      {
        uint32_t a = s[0][0], b2 = s[0][1];
#pragma unroll
        for (int nt = 1; nt < NT; ++nt) { a = maxU(a, s[nt][0]); b2 = maxU(b2, s[nt][1]); }
        uint32_t bm = maxU(__byte_perm(a, b2, 0x5410u), __byte_perm(a, b2, 0x7632u));
        const bool need = (j0 == 0) || (asU32(__hgt2(asH2(bm), __hadd2(mx[m], asH2(0x38003800u)))) != 0u);
        if (__any_sync(0xFFFFFFFFu, need)) {
          bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
          bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
          const __half2 nm = __hmax2(mx[m], asH2(bm));
          const uint32_t sc = (j0 == 0) ? 0u : ex2h2(asU32(__hsub2(mx[m], nm)));
          mx[m] = nm;
          lh[m] = mulU(lh[m], sc);
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
#pragma unroll
            for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
          }
        }
      }
      auto exp2E4 = [&](uint32_t s0, uint32_t s1, uint32_t hnp) -> uint32_t {
        return e4m3x2(ex2h2(asU32(__hsub2(asH2(s0), asH2(hnp))))) |
               (e4m3x2(ex2h2(asU32(__hsub2(asH2(s1), asH2(hnp))))) << 16);
      };
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t bq = asU32(__hsub2(mx[m], asH2(0x40004000u)));
        const uint32_t hn0 = __byte_perm(bq, bq, 0x1010u), hn1 = __byte_perm(bq, bq, 0x3232u);
        uint32_t pa[4];
#pragma unroll
        for (int x = 0; x < 4; ++x)
          pa[x] = exp2E4(s[kt * 4 + (x & 2)][x & 1], s[kt * 4 + (x & 2) + 1][x & 1], (x & 1) ? hn1 : hn0);
        mma8h_lsum(lh[m], pa);
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int r = et * 8 + (mi >> 1) * 8 + l7, c = kt * 2 + (mi & 1);
          uint32_t vb[4];
          ldsm4(vb, Vs + (uint32_t)(r * BK + ((c ^ ((r >> 1) & 3)) << 4)));
          mma8h(o[m][et],     pa, vb[0], vb[1]);
          mma8h(o[m][et + 1], pa, vb[2], vb[3]);
        }
      }
      if (!last) {
        uint32_t om0 = o[m][0][0] & 0x7FFF7FFFu, om1 = o[m][0][1] & 0x7FFF7FFFu;
#pragma unroll
        for (int d = 1; d < 4; ++d) { om0 = maxU(om0, o[m][d][0] & 0x7FFF7FFFu); om1 = maxU(om1, o[m][d][1] & 0x7FFF7FFFu); }
        const uint32_t om = maxU(__byte_perm(om0, om1, 0x5410u), __byte_perm(om0, om1, 0x7632u));
        const uint32_t kf = asU32(__hmax2(__hgt2(asH2(lh[m]), asH2(0x60006000u)), __hgt2(asH2(om), asH2(0x70007000u))));
        if (__any_sync(0xFFFFFFFFu, kf != 0u)) {
          uint32_t kr = maxU(kf, __shfl_xor_sync(0xFFFFFFFFu, kf, 1));
          kr = maxU(kr, __shfl_xor_sync(0xFFFFFFFFu, kr, 2));
          mx[m] = __hfma2(asH2(kr), asH2(0x40004000u), mx[m]);
          const uint32_t sc = asU32(__hfma2(asH2(kr), asH2(0xBA00BA00u), asH2(0x3C003C00u)));
          lh[m] = mulU(lh[m], sc);
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
#pragma unroll
            for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
          }
        }
      }
      asm volatile("" : "+r"(lh[m]), "+r"(o[m][0][0]), "+r"(o[m][3][1]) :: "memory");
    }
  }

  __syncthreads();
  uint32_t tidE;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidE));
  const int laneE = (int)(tidE & 31u), warpE = (int)(tidE >> 5);
  const int gE = laneE >> 2, tE = laneE & 3, rrE = warpE >> 1, wqE = warpE & 1, WE = heads * D;
  unsigned perHeadE = (unsigned)((rows + RR - 1) / RR);
  asm volatile("" : "+r"(perHeadE));
  unsigned be, qte; swizzleBlock8(sw, perHeadE, be, qte);
  const int he = (int)(be / perHeadE), q0e = (int)qte * BQ;
  const size_t row = (size_t)(be % perHeadE) * RR + rrE;
  if (row >= rows || q0e + wqE * 64 >= n) return;
  uint8_t* const Os = f8hSm + (size_t)warpE * 1024;
  auto gate = [&](uint32_t v, uint32_t gt) -> uint32_t {
    const float2 a = __half22float2(asH2(v)), f = __half22float2(asH2(gt));
    return asU32(__floats2half2_rn(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y))));
  };
  uint32_t bad = 0u;
#if LF_VSMOOTH_SM89
  float2 vc[4] = {};
  if (vCorr) {
#pragma unroll
    for (int d = 0; d < 4; ++d)
      vc[d] = __ldg(reinterpret_cast<const float2*>(vCorr + he * 32 + d * 8 + tE * 2));
  }
#endif
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const float2 lf = __half22float2(asH2(lh[m]));
    const float inv0 = ((lh[m] & 0x7C00u) == 0x7C00u) ? __int_as_float(0x7FC00000) : (1.f / lf.x);
    const float inv1 = ((lh[m] & 0x7C000000u) == 0x7C000000u) ? __int_as_float(0x7FC00000) : (1.f / lf.y);
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const float2 ov0 = __half22float2(asH2(o[m][d][0]));
      const float2 ov1 = __half22float2(asH2(o[m][d][1]));
#if LF_VSMOOTH_SM89
      *reinterpret_cast<uint32_t*>(Os + gE * 64 + d * 16 + tE * 4) =
          asU32(__floats2half2_rn(fmaf(ov0.x, inv0, vc[d].x), fmaf(ov0.y, inv0, vc[d].y)));
      *reinterpret_cast<uint32_t*>(Os + (gE + 8) * 64 + d * 16 + tE * 4) =
          asU32(__floats2half2_rn(fmaf(ov1.x, inv1, vc[d].x), fmaf(ov1.y, inv1, vc[d].y)));
#else
      *reinterpret_cast<uint32_t*>(Os + gE * 64 + d * 16 + tE * 4) = asU32(__floats2half2_rn(ov0.x * inv0, ov0.y * inv0));
      *reinterpret_cast<uint32_t*>(Os + (gE + 8) * 64 + d * 16 + tE * 4) = asU32(__floats2half2_rn(ov1.x * inv1, ov1.y * inv1));
#endif
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = laneE + 32 * i, rw = idx >> 2, c = idx & 3, q = q0e + (wqE * MT + m) * 16 + rw;
      if (q < n) {
        uint4 v = *reinterpret_cast<const uint4*>(Os + rw * 64 + c * 16);
        bad |= nonfiniteHalf8(v);
        const uint4 gt = *reinterpret_cast<const uint4*>(g16 + (row * n + q) * (size_t)WE + he * 32 + c * 8);
        v.x = gate(v.x, gt.x); v.y = gate(v.y, gt.y); v.z = gate(v.z, gt.z); v.w = gate(v.w, gt.w);
        bad |= nonfiniteHalf8(v);
        *reinterpret_cast<uint4*>(out + (row * n + q) * (size_t)WE + he * 32 + c * 8) = v;
      }
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && laneE == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)q8; (void)g16; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)pvOvf;
#if LF_VSMOOTH_SM89
  (void)vCorr;
#endif
#endif
}

// ============================================================================
// Host Launchers & Readiness Probe
// ============================================================================
int readyMask(int cc) {
  int mask = 0;
  auto cfg = [](auto k, int minPtx, size_t smem) -> bool {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (a.ptxVersion < minPtx || a.numRegs <= 4) return false;
    if (smem > 49152 && cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
      (void)cudaGetLastError(); return false;
    }
    if (smem <= 49152 && smem > 0) {
      const cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      if (e != cudaSuccess && cudaPeekAtLastError() == e) (void)cudaGetLastError();
    }
    return true;
  };
  if (cc == 80 || cc == 86 || cc == 89 || cc == 120 || cc == 121) {
    const bool ok16 = cfg(toutGin80MlaK, 80, SMEM_TOUT_GIN_MLA) &&
                      cfg(gridIn16MlaK<true>, 80, SMEM_GRIDIN_MLA) &&
                      cfg(gridIn16MlaK<false>, 80, SMEM_GRIDIN_MLA) &&
                      cfg(fg2rl2DqK16K, 80, SMEM_FG2R_DQK16);
    if (ok16) mask |= 1;
  }
#if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
  if (cc == 89) {
    cudaFuncAttributes a1{}, a2{};
    const bool ok8 = (cudaFuncGetAttributes(&a1, gridInP16Q8MlaK) == cudaSuccess && a1.binaryVersion == 89 && a1.ptxVersion >= 89 && a1.numRegs > 4) &&
                     (cudaFuncGetAttributes(&a2, flash8hBfwDqK16K) == cudaSuccess && a2.binaryVersion == 89 && a2.ptxVersion >= 89 && a2.numRegs > 4) &&
                     (cudaFuncSetAttribute(gridInP16Q8MlaK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_GRIDIN_MLA) == cudaSuccess) &&
                     (cudaFuncSetAttribute(flash8hBfwDqK16K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_FLASH8_DQK16) == cudaSuccess);
    if (ok8) mask |= 2;
    else (void)cudaGetLastError();
  }
#endif
  return mask;
}

bool solveBlock(const Workspace& ws, cublasHandle_t handle, cudaStream_t stream,
                const __nv_bfloat16* pair, int n,
                const float* gamRow, const float* betRow, const half* wqRow512,
                const float* gamCol, const float* betCol, const half* wqCol512) {
  if (n <= 0) return false;
  const float aM = 1.f / (float)N_SAMP, one = 1.f, zero = 0.f;
  pairStdSampleK<<<SAMP_CTAS, 128, 0, stream>>>(pair, n, N_SAMP, ws.dU, ws.dSum);
  if (cudaGetLastError() != cudaSuccess) return false;
  if (cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, 128, 128, N_SAMP, &aM, ws.dU, 128, ws.dU, 128, &zero, ws.dGraw, 128)
      != CUBLAS_STATUS_SUCCESS) return false;
  buildAffineGramK<<<2, 256, 0, stream>>>(ws.dGraw, ws.dSum, aM, gamRow, betRow, gamCol, betCol, ws.dGdir);
  extractWqkK<<<(2u * 128u * 256u) / 256u, 256, 0, stream>>>(wqRow512, wqCol512, ws.dW);
  if (cudaGetLastError() != cudaSuccess) return false;
  // GW[dir] = Gdir[dir] @ W[dir] (row-major [128,128] @ [128,256] = [128,256])
  if (cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 256, 128, 128, &one,
                                ws.dW, 256, 128 * 256, ws.dGdir, 128, 128 * 128, &zero,
                                ws.dGW, 256, 128 * 256, 2) != CUBLAS_STATUS_SUCCESS) return false;
  // Gqk[dir, s=0..7] = W_s^T @ GW_s ([32,128] @ [128,32] = [32,32], ld=256, stride=32 per head)
  for (int dir = 0; dir < 2; ++dir) {
    if (cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_T, 32, 32, 128, &one,
                                  ws.dGW + (size_t)dir * 128 * 256, 256, 32,
                                  ws.dW  + (size_t)dir * 128 * 256, 256, 32, &zero,
                                  ws.dGqk + (size_t)dir * 8 * 1024, 32, 1024, 8) != CUBLAS_STATUS_SUCCESS) return false;
  }
  tiny32SubspaceK<2, true><<<8, 128, 0, stream>>>(ws.dGqk, ws.dTqk, DQK);
  if (cudaGetLastError() != cudaSuccess) return false;
  // W'[dir, s=0..7] = W_s @ T_s ([128,32] @ [32,16] = [128,16], written into [128,128] ld=128 stride=16)
  for (int dir = 0; dir < 2; ++dir) {
    if (cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 16, 128, 32, &one,
                                  ws.dTqk  + (size_t)dir * 8 * 512, 16, 512,
                                  ws.dW    + (size_t)dir * 128 * 256, 256, 32, &zero,
                                  ws.dWout + (size_t)dir * 128 * 128, 128, 16, 8) != CUBLAS_STATUS_SUCCESS) return false;
  }
  packMlaWeightsK<<<(2u * 128u * 384u) / 256u, 256, 0, stream>>>(ws.dWout, wqRow512, wqCol512, ws.dWmlaRow, ws.dWmlaCol);
  return cudaGetLastError() == cudaSuccess;
}

void launchToutGin80Mla(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                        const half* Woutt, const half* t2In, float* pair,
                        const float* gLnScale, const float* gLnOffset,
                        const half* Wq384, const half* Wb, const float* qb,
                        half* qkvgOut384, half* biasOut,
                        int n, int np, size_t cs, int heads, int biasStride, cudaStream_t stream) {
  toutGin80MlaK<<<(unsigned)((cs + 63) / 64), 128, SMEM_TOUT_GIN_MLA, stream>>>(
      prod, cnScale, cnOffset, Woutt, t2In, pair, gLnScale, gLnOffset,
      Wq384, Wb, qb, qkvgOut384, biasOut, n, np, cs, heads, biasStride);
}

void launchGridIn16Mla(bool hacc,
                       const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                       const half* Wq384, half* out384,
                       int n, int row0, int rows, int wRows, bool tr,
                       const half* Wb, half* bias, int heads, int stride, bool swap,
                       unsigned* pvOvf, cudaStream_t stream) {
  const unsigned grid = ((unsigned)rows * (((unsigned)n + 15u) / 16u) + 7u) / 8u;
  if (hacc)
    gridIn16MlaK<true><<<grid, 256, SMEM_GRIDIN_MLA, stream>>>(
        pair, lnScale, lnOffset, Wq384, out384, n, row0, rows, wRows, tr, Wb, bias, heads, stride, swap, pvOvf);
  else
    gridIn16MlaK<false><<<grid, 256, SMEM_GRIDIN_MLA, stream>>>(
        pair, lnScale, lnOffset, Wq384, out384, n, row0, rows, wRows, tr, Wb, bias, heads, stride, swap, nullptr);
}

void launchFg2r16Mla(const half* qkvg384, const half* bias, int biasStride, half* out,
                     int n, int heads, float scale, size_t rows, int sw, unsigned* pvOvf, cudaStream_t stream) {
  dim3 grid((unsigned)((n + 127) / 128), (unsigned)(((rows + 1) / 2) * (size_t)heads));
  fg2rl2DqK16K<<<grid, 256, SMEM_FG2R_DQK16, stream>>>(qkvg384, bias, biasStride, out, n, heads, scale, rows, sw, pvOvf);
}

void launchGridInP16Q8Mla(const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                          const half* Wq384, uint8_t* q8Out, half* g16Out,
                          uint8_t* k8Out, uint8_t* vt8Out,
                          int n, int row0, int rows, int wRows, bool tr,
                          const half* Wb, half* bias, int heads, int stride, bool swap,
                          float q8s, unsigned* pvOvf, cudaStream_t stream
#if LF_VSMOOTH_SM89
                          , const float* vCorr
#endif
                          ) {
  const unsigned grid = ((unsigned)rows * (((unsigned)n + 15u) / 16u) + 7u) / 8u;
  gridInP16Q8MlaK<<<grid, 256, SMEM_GRIDIN_MLA, stream>>>(
      pair, lnScale, lnOffset, Wq384, q8Out, g16Out, k8Out, vt8Out,
      n, row0, rows, wRows, tr, Wb, bias, heads, stride, swap, q8s, pvOvf
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
}

void launchFlash8hBfwMla(const uint8_t* q8, const half* g16, const uint8_t* k8, const uint8_t* vt8,
                         const half* bias, int biasStride, half* out,
                         int n, int NK, int heads, size_t rows, int sw, unsigned* pvOvf, cudaStream_t stream
#if LF_VSMOOTH_SM89
                         , const float* vCorr
#endif
                         ) {
  dim3 grid((unsigned)((n + 127) / 128), (unsigned)(((rows + 7) / 8) * (size_t)heads));
  flash8hBfwDqK16K<<<grid, 512, SMEM_FLASH8_DQK16, stream>>>(
      q8, g16, k8, vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
}

}  // namespace pair_mla
#endif
