// extra_msa90_tu.cu - Dedicated TU (sm_90a & sm_80+) for Track A3 BF16 Extra MSA Stack (E=2048, C=64) kernels.
// Opt-out: -DLF_AF2_EXTRA16=0.
// Adapted from af2/src/globalattn.cuh (Beer-Ware License Rev. 42).
#define LF_TLS thread_local
#define LF_EXTRA90_TU 1
#include "extra_msa90.h"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <set>

namespace extra90 {

#define E90_DEVI __device__ __forceinline__
E90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
E90_DEVI void ldsm4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
E90_DEVI void ldsm4t(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
E90_DEVI void ldsm2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(su(p)));
}
E90_DEVI void ldsm2t(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(su(p)));
}
E90_DEVI void cpAsync16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(su(dst)), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
E90_DEVI void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> E90_DEVI void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
E90_DEVI void mma16816h(uint32_t* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
E90_DEVI void mma16816_lsum(float& l0, float& l2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d1 = 0.f, d3 = 0.f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(l0), "+f"(d1), "+f"(l2), "+f"(d3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
E90_DEVI uint32_t ex2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x));
  return r;
}
E90_DEVI int swKV8(int j, int lh) { return j * 32 + ((lh ^ ((j >> 1) & 3)) << 3); }
E90_DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
E90_DEVI uint32_t packH(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }

// =================================================================================================
// 1. f32ToBf16K & lnBf16_64K
// =================================================================================================
__global__ void f32ToBf16K(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || (LF_AF2_EXTRAMSA_NONHOPPER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
  const size_t t = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (t + 3 < n) {
    const float4 v = *reinterpret_cast<const float4*>(src + t);
    uint2 out;
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    out.x = *reinterpret_cast<const uint32_t*>(&a);
    out.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(dst + t) = out;
  } else {
    for (size_t i = t; i < n && i < t + 4; ++i) dst[i] = __float2bfloat16_rn(src[i]);
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper or sm_80+ when LF_AF2_EXTRAMSA_NONHOPPER=1)
#endif
}

__global__ void __launch_bounds__(256)
lnBf16_64K(const __nv_bfloat16* __restrict__ src, half* __restrict__ dst, size_t rows,
           const float* __restrict__ lnS, const float* __restrict__ lnO) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || (LF_AF2_EXTRAMSA_NONHOPPER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
  __shared__ float sS[64], sO[64];
  if (threadIdx.x < 64) { sS[threadIdx.x] = lnS[threadIdx.x]; sO[threadIdx.x] = lnO[threadIdx.x]; }
  __syncthreads();
  // 8 warps = 256 threads; 8 lanes per row (8 ch/lane = 64 ch) -> 32 rows/CTA.
  const int lane = threadIdx.x & 31, sub = lane & 7;
  const size_t row = (size_t)blockIdx.x * 32 + (threadIdx.x >> 3);
  if (row >= rows) return;
  const int c0 = sub * 8;
  const uint4 u = *reinterpret_cast<const uint4*>(src + row * 64 + c0);
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
  float v[8], sum = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 f = __bfloat1622float2(bp[e]);
    v[2 * e] = f.x; v[2 * e + 1] = f.y;
    sum += f.x + f.y;
  }
  const unsigned mask8 = 0xffu << (threadIdx.x & 24);
  sum += __shfl_xor_sync(mask8, sum, 4);
  sum += __shfl_xor_sync(mask8, sum, 2);
  sum += __shfl_xor_sync(mask8, sum, 1);
  const float mean = sum * (1.f / 64.f);
  float q = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q += d * d; }
  q += __shfl_xor_sync(mask8, q, 4);
  q += __shfl_xor_sync(mask8, q, 2);
  q += __shfl_xor_sync(mask8, q, 1);
  const float inv = rsqrtf(q * (1.f / 64.f) + 1e-5f);
  uint4 out;
  half2* hp = reinterpret_cast<half2*>(&out);
#pragma unroll
  for (int e = 0; e < 4; ++e)
    hp[e] = __floats2half2_rn((v[2 * e] - mean) * inv * sS[c0 + 2 * e] + sO[c0 + 2 * e],
                              (v[2 * e + 1] - mean) * inv * sS[c0 + 2 * e + 1] + sO[c0 + 2 * e + 1]);
  *reinterpret_cast<uint4*>(dst + row * 64 + c0) = out;
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper or sm_80+ when LF_AF2_EXTRAMSA_NONHOPPER=1)
#endif
}

// =================================================================================================
// 2. extraTransBf16K: SMEM-resident W1[64,256] (32 KB) + W2[256,64] (32 KB), persistent over rows!
//    Zero HBM intermediate, zero weight reloads, direct register-to-register W1->ReLU->W2!
// =================================================================================================
constexpr int ET_C = 64, ET_I = 256, ET_WARPS = 4;
constexpr int ET_LDW1 = ET_I + 8, ET_LDW2 = ET_C + 8, ET_LDX = ET_C + 8;
constexpr size_t ET_SMEM = (size_t)ET_C * ET_LDW1 * 2 + (size_t)ET_I * ET_LDW2 * 2 +
                           (size_t)ET_WARPS * 16 * ET_LDX * 2 + (size_t)(2 * ET_C + ET_I + ET_C) * 4 + 128;

// (the caller gives one array as both: a row group is read whole before it is written, so neither pointer is __restrict__)
__global__ void __launch_bounds__(ET_WARPS * 32, 2)
extraTransBf16K(const __nv_bfloat16* extraIn, __nv_bfloat16* extraOut, size_t rows,
                const float* __restrict__ lnS, const float* __restrict__ lnO,
                const half* __restrict__ w1, const float* __restrict__ b1,
                const half* __restrict__ w2, const float* __restrict__ b2) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || (LF_AF2_EXTRAMSA_NONHOPPER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
  extern __shared__ __align__(16) uint8_t sm[];
  half* sW1 = reinterpret_cast<half*>(sm);
  half* sW2 = sW1 + (size_t)ET_C * ET_LDW1;
  half* sX  = sW2 + (size_t)ET_I * ET_LDW2;
  float* sLnS = reinterpret_cast<float*>(sX + (size_t)ET_WARPS * 16 * ET_LDX);
  float* sLnO = sLnS + ET_C;
  float* sB1  = sLnO + ET_C;
  float* sB2  = sB1 + ET_I;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int tok = lane >> 1, hf = lane & 1;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  for (int i = tid; i < ET_C * (ET_I / 8); i += ET_WARPS * 32) {
    const int k = i / (ET_I / 8), q = (i % (ET_I / 8)) * 8;
    *reinterpret_cast<uint4*>(sW1 + k * ET_LDW1 + q) = *reinterpret_cast<const uint4*>(w1 + (size_t)k * ET_I + q);
  }
  for (int i = tid; i < ET_I * (ET_C / 8); i += ET_WARPS * 32) {
    const int k = i / (ET_C / 8), q = (i % (ET_C / 8)) * 8;
    *reinterpret_cast<uint4*>(sW2 + k * ET_LDW2 + q) = *reinterpret_cast<const uint4*>(w2 + (size_t)k * ET_C + q);
  }
  for (int i = tid; i < ET_I; i += ET_WARPS * 32) sB1[i] = b1[i];
  if (tid < ET_C) { sLnS[tid] = lnS[tid]; sLnO[tid] = lnO[tid]; sB2[tid] = b2[tid]; }
  __syncthreads();

  half* xs = sX + warp * 16 * ET_LDX;
  const size_t tile0 = (size_t)blockIdx.x * ET_WARPS + warp, stepT = (size_t)gridDim.x * ET_WARPS;
  float sc[32], of[32];
#pragma unroll
  for (int c = 0; c < 32; ++c) { sc[c] = sLnS[hf * 32 + c]; of[c] = sLnO[hf * 32 + c]; }
  float2 b2v[ET_C / 8];
#pragma unroll
  for (int nt = 0; nt < ET_C / 8; ++nt) b2v[nt] = *reinterpret_cast<const float2*>(sB2 + nt * 8 + tig * 2);

  for (size_t tile = tile0; tile * 16 < rows; tile += stepT) {
    const size_t r0 = tile * 16, r = r0 + tok;
    float v[32];
    if (r < rows) {
      const uint4* p = reinterpret_cast<const uint4*>(extraIn + r * ET_C + hf * 32);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 u = p[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(bp[e]);
          v[8 * i + 2 * e] = f.x; v[8 * i + 2 * e + 1] = f.y;
        }
      }
    } else {
#pragma unroll
      for (int c = 0; c < 32; ++c) v[c] = 0.f;
    }
    float smv = 0.f;
#pragma unroll
    for (int c = 0; c < 32; ++c) smv += v[c];
    smv += __shfl_xor_sync(0xffffffffu, smv, 1);
    const float mean = smv * (1.f / 64.f);
    float q2 = 0.f;
#pragma unroll
    for (int c = 0; c < 32; ++c) { const float d = v[c] - mean; q2 += d * d; }
    q2 += __shfl_xor_sync(0xffffffffu, q2, 1);
    const float inv = rsqrtf(q2 * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint4 h4; half2* hp = reinterpret_cast<half2*>(&h4);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = 8 * i + 2 * e;
        hp[e] = __floats2half2_rn((v[c] - mean) * inv * sc[c] + of[c],
                                  (v[c + 1] - mean) * inv * sc[c + 1] + of[c + 1]);
      }
      *reinterpret_cast<uint4*>(xs + tok * ET_LDX + hf * 32 + 8 * i) = h4;
    }
    __syncwarp();

    uint32_t xa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldsm4(xa[ks], xs + (lane & 15) * ET_LDX + ks * 16 + (lane >> 4) * 8);

    float out[8][4] = {};
    // Process I=256 in 16 slices of 16 hidden units (W1 -> ReLU -> W2 directly in registers!).
#pragma unroll
    for (int hs = 0; hs < 16; ++hs) {
      float h0[4] = {}, h1[4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t fb[4];
        ldsm4t(fb, sW1 + (ks * 16 + kl) * ET_LDW1 + hs * 16 + cl);
        mma16816(h0, xa[ks], fb[0], fb[1]);
        mma16816(h1, xa[ks], fb[2], fb[3]);
      }
      const float2 bb0 = *reinterpret_cast<const float2*>(sB1 + hs * 16 + tig * 2);
      const float2 bb1 = *reinterpret_cast<const float2*>(sB1 + hs * 16 + 8 + tig * 2);
      uint32_t ha[4];
      ha[0] = packH(fmaxf(h0[0] + bb0.x, 0.f), fmaxf(h0[1] + bb0.y, 0.f));
      ha[1] = packH(fmaxf(h0[2] + bb0.x, 0.f), fmaxf(h0[3] + bb0.y, 0.f));
      ha[2] = packH(fmaxf(h1[0] + bb1.x, 0.f), fmaxf(h1[1] + bb1.y, 0.f));
      ha[3] = packH(fmaxf(h1[2] + bb1.x, 0.f), fmaxf(h1[3] + bb1.y, 0.f));
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        uint32_t wb[4];
        ldsm4t(wb, sW2 + (hs * 16 + kl) * ET_LDW2 + n2 * 16 + cl);
        mma16816(out[2 * n2],     ha, wb[0], wb[1]);
        mma16816(out[2 * n2 + 1], ha, wb[2], wb[3]);
      }
    }
    __syncwarp();

#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t rr = r0 + g + 8 * hh;
      if (rr >= rows) continue;
      __nv_bfloat16* rowP = extraOut + rr * ET_C;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = nt * 8 + tig * 2;
        __nv_bfloat162* ptr = reinterpret_cast<__nv_bfloat162*>(rowP + col);
        const float2 old = __bfloat1622float2(*ptr);
        *ptr = __floats2bfloat162_rn(old.x + out[nt][2 * hh] + b2v[nt].x,
                                     old.y + out[nt][2 * hh + 1] + b2v[nt].y);
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper or sm_80+ when LF_AF2_EXTRAMSA_NONHOPPER=1)
#endif
}

// =================================================================================================
// 3. projAdd128To64Bf16K: y[r] (bf16 [64]) += x[r] (half [128]) * wo ([128][64] half) + bo
//    Used after Extra MSA RowAttn D=16 Hopper flash90!
// =================================================================================================
__global__ void __launch_bounds__(128, 4)
projAdd128To64Bf16K(const half* __restrict__ x, const half* __restrict__ wo,
                    const float* __restrict__ bo, __nv_bfloat16* __restrict__ y, size_t rows) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || (LF_AF2_EXTRAMSA_NONHOPPER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
  constexpr int K = 128, C = 64, WARPS = 4, LDW = C + 8, LDX = K + 8;
  __shared__ __align__(16) half Ws[K * LDW];
  __shared__ __align__(16) half Xs[WARPS][16 * LDX];
  for (int i = threadIdx.x; i < K * (C / 8); i += WARPS * 32) {
    const int k = i / (C / 8), q = (i % (C / 8)) * 8;
    *reinterpret_cast<uint4*>(Ws + k * LDW + q) = *reinterpret_cast<const uint4*>(wo + (size_t)k * C + q);
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int tok = lane >> 1, hf = lane & 1;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  float2 b2[8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) b2[nt] = *reinterpret_cast<const float2*>(bo + nt * 8 + tig * 2);
  half* xs = Xs[warp];
  const size_t tile0 = (size_t)blockIdx.x * WARPS + warp, stepT = (size_t)gridDim.x * WARPS;
  for (size_t tile = tile0; tile * 16 < rows; tile += stepT) {
    const size_t r0 = tile * 16, r = r0 + tok;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      *reinterpret_cast<uint4*>(xs + tok * LDX + hf * 64 + 8 * i) =
          r < rows ? *reinterpret_cast<const uint4*>(x + r * K + hf * 64 + 8 * i) : make_uint4(0, 0, 0, 0);
    __syncwarp();
    float acc[8][4] = {};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t xa[4], fb[4];
      ldsm4(xa, xs + (lane & 15) * LDX + ks * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        ldsm4t(fb, Ws + (ks * 16 + kl) * LDW + n2 * 16 + cl);
        mma16816(acc[2 * n2],     xa, fb[0], fb[1]);
        mma16816(acc[2 * n2 + 1], xa, fb[2], fb[3]);
      }
    }
    __syncwarp();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t rr = r0 + g + 8 * hh;
      if (rr >= rows) continue;
      __nv_bfloat16* rowP = y + rr * C;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = nt * 8 + tig * 2;
        __nv_bfloat162* ptr = reinterpret_cast<__nv_bfloat162*>(rowP + col);
        const float2 old = __bfloat1622float2(*ptr);
        *ptr = __floats2bfloat162_rn(old.x + acc[nt][2 * hh] + b2[nt].x,
                                     old.y + acc[nt][2 * hh + 1] + b2[nt].y);
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper or sm_80+ when LF_AF2_EXTRAMSA_NONHOPPER=1)
#endif
}

// =================================================================================================
// 4. gaInBf16K & gaOutBf16K: BF16 extra-MSA variants of globalattn.cuh
// =================================================================================================
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 3)
gaInBf16K(const __nv_bfloat16* __restrict__ msa, const float* __restrict__ mask,
          const float* __restrict__ lnS, const float* __restrict__ lnO,
          const half* __restrict__ wk, const half* __restrict__ wv, const half* __restrict__ wg,
          const float* __restrict__ gb, float* __restrict__ kv, half* __restrict__ gate,
          float* __restrict__ qsum, float* __restrict__ msum, int L, int N, int rowsPerBlock) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || (LF_AF2_EXTRAMSA_NONHOPPER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
  constexpr int C = 64, H = 8, D = 8, NIN = 80;
  constexpr int LDW = NIN + 8, LDX = C + 8;
  __shared__ __align__(16) union {
    struct { half Ws[C * LDW]; half Xs[WARPS][16 * LDX]; };
    struct { float red[WARPS][32][33]; float mred[WARPS][16]; };
  } sm;
  __shared__ float sS[C], sO[C], sGb[H * D];
  for (int t = threadIdx.x; t < C * NIN; t += WARPS * 32) {
    const int k = t / NIN, c = t % NIN;
    sm.Ws[k * LDW + c] = c < D ? wk[k * D + c] : c < 2 * D ? wv[k * D + c - D] : wg[k * H * D + c - 2 * D];
  }
  if (threadIdx.x < C) { sS[threadIdx.x] = lnS[threadIdx.x]; sO[threadIdx.x] = lnO[threadIdx.x]; sGb[threadIdx.x] = gb[threadIdx.x]; }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int b0 = blockIdx.x * 16, tok = lane >> 1, hf = lane & 1, b = b0 + tok;
  const bool valid = b < L;
  const int s0 = blockIdx.y * rowsPerBlock, s1 = min(N, s0 + rowsPerBlock);
  float qacc[32], macc = 0.f;
#pragma unroll
  for (int c = 0; c < 32; ++c) qacc[c] = 0.f;
  half* xs = sm.Xs[warp];
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int s = s0 + warp; s < s1; s += WARPS) {
    float v[32];
    if (valid) {
      const uint4* p = reinterpret_cast<const uint4*>(msa + ((size_t)s * L + b) * C + hf * 32);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 u = p[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(bp[e]);
          v[8 * i + 2 * e] = f.x; v[8 * i + 2 * e + 1] = f.y;
        }
      }
    } else {
#pragma unroll
      for (int c = 0; c < 32; ++c) v[c] = 0.f;
    }
    float sum = 0.f;
#pragma unroll
    for (int c = 0; c < 32; ++c) sum += v[c];
    sum += __shfl_xor_sync(~0u, sum, 1);
    const float mean = sum * (1.f / 64.f);
    float q = 0.f;
#pragma unroll
    for (int c = 0; c < 32; ++c) { const float d = v[c] - mean; q += d * d; }
    q += __shfl_xor_sync(~0u, q, 1);
    const float inv = rsqrtf(q * (1.f / 64.f) + 1e-5f), m = valid ? mask[(size_t)s * L + b] : 0.f;
    macc += m;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint4 o4; half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = 8 * i + 2 * e, ch = hf * 32 + c;
        const float x0 = (v[c] - mean) * inv * sS[ch] + sO[ch], x1 = (v[c + 1] - mean) * inv * sS[ch + 1] + sO[ch + 1];
        qacc[c] += m * x0; qacc[c + 1] += m * x1;
        oh[e] = __floats2half2_rn(x0, x1);
      }
      *reinterpret_cast<uint4*>(xs + tok * LDX + hf * 32 + 8 * i) = o4;
    }
    __syncwarp();
    uint32_t xa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldsm4(xa[ks], xs + (lane & 15) * LDX + ks * 16 + (lane >> 4) * 8);
    float acc[10][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], sm.Ws + kl * LDW + cl);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
      for (int n2 = 0; n2 < 5; ++n2) {
        const int step = ks * 5 + n2, cur = step & 1;
        if (n2 + 1 < 5) ldsm4t(f[cur ^ 1], sm.Ws + (ks * 16 + kl) * LDW + (n2 + 1) * 16 + cl);
        else if (ks + 1 < 4) ldsm4t(f[cur ^ 1], sm.Ws + ((ks + 1) * 16 + kl) * LDW + cl);
        mma16816(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    __syncwarp();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int bt = b0 + g + 8 * hh;
      if (bt >= L) continue;
#pragma unroll
      for (int nt = 0; nt < 10; ++nt) {
        const int col = nt * 8 + tig * 2;
        const float a0 = acc[nt][2 * hh], a1 = acc[nt][2 * hh + 1];
        if (nt < 2) *reinterpret_cast<float2*>(kv + ((size_t)bt * N + s) * 2 * D + col) = make_float2(a0, a1);
        else {
          const int gc = col - 2 * D;
          const float2 b2 = *reinterpret_cast<const float2*>(sGb + gc);
          *reinterpret_cast<half2*>(gate + ((size_t)s * L + bt) * H * D + gc) =
              __floats2half2_rn(1.f / (1.f + __expf(-(a0 + b2.x))), 1.f / (1.f + __expf(-(a1 + b2.y))));
        }
      }
    }
  }
  __syncthreads();
  qsum += (size_t)blockIdx.y * ((size_t)L * C + L); msum = qsum + (size_t)L * C;
#pragma unroll
  for (int c = 0; c < 32; ++c) sm.red[warp][lane][c] = qacc[c];
  if (hf == 0) sm.mred[warp][tok] = macc;
  __syncthreads();
  for (int t = threadIdx.x; t < 32 * 32; t += WARPS * 32) {
    const int ln = t / 32, c = t % 32, bb = b0 + (ln >> 1);
    if (bb >= L) continue;
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) a += sm.red[w][ln][c];
    qsum[(size_t)bb * C + (ln & 1) * 32 + c] = a;
  }
  for (int t = threadIdx.x; t < 16; t += WARPS * 32) {
    if (b0 + t >= L) continue;
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) a += sm.mred[w][t];
    msum[b0 + t] = a;
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper or sm_80+ when LF_AF2_EXTRAMSA_NONHOPPER=1)
#endif
}

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 4)
gaOutBf16K(const half* __restrict__ gate, const float* __restrict__ avg,
           const half* __restrict__ wo, const float* __restrict__ bo,
           __nv_bfloat16* __restrict__ msa, int L, int N, int rowsPerBlock) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || (LF_AF2_EXTRAMSA_NONHOPPER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
  constexpr int C = 64, K = 64, LDW = C + 8, LDX = K + 8;
  __shared__ __align__(16) half Ws[K * LDW];
  __shared__ __align__(16) half Xs[WARPS][16 * LDX];
  __shared__ float sBo[C];
  const int b0 = blockIdx.x * 16;
  for (int t = threadIdx.x; t < K * C; t += WARPS * 32) Ws[(t / C) * LDW + t % C] = wo[t];
  if (threadIdx.x < C) sBo[threadIdx.x] = bo[threadIdx.x];
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int tok = lane >> 1, hf = lane & 1, b = b0 + tok;
  const int s0 = blockIdx.y * rowsPerBlock, s1 = min(N, s0 + rowsPerBlock);
  float av[32] = {};
  if (b < L) {
    const float4* pA = reinterpret_cast<const float4*>(avg + (size_t)b * K + hf * 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 fa = pA[i];
      av[4 * i] = fa.x; av[4 * i + 1] = fa.y; av[4 * i + 2] = fa.z; av[4 * i + 3] = fa.w;
    }
  }
  half* xs = Xs[warp];
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint4 gn[4];
  if (s0 + warp < s1 && b < L) {
#pragma unroll
    for (int i = 0; i < 4; ++i) gn[i] = *reinterpret_cast<const uint4*>(gate + ((size_t)(s0 + warp) * L + b) * K + hf * 32 + 8 * i);
  }
  for (int s = s0 + warp; s < s1; s += WARPS) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint4 o4 = make_uint4(0, 0, 0, 0);
      if (b < L) {
        const uint4 g4 = gn[i];
        const half2* gh = reinterpret_cast<const half2*>(&g4);
        half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c = 8 * i + 2 * e;
          const float2 gf = __half22float2(gh[e]);
          oh[e] = __floats2half2_rn(gf.x * av[c], gf.y * av[c + 1]);
        }
      }
      *reinterpret_cast<uint4*>(xs + tok * LDX + hf * 32 + 8 * i) = o4;
    }
    __syncwarp();
    uint32_t xa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldsm4(xa[ks], xs + (lane & 15) * LDX + ks * 16 + (lane >> 4) * 8);
    if (s + WARPS < s1 && b < L) {
#pragma unroll
      for (int i = 0; i < 4; ++i) gn[i] = *reinterpret_cast<const uint4*>(gate + ((size_t)(s + WARPS) * L + b) * K + hf * 32 + 8 * i);
    }
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int step = ks * 4 + n2, cur = step & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (n2 + 1) * 16 + cl);
        else if (ks + 1 < 4) ldsm4t(f[cur ^ 1], Ws + ((ks + 1) * 16 + kl) * LDW + cl);
        mma16816(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    __syncwarp();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int bt = b0 + g + 8 * hh;
      if (bt >= L) continue;
      __nv_bfloat16* row = msa + ((size_t)s * L + bt) * C;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = nt * 8 + tig * 2;
        const float2 b2 = *reinterpret_cast<const float2*>(sBo + col);
        __nv_bfloat162* ptr = reinterpret_cast<__nv_bfloat162*>(row + col);
        const float2 r = __bfloat1622float2(*ptr);
        *ptr = __floats2bfloat162_rn(r.x + acc[nt][2 * hh] + b2.x, r.y + acc[nt][2 * hh + 1] + b2.y);
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper or sm_80+ when LF_AF2_EXTRAMSA_NONHOPPER=1)
#endif
}

// =================================================================================================
// 5. Track A13: Unpadded D=8 BF16 Extra-MSA RowAttn (lnQkvg64Bf16K + extraFlashD8K + projAdd64Bf16K)
//    Ported from Track D-AF2 (sm_89/sm_80): halves qkvg (1.02 GB vs 2.05 GB) & o (256 MB vs 512 MB),
//    4-head-coalesced 64B cp.async KV loads, RR=4 bias reuse, 16 KB SMEM, STACK=0!
// =================================================================================================
constexpr int LQ_WARPS = 4, LQ_LDW = 256 + 8, LQ_LDX = 64 + 8, LQ_LDY = 32;
constexpr size_t LQ_SMEM = (size_t)64 * LQ_LDW * 2 + (size_t)LQ_WARPS * 16 * LQ_LDX * 2 +
                           (size_t)LQ_WARPS * 16 * LQ_LDY * 2 + (size_t)(3 * 64) * 4;

__global__ void __launch_bounds__(LQ_WARPS * 32, 2)
lnQkvg64Bf16K(const __nv_bfloat16* __restrict__ x, const float* __restrict__ lnS,
              const float* __restrict__ lnO, const half* __restrict__ W,
              const float* __restrict__ qb, half* __restrict__ out, size_t rows) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || (LF_AF2_EXTRAMSA_NONHOPPER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
  extern __shared__ __align__(16) uint8_t sm[];
  half* sW = reinterpret_cast<half*>(sm);
  half* sX = sW + (size_t)64 * LQ_LDW;
  half* sY = sX + (size_t)LQ_WARPS * 16 * LQ_LDX;
  float* sLnS = reinterpret_cast<float*>(sY + (size_t)LQ_WARPS * 16 * LQ_LDY);
  float* sLnO = sLnS + 64;
  float* sGb  = sLnO + 64;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int tok = lane >> 1, hf = lane & 1;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  for (int i = tid; i < 64 * (256 / 8); i += LQ_WARPS * 32) {
    const int k = i / (256 / 8), c = (i % (256 / 8)) * 8;
    *reinterpret_cast<uint4*>(sW + k * LQ_LDW + c) = *reinterpret_cast<const uint4*>(W + (size_t)k * 256 + c);
  }
  if (tid < 64) {
    sLnS[tid] = lnS[tid];
    sLnO[tid] = lnO[tid];
    sGb[tid]  = qb ? qb[192 + tid] : 0.f;
  }
  __syncthreads();

  half* xs = sX + warp * 16 * LQ_LDX;
  half* ys = sY + warp * 16 * LQ_LDY;
  float sc[32], of[32];
#pragma unroll
  for (int c = 0; c < 32; ++c) { sc[c] = sLnS[hf * 32 + c]; of[c] = sLnO[hf * 32 + c]; }

  const size_t tile0 = (size_t)blockIdx.x * LQ_WARPS + warp, stepT = (size_t)gridDim.x * LQ_WARPS;
  const int sr = lane >> 2, sc8 = (lane & 3) * 8;
  for (size_t tile = tile0; tile * 16 < rows; tile += stepT) {
    const size_t r0 = tile * 16, r = r0 + tok;
    float v[32];
    if (r < rows) {
      const uint4* p = reinterpret_cast<const uint4*>(x + r * 64 + hf * 32);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 u = p[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(bp[e]);
          v[8 * i + 2 * e] = f.x; v[8 * i + 2 * e + 1] = f.y;
        }
      }
    } else {
#pragma unroll
      for (int c = 0; c < 32; ++c) v[c] = 0.f;
    }
    float smv = 0.f;
#pragma unroll
    for (int c = 0; c < 32; ++c) smv += v[c];
    smv += __shfl_xor_sync(0xffffffffu, smv, 1);
    const float mean = smv * (1.f / 64.f);
    float q2 = 0.f;
#pragma unroll
    for (int c = 0; c < 32; ++c) { const float d = v[c] - mean; q2 += d * d; }
    q2 += __shfl_xor_sync(0xffffffffu, q2, 1);
    const float inv = rsqrtf(q2 * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint4 h4; half2* hp = reinterpret_cast<half2*>(&h4);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = 8 * i + 2 * e;
        hp[e] = __floats2half2_rn((v[c] - mean) * inv * sc[c] + of[c],
                                  (v[c + 1] - mean) * inv * sc[c + 1] + of[c + 1]);
      }
      *reinterpret_cast<uint4*>(xs + tok * LQ_LDX + hf * 32 + 8 * i) = h4;
    }
    __syncwarp();
    uint32_t xa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldsm4(xa[ks], xs + (lane & 15) * LQ_LDX + ks * 16 + (lane >> 4) * 8);

#pragma unroll
    for (int ch = 0; ch < 8; ++ch) {
      const int cBase = ch * 32;
      float acc[4][4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t f0[4], f1[4];
        ldsm4t(f0, sW + (ks * 16 + kl) * LQ_LDW + cBase + cl);
        ldsm4t(f1, sW + (ks * 16 + kl) * LQ_LDW + cBase + 16 + cl);
        mma16816(acc[0], xa[ks], f0[0], f0[1]);
        mma16816(acc[1], xa[ks], f0[2], f0[3]);
        mma16816(acc[2], xa[ks], f1[0], f1[1]);
        mma16816(acc[3], xa[ks], f1[2], f1[3]);
      }
      if (ch >= 6) {
        const int gbBase = (ch - 6) * 32;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float2 b2 = *reinterpret_cast<const float2*>(sGb + gbBase + nt * 8 + tig * 2);
          acc[nt][0] += b2.x; acc[nt][1] += b2.y; acc[nt][2] += b2.x; acc[nt][3] += b2.y;
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col = nt * 8 + tig * 2;
        *reinterpret_cast<half2*>(ys + g * LQ_LDY + col) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<half2*>(ys + (g + 8) * LQ_LDY + col) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
      }
      __syncwarp();
      if (r0 + sr < rows)
        *reinterpret_cast<uint4*>(out + (r0 + sr) * 256 + cBase + sc8) = *reinterpret_cast<const uint4*>(ys + sr * LQ_LDY + sc8);
      if (r0 + sr + 8 < rows)
        *reinterpret_cast<uint4*>(out + (r0 + sr + 8) * 256 + cBase + sc8) = *reinterpret_cast<const uint4*>(ys + (sr + 8) * LQ_LDY + sc8);
      __syncwarp();
    }
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper or sm_80+ when LF_AF2_EXTRAMSA_NONHOPPER=1)
#endif
}

__global__ void __launch_bounds__(128, 4)
projAdd64Bf16K(const half* __restrict__ x, const half* __restrict__ wo,
               const float* __restrict__ bo, __nv_bfloat16* __restrict__ y, size_t rows) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || (LF_AF2_EXTRAMSA_NONHOPPER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
  constexpr int K = 64, C = 64, WARPS = 4, LDW = C + 8, LDX = K + 8;
  __shared__ __align__(16) half Ws[K * LDW];
  __shared__ __align__(16) half Xs[WARPS][16 * LDX];
  for (int i = threadIdx.x; i < K * (C / 8); i += WARPS * 32) {
    const int k = i / (C / 8), q = (i % (C / 8)) * 8;
    *reinterpret_cast<uint4*>(Ws + k * LDW + q) = *reinterpret_cast<const uint4*>(wo + (size_t)k * C + q);
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int tok = lane >> 1, hf = lane & 1;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  float2 b2[8];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) b2[nt] = *reinterpret_cast<const float2*>(bo + nt * 8 + tig * 2);
  half* xs = Xs[warp];
  const size_t tile0 = (size_t)blockIdx.x * WARPS + warp, stepT = (size_t)gridDim.x * WARPS;
  uint4 xn[4];
  if (tile0 * 16 < rows) {
    const size_t r = tile0 * 16 + tok;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      xn[i] = r < rows ? *reinterpret_cast<const uint4*>(x + r * K + hf * 32 + 8 * i) : make_uint4(0, 0, 0, 0);
  }
  for (size_t tile = tile0; tile * 16 < rows; tile += stepT) {
    const size_t r0 = tile * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *reinterpret_cast<uint4*>(xs + tok * LDX + hf * 32 + 8 * i) = xn[i];
    __syncwarp();
    uint32_t xa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldsm4(xa[ks], xs + (lane & 15) * LDX + ks * 16 + (lane >> 4) * 8);
    if ((tile + stepT) * 16 < rows) {
      const size_t rn = (tile + stepT) * 16 + tok;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xn[i] = rn < rows ? *reinterpret_cast<const uint4*>(x + rn * K + hf * 32 + 8 * i) : make_uint4(0, 0, 0, 0);
    }
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int step = ks * 4 + n2, cur = step & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (n2 + 1) * 16 + cl);
        else if (ks + 1 < 4) ldsm4t(f[cur ^ 1], Ws + ((ks + 1) * 16 + kl) * LDW + cl);
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    __syncwarp();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const size_t rr = r0 + g + 8 * hh;
      if (rr >= rows) continue;
      __nv_bfloat16* rowP = y + rr * C;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = nt * 8 + tig * 2;
        __nv_bfloat162* ptr = reinterpret_cast<__nv_bfloat162*>(rowP + col);
        const float2 old = __bfloat1622float2(*ptr);
        *ptr = __floats2bfloat162_rn(old.x + acc[nt][2 * hh] + b2[nt].x,
                                     old.y + acc[nt][2 * hh + 1] + b2[nt].y);
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper or sm_80+ when LF_AF2_EXTRAMSA_NONHOPPER=1)
#endif
}

__global__ void __launch_bounds__(256, 2)
extraFlashD8K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
              half* __restrict__ out, int n, size_t rows, float scale, unsigned* pvOvf) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || (LF_AF2_EXTRAMSA_NONHOPPER && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
  constexpr int BK = 64, BQ = 32, RR = 4;
  constexpr size_t KV_BYTES = (size_t)BK * 32 * 2;  // 4096 B (4 heads x 8 halves x 64 keys)
  constexpr size_t STAGE = 2 * KV_BYTES;            // 8192 B; 2 stages = 16384 B (16 KB)
  constexpr float LOG2E = 1.4426950408889634f;
  constexpr uint32_t ONES_H2 = 0x3C003C00u;
  __shared__ __align__(16) uint8_t smem[2 * STAGE];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wq = warp & 1, lh = warp >> 1;  // 2 Q-warps x 4 heads/CTA

  const int qt = (int)blockIdx.x;
  const int hg = (int)(blockIdx.y & 1u);    // 0: heads 0..3, 1: heads 4..7
  const size_t r0 = (size_t)(blockIdx.y >> 1) * RR;
  const int q0 = qt * BQ, h = hg * 4 + lh;
  const int i0 = q0 + wq * 16 + g, i1 = i0 + 8;
  const bool warpLive = q0 + wq * 16 < n;

  constexpr size_t W = 64, posStride = 256, outPosStride = 64;
  const size_t rowStride = (size_t)n * posStride, outRowStride = (size_t)n * outPosStride;
  const int hgOff = hg * 32;  // 0 or 32 halves (64B aligned)

  auto asH2 = [](uint32_t u) -> __half2 { return *reinterpret_cast<const __half2*>(&u); };
  auto asU32 = [](__half2 x) -> uint32_t { return *reinterpret_cast<const uint32_t*>(&x); };
  auto pack2 = [&](float a, float b2) -> uint32_t { return asU32(__floats2half2_rn(a, b2)); };
  auto Kst = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE); };
  auto Vst = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE + KV_BYTES); };

  const int kvJ = tid >> 2, kvLh = tid & 3;
  const int kvSmOff = swKV8(kvJ, kvLh);
  const int kvColOff = hgOff + kvLh * 8;

  auto issueKV = [&](int tile, int r, int st) {
    const size_t rl = (r0 + r < rows) ? (r0 + r) : (rows - 1);
    const int j = tile * BK + kvJ;
    const bool ok = j < n;
    const half* p = ok ? (qkvg + rl * rowStride + (size_t)j * posStride + W + kvColOff) : qkvg;
    cpAsync16(Kst(st) + kvSmOff, p, ok);
    cpAsync16(Vst(st) + kvSmOff, p + W, ok);
    cpCommit();
  };

  issueKV(0, 0, 0);

  uint32_t qa[RR][2];
  const float qscale = scale * LOG2E;
#pragma unroll
  for (int r = 0; r < RR; ++r) {
    const size_t rl = (r0 + r < rows) ? (r0 + r) : (rows - 1);
    const half* qBase = qkvg + rl * rowStride + h * 8 + tig * 2;
    if (i0 < n) {
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(qBase + (size_t)i0 * posStride));
      qa[r][0] = pack2(f.x * qscale, f.y * qscale);
    } else qa[r][0] = 0u;
    if (i1 < n) {
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(qBase + (size_t)i1 * posStride));
      qa[r][1] = pack2(f.x * qscale, f.y * qscale);
    } else qa[r][1] = 0u;
  }

  uint32_t o[RR][2] = {};
  float mx[RR][2], lsum0[RR] = {}, lsum2[RR] = {};
#pragma unroll
  for (int r = 0; r < RR; ++r) mx[r][0] = mx[r][1] = -INFINITY;

  const half* biasHead = bias + (size_t)h * n * biasStride;
  const half* bRow0 = (i0 < n) ? (biasHead + (size_t)i0 * biasStride) : nullptr;
  const half* bRow1 = (i1 < n) ? (biasHead + (size_t)i1 * biasStride) : nullptr;
  const int tiles = (n + BK - 1) / BK;
  const int lr16 = lane & 15;

  for (int tile = 0; tile < tiles; ++tile) {
    uint32_t bReg[8][2];
    const int j0 = tile * BK;
    if (warpLive) {
      const bool last = (j0 + BK > n);
      if (!last) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int j = j0 + nt * 8 + tig * 2;
          bReg[nt][0] = bRow0 ? __ldg(reinterpret_cast<const uint32_t*>(bRow0 + j)) : 0u;
          bReg[nt][1] = bRow1 ? __ldg(reinterpret_cast<const uint32_t*>(bRow1 + j)) : 0u;
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int j = j0 + nt * 8 + tig * 2;
          uint32_t u0 = (bRow0 && j < n) ? __ldg(reinterpret_cast<const uint32_t*>(bRow0 + j)) : 0xFC00FC00u;
          uint32_t u1 = (bRow1 && j < n) ? __ldg(reinterpret_cast<const uint32_t*>(bRow1 + j)) : 0xFC00FC00u;
          if (j >= n) { u0 = 0xFC00FC00u; u1 = 0xFC00FC00u; }
          else if (j + 1 >= n) { u0 = (u0 & 0xFFFFu) | 0xFC000000u; u1 = (u1 & 0xFFFFu) | 0xFC000000u; }
          bReg[nt][0] = u0; bReg[nt][1] = u1;
        }
      }
    }

#pragma unroll
    for (int r = 0; r < RR; ++r) {
      const int step = tile * RR + r;
      const int st = step & 1;
      cpWait<0>();
      __syncthreads();
      if (r + 1 < RR) issueKV(tile, r + 1, st ^ 1);
      else if (tile + 1 < tiles) issueKV(tile + 1, 0, st ^ 1);

      if (!warpLive || r0 + r >= rows) continue;
      const half *K = Kst(st), *V = Vst(st);
      uint32_t sh[8][2];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { sh[nt][0] = bReg[nt][0]; sh[nt][1] = bReg[nt][1]; }

      uint32_t kb[2][2];
      ldsm2(kb[0], K + swKV8(lr16, lh));
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int cur = np & 1;
        if (np + 1 < 4) ldsm2(kb[cur ^ 1], K + swKV8((np + 1) * 16 + lr16, lh));
        mma16816h(sh[2 * np],     qa[r][0], qa[r][1], 0u, 0u, kb[cur][0], 0u);
        mma16816h(sh[2 * np + 1], qa[r][0], qa[r][1], 0u, 0u, kb[cur][1], 0u);
      }

      __half2 x0 = asH2(sh[0][0]), x1 = asH2(sh[0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2(sh[nt][0])); x1 = __hmax2(x1, asH2(sh[nt][1])); }
      float t0 = fmaxf(__low2float(x0), __high2float(x0));
      float t1 = fmaxf(__low2float(x1), __high2float(x1));
      __half2 hn0, hn1;
      bool full = (tile == 0) || __any_sync(0xFFFFFFFFu, t0 > mx[r][0] + 4.f || t1 > mx[r][1] + 4.f);
      uint32_t vb[2][2];
      ldsm2t(vb[0], V + swKV8(lr16, lh));
      if (!full) {
        hn0 = __float2half2_rn(mx[r][0] + 8.f);
        hn1 = __float2half2_rn(mx[r][1] + 8.f);
      } else {
        t0 = fmaxf(t0, __shfl_xor_sync(0xFFFFFFFFu, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(0xFFFFFFFFu, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(0xFFFFFFFFu, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(0xFFFFFFFFu, t1, 2));
        if (tile == 0) {
          const float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
          mx[r][0] = n0; mx[r][1] = n1;
          hn0 = __float2half2_rn(n0 + 8.f); hn1 = __float2half2_rn(n1 + 8.f);
        } else {
          const float n0 = __half2float(__float2half(fmaxf(mx[r][0], t0)));
          const float n1 = __half2float(__float2half(fmaxf(mx[r][1], t1)));
          const float c0 = exp2f(mx[r][0] - n0), c1 = exp2f(mx[r][1] - n1);
          mx[r][0] = n0; mx[r][1] = n1;
          const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
          o[r][0] = asU32(__hmul2(asH2(o[r][0]), h0));
          o[r][1] = asU32(__hmul2(asH2(o[r][1]), h1));
          lsum0[r] *= c0; lsum2[r] *= c1;
          hn0 = __float2half2_rn(n0 + 8.f); hn1 = __float2half2_rn(n1 + 8.f);
        }
      }

#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int cur = t & 1;
        if (t + 1 < 4) ldsm2t(vb[cur ^ 1], V + swKV8((t + 1) * 16 + lr16, lh));
        uint32_t pa[4];
        pa[0] = ex2h2(asU32(__hsub2(asH2(sh[2 * t][0]), hn0)));
        pa[1] = ex2h2(asU32(__hsub2(asH2(sh[2 * t][1]), hn1)));
        pa[2] = ex2h2(asU32(__hsub2(asH2(sh[2 * t + 1][0]), hn0)));
        pa[3] = ex2h2(asU32(__hsub2(asH2(sh[2 * t + 1][1]), hn1)));
        mma16816_lsum(lsum0[r], lsum2[r], pa, ONES_H2, ONES_H2);
        mma16816h(o[r], pa[0], pa[1], pa[2], pa[3], vb[cur][0], vb[cur][1]);
      }
    }
  }

  half* Ys = reinterpret_cast<half*>(smem);
  const int stQ = tid >> 2, stC8 = (tid & 3) * 8;
#pragma unroll
  for (int r = 0; r < RR; ++r) {
    const size_t rl = r0 + r;
    if (rl >= rows) break;
    __syncthreads();
    if (warpLive) {
      const float inv0 = 1.f / lsum0[r], inv1 = 1.f / lsum2[r];
      const half* gBase = qkvg + rl * rowStride + 3 * W + h * 8 + tig * 2;
      const float2 ga = (i0 < n) ? __half22float2(*reinterpret_cast<const half2*>(gBase + (size_t)i0 * posStride)) : make_float2(0.f, 0.f);
      const float2 gb = (i1 < n) ? __half22float2(*reinterpret_cast<const half2*>(gBase + (size_t)i1 * posStride)) : make_float2(0.f, 0.f);
      const float2 f0 = __half22float2(asH2(o[r][0])), f1 = __half22float2(asH2(o[r][1]));
      const float s0x = 1.f / (1.f + __expf(-ga.x)), s0y = 1.f / (1.f + __expf(-ga.y));
      const float s1x = 1.f / (1.f + __expf(-gb.x)), s1y = 1.f / (1.f + __expf(-gb.y));
      const uint32_t y0 = pack2(f0.x * inv0 * s0x, f0.y * inv0 * s0y);
      const uint32_t y1 = pack2(f1.x * inv1 * s1x, f1.y * inv1 * s1y);
      *reinterpret_cast<half2*>(Ys + (wq * 16 + g) * 32 + lh * 8 + tig * 2) = asH2(y0);
      *reinterpret_cast<half2*>(Ys + (wq * 16 + g + 8) * 32 + lh * 8 + tig * 2) = asH2(y1);
      // Test the actual FP16 results. A nonfinite sum stays nonfinite through
      // the multiplies, and a finite result can overflow on conversion.
      auto bad = [](uint32_t y) { return ((y & 0x7c007c00u) + 0x04000400u) & 0x80008000u; };
      if ((i0 < n && bad(y0)) || (i1 < n && bad(y1))) atomicExch(pvOvf, 1u);
    }
    __syncthreads();
    if (tid < 128 && q0 + stQ < n) {
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)(q0 + stQ) * outPosStride + hgOff + stC8) =
          *reinterpret_cast<const uint4*>(Ys + stQ * 32 + stC8);
    }
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper or sm_80+ when LF_AF2_EXTRAMSA_NONHOPPER=1)
#endif
}

// =================================================================================================
// Host Launchers
// =================================================================================================
static void setSmem(const void* fn, int bytes, const char* name) {
  cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err != cudaSuccess) { fprintf(stderr, "extra90 cudaFuncSetAttribute(%s, %d) failed: %s\n", name, bytes, cudaGetErrorString(err)); exit(1); }
}

bool tu_nonHopperOk() {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, extraTransBf16K) != cudaSuccess || attr.ptxVersion < 80) return false;
  int dev = 0, optin = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
    return false;
  return optin >= (int)ET_SMEM && optin >= (int)LQ_SMEM;
}

void tu_f32ToBf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream) {
  const unsigned g = (unsigned)(((n + 3) / 4 + 255) / 256);
  f32ToBf16K<<<g, 256, 0, stream>>>(src, dst, n);
}

void tu_lnBf16_64(const __nv_bfloat16* src, half* dst, size_t rows,
                  const float* lnS, const float* lnO, cudaStream_t stream) {
  lnBf16_64K<<<(unsigned)((rows + 31) / 32), 256, 0, stream>>>(src, dst, rows, lnS, lnO);
}

static int extraDev() {
  int dev = -1;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess || dev < 0) { fprintf(stderr, "extra90 cudaGetDevice failed: %s\n", cudaGetErrorString(err)); exit(1); }
  return dev;
}

static int extraSms(int dev) {
  static thread_local int lastDev = -1;
  static thread_local int sms = 0;
  if (lastDev != dev) {
    int s = 0;
    cudaError_t err = cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev);
    if (err != cudaSuccess || s <= 0) { fprintf(stderr, "extra90 cudaDeviceGetAttribute(SMs) failed: %s\n", cudaGetErrorString(err)); exit(1); }
    sms = s;
    lastDev = dev;
  }
  return sms;
}

void tu_extraTransBf16(const __nv_bfloat16* extraIn, __nv_bfloat16* extraOut, size_t rows,
                       const float* lnS, const float* lnO,
                       const half* w1, const float* b1, const half* w2, const float* b2,
                       cudaStream_t stream) {
  const int dev = extraDev();
  const int sms = extraSms(dev);
  static thread_local std::set<int> readyDevs;
  if (!readyDevs.count(dev)) { setSmem((const void*)extraTransBf16K, (int)ET_SMEM, "extraTransBf16K"); readyDevs.insert(dev); }
  const size_t tiles = (rows + 15) / 16;
  const unsigned grid = (unsigned)std::min<size_t>((tiles + ET_WARPS - 1) / ET_WARPS, (size_t)sms * 8);
  extraTransBf16K<<<grid, ET_WARPS * 32, ET_SMEM, stream>>>(extraIn, extraOut, rows, lnS, lnO, w1, b1, w2, b2);
}

void tu_projAdd128To64Bf16(const half* x, const half* wo, const float* bo,
                           __nv_bfloat16* y, size_t rows, cudaStream_t stream) {
  const int sms = extraSms(extraDev());
  const size_t tiles = (rows + 15) / 16;
  const unsigned grid = (unsigned)std::min<size_t>((tiles + 3) / 4, (size_t)sms * 16);
  projAdd128To64Bf16K<<<grid, 128, 0, stream>>>(x, wo, bo, y, rows);
}

void tu_gaInBf16(const __nv_bfloat16* msa, const float* mask,
                 const float* lnS, const float* lnO,
                 const half* wk, const half* wv, const half* wg, const float* gb,
                 float* kv, half* gate, float* qsum, float* msum,
                 int L, int N, int rowsPerBlock, cudaStream_t stream) {
  const int Y = (N + rowsPerBlock - 1) / rowsPerBlock;
  gaInBf16K<4><<<dim3((unsigned)((L + 15) / 16), (unsigned)Y), 128, 0, stream>>>(
      msa, mask, lnS, lnO, wk, wv, wg, gb, kv, gate, qsum, msum, L, N, rowsPerBlock);
}

void tu_gaOutBf16(const half* gate, const float* avg, const half* wo, const float* bo,
                  __nv_bfloat16* msa, int L, int N, int rowsPerBlock, cudaStream_t stream) {
  const int Y = (N + rowsPerBlock - 1) / rowsPerBlock;
  gaOutBf16K<4><<<dim3((unsigned)((L + 15) / 16), (unsigned)Y), 128, 0, stream>>>(
      gate, avg, wo, bo, msa, L, N, rowsPerBlock);
}

void tu_lnQkvg64Bf16(const __nv_bfloat16* x, const float* lnS, const float* lnO,
                     const half* W, const float* qb, half* out,
                     size_t rows, cudaStream_t stream) {
  const int dev = extraDev();
  const int sms = extraSms(dev);
  static thread_local std::set<int> readyDevs;
  if (!readyDevs.count(dev)) { setSmem((const void*)lnQkvg64Bf16K, (int)LQ_SMEM, "lnQkvg64Bf16K"); readyDevs.insert(dev); }
  const size_t tiles = (rows + 15) / 16;
  const unsigned grid = (unsigned)std::min<size_t>((tiles + LQ_WARPS - 1) / LQ_WARPS, (size_t)sms * 8);
  lnQkvg64Bf16K<<<grid, LQ_WARPS * 32, LQ_SMEM, stream>>>(x, lnS, lnO, W, qb, out, rows);
}

void tu_projAdd64Bf16(const half* x, const half* wo, const float* bo,
                      __nv_bfloat16* y, size_t rows, cudaStream_t stream) {
  const int sms = extraSms(extraDev());
  const size_t tiles = (rows + 15) / 16;
  const unsigned grid = (unsigned)std::min<size_t>((tiles + 3) / 4, (size_t)sms * 16);
  projAdd64Bf16K<<<grid, 128, 0, stream>>>(x, wo, bo, y, rows);
}

bool tu_extraFlashD8(const half* qkvg, const half* bias, int biasStride,
                     half* out, int n, size_t rows, float scale, cudaStream_t stream, unsigned* pvOvf) {
  if (n < 32 || rows < 4 || (biasStride & 7) != 0) return false;
  dim3 grid((unsigned)((n + 31) / 32), (unsigned)(((rows + 3) / 4) * 2));
  extraFlashD8K<<<grid, 256, 0, stream>>>(qkvg, bias, biasStride, out, n, rows, scale, pvOvf);
  return true;
}

}  // namespace extra90
