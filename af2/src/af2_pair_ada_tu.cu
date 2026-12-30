// af2_pair_ada_tu.cu - Dedicated Ada Lovelace (sm_89) C=128 Pairformer FP8 TU for cf-af2.
//
// Self-contained separate translation unit (zero register-pressure leakage into af2.cu):
//   - LF_AF2_PAIR_ADA=0 (default): compiles to an empty TU (0 device kernels).
//   - Native on sm_89 only; empty stubs on sm_75, 80, 86, 90a, 100a, 120a.
//   - Zero __restrict__, zero -lcuda linkage, RelaxedCaptureGuard in ready().
//   - Portable across CUDA 12.4 (mma8f QK) and CUDA 12.8+ (mma8h QK; PV always uses FP32 mma8f).
//   - KITE safety: pre-store non-finite traps on BF16/FP16/E4M3/LN wired to *ovf (fl90::pvOvfDev()).
#include "af2_pair_ada.h"
#if LF_AF2_PAIR_ADA
#include <cmath>
#include <cstdint>

namespace af2_pair_ada {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#define AF2_PAIR_ADA_DEV 1
static __global__ void __launch_bounds__(32) probeSm89K() {}
#else
#define AF2_PAIR_ADA_DEV 0
static __global__ void probeSm89K() {}
#endif

#if AF2_PAIR_ADA_DEV && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define AF2_PAIR_ADA_MMA8H 1
#else
#define AF2_PAIR_ADA_MMA8H 0
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;
using F8   = __nv_fp8_e4m3;

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) active = true;
    else (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (active) {
      if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
    }
  }
};

#if AF2_PAIR_ADA_DEV
constexpr float LOG2E_F = 1.4426950408889634f;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp16u(uint32_t dstOff, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dstOff), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t off) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(off) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ uint32_t lds32u(uint32_t off) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(off));
  return v;
}
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float t0, t1;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(t0), "+f"(d2), "=f"(t1)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(t0), "f"(t1));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#if AF2_PAIR_ADA_MMA8H
__device__ __forceinline__ void mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return r;
}
__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t asU32(__half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) { return asU32(__hmax2(asH2(a), asH2(b))); }

__device__ __forceinline__ uint32_t packH2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t packB2(float a, float b) {
  const B162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ bool half2NonFinite(uint32_t u) {
  return ((u & 0x7C00u) == 0x7C00u) || (((u >> 16) & 0x7C00u) == 0x7C00u);
}
__device__ __forceinline__ uint32_t half2ExpCarry(uint32_t u) {
  return (u & 0x7C007C00u) + 0x04000400u;
}
__device__ __forceinline__ bool bf16x2NonFinite(uint32_t u) {
  return ((u & 0x7F80u) == 0x7F80u) || (((u >> 16) & 0x7F80u) == 0x7F80u);
}
__device__ __forceinline__ float sigmH(float g) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ void transpose4(uint32_t (&w)[4], int lane) {
  const bool o1 = (lane & 1) != 0, o2 = (lane & 2) != 0;
  uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}
#ifndef LF_SWZ_BANK_FIX2
#define LF_SWZ_BANK_FIX2 0
#endif
__device__ __forceinline__ int stageSw32(int k, int c) {
#if LF_SWZ_BANK_FIX2
  return k * 32 + ((((c >> 3) ^ ((k >> 1) & 3)) << 3) | (c & 7));
#else
  return k * 32 + ((((c >> 3) ^ (k & 3)) << 3) | (c & 7));
#endif
}
__device__ __forceinline__ int swx8(int r, int c) {
  return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15);
}
__device__ __forceinline__ int swO16(int r, int c) {
  return r * 128 + ((((c >> 3) ^ (r & 7)) << 3) | (c & 7));
}
__device__ __forceinline__ void ldA8(uint32_t* xa, const unsigned char* Xs, int r0, int ks, int lane) {
  ldsm4(xa, Xs + swx8(r0 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}
__device__ __forceinline__ void ldB8(uint32_t* fb, const unsigned char* Ws, int n0, int ks, int lane) {
  const int n = n0 + (lane & 7) + ((lane >> 4) << 3);
  ldsm4(fb, Ws + swx8(n, ks * 32 + ((lane >> 3) & 1) * 16));
}
__device__ __forceinline__ uint32_t packPA(uint32_t q0, uint32_t q1, int g, int tig) {
  const uint32_t mine = (tig & 1) ? q1 : q0;
  const uint32_t send = (tig & 1) ? q0 : q1;
  const uint32_t got  = __shfl_xor_sync(~0u, send, 1);
  const uint32_t p    = (tig & 1) ? (got | (mine << 16)) : (mine | (got << 16));
  const int src = (g << 2) | ((tig & 1) << 1) | (tig >> 1);
  return __shfl_sync(~0u, p, src);
}

// Exact 4-lane-per-row C=128 BF16 -> E4M3 LayerNorm with cold 0x1p-72f overflow guard + KITE ovf trap.
template <class RowPtrFn>
__device__ __forceinline__ void ln8Safe16(RowPtrFn rowPtr, const float* sSc, const float* sOf,
                                          unsigned char* X8, int lane, unsigned* ovf) {
  const int b = lane >> 2, t = (lane & 3) * 4;
  auto tree = [](float4* s) {
    float u[4] = { s[0].x + s[1].x, s[0].y + s[1].y, s[0].z + s[1].z, s[0].w + s[1].w };
#pragma unroll
    for (int o = 2; o; o >>= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j) u[j] += __shfl_xor_sync(~0u, u[j], o);
    return (u[0] + u[2]) + (u[1] + u[3]);
  };
  bool anyBad = false;
  for (int base = 0; base < 16; base += 8) {
    const int r = base + b;
    const B16* xp = rowPtr(r);
    float4 v[8];
    bool nfIn = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = t + (i & 1) * 16 + (i >> 1) * 32;
      const uint2 w = xp ? *reinterpret_cast<const uint2*>(xp + c) : make_uint2(0u, 0u);
      const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.x));
      const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.y));
      v[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
      nfIn |= !(isfinite(lo.x) && isfinite(lo.y) && isfinite(hi.x) && isfinite(hi.y));
    }
    anyBad |= nfIn;
    float4 s[2] = { v[0], v[1] };
#pragma unroll
    for (int i = 2; i < 8; ++i) {
      float4& a = s[i & 1];
      a.x += v[i].x; a.y += v[i].y; a.z += v[i].z; a.w += v[i].w;
    }
    float mean = tree(s) * (1.f / 128.f);
    float4 q[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float4& a = q[i & 1];
      const float d0 = v[i].x - mean, d1 = v[i].y - mean, d2 = v[i].z - mean, d3 = v[i].w - mean;
      a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
    }
    float var = tree(q) * (1.f / 128.f);
    float inv = rsqrtf(var + 1e-5f);
    bool rowNf = nfIn;
    rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, 2) != 0);
    rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, 1) != 0);
    float scaleX = 1.f, mu = mean, invR = inv;
    const bool needCold = (!rowNf) && (!isfinite(mean) || !isfinite(var));
    if (__builtin_expect(__any_sync(~0u, needCold) != 0, 0)) {
      constexpr float S = 0x1p-72f;
      s[0] = make_float4(0.f, 0.f, 0.f, 0.f); s[1] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float4& a = s[i & 1];
        a.x += v[i].x * S; a.y += v[i].y * S; a.z += v[i].z * S; a.w += v[i].w * S;
      }
      const float mS = tree(s) * (1.f / 128.f);
      q[0] = make_float4(0.f, 0.f, 0.f, 0.f); q[1] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float4& a = q[i & 1];
        const float d0 = v[i].x * S - mS, d1 = v[i].y * S - mS, d2 = v[i].z * S - mS, d3 = v[i].w * S - mS;
        a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
      }
      const float vS = tree(q) * (1.f / 128.f);
      if (needCold) {
        scaleX = S;
        mu = mS;
        invR = (vS == 0.f) ? 0.f : rsqrtf(vS);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = t + (i & 1) * 16 + (i >> 1) * 32;
      const float4 sc = *reinterpret_cast<const float4*>(sSc + c);
      const float4 of = *reinterpret_cast<const float4*>(sOf + c);
      const float y0 = ((v[i].x * scaleX - mu) * invR * sc.x + of.x) * XN_SCALE;
      const float y1 = ((v[i].y * scaleX - mu) * invR * sc.y + of.y) * XN_SCALE;
      const float y2 = ((v[i].z * scaleX - mu) * invR * sc.z + of.z) * XN_SCALE;
      const float y3 = ((v[i].w * scaleX - mu) * invR * sc.w + of.w) * XN_SCALE;
      if (xp) {
        anyBad |= !(fabsf(y0) <= 448.f) || !(fabsf(y1) <= 448.f) ||
                  !(fabsf(y2) <= 448.f) || !(fabsf(y3) <= 448.f);
      }
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y0, y1), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y2, y3), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(X8 + swx8(r, c)) = (lo & 0xFFFFu) | (hi << 16);
    }
  }
  if (__builtin_expect(__any_sync(~0u, anyBad) != 0, 0) && lane == 0 && ovf) atomicExch(ovf, 1u);
}
#endif

// ============================================================================
// 1. triOutAdaK: 4-CTA/SM VST C=128 triangleOut (F8 gate, direct FP16 Wout)
// ============================================================================
static __global__ void __launch_bounds__(128, 4)
triOutAdaK(const B16* prod, const float* cnScale, const float* cnOffset,
           const half* Wout, const F8* t2, B16* pair,
           int L, int Lp, const float* ob, unsigned* ovf) {
#if AF2_PAIR_ADA_DEV
  constexpr int C = 128, WARPS = 4, R = 64, NTH = 128, NC = 32, LDP = R + 8, KS = 8;
  constexpr size_t STAGE = (size_t)C * NC * 2;
  constexpr size_t PS = (size_t)C * LDP * 2;
  static_assert(2 * STAGE <= PS && PS + (2 * R + 2 * C) * 4 <= SMEM_TRIOUT, "20 KB SMEM");

  extern __shared__ __align__(16) unsigned char smem[];
  B16* Ps     = reinterpret_cast<B16*>(smem);
  float* stat = reinterpret_cast<float*>(smem + PS);
  float* nsc  = stat + 2 * R;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  nsc[tid]     = cnScale[tid];
  nsc[C + tid] = cnOffset[tid];

  const size_t plane = (size_t)Lp * (size_t)Lp, row0 = (size_t)blockIdx.x * R;
  auto pairAt = [&](size_t row) -> size_t {
    if (row >= plane) return SIZE_MAX;
    const unsigned u = (unsigned)row, i = u / (unsigned)Lp, j = u - i * (unsigned)Lp;
    return (i < (unsigned)L && j < (unsigned)L) ? ((size_t)i * (size_t)L + (size_t)j) : SIZE_MAX;
  };

#pragma unroll
  for (int t0 = 0; t0 < C * (R / 8); t0 += NTH) {
    const int t = t0 + tid, c = t >> 3, r = (t & 7) << 3;
    const size_t row = row0 + (size_t)r;
    cp16(Ps + c * LDP + r, prod + (size_t)c * plane + (row < plane ? row : 0), row < plane);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  constexpr int W = 8, G = 4;
  auto reduce = [&](float (&s)[G]) {
    s[0] += s[2]; s[1] += s[3];
    float v = s[0] + s[1];
#pragma unroll
    for (int d = W / 2; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d, W);
    return v;
  };

  bool ovfFlag = false;
  for (int base = 0; base < R; base += 2 * WARPS * G) {
    const int r = base + 2 * (warp * G + (lane >> 3));
    uint32_t words[G][4];
#pragma unroll
    for (int j = 0; j < G; ++j)
#pragma unroll
      for (int k = 0; k < 4; ++k)
        words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + ((lane & 7) + W * j + 32 * k) * LDP + r);

#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float sum[G] = {}, sq[G] = {};
      bool nfIn = false;
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float v = (float)reinterpret_cast<const B16*>(&words[j][k])[e];
          nfIn |= !isfinite(v);
          sum[j] += v;
        }
      if (pairAt(row0 + (size_t)(r + e)) != SIZE_MAX) ovfFlag |= nfIn;
      float mean = reduce(sum) * (1.f / 128.f);
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float x = (float)reinterpret_cast<const B16*>(&words[j][k])[e] - mean;
          sq[j] += x * x;
        }
      float var = reduce(sq) * (1.f / 128.f);
      float inv = rsqrtf(var + 1e-5f);
      bool rowNf = nfIn;
#pragma unroll
      for (int d = W / 2; d; d >>= 1) rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, d, W) != 0);
      const bool needCold = (!rowNf) && (!isfinite(mean) || !isfinite(var));
      if (__builtin_expect(__any_sync(~0u, needCold) != 0, 0)) {
        constexpr float S = 0x1p-72f;
        float ss[G] = {}, qs[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) ss[j] += (float)reinterpret_cast<const B16*>(&words[j][k])[e] * S;
        const float mS = reduce(ss) * (1.f / 128.f);
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float d = (float)reinterpret_cast<const B16*>(&words[j][k])[e] * S - mS;
            qs[j] += d * d;
          }
        const float vS = reduce(qs) * (1.f / 128.f);
        if (needCold) {
#pragma unroll
          for (int j = 0; j < G; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float sv = (float)reinterpret_cast<const B16*>(&words[j][k])[e] * S;
              Ps[((lane & 7) + W * j + 32 * k) * LDP + r + e] = __float2bfloat16_rn(sv);
            }
          mean = mS;
          inv = (vS == 0.f) ? rsqrtf(1e-5f) : rsqrtf(vS);
        }
      }
      if ((lane & 7) == 0) {
        stat[r + e] = mean;
        stat[R + r + e] = inv;
      }
    }
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * nsc[k] + nsc[C + k];
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k = ks * 16 + 2 * tig;
    xa[ks][0] = packH2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = packH2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = packH2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = packH2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();

  const int k0 = tid >> 2, c0 = (tid & 3) << 3;
  const int sw0 = stageSw32(k0, c0);
  auto Ws = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE); };
  auto issue = [&](int n, int st) {
    half* w = Ws(st) + sw0;
    const half* s = Wout + (size_t)k0 * C + n * NC + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) cp16(w + it * 32 * NC, s + (size_t)(it * 32) * C, true);
    cpCommit();
  };
  issue(0, 0);

  B16* pr2[2];
  const F8* gr2[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + (size_t)(warp * 16 + g + 8 * h), pr = pairAt(row);
    live[h] = pr != SIZE_MAX;
    pr2[h] = pair + (live[h] ? pr : 0) * C + tig * 8;
    gr2[h] = t2   + (live[h] ? row : 0) * C + tig * 8;
  }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  for (int n = 0; n < 4; ++n) {
    uint4 pw[2];
    uint2 gw[2];
    const float4 ob0 = __ldg(reinterpret_cast<const float4*>(ob + n * NC + tig * 8));
    const float4 ob1 = __ldg(reinterpret_cast<const float4*>(ob + n * NC + tig * 8 + 4));
#pragma unroll
    for (int h = 0; h < 2; ++h) if (live[h]) {
      gw[h] = *reinterpret_cast<const uint2*>(gr2[h] + n * NC);
      pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + n * NC);
    }
    cpWait<0>();
    __syncthreads();
    if (n + 1 < 4) issue(n + 1, (n & 1) ^ 1);
    const half* w = Ws(n & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw32(kl, cl));
#pragma unroll
    for (int s = 0; s < 2 * KS; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 2 * KS) {
        ldsm4t(fb[cur ^ 1], w + stageSw32(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      }
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const float bArr[8] = { ob0.x, ob0.y, ob0.z, ob0.w, ob1.x, ob1.y, ob1.z, ob1.w };
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        transpose4(ov[e], lane);
      }
      if (!live[h]) continue;
      const uint32_t ps[4] = { pw[h].x, pw[h].y, pw[h].z, pw[h].w };
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t gwS = (s < 2) ? gw[h].x : gw[h].y;
        __nv_fp8x2_e4m3 e8;
        e8.__x = (__nv_fp8x2_storage_t)((gwS >> ((s & 1) * 16)) & 0xffffu);
        const float2 g2 = float2(e8);
        float2 v = __bfloat1622float2(*reinterpret_cast<const B162*>(&ps[s]));
        const float o0 = __uint_as_float(ov[0][s]) + bArr[2 * s];
        const float o1 = __uint_as_float(ov[1][s]) + bArr[2 * s + 1];
        v.x += o0 * sigmH(g2.x);
        v.y += o1 * sigmH(g2.y);
        o[s] = packB2(v.x, v.y);
        ovfFlag |= bf16x2NonFinite(o[s]);
      }
      *reinterpret_cast<uint4*>(pr2[h] + n * NC) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  if (__builtin_expect(__any_sync(~0u, ovfFlag) != 0, 0) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)t2; (void)pair; (void)L; (void)Lp; (void)ob; (void)ovf;
#endif
}

// ============================================================================
// 2. triOutTinAdaK: 3-CTA/SM Fused Outgoing triangleOut (on swapped prod^T) + Incoming triIn8
// ============================================================================
static __global__ void __launch_bounds__(128, 3)
triOutTinAdaK(const __grid_constant__ TriOutTinParams p) {
#if AF2_PAIR_ADA_DEV
  constexpr int C = 128, WARPS = 4, R = 64, NTH = 128, NC_OUT = 32, LDP = R + 8, KS = 8;
  constexpr size_t STAGE_OUT = (size_t)C * NC_OUT * 2;   // 8,192 B
  constexpr size_t PS = (size_t)C * LDP * 2;             // 18,432 B
  static_assert(2 * STAGE_OUT + (size_t)R * C * 2 == SMEM_TRIOUT_TIN, "32 KB SMEM");

  extern __shared__ __align__(16) unsigned char smem[];
  B16* Ps     = reinterpret_cast<B16*>(smem);
  float* stat = reinterpret_cast<float*>(smem + PS);
  float* nsc  = stat + 2 * R;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  nsc[tid]     = p.cnScale[tid];
  nsc[C + tid] = p.cnOffset[tid];

  const int L = p.L, Lp = p.Lp;
  const size_t plane = (size_t)Lp * (size_t)Lp, row0 = (size_t)blockIdx.x * R;
  // Swapped Outgoing contraction: linear q = iq*Lp + jq corresponds to pair[jq, iq] & t2[jq*Lp + iq]!
  auto pairAtT = [&](size_t row, size_t& rowT) -> size_t {
    if (row >= plane) { rowT = 0; return SIZE_MAX; }
    const unsigned u = (unsigned)row, iq = u / (unsigned)Lp, jq = u - iq * (unsigned)Lp;
    rowT = (size_t)jq * (size_t)Lp + (size_t)iq;
    return (iq < (unsigned)L && jq < (unsigned)L) ? ((size_t)jq * (size_t)L + (size_t)iq) : SIZE_MAX;
  };

#pragma unroll
  for (int t0 = 0; t0 < C * (R / 8); t0 += NTH) {
    const int t = t0 + tid, c = t >> 3, r = (t & 7) << 3;
    const size_t row = row0 + (size_t)r;
    cp16(Ps + c * LDP + r, p.prod + (size_t)c * plane + (row < plane ? row : 0), row < plane);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  constexpr int W = 8, G = 4;
  auto reduce = [&](float (&s)[G]) {
    s[0] += s[2]; s[1] += s[3];
    float v = s[0] + s[1];
#pragma unroll
    for (int d = W / 2; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d, W);
    return v;
  };

  bool ovfFlag = false;
  for (int base = 0; base < R; base += 2 * WARPS * G) {
    const int r = base + 2 * (warp * G + (lane >> 3));
    uint32_t words[G][4];
#pragma unroll
    for (int j = 0; j < G; ++j)
#pragma unroll
      for (int k = 0; k < 4; ++k)
        words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + ((lane & 7) + W * j + 32 * k) * LDP + r);

#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float sum[G] = {}, sq[G] = {};
      bool nfIn = false;
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float v = (float)reinterpret_cast<const B16*>(&words[j][k])[e];
          nfIn |= !isfinite(v);
          sum[j] += v;
        }
      size_t tmpT = 0;
      if (pairAtT(row0 + (size_t)(r + e), tmpT) != SIZE_MAX) ovfFlag |= nfIn;
      float mean = reduce(sum) * (1.f / 128.f);
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float x = (float)reinterpret_cast<const B16*>(&words[j][k])[e] - mean;
          sq[j] += x * x;
        }
      float var = reduce(sq) * (1.f / 128.f);
      float inv = rsqrtf(var + 1e-5f);
      bool rowNf = nfIn;
#pragma unroll
      for (int d = W / 2; d; d >>= 1) rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, d, W) != 0);
      const bool needCold = (!rowNf) && (!isfinite(mean) || !isfinite(var));
      if (__builtin_expect(__any_sync(~0u, needCold) != 0, 0)) {
        constexpr float S = 0x1p-72f;
        float ss[G] = {}, qs[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) ss[j] += (float)reinterpret_cast<const B16*>(&words[j][k])[e] * S;
        const float mS = reduce(ss) * (1.f / 128.f);
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float d = (float)reinterpret_cast<const B16*>(&words[j][k])[e] * S - mS;
            qs[j] += d * d;
          }
        const float vS = reduce(qs) * (1.f / 128.f);
        if (needCold) {
#pragma unroll
          for (int j = 0; j < G; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float sv = (float)reinterpret_cast<const B16*>(&words[j][k])[e] * S;
              Ps[((lane & 7) + W * j + 32 * k) * LDP + r + e] = __float2bfloat16_rn(sv);
            }
          mean = mS;
          inv = (vS == 0.f) ? rsqrtf(1e-5f) : rsqrtf(vS);
        }
      }
      if ((lane & 7) == 0) {
        stat[r + e] = mean;
        stat[R + r + e] = inv;
      }
    }
  }
  __syncthreads();

  // Phase 1b: Outgoing Wout GEMM + pair RMW + keep updated BF16 rows in Pnew [16384..32768)
  uint32_t xa[KS][4];
  {
    const int ra = warp * 16 + g, rb = ra + 8;
    const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
    auto nrm = [&](int r, float m, float inv, int k) {
      return ((float)Ps[k * LDP + r] - m) * inv * nsc[k] + nsc[C + k];
    };
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k = ks * 16 + 2 * tig;
      xa[ks][0] = packH2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
      xa[ks][1] = packH2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
      xa[ks][2] = packH2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
      xa[ks][3] = packH2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
    }
  }
  __syncthreads();

  B16* Pnew = reinterpret_cast<B16*>(smem + 2 * STAGE_OUT);
  const int k0 = tid >> 2, c0 = (tid & 3) << 3;
  const int sw0 = stageSw32(k0, c0);
  auto Ws = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE_OUT); };
  auto issueOut = [&](int n, int st) {
    half* w = Ws(st) + sw0;
    const half* s = p.Wout + (size_t)k0 * C + n * NC_OUT + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) cp16(w + it * 32 * NC_OUT, s + (size_t)(it * 32) * C, true);
    cpCommit();
  };
  issueOut(0, 0);

  B16* pr2[2];
  const F8* gr2[2];
  bool live[2];
  float mVal[2];
  size_t rowT2[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + (size_t)(warp * 16 + g + 8 * h);
    const size_t pr = pairAtT(row, rowT2[h]);
    live[h] = pr != SIZE_MAX;
    pr2[h] = p.pair  + (live[h] ? pr : 0) * C + tig * 8;
    gr2[h] = p.t2Out + (live[h] ? rowT2[h] : 0) * C + tig * 8;
    mVal[h] = live[h] ? (p.mask ? p.mask[pr] : 1.f) : 0.f;
  }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  for (int n = 0; n < 4; ++n) {
    uint4 pw[2];
    uint2 gw[2];
    const float4 ob0 = __ldg(reinterpret_cast<const float4*>(p.ob + n * NC_OUT + tig * 8));
    const float4 ob1 = __ldg(reinterpret_cast<const float4*>(p.ob + n * NC_OUT + tig * 8 + 4));
#pragma unroll
    for (int h = 0; h < 2; ++h) if (live[h]) {
      gw[h] = *reinterpret_cast<const uint2*>(gr2[h] + n * NC_OUT);
      pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + n * NC_OUT);
    }
    cpWait<0>();
    __syncthreads();
    if (n + 1 < 4) issueOut(n + 1, (n & 1) ^ 1);
    const half* w = Ws(n & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw32(kl, cl));
#pragma unroll
    for (int s = 0; s < 2 * KS; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 2 * KS) {
        ldsm4t(fb[cur ^ 1], w + stageSw32(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      }
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const float bArr[8] = { ob0.x, ob0.y, ob0.z, ob0.w, ob1.x, ob1.y, ob1.z, ob1.w };
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        transpose4(ov[e], lane);
      }
      const int lr = warp * 16 + g + 8 * h;
      if (!live[h]) {
        *reinterpret_cast<uint4*>(Pnew + lr * C + n * NC_OUT + tig * 8) = make_uint4(0u, 0u, 0u, 0u);
        continue;
      }
      const uint32_t ps[4] = { pw[h].x, pw[h].y, pw[h].z, pw[h].w };
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t gwS = (s < 2) ? gw[h].x : gw[h].y;
        __nv_fp8x2_e4m3 e8;
        e8.__x = (__nv_fp8x2_storage_t)((gwS >> ((s & 1) * 16)) & 0xffffu);
        const float2 g2 = float2(e8);
        float2 v = __bfloat1622float2(*reinterpret_cast<const B162*>(&ps[s]));
        const float o0 = __uint_as_float(ov[0][s]) + bArr[2 * s];
        const float o1 = __uint_as_float(ov[1][s]) + bArr[2 * s + 1];
        v.x += o0 * sigmH(g2.x);
        v.y += o1 * sigmH(g2.y);
        o[s] = packB2(v.x, v.y);
        ovfFlag |= bf16x2NonFinite(o[s]);
      }
      const uint4 o4 = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(pr2[h] + n * NC_OUT) = o4;
      *reinterpret_cast<uint4*>(Pnew + lr * C + n * NC_OUT + tig * 8) = o4;
    }
  }
  __syncthreads();

  // Phase 2a: Incoming left_norm_input on Pnew (in SMEM, 0 HBM reads!) -> X8 [0..8192) -> xa8[4][4]
  unsigned char* X8w = smem + (size_t)warp * 2048;
  ln8Safe16([&](int r) -> const B16* {
      size_t tmpT = 0;
      const size_t row = row0 + (size_t)(warp * 16 + r);
      return pairAtT(row, tmpT) != SIZE_MAX ? (Pnew + (warp * 16 + r) * C) : nullptr;
    }, p.inLnScale, p.inLnOffset, X8w, lane, p.ovf);
  __syncwarp();

  uint32_t xa8[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) ldA8(xa8[ks], X8w, 0, ks, lane);
  __syncthreads();

  // Phase 2b: Incoming triIn8 (16 a/b steps + 4 t2In gating steps), NC=16, CH=8, R=64, MT=1
  constexpr int NC_IN = 16, CH = 8, LDT = R + 8, AB_STEPS = 16, STEPS = 20;
  constexpr size_t STAGE_IN = (size_t)2 * NC_IN * C;  // 4,096 B
  auto W0 = [&](int s) { return smem + (size_t)s * STAGE_IN; };
  auto W1 = [&](int s) { return W0(s) + (size_t)NC_IN * C; };
  F8* Ta = reinterpret_cast<F8*>(smem + 2 * STAGE_IN);
  F8* Tb = Ta + CH * LDT;

  auto issueIn = [&](int j, int st) {
    const size_t t0 = (j < AB_STEPS) ? (size_t)j : (size_t)(4 * C / NC_IN + 2 * (j - AB_STEPS));
    const size_t t1 = (j < AB_STEPS) ? (size_t)(2 * C / NC_IN + j) : (t0 + 1);
    const int nn = tid >> 3, c = (tid & 7) << 4;
    cp16(W0(st) + swx8(nn, c), p.Wt8In + (t0 * NC_IN + nn) * C + c, true);
    cp16(W1(st) + swx8(nn, c), p.Wt8In + (t1 * NC_IN + nn) * C + c, true);
    cpCommit();
  };
  issueIn(0, 0);

  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const int ch0 = tid >> 3, r8 = (tid & 7) << 3;

  for (int it = 0; it < STEPS; ++it) {
    const int st = it & 1;
    const bool gating = it >= AB_STEPS;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < STEPS) issueIn(it + 1, st ^ 1);
    const unsigned char* w0 = W0(st);
    const unsigned char* w1 = W1(st);
    float pv[2][4] = {}, qv[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t f0[4], f1[4];
      ldB8(f0, w0, 0, ks, lane);
      ldB8(f1, w1, 0, ks, lane);
      mma8f(pv[0], xa8[ks], f0[0], f0[1]);
      mma8f(pv[1], xa8[ks], f0[2], f0[3]);
      mma8f(qv[0], xa8[ks], f1[0], f1[1]);
      mma8f(qv[1], xa8[ks], f1[2], f1[3]);
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int col  = gating ? (4 * C + 2 * (it - AB_STEPS) * NC_IN + nt * 8 + tig * 2) : (it * NC_IN + nt * 8 + tig * 2);
      const int qcol = gating ? (col + NC_IN) : (2 * C + col);
      const float2 bp = __ldg(reinterpret_cast<const float2*>(p.biasIn + col));
      const float2 bq = __ldg(reinterpret_cast<const float2*>(p.biasIn + qcol));
      pv[nt][0] = pv[nt][0] * p.alphaIn + bp.x; pv[nt][1] = pv[nt][1] * p.alphaIn + bp.y;
      pv[nt][2] = pv[nt][2] * p.alphaIn + bp.x; pv[nt][3] = pv[nt][3] * p.alphaIn + bp.y;
      qv[nt][0] = qv[nt][0] * p.alphaIn + bq.x; qv[nt][1] = qv[nt][1] * p.alphaIn + bq.y;
      qv[nt][2] = qv[nt][2] * p.alphaIn + bq.x; qv[nt][3] = qv[nt][3] * p.alphaIn + bq.y;
    }

    if (gating) {
      const int cBase = 2 * (it - AB_STEPS) * NC_IN;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c = cBase + nt * 8 + tig * 2;
        if (live[0]) {
          ovfFlag |= !(fabsf(pv[nt][0]) <= 448.f) || !(fabsf(pv[nt][1]) <= 448.f)
                  || !(fabsf(qv[nt][0]) <= 448.f) || !(fabsf(qv[nt][1]) <= 448.f);
          *reinterpret_cast<unsigned short*>(p.t2In + rowT2[0] * C + c) =
              __nv_cvt_float2_to_fp8x2(make_float2(pv[nt][0], pv[nt][1]), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<unsigned short*>(p.t2In + rowT2[0] * C + c + NC_IN) =
              __nv_cvt_float2_to_fp8x2(make_float2(qv[nt][0], qv[nt][1]), __NV_SATFINITE, __NV_E4M3);
        }
        if (live[1]) {
          ovfFlag |= !(fabsf(pv[nt][2]) <= 448.f) || !(fabsf(pv[nt][3]) <= 448.f)
                  || !(fabsf(qv[nt][2]) <= 448.f) || !(fabsf(qv[nt][3]) <= 448.f);
          *reinterpret_cast<unsigned short*>(p.t2In + rowT2[1] * C + c) =
              __nv_cvt_float2_to_fp8x2(make_float2(pv[nt][2], pv[nt][3]), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<unsigned short*>(p.t2In + rowT2[1] * C + c + NC_IN) =
              __nv_cvt_float2_to_fp8x2(make_float2(qv[nt][2], qv[nt][3]), __NV_SATFINITE, __NV_E4M3);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ch = nt * 4 + tig;
        const float a0 = pv[nt][0] * sigmH(qv[nt][0]) * mVal[0];
        const float b0 = pv[nt][1] * sigmH(qv[nt][1]) * mVal[0];
        const float a1 = pv[nt][2] * sigmH(qv[nt][2]) * mVal[1];
        const float b1 = pv[nt][3] * sigmH(qv[nt][3]) * mVal[1];
        if (live[0]) ovfFlag |= !(fabsf(a0) <= 448.f) || !(fabsf(b0) <= 448.f);
        if (live[1]) ovfFlag |= !(fabsf(a1) <= 448.f) || !(fabsf(b1) <= 448.f);
        Ta[ch * LDT + lr0] = F8(a0); Tb[ch * LDT + lr0] = F8(b0);
        Ta[ch * LDT + lr1] = F8(a1); Tb[ch * LDT + lr1] = F8(b1);
      }
      __syncthreads();
      if (tid < CH * (R / 8)) {
        const size_t row = row0 + (size_t)r8;
        if (row < plane) {
          const size_t at = (size_t)(it * CH + ch0) * plane + row;
          *reinterpret_cast<uint2*>(p.aIn + at) = *reinterpret_cast<const uint2*>(Ta + ch0 * LDT + r8);
          *reinterpret_cast<uint2*>(p.bIn + at) = *reinterpret_cast<const uint2*>(Tb + ch0 * LDT + r8);
        }
      }
    }
  }
  if (__builtin_expect(__any_sync(~0u, ovfFlag) != 0, 0) && lane == 0 && p.ovf) atomicExch(p.ovf, 1u);
#else
  (void)p;
#endif
}

// ============================================================================
// 3. gridInAdaK: 2-CTA/SM NOGATE Q8 (contiguous 128 B/row) + K8 + coalesced Vt8 + bias
// ============================================================================
static __global__ void __launch_bounds__(256, 2)
gridInAdaK(const B16* pair, const float* lnScale, const float* lnOffset,
           const F8* W8, float alpha, uint8_t* q8, uint8_t* k8, uint8_t* vt8,
           int n, int row0, int nRows, bool tr,
           const F8* Wb8, float alphaB, half* bias, int heads, int stride, bool swap,
           float q8s, unsigned* ovf) {
#if AF2_PAIR_ADA_DEV
  constexpr int C = 128, WQ = 128, NC = 64, KS = 4, WARPS = 8, NTH = 256;
  constexpr size_t STAGE = (size_t)NC * C; // 8,192 B
  static_assert(2 * STAGE + (size_t)WARPS * 2048 == SMEM_GRID_IN, "32 KB SMEM");

  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Wst = smem;
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Xw = smem + 2 * STAGE + (size_t)warp * 2048;

  const unsigned per = ((unsigned)n + 15u) >> 4;
  const unsigned totalTiles = per * (unsigned)nRows;
  const unsigned nk = ((unsigned)n + 63u) & ~63u;

  const unsigned tile = blockIdx.x * (unsigned)WARPS + (unsigned)warp;
  const bool live = tile < totalTiles;
  const unsigned gr = live ? (tile / per) : 0u;
  const unsigned G  = (unsigned)row0 + gr;
  const unsigned p0 = live ? ((tile - gr * per) << 4) : 0u;
  const int len = !live ? 0 : ((p0 + 16u <= (unsigned)n) ? 16 : (n - (int)p0));
  const size_t rowBase = (size_t)gr * (size_t)n + p0;

  constexpr int ITER = (NC * (C / 16)) / NTH;
  auto issueW = [&](int j, int st) {
    unsigned char* dst = Wst + (size_t)st * STAGE;
    if (j == 6) {
      for (int t = (int)threadIdx.x; t < 16 * (C / 16); t += NTH) {
        const int nn = t >> 3, c = (t & 7) << 4;
        cp16(dst + swx8(nn, c), Wb8 + (size_t)nn * C + c, true);
      }
    } else {
#pragma unroll
      for (int it = 0; it < ITER; ++it) {
        const int t = it * NTH + (int)threadIdx.x, nn = t >> 3, c = (t & 7) << 4;
        cp16(dst + swx8(nn, c), W8 + ((size_t)j * NC + nn) * C + c, true);
      }
    }
    cpCommit();
  };
  issueW(0, 0);

  ln8Safe16([&](int r) -> const B16* {
      if (r >= len) return nullptr;
      const size_t idx = tr ? ((size_t)(p0 + (unsigned)r) * (size_t)n + G) : ((size_t)G * (size_t)n + p0 + (unsigned)r);
      return pair + idx * C;
    }, lnScale, lnOffset, Xw, lane, ovf);
  __syncwarp();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldA8(xa[ks], Xw, 0, ks, lane);

  for (int j = 0; j < 6; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    issueW(j + 1, st ^ 1);

    const unsigned char* w = Wst + (size_t)st * STAGE;
    float acc[8][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        uint32_t fb[4];
        ldB8(fb, w, n2 * 16, ks, lane);
        mma8f(acc[2 * n2],     xa[ks], fb[0], fb[1]);
        mma8f(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc[nt][0] *= alpha; acc[nt][1] *= alpha; acc[nt][2] *= alpha; acc[nt][3] *= alpha;
    }

    const int cc = (j * NC) & 127;
    const float qs = (j < 2) ? q8s : 0.f;
    bool badJ = false;
    auto e2 = [&](float a, float b) -> uint32_t {
      half2 h = __floats2half2_rn(a, b);
      if (qs != 0.f) {
        const float2 x = __half22float2(h);
        h = __floats2half2_rn(x.x * qs, x.y * qs);
      }
      const float2 fx = __half22float2(h);
      badJ |= !(fabsf(fx.x) <= 448.f) || !(fabsf(fx.y) <= 448.f);
      return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
    };

    if (j >= 4) {
      const bool odd = (g & 1) != 0, aOk = g < len, bOk = (g + 8) < len;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t mp[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const uint32_t x = aOk ? e2(acc[nt + e][0], acc[nt + e][1]) : 0u;
          const uint32_t y = bOk ? e2(acc[nt + e][2], acc[nt + e][3]) : 0u;
          mp[e] = (x & 0xFFu) | ((y & 0xFFu) << 8) | ((x & 0xFF00u) << 8) | ((y & 0xFF00u) << 16);
        }
        const uint32_t give = odd ? ((mp[0] & 0xFFFFu) | (mp[1] << 16))
                                  : ((mp[0] >> 16) | (mp[1] & 0xFFFF0000u));
        const uint32_t got = __shfl_xor_sync(~0u, give, 4);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const uint32_t mine = odd ? (mp[e] >> 16) : (mp[e] & 0xFFFFu);
          const uint32_t his  = e ? (got >> 16) : (got & 0xFFFFu);
          const uint32_t lo = odd ? his : mine, hi = odd ? mine : his;
          const uint32_t wd = (lo & 0xFFu) | ((hi & 0xFFu) << 8) | ((lo & 0xFF00u) << 8) | ((hi & 0xFF00u) << 16);
          *reinterpret_cast<uint32_t*>(Xw + ((nt + e) * 8 + tig * 2 + (int)odd) * 16 + (g >> 1) * 4) = wd;
        }
      }
      __syncwarp();
      if (live) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint8_t* col = vt8 + ((size_t)gr * WQ + cc + i * 32 + lane) * nk;
          *reinterpret_cast<uint4*>(col + p0) = *reinterpret_cast<const uint4*>(Xw + (i * 32 + lane) * 16);
          if (p0 + 16u >= (unsigned)n) {
            for (unsigned q = p0 + 16u; q < nk; q += 16u)
              *reinterpret_cast<uint4*>(col + q) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    } else {
      auto yAt = [](int r, int c) { return r * 64 + (((c >> 4) ^ ((r >> 1) & 3)) << 4) + (c & 15); };
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c = nt * 8 + tig * 2;
        *reinterpret_cast<uint16_t*>(Xw + yAt(g, c))     = (g < len)     ? (uint16_t)e2(acc[nt][0], acc[nt][1]) : 0u;
        *reinterpret_cast<uint16_t*>(Xw + yAt(g + 8, c)) = (g + 8 < len) ? (uint16_t)e2(acc[nt][2], acc[nt][3]) : 0u;
      }
      __syncwarp();
      uint8_t* dst = ((j < 2) ? q8 : k8) + rowBase * WQ + cc;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = i * 8 + g;
        if (r < len)
          *reinterpret_cast<uint4*>(dst + (size_t)r * WQ + tig * 16) = *reinterpret_cast<const uint4*>(Xw + yAt(r, tig * 16));
      }
    }
    if (__builtin_expect(__any_sync(~0u, badJ) != 0, 0) && lane == 0 && ovf) atomicExch(ovf, 1u);
    __syncwarp();
  }

  cpWait<0>();
  __syncthreads();
  {
    const unsigned char* w = Wst;
    float acc[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t fb[4];
      ldB8(fb, w, 0, ks, lane);
      mma8f(acc[0], xa[ks], fb[0], fb[1]);
      if (heads > 8) mma8f(acc[1], xa[ks], fb[2], fb[3]);
    }
    bool badB = false;
    if (swap == tr) {
      half* Bs = reinterpret_cast<half*>(Xw);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if (nt == 1 && heads <= 8) break;
        const int h = nt * 8 + tig * 2;
        const float b0 = LOG2E_F * alphaB * acc[nt][0], b1 = LOG2E_F * alphaB * acc[nt][1];
        const float b2 = LOG2E_F * alphaB * acc[nt][2], b3 = LOG2E_F * alphaB * acc[nt][3];
        if (g < len) {
          if (h < heads)     badB |= !(fabsf(b0) <= 65504.f);
          if (h + 1 < heads) badB |= !(fabsf(b1) <= 65504.f);
        }
        if (g + 8 < len) {
          if (h < heads)     badB |= !(fabsf(b2) <= 65504.f);
          if (h + 1 < heads) badB |= !(fabsf(b3) <= 65504.f);
        }
        Bs[h * 20 + g]           = __float2half(b0);
        Bs[(h + 1) * 20 + g]     = __float2half(b1);
        Bs[h * 20 + g + 8]       = __float2half(b2);
        Bs[(h + 1) * 20 + g + 8] = __float2half(b3);
      }
      __syncwarp();
      const int r = lane & 15;
      if (r < len) {
        const size_t base = (size_t)G * stride + p0 + (unsigned)r, hStep = (size_t)n * stride;
        for (int h = lane >> 4; h < heads; h += 2) bias[h * hStep + base] = Bs[h * 20 + r];
      }
    } else {
      for (int half8 = 0; half8 < 2; ++half8) {
        const int r = g + half8 * 8;
        if (r >= len) continue;
        const unsigned a = tr ? (p0 + (unsigned)r) : G;
        const unsigned b = tr ? G : (p0 + (unsigned)r);
        const size_t ii = swap ? b : a, jj = swap ? a : b;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = nt * 8 + tig * 2 + e;
            if (h < heads) {
              const float bv = LOG2E_F * alphaB * acc[nt][half8 * 2 + e];
              badB |= !(fabsf(bv) <= 65504.f);
              bias[((size_t)h * n + ii) * stride + jj] = __float2half(bv);
            }
          }
      }
    }
    if (__builtin_expect(__any_sync(~0u, badB) != 0, 0) && lane == 0 && ovf) atomicExch(ovf, 1u);
  }
#else
  (void)pair; (void)lnScale; (void)lnOffset; (void)W8; (void)alpha; (void)q8; (void)k8; (void)vt8;
  (void)n; (void)row0; (void)nRows; (void)tr; (void)Wb8; (void)alphaB; (void)bias; (void)heads;
  (void)stride; (void)swap; (void)q8s; (void)ovf;
#endif
}

// ============================================================================
// 4. flash8AdaK: Default --fp8 2-CTA/SM RR=4 Q8 NOGATE exact-FP32-PV attention
// ============================================================================
static __global__ void __launch_bounds__(256, 2)
flash8AdaK(const uint8_t* Q8, const uint8_t* K8, const uint8_t* Vt8,
           const half* bias, int biasStride, half* out,
           int n, int NK, int heads, size_t rows, int sw, unsigned* ovf) {
#if AF2_PAIR_ADA_DEV
  constexpr int MT = 2, RR = 4, BQ = 64, BK = 64, D = 32, W = HEADS * D;
  constexpr int KT = BK * D, VT = D * BK, BSZ = BQ * BK * 2;
  constexpr int STAGE = BSZ + RR * (KT + VT);
  static_assert((size_t)2 * STAGE == SMEM_FLASH, "49,152 B SMEM");
  (void)heads;

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smemBase = su(smem);
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const int rg = warp >> 1, wq = warp & 1, tr = tid & 63;

  const uint32_t perHead = (uint32_t)((rows + RR - 1) / RR);
  uint32_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const uint32_t nq = gridDim.x, L = blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const uint32_t r = L % phb, group = r / ((uint32_t)sw * nq), within = r % ((uint32_t)sw * nq);
    const uint32_t left = perHead - group * (uint32_t)sw, gsz = left < (uint32_t)sw ? left : (uint32_t)sw;
    b = (L / phb) * perHead + group * (uint32_t)sw + within % gsz;
    qt = within / gsz;
  }

  const int h = (int)(b / perHead), q0 = (int)qt * BQ;
  const uint32_t rowIdx = (b % perHead) * (uint32_t)RR + (uint32_t)rg;
  const bool live = (size_t)rowIdx < rows;
  const uint32_t rl = live ? rowIdx : (uint32_t)(rows - 1);

  auto kOff = [](int r, int c) -> uint32_t { return (uint32_t)(r * 32 + ((c ^ ((r >> 2) & 1)) << 4)); };
  auto vOff = [](int r, int c) -> uint32_t { return (uint32_t)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); };
  auto bSwz = [](int r, int c8) -> uint32_t { return (uint32_t)(r * 128 + ((c8 ^ (r & 7)) << 4)); };

  auto issue = [&](int j0, uint32_t sOff, bool isTail) {
    const int bQi0 = tid >> 3, bC8 = tid & 7;
    const uint32_t bDst0 = sOff + bSwz(bQi0, bC8);
    const bool bCok = !isTail || (j0 + bC8 * 8 < n);
    const bool ok0 = ((q0 + bQi0) < n) && bCok;
    const bool ok1 = ((q0 + bQi0 + 32) < n) && bCok;
    const half* bBase = bias + ((size_t)h * (size_t)n + (size_t)(ok0 ? (q0 + bQi0) : 0)) * (size_t)biasStride + bC8 * 8 + j0;
    cp16u(bDst0,        ok0 ? bBase : bias,                                        ok0);
    cp16u(bDst0 + 4096, ok1 ? (bBase + (size_t)32 * (size_t)biasStride) : bias,    ok1);

    const int kR0 = tr >> 1;
    const uint32_t kDst0 = sOff + (uint32_t)(BSZ + rg * (KT + VT)) + kOff(kR0, tr & 1);
    const uint8_t* ks = K8 + (((size_t)rl * (size_t)n + (size_t)(j0 + kR0)) * (size_t)W) + h * D + (tr & 1) * 16;
    const bool kOk0 = !isTail || (j0 + kR0 < n);
    const bool kOk1 = !isTail || (j0 + kR0 + 32 < n);
    cp16u(kDst0,        kOk0 ? ks : K8,            kOk0);
    cp16u(kDst0 + 1024, kOk1 ? (ks + 32 * W) : K8, kOk1);

    const uint32_t vDst0 = sOff + (uint32_t)(BSZ + rg * (KT + VT) + KT) + vOff(tr >> 2, tr & 3);
    const uint8_t* vs = Vt8 + ((((size_t)rl * HEADS + (size_t)h) * (size_t)D + (size_t)(tr >> 2)) * (size_t)NK) + j0 + (tr & 3) * 16;
    cp16u(vDst0,        vs,                           true);
    cp16u(vDst0 + 1024, vs + (size_t)16 * (size_t)NK, true);
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  issue(0, smemBase, tiles == 1);

  uint32_t qa[MT][4];
  {
    const uint8_t* qBase = Q8 + ((size_t)rl * (size_t)n) * (size_t)W + h * D;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + (wq * MT + mt) * 16 + g, i1 = i0 + 8;
      qa[mt][0] = (i0 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i0 * W + 4 * tig) : 0u;
      qa[mt][1] = (i1 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i1 * W + 4 * tig) : 0u;
      qa[mt][2] = (i0 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i0 * W + 16 + 4 * tig) : 0u;
      qa[mt][3] = (i1 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i1 * W + 16 + 4 * tig) : 0u;
    }
  }

  float o[MT][4][4] = {}, lsum[MT][2] = {};
  float mx[MT][2];
  uint32_t scoreCarry = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;

  const int qm = lane >> 3, l7 = lane & 7;
  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    const bool isLast = (tile == tiles - 1);
    cpWait<0>();
    __syncthreads();
    if (!isLast) issue((tile + 1) * BK, smemBase + (uint32_t)((st ^ 1) * STAGE), tile + 2 >= tiles);
    const uint32_t sOff  = smemBase + (uint32_t)(st * STAGE);
    const uint32_t ksOff = sOff + (uint32_t)(BSZ + rg * (KT + VT));
    const uint32_t vsOff = ksOff + (uint32_t)KT;

    // Compute QK + softmax + E4M3 pa[t][mt] one mt at a time so sh[8][2] is ONLY 16 regs (never 32!).
    uint32_t pa[2][MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t sh[8][2];
      const uint32_t bp = sOff + (uint32_t)((wq * MT + mt) * 16 * 128 + tig * 4);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t kb[4];
        const int key = nt * 8 + (qm >> 1) * 8 + l7;
        ldsm4u(kb, ksOff + kOff(key, qm & 1));
        const uint32_t c0 = (uint32_t)((nt ^ g) << 4), c1 = (uint32_t)(((nt + 1) ^ g) << 4);
#if AF2_PAIR_ADA_MMA8H
        sh[nt][0]     = lds32u(bp + (uint32_t)(g * 128) + c0);
        sh[nt][1]     = lds32u(bp + (uint32_t)((g + 8) * 128) + c0);
        sh[nt + 1][0] = lds32u(bp + (uint32_t)(g * 128) + c1);
        sh[nt + 1][1] = lds32u(bp + (uint32_t)((g + 8) * 128) + c1);
        mma8h(sh[nt],     qa[mt], kb[0], kb[1]);
        mma8h(sh[nt + 1], qa[mt], kb[2], kb[3]);
#else
        const float2 fb00 = __half22float2(asH2(lds32u(bp + (uint32_t)(g * 128) + c0)));
        const float2 fb01 = __half22float2(asH2(lds32u(bp + (uint32_t)((g + 8) * 128) + c0)));
        float d0[4] = {fb00.x, fb00.y, fb01.x, fb01.y};
        mma8f(d0, qa[mt], kb[0], kb[1]);
        sh[nt][0] = packH2(d0[0], d0[1]); sh[nt][1] = packH2(d0[2], d0[3]);
        const float2 fb10 = __half22float2(asH2(lds32u(bp + (uint32_t)(g * 128) + c1)));
        const float2 fb11 = __half22float2(asH2(lds32u(bp + (uint32_t)((g + 8) * 128) + c1)));
        float d1[4] = {fb10.x, fb10.y, fb11.x, fb11.y};
        mma8f(d1, qa[mt], kb[2], kb[3]);
        sh[nt + 1][0] = packH2(d1[0], d1[1]); sh[nt + 1][1] = packH2(d1[2], d1[3]);
#endif
      }
      {
        const int i0s = q0 + (wq * MT + mt) * 16 + g, i1s = i0s + 8;
        const uint32_t rowM0 = (live && i0s < n) ? 0x80008000u : 0u;
        const uint32_t rowM1 = (live && i1s < n) ? 0x80008000u : 0u;
        if (__builtin_expect(!isLast, 1)) {
          uint32_t c0 = 0u, c1 = 0u;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            c0 |= half2ExpCarry(sh[nt][0]);
            c1 |= half2ExpCarry(sh[nt][1]);
          }
          scoreCarry |= (c0 & rowM0) | (c1 & rowM1);
        } else {
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int jg = tile * BK + nt * 8 + tig * 2;
            const uint32_t km = ((jg < n) ? 0x00008000u : 0u) | ((jg + 1 < n) ? 0x80000000u : 0u);
            scoreCarry |= (half2ExpCarry(sh[nt][0]) & rowM0 & km)
                        | (half2ExpCarry(sh[nt][1]) & rowM1 & km);
          }
        }
      }
      if (__builtin_expect(isLast, 0)) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int jg = tile * BK + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[nt][0] = 0xFC00FC00u;
            sh[nt][1] = 0xFC00FC00u;
          } else if (jg + 1 >= n) {
            sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }

      uint32_t x0 = sh[0][0], x1 = sh[0][1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = hmax2u(x0, sh[nt][0]); x1 = hmax2u(x1, sh[nt][1]); }
      const __half2 h0 = asH2(x0), h1 = asH2(x1);
      float t0 = fmaxf(__low2float(h0), __high2float(h0));
      float t1 = fmaxf(__low2float(h1), __high2float(h1));
      // Exact 0-ULP rescale skip: whenever every lane has finite t0 <= mx0 && t1 <= mx1,
      // fmaxf(mx, t) == mx and exp2f(mx - mx) == 1.0f; NaN fails `<=` and enters rescale safely.
      const bool needRescale = (tile == 0) || !(t0 <= mx[mt][0]) || !(t1 <= mx[mt][1]);
      if (__any_sync(~0u, needRescale)) {
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0)));
        const float n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
        const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
        mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
        lsum[mt][0] *= c0; lsum[mt][1] *= c1;
      }

      const __half2 mxh0 = __float2half2_rn(mx[mt][0]);
      const __half2 mxh1 = __float2half2_rn(mx[mt][1]);
      const __half2 p8   = __float2half2_rn(8.f);
      auto e = [&](int nt, int hr) {
        const __half2 d = __hadd2(__hsub2(asH2(sh[nt][hr]), hr ? mxh1 : mxh0), p8);
        return e4m3x2(ex2h2(asU32(d)));
      };
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        pa[t][mt][0] = e(4 * t, 0)     | (e(4 * t + 1, 0) << 16);
        pa[t][mt][1] = e(4 * t, 1)     | (e(4 * t + 1, 1) << 16);
        pa[t][mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[t][mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        mma8f_lsum(lsum[mt][0], lsum[mt][1], pa[t][mt], 0x38383838u, 0x38383838u);
      }
      asm volatile("" : "+r"(pa[0][mt][0]), "+r"(pa[0][mt][1]), "+r"(pa[0][mt][2]), "+r"(pa[0][mt][3]),
                        "+r"(pa[1][mt][0]), "+r"(pa[1][mt][1]), "+r"(pa[1][mt][2]), "+r"(pa[1][mt][3]));
    }

#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        uint32_t vb[4];
        const int dim = et * 8 + (qm >> 1) * 8 + l7;
        ldsm4u(vb, vsOff + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma8f(o[mt][et],     pa[t][mt], vb[0], vb[1]);
          mma8f(o[mt][et + 1], pa[t][mt], vb[2], vb[3]);
        }
      }
    }
  }

  __syncthreads();
  if (!live) return;
  uint8_t* Os = smem + (size_t)warp * (16 * 64);
  bool ovfFlag = (scoreCarry != 0u);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float l0 = lsum[mt][0], l1 = lsum[mt][1];
    const int i0 = q0 + (wq * MT + mt) * 16 + g, i1 = i0 + 8;
    const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const uint32_t z0 = packH2(o[mt][et][0] / l0, o[mt][et][1] / l0);
      const uint32_t z1 = packH2(o[mt][et][2] / l1, o[mt][et][3] / l1);
      if (i0 < n) ovfFlag |= half2NonFinite(z0);
      if (i1 < n) ovfFlag |= half2NonFinite(z1);
      *reinterpret_cast<uint32_t*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4)       = z0;
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = z1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u >> 2, c = u & 3, i = q0 + (wq * MT + mt) * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(out + (rl * (size_t)n + (size_t)i) * (size_t)W + h * D + c * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
      }
    }
    __syncwarp();
  }
  if (__builtin_expect(__any_sync(~0u, ovfFlag) != 0, 0) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)Q8; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)ovf;
#endif
}

// ============================================================================
// 5. gridOutGAdaK: Persistent 85 KB SMEM Resident-Wout + E4M3-Gate GridOut
// ============================================================================
static __global__ void __launch_bounds__(256, 1)
gridOutGAdaK(const half* gathered, const half* Wout, const F8* Wg8, float alphaG,
             const float* lnScale, const float* lnOffset, const float* qb, const float* ob,
             B16* pair, int n, size_t q0, size_t rows, bool tr, unsigned* ovf) {
#if AF2_PAIR_ADA_DEV
  constexpr int C = 128, WARPS = 8, NTH = 256, LDX = 136, KS8 = 4, NT = 16;
  static_assert(32768u + 16384u + 1024u + (size_t)WARPS * 16 * LDX * 2 <= SMEM_GRID_OUT, "85 KB SMEM");

  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws           = reinterpret_cast<half*>(smem);            // 32,768 B (Wout FP16)
  unsigned char* Wgs = smem + 32768;                             // 16,384 B (Wg8 E4M3)
  float* sSc         = reinterpret_cast<float*>(Wgs + 16384);    // 512 B
  float* sOf         = sSc + 128;                                // 512 B
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  half* Xw = reinterpret_cast<half*>(sOf + 128) + warp * 16 * LDX;

  for (int t = (int)threadIdx.x; t < C * (C / 8); t += NTH) {
    const int k = t >> 4, c = t & 15, sw = (c ^ (k & 7)) << 3;
    cp16(Ws + k * C + sw, Wout + (size_t)k * C + c * 8, true);
  }
  for (int t = (int)threadIdx.x; t < C * (C / 16); t += NTH) {
    const int nn = t >> 3, c = (t & 7) << 4;
    cp16(Wgs + swx8(nn, c), Wg8 + (size_t)nn * C + c, true);
  }
  if ((int)threadIdx.x < 128) {
    sSc[threadIdx.x] = lnScale[threadIdx.x];
    sOf[threadIdx.x] = lnOffset[threadIdx.x];
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), ch = lane >> 4, sx = lane & 7;
  auto wAt = [&](int ks, int et) { return Ws + (ks * 16 + kl) * C + (((et + ch) ^ sx) << 3); };
  const int rl0 = lane >> 4, cl0 = (lane & 15) * 4;
  const size_t tiles = (rows + 15) / 16;

  bool ovfFlag = false;
  auto gt = [&](uint32_t v, float g0, float g1) -> uint32_t {
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&v));
    const float2 f = __half22float2(__floats2half2_rn(g0, g1));
    ovfFlag |= !isfinite(g0) || !isfinite(g1);
    return packH2(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y)));
  };

  for (size_t tile = (size_t)blockIdx.x * WARPS + (size_t)warp; tile < tiles; tile += (size_t)gridDim.x * WARPS) {
    const size_t row0 = tile * 16;
    unsigned pe[8]; uint2 pv[2][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const size_t q = row0 + (size_t)(i * 2 + rl0);
      if (q < rows) {
        const unsigned Q = (unsigned)(q0 + q), a = Q / (unsigned)n;
        pe[i] = tr ? (Q - a * (unsigned)n) * (unsigned)n + a : Q;
        pv[0][i] = *reinterpret_cast<const uint2*>(pair + (size_t)pe[i] * C + cl0);
        pv[1][i] = *reinterpret_cast<const uint2*>(pair + (size_t)pe[i] * C + 64 + cl0);
      } else pe[i] = ~0u;
    }

    unsigned char* X8 = reinterpret_cast<unsigned char*>(Xw);
    ln8Safe16([&](int r) -> const B16* {
        const size_t q = row0 + (size_t)r;
        if (q >= rows) return nullptr;
        const unsigned Q = (unsigned)(q0 + q), a = Q / (unsigned)n;
        const size_t idx = tr ? ((size_t)(Q - a * (unsigned)n) * (size_t)n + a) : (size_t)Q;
        return pair + idx * C;
      }, sSc, sOf, X8, lane, ovf);
    __syncwarp();

    uint32_t la[KS8][4];
#pragma unroll
    for (int ks = 0; ks < KS8; ++ks) ldA8(la[ks], X8, 0, ks, lane);
    __syncwarp();

#pragma unroll
    for (int it = 0; it < 16 * (C / 8) / 32; ++it) {
      const int u = it * 32 + lane, r = u >> 4, c = (u & 15) * 8;
      const size_t q = row0 + (size_t)r;
      cp16(Xw + r * LDX + c, gathered + (q < rows ? q : 0) * C + c, q < rows);
    }
    cpCommit();

    float acc[NT][4] = {};
#pragma unroll
    for (int gh = 0; gh < 2; ++gh) {
      float gacc[8][4] = {};
#pragma unroll
      for (int ks = 0; ks < KS8; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {
          uint32_t fb[4];
          ldB8(fb, Wgs, gh * 64 + n2 * 16, ks, lane);
          mma8f(gacc[2 * n2],     la[ks], fb[0], fb[1]);
          mma8f(gacc[2 * n2 + 1], la[ks], fb[2], fb[3]);
        }
      }
      if (gh == 0) { cpWait<0>(); __syncwarp(); }
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const int ks = gh * 4 + k4;
        uint32_t x[4], ga[4];
        ldsm4(x, Xw + (lane & 15) * LDX + ks * 16 + (lane >> 4) * 8);
        const int c0 = ks * 16 + tig * 2;
        const float2 b0 = qb ? __ldg(reinterpret_cast<const float2*>(qb + c0))     : make_float2(0.f, 0.f);
        const float2 b1 = qb ? __ldg(reinterpret_cast<const float2*>(qb + c0 + 8)) : make_float2(0.f, 0.f);
        ga[0] = gt(x[0], gacc[2 * k4][0]     * alphaG + b0.x, gacc[2 * k4][1]     * alphaG + b0.y);
        ga[1] = gt(x[1], gacc[2 * k4][2]     * alphaG + b0.x, gacc[2 * k4][3]     * alphaG + b0.y);
        ga[2] = gt(x[2], gacc[2 * k4 + 1][0] * alphaG + b1.x, gacc[2 * k4 + 1][1] * alphaG + b1.y);
        ga[3] = gt(x[3], gacc[2 * k4 + 1][2] * alphaG + b1.x, gacc[2 * k4 + 1][3] * alphaG + b1.y);
#pragma unroll
        for (int et = 0; et < NT; et += 2) {
          uint32_t f[4];
          ldsm4t(f, wAt(ks, et));
          mma16816(acc[et],     ga, f[0], f[1]);
          mma16816(acc[et + 1], ga, f[2], f[3]);
        }
      }
    }

    float* Ys = reinterpret_cast<float*>(Xw);
    constexpr int LDY = 68;
    __syncwarp();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int e8 = 0; e8 < 8; ++e8) {
        const int et = hh * 8 + e8, c = e8 * 8 + tig * 2;
        *reinterpret_cast<float2*>(Ys + g * LDY + c)       = make_float2(acc[et][0], acc[et][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[et][2], acc[et][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (pe[i] == ~0u) continue;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + (i * 2 + rl0) * LDY + cl0);
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&pv[hh][i].x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&pv[hh][i].y));
        float4 v = make_float4(lo.x, lo.y, hi.x, hi.y);
        if (ob) {
          const float4 b4 = *reinterpret_cast<const float4*>(ob + hh * 64 + cl0);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
        const uint32_t bLo = packB2(v.x, v.y), bHi = packB2(v.z, v.w);
        ovfFlag |= bf16x2NonFinite(bLo) || bf16x2NonFinite(bHi);
        *reinterpret_cast<uint2*>(pair + (size_t)pe[i] * C + hh * 64 + cl0) = make_uint2(bLo, bHi);
      }
      __syncwarp();
    }
  }
  if (__builtin_expect(__any_sync(~0u, ovfFlag) != 0, 0) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)gathered; (void)Wout; (void)Wg8; (void)alphaG; (void)lnScale; (void)lnOffset;
  (void)qb; (void)ob; (void)pair; (void)n; (void)q0; (void)rows; (void)tr; (void)ovf;
#endif
}

// ============================================================================
// 6. gridOutGTransAdaK: 2-CTA/SM 48 KiB SMEM Fused Ending GridOutG + Pair Transition (I=512)
// ============================================================================
static __global__ void __launch_bounds__(256, 2)
gridOutGTransAdaK(const __grid_constant__ OutTransParams p) {
#if AF2_PAIR_ADA_DEV
  constexpr int C = 128, NTH = 256, BM = 128, NC_OUT = 32, NC_TR = 32, CHUNKS = TRANS_I / NC_TR;
  constexpr size_t WBUF = 16384u;   // [0..16384): double-buffered 2 x 8 KB weights / X8 / Ys
  constexpr size_t OBUF = 32768u;   // [16384..49152): 8 warps x 16 x 128 x 2 B (Os FP16 -> Pmid BF16)
  static_assert(WBUF + OBUF == SMEM_GRID_OUT_TRANS, "49,152 B SMEM for 2 CTAs/SM");

  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned row0 = blockIdx.x * (unsigned)BM + (unsigned)warp * 16u;
  const unsigned rows32 = (unsigned)p.rows;

  auto pairIdx = [&](unsigned q) -> size_t {
    const unsigned Q = (unsigned)p.q0 + q, a = Q / (unsigned)p.n;
    return (size_t)(Q - a * (unsigned)p.n) * (size_t)p.n + (size_t)a;
  };

  bool ovfFlag = false;

  // --- Phase 1a + 1b (scoped so la[4][4] & X8w/Os pointers die cleanly before Phase 1c!) ---
  {
    unsigned char* X8w = smem + (size_t)warp * 2048;
    half* Os = reinterpret_cast<half*>(smem + WBUF) + warp * 16 * C;
    ln8Safe16([&](int r) -> const B16* {
        const unsigned q = row0 + (unsigned)r;
        return (q < rows32) ? (p.pair + pairIdx(q) * C) : nullptr;
      }, p.lnScale, p.lnOffset, X8w, lane, p.ovf);
    __syncwarp();
    uint32_t la[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldA8(la[ks], X8w, 0, ks, lane);
    __syncthreads();

    auto issueWg = [&](int gh, int st) {
      unsigned char* dst = smem + (size_t)st * 8192u;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int u = it * NTH + tid, nn = u >> 3, c = (u & 7) << 4;
        cp16(dst + swx8(nn, c), p.Wg8 + ((size_t)gh * 64 + nn) * C + c, true);
      }
      cpCommit();
    };
    issueWg(0, 0);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int u = it * 32 + lane, r = u >> 4, c8 = (u & 15) * 8;
      const unsigned q = row0 + (unsigned)r;
      cp16(Os + swO16(r, c8), p.gathered + (size_t)(q < rows32 ? q : 0u) * C + c8, q < rows32);
    }
    cpCommit();

#pragma unroll
    for (int gh = 0; gh < 2; ++gh) {
      if (gh == 0) { cpWait<0>(); __syncthreads(); issueWg(1, 1); }
      else         { cpWait<0>(); __syncthreads(); }
      const unsigned char* w = smem + (size_t)gh * 8192u;
      auto gateH2 = [&](uint32_t v, float g0, float g1) -> uint32_t {
        const float2 a = __half22float2(asH2(v));
        const float2 f = __half22float2(__floats2half2_rn(g0, g1));
        ovfFlag |= !isfinite(g0) || !isfinite(g1);
        return packH2(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y)));
      };
      // Process 32 gate cols at a time (gacc[4][4] = 16 regs instead of 32) -> 0 B stack & 0 B spills!
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        float gacc[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
          for (int n2 = 0; n2 < 2; ++n2) {
            uint32_t fb[4];
            ldB8(fb, w, (h4 * 2 + n2) * 16, ks, lane);
            mma8f(gacc[2 * n2],     la[ks], fb[0], fb[1]);
            mma8f(gacc[2 * n2 + 1], la[ks], fb[2], fb[3]);
          }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int c = gh * 64 + (h4 * 4 + nt) * 8 + tig * 2;
          const float2 b2 = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + c)) : make_float2(0.f, 0.f);
          uint32_t* p0 = reinterpret_cast<uint32_t*>(Os + swO16(g, c));
          uint32_t* p1 = reinterpret_cast<uint32_t*>(Os + swO16(g + 8, c));
          *p0 = gateH2(*p0, gacc[nt][0] * p.alphaG + b2.x, gacc[nt][1] * p.alphaG + b2.y);
          *p1 = gateH2(*p1, gacc[nt][2] * p.alphaG + b2.x, gacc[nt][3] * p.alphaG + b2.y);
        }
      }
      __syncwarp();
    }
  }
  __syncthreads();

  // --- Phase 1c: Stream Wout [128, 128] in 4 chunks of 32 cols -> exact FP16 mma16816 acc[16][4] ---
  auto issueWout = [&](int n, int st) {
    half* w = reinterpret_cast<half*>(smem + (size_t)st * 8192u);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int u = it * NTH + tid, k = u >> 2, c = (u & 3) << 3;
      cp16(w + stageSw32(k, c), p.Wout + (size_t)k * C + n * NC_OUT + c, true);
    }
    cpCommit();
  };
  issueWout(0, 0);

  float acc[16][4];
#pragma unroll
  for (int e = 0; e < 16; ++e) acc[e][0] = acc[e][1] = acc[e][2] = acc[e][3] = 0.f;

  {
    const half* Os = reinterpret_cast<const half*>(smem + WBUF) + warp * 16 * C;
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    for (int n = 0; n < 4; ++n) {
      cpWait<0>();
      __syncthreads();
      if (n + 1 < 4) issueWout(n + 1, (n & 1) ^ 1);
      const half* w = reinterpret_cast<const half*>(smem + (size_t)(n & 1) * 8192u);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t oa[4], f[4];
        ldsm4(oa, Os + swO16(lane & 15, ks * 16 + (lane >> 4) * 8));
        ldsm4t(f, w + stageSw32(ks * 16 + kl, cl));
        mma16816(acc[4 * n + 0], oa, f[0], f[1]);
        mma16816(acc[4 * n + 1], oa, f[2], f[3]);
        ldsm4t(f, w + stageSw32(ks * 16 + kl, 16 + cl));
        mma16816(acc[4 * n + 2], oa, f[0], f[1]);
        mma16816(acc[4 * n + 3], oa, f[2], f[3]);
      }
    }
  }
  __syncthreads();

  // --- Phase 1d: Stage acc + ob + pair_old -> Pmid [16384..49152) ---
  {
    float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * 32;
    B16* Pmid = reinterpret_cast<B16*>(smem + WBUF) + warp * 16 * C;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int colBase = q * 32;
      const float4 ob4 = p.ob ? __ldg(reinterpret_cast<const float4*>(p.ob + colBase + (lane & 7) * 4))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + tig * 2) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[q * 4 + e8][0], acc[q * 4 + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[q * 4 + e8][2], acc[q * 4 + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl4 = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const unsigned rq = row0 + (unsigned)rl;
        if (rq < rows32) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          const uint2 cur = *reinterpret_cast<const uint2*>(p.pair + pairIdx(rq) * C + colBase + cl4);
          const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.x));
          const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.y));
          const uint32_t mLo = packB2(lo.x + a4.x + ob4.x, lo.y + a4.y + ob4.y);
          const uint32_t mHi = packB2(hi.x + a4.z + ob4.z, hi.y + a4.w + ob4.w);
          ovfFlag |= bf16x2NonFinite(mLo) || bf16x2NonFinite(mHi);
          *reinterpret_cast<uint2*>(Pmid + rl * C + colBase + cl4) = make_uint2(mLo, mHi);
        } else {
          *reinterpret_cast<uint2*>(Pmid + rl * C + colBase + cl4) = make_uint2(0u, 0u);
        }
      }
      __syncwarp();
    }
  }
  if (__builtin_expect(__any_sync(~0u, ovfFlag) != 0, 0) && lane == 0 && p.ovf) atomicExch(p.ovf, 1u);
  ovfFlag = false;
  __syncthreads();

  // --- Phase 2a: LN_trans(Pmid in SMEM, 0 HBM reads!) -> X8 [0..16384) -> xa[4][4] ---
  uint32_t xa[4][4];
  {
    int lane2 = (int)threadIdx.x & 31;
    asm volatile("" : "+r"(lane2));   // stop CSE hoisting Phase 1a ln8Safe16 offsets across Phase 1c acc[16][4]!
    unsigned char* X8w = smem + (size_t)(threadIdx.x >> 5) * 2048;
    const B16* Pmid = reinterpret_cast<const B16*>(smem + WBUF) + (threadIdx.x >> 5) * 16 * C;
    ln8Safe16([&](int r) -> const B16* {
        return (row0 + (unsigned)r < rows32) ? (Pmid + r * C) : nullptr;
      }, p.trLnScale, p.trLnOffset, X8w, lane2, p.ovf);
    __syncwarp();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldA8(xa[ks], X8w, 0, ks, lane2);
  }
  __syncthreads();

  // --- Phase 2b: Pair Transition (W1 + ReLU + packPA + W2, 16 chunks of 32 cols, I=512) ---
  int tid2 = (int)threadIdx.x;
  asm volatile("" : "+r"(tid2));   // break CSE of tid*16 across Phase 1c/2a from issueWg -> 0 B spills!
  auto issueTr = [&](int j, int st) {
    unsigned char* w1d = smem + (size_t)st * 8192u;
    unsigned char* w2d = w1d + 4096u;
    const int n1 = tid2 >> 3, c1 = (tid2 & 7) << 4;
    cp16(w1d + swx8(n1, c1), p.W1t + (size_t)(j * NC_TR + n1) * C + c1, true);
    const int n2 = tid2 >> 1, c2 = (tid2 & 1) << 4;
    cp16(w2d + n2 * 32 + ((c2 ^ (((n2 >> 2) & 1) << 4))), p.W2t + (size_t)n2 * TRANS_I + j * NC_TR + c2, true);
    cpCommit();
  };
  issueTr(0, 0);

#pragma unroll
  for (int e = 0; e < 16; ++e) acc[e][0] = acc[e][1] = acc[e][2] = acc[e][3] = 0.f;

  for (int j = 0; j < CHUNKS; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < CHUNKS) issueTr(j + 1, st ^ 1);

    uint32_t pa[4];
    bool badJ = false;
    const uint32_t w1Base = su(smem) + (uint32_t)(st * 8192);
    // Split ha into 2 halves of 16 cols (8 regs instead of 16!) with a 0-inst barrier between halves.
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      float ha[2][4] = {};
      const int n0 = pair * 16 + (lane & 7) + ((lane >> 4) << 3);
      const int cBit = ((lane >> 3) & 1) * 16;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t fb[4];
        ldsm4u(fb, w1Base + (uint32_t)swx8(n0, ks * 32 + cBit));
        mma8f(ha[0], xa[ks], fb[0], fb[1]);
        mma8f(ha[1], xa[ks], fb[2], fb[3]);
      }
      uint32_t ql[2], qh[2];
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int nt = pair * 2 + s;
        const float2 bf = __ldg(reinterpret_cast<const float2*>(p.b1 + j * NC_TR + nt * 8 + tig * 2));
        const float u0 = ha[s][0] * p.s1 + bf.x, u1 = ha[s][1] * p.s1 + bf.y;
        const float u2 = ha[s][2] * p.s1 + bf.x, u3 = ha[s][3] * p.s1 + bf.y;
        const float r0 = isnan(u0) ? u0 : fmaxf(u0, 0.f) * MID_SCALE;
        const float r1 = isnan(u1) ? u1 : fmaxf(u1, 0.f) * MID_SCALE;
        const float r2 = isnan(u2) ? u2 : fmaxf(u2, 0.f) * MID_SCALE;
        const float r3 = isnan(u3) ? u3 : fmaxf(u3, 0.f) * MID_SCALE;
        const bool b0 = !(u0 > -INFINITY && fabsf(r0) <= 448.f) || !(u1 > -INFINITY && fabsf(r1) <= 448.f);
        const bool b1 = !(u2 > -INFINITY && fabsf(r2) <= 448.f) || !(u3 > -INFINITY && fabsf(r3) <= 448.f);
        if (b0 && (row0 + (unsigned)g < rows32)) badJ = true;
        if (b1 && (row0 + (unsigned)(g + 8) < rows32)) badJ = true;
        ql[s] = __nv_cvt_float2_to_fp8x2(make_float2(r0, r1), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
        qh[s] = __nv_cvt_float2_to_fp8x2(make_float2(r2, r3), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
      }
      pa[pair * 2 + 0] = packPA(ql[0], ql[1], g, tig);
      pa[pair * 2 + 1] = packPA(qh[0], qh[1], g, tig);
      asm volatile("" : "+r"(pa[pair * 2 + 0]), "+r"(pa[pair * 2 + 1]));
    }
    if (__builtin_expect(__any_sync(~0u, badJ) != 0, 0) && lane == 0 && p.ovf) atomicExch(p.ovf, 1u);

    // Since et is even (0,2,..,14), (et*8 + w1RowOff) >> 2 has identical LSB to (w1RowOff >> 2) for all et!
    const int w1RowOff = (lane & 7) + ((lane >> 4) << 3);
    const int w1ChBit  = (lane >> 3) & 1;
    const uint32_t w2Base = su(smem) + (uint32_t)(st * 8192 + 4096) +
                            (uint32_t)(w1RowOff * 32 + ((w1ChBit ^ ((w1RowOff >> 2) & 1)) << 4));
#pragma unroll
    for (int et = 0; et < 16; et += 2) {
      uint32_t vb[4];
      ldsm4u(vb, w2Base + (uint32_t)(et * 256));
      mma8f(acc[et],     pa, vb[0], vb[1]);
      mma8f(acc[et + 1], pa, vb[2], vb[3]);
    }
  }
  __syncthreads();

  // --- Phase 2c: Add b2 + Pmid (from SMEM!) -> store final pair ONCE to HBM ---
  {
    float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * 32;
    const B16* Pmid = reinterpret_cast<const B16*>(smem + WBUF) + warp * 16 * C;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int colBase = q * 32;
      const float4 b2v = __ldg(reinterpret_cast<const float4*>(p.b2 + colBase + (lane & 7) * 4));
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + tig * 2) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[q * 4 + e8][0] * p.s2, acc[q * 4 + e8][1] * p.s2);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[q * 4 + e8][2] * p.s2, acc[q * 4 + e8][3] * p.s2);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl4 = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const unsigned rq = row0 + (unsigned)rl;
        if (rq < rows32) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          const uint2 cur = *reinterpret_cast<const uint2*>(Pmid + rl * C + colBase + cl4);
          const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.x));
          const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.y));
          const uint32_t fLo = packB2(lo.x + a4.x + b2v.x, lo.y + a4.y + b2v.y);
          const uint32_t fHi = packB2(hi.x + a4.z + b2v.z, hi.y + a4.w + b2v.w);
          ovfFlag |= bf16x2NonFinite(fLo) || bf16x2NonFinite(fHi);
          *reinterpret_cast<uint2*>(p.pair + pairIdx(rq) * C + colBase + cl4) = make_uint2(fLo, fHi);
        }
      }
      __syncwarp();
    }
  }
  if (__builtin_expect(__any_sync(~0u, ovfFlag) != 0, 0) && lane == 0 && p.ovf) atomicExch(p.ovf, 1u);
#else
  (void)p;
#endif
}

// ============================================================================
// Host readiness probe & launchers
// ============================================================================
static thread_local int g_sms = 1;

bool ready() {
  RelaxedCaptureGuard guard;
  int dev = 0, major = 0, minor = 0, maxSmem = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (major != 8 || minor != 9 || (size_t)maxSmem < SMEM_GRID_OUT) return false;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, probeSm89K) != cudaSuccess || attr.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(triOutAdaK,        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_TRIOUT)         != cudaSuccess ||
      cudaFuncSetAttribute(triOutTinAdaK,     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_TRIOUT_TIN)     != cudaSuccess ||
      cudaFuncSetAttribute(gridInAdaK,        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_GRID_IN)        != cudaSuccess ||
      cudaFuncSetAttribute(flash8AdaK,        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_FLASH)          != cudaSuccess ||
      cudaFuncSetAttribute(gridOutGAdaK,      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_GRID_OUT)       != cudaSuccess ||
      cudaFuncSetAttribute(gridOutGTransAdaK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_GRID_OUT_TRANS) != cudaSuccess ||
      // On Ada (sm_89, 100 KiB opt-in SMEM / 128 KiB unified), the default 64 KiB carveout caps 48 KiB
      // kernels (flash8AdaK, gridOutGTransAdaK) to 1 CTA/SM; MaxShared unlocks full 2 CTAs/SM (~1.6x faster!).
      cudaFuncSetAttribute(gridInAdaK,        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess ||
      cudaFuncSetAttribute(flash8AdaK,        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess ||
      cudaFuncSetAttribute(gridOutGAdaK,      cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess ||
      cudaFuncSetAttribute(gridOutGTransAdaK, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (sms > 0) g_sms = sms;
  return true;
}

void launchTriOut(const B16* prod, const float* cnScale, const float* cnOffset,
                  const half* Wout, const F8* t2, B16* pair,
                  int L, int Lp, const float* ob, unsigned* ovf, cudaStream_t stream) {
  const size_t plane = (size_t)Lp * (size_t)Lp;
  if (plane == 0) return;
  const unsigned grid = (unsigned)((plane + 63u) / 64u);
  triOutAdaK<<<grid, 128, SMEM_TRIOUT, stream>>>(prod, cnScale, cnOffset, Wout, t2, pair, L, Lp, ob, ovf);
}

void launchTriOutTin(const TriOutTinParams& p, cudaStream_t stream) {
  const size_t plane = (size_t)p.Lp * (size_t)p.Lp;
  if (plane == 0) return;
  const unsigned grid = (unsigned)((plane + 63u) / 64u);
  triOutTinAdaK<<<grid, 128, SMEM_TRIOUT_TIN, stream>>>(p);
}

void launchGridIn(const B16* pair, const float* lnScale, const float* lnOffset,
                  const F8* W8, float alpha, uint8_t* q8, uint8_t* k8, uint8_t* vt8,
                  int n, int row0, int nRows, bool tr,
                  const F8* Wb8, float alphaB, half* bias, int heads, int stride, bool swap,
                  float q8s, unsigned* ovf, cudaStream_t stream) {
  const unsigned per = ((unsigned)n + 15u) >> 4;
  const unsigned totalTiles = per * (unsigned)nRows;
  if (totalTiles == 0) return;
  const unsigned grid = (totalTiles + 7u) >> 3;
  gridInAdaK<<<grid, 256, SMEM_GRID_IN, stream>>>(
      pair, lnScale, lnOffset, W8, alpha, q8, k8, vt8, n, row0, nRows, tr,
      Wb8, alphaB, bias, heads, stride, swap, q8s, ovf);
}

void launchFlash(const uint8_t* q8, const uint8_t* k8, const uint8_t* vt8,
                 const half* bias, int biasStride, half* out,
                 int n, int NK, int heads, size_t rows, int sw,
                 unsigned* ovf, cudaStream_t stream) {
  if (n <= 0 || rows == 0 || heads <= 0) return;
  const dim3 grid((unsigned)((n + 63) / 64), (unsigned)((rows + 3u) / 4u * (size_t)heads));
  flash8AdaK<<<grid, 256, SMEM_FLASH, stream>>>(q8, k8, vt8, bias, biasStride, out, n, NK, heads, rows, sw, ovf);
}

void launchGridOutG(const half* gathered, const half* Wout, const F8* Wg8, float alphaG,
                    const float* lnScale, const float* lnOffset, const float* qb, const float* ob,
                    B16* pair, int n, size_t q0, size_t rows, bool tr,
                    unsigned* ovf, cudaStream_t stream) {
  if (rows == 0) return;
  const size_t tiles = (rows + 15u) / 16u;
  const size_t blocks = (tiles + 7u) / 8u < (size_t)g_sms ? (tiles + 7u) / 8u : (size_t)g_sms;
  if (blocks == 0) return;
  gridOutGAdaK<<<(unsigned)blocks, 256, SMEM_GRID_OUT, stream>>>(
      gathered, Wout, Wg8, alphaG, lnScale, lnOffset, qb, ob, pair, n, q0, rows, tr, ovf);
}

void launchGridOutGTrans(const OutTransParams& p, cudaStream_t stream) {
  if (p.rows == 0) return;
  const unsigned grid = (unsigned)((p.rows + 127u) / 128u);
  gridOutGTransAdaK<<<grid, 256, SMEM_GRID_OUT_TRANS, stream>>>(p);
}

}  // namespace af2_pair_ada
#endif
