// Wave 9/10 dedicated sm_89 (Ada Lovelace / L40S) kernels:
//   1) 16-bit Persistent L2-Staged 128x128x32 (MT=4, NT=4, 48 KB = 2 blks/SM, st.global.cs, 0 spills):
//        - triInFusedH16L2_384K & lnQkvgBiasH16L2_384K
//   2) 8-bit Persistent L2-Staged 128x128x64 (MT=4, NT=4, 32 KB = 3 blks/SM, st.global.cs, 0 spills):
//        - triInFused8L2_384K & lnQkvgBias8L2_384K
//   3) Small-rows 64x64 Diffusion GEMMs (0 spills, 0.000000 diff, reuses W128 weights):
//        - diffGemmH16_64x64K & diffGemm8_64x64K
#include "sm89_opt.h"
#include <cstdio>
#include <type_traits>

namespace sm89 {

constexpr float W9_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ __half2 w9AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w9AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t w9PackH2(float a, float b) { return w9AsU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float2 w9UnpackBf2(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}
__device__ __forceinline__ uint32_t w9PackBf2(float lo, float hi) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
#else
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
#endif
}
__device__ __forceinline__ float2 w9UnpackH2(uint32_t u) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  float lo, hi;
  asm("{\n\t.reg .b16 h0, h1;\n\tmov.b32 {h0, h1}, %2;\n\tcvt.f32.f16 %0, h0;\n\tcvt.f32.f16 %1, h1;\n\t}"
      : "=f"(lo), "=f"(hi) : "r"(u));
  return make_float2(lo, hi);
#else
  return __half22float2(*reinterpret_cast<const half2*>(&u));
#endif
}
__device__ __forceinline__ float w9SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ void w9Stcs16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
template <class T> __device__ __forceinline__ T* w9ReloadPtr(T* p) { asm("" : "+l"(p)); return p; }
__device__ __forceinline__ float w9ReloadF32(float v) { asm("" : "+f"(v)); return v; }
__device__ __forceinline__ uint32_t w9LdcsU32(const void* src) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t r;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(src));
  return r;
#else
  return *reinterpret_cast<const uint32_t*>(src);
#endif
}
__device__ __forceinline__ uint16_t w9LdcsU16(const void* src) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint16_t r;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(r) : "l"(src));
  return r;
#else
  return *reinterpret_cast<const uint16_t*>(src);
#endif
}
__device__ __forceinline__ uint2 w9Ldcs8(const void* src) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint2 r;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(src));
  return r;
#else
  return *reinterpret_cast<const uint2*>(src);
#endif
}
__device__ __forceinline__ void w9Stcs8(void* dst, const uint2& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(v.x), "r"(v.y) : "memory");
#else
  *reinterpret_cast<uint2*>(dst) = v;
#endif
}
__device__ __forceinline__ void w9StKeep16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ uint64_t w9PolicyEvictFirst() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ull;
#endif
}
__device__ __forceinline__ void w9CpAsync16First(void* dst, const void* src, bool valid, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0), "l"(pol) : "memory");
#else
  (void)pol;
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ uint64_t w9PolicyEvictLast() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ull;
#endif
}
__device__ __forceinline__ void w9CpAsync16KeepLast(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("{\n\t.reg .b64 pol;\n\t"
               "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n\t"
               "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, pol;\n\t}"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ unsigned char w9PackGateU4x2(uint32_t h2u, __half2 scH2) {
  float2 f = __half22float2(__hmul2(w9AsH2(h2u), scH2));
  float t0, t1;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(0.5f * f.x));
  asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(0.5f * f.y));
  int q0 = __float2int_rn(__saturatef(fmaf(0.5f, t0, 0.5f)) * 15.f);
  int q1 = __float2int_rn(__saturatef(fmaf(0.5f, t1, 0.5f)) * 15.f);
  return (unsigned char)(q0 | (q1 << 4));
}
__device__ __forceinline__ void w9LoadGateU4x3(const F8* t2p, int lane, uint16_t (&gq)[3]) {
  const uint32_t* p32 = reinterpret_cast<const uint32_t*>(t2p);
  uint32_t w01 = __ldg(p32 + lane);
  uint32_t w2  = (lane < 16) ? __ldg(p32 + 32 + lane) : 0u;
  const int src0 = lane >> 1;
  const int sh   = (lane & 1) << 4;
  gq[0] = (uint16_t)(__shfl_sync(~0u, w01, src0)      >> sh);
  gq[1] = (uint16_t)(__shfl_sync(~0u, w01, 16 + src0) >> sh);
  gq[2] = (uint16_t)(__shfl_sync(~0u, w2,  src0)      >> sh);
}
__device__ __forceinline__ int w9SwEmit64(int r, int col) {
  return (r << 6) + (col ^ (((r >> 1) & 1) << 5));
}
__device__ __forceinline__ int w9SwEmit32(int r, int col) {
  return (r << 5) + (col ^ (((r >> 2) & 1) << 4));
}
__device__ __forceinline__ void w9PrefetchL2(const void* p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
  (void)p;
#endif
}
template <bool CS = true>
__device__ __forceinline__ void w9Store16(void* dst, const uint4& v) {
  if constexpr (CS) { w9Stcs16(dst, v); }
  else              { *reinterpret_cast<uint4*>(dst) = v; }
}
__device__ __forceinline__ void w9CpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w9CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w9CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w9Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w9Ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w9Mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void w9Mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define W9_SM89 1
__device__ __forceinline__ void w9Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void w9Mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w9F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short w9F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ unsigned short w9ScalePackE4m3x2(uint32_t h2u, __half2 scH2) {
  uint32_t s = w9AsU32(__hmul2(w9AsH2(h2u), scH2));
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(s));
  return d;
}
#else
#define W9_SM89 0
__device__ __forceinline__ void w9Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ void w9Mma8f(float*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w9F4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short w9F2ToE4m3(float, float) { return 0; }
__device__ __forceinline__ unsigned short w9ScalePackE4m3x2(uint32_t, __half2) { return 0; }
#endif

__device__ __forceinline__ int w9Sw32b(int r, int cB) { return (r << 5) + (cB ^ (((r >> 2) & 1) << 4)); }
__device__ __forceinline__ int w9Sw64b(int r, int cB) { return (r << 6) + (cB ^ (((r >> 1) & 3) << 4)); }
__device__ __forceinline__ int w9Sw32h(int r, int c)  { return (r << 5) + (c ^ (((r >> 1) & 3) << 3)); }
__device__ __forceinline__ int w9Sw64h(int r, int c)  { return (r << 6) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w9Sw128h(int r, int c) { return (r << 7) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w9VtPerm64(int lk) {
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}
__device__ __forceinline__ int w9Perm16(int u) { return ((u & 6) << 1) | ((u & 8) >> 2) | (u & 1); }
__device__ __forceinline__ int w9PSw64_8(int c, int r)   { return (c << 6) + (r ^ (((c >> 2) & 7) << 3)); }
__device__ __forceinline__ int w9PSw128_8(int c, int r)  { return (c << 7) + (r ^ (((c >> 2) & 15) << 3)); }
__device__ __forceinline__ int w9PSw64_16(int c, int r)  { return (c << 6) + (r ^ (((c >> 2) & 3) << 4)); }
__device__ __forceinline__ int w9PSw128_16(int c, int r) { return (c << 7) + (r ^ (((c >> 2) & 7) << 4)); }
__device__ __forceinline__ unsigned char w9BiasToE5m2Raw(float x) {
#if W9_SM89
  return (unsigned char)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2);
#else
  (void)x; return 0;
#endif
}

template <class PT> __device__ __forceinline__ void w9LdPair4(const PT* p, float& v0, float& v1, float& v2, float& v3) {
  if constexpr (std::is_same_v<PT, float>) {
    float4 w = *reinterpret_cast<const float4*>(p);
    v0 = w.x; v1 = w.y; v2 = w.z; v3 = w.w;
  } else {
    uint2 w = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&w);
    float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
    v0 = a.x; v1 = a.y; v2 = b.x; v3 = b.y;
  }
}

template <class K> static void w9SmemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) fprintf(stderr, "smemAttr %d (%zu B): %s\n", (int)e, bytes, cudaGetErrorString(e));
    done = true;
  }
}

static int w9NumSMs() {
  static int n = []() {
    int dev = 0, sm = 142;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    return sm > 0 ? sm : 142;
  }();
  return n;
}

size_t l2SlotElems16() { return (size_t)(2 * w9NumSMs()) * 128 * 384; }
size_t l2SlotElems8()  { return (size_t)(3 * w9NumSMs()) * 128 * 384; }

// ============================================================================
// 1) 16-bit Persistent L2-Staged 128x128x32 Triangle Input (MT=4, NT=4, 48 KB = 2 blks/SM, -15.65%!)
// ============================================================================
template <class PT, bool TR>
__global__ void __launch_bounds__(128, 2)
triInFusedH16L2_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                     const float* __restrict__ sc, const float* __restrict__ of,
                     const half* __restrict__ Wp, half* __restrict__ a, half* __restrict__ b, half* __restrict__ t2,
                     half* __restrict__ slotBuf, int n, int np, size_t cs, float abScale) {
  constexpr int C = 384, R = 128, NT = 15;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B = 2 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* mySlot = slotBuf + (size_t)blockIdx.x * R * C;   // 96 KB L2-resident per block!

  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }

  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * 16384); };
  auto Bs = [&](int s) { return reinterpret_cast<half*>(smem + s * 16384 + 8192); };
  const int xr_t = tid >> 2, xc_t = (tid & 3) << 3;
  const int wk_t = tid >> 4, wc_t = (tid & 15) << 3;
  const int l4 = lane >> 4, aBase = w9Sw32h(wm * 64 + (lane & 15), l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
  const size_t pp = (size_t)np * np;
  const size_t totalTiles = (pp + R - 1) / R;

  for (size_t bTile = blockIdx.x; bTile < totalTiles; bTile += gridDim.x) {
    const size_t row0 = bTile * R;
    for (int r = warp; r < R; r += 4) {
      size_t q = row0 + r;
      bool real = false; size_t pr = 0;
      if (q < pp) {
        unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
        if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
      }
      float v[12], s = 0.f, ss = 0.f;
      if (real) {
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
          ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
        }
      } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) v[k] = 0.f;
      }
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        uint2 h4;
        h4.x = w9PackH2((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0],
                        (v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]);
        h4.y = w9PackH2((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2],
                        (v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]);
        *reinterpret_cast<uint2*>(mySlot + (c >> 5) * (R * 32) + r * 32 + (c & 31)) = h4;
      }
    }
    float msk0[4], msk1[4];
    auto maskVal = [&](size_t q) -> float {
      if (q >= pp) return 0.f;
      unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
      if (ii >= (unsigned)n || jj >= (unsigned)n) return 0.f;
      if (!mask) return abScale;
      size_t pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj);
      return mask[pr] * abScale;
    };
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      size_t q0 = row0 + (wm * 4 + mi) * 16 + g;
      msk0[mi] = maskVal(q0);
      msk1[mi] = maskVal(q0 + 8);
    }
    __threadfence_block();
    __syncthreads();

    auto issue = [&](int t, int kc, int st) {
      half* Ad = As(st); half* Bd = Bs(st);
      const half* xTile = mySlot + kc * (R * 32);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w9CpAsync16(Ad + w9Sw32h(xr_t + i * 32, xc_t), xTile + (xr_t + i * 32) * 32 + xc_t, true);
      const half* wTile = Wp + (size_t)(t * 12 + kc) * 4096;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w9CpAsync16(Bd + w9Sw128h(wk_t + i * 8, wc_t), wTile + (wk_t + i * 8) * 128 + wc_t, true);
      w9CpCommit();
    };

    for (int t = 0; t < NT; ++t) {
      if (t > 0) __syncthreads();
      issue(t, 0, 0);
      issue(t, 1, 1);
      uint32_t acc[4][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 12; ++kc) {
        int st = kc % 3;
        w9CpWait<1>(); __syncthreads();
        if (kc + 2 < 12) issue(t, kc + 2, (kc + 2) % 3); else w9CpCommit();
        const half* A = As(st); const half* B = Bs(st);
        uint32_t af0[4][4], af1[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          w9Ldsm4(af0[mi], A + aBase + mi * 512);
          w9Ldsm4(af1[mi], A + (aBase ^ 16) + mi * 512);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn * 4 + nj;
          uint32_t bf0[4], bf1[4];
          w9Ldsm4t(bf0, B + (bBase0 ^ (gnj * 16)));
          w9Ldsm4t(bf1, B + 2048 + (bBase0 ^ (gnj * 16)));
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            w9Mma16816h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma16816h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma16816h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma16816h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
      w9CpWait<0>(); __syncthreads();
      if (t < 12) {
        half* Tw = reinterpret_cast<half*>(smem) + warp * 512;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;
            float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
            float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
            Tw[chl * 16 + g]        = __float2half(p0.x * w9SigmH(q0.x) * msk0[mi]);
            Tw[chl * 16 + g + 8]    = __float2half(p1.x * w9SigmH(q1.x) * msk1[mi]);
            Tw[(16 + chl) * 16 + g] = __float2half(p0.y * w9SigmH(q0.y) * msk0[mi]);
            Tw[(16 + chl) * 16 + g + 8] = __float2half(p1.y * w9SigmH(q1.y) * msk1[mi]);
          }
          __syncwarp();
          size_t q = row0 + (wm * 4 + mi) * 16;
          int chl = lane >> 1, r8 = (lane & 1) << 3;
          if (q + r8 < cs) {
            size_t at = (size_t)(t * 32 + wn * 16 + chl) * cs + q + r8;
            w9Stcs16(a + at, *reinterpret_cast<const uint4*>(Tw + chl * 16 + r8));
            w9Stcs16(b + at, *reinterpret_cast<const uint4*>(Tw + (16 + chl) * 16 + r8));
          }
          __syncwarp();
        }
      } else {
        half* Os = reinterpret_cast<half*>(smem) + warp * 1024;
        const int cBase = (t - 12) * 128 + wn * 64;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = acc[mi][j][0];
            *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = acc[mi][j][1];
          }
          __syncwarp();
#pragma unroll
          for (int it = 0; it < 4; ++it) {
            int idx = it * 32 + lane, lr = idx >> 3, c8 = (idx & 7) << 3;
            size_t q = row0 + (wm * 4 + mi) * 16 + lr;
            if (q < pp) {
              size_t dstRow = q;
              if constexpr (TR) {
                unsigned u = (unsigned)q, iq = u / (unsigned)np;
                dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
              }
              w9Stcs16(t2 + dstRow * C + cBase + c8, *reinterpret_cast<const uint4*>(Os + lr * 64 + c8));
            }
          }
          __syncwarp();
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 2) 16-bit Persistent L2-Staged 128x128x32 Grid Input (Head-Major Q16/K16/V16/G16 + bias, 2 blks/SM!)
// ============================================================================
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 2)
lnQkvgBiasH16L2_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                     const half* __restrict__ Wqkvg, const half* __restrict__ Wbias16,
                     half* __restrict__ Q16, half* __restrict__ K16, half* __restrict__ V16, half* __restrict__ G16,
                     half* __restrict__ bias, half* __restrict__ slotBuf,
                     int n, int heads, int biasStride, size_t r0, size_t rows, float qScaleLog2e) {
  constexpr int C = 384, R = 128;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B = 2 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* mySlot = slotBuf + (size_t)blockIdx.x * R * C;

  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }

  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * 16384); };
  auto Bs = [&](int s) { return reinterpret_cast<half*>(smem + s * 16384 + 8192); };
  const int xr_t = tid >> 2, xc_t = (tid & 3) << 3;
  const int wk_t = tid >> 4, wc_t = (tid & 15) << 3;
  const int l4 = lane >> 4, aBase = w9Sw32h(wm * 64 + (lane & 15), l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
  const __half2 hqScale = __float2half2_rn(qScaleLog2e);
  const size_t nKTiles = (size_t)((n + R - 1) / R);
  const size_t totalTiles = nKTiles * rows;

  for (size_t bTile = blockIdx.x; bTile < totalTiles; bTile += gridDim.x) {
    const size_t rl = bTile / nKTiles;
    const int k0 = (int)(bTile - rl * nKTiles) * R;
    const size_t r = r0 + rl;

    for (int lr = warp; lr < R; lr += 4) {
      int pos = k0 + lr;
      float v[12], s = 0.f, ss = 0.f;
      if (pos < n) {
        size_t pr = TR ? ((size_t)pos * n + r) : (r * (size_t)n + pos);
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
          ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
        }
      } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) v[k] = 0.f;
      }
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        uint2 h4;
        h4.x = w9PackH2((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0],
                        (v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]);
        h4.y = w9PackH2((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2],
                        (v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]);
        *reinterpret_cast<uint2*>(mySlot + (c >> 5) * (R * 32) + lr * 32 + (c & 31)) = h4;
      }
    }
    __threadfence_block();
    __syncthreads();

    auto issue = [&](int t, int kc, int st) {
      half* Ad = As(st); half* Bd = Bs(st);
      const half* xTile = mySlot + kc * (R * 32);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w9CpAsync16(Ad + w9Sw32h(xr_t + i * 32, xc_t), xTile + (xr_t + i * 32) * 32 + xc_t, true);
      const half* wTile = Wqkvg + (size_t)(t * 12 + kc) * 4096;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w9CpAsync16(Bd + w9Sw128h(wk_t + i * 8, wc_t), wTile + (wk_t + i * 8) * 128 + wc_t, true);
      w9CpCommit();
    };

#pragma unroll 1
    for (int t = 0; t < 12; ++t) {
      if (t > 0) __syncthreads();
      issue(t, 0, 0);
      issue(t, 1, 1);
      uint32_t acc[4][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 12; ++kc) {
        int st = kc % 3;
        w9CpWait<1>(); __syncthreads();
        if (kc + 2 < 12) issue(t, kc + 2, (kc + 2) % 3); else w9CpCommit();
        const half* A = As(st); const half* B = Bs(st);
        uint32_t af0[4][4], af1[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          w9Ldsm4(af0[mi], A + aBase + mi * 512);
          w9Ldsm4(af1[mi], A + (aBase ^ 16) + mi * 512);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn * 4 + nj;
          uint32_t bf0[4], bf1[4];
          w9Ldsm4t(bf0, B + (bBase0 ^ (gnj * 16)));
          w9Ldsm4t(bf1, B + 2048 + (bBase0 ^ (gnj * 16)));
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            w9Mma16816h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma16816h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma16816h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma16816h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
      w9CpWait<0>(); __syncthreads();
      const int kind = t / 3, chunk = t - kind * 3;
      half* dst = (kind == 0) ? Q16 : (kind == 1) ? K16 : (kind == 2) ? V16 : G16;
      half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 64;
      const int hBase = chunk * 4 + wn * 2;
      const int c8 = (lane & 3) << 3;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (kind == 0) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = w9AsU32(__hmul2(w9AsH2(acc[mi][j][0]), hqScale));
            *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = w9AsU32(__hmul2(w9AsH2(acc[mi][j][1]), hqScale));
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = acc[mi][j][0];
            *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = acc[mi][j][1];
          }
        }
        __syncwarp();
#pragma unroll
        for (int rHalf = 0; rHalf < 2; ++rHalf) {
          int lr = rHalf * 8 + (lane >> 2);
          int pos = k0 + (wm * 4 + mi) * 16 + lr;
          if (pos < n) {
            w9Stcs16(dst + ((rl * 12 + hBase)     * (size_t)n + pos) * 32 + c8, *reinterpret_cast<const uint4*>(Os + lr * 64 + c8));
            w9Stcs16(dst + ((rl * 12 + hBase + 1) * (size_t)n + pos) * 32 + c8, *reinterpret_cast<const uint4*>(Os + lr * 64 + 32 + c8));
          }
        }
        __syncwarp();
      }
    }

    if constexpr (DO_BIAS) {
      __syncthreads();
      // Stage Wbias16 [384, 16] = 12288 B at smem[0..12288) (16384 B reserved), stream mySlot[kc] into smem[16384..40960) (3 stages!)
      half* Wb = reinterpret_cast<half*>(smem);
#pragma unroll
      for (int u = tid; u < 768; u += 128) {
        int k = u >> 1, c0 = (u & 1) << 3;
        w9CpAsync16(Wb + k * 16 + (c0 ^ ((k & 4) << 1)), Wbias16 + u * 8, true);
      }
      auto issueA = [&](int kc, int st) {
        half* Ad = reinterpret_cast<half*>(smem + 16384 + st * 8192);
        const half* xTile = mySlot + kc * (R * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          w9CpAsync16(Ad + w9Sw32h(xr_t + i * 32, xc_t), xTile + (xr_t + i * 32) * 32 + xc_t, true);
        w9CpCommit();
      };
      w9CpCommit();  // commit Wb
      issueA(0, 0);
      issueA(1, 1);
      uint32_t bacc[4][2] = {};
      const int bCl = l4 << 3;
#pragma unroll
      for (int kc = 0; kc < 12; ++kc) {
        int st = kc % 3;
        w9CpWait<1>(); __syncthreads();
        if (kc + 2 < 12) issueA(kc + 2, (kc + 2) % 3); else w9CpCommit();
        const half* A = reinterpret_cast<const half*>(smem + 16384 + st * 8192);
        int k0b = kc * 32 + kl, k1b = k0b + 16;
        uint32_t bf0[4], bf1[4];
        w9Ldsm4t(bf0, Wb + k0b * 16 + (bCl ^ ((k0b & 4) << 1)));
        w9Ldsm4t(bf1, Wb + k1b * 16 + (bCl ^ ((k1b & 4) << 1)));
        uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
        uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          uint32_t a0[4], a1[4];
          w9Ldsm4(a0, A + aBase + mi * 512);
          w9Ldsm4(a1, A + (aBase ^ 16) + mi * 512);
          w9Mma16816h(bacc[mi], a0, b00, b01);
          w9Mma16816h(bacc[mi], a1, b10, b11);
        }
      }
      w9CpWait<0>(); __syncthreads();
      half* BsOut = reinterpret_cast<half*>(smem);  // [16 heads][128 pos] = 4096 B
      const int h = wn * 8 + tig * 2;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int lr0 = (wm * 4 + mi) * 16 + g, lr1 = lr0 + 8;
        float2 f0 = __half22float2(w9AsH2(bacc[mi][0])), f1 = __half22float2(w9AsH2(bacc[mi][1]));
        BsOut[h * 128 + lr0]       = __float2half(f0.x * W9_LOG2E);
        BsOut[(h + 1) * 128 + lr0] = __float2half(f0.y * W9_LOG2E);
        BsOut[h * 128 + lr1]       = __float2half(f1.x * W9_LOG2E);
        BsOut[(h + 1) * 128 + lr1] = __float2half(f1.y * W9_LOG2E);
      }
      __syncthreads();
      for (int hh = warp; hh < heads; hh += 4) {
        if constexpr (!TR || SWAP_BIAS) {
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int p0 = (it * 32 + lane) * 2;
            if (k0 + p0 + 1 < n) {
              *reinterpret_cast<uint32_t*>(bias + ((size_t)hh * n + r) * biasStride + k0 + p0) =
                *reinterpret_cast<const uint32_t*>(BsOut + hh * 128 + p0);
            } else if (k0 + p0 < n) {
              bias[((size_t)hh * n + r) * biasStride + k0 + p0] = BsOut[hh * 128 + p0];
            }
          }
        } else {
          for (int p = lane; p < 128; p += 32) {
            int pos = k0 + p;
            if (pos < n) bias[((size_t)hh * n + pos) * biasStride + r] = BsOut[hh * 128 + p];
          }
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 3) Small-rows 64x64 Diffusion GEMMs (0 spills, 0.000000 diff, reads existing W128 weights!)
// ============================================================================
template <int K>
__global__ void __launch_bounds__(128, 3)
diffGemmH16_64x64K(const half* __restrict__ X, const half* __restrict__ Wp, half* __restrict__ Y,
                   size_t rows, int N, float alpha) {
  extern __shared__ __align__(16) unsigned char smem[];  // 3 * 8192 = 24576 B -> 3-4 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int tn64 = (int)blockIdx.x, t128 = tn64 >> 1, nHalf = (tn64 & 1) * 64;
  const size_t row0 = (size_t)blockIdx.y * 64;
  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  auto Bs = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192 + 4096); };
  const int xr_t = tid >> 2, xc_t = (tid & 3) << 3, wk_t = tid >> 3, wc_t = (tid & 7) << 3;
  auto issue = [&](int ks, int st) {
    half *Ad = As(st), *Bd = Bs(st);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      size_t gr = row0 + xr_t + i * 32;
      w9CpAsync16(Ad + w9Sw32h(xr_t + i * 32, xc_t), gr < rows ? (X + gr * K + ks * 32 + xc_t) : X, gr < rows);
    }
    const half* wt = Wp + ((size_t)t128 * (K / 32) + ks) * 4096 + nHalf;
#pragma unroll
    for (int i = 0; i < 2; ++i)
      w9CpAsync16(Bd + w9Sw64h(wk_t + i * 16, wc_t), wt + (wk_t + i * 16) * 128 + wc_t, true);
    w9CpCommit();
  };
  issue(0, 0); issue(1, 1);
  uint32_t acc[2][4][2] = {};
  const int l4 = lane >> 4, aBase = w9Sw32h(wm * 32 + (lane & 15), l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = l4 << 3;
#pragma unroll 1
  for (int ks = 0; ks < K / 32; ++ks) {
    int st = ks % 3; w9CpWait<1>(); __syncthreads();
    if (ks + 2 < K / 32) issue(ks + 2, (ks + 2) % 3); else w9CpCommit();
    const half *A = As(st), *B = Bs(st);
    uint32_t af0[2][4], af1[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) { w9Ldsm4(af0[mi], A + aBase + mi * 512); w9Ldsm4(af1[mi], A + (aBase ^ 16) + mi * 512); }
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      int gnj = wn * 2 + nj; uint32_t bf0[4], bf1[4];
      w9Ldsm4t(bf0, B + w9Sw64h(kl,      gnj * 16 + cl));
      w9Ldsm4t(bf1, B + w9Sw64h(16 + kl, gnj * 16 + cl));
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        w9Mma16816h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
        w9Mma16816h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
        w9Mma16816h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
        w9Mma16816h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
      }
    }
  }
  w9CpWait<0>(); __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 32 * 32;
  if (alpha == 1.f) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g) * 32 + j * 8 + tig * 2)     = acc[mi][j][0];
        *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g + 8) * 32 + j * 8 + tig * 2) = acc[mi][j][1];
      }
  } else {
    const __half2 ah = __float2half2_rn(alpha);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g) * 32 + j * 8 + tig * 2)     = w9AsU32(__hmul2(w9AsH2(acc[mi][j][0]), ah));
        *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g + 8) * 32 + j * 8 + tig * 2) = w9AsU32(__hmul2(w9AsH2(acc[mi][j][1]), ah));
      }
  }
  __syncwarp();
  const int cBase = tn64 * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane, r = idx >> 2, c8 = (idx & 3) << 3;
    size_t gr = row0 + wm * 32 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(Y + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 32 + c8);
  }
}

template <int K, bool ADD_F32>
__global__ void __launch_bounds__(128, 3)
singleGemmH16_64x64K(const half* __restrict__ X, const half* __restrict__ Wp, void* __restrict__ Y,
                     size_t rows, int N) {
  extern __shared__ __align__(16) unsigned char smem[];  // 3 * 8192 = 24576 B -> 3-4 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int tn64 = (int)blockIdx.x, t128 = tn64 >> 1, nHalf = (tn64 & 1) * 64;
  const size_t row0 = (size_t)blockIdx.y * 64;
  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  auto Bs = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192 + 4096); };
  const int xr_t = tid >> 2, xc_t = (tid & 3) << 3, wk_t = tid >> 3, wc_t = (tid & 7) << 3;
  auto issue = [&](int ks, int st) {
    half *Ad = As(st), *Bd = Bs(st);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      size_t gr = row0 + xr_t + i * 32;
      w9CpAsync16(Ad + w9Sw32h(xr_t + i * 32, xc_t), gr < rows ? (X + gr * K + ks * 32 + xc_t) : X, gr < rows);
    }
    const half* wt = Wp + ((size_t)t128 * (K / 32) + ks) * 4096 + nHalf;
#pragma unroll
    for (int i = 0; i < 2; ++i)
      w9CpAsync16(Bd + w9Sw64h(wk_t + i * 16, wc_t), wt + (wk_t + i * 16) * 128 + wc_t, true);
    w9CpCommit();
  };
  issue(0, 0); issue(1, 1);
  float acc[2][4][4] = {};
  const int l4 = lane >> 4, aBase = w9Sw32h(wm * 32 + (lane & 15), l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = l4 << 3;
#pragma unroll 1
  for (int ks = 0; ks < K / 32; ++ks) {
    int st = ks % 3; w9CpWait<1>(); __syncthreads();
    if (ks + 2 < K / 32) issue(ks + 2, (ks + 2) % 3); else w9CpCommit();
    const half *A = As(st), *B = Bs(st);
    uint32_t af0[2][4], af1[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) { w9Ldsm4(af0[mi], A + aBase + mi * 512); w9Ldsm4(af1[mi], A + (aBase ^ 16) + mi * 512); }
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      int gnj = wn * 2 + nj; uint32_t bf0[4], bf1[4];
      w9Ldsm4t(bf0, B + w9Sw64h(kl,      gnj * 16 + cl));
      w9Ldsm4t(bf1, B + w9Sw64h(16 + kl, gnj * 16 + cl));
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        w9Mma16816f(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
        w9Mma16816f(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
        w9Mma16816f(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
        w9Mma16816f(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
      }
    }
  }
  w9CpWait<0>(); __syncthreads();
  const int cBase = tn64 * 64 + wn * 32;
  if constexpr (!ADD_F32) {
    half* Os = reinterpret_cast<half*>(smem) + warp * 32 * 32;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g) * 32 + j * 8 + tig * 2)     = w9PackH2(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g + 8) * 32 + j * 8 + tig * 2) = w9PackH2(acc[mi][j][2], acc[mi][j][3]);
      }
    __syncwarp();
    half* Yh = reinterpret_cast<half*>(Y);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane, r = idx >> 2, c8 = (idx & 3) << 3;
      size_t gr = row0 + wm * 32 + r;
      if (gr < rows) *reinterpret_cast<uint4*>(Yh + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 32 + c8);
    }
  } else {
    float* OsF = reinterpret_cast<float*>(smem) + warp * 32 * 36;  // stride 36 floats = 144 B (16B-aligned!), 18432 B <= 24576 B!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<float2*>(OsF + (mi * 16 + g) * 36 + col)     = make_float2(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<float2*>(OsF + (mi * 16 + g + 8) * 36 + col) = make_float2(acc[mi][j][2], acc[mi][j][3]);
      }
    __syncwarp();
    float* Yf = reinterpret_cast<float*>(Y);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane, r = idx >> 3, c4 = (idx & 7) << 2;
      size_t gr = row0 + wm * 32 + r;
      if (gr < rows) {
        float4* dst = reinterpret_cast<float4*>(Yf + gr * N + cBase + c4);
        float4 cur = *dst;
        float4 add = *reinterpret_cast<const float4*>(OsF + r * 36 + c4);
        *dst = make_float4(cur.x + add.x, cur.y + add.y, cur.z + add.z, cur.w + add.w);
      }
    }
  }
}

// ============================================================================
// Wave 21 Pillar 21.5a: 24-Warp/SM 4-Stage 1-Wave 96x64 Diffusion GEMM (rows <= 4200, 384 thr, 2 CTAs/SM, 40 KB!)
// ============================================================================
template <int K>
__global__ void __launch_bounds__(384, 2)
diffGemm8_96x64_384K(const F8* __restrict__ X8, const F8* __restrict__ Wp, half* __restrict__ Y,
                     size_t rows, int N, float alpha) {
#if W9_SM89
  constexpr int STAGE = 96 * 64 + 64 * 64;  // 10240 B; 4 stages = 40960 B <= 49152 B -> 2 CTAs/SM (24 warps/SM)!
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=6 (16 rows/warp), WN=2 (32 cols/warp)
  const int tn64 = (int)blockIdx.x, t128 = tn64 >> 1, nHalfOff = (tn64 & 1) * 4096;
  const size_t row0 = (size_t)blockIdx.y * 96;

  auto As = [&](int s) { return smem + s * STAGE; };
  auto Bs = [&](int s) { return smem + s * STAGE + 6144; };

  const int rA = tid >> 2, cA = (tid & 3) << 4, dA = w9Sw64b(rA, cA);
  const size_t grA = row0 + (size_t)rA;
  const bool okA = grA < rows;
  const unsigned char* sA = reinterpret_cast<const unsigned char*>(X8) + (okA ? grA : (size_t)0) * K + cA;
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wp) + (size_t)t128 * (K / 64) * 8192 + nHalfOff + (tid & 255) * 16;
  const int dB = w9Sw64b((tid & 255) >> 2, (tid & 3) << 4);

  auto issue = [&](int ks, int st) {
    w9CpAsync16(As(st) + dA, sA + ks * 64, okA);
    if (tid < 256) w9CpAsync16(Bs(st) + dB, sB + (size_t)ks * 8192, true);
    w9CpCommit();
  };
  constexpr int NK_T = K / 64;
  issue(0, 0);
  issue(1, 1);
  issue(2, 2);

  uint32_t acc[4][2] = {};
  const int aBase = w9Sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w9Sw64b(wn * 32 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

#pragma unroll 1
  for (int ks = 0; ks < NK_T; ++ks) {
    int st = ks & 3, rem = NK_T - 1 - ks;
    if (rem >= 2)      w9CpWait<2>();
    else if (rem == 1) w9CpWait<1>();
    else               w9CpWait<0>();
    __syncthreads();
    if (ks + 3 < NK_T) issue(ks + 3, (ks + 3) & 3);
    const unsigned char *A = As(st), *B = Bs(st);
    uint32_t af0[4], af1[4];
    w9Ldsm4(af0, A + aBase);
    w9Ldsm4(af1, A + (aBase ^ 32));
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, B + bBase + nj * 1024);
      w9Ldsm4(bf1, B + (bBase ^ 32) + nj * 1024);
      w9Mma8h(acc[2 * nj],     af0, bf0[0], bf0[1]);
      w9Mma8h(acc[2 * nj + 1], af0, bf0[2], bf0[3]);
      w9Mma8h(acc[2 * nj],     af1, bf1[0], bf1[1]);
      w9Mma8h(acc[2 * nj + 1], af1, bf1[2], bf1[3]);
    }
  }
  __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 32;  // 12 * 1024 = 12288 B
  const __half2 ah = __float2half2_rn(alpha);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    *reinterpret_cast<uint32_t*>(Os + g * 32 + j * 8 + tig * 2)       = w9AsU32(__hmul2(w9AsH2(acc[j][0]), ah));
    *reinterpret_cast<uint32_t*>(Os + (g + 8) * 32 + j * 8 + tig * 2) = w9AsU32(__hmul2(w9AsH2(acc[j][1]), ah));
  }
  __syncwarp();
  const int cBase = tn64 * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    int idx = it * 32 + lane, r = idx >> 2, c8 = (idx & 3) << 3;
    size_t gr = row0 + (size_t)(wm * 16 + r);
    if (gr < rows) *reinterpret_cast<uint4*>(Y + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 32 + c8);
  }
#endif
}

template <int K>
__global__ void __launch_bounds__(128, 4)
diffGemm8_64x64K(const F8* __restrict__ X8, const F8* __restrict__ Wp, half* __restrict__ Y,
                 size_t rows, int N, float alpha) {
#if W9_SM89
  extern __shared__ __align__(16) unsigned char smem[];  // 3 * 8192 = 24576 B -> 4 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int tn64 = (int)blockIdx.x, t128 = tn64 >> 1, nHalfOff = (tn64 & 1) * 4096;
  const size_t row0 = (size_t)blockIdx.y * 64;
  auto As = [&](int s) { return smem + s * 8192; };
  auto Bs = [&](int s) { return smem + s * 8192 + 4096; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4, dAB = w9Sw64b(r_t, c_t);
  auto issue = [&](int ks, int st) {
    unsigned char *Ad = As(st), *Bd = Bs(st);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      size_t gr = row0 + r_t + i * 32;
      w9CpAsync16(Ad + dAB + i * 2048, gr < rows ? (X8 + gr * K + ks * 64 + c_t) : X8, gr < rows);
    }
    const unsigned char* wt = reinterpret_cast<const unsigned char*>(Wp) + ((size_t)t128 * (K / 64) + ks) * 8192 + nHalfOff + r_t * 64 + c_t;
#pragma unroll
    for (int i = 0; i < 2; ++i) w9CpAsync16(Bd + dAB + i * 2048, wt + i * 2048, true);
    w9CpCommit();
  };
  issue(0, 0); issue(1, 1);
  uint32_t acc[2][4][2] = {};
  const int aBase = w9Sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w9Sw64b(wn * 32 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
#pragma unroll 1
  for (int ks = 0; ks < K / 64; ++ks) {
    int st = ks % 3; w9CpWait<1>(); __syncthreads();
    if (ks + 2 < K / 64) issue(ks + 2, (ks + 2) % 3); else w9CpCommit();
    const unsigned char *A = As(st), *B = Bs(st);
    uint32_t af0[2][4], af1[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) { w9Ldsm4(af0[mi], A + aBase + mi * 1024); w9Ldsm4(af1[mi], A + (aBase ^ 32) + mi * 1024); }
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, B + bBase + nj * 1024); w9Ldsm4(bf1, B + (bBase ^ 32) + nj * 1024);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        w9Mma8h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
        w9Mma8h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
        w9Mma8h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
        w9Mma8h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
      }
    }
  }
  w9CpWait<0>(); __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 32 * 32;
  const __half2 ah = __float2half2_rn(alpha);
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g) * 32 + j * 8 + tig * 2)     = w9AsU32(__hmul2(w9AsH2(acc[mi][j][0]), ah));
      *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g + 8) * 32 + j * 8 + tig * 2) = w9AsU32(__hmul2(w9AsH2(acc[mi][j][1]), ah));
    }
  __syncwarp();
  const int cBase = tn64 * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane, r = idx >> 2, c8 = (idx & 3) << 3;
    size_t gr = row0 + wm * 32 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(Y + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 32 + c8);
  }
#endif
}

// ============================================================================
// 4) 8-bit Persistent L2-Staged 128x128x64 Triangle Input (3 blks/SM, 32 KB, MT=4, NT=4, -10.7%!)
// ============================================================================
template <class PT, bool TR>
__global__ void __launch_bounds__(128, 3)
triInFused8L2_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                   const float* __restrict__ sc, const float* __restrict__ of,
                   const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                   F8* __restrict__ slotBuf, int n, int np, size_t cs, float alpha) {
#if W9_SM89
  constexpr int C = 384, R = 128, NT = 15;
  extern __shared__ __align__(16) unsigned char smem[];  // 32768 B = 3 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  F8* mySlot = slotBuf + (size_t)blockIdx.x * R * C;     // 48 KB L2-resident per block!

  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }

  auto As = [&](int s) { return smem + s * 16384; };
  auto Bs = [&](int s) { return smem + s * 16384 + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w9Sw64b(r_t, c_t);
  const int aBase = w9Sw64b(wm * 64 + (lane & 15), (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);
  const size_t pp = (size_t)np * np;
  const size_t totalTiles = (pp + R - 1) / R;

  for (size_t bTile = blockIdx.x; bTile < totalTiles; bTile += gridDim.x) {
    const size_t row0 = bTile * R;
    for (int r = warp; r < R; r += 4) {
      size_t q = row0 + r;
      bool real = false; size_t pr = 0;
      if (q < pp) {
        unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
        if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
      }
      float v[12], s = 0.f, ss = 0.f;
      if (real) {
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
          ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
        }
      } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) v[k] = 0.f;
      }
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        *reinterpret_cast<uint32_t*>(mySlot + (c >> 6) * (R * 64) + r * 64 + (c & 63)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
      }
    }
    float msk0[4], msk1[4];
    auto maskVal = [&](size_t q) -> float {
      if (q >= pp) return 0.f;
      unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
      if (ii >= (unsigned)n || jj >= (unsigned)n) return 0.f;
      if (!mask) return 1.f;
      size_t pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj);
      return mask[pr];
    };
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      size_t q0 = row0 + (wm * 4 + mi) * 16 + g;
      msk0[mi] = maskVal(q0);
      msk1[mi] = maskVal(q0 + 8);
    }
    __threadfence_block();
    __syncthreads();

    auto issue = [&](int t, int kc, int st) {
      unsigned char* Ad = As(st); unsigned char* Bd = Bs(st);
      const unsigned char* sA = reinterpret_cast<const unsigned char*>(mySlot) + kc * (R * 64) + r_t * 64 + c_t;
      const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wp) + (size_t)(t * 6 + kc) * 8192 + r_t * 64 + c_t;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w9CpAsync16(Ad + dAB + i * 2048, sA + i * 2048, true);
        w9CpAsync16(Bd + dAB + i * 2048, sB + i * 2048, true);
      }
      w9CpCommit();
    };

    for (int t = 0; t < NT; ++t) {
      if (t > 0) __syncthreads();
      issue(t, 0, 0);
      uint32_t acc[4][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int st = kc & 1;
        w9CpWait<0>(); __syncthreads();
        if (kc + 1 < 6) issue(t, kc + 1, st ^ 1);
        const unsigned char *A = As(st), *B = Bs(st);
        uint32_t af0[4][4], af1[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          w9Ldsm4(af0[mi], A + aBase + mi * 1024);
          w9Ldsm4(af1[mi], A + (aBase ^ 32) + mi * 1024);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, B + bBase + nj * 1024); w9Ldsm4(bf1, B + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma8h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
      __syncthreads();
      if (t < 12) {
        F8* Tw = reinterpret_cast<F8*>(smem) + warp * 512;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;
            float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
            float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
            Tw[chl * 16 + g]        = F8((p0.x * alpha) * w9SigmH(q0.x * alpha) * msk0[mi]);
            Tw[chl * 16 + g + 8]    = F8((p1.x * alpha) * w9SigmH(q1.x * alpha) * msk1[mi]);
            Tw[(16 + chl) * 16 + g] = F8((p0.y * alpha) * w9SigmH(q0.y * alpha) * msk0[mi]);
            Tw[(16 + chl) * 16 + g + 8] = F8((p1.y * alpha) * w9SigmH(q1.y * alpha) * msk1[mi]);
          }
          __syncwarp();
          size_t q = row0 + (wm * 4 + mi) * 16;
          if (q < cs) {
            if (lane < 16) w9Stcs16(a + (size_t)(t * 32 + wn * 16 + lane) * cs + q,        *reinterpret_cast<const uint4*>(Tw + lane * 16));
            else           w9Stcs16(b + (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + q, *reinterpret_cast<const uint4*>(Tw + lane * 16));
          }
          __syncwarp();
        }
      } else {
        F8* Os = reinterpret_cast<F8*>(smem) + warp * 1024;
        const int cBase = (t - 12) * 128 + wn * 64;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            float2 f0 = __half22float2(w9AsH2(acc[mi][j][0])), f1 = __half22float2(w9AsH2(acc[mi][j][1]));
            *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * alpha, f0.y * alpha);
            *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alpha, f1.y * alpha);
          }
          __syncwarp();
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
            size_t q = row0 + (wm * 4 + mi) * 16 + lr;
            if (q < pp) {
              size_t dstRow = q;
              if constexpr (TR) {
                unsigned u = (unsigned)q, iq = u / (unsigned)np;
                dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
              }
              w9Stcs16(t2 + dstRow * C + cBase + c16, *reinterpret_cast<const uint4*>(Os + lr * 64 + c16));
            }
          }
          __syncwarp();
        }
      }
    }
    __syncthreads();
  }
#endif
}

// ============================================================================
// 5) 8-bit Persistent L2-Staged 128x128x64 Grid Input (Head-Major Q8/K8/Vt8/G8 + bias, 3 blks/SM!)
// ============================================================================
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 3)
lnQkvgBias8L2_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                   const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                   F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                   half* __restrict__ bias, F8* __restrict__ slotBuf,
                   int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                   float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, W = 384, R = 128;
  extern __shared__ __align__(16) unsigned char smem[];  // 32768 B = 3 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  F8* mySlot = slotBuf + (size_t)blockIdx.x * R * C;

  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }

  auto As = [&](int s) { return smem + s * 16384; };
  auto Bs = [&](int s) { return smem + s * 16384 + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w9Sw64b(r_t, c_t);
  const int aBase = w9Sw64b(wm * 64 + (lane & 15), (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);
  const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  const size_t nKTiles = (size_t)((n + R - 1) / R);
  const size_t totalTiles = nKTiles * rows;

  for (size_t bTile = blockIdx.x; bTile < totalTiles; bTile += gridDim.x) {
    const size_t rl = bTile / nKTiles;
    const int k0 = (int)(bTile - rl * nKTiles) * R;
    const size_t r = r0 + rl;

    for (int lr = warp; lr < R; lr += 4) {
      int pos = k0 + lr;
      float v[12], s = 0.f, ss = 0.f;
      if (pos < n) {
        size_t pr = TR ? ((size_t)pos * n + r) : (r * (size_t)n + pos);
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
          ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
        }
      } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) v[k] = 0.f;
      }
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        *reinterpret_cast<uint32_t*>(mySlot + (c >> 6) * (R * 64) + lr * 64 + (c & 63)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
      }
    }
    __threadfence_block();
    __syncthreads();

    auto issue = [&](int t, int kc, int st) {
      unsigned char* Ad = As(st); unsigned char* Bd = Bs(st);
      const unsigned char* sA = reinterpret_cast<const unsigned char*>(mySlot) + kc * (R * 64) + r_t * 64 + c_t;
      const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)(t * 6 + kc) * 8192 + r_t * 64 + c_t;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w9CpAsync16(Ad + dAB + i * 2048, sA + i * 2048, true);
        w9CpAsync16(Bd + dAB + i * 2048, sB + i * 2048, true);
      }
      w9CpCommit();
    };

#pragma unroll 1
    for (int t = 0; t < 12; ++t) {
      if (t > 0) __syncthreads();
      issue(t, 0, 0);
      uint32_t acc[4][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int st = kc & 1;
        w9CpWait<0>(); __syncthreads();
        if (kc + 1 < 6) issue(t, kc + 1, st ^ 1);
        const unsigned char *A = As(st), *B = Bs(st);
        uint32_t af0[4][4], af1[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          w9Ldsm4(af0[mi], A + aBase + mi * 1024);
          w9Ldsm4(af1[mi], A + (aBase ^ 32) + mi * 1024);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, B + bBase + nj * 1024); w9Ldsm4(bf1, B + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma8h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
      __syncthreads();
      const int kind = t / 3, chunk = t - kind * 3;
      const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
      if (kind == 2) {
        // VtS [128 ch][128 pos] = 16384 B at smem[0..16384), permuted per 64-pos chunk!
        unsigned char* VtS = smem;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          int lr0 = (wm * 4 + mi) * 16 + g, lr1 = lr0 + 8;
          int p0 = (lr0 & 64) + w9VtPerm64(lr0 & 63);
          int p1 = (lr1 & 64) + w9VtPerm64(lr1 & 63);
          bool ok0 = (k0 + lr0 < n), ok1 = (k0 + lr1 < n);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = wn * 64 + j * 8 + tig * 2;
            if (ok0) {
              float2 f0 = __half22float2(w9AsH2(acc[mi][j][0]));
              unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
              VtS[col * 128 + p0]       = (unsigned char)(e0 & 0xFF);
              VtS[(col + 1) * 128 + p0] = (unsigned char)(e0 >> 8);
            } else { VtS[col * 128 + p0] = 0; VtS[(col + 1) * 128 + p0] = 0; }
            if (ok1) {
              float2 f1 = __half22float2(w9AsH2(acc[mi][j][1]));
              unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
              VtS[col * 128 + p1]       = (unsigned char)(e1 & 0xFF);
              VtS[(col + 1) * 128 + p1] = (unsigned char)(e1 >> 8);
            } else { VtS[col * 128 + p1] = 0; VtS[(col + 1) * 128 + p1] = 0; }
          }
        }
        __syncthreads();
        const int cBase = chunk * 128;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
          int idx = it * 128 + tid;
          int ch = idx >> 3, p16 = (idx & 7) << 4;
          if (k0 + p16 < NK)
            w9Stcs16(Vt8 + (rl * W + cBase + ch) * (size_t)NK + k0 + p16,
                     *reinterpret_cast<const uint4*>(VtS + ch * 128 + p16));
        }
      } else {
        F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
        unsigned char* Os = smem + warp * 16 * 64;
        const int hBase = chunk * 4 + wn * 2;
        const int lr = lane >> 1, d16 = (lane & 1) << 4;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            float2 f0 = __half22float2(w9AsH2(acc[mi][j][0])), f1 = __half22float2(w9AsH2(acc[mi][j][1]));
            *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
            *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
          }
          __syncwarp();
          int pos = k0 + (wm * 4 + mi) * 16 + lr;
          if (pos < n) {
            w9Stcs16(dst + ((rl * 12 + hBase)     * (size_t)n + pos) * 32 + d16, *reinterpret_cast<const uint4*>(Os + lr * 64 + d16));
            w9Stcs16(dst + ((rl * 12 + hBase + 1) * (size_t)n + pos) * 32 + d16, *reinterpret_cast<const uint4*>(Os + lr * 64 + 32 + d16));
          }
          __syncwarp();
        }
      }
    }

    if constexpr (DO_BIAS) {
      __syncthreads();
      // Stage Wbias8 (6 KB) at smem[24576..30720), stream mySlot[kc] into smem[0..16384) (2 stages of 8 KB!)
      unsigned char* Wb = smem + 24576;
      const unsigned char* srcB = reinterpret_cast<const unsigned char*>(Wbias8);
#pragma unroll
      for (int u = tid; u < 384; u += 128) {
        int blk = u >> 6, rem = u & 63, ln = rem >> 2, lk = (rem & 3) << 4;
        w9CpAsync16(Wb + blk * 1024 + w9Sw64b(ln, lk), srcB + u * 16, true);
      }
      w9CpCommit();
      auto issueA = [&](int kc, int st) {
        unsigned char* Ad = smem + st * 8192;
        const unsigned char* sA = reinterpret_cast<const unsigned char*>(mySlot) + kc * (R * 64) + r_t * 64 + c_t;
#pragma unroll
        for (int i = 0; i < 4; ++i) w9CpAsync16(Ad + dAB + i * 2048, sA + i * 2048, true);
        w9CpCommit();
      };
      issueA(0, 0);
      float bacc[4][4] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int st = kc & 1;
        w9CpWait<0>(); __syncthreads();
        if (kc + 1 < 6) issueA(kc + 1, st ^ 1);
        const unsigned char* A = smem + st * 8192;
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Wb + kc * 1024 + bBaseBias);
        w9Ldsm4(bf1, Wb + kc * 1024 + (bBaseBias ^ 32));
        uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
        uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          uint32_t a0[4], a1[4];
          w9Ldsm4(a0, A + aBase + mi * 1024);
          w9Ldsm4(a1, A + (aBase ^ 32) + mi * 1024);
          w9Mma8f(bacc[mi], a0, b00, b01);
          w9Mma8f(bacc[mi], a1, b10, b11);
        }
      }
      __syncthreads();
      const float kLog = W9_LOG2E / XN_SCALE;
      half* BsOut = reinterpret_cast<half*>(smem);  // [16 heads][128 pos] = 4096 B
      const int h = wn * 8 + tig * 2;
      float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int lr0 = (wm * 4 + mi) * 16 + g, lr1 = lr0 + 8;
        BsOut[h * 128 + lr0]       = __float2half(bacc[mi][0] * s0);
        BsOut[(h + 1) * 128 + lr0] = __float2half(bacc[mi][1] * s1);
        BsOut[h * 128 + lr1]       = __float2half(bacc[mi][2] * s0);
        BsOut[(h + 1) * 128 + lr1] = __float2half(bacc[mi][3] * s1);
      }
      __syncthreads();
      for (int hh = warp; hh < heads; hh += 4) {
        if constexpr (!TR || SWAP_BIAS) {
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int p0 = (it * 32 + lane) * 2;
            if (k0 + p0 + 1 < n) {
              *reinterpret_cast<uint32_t*>(bias + ((size_t)hh * n + r) * biasStride + k0 + p0) =
                *reinterpret_cast<const uint32_t*>(BsOut + hh * 128 + p0);
            } else if (k0 + p0 < n) {
              bias[((size_t)hh * n + r) * biasStride + k0 + p0] = BsOut[hh * 128 + p0];
            }
          }
        } else {
          for (int p = lane; p < 128; p += 32) {
            int pos = k0 + p;
            if (pos < n) bias[((size_t)hh * n + pos) * biasStride + r] = BsOut[hh * 128 + p];
          }
        }
      }
    }
    __syncthreads();
  }
#endif
}

// ============================================================================
// 6) Wave 17 Pillar 2: 2-CTA/SM (16 warps/SM) Register-A 64x384 8-bit Triangle Input (WM=4, WN=2, 40 KB SMEM, 0 B spills)
//    48 KB L1 cache, 4-stage Ws, warp-private Tw/Os (ZERO epilogue __syncthreads()!)
// ============================================================================
template <class PT, bool TR, bool CS = true>
__global__ void __launch_bounds__(256, 2)
triInFused8Reg_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                    const float* __restrict__ sc, const float* __restrict__ of,
                    const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                    int n, int np, size_t cs, float alpha, const F8* __restrict__ preXn8 = nullptr) {
#if W9_SM89
  constexpr int C = 384, R = 64, WN = 2, NT = 15, TOTAL_S = NT * 6;
  extern __shared__ __align__(16) unsigned char smem[];  // 40960 B (40 KB -> 2 CTAs/SM = 16 warps/SM, 48 KB L1!)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t pp = (size_t)np * np;
  const size_t row0 = (size_t)blockIdx.x * R;

  unsigned char* myXs = smem + wm * (16 * C);  // [0..24576): 4 wm x 16 rows x 384 B
  if (preXn8) {
#pragma unroll
    for (int it = 0; it < 6; ++it) {
      int u = tid + it * 256;
      int r = u / 24, rem = u - r * 24;
      size_t q = row0 + (size_t)r;
      bool real = false; size_t pr = 0;
      if (q < pp) {
        unsigned uq = (unsigned)q, ii = uq / (unsigned)np, jj = uq - ii * (unsigned)np;
        if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
      }
      w9CpAsync16(smem + (r >> 4) * (16 * C) + (rem >> 2) * 1024 + w9Sw64b(r & 15, (rem & 3) << 4),
                  preXn8 + pr * C + (rem << 4), real);
    }
    w9CpCommit();
    w9CpWait<0>();
  } else {
    for (int lr = wn; lr < 16; lr += WN) {
      size_t q = row0 + (size_t)(wm * 16 + lr);
      bool real = false; size_t pr = 0;
      if (q < pp) {
        unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
        if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
      }
      float v[12], s = 0.f, ss = 0.f;
      if (real) {
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
          ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
        }
      } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) v[k] = 0.f;
      }
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
        float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w9Sw64b(lr, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
      }
    }
  }
  __syncthreads();

  uint32_t xa[12][4];
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w9Ldsm4(xa[2 * kc],     myXs + kc * 1024 + aLoc);
    w9Ldsm4(xa[2 * kc + 1], myXs + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  // SMEM reused: Ws [0..32768) (4 stages x 8 KB) + warp-private myEs [32768..40960) (1 KB/warp)
  auto Wst = [&](int s) { return smem + s * 8192; };
  unsigned char* myEs = smem + 32768 + warp * 1024;
  const int wDstOff = w9Sw64b(tid >> 2, (tid & 3) << 4);
  auto issueW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st) + wDstOff;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp) + (size_t)sIdx * 8192 + tid * 16;
    w9CpAsync16(dst, src, true);
    w9CpAsync16(dst + 4096, src + 4096, true);
    w9CpCommit();
  };
  issueW(0, 0);
  issueW(1, 1);
  issueW(2, 2);

  auto maskVal = [&](size_t q) -> float {
    if (q >= pp) return 0.f;
    unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
    if (ii >= (unsigned)n || jj >= (unsigned)n) return 0.f;
    if (!mask) return 1.f;
    size_t pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj);
    return mask[pr];
  };
  const size_t q0m = row0 + (size_t)(wm * 16 + g);
  const float msk0 = maskVal(q0m);
  const float msk1 = maskVal(q0m + 8);

  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  for (int t = 0; t < NT; ++t) {
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3;
      int rem = TOTAL_S - 1 - sIdx;
      if (rem >= 2)      w9CpWait<2>();
      else if (rem == 1) w9CpWait<1>();
      else               w9CpWait<0>();
      __syncthreads();
      if (sIdx + 3 < TOTAL_S) issueW(sIdx + 3, (sIdx + 3) & 3);
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < 12) {
      F8* Tw = reinterpret_cast<F8*>(myEs);  // [32 (16 a + 16 b)][16 r] = 512 B (warp-private, 0 __syncthreads()!)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        float2 p0 = __half22float2(w9AsH2(acc[j][0])),     p1 = __half22float2(w9AsH2(acc[j][1]));
        float2 q0 = __half22float2(w9AsH2(acc[j + 4][0])), q1 = __half22float2(w9AsH2(acc[j + 4][1]));
        Tw[chl * 16 + g]            = F8((p0.x * alpha) * w9SigmH(q0.x * alpha) * msk0);
        Tw[chl * 16 + g + 8]        = F8((p1.x * alpha) * w9SigmH(q1.x * alpha) * msk1);
        Tw[(16 + chl) * 16 + g]     = F8((p0.y * alpha) * w9SigmH(q0.y * alpha) * msk0);
        Tw[(16 + chl) * 16 + g + 8] = F8((p1.y * alpha) * w9SigmH(q1.y * alpha) * msk1);
      }
      __syncwarp();
      size_t q = row0 + (size_t)(wm * 16);
      if (q < cs) {
        if (lane < 16) w9Store16<CS>(a + (size_t)(t * 32 + wn * 16 + lane) * cs + q,        *reinterpret_cast<const uint4*>(Tw + lane * 16));
        else           w9Store16<CS>(b + (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + q, *reinterpret_cast<const uint4*>(Tw + lane * 16));
      }
      __syncwarp();
    } else {
      F8* Os = reinterpret_cast<F8*>(myEs);  // [16 r][64 c] = 1024 B (warp-private, 0 __syncthreads()!)
      const int cBase = (t - 12) * 128 + wn * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w9AsH2(acc[j][0])), f1 = __half22float2(w9AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
        size_t q = row0 + (size_t)(wm * 16 + lr);
        if (q < pp) {
          size_t dstRow = q;
          if constexpr (TR) {
            unsigned u = (unsigned)q, iq = u / (unsigned)np;
            dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
          }
          w9Store16<CS>(t2 + dstRow * C + cBase + c16, *reinterpret_cast<const uint4*>(Os + lr * 64 + c16));
        }
      }
      __syncwarp();
    }
  }
#endif
}

// ============================================================================
// 7) Wave 14 Pillar C: 256-Thread Register-A 128x384 8-bit Grid Input (BIAS8 + NK-padded K8 or half bias!)
//    WM=4, WN=2, R=128, MT=2, __launch_bounds__(256, 1) -> 255 regs/thr (0 spills!), 48 KB SMEM, 4-stage Ws!
// ============================================================================
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS, bool BIAS8, bool CS = true>
__global__ void __launch_bounds__(256, 1)
lnQkvgBias8Reg_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                    const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                    F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                    void* __restrict__ biasOut, int n, int NK, int NP_Q, int heads, int biasStride,
                    size_t r0, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, W = 384, R = 128, WN = 2, NTH = 256;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B (48 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int k0 = (int)blockIdx.x * R;
  const size_t rl = (size_t)blockIdx.y;
  const size_t r = r0 + rl;

  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }
  unsigned char* myXs = smem + wm * (32 * C);
  for (int lr = wn; lr < 32; lr += WN) {
    int pos = k0 + wm * 32 + lr;
    float v[12], s = 0.f, ss = 0.f;
    if (pos < n) {
      size_t pr = TR ? ((size_t)pos * n + r) : (r * (size_t)n + pos);
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
        ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
      }
    } else {
#pragma unroll
      for (int k = 0; k < 12; ++k) v[k] = 0.f;
    }
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      int kc = c >> 6, ck = c & 63;
      *reinterpret_cast<uint32_t*>(myXs + kc * 2048 + w9Sw64b(lr, ck)) = w9F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
    }
  }
  __syncthreads();

  uint32_t xa[2][12][4];
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      w9Ldsm4(xa[mi][2 * kc],     myXs + kc * 2048 + mi * 1024 + aLoc);
      w9Ldsm4(xa[mi][2 * kc + 1], myXs + kc * 2048 + mi * 1024 + (aLoc ^ 32));
    }
  }
  __syncthreads();

  // SMEM reused: Ws [0..32768) (4 stages x 8 KB) + Es [32768..49152) (16 KB)
  auto Wst = [&](int s) { return smem + s * 8192; };
  unsigned char* Es = smem + 32768;
  unsigned char* myEs = Es + warp * 2048;
  const int wDstOff = w9Sw64b(tid >> 2, (tid & 3) << 4);
  auto issueW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st) + wDstOff;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)sIdx * 8192 + tid * 16;
    w9CpAsync16(dst, src, true);
    w9CpAsync16(dst + 4096, src + 4096, true);
    w9CpCommit();
  };
  issueW(0, 0);
  issueW(1, 1);
  issueW(2, 2);

  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[2][8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3;
      w9CpWait<2>();
      __syncthreads();
      if (sIdx + 3 < 72) {
        issueW(sIdx + 3, (sIdx + 3) & 3);
      } else if constexpr (DO_BIAS) {
        if (sIdx + 3 == 72) {
          unsigned char* dst = Wst(0);  // 72 & 3 == 0 (slot 0 finished at sIdx=68!)
          const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
#pragma unroll
          for (int u = tid; u < 384; u += NTH) {
            int blk = u >> 6, rem = u & 63, ln = rem >> 2, lk = (rem & 3) << 4;
            w9CpAsync16(dst + blk * 1024 + w9Sw64b(ln, lk), src + u * 16, true);
          }
          w9CpCommit();
        } else w9CpCommit();
      } else w9CpCommit();
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc],     bf0[0], bf0[1]);
          w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc],     bf0[2], bf0[3]);
          w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc + 1], bf1[0], bf1[1]);
          w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf1[2], bf1[3]);
        }
      }
    }
    const int kind = t / 3, chunk = t - kind * 3;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* VtS = Es;  // 128 ch x 128 pos = 16 KB!
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int lr0 = (wm * 2 + mi) * 16 + g, lr1 = lr0 + 8;
        int p0 = (lr0 & 64) + w9VtPerm64(lr0 & 63);
        int p1 = (lr1 & 64) + w9VtPerm64(lr1 & 63);
        bool ok0 = (k0 + lr0 < n), ok1 = (k0 + lr1 < n);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = wn * 64 + j * 8 + tig * 2;
          if (ok0) {
            float2 f0 = __half22float2(w9AsH2(acc[mi][j][0]));
            unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
            VtS[col * 128 + p0]       = (unsigned char)(e0 & 0xFF);
            VtS[(col + 1) * 128 + p0] = (unsigned char)(e0 >> 8);
          } else { VtS[col * 128 + p0] = 0; VtS[(col + 1) * 128 + p0] = 0; }
          if (ok1) {
            float2 f1 = __half22float2(w9AsH2(acc[mi][j][1]));
            unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
            VtS[col * 128 + p1]       = (unsigned char)(e1 & 0xFF);
            VtS[(col + 1) * 128 + p1] = (unsigned char)(e1 >> 8);
          } else { VtS[col * 128 + p1] = 0; VtS[(col + 1) * 128 + p1] = 0; }
        }
      }
      __syncthreads();
      const int cBase = chunk * 128;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * NTH + tid;
        int ch = idx >> 3, p16 = (idx & 7) << 4;
        if (k0 + p16 < NK)
          w9Store16<CS>(Vt8 + (rl * W + cBase + ch) * (size_t)NK + k0 + p16,
                        *reinterpret_cast<const uint4*>(VtS + ch * 128 + p16));
      }
      __syncthreads();
    } else {
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      const int seqStride = (BIAS8 && kind == 1) ? NK : n;
      unsigned char* Os = myEs;
      const int hBase = chunk * 4 + wn * 2;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          float2 f0 = __half22float2(w9AsH2(acc[mi][j][0])), f1 = __half22float2(w9AsH2(acc[mi][j][1]));
          *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
          *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
        }
        __syncwarp();
        int pos = k0 + (wm * 2 + mi) * 16 + lr;
        if (pos < n) {
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(Os + lr * 64 + d16));
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(Os + lr * 64 + 32 + d16));
        } else if constexpr (BIAS8) {
          if (kind == 1 && pos < NK) {
            uint4 z = make_uint4(0, 0, 0, 0);
            w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + pos) * 32 + d16, z);
            w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + pos) * 32 + d16, z);
          }
        }
        __syncwarp();
      }
    }
  }
  if constexpr (DO_BIAS) {
    w9CpWait<0>();
    __syncthreads();
    const unsigned char* Wb = Wst(0);
    const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
    float bacc[2][4] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, Wb + kc * 1024 + bBaseBias);
      w9Ldsm4(bf1, Wb + kc * 1024 + (bBaseBias ^ 32));
      uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
      uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        w9Mma8f(bacc[mi], xa[mi][2 * kc],     b00, b01);
        w9Mma8f(bacc[mi], xa[mi][2 * kc + 1], b10, b11);
      }
    }
    const float kLog = W9_LOG2E / XN_SCALE;
    const int h = wn * 8 + tig * 2;
    float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
    if constexpr (BIAS8) {
      unsigned char* BsOut8 = Es;  // [16 heads][128 pos] = 2048 B
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int lr0 = (wm * 2 + mi) * 16 + g, lr1 = lr0 + 8;
        int d0 = (lr0 & ~15) + w9Perm16(lr0 & 15);
        int d1 = (lr1 & ~15) + w9Perm16(lr1 & 15);
        bool ok0 = (k0 + lr0 < n), ok1 = (k0 + lr1 < n);
        BsOut8[h * 128 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[mi][0] * s0) : (unsigned char)0xFBu;
        BsOut8[(h + 1) * 128 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[mi][1] * s1) : (unsigned char)0xFBu;
        BsOut8[h * 128 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[mi][2] * s0) : (unsigned char)0xFBu;
        BsOut8[(h + 1) * 128 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[mi][3] * s1) : (unsigned char)0xFBu;
      }
      __syncthreads();
      F8* b8 = reinterpret_cast<F8*>(biasOut);
      // 12 heads x 8 uint4s (128 bytes) = 96 uint4s total!
      if (tid < heads * 8) {
        int hh = tid >> 3, p16 = (tid & 7) << 4;
        if (k0 + p16 < NK)
          w9Store16<false>(b8 + ((size_t)hh * NP_Q + r) * (size_t)NK + k0 + p16,
                        *reinterpret_cast<const uint4*>(BsOut8 + hh * 128 + p16));
      }
    } else {
      half* BsOut = reinterpret_cast<half*>(Es);  // [16 heads][128 pos] = 4096 B
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int lr0 = (wm * 2 + mi) * 16 + g, lr1 = lr0 + 8;
        BsOut[h * 128 + lr0]       = __float2half(bacc[mi][0] * s0);
        BsOut[(h + 1) * 128 + lr0] = __float2half(bacc[mi][1] * s1);
        BsOut[h * 128 + lr1]       = __float2half(bacc[mi][2] * s0);
        BsOut[(h + 1) * 128 + lr1] = __float2half(bacc[mi][3] * s1);
      }
      __syncthreads();
      half* bias = reinterpret_cast<half*>(biasOut);
      for (int hh = warp; hh < heads; hh += 8) {
        if constexpr (!TR || SWAP_BIAS) {
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int p0 = (it * 32 + lane) * 2;
            if (k0 + p0 + 1 < n) {
              *reinterpret_cast<uint32_t*>(bias + ((size_t)hh * n + r) * biasStride + k0 + p0) =
                *reinterpret_cast<const uint32_t*>(BsOut + hh * 128 + p0);
            } else if (k0 + p0 < n) {
              bias[((size_t)hh * n + r) * biasStride + k0 + p0] = BsOut[hh * 128 + p0];
            }
          }
        } else {
          for (int p = lane; p < 128; p += 32) {
            int pos = k0 + p;
            if (pos < n) bias[((size_t)hh * n + pos) * biasStride + r] = BsOut[hh * 128 + p];
          }
        }
      }
    }
  } else {
    w9CpWait<0>();
  }
#endif
}

// ============================================================================
// 7b) Wave 17 Pillar 3: Cross-Stage Fusion #1 — Swapped-p8_T 64x1 (64 i x 1 j) 2-CTA/SM triOut + incoming triIn!
//     Consumes i-contiguous prodOut = p8_T [384_c, np_j, np_i] -> 64B coalesced reads, 0 transpose on aIn/bIn!
//     __launch_bounds__(256, 2), 48 KB SMEM (16 warps/SM), 0 B spills, warp-private Tw/Os (0 epilogue __syncthreads()!)
// ============================================================================
template <class PT, bool CS = true>
__global__ void __launch_bounds__(256, 2)
triOutInFused8_384K(const F8* __restrict__ prodOut, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                    const F8* __restrict__ WpOut, const F8* __restrict__ t2Out, float* __restrict__ pair,
                    const float* __restrict__ mask, const float* __restrict__ inSc, const float* __restrict__ inOf,
                    const F8* __restrict__ WpIn, F8* __restrict__ aIn, F8* __restrict__ bIn, F8* __restrict__ t2In,
                    int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn) {
#if W9_SM89
  constexpr int C = 384, WN = 2, NTH = 256;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B (48 KB -> 2 CTAs/SM = 16 warps/SM!)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int i0 = (int)blockIdx.x * 64;
  const int jq = (int)blockIdx.y;

  // Phase 1a: Direct cp.async of p8_T [384_c, np_j, np_i] for 64 i x 1 j into Ps [0..24576)
  F8* Ps = reinterpret_cast<F8*>(smem);
  unsigned char* XsOut = smem + 24576;  // [24576..49152)
#pragma unroll
  for (int it = 0; it < 6; ++it) {
    int u = tid + it * NTH;
    int c = u >> 2, dc16 = (u & 3) << 4;
    int iq = i0 + dc16;
    bool ok = (jq < n) && (iq < np);
    w9CpAsync16(Ps + w9PSw64_16(c, dc16),
                prodOut + (size_t)c * cs + (size_t)(ok ? jq : 0) * np + (ok ? iq : 0), ok);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  // Phase 1b: centerNorm(p8_T) -> XsOut [24576..49152) (4 wm x 16 rows x 384 e4m3)
  {
    unsigned char* myXs = XsOut + wm * (16 * C);
    for (int lr = wn; lr < 16; lr += WN) {
      int r = wm * 16 + lr;
      float v[12], s = 0.f;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c0 = (lane + 32 * kk) * 4;
        int rSw = r ^ (((c0 >> 2) & 3) << 4);
        const F8* base = Ps + (c0 << 6) + rSw;
        v[kk * 4 + 0] = float(base[0]);
        v[kk * 4 + 1] = float(base[64]);
        v[kk * 4 + 2] = float(base[128]);
        v[kk * 4 + 3] = float(base[192]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
      }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + epsOut);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
        float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w9Sw64b(lr, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
      }
    }
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  const int wDstOff = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  // Phase 1c + 1d -> 2a scoped so accOut[24][2] dies before Phase 2b xa[12][4]!
  {
    auto issueOutW = [&](int sIdx, int st) {
      unsigned char* dst = Wst(st) + wDstOff;
      const unsigned char* src = reinterpret_cast<const unsigned char*>(WpOut) + (size_t)sIdx * 8192 + tid * 16;
      w9CpAsync16(dst, src, true);
      w9CpAsync16(dst + 4096, src + 4096, true);
      w9CpCommit();
    };
    issueOutW(0, 0);
    issueOutW(1, 1);

    uint32_t accOut[24][2] = {};
    const unsigned char* myXsOut = XsOut + wm * (16 * C);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx % 3;
        if (sIdx < 17) w9CpWait<1>();
        else           w9CpWait<0>();
        __syncthreads();
        if (sIdx + 2 < 18) issueOutW(sIdx + 2, (sIdx + 2) % 3);
        const unsigned char* Bs = Wst(st);
        uint32_t af0[4], af1[4];
        w9Ldsm4(af0, myXsOut + kc * 1024 + aLoc);
        w9Ldsm4(af1, myXsOut + kc * 1024 + (aLoc ^ 32));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af0, bf0[0], bf0[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af0, bf0[2], bf0[3]);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af1, bf1[0], bf1[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af1, bf1[2], bf1[3]);
        }
      }
    }
    __syncthreads();

    // Phase 1d -> 2a: 2 halves (32 rows/half in Os [0..24576)) -> gate t2Out + RMW pair + leftNormInput -> XsIn [24576..49152)
    half* Os = reinterpret_cast<half*>(smem);            // [0..24576): 32 rows x 384 half
    unsigned char* XsIn = smem + 24576;                  // [24576..49152): 64 rows x 384 e4m3
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 1) == halfB) {
        int rBaseH = (wm & 1) * 16;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = accOut[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = accOut[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 32; r += 8) {
        int rFull = halfB * 32 + r;
        int iq = i0 + rFull;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n && jq < n) {
          size_t padRow = (size_t)iq * np + jq;
          size_t prRow  = (size_t)iq * n + jq;
          const F8* t2p = t2Out + padRow * C;
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
              pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
              pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        unsigned char* dstXs = XsIn + (rFull >> 4) * (16 * C);
        int lr = rFull & 15;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(inSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(inOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(dstXs + kc * 1024 + w9Sw64b(lr, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2b: Preload xa[12][4] from XsIn [24576..49152), then run incoming triIn (90 tiles, 4-stage Ws [0..32768))!
  uint32_t xa[12][4];
  const unsigned char* myXsIn = smem + 24576 + wm * (16 * C);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w9Ldsm4(xa[2 * kc],     myXsIn + kc * 1024 + aLoc);
    w9Ldsm4(xa[2 * kc + 1], myXsIn + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto issueInW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st) + wDstOff;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(WpIn) + (size_t)sIdx * 8192 + tid * 16;
    w9CpAsync16(dst, src, true);
    w9CpAsync16(dst + 4096, src + 4096, true);
    w9CpCommit();
  };
  issueInW(0, 0);
  issueInW(1, 1);
  issueInW(2, 2);

  unsigned char* myEs = smem + 32768 + warp * 1024;  // [32768..40960) warp-private (0 epilogue __syncthreads()!)
  auto maskVal = [&](int iq) -> float {
    if (iq >= n || jq >= n) return 0.f;
    return mask ? mask[(size_t)iq * n + jq] : 1.f;
  };
  const int iqBase = i0 + wm * 16;
  const float msk0 = maskVal(iqBase + g);
  const float msk1 = maskVal(iqBase + g + 8);

  for (int t = 0; t < 15; ++t) {
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3;
      int rem = 89 - sIdx;
      if (rem >= 2)      w9CpWait<2>();
      else if (rem == 1) w9CpWait<1>();
      else               w9CpWait<0>();
      __syncthreads();
      if (sIdx + 3 < 90) issueInW(sIdx + 3, (sIdx + 3) & 3);
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < 12) {
      // Zero-transpose i-contiguous store to aIn/bIn [384_c, np_j, np_i] via warp-private Tw (0 __syncthreads()!)
      F8* Tw = reinterpret_cast<F8*>(myEs);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        float2 p0 = __half22float2(w9AsH2(acc[j][0])),     p1 = __half22float2(w9AsH2(acc[j][1]));
        float2 q0 = __half22float2(w9AsH2(acc[j + 4][0])), q1 = __half22float2(w9AsH2(acc[j + 4][1]));
        Tw[chl * 16 + g]            = F8((p0.x * alphaIn) * w9SigmH(q0.x * alphaIn) * msk0);
        Tw[chl * 16 + g + 8]        = F8((p1.x * alphaIn) * w9SigmH(q1.x * alphaIn) * msk1);
        Tw[(16 + chl) * 16 + g]     = F8((p0.y * alphaIn) * w9SigmH(q0.y * alphaIn) * msk0);
        Tw[(16 + chl) * 16 + g + 8] = F8((p1.y * alphaIn) * w9SigmH(q1.y * alphaIn) * msk1);
      }
      __syncwarp();
      if (iqBase < np) {
        if (lane < 16) {
          size_t off = (size_t)(t * 32 + wn * 16 + lane) * cs + (size_t)jq * np + iqBase;
          w9Store16<CS>(aIn + off, *reinterpret_cast<const uint4*>(Tw + lane * 16));
        } else {
          size_t off = (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + (size_t)jq * np + iqBase;
          w9Store16<CS>(bIn + off, *reinterpret_cast<const uint4*>(Tw + lane * 16));
        }
      }
      __syncwarp();
    } else {
      F8* myOs = reinterpret_cast<F8*>(myEs);
      const int cBase = (t - 12) * 128 + wn * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w9AsH2(acc[j][0])), f1 = __half22float2(w9AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9F2ToE4m3(f0.x * alphaIn, f0.y * alphaIn);
        *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alphaIn, f1.y * alphaIn);
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
        int iq = iqBase + lr;
        if (iq < np)
          w9Store16<CS>(t2In + ((size_t)iq * np + jq) * C + cBase + c16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + c16));
      }
      __syncwarp();
    }
  }
#endif
}

// ============================================================================
// 7c) Wave 14 Pillar C Cross-Stage Fusion #2: incoming triOut + gridRow lnQkvgBias8 in 2x64 tile (128 pairs)!
//     Eliminates gridRow's 1.51 GB pair HBM read + LayerNorm; writes Q8, NK-padded K8, Vt8, G8, interleaved E5M2 bias8!
//     __launch_bounds__(512, 1), WM=8 WN=2 (16 warps/SM, MI=1), 96 KB SMEM, direct cp.async Ps, 0 spills!
// ============================================================================
template <class PT, bool CS = true>
__global__ void __launch_bounds__(512, 1)
triOutGridRowIn8_384K(const F8* __restrict__ prodIn, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                      const F8* __restrict__ WpOut, const F8* __restrict__ t2In, float* __restrict__ pair,
                      const float* __restrict__ gSc, const float* __restrict__ gOf,
                      const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                      F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                      F8* __restrict__ bias8, int n, int np, int NK, int NP_Q, int heads, size_t cs,
                      float alphaOut, float epsOut, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, W = 384, WN = 2, NTH = 512;
  extern __shared__ __align__(16) unsigned char smem[];  // 98304 B (96 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=8 (0..7), WN=2 (0..1) -> 16 warps/SM!
  const int k0 = (int)blockIdx.x * 64;
  const int r0 = (int)blockIdx.y * 2;

  // Phase 1a: Direct cp.async of p8 [384, cs] for 2 rows (r0, r0+1) x 64 cols (k0..k0+63) -> 3072 uint4s (6/thr) into Ps [0..49152)
  F8* Ps = reinterpret_cast<F8*>(smem);
  unsigned char* XsOut = smem + 49152;
#pragma unroll
  for (int it = 0; it < 6; ++it) {
    int u = tid + it * NTH;
    int c = u >> 3, dr = (u >> 2) & 1, dc16 = (u & 3) << 4;
    int iq = r0 + dr, jq = k0 + dc16;
    bool ok = (iq < n) && (jq < np);
    int rBase = (dr << 6) + dc16;
    w9CpAsync16(Ps + w9PSw128_16(c, rBase),
                prodIn + (size_t)c * cs + (size_t)(ok ? iq : 0) * np + (ok ? jq : 0), ok);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  // Phase 1b: centerNorm(p8) -> XsOut [49152..98304) (8 wm x 16 rows x 384 e4m3)
  {
    unsigned char* myXs = XsOut + wm * (16 * C);
    for (int lr = wn; lr < 16; lr += WN) {
      int r = wm * 16 + lr;
      float v[12], s = 0.f;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c0 = (lane + 32 * kk) * 4;
        int rSw = r ^ (((c0 >> 2) & 7) << 4);
        const F8* base = Ps + (c0 << 7) + rSw;
        v[kk * 4 + 0] = float(base[0]);
        v[kk * 4 + 1] = float(base[128]);
        v[kk * 4 + 2] = float(base[256]);
        v[kk * 4 + 3] = float(base[384]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
      }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + epsOut);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
        float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w9Sw64b(lr, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
      }
    }
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  const int wDstOff = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);
  unsigned char* XsGrid = smem + 49152;                // [49152..98304): 128 rows x 384 e4m3

  // Phase 1c + 1d -> 2a scoped so accOut[24][2] dies before Phase 2b xa[12][4]!
  {
    auto issueOutW = [&](int sIdx, int st) {
      w9CpAsync16(Wst(st) + wDstOff, reinterpret_cast<const unsigned char*>(WpOut) + (size_t)sIdx * 8192 + tid * 16, true);
      w9CpCommit();
    };
    issueOutW(0, 0);
    issueOutW(1, 1);
    issueOutW(2, 2);

    uint32_t accOut[24][2] = {};
    const unsigned char* myXsOut = XsOut + wm * (16 * C);

#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx & 3;
        w9CpWait<2>();
        __syncthreads();
        if (sIdx + 3 < 18) issueOutW(sIdx + 3, (sIdx + 3) & 3);
        else w9CpCommit();
        const unsigned char* Bs = Wst(st);
        uint32_t af0[4], af1[4];
        w9Ldsm4(af0, myXsOut + kc * 1024 + aLoc);
        w9Ldsm4(af1, myXsOut + kc * 1024 + (aLoc ^ 32));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af0, bf0[0], bf0[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af0, bf0[2], bf0[3]);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af1, bf1[0], bf1[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af1, bf1[2], bf1[3]);
        }
      }
    }
    w9CpWait<0>();
    __syncthreads();

    // Phase 1d -> 2a: Update pair ONCE + compute gridRow actNorm(new_pair) -> XsGrid [49152..98304)!
    half* Os = reinterpret_cast<half*>(smem);            // [0..49152): 64 rows x 384 half
#pragma unroll 1
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 2) == halfB) {
        int rBaseH = (wm & 3) * 16;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = accOut[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = accOut[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 64; r += 16) {
        int rFull = halfB * 64 + r;
        int iq = r0 + halfB, jq = k0 + r;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n && jq < n) {
          size_t padRow = (size_t)iq * np + jq;
          size_t prRow  = (size_t)iq * n + jq;
          const F8* t2p = t2In + padRow * C;
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
              pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0f.x; v[kk * 4 + 1] = r0f.y; v[kk * 4 + 2] = r1f.x; v[kk * 4 + 3] = r1f.y;
              s += r0f.x + r0f.y + r1f.x + r1f.y;
              ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
              pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        unsigned char* dstXs = XsGrid + (rFull >> 4) * (16 * C);
        int lr = rFull & 15;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(dstXs + kc * 1024 + w9Sw64b(lr, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2b: Preload xa[12][4] from XsGrid into registers, then run gridRow lnQkvgBias8 (72 + 1 tiles)!
  uint32_t xa[12][4];
  const unsigned char* myXsG = XsGrid + wm * (16 * C);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w9Ldsm4(xa[2 * kc],     myXsG + kc * 1024 + aLoc);
    w9Ldsm4(xa[2 * kc + 1], myXsG + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto issueGW = [&](int sIdx, int st) {
    w9CpAsync16(Wst(st) + wDstOff, reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)sIdx * 8192 + tid * 16, true);
    w9CpCommit();
  };
  issueGW(0, 0);
  issueGW(1, 1);
  issueGW(2, 2);

  unsigned char* Es = smem + 32768;  // [32768..49152) (16 KB)
  unsigned char* myEs = Es + warp * 1024;
  const int drW = wm >> 2, dcOffW = (wm & 3) * 16;

#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3;
      w9CpWait<2>();
      __syncthreads();
      if (sIdx + 3 < 72) {
        issueGW(sIdx + 3, (sIdx + 3) & 3);
      } else if (sIdx + 3 == 72) {
        unsigned char* dst = Wst(0);
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
        if (tid < 384) {
          int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
          w9CpAsync16(dst + blk * 1024 + w9Sw64b(ln, lk), src + tid * 16, true);
        }
        w9CpCommit();
      } else w9CpCommit();
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    const int kind = t / 3, chunk = t - kind * 3;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* VtS = Es;  // 2 rows x 128 ch x 64 pos = 16 KB!
      int dc0 = dcOffW + g, dc1 = dc0 + 8;
      int p0 = w9VtPerm64(dc0), p1 = w9VtPerm64(dc1);
      bool ok0 = (r0 + drW < n) && (k0 + dc0 < n), ok1 = (r0 + drW < n) && (k0 + dc1 < n);
      unsigned char* rowVt = VtS + drW * 8192;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = wn * 64 + j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w9AsH2(acc[j][0]));
          unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
          rowVt[col * 64 + p0]       = (unsigned char)(e0 & 0xFF);
          rowVt[(col + 1) * 64 + p0] = (unsigned char)(e0 >> 8);
        } else { rowVt[col * 64 + p0] = 0; rowVt[(col + 1) * 64 + p0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w9AsH2(acc[j][1]));
          unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
          rowVt[col * 64 + p1]       = (unsigned char)(e1 & 0xFF);
          rowVt[(col + 1) * 64 + p1] = (unsigned char)(e1 >> 8);
        } else { rowVt[col * 64 + p1] = 0; rowVt[(col + 1) * 64 + p1] = 0; }
      }
      __syncthreads();
      const int cBase = chunk * 128;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * NTH + tid;
        int dr = idx >> 9, rem = idx & 511, ch = rem >> 2, p16 = (rem & 3) << 4;
        if (r0 + dr < n)
          w9Store16<CS>(Vt8 + ((size_t)(r0 + dr) * W + cBase + ch) * (size_t)NK + k0 + p16,
                        *reinterpret_cast<const uint4*>(VtS + dr * 8192 + ch * 64 + p16));
      }
      __syncthreads();
    } else {
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      const int seqStride = (kind == 1) ? NK : n;
      unsigned char* myOs = myEs;
      const int hBase = chunk * 4 + wn * 2;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
      const size_t rl = (size_t)(r0 + drW);
      const bool rowLive = (r0 + drW) < n;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w9AsH2(acc[j][0])), f1 = __half22float2(w9AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
      int pos = k0 + dcOffW + lr;
      if (rowLive) {
        if (pos < n) {
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + d16));
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + 32 + d16));
        } else if (kind == 1) {
          uint4 z = make_uint4(0, 0, 0, 0);
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + pos) * 32 + d16, z);
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + pos) * 32 + d16, z);
        }
      }
      __syncwarp();
    }
  }
  w9CpWait<0>();
  __syncthreads();
  const unsigned char* Wb = Wst(0);
  const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  float bacc[4] = {};
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    uint32_t bf0[4], bf1[4];
    w9Ldsm4(bf0, Wb + kc * 1024 + bBaseBias);
    w9Ldsm4(bf1, Wb + kc * 1024 + (bBaseBias ^ 32));
    uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
    uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
    w9Mma8f(bacc, xa[2 * kc],     b00, b01);
    w9Mma8f(bacc, xa[2 * kc + 1], b10, b11);
  }
  const float kLog = W9_LOG2E / XN_SCALE;
  const int h = wn * 8 + tig * 2;
  float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
  unsigned char* BsOut8 = Es;  // [2 rows][16 heads][64 pos] = 2048 B
  int dc0 = dcOffW + g, dc1 = dc0 + 8;
  int d0 = (dc0 & ~15) + w9Perm16(dc0 & 15);
  int d1 = (dc1 & ~15) + w9Perm16(dc1 & 15);
  bool ok0 = (k0 + dc0 < n), ok1 = (k0 + dc1 < n);
  BsOut8[drW * 1024 + h * 64 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[0] * s0) : (unsigned char)0xFBu;
  BsOut8[drW * 1024 + (h + 1) * 64 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[1] * s1) : (unsigned char)0xFBu;
  BsOut8[drW * 1024 + h * 64 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[2] * s0) : (unsigned char)0xFBu;
  BsOut8[drW * 1024 + (h + 1) * 64 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[3] * s1) : (unsigned char)0xFBu;
  __syncthreads();
  // 2 rows x 12 heads x 4 uint4s = 96 uint4s!
  if (tid < 2 * heads * 4) {
    int dr = tid / (heads * 4), rem = tid - dr * heads * 4;
    int hh = rem >> 2, p16 = (rem & 3) << 4;
    if (r0 + dr < n)
      w9Store16<false>(bias8 + ((size_t)hh * NP_Q + r0 + dr) * (size_t)NK + k0 + p16,
                    *reinterpret_cast<const uint4*>(BsOut8 + dr * 1024 + hh * 64 + p16));
  }
#endif
}

// ============================================================================
// 7d) Wave 16/19: Cross-Stage Fusion #3 — grid.row gridOut + grid.col lnQkvgBias8 in 64x2 (64 i x 2 j) tile!
//     __launch_bounds__(512, 1), WM=8 WN=2 Register-A (16 warps/SM, MI=1, 0 B spills, 96 KB SMEM, E5M2 bias8!)
//     Eliminates grid.col's 1.51 GB transposed pair HBM read + LayerNorm, reuses s89_gridin.* (0 extra VRAM)!
// ============================================================================
template <class PT, bool CS = true>
__global__ void __launch_bounds__(512, 1)
gridOutRowColIn8_384K(const F8* __restrict__ g8Row, const F8* __restrict__ Wo, float* __restrict__ pair,
                      const float* __restrict__ gSc, const float* __restrict__ gOf,
                      const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                      F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                      F8* __restrict__ bias8, int n, int NK, int NP_Q, int heads,
                      float alphaOut, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, W = 384, NTH = 512;
  extern __shared__ __align__(16) unsigned char smem[];  // 98304 B (96 KB <= 99 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=8 (0..7), WN=2 (0..1) -> 16 warps/SM!
  const int k0 = (int)blockIdx.x * 64;
  const int c0 = (int)blockIdx.y * 2;

  auto Wst = [&](int s) { return smem + s * 8192; };
  const int wDstOff = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);
  unsigned char* XsGrid = smem + 49152;                // [49152..98304): 128 rows x 384 e4m3

  // Phase 1a + 1b + 1c -> 2a scoped so accOut[24][2] dies before Phase 2b xa[12][4]!
  {
    auto issueOutWNoCommit = [&](int sIdx, int st) {
      w9CpAsync16(Wst(st) + wDstOff, reinterpret_cast<const unsigned char*>(Wo) + (size_t)sIdx * 8192 + tid * 16, true);
    };
    auto issueOutW = [&](int sIdx, int st) {
      issueOutWNoCommit(sIdx, st);
      w9CpCommit();
    };

    // Phase 1a: Load g8Row [n_i, 12_h, n_j, 32_d] (64 contiguous bytes per (iq, h)!) into XsOut [49152..98304)
    // Overlapped in Group 1 with Wo[0], followed by Wo[1] and Wo[2]!
    unsigned char* XsOut = smem + 49152;
#pragma unroll
    for (int it = 0; it < 6; ++it) {
      int u = tid + it * NTH;          // 0..3071
      int d16 = (u & 1) << 4;          // 0, 16
      int dr  = (u >> 1) & 1;          // 0, 1 -> 4 adjacent threads read 64 contiguous bytes (2 full 32B sectors)!
      int rem = u >> 2;                // 0..767
      int di  = rem & 63;              // 0..63
      int h   = rem >> 6;              // 0..11
      int iq = k0 + di, jq = c0 + dr;
      bool ok = (iq < n) && (jq < n);
      const F8* src = g8Row + (((size_t)(ok ? iq : 0) * 12 + h) * (size_t)n + (ok ? jq : 0)) * 32 + d16;
      int rFull = (dr << 6) | di;
      int wmLd = rFull >> 4, lrLd = rFull & 15, kc = h >> 1, ck = ((h & 1) << 5) | d16;
      w9CpAsync16(XsOut + wmLd * (16 * C) + kc * 1024 + w9Sw64b(lrLd, ck), src, ok);
    }
    issueOutWNoCommit(0, 0);
    w9CpCommit();
    issueOutW(1, 1);
    issueOutW(2, 2);

    const unsigned char* myXsOut = XsOut + wm * (16 * C);

    // Phase 1b: grid.row gridOut GEMM (18 tiles, 4-stage Ws ring at [0..32768))
    uint32_t accOut[24][2] = {};
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx & 3;
        int rem = 17 - sIdx;
        if (rem >= 2)      w9CpWait<2>();
        else if (rem == 1) w9CpWait<1>();
        else               w9CpWait<0>();
        __syncthreads();
        if (sIdx + 3 < 18) issueOutW(sIdx + 3, (sIdx + 3) & 3);
        const unsigned char* Bs = Wst(st);
        uint32_t af0[4], af1[4];
        w9Ldsm4(af0, myXsOut + kc * 1024 + aLoc);
        w9Ldsm4(af1, myXsOut + kc * 1024 + (aLoc ^ 32));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af0, bf0[0], bf0[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af0, bf0[2], bf0[3]);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af1, bf1[0], bf1[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af1, bf1[2], bf1[3]);
        }
      }
    }
    __syncthreads();

    // Phase 1c -> 2a: Update pair[iq, jq] ONCE + grid.col actNorm(new_pair) -> XsGrid [49152..98304)
    half* Os = reinterpret_cast<half*>(smem);            // [0..49152): 64 rows x 384 half
#pragma unroll 1
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 2) == halfB) {
        int rBaseH = (wm & 3) * 16;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = accOut[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = accOut[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 64; r += 16) {
        int rFull = halfB * 64 + r;
        int iq = k0 + r, jq = c0 + halfB;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n && jq < n) {
          size_t prRow = (size_t)iq * n + jq;
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alphaOut, x0.y + y0.y * alphaOut);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alphaOut, x1.y + y1.y * alphaOut);
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0f.x; v[kk * 4 + 1] = r0f.y; v[kk * 4 + 2] = r1f.x; v[kk * 4 + 3] = r1f.y;
              s += r0f.x + r0f.y + r1f.x + r1f.y;
              ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alphaOut; pv.y += y0.y * alphaOut; pv.z += y1.x * alphaOut; pv.w += y1.y * alphaOut;
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        unsigned char* dstXs = XsGrid + (rFull >> 4) * (16 * C);
        int lr = rFull & 15;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(dstXs + kc * 1024 + w9Sw64b(lr, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2b: Preload xa[12][4] from XsGrid into registers, then run grid.col lnQkvgBias8 (72 + 1 tiles)!
  uint32_t xa[12][4];
  const unsigned char* myXsG = XsGrid + wm * (16 * C);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w9Ldsm4(xa[2 * kc],     myXsG + kc * 1024 + aLoc);
    w9Ldsm4(xa[2 * kc + 1], myXsG + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto issueGW = [&](int sIdx, int st) {
    w9CpAsync16(Wst(st) + wDstOff, reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)sIdx * 8192 + tid * 16, true);
    w9CpCommit();
  };
  issueGW(0, 0);
  issueGW(1, 1);
  issueGW(2, 2);

  unsigned char* Es = smem + 32768;  // [32768..49152) (16 KB)
  unsigned char* myEs = Es + warp * 1024;
  const int drW = wm >> 2, dcOffW = (wm & 3) * 16;

#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3;
      w9CpWait<2>();
      __syncthreads();
      if (sIdx + 3 < 72) {
        issueGW(sIdx + 3, (sIdx + 3) & 3);
      } else if (sIdx + 3 == 72) {
        unsigned char* dst = Wst(0);
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
        if (tid < 384) {
          int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
          w9CpAsync16(dst + blk * 1024 + w9Sw64b(ln, lk), src + tid * 16, true);
        }
        w9CpCommit();
      } else w9CpCommit();
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    const int kind = t / 3, chunk = t - kind * 3;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* VtS = Es;  // 2 cols x 128 ch x 64 pos = 16 KB!
      int dc0 = dcOffW + g, dc1 = dc0 + 8;
      int p0 = w9VtPerm64(dc0), p1 = w9VtPerm64(dc1);
      bool ok0 = (c0 + drW < n) && (k0 + dc0 < n), ok1 = (c0 + drW < n) && (k0 + dc1 < n);
      unsigned char* rowVt = VtS + drW * 8192;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = wn * 64 + j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w9AsH2(acc[j][0]));
          unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
          rowVt[col * 64 + p0]       = (unsigned char)(e0 & 0xFF);
          rowVt[(col + 1) * 64 + p0] = (unsigned char)(e0 >> 8);
        } else { rowVt[col * 64 + p0] = 0; rowVt[(col + 1) * 64 + p0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w9AsH2(acc[j][1]));
          unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
          rowVt[col * 64 + p1]       = (unsigned char)(e1 & 0xFF);
          rowVt[(col + 1) * 64 + p1] = (unsigned char)(e1 >> 8);
        } else { rowVt[col * 64 + p1] = 0; rowVt[(col + 1) * 64 + p1] = 0; }
      }
      __syncthreads();
      const int cBase = chunk * 128;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * NTH + tid;
        int dr = idx >> 9, rem = idx & 511, ch = rem >> 2, p16 = (rem & 3) << 4;
        if (c0 + dr < n)
          w9Store16<CS>(Vt8 + ((size_t)(c0 + dr) * W + cBase + ch) * (size_t)NK + k0 + p16,
                        *reinterpret_cast<const uint4*>(VtS + dr * 8192 + ch * 64 + p16));
      }
      __syncthreads();
    } else {
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      const int seqStride = (kind == 1) ? NK : n;
      unsigned char* myOs = myEs;
      const int hBase = chunk * 4 + wn * 2;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
      const size_t rl = (size_t)(c0 + drW);
      const bool rowLive = (c0 + drW) < n;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w9AsH2(acc[j][0])), f1 = __half22float2(w9AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
      int pos = k0 + dcOffW + lr;
      if (rowLive) {
        if (pos < n) {
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + d16));
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + 32 + d16));
        } else if (kind == 1) {
          uint4 z = make_uint4(0, 0, 0, 0);
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + pos) * 32 + d16, z);
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + pos) * 32 + d16, z);
        }
      }
      __syncwarp();
    }
  }
  w9CpWait<0>();
  __syncthreads();
  const unsigned char* Wb = Wst(0);
  const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  float bacc[4] = {};
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    uint32_t bf0[4], bf1[4];
    w9Ldsm4(bf0, Wb + kc * 1024 + bBaseBias);
    w9Ldsm4(bf1, Wb + kc * 1024 + (bBaseBias ^ 32));
    uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
    uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
    w9Mma8f(bacc, xa[2 * kc],     b00, b01);
    w9Mma8f(bacc, xa[2 * kc + 1], b10, b11);
  }
  const float kLog = W9_LOG2E / XN_SCALE;
  const int h = wn * 8 + tig * 2;
  float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
  unsigned char* BsOut8 = Es;  // [2 cols][16 heads][64 pos] = 2048 B
  int dc0 = dcOffW + g, dc1 = dc0 + 8;
  int d0 = (dc0 & ~15) + w9Perm16(dc0 & 15);
  int d1 = (dc1 & ~15) + w9Perm16(dc1 & 15);
  bool ok0 = (k0 + dc0 < n), ok1 = (k0 + dc1 < n);
  BsOut8[drW * 1024 + h * 64 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[0] * s0) : (unsigned char)0xFBu;
  BsOut8[drW * 1024 + (h + 1) * 64 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[1] * s1) : (unsigned char)0xFBu;
  BsOut8[drW * 1024 + h * 64 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[2] * s0) : (unsigned char)0xFBu;
  BsOut8[drW * 1024 + (h + 1) * 64 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[3] * s1) : (unsigned char)0xFBu;
  __syncthreads();
  if (tid < 2 * heads * 4) {
    int dr = tid / (heads * 4), rem = tid - dr * heads * 4;
    int hh = rem >> 2, p16 = (rem & 3) << 4;
    if (c0 + dr < n)
      w9Store16<false>(bias8 + ((size_t)hh * NP_Q + c0 + dr) * (size_t)NK + k0 + p16,
                    *reinterpret_cast<const uint4*>(BsOut8 + dr * 1024 + hh * 64 + p16));
  }
#endif
}

// ============================================================================
// Wave 21 Pillar 21.7: 2-CTA/SM (16 warps/SM, 48 KB SMEM) 16x4 (64 pairs) Small-n Specializations:
//   1) triOutInFused8_16x4_384K:   16 i x 4 j (0% i-padding for np%16==0, -18.8% CTAs at n=200!)
//   2) triOutGridRowIn8_16x4_384K: 16 j x 4 i (2 CTAs/SM vs 1 CTA/SM, -18.8% pairs at n=200, inline oddTail!)
//   3) gridOutRowColIn8_16x4_384K: 16 i x 4 j (2 CTAs/SM vs 1 CTA/SM, 128B g8Row reads, inline oddTail!)
// ============================================================================
template <class PT, bool CS = true>
__global__ void __launch_bounds__(256, 2)
triOutInFused8_16x4_384K(const F8* __restrict__ prodOut, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                         const F8* __restrict__ WpOut, const F8* __restrict__ t2Out, float* __restrict__ pair,
                         const float* __restrict__ mask, const float* __restrict__ inSc, const float* __restrict__ inOf,
                         const F8* __restrict__ WpIn, F8* __restrict__ aIn, F8* __restrict__ bIn, F8* __restrict__ t2In,
                         int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn) {
#if W9_SM89
  constexpr int C = 384, WN = 2, NTH = 256;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B -> 2 CTAs/SM (16 warps/SM)!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // wm = dr (0..3)
  const int i0 = (int)blockIdx.x * 16;
  const int j0 = (int)blockIdx.y * 4;

  // Phase 1a: Direct cp.async of p8_T [384_c, np_j, np_i] for 16 i x 4 j into Ps [0..24576)
  F8* Ps = reinterpret_cast<F8*>(smem);
  unsigned char* XsOut = smem + 24576;
#pragma unroll
  for (int it = 0; it < 6; ++it) {
    int u = tid + it * NTH;
    int c = u >> 2, dr = u & 3;
    int jqLd = j0 + dr;
    bool ok = (jqLd < n) && (i0 < np);
    w9CpAsync16(Ps + w9PSw64_16(c, dr << 4),
                prodOut + (size_t)c * cs + (size_t)(ok ? jqLd : 0) * np + (ok ? i0 : 0), ok);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  // Phase 1b: centerNorm(p8_T) -> XsOut [24576..49152)
  {
    unsigned char* myXs = XsOut + wm * (16 * C);
    for (int lr = wn; lr < 16; lr += WN) {
      int r = wm * 16 + lr;
      float v[12], s = 0.f;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c0 = (lane + 32 * kk) * 4;
        int rSw = r ^ (((c0 >> 2) & 3) << 4);
        const F8* base = Ps + (c0 << 6) + rSw;
        v[kk * 4 + 0] = float(base[0]);
        v[kk * 4 + 1] = float(base[64]);
        v[kk * 4 + 2] = float(base[128]);
        v[kk * 4 + 3] = float(base[192]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
      }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + epsOut);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
        float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w9Sw64b(lr, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
      }
    }
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  const int wDstOff = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  {
    auto issueOutW = [&](int sIdx, int st) {
      unsigned char* dst = Wst(st) + wDstOff;
      const unsigned char* src = reinterpret_cast<const unsigned char*>(WpOut) + (size_t)sIdx * 8192 + tid * 16;
      w9CpAsync16(dst, src, true);
      w9CpAsync16(dst + 4096, src + 4096, true);
      w9CpCommit();
    };
    issueOutW(0, 0);
    issueOutW(1, 1);

    uint32_t accOut[24][2] = {};
    const unsigned char* myXsOut = XsOut + wm * (16 * C);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx % 3;
        if (sIdx < 17) w9CpWait<1>();
        else           w9CpWait<0>();
        __syncthreads();
        if (sIdx + 2 < 18) issueOutW(sIdx + 2, (sIdx + 2) % 3);
        const unsigned char* Bs = Wst(st);
        uint32_t af0[4], af1[4];
        w9Ldsm4(af0, myXsOut + kc * 1024 + aLoc);
        w9Ldsm4(af1, myXsOut + kc * 1024 + (aLoc ^ 32));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af0, bf0[0], bf0[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af0, bf0[2], bf0[3]);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af1, bf1[0], bf1[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af1, bf1[2], bf1[3]);
        }
      }
    }
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem);
    unsigned char* XsIn = smem + 24576;
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 1) == halfB) {
        int rBaseH = (wm & 1) * 16;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = accOut[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = accOut[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 32; r += 8) {
        int rFull = halfB * 32 + r;
        int dr = rFull >> 4, di = rFull & 15;
        int iq = i0 + di, jq = j0 + dr;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n && jq < n) {
          size_t padRow = (size_t)iq * np + jq;
          size_t prRow  = (size_t)iq * n + jq;
          const F8* t2p = t2Out + padRow * C;
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
              pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0f.x; v[kk * 4 + 1] = r0f.y; v[kk * 4 + 2] = r1f.x; v[kk * 4 + 3] = r1f.y;
              s += r0f.x + r0f.y + r1f.x + r1f.y;
              ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
              pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        unsigned char* dstXs = XsIn + dr * (16 * C);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(inSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(inOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(dstXs + kc * 1024 + w9Sw64b(di, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  uint32_t xa[12][4];
  const unsigned char* myXsIn = smem + 24576 + wm * (16 * C);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w9Ldsm4(xa[2 * kc],     myXsIn + kc * 1024 + aLoc);
    w9Ldsm4(xa[2 * kc + 1], myXsIn + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto issueInW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st) + wDstOff;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(WpIn) + (size_t)sIdx * 8192 + tid * 16;
    w9CpAsync16(dst, src, true);
    w9CpAsync16(dst + 4096, src + 4096, true);
    w9CpCommit();
  };
  issueInW(0, 0);
  issueInW(1, 1);
  issueInW(2, 2);

  unsigned char* myEs = smem + 32768 + warp * 1024;
  const int jqW = j0 + wm;
  auto maskVal = [&](int iq) -> float {
    if (iq >= n || jqW >= n) return 0.f;
    return mask ? mask[(size_t)iq * n + jqW] : 1.f;
  };
  const float msk0 = maskVal(i0 + g);
  const float msk1 = maskVal(i0 + g + 8);

  for (int t = 0; t < 15; ++t) {
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3, rem = 89 - sIdx;
      if (rem >= 2)      w9CpWait<2>();
      else if (rem == 1) w9CpWait<1>();
      else               w9CpWait<0>();
      __syncthreads();
      if (sIdx + 3 < 90) issueInW(sIdx + 3, (sIdx + 3) & 3);
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < 12) {
      F8* Tw = reinterpret_cast<F8*>(myEs);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        float2 p0 = __half22float2(w9AsH2(acc[j][0])),     p1 = __half22float2(w9AsH2(acc[j][1]));
        float2 q0 = __half22float2(w9AsH2(acc[j + 4][0])), q1 = __half22float2(w9AsH2(acc[j + 4][1]));
        Tw[chl * 16 + g]            = F8((p0.x * alphaIn) * w9SigmH(q0.x * alphaIn) * msk0);
        Tw[chl * 16 + g + 8]        = F8((p1.x * alphaIn) * w9SigmH(q1.x * alphaIn) * msk1);
        Tw[(16 + chl) * 16 + g]     = F8((p0.y * alphaIn) * w9SigmH(q0.y * alphaIn) * msk0);
        Tw[(16 + chl) * 16 + g + 8] = F8((p1.y * alphaIn) * w9SigmH(q1.y * alphaIn) * msk1);
      }
      __syncwarp();
      if (jqW < np && i0 < np) {
        if (lane < 16) {
          size_t off = (size_t)(t * 32 + wn * 16 + lane) * cs + (size_t)jqW * np + i0;
          w9Store16<CS>(aIn + off, *reinterpret_cast<const uint4*>(Tw + lane * 16));
        } else {
          size_t off = (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + (size_t)jqW * np + i0;
          w9Store16<CS>(bIn + off, *reinterpret_cast<const uint4*>(Tw + lane * 16));
        }
      }
      __syncwarp();
    } else {
      F8* myOs = reinterpret_cast<F8*>(myEs);
      const int cBase = (t - 12) * 128 + wn * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w9AsH2(acc[j][0])), f1 = __half22float2(w9AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9F2ToE4m3(f0.x * alphaIn, f0.y * alphaIn);
        *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alphaIn, f1.y * alphaIn);
      }
      __syncwarp();
      if (jqW < np) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
          int iq = i0 + lr;
          if (iq < np)
            w9Store16<CS>(t2In + ((size_t)iq * np + jqW) * C + cBase + c16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + c16));
        }
      }
      __syncwarp();
    }
  }
#endif
}

template <class PT, bool CS = false>
__global__ void __launch_bounds__(256, 2)
triOutGridRowIn8_16x4_384K(const F8* __restrict__ prodIn, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                           const F8* __restrict__ WpOut, const F8* __restrict__ t2In, float* __restrict__ pair,
                           const float* __restrict__ gSc, const float* __restrict__ gOf,
                           const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                           F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                           F8* __restrict__ bias8, int n, int np, int NK, int NP_Q, int heads, size_t cs,
                           float alphaOut, float epsOut, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, W = 384, WN = 2, NTH = 256;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B -> 2 CTAs/SM (16 warps/SM)!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // wm = dr (0..3)
  const int k0 = (int)blockIdx.x * 16;
  const int r0 = (int)blockIdx.y * 4;
  const bool oddTail = (blockIdx.x == gridDim.x - 1) && ((gridDim.x & 1u) != 0u) && (k0 + 16 < NK);

  F8* Ps = reinterpret_cast<F8*>(smem);
  unsigned char* XsOut = smem + 24576;
#pragma unroll
  for (int it = 0; it < 6; ++it) {
    int u = tid + it * NTH;
    int c = u >> 2, dr = u & 3;
    int iqLd = r0 + dr;
    bool ok = (iqLd < n) && (k0 < np);
    w9CpAsync16(Ps + w9PSw64_16(c, dr << 4),
                prodIn + (size_t)c * cs + (size_t)(ok ? iqLd : 0) * np + (ok ? k0 : 0), ok);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  {
    unsigned char* myXs = XsOut + wm * (16 * C);
    for (int lr = wn; lr < 16; lr += WN) {
      int r = wm * 16 + lr;
      float v[12], s = 0.f;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c0 = (lane + 32 * kk) * 4;
        int rSw = r ^ (((c0 >> 2) & 3) << 4);
        const F8* base = Ps + (c0 << 6) + rSw;
        v[kk * 4 + 0] = float(base[0]);
        v[kk * 4 + 1] = float(base[64]);
        v[kk * 4 + 2] = float(base[128]);
        v[kk * 4 + 3] = float(base[192]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
      }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + epsOut);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
        float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w9Sw64b(lr, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
      }
    }
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  const int wDstOff = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  {
    auto issueOutW = [&](int sIdx, int st) {
      unsigned char* dst = Wst(st) + wDstOff;
      const unsigned char* src = reinterpret_cast<const unsigned char*>(WpOut) + (size_t)sIdx * 8192 + tid * 16;
      w9CpAsync16(dst, src, true);
      w9CpAsync16(dst + 4096, src + 4096, true);
      w9CpCommit();
    };
    issueOutW(0, 0);
    issueOutW(1, 1);

    uint32_t accOut[24][2] = {};
    const unsigned char* myXsOut = XsOut + wm * (16 * C);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx % 3;
        if (sIdx < 17) w9CpWait<1>();
        else           w9CpWait<0>();
        __syncthreads();
        if (sIdx + 2 < 18) issueOutW(sIdx + 2, (sIdx + 2) % 3);
        const unsigned char* Bs = Wst(st);
        uint32_t af0[4], af1[4];
        w9Ldsm4(af0, myXsOut + kc * 1024 + aLoc);
        w9Ldsm4(af1, myXsOut + kc * 1024 + (aLoc ^ 32));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af0, bf0[0], bf0[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af0, bf0[2], bf0[3]);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af1, bf1[0], bf1[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af1, bf1[2], bf1[3]);
        }
      }
    }
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem);
    unsigned char* XsGrid = smem + 24576;
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 1) == halfB) {
        int rBaseH = (wm & 1) * 16;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = accOut[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = accOut[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 32; r += 8) {
        int rFull = halfB * 32 + r;
        int dr = rFull >> 4, dc = rFull & 15;
        int iq = r0 + dr, jq = k0 + dc;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n && jq < n) {
          size_t padRow = (size_t)iq * np + jq;
          size_t prRow  = (size_t)iq * n + jq;
          const F8* t2p = t2In + padRow * C;
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
              pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0f.x; v[kk * 4 + 1] = r0f.y; v[kk * 4 + 2] = r1f.x; v[kk * 4 + 3] = r1f.y;
              s += r0f.x + r0f.y + r1f.x + r1f.y;
              ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
              pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        unsigned char* dstXs = XsGrid + dr * (16 * C);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(dstXs + kc * 1024 + w9Sw64b(dc, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  uint32_t xa[12][4];
  const unsigned char* myXsG = smem + 24576 + wm * (16 * C);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w9Ldsm4(xa[2 * kc],     myXsG + kc * 1024 + aLoc);
    w9Ldsm4(xa[2 * kc + 1], myXsG + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto issueGW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st) + wDstOff;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)sIdx * 8192 + tid * 16;
    w9CpAsync16(dst, src, true);
    w9CpAsync16(dst + 4096, src + 4096, true);
    w9CpCommit();
  };
  issueGW(0, 0);
  issueGW(1, 1);
  issueGW(2, 2);

  unsigned char* Es = smem + 32768;  // [32768..49152) (16 KB)
  unsigned char* myEs = Es + warp * 1024;
  const int pVt0 = w9VtPerm64(g), pVt1 = w9VtPerm64(g + 8);

#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3;
      w9CpWait<2>();
      __syncthreads();
      if (sIdx + 3 < 72) {
        issueGW(sIdx + 3, (sIdx + 3) & 3);
      } else if (sIdx + 3 == 72) {
        unsigned char* dst = Wst(0);
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
        for (int u = tid; u < 384; u += NTH) {
          int blk = u >> 6, rem = u & 63, ln = rem >> 2, lk = (rem & 3) << 4;
          w9CpAsync16(dst + blk * 1024 + w9Sw64b(ln, lk), src + u * 16, true);
        }
        w9CpCommit();
      } else w9CpCommit();
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    const int kind = t / 3, chunk = t - kind * 3;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* VtS = Es;  // [4 dr][128 ch][16 pos] = 8192 B
      bool ok0 = (r0 + wm < n) && (k0 + g < n), ok1 = (r0 + wm < n) && (k0 + g + 8 < n);
      unsigned char* rowVt = VtS + wm * 2048;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = wn * 64 + j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w9AsH2(acc[j][0]));
          unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
          rowVt[col * 16 + pVt0]       = (unsigned char)(e0 & 0xFF);
          rowVt[(col + 1) * 16 + pVt0] = (unsigned char)(e0 >> 8);
        } else { rowVt[col * 16 + pVt0] = 0; rowVt[(col + 1) * 16 + pVt0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w9AsH2(acc[j][1]));
          unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
          rowVt[col * 16 + pVt1]       = (unsigned char)(e1 & 0xFF);
          rowVt[(col + 1) * 16 + pVt1] = (unsigned char)(e1 >> 8);
        } else { rowVt[col * 16 + pVt1] = 0; rowVt[(col + 1) * 16 + pVt1] = 0; }
      }
      __syncthreads();
      const int cBase = chunk * 128;
      const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * NTH + tid;
        int dr = idx >> 7, ch = idx & 127;
        if (r0 + dr < n) {
          F8* vtDst = Vt8 + ((size_t)(r0 + dr) * W + cBase + ch) * (size_t)NK + k0;
          w9Store16<CS>(vtDst, *reinterpret_cast<const uint4*>(VtS + dr * 2048 + ch * 16));
          if (oddTail) w9Store16<CS>(vtDst + 16, z);
        }
      }
      __syncthreads();
    } else {
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      const int seqStride = (kind == 1) ? NK : n;
      unsigned char* myOs = myEs;
      const int hBase = chunk * 4 + wn * 2;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
      const size_t rl = (size_t)(r0 + wm);
      const bool rowLive = (r0 + wm) < n;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w9AsH2(acc[j][0])), f1 = __half22float2(w9AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
      int pos = k0 + lr;
      if (rowLive) {
        if (pos < n) {
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + d16));
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + 32 + d16));
        } else if (kind == 1) {
          uint4 z = make_uint4(0, 0, 0, 0);
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + pos) * 32 + d16, z);
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + pos) * 32 + d16, z);
        }
        if (kind == 1 && oddTail) {
          uint4 z = make_uint4(0, 0, 0, 0);
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + pos + 16) * 32 + d16, z);
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + pos + 16) * 32 + d16, z);
        }
      }
      __syncwarp();
    }
  }
  w9CpWait<0>();
  __syncthreads();
  const unsigned char* Wb = Wst(0);
  const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  float bacc[4] = {};
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    uint32_t bf0[4], bf1[4];
    w9Ldsm4(bf0, Wb + kc * 1024 + bBaseBias);
    w9Ldsm4(bf1, Wb + kc * 1024 + (bBaseBias ^ 32));
    uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
    uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
    w9Mma8f(bacc, xa[2 * kc],     b00, b01);
    w9Mma8f(bacc, xa[2 * kc + 1], b10, b11);
  }
  const float kLog = W9_LOG2E / XN_SCALE;
  const int h = wn * 8 + tig * 2;
  float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
  unsigned char* BsOut8 = Es;  // [4 dr][16 h][16 pos] = 1024 B
  int d0 = w9Perm16(g), d1 = w9Perm16(g + 8);
  bool ok0 = (k0 + g < n), ok1 = (k0 + g + 8 < n);
  BsOut8[wm * 256 + h * 16 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[0] * s0) : (unsigned char)0xFBu;
  BsOut8[wm * 256 + (h + 1) * 16 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[1] * s1) : (unsigned char)0xFBu;
  BsOut8[wm * 256 + h * 16 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[2] * s0) : (unsigned char)0xFBu;
  BsOut8[wm * 256 + (h + 1) * 16 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[3] * s1) : (unsigned char)0xFBu;
  __syncthreads();
  if (tid < 4 * heads) {
    int dr = tid / heads, hh = tid - dr * heads;
    if (r0 + dr < n) {
      F8* bDst = bias8 + ((size_t)hh * NP_Q + r0 + dr) * (size_t)NK + k0;
      w9Store16<CS>(bDst, *reinterpret_cast<const uint4*>(BsOut8 + dr * 256 + hh * 16));
      if (oddTail) w9Store16<CS>(bDst + 16, make_uint4(0xFBFBFBFBu, 0xFBFBFBFBu, 0xFBFBFBFBu, 0xFBFBFBFBu));
    }
  }
#endif
}

template <class PT, bool CS = false>
__global__ void __launch_bounds__(256, 2)
gridOutRowColIn8_16x4_384K(const F8* __restrict__ g8Row, const F8* __restrict__ Wo, float* __restrict__ pair,
                           const float* __restrict__ gSc, const float* __restrict__ gOf,
                           const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                           F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                           F8* __restrict__ bias8, int n, int NK, int NP_Q, int heads,
                           float alphaOut, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, W = 384, NTH = 256;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B -> 2 CTAs/SM (16 warps/SM)!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // wm = dr (0..3)
  const int k0 = (int)blockIdx.x * 16;
  const int c0 = (int)blockIdx.y * 4;
  const bool oddTail = (blockIdx.x == gridDim.x - 1) && ((gridDim.x & 1u) != 0u) && (k0 + 16 < NK);

  auto Wst = [&](int s) { return smem + s * 8192; };
  const int wDstOff = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  {
    auto issueOutWNoCommit = [&](int sIdx, int st) {
      unsigned char* dst = Wst(st) + wDstOff;
      const unsigned char* src = reinterpret_cast<const unsigned char*>(Wo) + (size_t)sIdx * 8192 + tid * 16;
      w9CpAsync16(dst, src, true);
      w9CpAsync16(dst + 4096, src + 4096, true);
    };
    auto issueOutW = [&](int sIdx, int st) { issueOutWNoCommit(sIdx, st); w9CpCommit(); };

    // Phase 1a: Load g8Row [n_i, 12_h, n_j, 32_d] (128B contiguous across 4 j cols!) into XsOut [24576..49152)
    unsigned char* XsOut = smem + 24576;
#pragma unroll
    for (int it = 0; it < 6; ++it) {
      int u = tid + it * NTH;  // 0..1535
      int d16 = (u & 1) << 4;
      int dr  = (u >> 1) & 3;  // 0..3 -> 8 adjacent threads read 128 contiguous bytes!
      int rem = u >> 3;        // 0..191
      int di  = rem & 15;      // 0..15
      int h   = rem >> 4;      // 0..11
      int iq = k0 + di, jq = c0 + dr;
      bool ok = (iq < n) && (jq < n);
      const F8* src = g8Row + (((size_t)(ok ? iq : 0) * 12 + h) * (size_t)n + (ok ? jq : 0)) * 32 + d16;
      int kc = h >> 1, ck = ((h & 1) << 5) | d16;
      w9CpAsync16(XsOut + dr * (16 * C) + kc * 1024 + w9Sw64b(di, ck), src, ok);
    }
    issueOutWNoCommit(0, 0);
    w9CpCommit();
    issueOutW(1, 1);

    uint32_t accOut[24][2] = {};
    const unsigned char* myXsOut = XsOut + wm * (16 * C);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx % 3;
        if (sIdx < 17) w9CpWait<1>();
        else           w9CpWait<0>();
        __syncthreads();
        if (sIdx + 2 < 18) issueOutW(sIdx + 2, (sIdx + 2) % 3);
        const unsigned char* Bs = Wst(st);
        uint32_t af0[4], af1[4];
        w9Ldsm4(af0, myXsOut + kc * 1024 + aLoc);
        w9Ldsm4(af1, myXsOut + kc * 1024 + (aLoc ^ 32));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af0, bf0[0], bf0[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af0, bf0[2], bf0[3]);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af1, bf1[0], bf1[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af1, bf1[2], bf1[3]);
        }
      }
    }
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem);
    unsigned char* XsGrid = smem + 24576;
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 1) == halfB) {
        int rBaseH = (wm & 1) * 16;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = accOut[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = accOut[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 32; r += 8) {
        int rFull = halfB * 32 + r;
        int dr = rFull >> 4, di = rFull & 15;
        int iq = k0 + di, jq = c0 + dr;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n && jq < n) {
          size_t prRow = (size_t)iq * n + jq;
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alphaOut, x0.y + y0.y * alphaOut);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alphaOut, x1.y + y1.y * alphaOut);
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0f.x; v[kk * 4 + 1] = r0f.y; v[kk * 4 + 2] = r1f.x; v[kk * 4 + 3] = r1f.y;
              s += r0f.x + r0f.y + r1f.x + r1f.y;
              ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alphaOut; pv.y += y0.y * alphaOut; pv.z += y1.x * alphaOut; pv.w += y1.y * alphaOut;
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        unsigned char* dstXs = XsGrid + dr * (16 * C);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(dstXs + kc * 1024 + w9Sw64b(di, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  uint32_t xa[12][4];
  const unsigned char* myXsG = smem + 24576 + wm * (16 * C);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w9Ldsm4(xa[2 * kc],     myXsG + kc * 1024 + aLoc);
    w9Ldsm4(xa[2 * kc + 1], myXsG + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto issueGW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st) + wDstOff;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)sIdx * 8192 + tid * 16;
    w9CpAsync16(dst, src, true);
    w9CpAsync16(dst + 4096, src + 4096, true);
    w9CpCommit();
  };
  issueGW(0, 0);
  issueGW(1, 1);
  issueGW(2, 2);

  unsigned char* Es = smem + 32768;
  unsigned char* myEs = Es + warp * 1024;
  const int pVt0 = w9VtPerm64(g), pVt1 = w9VtPerm64(g + 8);

#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3;
      w9CpWait<2>();
      __syncthreads();
      if (sIdx + 3 < 72) {
        issueGW(sIdx + 3, (sIdx + 3) & 3);
      } else if (sIdx + 3 == 72) {
        unsigned char* dst = Wst(0);
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
        for (int u = tid; u < 384; u += NTH) {
          int blk = u >> 6, rem = u & 63, ln = rem >> 2, lk = (rem & 3) << 4;
          w9CpAsync16(dst + blk * 1024 + w9Sw64b(ln, lk), src + u * 16, true);
        }
        w9CpCommit();
      } else w9CpCommit();
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    const int kind = t / 3, chunk = t - kind * 3;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* VtS = Es;  // [4 dr][128 ch][16 pos] = 8192 B
      bool ok0 = (c0 + wm < n) && (k0 + g < n), ok1 = (c0 + wm < n) && (k0 + g + 8 < n);
      unsigned char* rowVt = VtS + wm * 2048;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = wn * 64 + j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w9AsH2(acc[j][0]));
          unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
          rowVt[col * 16 + pVt0]       = (unsigned char)(e0 & 0xFF);
          rowVt[(col + 1) * 16 + pVt0] = (unsigned char)(e0 >> 8);
        } else { rowVt[col * 16 + pVt0] = 0; rowVt[(col + 1) * 16 + pVt0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w9AsH2(acc[j][1]));
          unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
          rowVt[col * 16 + pVt1]       = (unsigned char)(e1 & 0xFF);
          rowVt[(col + 1) * 16 + pVt1] = (unsigned char)(e1 >> 8);
        } else { rowVt[col * 16 + pVt1] = 0; rowVt[(col + 1) * 16 + pVt1] = 0; }
      }
      __syncthreads();
      const int cBase = chunk * 128;
      const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * NTH + tid;
        int dr = idx >> 7, ch = idx & 127;
        if (c0 + dr < n) {
          F8* vtDst = Vt8 + ((size_t)(c0 + dr) * W + cBase + ch) * (size_t)NK + k0;
          w9Store16<CS>(vtDst, *reinterpret_cast<const uint4*>(VtS + dr * 2048 + ch * 16));
          if (oddTail) w9Store16<CS>(vtDst + 16, z);
        }
      }
      __syncthreads();
    } else {
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      const int seqStride = (kind == 1) ? NK : n;
      unsigned char* myOs = myEs;
      const int hBase = chunk * 4 + wn * 2;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
      const size_t rl = (size_t)(c0 + wm);
      const bool rowLive = (c0 + wm) < n;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w9AsH2(acc[j][0])), f1 = __half22float2(w9AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
      int pos = k0 + lr;
      if (rowLive) {
        if (pos < n) {
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + d16));
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + 32 + d16));
        } else if (kind == 1) {
          uint4 z = make_uint4(0, 0, 0, 0);
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + pos) * 32 + d16, z);
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + pos) * 32 + d16, z);
        }
        if (kind == 1 && oddTail) {
          uint4 z = make_uint4(0, 0, 0, 0);
          w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + pos + 16) * 32 + d16, z);
          w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + pos + 16) * 32 + d16, z);
        }
      }
      __syncwarp();
    }
  }
  w9CpWait<0>();
  __syncthreads();
  const unsigned char* Wb = Wst(0);
  const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  float bacc[4] = {};
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    uint32_t bf0[4], bf1[4];
    w9Ldsm4(bf0, Wb + kc * 1024 + bBaseBias);
    w9Ldsm4(bf1, Wb + kc * 1024 + (bBaseBias ^ 32));
    uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
    uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
    w9Mma8f(bacc, xa[2 * kc],     b00, b01);
    w9Mma8f(bacc, xa[2 * kc + 1], b10, b11);
  }
  const float kLog = W9_LOG2E / XN_SCALE;
  const int h = wn * 8 + tig * 2;
  float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
  unsigned char* BsOut8 = Es;
  int d0 = w9Perm16(g), d1 = w9Perm16(g + 8);
  bool ok0 = (k0 + g < n), ok1 = (k0 + g + 8 < n);
  BsOut8[wm * 256 + h * 16 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[0] * s0) : (unsigned char)0xFBu;
  BsOut8[wm * 256 + (h + 1) * 16 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[1] * s1) : (unsigned char)0xFBu;
  BsOut8[wm * 256 + h * 16 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[2] * s0) : (unsigned char)0xFBu;
  BsOut8[wm * 256 + (h + 1) * 16 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[3] * s1) : (unsigned char)0xFBu;
  __syncthreads();
  if (tid < 4 * heads) {
    int dr = tid / heads, hh = tid - dr * heads;
    if (c0 + dr < n) {
      F8* bDst = bias8 + ((size_t)hh * NP_Q + c0 + dr) * (size_t)NK + k0;
      w9Store16<CS>(bDst, *reinterpret_cast<const uint4*>(BsOut8 + dr * 256 + hh * 16));
      if (oddTail) w9Store16<CS>(bDst + 16, make_uint4(0xFBFBFBFBu, 0xFBFBFBFBu, 0xFBFBFBFBu, 0xFBFBFBFBu));
    }
  }
#endif
}

// ============================================================================
// 8) Wave 13B: 1-Kernel Fused OPM Output (O=32, C=384, BM=64 j-tile, BN=384, BK=32, WM=4, WN=3)
//    Reads Pm [bi, 32, n, 32] contiguously (0 permute!), mma16816f, fuses up/norm + outputB + pair+=!
// ============================================================================
template <class PT>
__global__ void __launch_bounds__(384, 1)
opmOutH16_384K(const half* __restrict__ Pm, const half* __restrict__ Wo,
               const float* __restrict__ outputB, const float* __restrict__ norm,
               float* __restrict__ pair, int i0, int n, bool biasAfterNorm, float xs) {
  constexpr int NTH = 384, STAGE_BYTES = 4096 + 24576;  // 28672 B -> 3 stages = 86016 B
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / 3, wn = warp - wm * 3;
  const int j0 = (int)blockIdx.x * 64;
  const int il = (int)blockIdx.y;

  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE_BYTES); };
  auto Bs = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE_BYTES + 4096); };

  const int aLr = tid >> 2, aE8 = (tid & 3) << 3;
  const bool aOk = (tid < 256) && ((j0 + aLr) < n);
  const int aDstOff = w9Sw32h(aLr, aE8);
  const size_t aJOff = (size_t)(aOk ? (j0 + aLr) : 0) * 32 + aE8;

  int bDstOff[4], bSrcOff[4];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int u = tid + it * NTH;
    int e = u / 48, rem = u - e * 48, ch = rem >> 4, c8 = (rem & 15) << 3;
    bDstOff[it] = ch * 4096 + w9Sw128h(e, c8);
    bSrcOff[it] = e * 384 + ch * 128 + c8;
  }

  auto issue = [&](int c, int st) {
    half* Ad = As(st);
    half* Bd = Bs(st);
    if (tid < 256) {
      w9CpAsync16(Ad + aDstOff, Pm + (size_t)(il * 32 + c) * (size_t)n * 32 + aJOff, aOk);
    }
    const half* wBase = Wo + (size_t)c * 32 * 384;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      w9CpAsync16(Bd + bDstOff[it], wBase + bSrcOff[it], true);
    }
    w9CpCommit();
  };

  issue(0, 0);
  issue(1, 1);

  float acc[16][4] = {};
  const int l4 = lane >> 4, aLoc = w9Sw32h(wm * 16 + (lane & 15), l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);

#pragma unroll 1
  for (int c = 0; c < 32; ++c) {
    int st = c % 3;
    w9CpWait<1>();
    __syncthreads();
    if (c + 2 < 32) issue(c + 2, (c + 2) % 3);
    else w9CpCommit();
    const half* A = As(st);
    const half* B = Bs(st) + wn * 4096;
    uint32_t a0[4], a1[4];
    w9Ldsm4(a0, A + aLoc);
    w9Ldsm4(a1, A + (aLoc ^ 16));
#pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4t(bf0, B + (bBase0 ^ (nj * 16)));
      w9Ldsm4t(bf1, B + 2048 + (bBase0 ^ (nj * 16)));
      w9Mma16816f(acc[2 * nj],     a0, bf0[0], bf0[1]);
      w9Mma16816f(acc[2 * nj + 1], a0, bf0[2], bf0[3]);
      w9Mma16816f(acc[2 * nj],     a1, bf1[0], bf1[1]);
      w9Mma16816f(acc[2 * nj + 1], a1, bf1[2], bf1[3]);
    }
  }
  w9CpWait<0>();
  __syncthreads();

  float* Os = reinterpret_cast<float*>(smem) + warp * 16 * 64;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      Os[g * 64 + col]           = acc[sub * 8 + j][0];
      Os[g * 64 + col + 1]       = acc[sub * 8 + j][1];
      Os[(g + 8) * 64 + col]     = acc[sub * 8 + j][2];
      Os[(g + 8) * 64 + col + 1] = acc[sub * 8 + j][3];
    }
    __syncwarp();
    const int cBase = wn * 128 + sub * 64;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int lr = idx >> 4, c4 = (idx & 15) << 2;
      int jg = j0 + wm * 16 + lr;
      if (jg >= n) continue;
      size_t p = (size_t)(i0 + il) * n + jg;
      float nv = norm ? __ldg(norm + p) : 0.f;
      float4 x4 = *reinterpret_cast<const float4*>(Os + lr * 64 + c4);
      float4 b4 = __ldg(reinterpret_cast<const float4*>(outputB + cBase + c4));
      float4 v;
      if (biasAfterNorm) {
        float d = fmaxf(nv, 1.f);
        v = make_float4(xs * x4.x / d + b4.x, xs * x4.y / d + b4.y, xs * x4.z / d + b4.z, xs * x4.w / d + b4.w);
      } else {
        float d = 1e-3f + nv;
        v = make_float4((b4.x + xs * x4.x) / d, (b4.y + xs * x4.y) / d, (b4.z + xs * x4.z) / d, (b4.w + xs * x4.w) / d);
      }
      size_t at = p * 384 + cBase + c4;
      if constexpr (std::is_same_v<PT, float>) {
        float4 p4 = *reinterpret_cast<const float4*>(pair + at);
        *reinterpret_cast<float4*>(pair + at) = make_float4(p4.x + v.x, p4.y + v.y, p4.z + v.z, p4.w + v.w);
      } else {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + at;
        uint2 u2 = *reinterpret_cast<const uint2*>(dst);
        float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
        float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
        __nv_bfloat162 o0 = __floats2bfloat162_rn(q0.x + v.x, q0.y + v.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(q1.x + v.z, q1.y + v.w);
        *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
      }
    }
    __syncwarp();
  }
}

// ============================================================================
// 8b) Wave 22 Pillar 2: High-Reuse R=192 Pair Kernels (384 thr, WM=6, WN=2, MI=2, 96 KB SMEM, 0 spills!)
//     K-chunk-major Xs at [24576..98304): preload kc=0..3 into xa[2][8][4] (64 regs), keep kc=4..5 in SMEM!
//     Reuses [0..32768) for 4-stage Ws and [32768..57344) for warp-private 2 KB myEs (0 epilogue __syncthreads()!)
//     Cuts pair-track weight L2 traffic by 3x on triIn/triOutIn and 1.5x on triOutGridRow/gridOutRowCol!
// ============================================================================

template <class PT, bool TR, bool CS = true>
__global__ void __launch_bounds__(384, 1)
triInFused8Reg192_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                       const float* __restrict__ sc, const float* __restrict__ of,
                       const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                       int n, int np, size_t cs, float alpha, const F8* __restrict__ preXn8 = nullptr) {
#if W9_SM89
  constexpr int C = 384, R = 192, NTH = 384, NT = 15, TOTAL_S = NT * 6;
  extern __shared__ __align__(16) unsigned char smem[];  // 98304 B (96 KB <= 99 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=6 (0..5), WN=2 (0..1)
  const size_t pp = (size_t)np * np;
  const size_t row0 = (size_t)blockIdx.x * R;

  unsigned char* Xs = smem + 24576;  // [24576..98304): 6 kc x (192 rows x 64 B = 12288 B)
  if (preXn8) {
#pragma unroll
    for (int it = 0; it < 12; ++it) {
      int u = tid + it * NTH;
      int r = u / 24, rem = u - r * 24;
      size_t q = row0 + (size_t)r;
      bool real = false; size_t pr = 0;
      if (q < pp) {
        unsigned uq = (unsigned)q, ii = uq / (unsigned)np, jj = uq - ii * (unsigned)np;
        if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
      }
      w9CpAsync16(Xs + (rem >> 2) * 12288 + w9Sw64b(r, (rem & 3) << 4),
                  preXn8 + pr * C + (rem << 4), real);
    }
    w9CpCommit();
    w9CpWait<0>();
  } else {
    float gs[12], go[12];
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
      gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
      go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
    }
    for (int lr = wn; lr < 32; lr += 2) {
      int r = wm * 32 + lr;
      size_t q = row0 + (size_t)r;
      bool real = false; size_t pr = 0;
      if (q < pp) {
        unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
        if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
      }
      float v[12], s = 0.f, ss = 0.f;
      if (real) {
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
          ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
        }
      } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) v[k] = 0.f;
      }
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(Xs + kc * 12288 + w9Sw64b(r, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
      }
    }
  }
  __syncthreads();

  uint32_t xa[2][8][4];  // kc=0..3 preloaded (64 regs); kc=4..5 stay live in SMEM [73728..98304)!
  const int aLoc = (wm * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      w9Ldsm4(xa[mi][2 * kc],     Xs + kc * 12288 + aLoc + mi * 1024);
      w9Ldsm4(xa[mi][2 * kc + 1], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
    }
  }
  __syncthreads();

  auto maskVal = [&](size_t q) -> float {
    if (q >= pp) return 0.f;
    unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
    if (ii >= (unsigned)n || jj >= (unsigned)n) return 0.f;
    if (!mask) return 1.f;
    size_t pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj);
    return mask[pr];
  };
  float msk[2][2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    size_t qm = row0 + (size_t)((wm * 2 + mi) * 16 + g);
    msk[mi][0] = maskVal(qm);
    msk[mi][1] = maskVal(qm + 8);
  }

  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  auto Wst = [&](int s) { return smem + s * 8192; };
  unsigned char* myEs = smem + 32768 + warp * 2048;  // [32768..57344): 12 warps x 2 KB
  const int wDstOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int wDstOff1 = w9Sw64b((tid + 384) >> 2, (tid & 3) << 4);
  auto issueW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp) + (size_t)sIdx * 8192;
    w9CpAsync16(dst + wDstOff0, src + tid * 16, true);
    if (tid < 128) w9CpAsync16(dst + wDstOff1, src + (tid + 384) * 16, true);
    w9CpCommit();
  };
  issueW(0, 0);
  issueW(1, 1);
  issueW(2, 2);

#pragma unroll 1
  for (int t = 0; t < NT; ++t) {
    uint32_t acc[2][8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3;
      int rem = TOTAL_S - 1 - sIdx;
      if (rem >= 2)      w9CpWait<2>();
      else if (rem == 1) w9CpWait<1>();
      else               w9CpWait<0>();
      __syncthreads();
      if (sIdx + 3 < TOTAL_S) issueW(sIdx + 3, (sIdx + 3) & 3);
      const unsigned char* Bs = Wst(st);
      if (kc < 4) {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc],     bf0[0], bf0[1]);
            w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc],     bf0[2], bf0[3]);
            w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc + 1], bf1[0], bf1[1]);
            w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf1[2], bf1[3]);
          }
        }
      } else {
        uint32_t af0[2][4], af1[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w9Ldsm4(af0[mi], Xs + kc * 12288 + aLoc + mi * 1024);
          w9Ldsm4(af1[mi], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma8h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
    }
    if (t < 12) {
      F8* Tw = reinterpret_cast<F8*>(myEs);  // [32 (16 a + 16 b)][32 r] = 1024 B (warp-private!)
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int rOff = mi * 16 + g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = j * 4 + tig;
          float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
          float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
          Tw[chl * 32 + rOff]            = F8((p0.x * alpha) * w9SigmH(q0.x * alpha) * msk[mi][0]);
          Tw[chl * 32 + rOff + 8]        = F8((p1.x * alpha) * w9SigmH(q1.x * alpha) * msk[mi][1]);
          Tw[(16 + chl) * 32 + rOff]     = F8((p0.y * alpha) * w9SigmH(q0.y * alpha) * msk[mi][0]);
          Tw[(16 + chl) * 32 + rOff + 8] = F8((p1.y * alpha) * w9SigmH(q1.y * alpha) * msk[mi][1]);
        }
      }
      __syncwarp();
      size_t q0 = row0 + (size_t)(wm * 32);
      if (lane < 16) {
        size_t base = (size_t)(t * 32 + wn * 16 + lane) * cs + q0;
        if (q0 < cs)      w9Store16<CS>(a + base,      *reinterpret_cast<const uint4*>(Tw + lane * 32));
        if (q0 + 16 < cs) w9Store16<CS>(a + base + 16, *reinterpret_cast<const uint4*>(Tw + lane * 32 + 16));
      } else {
        size_t base = (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + q0;
        if (q0 < cs)      w9Store16<CS>(b + base,      *reinterpret_cast<const uint4*>(Tw + lane * 32));
        if (q0 + 16 < cs) w9Store16<CS>(b + base + 16, *reinterpret_cast<const uint4*>(Tw + lane * 32 + 16));
      }
      __syncwarp();
    } else {
      F8* Os = reinterpret_cast<F8*>(myEs);  // [32 r][64 c] = 2048 B (warp-private!)
      const int cBase = (t - 12) * 128 + wn * 64;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          float2 f0 = __half22float2(w9AsH2(acc[mi][j][0])), f1 = __half22float2(w9AsH2(acc[mi][j][1]));
          *reinterpret_cast<unsigned short*>(Os + (mi * 16 + g) * 64 + col)     = w9F2ToE4m3(f0.x * alpha, f0.y * alpha);
          *reinterpret_cast<unsigned short*>(Os + (mi * 16 + g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alpha, f1.y * alpha);
        }
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
        size_t q = row0 + (size_t)(wm * 32 + lr);
        if (q < pp) {
          size_t dstRow = q;
          if constexpr (TR) {
            unsigned u = (unsigned)q, iq = u / (unsigned)np;
            dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
          }
          w9Store16<CS>(t2 + dstRow * C + cBase + c16, *reinterpret_cast<const uint4*>(Os + lr * 64 + c16));
        }
      }
      __syncwarp();
    }
  }
#endif
}

// Wave 23 Pillar 23.1: 512-thread (16 warps/SM), R=256 rows/CTA (+33% warps & +33% weight reuse!),
// branchless 1 cp.async/thr 4x8KB Ws, kc=0..2 in xa[2][6][4] (48 regs), kc=3..5 live in Xs [49152..98304).
template <class PT, bool TR, bool CS = true>
__global__ void __launch_bounds__(512, 1)
triInFused8Reg256_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                       const float* __restrict__ sc, const float* __restrict__ of,
                       const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                       int n, int np, size_t cs, float alpha, const F8* __restrict__ preXn8 = nullptr) {
#if W9_SM89
  constexpr int C = 384, R = 256, NTH = 512, NT = 15, TOTAL_S = NT * 6;
  extern __shared__ __align__(16) unsigned char smem[];  // 98304 B (96 KB <= 99 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=8 (0..7), WN=2 (0..1)
  const size_t pp = (size_t)np * np;
  const size_t row0 = (size_t)blockIdx.x * R;

  unsigned char* Xs = smem;  // [0..98304): 6 kc x (256 rows x 64 B = 16384 B)
  if (preXn8) {
#pragma unroll
    for (int it = 0; it < 12; ++it) {
      int u = tid + it * NTH;
      int r = u / 24, rem = u - r * 24;
      size_t q = row0 + (size_t)r;
      bool real = false; size_t pr = 0;
      if (q < pp) {
        unsigned uq = (unsigned)q, ii = uq / (unsigned)np, jj = uq - ii * (unsigned)np;
        if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
      }
      w9CpAsync16(Xs + (rem >> 2) * 16384 + w9Sw64b(r, (rem & 3) << 4),
                  preXn8 + pr * C + (rem << 4), real);
    }
    w9CpCommit();
    w9CpWait<0>();
  } else {
    float gs[12], go[12];
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
      gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
      go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
    }
    for (int lr = wn; lr < 32; lr += 2) {
      int r = wm * 32 + lr;
      size_t q = row0 + (size_t)r;
      bool real = false; size_t pr = 0;
      if (q < pp) {
        unsigned uq = (unsigned)q, ii = uq / (unsigned)np, jj = uq - ii * (unsigned)np;
        if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
      }
      float v[12], s = 0.f, ss = 0.f;
      if (real) {
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
          ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
        }
      } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) v[k] = 0.f;
      }
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(Xs + kc * 16384 + w9Sw64b(r, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
      }
    }
  }
  __syncthreads();

  uint32_t xa[2][6][4];  // kc=0..2 preloaded (48 regs); kc=3..5 stay live in SMEM [49152..98304)!
  const int aLoc = (wm * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int kc = 0; kc < 3; ++kc) {
      w9Ldsm4(xa[mi][2 * kc],     Xs + kc * 16384 + aLoc + mi * 1024);
      w9Ldsm4(xa[mi][2 * kc + 1], Xs + kc * 16384 + (aLoc ^ 32) + mi * 1024);
    }
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  unsigned char* myEs = smem + 32768 + warp * 1024;  // [32768..49152): 16 warps x 1 KB
  const int wDstOff = w9Sw64b(tid >> 2, (tid & 3) << 4);
  auto issueW = [&](int sIdx, int st) {
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp) + (size_t)sIdx * 8192;
    w9CpAsync16(Wst(st) + wDstOff, src + tid * 16, true);
    w9CpCommit();
  };
  issueW(0, 0);
  issueW(1, 1);
  issueW(2, 2);

  auto maskVal = [&](size_t q) -> float {
    if (q >= pp) return 0.f;
    unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
    if (ii >= (unsigned)n || jj >= (unsigned)n) return 0.f;
    if (!mask) return 1.f;
    size_t pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj);
    return mask[pr];
  };
  float msk[2][2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    size_t qm = row0 + (size_t)((wm * 2 + mi) * 16 + g);
    msk[mi][0] = maskVal(qm);
    msk[mi][1] = maskVal(qm + 8);
  }

  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

#pragma unroll 1
  for (int t = 0; t < NT; ++t) {
    uint32_t acc[2][8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3;
      int rem = TOTAL_S - 1 - sIdx;
      if (rem >= 2)      w9CpWait<2>();
      else if (rem == 1) w9CpWait<1>();
      else               w9CpWait<0>();
      __syncthreads();
      if (sIdx + 3 < TOTAL_S) issueW(sIdx + 3, (sIdx + 3) & 3);
      const unsigned char* Bs = Wst(st);
      if (kc < 3) {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc],     bf0[0], bf0[1]);
            w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc],     bf0[2], bf0[3]);
            w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc + 1], bf1[0], bf1[1]);
            w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf1[2], bf1[3]);
          }
        }
      } else {
        uint32_t af0[2][4], af1[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w9Ldsm4(af0[mi], Xs + kc * 16384 + aLoc + mi * 1024);
          w9Ldsm4(af1[mi], Xs + kc * 16384 + (aLoc ^ 32) + mi * 1024);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma8h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
    }
    if (t < 12) {
      F8* Tw = reinterpret_cast<F8*>(myEs);  // [32 (16 a + 16 b)][32 r] = 1024 B (warp-private!)
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int rOff = mi * 16 + g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = j * 4 + tig;
          float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
          float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
          Tw[chl * 32 + rOff]            = F8((p0.x * alpha) * w9SigmH(q0.x * alpha) * msk[mi][0]);
          Tw[chl * 32 + rOff + 8]        = F8((p1.x * alpha) * w9SigmH(q1.x * alpha) * msk[mi][1]);
          Tw[(16 + chl) * 32 + rOff]     = F8((p0.y * alpha) * w9SigmH(q0.y * alpha) * msk[mi][0]);
          Tw[(16 + chl) * 32 + rOff + 8] = F8((p1.y * alpha) * w9SigmH(q1.y * alpha) * msk[mi][1]);
        }
      }
      __syncwarp();
      size_t q0 = row0 + (size_t)(wm * 32);
      if (lane < 16) {
        size_t base = (size_t)(t * 32 + wn * 16 + lane) * cs + q0;
        if (q0 < cs)      w9Store16<CS>(a + base,      *reinterpret_cast<const uint4*>(Tw + lane * 32));
        if (q0 + 16 < cs) w9Store16<CS>(a + base + 16, *reinterpret_cast<const uint4*>(Tw + lane * 32 + 16));
      } else {
        size_t base = (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + q0;
        if (q0 < cs)      w9Store16<CS>(b + base,      *reinterpret_cast<const uint4*>(Tw + lane * 32));
        if (q0 + 16 < cs) w9Store16<CS>(b + base + 16, *reinterpret_cast<const uint4*>(Tw + lane * 32 + 16));
      }
      __syncwarp();
    } else {
      F8* Os = reinterpret_cast<F8*>(myEs);  // [16 r][64 c] = 1024 B (warp-private, 2 passes!)
      const int cBase = (t - 12) * 128 + wn * 64;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          float2 f0 = __half22float2(w9AsH2(acc[mi][j][0])), f1 = __half22float2(w9AsH2(acc[mi][j][1]));
          *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * alpha, f0.y * alpha);
          *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alpha, f1.y * alpha);
        }
        __syncwarp();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
          size_t q = row0 + (size_t)(wm * 32 + mi * 16 + lr);
          if (q < pp) {
            size_t dstRow = q;
            if constexpr (TR) {
              unsigned u = (unsigned)q, iq = u / (unsigned)np;
              dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
            }
            w9Store16<CS>(t2 + dstRow * C + cBase + c16, *reinterpret_cast<const uint4*>(Os + lr * 64 + c16));
          }
        }
        __syncwarp();
      }
    }
  }
#endif
}

// ============================================================================
// Wave 27 Pillar 27.5: 512-Thread 16-Warp/SM 1x128 BN=256 48-Barrier TriIn (96 KB SMEM, 0 spills!)
//   Fast iq>=n zero-exit, 100% coalesced pair load, xa kc=0..2 preloaded (-50% Xs ldmatrix), 128B coalesced a/b stores!
// ============================================================================
template <class PT, bool TR, bool CS = true>
__global__ void __launch_bounds__(512, 1)
triInFused8_1x128_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                       const float* __restrict__ sc, const float* __restrict__ of,
                       const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                       int n, int np, size_t cs, float alpha, const F8* __restrict__ preXn8) {
#if W9_SM89
  constexpr int C = 384;
  extern __shared__ __align__(16) unsigned char smem[];  // 98304 B (96 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int j0 = (int)blockIdx.x * 128;
  const int iq = (int)blockIdx.y;

  // Padding rows (iq >= n): zero a & b with 128B full cache-line stores and exit immediately!
  if (iq >= n) {
    int seg = tid & 7, cStart = tid >> 3;  // 8*16B=128B, 64 ch/iter x 6 = 384 ch
    int jq = j0 + (seg << 4);
    if (jq < np) {
      uint4 z = make_uint4(0, 0, 0, 0);
      size_t iOff = (size_t)iq * (size_t)np + (size_t)jq;
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        size_t off = (size_t)(it * 64 + cStart) * cs + iOff;
        w9Store16<CS>(a + off, z);
        w9Store16<CS>(b + off, z);
      }
    }
    return;
  }

  // Phase 1: LayerNorm (or preXn8) -> Xs [0..49152) (6 kc x 8192 B)
  if (!TR && preXn8) {
    for (int r = warp; r < 128; r += 16) {
      int jq = j0 + r;
      bool real = (jq < n);
      const F8* src = real ? (preXn8 + ((size_t)iq * (size_t)n + (size_t)jq) * C) : nullptr;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        int kc = c >> 6, ck = c & 63;
        uint32_t pack = real ? *reinterpret_cast<const uint32_t*>(src + c) : 0u;
        *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(r, ck)) = pack;
      }
    }
  } else {
    float sc0[12], of0[12];
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
      sc0[kk * 4 + 0] = s4.x; sc0[kk * 4 + 1] = s4.y; sc0[kk * 4 + 2] = s4.z; sc0[kk * 4 + 3] = s4.w;
      of0[kk * 4 + 0] = o4.x; of0[kk * 4 + 1] = o4.y; of0[kk * 4 + 2] = o4.z; of0[kk * 4 + 3] = o4.w;
    }
    for (int r = warp; r < 128; r += 16) {
      int jq = j0 + r;
      float v[12], s = 0.f, ss = 0.f;
      if (jq < n) {
        size_t pr = TR ? ((size_t)jq * (size_t)n + (size_t)iq) : ((size_t)iq * (size_t)n + (size_t)jq);
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
          ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
        }
      } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) v[k] = 0.f;
      }
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(r, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * sc0[kk * 4 + 0] + of0[kk * 4 + 0]) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * sc0[kk * 4 + 1] + of0[kk * 4 + 1]) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * sc0[kk * 4 + 2] + of0[kk * 4 + 2]) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * sc0[kk * 4 + 3] + of0[kk * 4 + 3]) * XN_SCALE);
      }
    }
  }
  __syncthreads();

  // Phase 2: 16-warp (tSub=2, wm4=4, wn2=2) BN=256 (48 GEMM barriers vs 90!) + xa kc=0..2 preloaded!
  {
    const int tSub = warp >> 3;        // 0..1
    const int wm4  = (warp & 7) >> 1;  // 0..3
    const int wn2  = warp & 1;         // 0..1
    const int aLoc4 = (wm4 * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
    uint32_t xa[2][6][4];  // Preload Xs kc=0..2 (48 regs), freeing smem[0..24576) while kc=3..5 stay in [24576..49152)!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int kc = 0; kc < 3; ++kc) {
        w9Ldsm4(xa[mi][2 * kc],     smem + kc * 8192 + aLoc4 + mi * 1024);
        w9Ldsm4(xa[mi][2 * kc + 1], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
      }
    }
    __syncthreads();

    const int wOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
    auto Wst16 = [&](int s) { return smem + 49152 + s * 16384; };
    auto issuePairW16 = [&](int pIdx, int st) {
      unsigned char* dst = Wst16(st);
      if (pIdx < 42) {
        int tpI = pIdx / 6, kcI = pIdx - tpI * 6;
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(Wp) + (size_t)((2 * tpI) * 6 + kcI) * 8192 + tid * 16;
        w9CpAsync16(dst + wOff0,        src0,         true);
        w9CpAsync16(dst + 8192 + wOff0, src0 + 49152, true);
      } else {
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(Wp) + (size_t)(84 + (pIdx - 42)) * 8192 + tid * 16;
        w9CpAsync16(dst + wOff0, src0, true);
      }
      w9CpCommit();
    };
    issuePairW16(0, 0);
    issuePairW16(1, 1);

    auto maskVal = [&](int jq) -> float {
      if (jq >= n) return 0.f;
      if (!mask) return 1.f;
      size_t pr = TR ? ((size_t)jq * (size_t)n + (size_t)iq) : ((size_t)iq * (size_t)n + (size_t)jq);
      return mask[pr];
    };
    float msk[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int jBase = j0 + wm4 * 32 + mi * 16 + g;
      msk[mi][0] = maskVal(jBase);
      msk[mi][1] = maskVal(jBase + 8);
    }

    const int bn2 = wn2 * 64 + (lane & 7) + ((lane >> 4) << 3);
    const int bBase2 = w9Sw64b(bn2, ((lane >> 3) & 1) << 4);
    const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
    const __half2 alphaH2 = __float2half2_rn(alpha);

#pragma unroll 1
    for (int tp = 0; tp < 7; ++tp) {
      uint32_t acc[2][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int pIdx = tp * 6 + kc, st = pIdx % 3;
        w9CpWait<1>();
        __syncthreads();
        issuePairW16(pIdx + 2, (pIdx + 2) % 3);
        const unsigned char* Bs = Wst16(st) + tSub * 8192;
        if (kc < 3) {
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af0[2][4], af1[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Ldsm4(af0[mi], smem + kc * 8192 + aLoc4 + mi * 1024);
            w9Ldsm4(af1[mi], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
          }
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     af0[mi], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], af0[mi], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     af1[mi], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], af1[mi], bf[2], bf[3]);
            }
          }
        }
      }
      if (tp < 6) {
        F8* Es = reinterpret_cast<F8*>(smem);  // [128 arr: 64 a + 64 b][128 jq] = 16 KB at smem[0..16384)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int sub16 = wm4 * 2 + mi;  // 0..7
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;
            int arrA = tSub * 32 + wn2 * 16 + chl;
            int arrB = 64 + arrA;
            float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
            float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
            int offA = arrA * 128 + ((sub16 ^ (arrA & 7)) << 4);
            int offB = arrB * 128 + ((sub16 ^ (arrB & 7)) << 4);
            Es[offA + g]     = F8((p0.x * alpha) * w9SigmH(q0.x * alpha) * msk[mi][0]);
            Es[offA + g + 8] = F8((p1.x * alpha) * w9SigmH(q1.x * alpha) * msk[mi][1]);
            Es[offB + g]     = F8((p0.y * alpha) * w9SigmH(q0.y * alpha) * msk[mi][0]);
            Es[offB + g + 8] = F8((p1.y * alpha) * w9SigmH(q1.y * alpha) * msk[mi][1]);
          }
        }
        __syncthreads();
        int seg = tid & 7, g64 = tid >> 3;
        int jq = j0 + (seg << 4);
        if (jq < np) {
          size_t off = (size_t)(tp * 64 + g64) * cs + (size_t)iq * (size_t)np + (size_t)jq;
          w9Store16<CS>(a + off, *reinterpret_cast<const uint4*>(Es + g64 * 128 + ((seg ^ (g64 & 7)) << 4)));
          w9Store16<CS>(b + off, *reinterpret_cast<const uint4*>(Es + (64 + g64) * 128 + ((seg ^ ((64 + g64) & 7)) << 4)));
        }
      } else {
        F8* myOs = reinterpret_cast<F8*>(smem + warp * 1024);
        const int cBase = tSub * 128 + wn2 * 64;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9ScalePackE4m3x2(acc[mi][j][0], alphaH2);
            *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9ScalePackE4m3x2(acc[mi][j][1], alphaH2);
          }
          __syncwarp();
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
            int jq = j0 + wm4 * 32 + mi * 16 + lr;
            if (jq < np) {
              size_t dstRow = TR ? ((size_t)jq * (size_t)np + (size_t)iq) : ((size_t)iq * (size_t)np + (size_t)jq);
              w9Store16<CS>(t2 + dstRow * C + cBase + c16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + c16));
            }
          }
          __syncwarp();
        }
      }
    }

    // Tile t = 14 -> t2 cols 256..383
    {
      const int wn4 = tSub * 2 + wn2;  // 0..3
      uint32_t acc14[2][4][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int pIdx = 42 + kc, st = pIdx % 3;
        if (pIdx < 47) w9CpWait<1>();
        else           w9CpWait<0>();
        __syncthreads();
        if (pIdx + 2 < 48) issuePairW16(pIdx + 2, (pIdx + 2) % 3);
        const unsigned char* Bs = Wst16(st);
        if (kc < 3) {
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af0[2][4], af1[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Ldsm4(af0[mi], smem + kc * 8192 + aLoc4 + mi * 1024);
            w9Ldsm4(af1[mi], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
          }
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     af0[mi], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], af0[mi], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     af1[mi], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], af1[mi], bf[2], bf[3]);
            }
          }
        }
      }
      F8* myOs = reinterpret_cast<F8*>(smem + warp * 1024);
      const int cBase = 256 + wn4 * 32;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int col = j * 8 + tig * 2;
          *reinterpret_cast<unsigned short*>(myOs + g * 32 + col)       = w9ScalePackE4m3x2(acc14[mi][j][0], alphaH2);
          *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 32 + col) = w9ScalePackE4m3x2(acc14[mi][j][1], alphaH2);
        }
        __syncwarp();
        int lr = lane >> 1, c16 = (lane & 1) << 4;
        int jq = j0 + wm4 * 32 + mi * 16 + lr;
        if (jq < np) {
          size_t dstRow = TR ? ((size_t)jq * (size_t)np + (size_t)iq) : ((size_t)iq * (size_t)np + (size_t)jq);
          w9Store16<CS>(t2 + dstRow * C + cBase + c16, *reinterpret_cast<const uint4*>(myOs + lr * 32 + c16));
        }
        __syncwarp();
      }
    }
  }
#endif
}

// ============================================================================
// Wave 26 Pillar 26.3 Mode 1: 512-Thread 16-Warp/SM 128x1 Coalesced TriOut+TriIn (96 KB SMEM, 0 spills!)
//   Single-pass 128B prodOut load + 16-warp 2x24KB WpOut + 16-warp (tSub=2, wm4=4, wn2=2) WpIn + 128B coalesced aIn/bIn!
// ============================================================================
template <class PT, bool CS = true, bool T2OUT_U4 = false, bool T2IN_U4 = false>
__global__ void __launch_bounds__(512, 1)
triOutInFused8_128x1_384K(const F8* __restrict__ prodOut, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                          const F8* __restrict__ WpOut, const F8* __restrict__ t2Out, float* __restrict__ pair,
                          const float* __restrict__ mask, const float* __restrict__ inSc, const float* __restrict__ inOf,
                          const F8* __restrict__ WpIn, F8* __restrict__ aIn, F8* __restrict__ bIn, F8* __restrict__ t2In,
                          int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn) {
#if W9_SM89
  constexpr int C = 384, NTH = 512;
  constexpr int OS_STRIDE = 392;
  extern __shared__ __align__(16) unsigned char smem[];  // 100352 B
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int i0 = (int)blockIdx.x * 128;
  const int jq = (int)blockIdx.y;

  // Padding cols (jq >= n): zero aIn & bIn with 128B full cache-line stores and return!
  if (jq >= n) {
    int seg = tid & 7;      // 0..7 -> 8 * 16B = 128B full cache line!
    int cStart = tid >> 3;  // 0..63 -> 64 ch/iter x 6 = 384 channels!
    int iq = i0 + (seg << 4);
    if (iq < np) {
      uint4 z = make_uint4(0, 0, 0, 0);
      size_t jOff = (size_t)jq * np + iq;
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        size_t off = (size_t)(it * 64 + cStart) * cs + jOff;
        w9Store16<CS>(aIn + off, z);
        w9Store16<CS>(bIn + off, z);
      }
    }
    return;
  }

  // Phase 1a + 1b: Single-pass 128B coalesced prodOut [384, jq, i0..i0+127] -> Ps [49152..98304) -> centerNorm -> Xs [0..49152)
  {
    F8* Ps = reinterpret_cast<F8*>(smem + 49152);
#pragma unroll
    for (int it = 0; it < 6; ++it) {
      int u = tid + it * NTH;  // 0..3071
      int c = u >> 3, dc16 = (u & 7) << 4;
      int iq = i0 + dc16;
      bool ok = (iq < np);
      w9CpAsync16(Ps + w9PSw128_16(c, dc16),
                  prodOut + (size_t)c * cs + (size_t)jq * np + (ok ? iq : 0), ok);
    }
    w9CpCommit();
    float cs0[12], co0[12];
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
      cs0[kk * 4 + 0] = s4.x; cs0[kk * 4 + 1] = s4.y; cs0[kk * 4 + 2] = s4.z; cs0[kk * 4 + 3] = s4.w;
      co0[kk * 4 + 0] = o4.x; co0[kk * 4 + 1] = o4.y; co0[kk * 4 + 2] = o4.z; co0[kk * 4 + 3] = o4.w;
    }
    w9CpWait<0>();
    __syncthreads();
    for (int di = warp; di < 128; di += 16) {
      float v[12], s = 0.f;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c0 = (lane + 32 * kk) * 4;
        int rSw = di ^ (((c0 >> 2) & 7) << 4);
        const F8* base = Ps + (c0 << 7) + rSw;
        v[kk * 4 + 0] = float(base[0]);
        v[kk * 4 + 1] = float(base[128]);
        v[kk * 4 + 2] = float(base[256]);
        v[kk * 4 + 3] = float(base[384]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
      }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + epsOut);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(di, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * cs0[kk * 4 + 0] + co0[kk * 4 + 0]) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * cs0[kk * 4 + 1] + co0[kk * 4 + 1]) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * cs0[kk * 4 + 2] + co0[kk * 4 + 2]) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * cs0[kk * 4 + 3] + co0[kk * 4 + 3]) * XN_SCALE);
      }
    }
  }
  __syncthreads();

  const int wOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase0 = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  // Phase 1c + 1d -> 2a scoped: WpOut -> 2-half Os -> t2Out gate + pair RMW + inSc/inOf LN -> Xs [0..49152)
  {
    const int wm8 = warp >> 1, wn2 = warp & 1;  // WM=8 (16 rows/wm8), WN=2 (64 cols/wn2 per ch)
    const int aBase8 = w9Sw64b(wm8 * 16 + (lane & 15), (lane >> 4) << 4);
    auto Wst24_3 = [&](int b) { return (b == 0) ? (smem + 49152) : ((b == 1) ? (smem + 73728) : smem); };
    auto issueWo3 = [&](int kc_, int b) {
      unsigned char* dst = Wst24_3(b);
      const unsigned char* base = reinterpret_cast<const unsigned char*>(WpOut) + (size_t)kc_ * 8192 + tid * 16;
      w9CpAsync16(dst + wOff0,         base,             true);
      w9CpAsync16(dst + 8192 + wOff0,  base + 6 * 8192,  true);
      w9CpAsync16(dst + 16384 + wOff0, base + 12 * 8192, true);
      w9CpCommit();
    };
    issueWo3(0, 0);
    issueWo3(1, 1);
    uint32_t xa0[3][2][4];
#pragma unroll
    for (int kc = 0; kc < 3; ++kc) {
      w9Ldsm4(xa0[kc][0], smem + kc * 8192 + aBase8);
      w9Ldsm4(xa0[kc][1], smem + kc * 8192 + (aBase8 ^ 32));
    }
    __syncthreads();
    issueWo3(2, 2);

    uint32_t accOut[24][2] = {};
    auto runWoStepReg = [&](const uint32_t (&a0)[4], const uint32_t (&a1)[4], const unsigned char* Bs3) {
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn2 * 4 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     a0, bf[0], bf[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], a0, bf[2], bf[3]);
          w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     a1, bf[0], bf[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], a1, bf[2], bf[3]);
        }
      }
    };
    auto runWoStepSmem = [&](const unsigned char* As, const unsigned char* Bs3) {
      uint32_t af[4];
      w9Ldsm4(af, As + aBase8);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn2 * 4 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af, bf[0], bf[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af, bf[2], bf[3]);
        }
      }
      w9Ldsm4(af, As + (aBase8 ^ 32));
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn2 * 4 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af, bf[0], bf[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af, bf[2], bf[3]);
        }
      }
    };
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      if (kc == 0)     w9CpWait<2>();
      else if (kc < 5) w9CpWait<1>();
      else             w9CpWait<0>();
      __syncthreads();
      if (kc >= 1 && kc + 2 < 6) issueWo3(kc + 2, (kc + 2) % 3);
      const unsigned char* Bs3 = Wst24_3(kc % 3);
      if (kc == 0)      runWoStepReg(xa0[0][0], xa0[0][1], Bs3);
      else if (kc == 1) runWoStepReg(xa0[1][0], xa0[1][1], Bs3);
      else if (kc == 2) runWoStepReg(xa0[2][0], xa0[2][1], Bs3);
      else              runWoStepSmem(smem + kc * 8192, Bs3);
    }
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem + 49152);  // 64 rows x OS_STRIDE half
#pragma unroll 1
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm8 >> 2) == halfB) {
        int rBaseH = (wm8 & 3) * 16;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn2 * 64 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * OS_STRIDE + col)     = accOut[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * OS_STRIDE + col) = accOut[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 64; r += 16) {
        int rFull = halfB * 64 + r;
        int iq = i0 + rFull;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n) {
          size_t padRow = (size_t)iq * np + jq;
          size_t prRow  = (size_t)iq * n + jq;
          const F8* t2p = t2Out + padRow * (T2OUT_U4 ? 192 : C);
          const half* dp = Os + r * OS_STRIDE;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              if constexpr (T2OUT_U4) {
                uint16_t gq16 = __ldg(reinterpret_cast<const uint16_t*>(t2p + (c >> 1)));
                const float scU4 = alphaOut * (1.f / 15.f);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * (scU4 * (float)(gq16 & 0xFu)),
                                              x0.y + y0.y * (scU4 * (float)((gq16 >> 4) & 0xFu)));
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * (scU4 * (float)((gq16 >> 8) & 0xFu)),
                                              x1.y + y1.y * (scU4 * (float)(gq16 >> 12)));
              } else {
                uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
                __nv_fp8x4_e4m3 g4; g4.__x = gq;
                float4 gf = float4(g4);
                pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
                pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              }
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              if constexpr (T2OUT_U4) {
                uint16_t gq16 = __ldg(reinterpret_cast<const uint16_t*>(t2p + (c >> 1)));
                const float scU4 = alphaOut * (1.f / 15.f);
                pv.x += y0.x * (scU4 * (float)(gq16 & 0xFu));
                pv.y += y0.y * (scU4 * (float)((gq16 >> 4) & 0xFu));
                pv.z += y1.x * (scU4 * (float)((gq16 >> 8) & 0xFu));
                pv.w += y1.y * (scU4 * (float)(gq16 >> 12));
              } else {
                uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
                __nv_fp8x4_e4m3 g4; g4.__x = gq;
                float4 gf = float4(g4);
                pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
                pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              }
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(inSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(inOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2b: 16-warp (tSub=2, wm4=4, wn2=2) WpIn GEMM -> 128B coalesced aIn/bIn + 2-op t2In!
  {
    const int tSub = warp >> 3;        // 0..1
    const int wm4  = (warp & 7) >> 1;  // 0..3
    const int wn2  = warp & 1;         // 0..1
    const int aLoc4 = (wm4 * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
    uint32_t xa[2][4][4];  // Preload Xs kc=0..1 (32 regs), freeing smem[0..16384)!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        w9Ldsm4(xa[mi][2 * kc],     smem + kc * 8192 + aLoc4 + mi * 1024);
        w9Ldsm4(xa[mi][2 * kc + 1], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
      }
    }
    __syncthreads();

    auto maskVal = [&](int iq) -> float {
      if (iq >= n) return 0.f;
      return mask ? mask[(size_t)iq * n + jq] : 1.f;
    };
    float msk[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int iBase = i0 + wm4 * 32 + mi * 16 + g;
      msk[mi][0] = maskVal(iBase);
      msk[mi][1] = maskVal(iBase + 8);
    }

    const int bn2 = wn2 * 64 + (lane & 7) + ((lane >> 4) << 3);
    const int bBase2 = w9Sw64b(bn2, ((lane >> 3) & 1) << 4);
    const __half2 alphaInH2 = __float2half2_rn(alphaIn);

    auto Wst16 = [&](int s) { return smem + 49152 + s * 16384; };  // [49152..98304): 3-stage x 16 KB
    auto issuePairW16 = [&](int tpI, int kcI, int st) {
      unsigned char* dst = Wst16(st);
      if (tpI < 7) {
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(WpIn) + (size_t)((2 * tpI) * 6 + kcI) * 8192 + tid * 16;
        w9CpAsync16(dst + wOff0,        src0,         true);
        w9CpAsync16(dst + 8192 + wOff0, src0 + 49152, true);
      } else {
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(WpIn) + (size_t)(84 + kcI) * 8192 + tid * 16;
        w9CpAsync16(dst + wOff0, src0, true);
      }
      w9CpCommit();
    };
    issuePairW16(0, 0, 0);
    issuePairW16(0, 1, 1);

#pragma unroll 1
    for (int tp = 0; tp < 7; ++tp) {
      uint32_t acc[2][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        const int st = kc % 3;
        w9CpWait<1>();
        __syncthreads();
        issuePairW16((kc < 4) ? tp : (tp + 1), (kc < 4) ? (kc + 2) : (kc - 4), (kc + 2) % 3);
        const unsigned char* Bs = Wst16(st) + tSub * 8192;
        if (kc < 2) {
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], smem + kc * 8192 + aLoc4 + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
        }
      }
      if (tp < 6) {
        F8* Es = reinterpret_cast<F8*>(smem);  // [128 arr: 64 aIn + 64 bIn][128 iq] = 16 KB at smem[0..16384)
        unsigned char* EsU8 = smem;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int sub16 = wm4 * 2 + mi;  // 0..7
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;   // 0..15
            int arrA = tSub * 32 + wn2 * 16 + chl;  // 0..63
            int arrB = 64 + arrA;                   // 64..127
            float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
            float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
            unsigned short e0 = w9F2ToE4m3((p0.x * alphaIn) * w9SigmH(q0.x * alphaIn) * msk[mi][0],
                                            (p0.y * alphaIn) * w9SigmH(q0.y * alphaIn) * msk[mi][0]);
            unsigned short e1 = w9F2ToE4m3((p1.x * alphaIn) * w9SigmH(q1.x * alphaIn) * msk[mi][1],
                                            (p1.y * alphaIn) * w9SigmH(q1.y * alphaIn) * msk[mi][1]);
            int offA = arrA * 128 + ((sub16 ^ (arrA & 7)) << 4);
            int offB = arrB * 128 + ((sub16 ^ (arrB & 7)) << 4);
            EsU8[offA + g]     = (unsigned char)(e0 & 0xFFu);
            EsU8[offB + g]     = (unsigned char)(e0 >> 8);
            EsU8[offA + g + 8] = (unsigned char)(e1 & 0xFFu);
            EsU8[offB + g + 8] = (unsigned char)(e1 >> 8);
          }
        }
        asm volatile("bar.sync %0, 256;" :: "r"(tSub + 1) : "memory");
        int localTid = tid & 255;
        int seg = localTid & 7;      // 0..7 -> 8 * 16B = 128B full cache line!
        int g32 = localTid >> 3;     // 0..31 -> 32 channels per tSub!
        int arrOff = tSub * 32 + g32;
        int iq = i0 + (seg << 4);
        if (iq < np) {
          size_t off = (size_t)(tp * 64 + arrOff) * cs + (size_t)jq * np + iq;
          w9Store16<CS>(aIn + off, *reinterpret_cast<const uint4*>(Es + arrOff * 128 + ((seg ^ (arrOff & 7)) << 4)));
          w9Store16<CS>(bIn + off, *reinterpret_cast<const uint4*>(Es + (64 + arrOff) * 128 + ((seg ^ ((64 + arrOff) & 7)) << 4)));
        }
      } else {
        const int cBase = tSub * 128 + wn2 * 64;
        if constexpr (T2IN_U4) {
          unsigned char* myOs = smem + warp * 512;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int col = j * 8 + tig * 2;
              myOs[g * 32 + (col >> 1)]       = w9PackGateU4x2(acc[mi][j][0], alphaInH2);
              myOs[(g + 8) * 32 + (col >> 1)] = w9PackGateU4x2(acc[mi][j][1], alphaInH2);
            }
            __syncwarp();
            int lr = lane >> 1, b16 = (lane & 1) << 4;
            int iq = i0 + wm4 * 32 + mi * 16 + lr;
            if (iq < np) {
              w9Store16<CS>(t2In + ((size_t)iq * np + jq) * 192 + (cBase >> 1) + b16,
                            *reinterpret_cast<const uint4*>(myOs + lr * 32 + b16));
            }
            __syncwarp();
          }
        } else {
          F8* myOs = reinterpret_cast<F8*>(smem + warp * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int col = j * 8 + tig * 2;
              *reinterpret_cast<unsigned short*>(myOs + w9SwEmit64(g, col))     = w9ScalePackE4m3x2(acc[mi][j][0], alphaInH2);
              *reinterpret_cast<unsigned short*>(myOs + w9SwEmit64(g + 8, col)) = w9ScalePackE4m3x2(acc[mi][j][1], alphaInH2);
            }
            __syncwarp();
#pragma unroll
            for (int it = 0; it < 2; ++it) {
              int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
              int iq = i0 + wm4 * 32 + mi * 16 + lr;
              if (iq < np) {
                w9Store16<CS>(t2In + ((size_t)iq * np + jq) * C + cBase + c16,
                              *reinterpret_cast<const uint4*>(myOs + w9SwEmit64(lr, c16)));
              }
            }
            __syncwarp();
          }
        }
      }
    }

    // Tile t = 14 -> t2In cols 256..383: all 16 warps (wm4=0..3, wn4=tSub*2+wn2=0..3 -> 32 cols/warp) reuse live xa!
    {
      const int wn4 = tSub * 2 + wn2;  // 0..3
      uint32_t acc14[2][4][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        const int st = kc % 3;
        if (kc < 5) w9CpWait<1>();
        else        w9CpWait<0>();
        __syncthreads();
        if (kc < 4) issuePairW16(7, kc + 2, (kc + 2) % 3);
        const unsigned char* Bs = Wst16(st);
        if (kc < 2) {
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], smem + kc * 8192 + aLoc4 + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
        }
      }
      const int cBase = 256 + wn4 * 32;
      if constexpr (T2IN_U4) {
        unsigned char* myOs = smem + warp * 256;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int col = j * 8 + tig * 2;
            myOs[g * 16 + (col >> 1)]       = w9PackGateU4x2(acc14[mi][j][0], alphaInH2);
            myOs[(g + 8) * 16 + (col >> 1)] = w9PackGateU4x2(acc14[mi][j][1], alphaInH2);
          }
          __syncwarp();
          if (lane < 16) {
            int iq = i0 + wm4 * 32 + mi * 16 + lane;
            if (iq < np) {
              w9Store16<CS>(t2In + ((size_t)iq * np + jq) * 192 + (cBase >> 1),
                            *reinterpret_cast<const uint4*>(myOs + lane * 16));
            }
          }
          __syncwarp();
        }
      } else {
        F8* myOs = reinterpret_cast<F8*>(smem + warp * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<unsigned short*>(myOs + g * 32 + col)       = w9ScalePackE4m3x2(acc14[mi][j][0], alphaInH2);
            *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 32 + col) = w9ScalePackE4m3x2(acc14[mi][j][1], alphaInH2);
          }
          __syncwarp();
          int lr = lane >> 1, c16 = (lane & 1) << 4;
          int iq = i0 + wm4 * 32 + mi * 16 + lr;
          if (iq < np) {
            w9Store16<CS>(t2In + ((size_t)iq * np + jq) * C + cBase + c16, *reinterpret_cast<const uint4*>(myOs + lr * 32 + c16));
          }
          __syncwarp();
        }
      }
    }
  }
#endif
}

template <class PT, bool CS = true>
__global__ void __launch_bounds__(384, 1)
triOutInFused8_64x3_384K(const F8* __restrict__ prodOut, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                         const F8* __restrict__ WpOut, const F8* __restrict__ t2Out, float* __restrict__ pair,
                         const float* __restrict__ mask, const float* __restrict__ inSc, const float* __restrict__ inOf,
                         const F8* __restrict__ WpIn, F8* __restrict__ aIn, F8* __restrict__ bIn, F8* __restrict__ t2In,
                         int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn) {
#if W9_SM89
  constexpr int C = 384, NTH = 384;
  extern __shared__ __align__(16) unsigned char smem[];  // 98304 B (96 KB <= 99 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=6 (0..5), WN=2 (0..1)
  const int i0 = (int)blockIdx.x * 64;
  const int j0 = (int)blockIdx.y * 3;

  // Phase 1a + 1b: 3-strip streaming of p8_T [384, np_j, np_i] into Ps [0..24576) -> centerNorm -> Xs [24576..98304) (or [27648..101376))
  F8* Ps = reinterpret_cast<F8*>(smem);
  unsigned char* Xs = smem + 24576;
  {
    float cs0[12], co0[12];
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
      cs0[kk * 4 + 0] = s4.x; cs0[kk * 4 + 1] = s4.y; cs0[kk * 4 + 2] = s4.z; cs0[kk * 4 + 3] = s4.w;
      co0[kk * 4 + 0] = o4.x; co0[kk * 4 + 1] = o4.y; co0[kk * 4 + 2] = o4.z; co0[kk * 4 + 3] = o4.w;
    }
#pragma unroll 1
    for (int dj = 0; dj < 3; ++dj) {
      if (dj > 0) __syncthreads();
      int jq = j0 + dj;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int u = tid + it * NTH;
        int c = u >> 2, dc16 = (u & 3) << 4;
        int iq = i0 + dc16;
        bool ok = (jq < n) && (iq < np);
        w9CpAsync16(Ps + w9PSw64_16(c, dc16),
                    prodOut + (size_t)c * cs + (size_t)(ok ? jq : 0) * np + (ok ? iq : 0), ok);
      }
      w9CpCommit();
      w9CpWait<0>();
      __syncthreads();
      for (int di = warp; di < 64; di += 12) {
        int rFull = dj * 64 + di;
        float v[12], s = 0.f;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c0 = (lane + 32 * kk) * 4;
          int rSw = di ^ (((c0 >> 2) & 3) << 4);
          const F8* base = Ps + (c0 << 6) + rSw;
          v[kk * 4 + 0] = float(base[0]);
          v[kk * 4 + 1] = float(base[64]);
          v[kk * 4 + 2] = float(base[128]);
          v[kk * 4 + 3] = float(base[192]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
        }
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        float mean = s / C, q = 0.f;
#pragma unroll
        for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
        float inv = rsqrtf(q / C + epsOut);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(Xs + kc * 12288 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * cs0[kk * 4 + 0] + co0[kk * 4 + 0]) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * cs0[kk * 4 + 1] + co0[kk * 4 + 1]) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * cs0[kk * 4 + 2] + co0[kk * 4 + 2]) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * cs0[kk * 4 + 3] + co0[kk * 4 + 3]) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  const int wDstOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int wDstOff1 = w9Sw64b((tid + 384) >> 2, (tid & 3) << 4);
  const int aLoc = (wm * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  // Phase 1c + 1d -> 2a scoped so accOut[2][24][2] (96 regs) dies before Phase 2b xa[2][8][4]!
  {
    auto issueOutW = [&](int sIdx, int st) {
      unsigned char* dst = Wst(st);
      const unsigned char* src = reinterpret_cast<const unsigned char*>(WpOut) + (size_t)sIdx * 8192;
      w9CpAsync16(dst + wDstOff0, src + tid * 16, true);
      if (tid < 128) w9CpAsync16(dst + wDstOff1, src + (tid + 384) * 16, true);
      w9CpCommit();
    };
    issueOutW(0, 0);
    issueOutW(1, 1);

    uint32_t accOut[2][24][2] = {};
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx % 3;
        if (sIdx < 17) w9CpWait<1>();
        else           w9CpWait<0>();
        __syncthreads();
        if (sIdx + 2 < 18) issueOutW(sIdx + 2, (sIdx + 2) % 3);
        const unsigned char* Bs = Wst(st);
        uint32_t af0[2][4], af1[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w9Ldsm4(af0[mi], Xs + kc * 12288 + aLoc + mi * 1024);
          w9Ldsm4(af1[mi], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
    }
    __syncthreads();

    // Phase 1d -> 2a: 6-strip Os [0..24576) (32 rows x 384 half) -> gate t2Out + RMW pair + LN -> Xs [24576..98304)
    half* Os = reinterpret_cast<half*>(smem);
#pragma unroll 1
    for (int strip = 0; strip < 6; ++strip) {
      if (strip > 0) __syncthreads();
      if (wm == strip) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rBaseH = mi * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = accOut[mi][ch * 8 + j][0];
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = accOut[mi][ch * 8 + j][1];
            }
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 32; r += 12) {
        int rFull = strip * 32 + r;
        int dj = rFull >> 6, di = rFull & 63;
        int iq = i0 + di, jq = j0 + dj;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n && jq < n) {
          size_t padRow = (size_t)iq * np + jq;
          size_t prRow  = (size_t)iq * n + jq;
          const F8* t2p = t2Out + padRow * C;
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
              pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
              pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(inSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(inOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(Xs + kc * 12288 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2b: Preload kc=0..2 (BN256) or 0..3 into xa, keep remaining kc in SMEM, run incoming triIn!
  uint32_t xa[2][6][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int kc = 0; kc < 3; ++kc) {
      w9Ldsm4(xa[mi][2 * kc],     Xs + kc * 12288 + aLoc + mi * 1024);
      w9Ldsm4(xa[mi][2 * kc + 1], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
    }
  }
  __syncthreads();

  const int djW = wm >> 1, jqW = j0 + djW, iqBase = i0 + (wm & 1) * 32;
  auto maskVal = [&](int iq) -> float {
    if (iq >= n || jqW >= n) return 0.f;
    return mask ? mask[(size_t)iq * n + jqW] : 1.f;
  };

  auto Wst16 = [&](int s) { return smem + s * 16384; };
  unsigned char* myEs = smem + 49152 + warp * 1024;  // [49152..61440): 12 warps x 1 KB (disjoint from Xs kc=3..5!)

  auto emitTriInTile = [&](int tTile, uint32_t (&acc)[2][8][2]) {
    if (tTile < 12) {
      F8* Tw = reinterpret_cast<F8*>(myEs);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int rOff = mi * 16 + g;
        float m0 = maskVal(iqBase + mi * 16 + g), m1 = maskVal(iqBase + mi * 16 + g + 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = j * 4 + tig;
          float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
          float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
          Tw[chl * 32 + rOff]            = F8((p0.x * alphaIn) * w9SigmH(q0.x * alphaIn) * m0);
          Tw[chl * 32 + rOff + 8]        = F8((p1.x * alphaIn) * w9SigmH(q1.x * alphaIn) * m1);
          Tw[(16 + chl) * 32 + rOff]     = F8((p0.y * alphaIn) * w9SigmH(q0.y * alphaIn) * m0);
          Tw[(16 + chl) * 32 + rOff + 8] = F8((p1.y * alphaIn) * w9SigmH(q1.y * alphaIn) * m1);
        }
      }
      __syncwarp();
      if (jqW < np && iqBase < np) {
        size_t jOff = (size_t)jqW * np + iqBase;
        if (lane < 16) {
          size_t off = (size_t)(tTile * 32 + wn * 16 + lane) * cs + jOff;
          w9Store16<CS>(aIn + off, *reinterpret_cast<const uint4*>(Tw + lane * 32));
          if (iqBase + 16 < np) w9Store16<CS>(aIn + off + 16, *reinterpret_cast<const uint4*>(Tw + lane * 32 + 16));
        } else {
          size_t off = (size_t)(tTile * 32 + wn * 16 + (lane - 16)) * cs + jOff;
          w9Store16<CS>(bIn + off, *reinterpret_cast<const uint4*>(Tw + lane * 32));
          if (iqBase + 16 < np) w9Store16<CS>(bIn + off + 16, *reinterpret_cast<const uint4*>(Tw + lane * 32 + 16));
        }
      }
      __syncwarp();
    } else {
      F8* Os = reinterpret_cast<F8*>(myEs);
      const int cBase = (tTile - 12) * 128 + wn * 64;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          float2 f0 = __half22float2(w9AsH2(acc[mi][j][0])), f1 = __half22float2(w9AsH2(acc[mi][j][1]));
          *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * alphaIn, f0.y * alphaIn);
          *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alphaIn, f1.y * alphaIn);
        }
        __syncwarp();
        if (jqW < np) {
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
            int iq = iqBase + mi * 16 + lr;
            if (iq < np)
              w9Store16<CS>(t2In + ((size_t)iq * np + jqW) * C + cBase + c16, *reinterpret_cast<const uint4*>(Os + lr * 64 + c16));
          }
        }
        __syncwarp();
      }
    }
  };

  auto issuePairW = [&](int pIdx, int st) {
    unsigned char* dst = Wst16(st);
    const int wDst0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
    const int u1 = tid + 384;
    const int wDst1 = (u1 >> 9) * 8192 + w9Sw64b((u1 & 511) >> 2, (u1 & 3) << 4);
    const int in2 = tid + 256;
    const int wDst2 = 8192 + w9Sw64b(in2 >> 2, (in2 & 3) << 4);
    if (pIdx < 42) {
      int tpI = pIdx / 6, kcI = pIdx - tpI * 6;
      const unsigned char* src0 = reinterpret_cast<const unsigned char*>(WpIn) + (size_t)((2 * tpI) * 6 + kcI) * 8192;
      const unsigned char* src1 = src0 + 49152;
      w9CpAsync16(dst + wDst0, src0 + tid * 16, true);
      w9CpAsync16(dst + wDst1, (tid < 128) ? (src0 + (tid + 384) * 16) : (src1 + (tid - 128) * 16), true);
      if (tid < 256) w9CpAsync16(dst + wDst2, src1 + (tid + 256) * 16, true);
    } else {
      const unsigned char* src0 = reinterpret_cast<const unsigned char*>(WpIn) + (size_t)(84 + (pIdx - 42)) * 8192;
      w9CpAsync16(dst + wDst0, src0 + tid * 16, true);
      if (tid < 128) w9CpAsync16(dst + wDst1, src0 + (tid + 384) * 16, true);
    }
    w9CpCommit();
  };
  issuePairW(0, 0);
  issuePairW(1, 1);

#pragma unroll 1
  for (int tp = 0; tp < 7; ++tp) {
    uint32_t acc0[2][8][2] = {}, acc1[2][8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int pIdx = tp * 6 + kc, st = pIdx % 3;
      w9CpWait<1>();
      __syncthreads();
      issuePairW(pIdx + 2, (pIdx + 2) % 3);
      const unsigned char* Bs0 = Wst16(st);
      const unsigned char* Bs1 = Bs0 + 8192;
      if (kc < 3) {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs0 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs0 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
          }
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs1 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs1 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
          }
        }
      } else {
        uint32_t af[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], Xs + kc * 12288 + aLoc + mi * 1024);
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs0 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs1 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs0 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs1 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
    }
    emitTriInTile(2 * tp,     acc0);
    emitTriInTile(2 * tp + 1, acc1);
  }
  {
    uint32_t accTail[2][8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int pIdx = 42 + kc, st = pIdx % 3;
      if (pIdx + 1 < 48) w9CpWait<1>();
      else               w9CpWait<0>();
      __syncthreads();
      if (pIdx + 2 < 48) issuePairW(pIdx + 2, (pIdx + 2) % 3);
      const unsigned char* Bs = Wst16(st);
      if (kc < 3) {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accTail[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
            w9Mma8h(accTail[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accTail[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
            w9Mma8h(accTail[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
          }
        }
      } else {
        uint32_t af[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], Xs + kc * 12288 + aLoc + mi * 1024);
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accTail[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(accTail[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accTail[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(accTail[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
    }
    emitTriInTile(14, accTail);
  }
#endif
}

// ============================================================================
// Wave 27 Pillars 27.1 & 27.2: 512-Thread 16-Warp/SM 96 KB 0-Spill 1x128 TriOutGridRowIn & 128x1 GridOutRowColIn!
//   Shared Phase 2b helper w9GridQkvgBias8_128: 16-warp (tSub=2, wm4=4, wn2=2) Wqkvg + 128B coalesced Vt8/bias8,
//   strictly guarded by < NK so odd-64 NK (n=130, 400, 800, 1200) never writes OOB!
// ============================================================================
template <bool CS, bool G4_MODE = false>
__device__ __forceinline__ void
w9GridQkvgBias8_128(unsigned char* smem, const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8,
                    const float* __restrict__ biasInv, F8* __restrict__ Q8, F8* __restrict__ K8,
                    F8* __restrict__ Vt8, F8* __restrict__ G8, F8* __restrict__ bias8,
                    size_t rl, int k0, int n, int NK, int NP_Q, int heads,
                    float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int tSub = warp >> 3;        // 0..1
  const int wm4  = (warp & 7) >> 1;  // 0..3
  const int wn2  = warp & 1;         // 0..1
  const int aLoc4 = (wm4 * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
  uint32_t xa[2][4][4];  // Preload Xs kc=0..1 (32 regs -> <=128 regs, 0 spills!), freeing smem[0..16384)!
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      w9Ldsm4(xa[mi][2 * kc],     smem + kc * 8192 + aLoc4 + mi * 1024);
      w9Ldsm4(xa[mi][2 * kc + 1], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
    }
  }
  __syncthreads();

  const int wOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int bn2 = wn2 * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase2 = w9Sw64b(bn2, ((lane >> 3) & 1) << 4);

  auto emitQKG = [&](int tTile, uint32_t (&acc)[2][8][2], unsigned char* myOs) {
    const int kind = tTile / 3, chunk = tTile - kind * 3;
    const int hBase = chunk * 4 + wn2 * 2;
    const int lr = lane >> 1;
    if (G4_MODE && kind == 3) {
      const __half2 scOutH2 = __float2half2_rn(alphaQkvg);
      const int hSub = lane & 1;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        unsigned char* mOs = myOs + mi * 512;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          mOs[g * 32 + (col >> 1)]       = w9PackGateU4x2(acc[mi][j][0], scOutH2);
          mOs[(g + 8) * 32 + (col >> 1)] = w9PackGateU4x2(acc[mi][j][1], scOutH2);
        }
      }
      __syncwarp();
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int pos = k0 + wm4 * 32 + mi * 16 + lr;
        if (pos < n) {
          w9Store16<CS>(G8 + ((rl * 12 + hBase + hSub) * (size_t)n + (size_t)pos) * 16,
                        *reinterpret_cast<const uint4*>(myOs + mi * 512 + lr * 32 + hSub * 16));
        }
      }
      __syncwarp();
      return;
    }
    F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
    const int seqStride = (kind == 1) ? NK : n;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    const __half2 scOutH2 = __float2half2_rn(scOut);
    const int d16 = (lane & 1) << 4;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<unsigned short*>(myOs + w9SwEmit64(g, col))     = w9ScalePackE4m3x2(acc[mi][j][0], scOutH2);
        *reinterpret_cast<unsigned short*>(myOs + w9SwEmit64(g + 8, col)) = w9ScalePackE4m3x2(acc[mi][j][1], scOutH2);
      }
      __syncwarp();
      int pos = k0 + wm4 * 32 + mi * 16 + lr;
      if (pos < n) {
        w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)seqStride + (size_t)pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + w9SwEmit64(lr, d16)));
        w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)seqStride + (size_t)pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + w9SwEmit64(lr, 32 + d16)));
      } else if (kind == 1 && pos < NK) {
        uint4 z = make_uint4(0, 0, 0, 0);
        w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + (size_t)pos) * 32 + d16, z);
        w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + (size_t)pos) * 32 + d16, z);
      }
      __syncwarp();
    }
  };

  auto emitVtHalf64 = [&](int jHalf, uint32_t (&acc)[2][8][2], unsigned char* VtHalf8K) {
    const __half2 scOutH2 = __float2half2_rn(alphaQkvg);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int sub16 = wm4 * 2 + mi;
      int dc0 = sub16 * 16 + g, dc1 = dc0 + 8;
      int p0 = w9VtPerm64(g), p1 = w9VtPerm64(g + 8);
      bool ok0 = (k0 + dc0 < n), ok1 = (k0 + dc1 < n);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        int j = jHalf * 4 + jj;
        int lch64 = wn2 * 32 + jj * 8 + tig * 2;
        int offA = lch64 * 128 + ((sub16 ^ (lch64 & 7)) << 4);
        int offB = (lch64 + 1) * 128 + ((sub16 ^ ((lch64 + 1) & 7)) << 4);
        if (ok0) {
          unsigned short e0 = w9ScalePackE4m3x2(acc[mi][j][0], scOutH2);
          VtHalf8K[offA + p0] = (unsigned char)(e0 & 0xFF);
          VtHalf8K[offB + p0] = (unsigned char)(e0 >> 8);
        } else { VtHalf8K[offA + p0] = 0; VtHalf8K[offB + p0] = 0; }
        if (ok1) {
          unsigned short e1 = w9ScalePackE4m3x2(acc[mi][j][1], scOutH2);
          VtHalf8K[offA + p1] = (unsigned char)(e1 & 0xFF);
          VtHalf8K[offB + p1] = (unsigned char)(e1 >> 8);
        } else { VtHalf8K[offA + p1] = 0; VtHalf8K[offB + p1] = 0; }
      }
    }
  };
  auto storeVtHalf64 = [&](int chunk, int jHalf, const unsigned char* VtHalf8K) {
    int localTid = tid & 255;
    int seg = localTid & 7, ch0 = localTid >> 3;
    int pos16 = k0 + (seg << 4);
    if (pos16 < NK) {
      const size_t rowBase = rl * 384 + (size_t)chunk * 128 + (size_t)jHalf * 32;
      w9Store16<CS>(Vt8 + (rowBase + ch0)      * (size_t)NK + pos16,
                    *reinterpret_cast<const uint4*>(VtHalf8K + ch0 * 128 + ((seg ^ (ch0 & 7)) << 4)));
      w9Store16<CS>(Vt8 + (rowBase + 64 + ch0) * (size_t)NK + pos16,
                    *reinterpret_cast<const uint4*>(VtHalf8K + (ch0 + 32) * 128 + ((seg ^ ((ch0 + 32) & 7)) << 4)));
    }
  };

  auto Wst16 = [&](int s) { return smem + 49152 + s * 16384; };  // [49152..98304): 3-stage x 16 KB
  auto issuePairGW16 = [&](int tpI, int kcI, int st) {
    unsigned char* dst = Wst16(st);
    if (tpI < 6) {
      const unsigned char* src0 = reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)((2 * tpI) * 6 + kcI) * 8192 + tid * 16;
      w9CpAsync16KeepLast(dst + wOff0,        src0,         true);
      w9CpAsync16KeepLast(dst + 8192 + wOff0, src0 + 49152, true);
    } else if (tpI == 6 && kcI == 0) {
      if (tid < 384) {
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
        int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
        w9CpAsync16KeepLast(dst + blk * 1024 + w9Sw64b(ln, lk), src + tid * 16, true);
      }
    }
    w9CpCommit();
  };
  issuePairGW16(0, 0, 0);
  issuePairGW16(0, 1, 1);

#pragma unroll 1
  for (int tp = 0; tp < 6; ++tp) {
    uint32_t acc[2][8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      const int st = kc % 3;
      w9CpWait<1>();
      __syncthreads();
      const int nTp = (kc < 4) ? tp : (tp + 1);
      const int nKc = (kc < 4) ? (kc + 2) : (kc - 4);
      if (nTp < 6 || (nTp == 6 && nKc == 0)) issuePairGW16(nTp, nKc, (kc + 2) % 3);
      else                                   w9CpCommit();
      if (kc == 0 && tp == 4) {
        storeVtHalf64(tSub, 1, smem + tSub * 8192);
      } else if (kc == 0 && tp == 5 && tSub == 0) {
        storeVtHalf64(2, 1, smem);
      }
      const unsigned char* Bs = Wst16(st) + tSub * 8192;
      if (kc < 2) {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
            w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
            w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
          }
        }
      } else {
        uint32_t af[4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w9Ldsm4(af, smem + kc * 8192 + aLoc4 + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
            w9Mma8h(acc[mi][2 * nj],     af, bf[0], bf[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af, bf[2], bf[3]);
          }
          w9Ldsm4(af, smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
            w9Mma8h(acc[mi][2 * nj],     af, bf[0], bf[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af, bf[2], bf[3]);
          }
        }
      }
    }
    if (tp == 3) {
      unsigned char* myVt8K = smem + tSub * 8192;
      emitVtHalf64(0, acc, myVt8K);
      asm volatile("bar.sync %0, 256;" :: "r"(tSub + 1) : "memory");
      storeVtHalf64(tSub, 0, myVt8K);
      asm volatile("bar.sync %0, 256;" :: "r"(tSub + 1) : "memory");
      emitVtHalf64(1, acc, myVt8K);
    } else if (tp == 4) {
      if (tSub == 1) {
        emitQKG(9, acc, smem + 8192 + (warp - 8) * 1024);
      } else {
        emitVtHalf64(0, acc, smem);
        asm volatile("bar.sync 1, 256;" ::: "memory");
        storeVtHalf64(2, 0, smem);
        asm volatile("bar.sync 1, 256;" ::: "memory");
        emitVtHalf64(1, acc, smem);
      }
    } else {
      emitQKG(2 * tp + tSub, acc, smem + warp * 1024);
    }
  }

  // Bias8 Epilogue: Wbias8 in Wst16(0) (6 KB), split mi=tSub across all 16 warps -> 128B coalesced bias8 stores!
  w9CpWait<0>();
  __syncthreads();
  const unsigned char* Wb = Wst16(0);
  const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  uint32_t bh[2] = {};
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    uint32_t bf[4];
    w9Ldsm4(bf, Wb + kc * 1024 + bBaseBias);
    uint32_t b0 = wn2 ? bf[2] : bf[0], b1 = wn2 ? bf[3] : bf[1];
    if (kc < 2) {
      if (tSub == 0) w9Mma8h(bh, xa[0][2 * kc], b0, b1);
      else           w9Mma8h(bh, xa[1][2 * kc], b0, b1);
    } else {
      uint32_t af[4];
      w9Ldsm4(af, smem + kc * 8192 + aLoc4 + tSub * 1024);
      w9Mma8h(bh, af, b0, b1);
    }
    w9Ldsm4(bf, Wb + kc * 1024 + (bBaseBias ^ 32));
    b0 = wn2 ? bf[2] : bf[0]; b1 = wn2 ? bf[3] : bf[1];
    if (kc < 2) {
      if (tSub == 0) w9Mma8h(bh, xa[0][2 * kc + 1], b0, b1);
      else           w9Mma8h(bh, xa[1][2 * kc + 1], b0, b1);
    } else {
      uint32_t af[4];
      w9Ldsm4(af, smem + kc * 8192 + (aLoc4 ^ 32) + tSub * 1024);
      w9Mma8h(bh, af, b0, b1);
    }
  }
  const float2 b01 = __half22float2(w9AsH2(bh[0]));
  const float2 b23 = __half22float2(w9AsH2(bh[1]));
  const float bacc[4] = { b01.x, b01.y, b23.x, b23.y };
  const float kLog = W9_LOG2E / XN_SCALE;
  const int h = wn2 * 8 + tig * 2;
  float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
  unsigned char* BsOut8 = smem;  // [16 heads][128 pos] = 2048 B at smem[0..2048)
  int dc0 = wm4 * 32 + tSub * 16 + g, dc1 = dc0 + 8;
  int d0 = (dc0 & ~15) + w9Perm16(dc0 & 15), d1 = (dc1 & ~15) + w9Perm16(dc1 & 15);
  bool ok0 = (k0 + dc0 < n), ok1 = (k0 + dc1 < n);
  BsOut8[h * 128 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[0] * s0) : (unsigned char)0xFBu;
  BsOut8[(h + 1) * 128 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[1] * s1) : (unsigned char)0xFBu;
  BsOut8[h * 128 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[2] * s0) : (unsigned char)0xFBu;
  BsOut8[(h + 1) * 128 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[3] * s1) : (unsigned char)0xFBu;
  __syncthreads();
  if (tid < heads * 8) {
    int hh = tid >> 3, p16 = (tid & 7) << 4;
    if (k0 + p16 < NK) {
      F8* bDst = bias8 + ((size_t)hh * (size_t)NP_Q + rl) * (size_t)NK + k0 + p16;
      const uint4 bv = *reinterpret_cast<const uint4*>(BsOut8 + hh * 128 + p16);
      if ((size_t)heads * (size_t)NP_Q * (size_t)NK <= (32ull << 20)) w9StKeep16(bDst, bv);
      else                                                            w9Store16<false>(bDst, bv);
    }
  }
#endif
}

template <class PT, bool CS = true, bool G4_MODE = false, bool T2IN_U4 = false>
__global__ void __launch_bounds__(512, 1)
triOutGridRowIn8_1x128_384K(const F8* __restrict__ prodIn, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                            const F8* __restrict__ WpOut, const F8* __restrict__ t2In, float* __restrict__ pair,
                            const float* __restrict__ gSc, const float* __restrict__ gOf,
                            const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                            F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                            F8* __restrict__ bias8, int n, int np, int NK, int NP_Q, int heads, size_t cs,
                            float alphaOut, float epsOut, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, NTH = 512;
  constexpr int OS_STRIDE = 392;
  extern __shared__ __align__(16) unsigned char smem[];  // 100352 B
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int k0 = (int)blockIdx.x * 128;
  const int iq = (int)blockIdx.y;

  // Phase 1a + 1b: Single-pass 128B coalesced prodIn [384, iq, k0..k0+127] -> Ps [49152..98304) -> centerNorm -> Xs [0..49152)
  {
    F8* Ps = reinterpret_cast<F8*>(smem + 49152);
#pragma unroll
    for (int it = 0; it < 6; ++it) {
      int u = tid + it * NTH;
      int c = u >> 3, dc16 = (u & 7) << 4;
      int jq = k0 + dc16;
      bool ok = (jq < np);
      w9CpAsync16First(Ps + w9PSw128_16(c, dc16),
                       prodIn + (size_t)c * cs + (size_t)iq * (size_t)np + (ok ? jq : 0), ok, w9PolicyEvictFirst());
    }
    w9CpCommit();
    float cs0[12], co0[12];
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
      cs0[kk * 4 + 0] = s4.x; cs0[kk * 4 + 1] = s4.y; cs0[kk * 4 + 2] = s4.z; cs0[kk * 4 + 3] = s4.w;
      co0[kk * 4 + 0] = o4.x; co0[kk * 4 + 1] = o4.y; co0[kk * 4 + 2] = o4.z; co0[kk * 4 + 3] = o4.w;
    }
    w9CpWait<0>();
    __syncthreads();
    for (int dc = warp; dc < 128; dc += 16) {
      float v[12], s = 0.f;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c0 = (lane + 32 * kk) * 4;
        int rSw = dc ^ (((c0 >> 2) & 7) << 4);
        const F8* base = Ps + (c0 << 7) + rSw;
        v[kk * 4 + 0] = float(base[0]);
        v[kk * 4 + 1] = float(base[128]);
        v[kk * 4 + 2] = float(base[256]);
        v[kk * 4 + 3] = float(base[384]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
      }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + epsOut);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(dc, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * cs0[kk * 4 + 0] + co0[kk * 4 + 0]) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * cs0[kk * 4 + 1] + co0[kk * 4 + 1]) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * cs0[kk * 4 + 2] + co0[kk * 4 + 2]) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * cs0[kk * 4 + 3] + co0[kk * 4 + 3]) * XN_SCALE);
      }
    }
  }
  __syncthreads();

  // Phase 1c + 1d + 2a scoped: WpOut -> 2-half Os -> t2In gate + pair RMW + gSc/gOf LN -> Xs [0..49152)
  {
    const int wOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
    const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
    const int wm = warp >> 2, wn = warp & 3;
    const int aBase = (wm * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
    auto Wst24 = [&](int b) { return smem + 49152 + b * 24576; };
    auto issueWo3 = [&](int kc_, int b) {
      unsigned char* dst = Wst24(b);
      const unsigned char* base = reinterpret_cast<const unsigned char*>(WpOut) + (size_t)kc_ * 8192 + tid * 16;
      w9CpAsync16KeepLast(dst + wOff0,         base,             true);
      w9CpAsync16KeepLast(dst + 8192 + wOff0,  base + 6 * 8192,  true);
      w9CpAsync16KeepLast(dst + 16384 + wOff0, base + 12 * 8192, true);
      w9CpCommit();
    };
    issueWo3(0, 0);

    uint32_t accOut[2][12][2] = {};
    int buf = 0;
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      w9CpWait<0>();
      __syncthreads();
      if (kc + 1 < 6) issueWo3(kc + 1, buf ^ 1);
      const unsigned char* As = smem + kc * 8192;
      const unsigned char* Bs3 = Wst24(buf);
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], As + aBase + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], As + (aBase ^ 32) + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
      buf ^= 1;
    }
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem + 49152);
#pragma unroll 1
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 1) == halfB) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rBaseH = ((wm & 1) * 2 + mi) * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              int col = ch * 128 + wn * 32 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * OS_STRIDE + col)     = accOut[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * OS_STRIDE + col) = accOut[mi][ch * 4 + j][1];
            }
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 64; r += 16) {
        int rFull = halfB * 64 + r;
        int jq = k0 + rFull;
        float v[12], s = 0.f, ss = 0.f;
        if (jq < n) {
          size_t padRow = (size_t)iq * (size_t)np + (size_t)jq;
          size_t prRow  = (size_t)iq * (size_t)n  + (size_t)jq;
          const F8* t2p = t2In + padRow * (T2IN_U4 ? 192 : C);
          const half* dp = Os + r * OS_STRIDE;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              if constexpr (T2IN_U4) {
                uint16_t gq16 = __ldg(reinterpret_cast<const uint16_t*>(t2p + (c >> 1)));
                const float scU4 = alphaOut * (1.f / 15.f);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * (scU4 * (float)(gq16 & 0xFu)),
                                              x0.y + y0.y * (scU4 * (float)((gq16 >> 4) & 0xFu)));
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * (scU4 * (float)((gq16 >> 8) & 0xFu)),
                                              x1.y + y1.y * (scU4 * (float)(gq16 >> 12)));
              } else {
                uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
                __nv_fp8x4_e4m3 g4; g4.__x = gq;
                float4 gf = float4(g4);
                pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
                pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              }
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0f.x; v[kk * 4 + 1] = r0f.y; v[kk * 4 + 2] = r1f.x; v[kk * 4 + 3] = r1f.y;
              s += r0f.x + r0f.y + r1f.x + r1f.y;
              ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              if constexpr (T2IN_U4) {
                uint16_t gq16 = __ldg(reinterpret_cast<const uint16_t*>(t2p + (c >> 1)));
                const float scU4 = alphaOut * (1.f / 15.f);
                pv.x += y0.x * (scU4 * (float)(gq16 & 0xFu));
                pv.y += y0.y * (scU4 * (float)((gq16 >> 4) & 0xFu));
                pv.z += y1.x * (scU4 * (float)((gq16 >> 8) & 0xFu));
                pv.w += y1.y * (scU4 * (float)(gq16 >> 12));
              } else {
                uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
                __nv_fp8x4_e4m3 g4; g4.__x = gq;
                float4 gf = float4(g4);
                pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
                pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              }
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  w9GridQkvgBias8_128<CS, G4_MODE>(smem, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
                                   (size_t)iq, k0, n, NK, NP_Q, heads, alphaQkvg, qScaleLog2e);
#endif
}

template <class PT, bool CS = true, bool G4_MODE = false>
__global__ void __launch_bounds__(512, 1)
gridOutRowColIn8_128x1_384K(const F8* __restrict__ g8Row, const F8* __restrict__ Wo, float* __restrict__ pair,
                            const float* __restrict__ gSc, const float* __restrict__ gOf,
                            const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                            F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                            F8* __restrict__ bias8, int n, int NK, int NP_Q, int heads,
                            float alphaOut, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, NTH = 512;
  constexpr int OS_STRIDE = 392;
  extern __shared__ __align__(16) unsigned char smem[];  // 100352 B
  const int jq = (int)blockIdx.z * 8 + (int)blockIdx.x;
  if (jq >= n) return;
  const int k0 = (int)blockIdx.y * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  // Phase 1a + 1b + 2a scoped: g8Row [n_i, 12, n_j, 32] + Wo -> 2-half Os -> pair RMW + LN -> Xs
  {
    const int wOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
    const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
    auto issueG8Row = [&](int it) {
      int u = tid + it * NTH;  // 0..3071
      int d16 = (u & 1) << 4;
      int di = (u >> 1) & 127;
      int h = u >> 8;          // 0..11
      int iq = k0 + di;
      bool ok = (iq < n);
      const F8* src = g8Row + (((size_t)(ok ? iq : 0) * 12 + h) * (size_t)n + (size_t)jq) * 32 + d16;
      int kc = h >> 1, ck = ((h & 1) << 5) | d16;
      w9CpAsync16First(smem + kc * 8192 + w9Sw64b(di, ck), src, ok, w9PolicyEvictFirst());
    };
    const int wm = warp >> 2, wn = warp & 3;
    const int aBase = (wm * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
    auto Wst24 = [&](int b) { return smem + 49152 + b * 24576; };
    auto issueWo3NoCommit = [&](int kc_, int b) {
      unsigned char* dst = Wst24(b);
      const unsigned char* base = reinterpret_cast<const unsigned char*>(Wo) + (size_t)kc_ * 8192 + tid * 16;
      w9CpAsync16KeepLast(dst + wOff0,         base,             true);
      w9CpAsync16KeepLast(dst + 8192 + wOff0,  base + 6 * 8192,  true);
      w9CpAsync16KeepLast(dst + 16384 + wOff0, base + 12 * 8192, true);
    };
    issueG8Row(0);
    issueWo3NoCommit(0, 0);
    w9CpCommit();
#pragma unroll
    for (int it = 1; it < 6; ++it) issueG8Row(it);
    issueWo3NoCommit(1, 1);
    w9CpCommit();

    uint32_t accOut[2][12][2] = {};
    int buf = 0;
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      if (kc == 0) w9CpWait<1>();
      else         w9CpWait<0>();
      __syncthreads();
      if (kc >= 1 && kc + 1 < 6) { issueWo3NoCommit(kc + 1, buf ^ 1); w9CpCommit(); }
      if (kc == 2 || kc == 3) {
        int rP = (kc == 2 ? 0 : 64) + (tid >> 3);
        int ln = tid & 7;
        if (ln < 6 && k0 + rP < n) {
          const char* pBase = reinterpret_cast<const char*>(pair) + (((size_t)(k0 + rP) * (size_t)n + (size_t)jq) * C) * sizeof(PT);
          w9PrefetchL2(pBase + ln * 128);
          if constexpr (sizeof(PT) == 4) w9PrefetchL2(pBase + ln * 128 + 768);
        }
      }
      const unsigned char* As = smem + kc * 8192;
      const unsigned char* Bs3 = Wst24(buf);
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], As + aBase + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], As + (aBase ^ 32) + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
      buf ^= 1;
    }
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem + 49152);
#pragma unroll 1
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 1) == halfB) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rBaseH = ((wm & 1) * 2 + mi) * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              int col = ch * 128 + wn * 32 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * OS_STRIDE + col)     = accOut[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * OS_STRIDE + col) = accOut[mi][ch * 4 + j][1];
            }
          }
        }
      }
      __syncthreads();
#pragma unroll 1
      for (int step = 0; step < 2; ++step) {
        const int rA = warp + step * 32, rB = rA + 16;
        const int rFullA = halfB * 64 + rA, rFullB = halfB * 64 + rB;
        const int iqA = k0 + rFullA, iqB = k0 + rFullB;
        const bool okA = (iqA < n), okB = (iqB < n);
        if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
          uint2 pwA[3], pwB[3];
          __nv_bfloat16* dstA = reinterpret_cast<__nv_bfloat16*>(pair) + ((size_t)iqA * (size_t)n + (size_t)jq) * C;
          __nv_bfloat16* dstB = reinterpret_cast<__nv_bfloat16*>(pair) + ((size_t)iqB * (size_t)n + (size_t)jq) * C;
          if (okA) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) pwA[kk] = *reinterpret_cast<const uint2*>(dstA + (lane + 32 * kk) * 4);
          }
          if (okB) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) pwB[kk] = *reinterpret_cast<const uint2*>(dstB + (lane + 32 * kk) * 4);
          }
          auto finRowBf = [&](int r, int rFull, bool ok, __nv_bfloat16* dst, uint2 (&pw)[3]) {
            float s = 0.f, ss = 0.f;
            if (ok) {
              const half* dp = Os + r * OS_STRIDE;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw[kk]);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
                float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alphaOut, x0.y + y0.y * alphaOut);
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alphaOut, x1.y + y1.y * alphaOut);
                *reinterpret_cast<uint2*>(dst + c) = pw[kk];
                float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
                s += r0f.x + r0f.y + r1f.x + r1f.y;
                ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
              }
            } else {
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) pw[kk] = make_uint2(0u, 0u);
            }
            for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
            float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pw[kk]);
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
              float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
              int kc = c >> 6, ck = c & 63;
              *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
                ((r0f.x - mean) * inv * s4.x + o4.x) * XN_SCALE,
                ((r0f.y - mean) * inv * s4.y + o4.y) * XN_SCALE,
                ((r1f.x - mean) * inv * s4.z + o4.z) * XN_SCALE,
                ((r1f.y - mean) * inv * s4.w + o4.w) * XN_SCALE);
            }
          };
          finRowBf(rA, rFullA, okA, dstA, pwA);
          finRowBf(rB, rFullB, okB, dstB, pwB);
        } else {
          float4 pvA[3], pvB[3];
          float* dstA = pair + ((size_t)iqA * (size_t)n + (size_t)jq) * C;
          float* dstB = pair + ((size_t)iqB * (size_t)n + (size_t)jq) * C;
          if (okA) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) pvA[kk] = *reinterpret_cast<const float4*>(dstA + (lane + 32 * kk) * 4);
          }
          if (okB) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) pvB[kk] = *reinterpret_cast<const float4*>(dstB + (lane + 32 * kk) * 4);
          }
          auto finRowF32 = [&](int r, int rFull, bool ok, float* dst, float4 (&pv)[3]) {
            float v[12], s = 0.f, ss = 0.f;
            if (ok) {
              const half* dp = Os + r * OS_STRIDE;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
                pv[kk].x += y0.x * alphaOut; pv[kk].y += y0.y * alphaOut; pv[kk].z += y1.x * alphaOut; pv[kk].w += y1.y * alphaOut;
                *reinterpret_cast<float4*>(dst + c) = pv[kk];
                v[kk * 4 + 0] = pv[kk].x; v[kk * 4 + 1] = pv[kk].y; v[kk * 4 + 2] = pv[kk].z; v[kk * 4 + 3] = pv[kk].w;
                s += pv[kk].x + pv[kk].y + pv[kk].z + pv[kk].w;
                ss += pv[kk].x * pv[kk].x + pv[kk].y * pv[kk].y + pv[kk].z * pv[kk].z + pv[kk].w * pv[kk].w;
              }
            } else {
#pragma unroll
              for (int k = 0; k < 12; ++k) v[k] = 0.f;
            }
            for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
            float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
              float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
              int kc = c >> 6, ck = c & 63;
              *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
                ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
                ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
                ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
                ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
            }
          };
          finRowF32(rA, rFullA, okA, dstA, pvA);
          finRowF32(rB, rFullB, okB, dstB, pvB);
        }
      }
    }
  }
  __syncthreads();

  w9GridQkvgBias8_128<CS, G4_MODE>(smem, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
                                   (size_t)jq, k0, n, NK, NP_Q, heads, alphaQkvg, qScaleLog2e);
#endif
}

template <class PT, bool CS = true>
__global__ void __launch_bounds__(384, 1)
triOutGridRowIn8_3x64_384K(const F8* __restrict__ prodIn, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                           const F8* __restrict__ WpOut, const F8* __restrict__ t2In, float* __restrict__ pair,
                           const float* __restrict__ gSc, const float* __restrict__ gOf,
                           const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                           F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                           F8* __restrict__ bias8, int n, int np, int NK, int NP_Q, int heads, size_t cs,
                           float alphaOut, float epsOut, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, W = 384, NTH = 384;
  extern __shared__ __align__(16) unsigned char smem[];  // 98304 B (96 KB <= 99 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=6 (0..5), WN=2 (0..1)
  const int k0 = (int)blockIdx.x * 64;
  const int r0 = (int)blockIdx.y * 3;

  // Phase 1a + 1b: 3-strip streaming of prodIn [384, np_i, np_j] into Ps [0..24576) -> centerNorm -> Xs [24576..98304) (or [27648..101376))
  F8* Ps = reinterpret_cast<F8*>(smem);
  unsigned char* Xs = smem + 24576;
  {
    float cs0[12], co0[12];
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
      cs0[kk * 4 + 0] = s4.x; cs0[kk * 4 + 1] = s4.y; cs0[kk * 4 + 2] = s4.z; cs0[kk * 4 + 3] = s4.w;
      co0[kk * 4 + 0] = o4.x; co0[kk * 4 + 1] = o4.y; co0[kk * 4 + 2] = o4.z; co0[kk * 4 + 3] = o4.w;
    }
#pragma unroll 1
    for (int dr = 0; dr < 3; ++dr) {
      if (dr > 0) __syncthreads();
      int iq = r0 + dr;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int u = tid + it * NTH;
        int c = u >> 2, dc16 = (u & 3) << 4;
        int jq = k0 + dc16;
        bool ok = (iq < n) && (jq < np);
        w9CpAsync16(Ps + w9PSw64_16(c, dc16),
                    prodIn + (size_t)c * cs + (size_t)(ok ? iq : 0) * np + (ok ? jq : 0), ok);
      }
      w9CpCommit();
      w9CpWait<0>();
      __syncthreads();
      for (int dc = warp; dc < 64; dc += 12) {
        int rFull = dr * 64 + dc;
        float v[12], s = 0.f;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c0 = (lane + 32 * kk) * 4;
          int rSw = dc ^ (((c0 >> 2) & 3) << 4);
          const F8* base = Ps + (c0 << 6) + rSw;
          v[kk * 4 + 0] = float(base[0]);
          v[kk * 4 + 1] = float(base[64]);
          v[kk * 4 + 2] = float(base[128]);
          v[kk * 4 + 3] = float(base[192]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
        }
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        float mean = s / C, q = 0.f;
#pragma unroll
        for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
        float inv = rsqrtf(q / C + epsOut);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(Xs + kc * 12288 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * cs0[kk * 4 + 0] + co0[kk * 4 + 0]) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * cs0[kk * 4 + 1] + co0[kk * 4 + 1]) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * cs0[kk * 4 + 2] + co0[kk * 4 + 2]) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * cs0[kk * 4 + 3] + co0[kk * 4 + 3]) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  const int wDstOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int wDstOff1 = w9Sw64b((tid + 384) >> 2, (tid & 3) << 4);
  const int aLoc = (wm * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  // Phase 1c + 1d -> 2a scoped so accOut[2][24][2] dies before Phase 2b xa[2][8][4]!
  {
    auto issueOutW = [&](int sIdx, int st) {
      unsigned char* dst = Wst(st);
      const unsigned char* src = reinterpret_cast<const unsigned char*>(WpOut) + (size_t)sIdx * 8192;
      w9CpAsync16(dst + wDstOff0, src + tid * 16, true);
      if (tid < 128) w9CpAsync16(dst + wDstOff1, src + (tid + 384) * 16, true);
      w9CpCommit();
    };
    issueOutW(0, 0);
    issueOutW(1, 1);

    uint32_t accOut[2][24][2] = {};
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx % 3;
        if (sIdx < 17) w9CpWait<1>();
        else           w9CpWait<0>();
        __syncthreads();
        if (sIdx + 2 < 18) issueOutW(sIdx + 2, (sIdx + 2) % 3);
        const unsigned char* Bs = Wst(st);
        uint32_t af0[2][4], af1[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w9Ldsm4(af0[mi], Xs + kc * 12288 + aLoc + mi * 1024);
          w9Ldsm4(af1[mi], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
    }
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem);
#pragma unroll 1
    for (int strip = 0; strip < 6; ++strip) {
      if (strip > 0) __syncthreads();
      if (wm == strip) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rBaseH = mi * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = accOut[mi][ch * 8 + j][0];
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = accOut[mi][ch * 8 + j][1];
            }
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 32; r += 12) {
        int rFull = strip * 32 + r;
        int dr = rFull >> 6, dc = rFull & 63;
        int iq = r0 + dr, jq = k0 + dc;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n && jq < n) {
          size_t padRow = (size_t)iq * np + jq;
          size_t prRow  = (size_t)iq * n + jq;
          const F8* t2p = t2In + padRow * C;
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
              pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0f.x; v[kk * 4 + 1] = r0f.y; v[kk * 4 + 2] = r1f.x; v[kk * 4 + 3] = r1f.y;
              s += r0f.x + r0f.y + r1f.x + r1f.y;
              ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
              pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(Xs + kc * 12288 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2b: Preload kc=0..2 (BN256) or 0..3 into xa, keep remaining kc in SMEM, run gridRow lnQkvgBias8!
  uint32_t xa[2][6][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int kc = 0; kc < 3; ++kc) {
      w9Ldsm4(xa[mi][2 * kc],     Xs + kc * 12288 + aLoc + mi * 1024);
      w9Ldsm4(xa[mi][2 * kc + 1], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
    }
  }
  __syncthreads();

  auto Wst16 = [&](int s) { return smem + s * 16384; };
  unsigned char* myEs = smem + 49152 + warp * 1024;  // [49152..61440): 12 warps x 1 KB (disjoint from Xs kc=3..5!)

  auto emitGridRowTile = [&](int tTile, uint32_t (&acc)[2][8][2]) {
    const int drW = wm >> 1, dcOffW = (wm & 1) * 32;
    const bool rowLive = (r0 + drW) < n;
    const size_t rl = (size_t)(r0 + drW);
    const int kind = tTile / 3, chunk = tTile - kind * 3;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* myVt = myEs;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int dc0 = dcOffW + mi * 16 + g, dc1 = dc0 + 8;
        int p0 = w9VtPerm64(g), p1 = w9VtPerm64(g + 8);
        bool ok0 = rowLive && (k0 + dc0 < n), ok1 = rowLive && (k0 + dc1 < n);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          if (ok0) {
            float2 f0 = __half22float2(w9AsH2(acc[mi][j][0]));
            unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
            myVt[col * 16 + p0]       = (unsigned char)(e0 & 0xFF);
            myVt[(col + 1) * 16 + p0] = (unsigned char)(e0 >> 8);
          } else { myVt[col * 16 + p0] = 0; myVt[(col + 1) * 16 + p0] = 0; }
          if (ok1) {
            float2 f1 = __half22float2(w9AsH2(acc[mi][j][1]));
            unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
            myVt[col * 16 + p1]       = (unsigned char)(e1 & 0xFF);
            myVt[(col + 1) * 16 + p1] = (unsigned char)(e1 >> 8);
          } else { myVt[col * 16 + p1] = 0; myVt[(col + 1) * 16 + p1] = 0; }
        }
        __syncwarp();
        if (rowLive) {
          const size_t rowBase = rl * W + chunk * 128 + wn * 64;
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int ch = it * 32 + lane;
            w9Store16<CS>(Vt8 + (rowBase + ch) * (size_t)NK + k0 + dcOffW + mi * 16,
                          *reinterpret_cast<const uint4*>(myVt + ch * 16));
          }
        }
        __syncwarp();
      }
    } else {
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      const int seqStride = (kind == 1) ? NK : n;
      unsigned char* myOs = myEs;
      const int hBase = chunk * 4 + wn * 2;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          float2 f0 = __half22float2(w9AsH2(acc[mi][j][0])), f1 = __half22float2(w9AsH2(acc[mi][j][1]));
          *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
          *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
        }
        __syncwarp();
        if (rowLive) {
          int pos = k0 + dcOffW + mi * 16 + lr;
          if (pos < n) {
            w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + d16));
            w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + 32 + d16));
          } else if (kind == 1) {
            uint4 z = make_uint4(0, 0, 0, 0);
            w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + pos) * 32 + d16, z);
            w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + pos) * 32 + d16, z);
          }
        }
        __syncwarp();
      }
    }
  };

  auto issuePairGW = [&](int pIdx, int st) {
    unsigned char* dst = Wst16(st);
    const int wDst0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
    const int u1 = tid + 384;
    const int wDst1 = (u1 >> 9) * 8192 + w9Sw64b((u1 & 511) >> 2, (u1 & 3) << 4);
    const int in2 = tid + 256;
    const int wDst2 = 8192 + w9Sw64b(in2 >> 2, (in2 & 3) << 4);
    int tpI = pIdx / 6, kcI = pIdx - tpI * 6;
    const unsigned char* src0 = reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)((2 * tpI) * 6 + kcI) * 8192;
    const unsigned char* src1 = src0 + 49152;
    w9CpAsync16(dst + wDst0, src0 + tid * 16, true);
    w9CpAsync16(dst + wDst1, (tid < 128) ? (src0 + (tid + 384) * 16) : (src1 + (tid - 128) * 16), true);
    if (tid < 256) w9CpAsync16(dst + wDst2, src1 + (tid + 256) * 16, true);
    w9CpCommit();
  };
  issuePairGW(0, 0);
  issuePairGW(1, 1);

#pragma unroll 1
  for (int tp = 0; tp < 6; ++tp) {
    uint32_t acc0[2][8][2] = {}, acc1[2][8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int pIdx = tp * 6 + kc, st = pIdx % 3;
      w9CpWait<1>();
      __syncthreads();
      if (pIdx + 2 < 36) {
        issuePairGW(pIdx + 2, (pIdx + 2) % 3);
      } else if (pIdx + 2 == 36) {
        unsigned char* dst = Wst16(0);
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
        int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
        w9CpAsync16(dst + blk * 1024 + w9Sw64b(ln, lk), src + tid * 16, true);
        w9CpCommit();
      } else w9CpCommit();
      const unsigned char* Bs0 = Wst16(st);
      const unsigned char* Bs1 = Bs0 + 8192;
      if (kc < 3) {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs0 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs0 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
          }
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs1 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs1 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
          }
        }
      } else {
        uint32_t af[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], Xs + kc * 12288 + aLoc + mi * 1024);
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs0 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs1 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs0 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs1 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
    }
    emitGridRowTile(2 * tp,     acc0);
    emitGridRowTile(2 * tp + 1, acc1);
  }
  w9CpWait<0>();
  __syncthreads();
  const unsigned char* Wb = Wst(0);
  const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  float bacc[2][4] = {};
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    uint32_t bf0[4], bf1[4];
    w9Ldsm4(bf0, Wb + kc * 1024 + bBaseBias);
    w9Ldsm4(bf1, Wb + kc * 1024 + (bBaseBias ^ 32));
    uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
    uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
    if (kc < 3) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        w9Mma8f(bacc[mi], xa[mi][2 * kc],     b00, b01);
        w9Mma8f(bacc[mi], xa[mi][2 * kc + 1], b10, b11);
      }
    } else {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        uint32_t af0[4], af1[4];
        w9Ldsm4(af0, Xs + kc * 12288 + aLoc + mi * 1024);
        w9Ldsm4(af1, Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
        w9Mma8f(bacc[mi], af0, b00, b01);
        w9Mma8f(bacc[mi], af1, b10, b11);
      }
    }
  }
  const float kLog = W9_LOG2E / XN_SCALE;
  const int h = wn * 8 + tig * 2;
  const int drW = wm >> 1, dcOffW = (wm & 1) * 32;
  float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
  unsigned char* BsOut8 = smem + 49152;  // [3 rows][16 heads][64 pos] = 3072 B
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int dc0 = dcOffW + mi * 16 + g, dc1 = dc0 + 8;
    int d0 = (dc0 & ~15) + w9Perm16(dc0 & 15), d1 = (dc1 & ~15) + w9Perm16(dc1 & 15);
    bool ok0 = (k0 + dc0 < n), ok1 = (k0 + dc1 < n);
    BsOut8[drW * 1024 + h * 64 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[mi][0] * s0) : (unsigned char)0xFBu;
    BsOut8[drW * 1024 + (h + 1) * 64 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[mi][1] * s1) : (unsigned char)0xFBu;
    BsOut8[drW * 1024 + h * 64 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[mi][2] * s0) : (unsigned char)0xFBu;
    BsOut8[drW * 1024 + (h + 1) * 64 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[mi][3] * s1) : (unsigned char)0xFBu;
  }
  __syncthreads();
  if (tid < 3 * heads * 4) {
    int dr = tid / (heads * 4), rem = tid - dr * heads * 4;
    int hh = rem >> 2, p16 = (rem & 3) << 4;
    if (r0 + dr < n)
      w9Store16<false>(bias8 + ((size_t)hh * NP_Q + r0 + dr) * (size_t)NK + k0 + p16,
                    *reinterpret_cast<const uint4*>(BsOut8 + dr * 1024 + hh * 64 + p16));
  }
#endif
}

template <class PT, bool CS = true>
__global__ void __launch_bounds__(384, 1)
gridOutRowColIn8_64x3_384K(const F8* __restrict__ g8Row, const F8* __restrict__ Wo, float* __restrict__ pair,
                           const float* __restrict__ gSc, const float* __restrict__ gOf,
                           const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                           F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                           F8* __restrict__ bias8, int n, int NK, int NP_Q, int heads,
                           float alphaOut, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, W = 384, NTH = 384;
  extern __shared__ __align__(16) unsigned char smem[];  // 98304 B (96 KB <= 99 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=6 (0..5), WN=2 (0..1)
  const int k0 = (int)blockIdx.x * 64;
  const int c0 = (int)blockIdx.y * 3;

  auto Wst = [&](int s) { return smem + s * 8192; };
  const int wDstOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int wDstOff1 = w9Sw64b((tid + 384) >> 2, (tid & 3) << 4);
  const int aLoc = (wm * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);
  unsigned char* Xs = smem + 24576;  // [24576..98304) or [27648..101376): K-chunk-major 192 x 384

  // Phase 1a + 1b + 1c -> 2a scoped so accOut[2][24][2] dies before Phase 2b xa[2][8][4]!
  {
    auto issueOutWNoCommit = [&](int sIdx, int st) {
      unsigned char* dst = Wst(st);
      const unsigned char* src = reinterpret_cast<const unsigned char*>(Wo) + (size_t)sIdx * 8192;
      w9CpAsync16(dst + wDstOff0, src + tid * 16, true);
      if (tid < 128) w9CpAsync16(dst + wDstOff1, src + (tid + 384) * 16, true);
    };
    auto issueOutW = [&](int sIdx, int st) { issueOutWNoCommit(sIdx, st); w9CpCommit(); };

    // Phase 1a: Load g8Row [n_i, 12_h, n_j, 32_d] (96B contiguous across 3 j cols!) into Xs [24576..98304)
#pragma unroll
    for (int it = 0; it < 12; ++it) {
      int u = tid + it * NTH;  // 0..4607
      int rem6 = u / 6, sub = u - rem6 * 6;
      int d16 = (sub & 1) << 4;
      int dr  = sub >> 1;      // 0..2
      int di  = rem6 & 63;     // 0..63
      int h   = rem6 >> 6;     // 0..11
      int iq = k0 + di, jq = c0 + dr;
      bool ok = (iq < n) && (jq < n);
      const F8* src = g8Row + (((size_t)(ok ? iq : 0) * 12 + h) * (size_t)n + (ok ? jq : 0)) * 32 + d16;
      int rFull = (dr << 6) | di;
      int kc = h >> 1, ck = ((h & 1) << 5) | d16;
      w9CpAsync16(Xs + kc * 12288 + w9Sw64b(rFull, ck), src, ok);
    }
    issueOutWNoCommit(0, 0);
    w9CpCommit();
    issueOutW(1, 1);

    uint32_t accOut[2][24][2] = {};
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx % 3;
        if (sIdx < 17) w9CpWait<1>();
        else           w9CpWait<0>();
        __syncthreads();
        if (sIdx + 2 < 18) issueOutW(sIdx + 2, (sIdx + 2) % 3);
        const unsigned char* Bs = Wst(st);
        uint32_t af0[2][4], af1[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w9Ldsm4(af0[mi], Xs + kc * 12288 + aLoc + mi * 1024);
          w9Ldsm4(af1[mi], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma8h(accOut[mi][ch * 8 + 2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
    }
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem);
#pragma unroll 1
    for (int strip = 0; strip < 6; ++strip) {
      if (strip > 0) __syncthreads();
      if (wm == strip) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rBaseH = mi * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = accOut[mi][ch * 8 + j][0];
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = accOut[mi][ch * 8 + j][1];
            }
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 32; r += 12) {
        int rFull = strip * 32 + r;
        int dr = rFull >> 6, di = rFull & 63;
        int iq = k0 + di, jq = c0 + dr;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n && jq < n) {
          size_t prRow = (size_t)iq * n + jq;
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alphaOut, x0.y + y0.y * alphaOut);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alphaOut, x1.y + y1.y * alphaOut);
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0f.x; v[kk * 4 + 1] = r0f.y; v[kk * 4 + 2] = r1f.x; v[kk * 4 + 3] = r1f.y;
              s += r0f.x + r0f.y + r1f.x + r1f.y;
              ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alphaOut; pv.y += y0.y * alphaOut; pv.z += y1.x * alphaOut; pv.w += y1.y * alphaOut;
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(Xs + kc * 12288 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2b: Preload kc=0..2 (BN256) or 0..3 into xa, keep remaining kc in SMEM, run gridCol lnQkvgBias8!
  uint32_t xa[2][6][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int kc = 0; kc < 3; ++kc) {
      w9Ldsm4(xa[mi][2 * kc],     Xs + kc * 12288 + aLoc + mi * 1024);
      w9Ldsm4(xa[mi][2 * kc + 1], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
    }
  }
  __syncthreads();

  auto Wst16 = [&](int s) { return smem + s * 16384; };
  unsigned char* myEs = smem + 49152 + warp * 1024;  // [49152..61440): 12 warps x 1 KB (disjoint from Xs kc=3..5!)

  auto emitGridColTile = [&](int tTile, uint32_t (&acc)[2][8][2]) {
    const int drW = wm >> 1, dcOffW = (wm & 1) * 32;
    const bool rowLive = (c0 + drW) < n;
    const size_t rl = (size_t)(c0 + drW);
    const int kind = tTile / 3, chunk = tTile - kind * 3;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* myVt = myEs;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int dc0 = dcOffW + mi * 16 + g, dc1 = dc0 + 8;
        int p0 = w9VtPerm64(g), p1 = w9VtPerm64(g + 8);
        bool ok0 = rowLive && (k0 + dc0 < n), ok1 = rowLive && (k0 + dc1 < n);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          if (ok0) {
            float2 f0 = __half22float2(w9AsH2(acc[mi][j][0]));
            unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
            myVt[col * 16 + p0]       = (unsigned char)(e0 & 0xFF);
            myVt[(col + 1) * 16 + p0] = (unsigned char)(e0 >> 8);
          } else { myVt[col * 16 + p0] = 0; myVt[(col + 1) * 16 + p0] = 0; }
          if (ok1) {
            float2 f1 = __half22float2(w9AsH2(acc[mi][j][1]));
            unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
            myVt[col * 16 + p1]       = (unsigned char)(e1 & 0xFF);
            myVt[(col + 1) * 16 + p1] = (unsigned char)(e1 >> 8);
          } else { myVt[col * 16 + p1] = 0; myVt[(col + 1) * 16 + p1] = 0; }
        }
        __syncwarp();
        if (rowLive) {
          const size_t rowBase = rl * W + chunk * 128 + wn * 64;
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int ch = it * 32 + lane;
            w9Store16<CS>(Vt8 + (rowBase + ch) * (size_t)NK + k0 + dcOffW + mi * 16,
                          *reinterpret_cast<const uint4*>(myVt + ch * 16));
          }
        }
        __syncwarp();
      }
    } else {
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      const int seqStride = (kind == 1) ? NK : n;
      unsigned char* myOs = myEs;
      const int hBase = chunk * 4 + wn * 2;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          float2 f0 = __half22float2(w9AsH2(acc[mi][j][0])), f1 = __half22float2(w9AsH2(acc[mi][j][1]));
          *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
          *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
        }
        __syncwarp();
        if (rowLive) {
          int pos = k0 + dcOffW + mi * 16 + lr;
          if (pos < n) {
            w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + d16));
            w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + 32 + d16));
          } else if (kind == 1) {
            uint4 z = make_uint4(0, 0, 0, 0);
            w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + pos) * 32 + d16, z);
            w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + pos) * 32 + d16, z);
          }
        }
        __syncwarp();
      }
    }
  };

  auto issuePairGW = [&](int pIdx, int st) {
    unsigned char* dst = Wst16(st);
    const int wDst0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
    const int u1 = tid + 384;
    const int wDst1 = (u1 >> 9) * 8192 + w9Sw64b((u1 & 511) >> 2, (u1 & 3) << 4);
    const int in2 = tid + 256;
    const int wDst2 = 8192 + w9Sw64b(in2 >> 2, (in2 & 3) << 4);
    int tpI = pIdx / 6, kcI = pIdx - tpI * 6;
    const unsigned char* src0 = reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)((2 * tpI) * 6 + kcI) * 8192;
    const unsigned char* src1 = src0 + 49152;
    w9CpAsync16(dst + wDst0, src0 + tid * 16, true);
    w9CpAsync16(dst + wDst1, (tid < 128) ? (src0 + (tid + 384) * 16) : (src1 + (tid - 128) * 16), true);
    if (tid < 256) w9CpAsync16(dst + wDst2, src1 + (tid + 256) * 16, true);
    w9CpCommit();
  };
  issuePairGW(0, 0);
  issuePairGW(1, 1);

#pragma unroll 1
  for (int tp = 0; tp < 6; ++tp) {
    uint32_t acc0[2][8][2] = {}, acc1[2][8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int pIdx = tp * 6 + kc, st = pIdx % 3;
      w9CpWait<1>();
      __syncthreads();
      if (pIdx + 2 < 36) {
        issuePairGW(pIdx + 2, (pIdx + 2) % 3);
      } else if (pIdx + 2 == 36) {
        unsigned char* dst = Wst16(0);
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
        int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
        w9CpAsync16(dst + blk * 1024 + w9Sw64b(ln, lk), src + tid * 16, true);
        w9CpCommit();
      } else w9CpCommit();
      const unsigned char* Bs0 = Wst16(st);
      const unsigned char* Bs1 = Bs0 + 8192;
      if (kc < 3) {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs0 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs0 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
          }
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs1 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs1 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
          }
        }
      } else {
        uint32_t af[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], Xs + kc * 12288 + aLoc + mi * 1024);
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs0 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs1 + bBase + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs0 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc0[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc0[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs1 + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc1[mi][2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(acc1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
    }
    emitGridColTile(2 * tp,     acc0);
    emitGridColTile(2 * tp + 1, acc1);
  }
  w9CpWait<0>();
  __syncthreads();
  const unsigned char* Wb = Wst(0);
  const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  float bacc[2][4] = {};
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    uint32_t bf0[4], bf1[4];
    w9Ldsm4(bf0, Wb + kc * 1024 + bBaseBias);
    w9Ldsm4(bf1, Wb + kc * 1024 + (bBaseBias ^ 32));
    uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
    uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
    if (kc < 3) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        w9Mma8f(bacc[mi], xa[mi][2 * kc],     b00, b01);
        w9Mma8f(bacc[mi], xa[mi][2 * kc + 1], b10, b11);
      }
    } else {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        uint32_t af0[4], af1[4];
        w9Ldsm4(af0, Xs + kc * 12288 + aLoc + mi * 1024);
        w9Ldsm4(af1, Xs + kc * 12288 + (aLoc ^ 32) + mi * 1024);
        w9Mma8f(bacc[mi], af0, b00, b01);
        w9Mma8f(bacc[mi], af1, b10, b11);
      }
    }
  }
  const float kLog = W9_LOG2E / XN_SCALE;
  const int h = wn * 8 + tig * 2;
  const int drW = wm >> 1, dcOffW = (wm & 1) * 32;
  float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
  unsigned char* BsOut8 = smem + 49152;  // [3 cols][16 heads][64 pos] = 3072 B
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int dc0 = dcOffW + mi * 16 + g, dc1 = dc0 + 8;
    int d0 = (dc0 & ~15) + w9Perm16(dc0 & 15), d1 = (dc1 & ~15) + w9Perm16(dc1 & 15);
    bool ok0 = (k0 + dc0 < n), ok1 = (k0 + dc1 < n);
    BsOut8[drW * 1024 + h * 64 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[mi][0] * s0) : (unsigned char)0xFBu;
    BsOut8[drW * 1024 + (h + 1) * 64 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[mi][1] * s1) : (unsigned char)0xFBu;
    BsOut8[drW * 1024 + h * 64 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[mi][2] * s0) : (unsigned char)0xFBu;
    BsOut8[drW * 1024 + (h + 1) * 64 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[mi][3] * s1) : (unsigned char)0xFBu;
  }
  __syncthreads();
  if (tid < 3 * heads * 4) {
    int dr = tid / (heads * 4), rem = tid - dr * heads * 4;
    int hh = rem >> 2, p16 = (rem & 3) << 4;
    if (c0 + dr < n)
      w9Store16<false>(bias8 + ((size_t)hh * NP_Q + c0 + dr) * (size_t)NK + k0 + p16,
                    *reinterpret_cast<const uint4*>(BsOut8 + dr * 1024 + hh * 64 + p16));
  }
#endif
}



// ============================================================================
// 8c) Wave 22 Pillar 6: 8-bit Outer Product Mean (packOpmWo8 + TransposeQuantLR8 + opmOut8_384K)
// ============================================================================
__global__ void packOpmWo8K(const half* __restrict__ Wo, F8* __restrict__ out, float wScale) {
  int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 393216) return;
  int e = idx & 31;
  int tmp = idx >> 5;   // (c * 3 + ch) * 128 + ln
  int ln = tmp & 127;
  int tmp2 = tmp >> 7;  // c * 3 + ch
  int c = tmp2 / 3, ch = tmp2 - c * 3;
  out[idx] = F8(__half2float(Wo[(c * 32 + e) * 384 + ch * 128 + ln]) * wScale);
}

__global__ void opmTransposeQuantLR8K(const half* __restrict__ L, const half* __restrict__ R,
                                      F8* __restrict__ L8, F8* __restrict__ R8,
                                      int S, int Sp, int nO, float scale) {
  __shared__ F8 tile[32][33];
  const half* src = (blockIdx.z == 0) ? L : R;
  F8* dst = (blockIdx.z == 0) ? L8 : R8;
  const int s0 = (int)blockIdx.x * 32;
  const int m0 = (int)blockIdx.y * 32;
  const int tx = (int)threadIdx.x, ty = (int)threadIdx.y;
#pragma unroll
  for (int k = 0; k < 32; k += 8) {
    int s = s0 + ty + k, m = m0 + tx;
    tile[ty + k][tx] = (s < S && m < nO) ? F8(__half2float(src[(size_t)s * nO + m]) * scale) : F8(0.f);
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 32; k += 8) {
    int m = m0 + ty + k, s = s0 + tx;
    if (m < nO && s < Sp) dst[(size_t)m * Sp + s] = tile[tx][ty + k];
  }
}

template <class PT>
__global__ void __launch_bounds__(384, 1)
opmOut8_384K(const F8* __restrict__ P8, const F8* __restrict__ Wo8,
             const float* __restrict__ outputB, const float* __restrict__ norm,
             float* __restrict__ pair, int i0, int n, bool biasAfterNorm, float xs) {
#if W9_SM89
  constexpr int NTH = 384, STAGE_BYTES = 2048 + 12288;  // 14336 B -> 4 stages = 57344 B
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / 3, wn = warp - wm * 3;
  const int j0 = (int)blockIdx.x * 64;
  const int il = (int)blockIdx.y;

  auto As = [&](int s) { return smem + s * STAGE_BYTES; };
  auto Bs = [&](int s) { return smem + s * STAGE_BYTES + 2048; };

  const int aLr = tid >> 1, aE16 = (tid & 1) << 4;
  const bool aOk = (tid < 128) && ((j0 + aLr) < n);
  const int aDstOff = w9Sw32b(aLr, aE16);
  const size_t aJOff = (size_t)(aOk ? (j0 + aLr) : 0) * 32 + aE16;

  int bDstOff[2];
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    int u = tid + it * NTH;
    int ch = u >> 8, rem = u & 255, ln = rem >> 1, e16 = (rem & 1) << 4;
    bDstOff[it] = ch * 4096 + w9Sw32b(ln, e16);
  }

  auto issue = [&](int c, int st) {
    unsigned char* Ad = As(st);
    unsigned char* Bd = Bs(st);
    if (tid < 128) {
      w9CpAsync16(Ad + aDstOff, P8 + (size_t)(il * 32 + c) * (size_t)n * 32 + aJOff, aOk);
    }
    const unsigned char* wBase = reinterpret_cast<const unsigned char*>(Wo8) + (size_t)c * 12288;
    w9CpAsync16(Bd + bDstOff[0], wBase + tid * 16, true);
    w9CpAsync16(Bd + bDstOff[1], wBase + (tid + NTH) * 16, true);
    w9CpCommit();
  };

  issue(0, 0);
  issue(1, 1);
  issue(2, 2);

  float acc[16][4] = {};
  const int aLoc = w9Sw32b(wm * 16 + (lane & 15), (lane >> 4) << 4);
  const int bBase0 = w9Sw32b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

#pragma unroll 1
  for (int c = 0; c < 32; ++c) {
    int st = c & 3, rem = 31 - c;
    if (rem >= 2)      w9CpWait<2>();
    else if (rem == 1) w9CpWait<1>();
    else               w9CpWait<0>();
    __syncthreads();
    if (c + 3 < 32) issue(c + 3, (c + 3) & 3);
    if ((c == 28 || c == 29) && tid < 256) {
      int rP = (c == 28 ? 0 : 32) + (tid >> 3), ln = tid & 7;
      if (ln < 6 && (i0 + il) < n && (j0 + rP) < n) {
        const char* pBase = reinterpret_cast<const char*>(pair) + (((size_t)(i0 + il) * (size_t)n + (size_t)(j0 + rP)) * 384) * sizeof(PT);
        w9PrefetchL2(pBase + ln * 128);
        if constexpr (sizeof(PT) == 4) w9PrefetchL2(pBase + ln * 128 + 768);
      }
    }
    const unsigned char* A = As(st);
    const unsigned char* B = Bs(st) + wn * 4096;
    uint32_t a0[4];
    w9Ldsm4(a0, A + aLoc);
#pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      uint32_t bf0[4];
      w9Ldsm4(bf0, B + nj * 512 + bBase0);
      w9Mma8f(acc[2 * nj],     a0, bf0[0], bf0[1]);
      w9Mma8f(acc[2 * nj + 1], a0, bf0[2], bf0[3]);
    }
  }
  __syncthreads();

  float* Os = reinterpret_cast<float*>(smem) + warp * 16 * 64;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      Os[g * 64 + col]           = acc[sub * 8 + j][0];
      Os[g * 64 + col + 1]       = acc[sub * 8 + j][1];
      Os[(g + 8) * 64 + col]     = acc[sub * 8 + j][2];
      Os[(g + 8) * 64 + col + 1] = acc[sub * 8 + j][3];
    }
    __syncwarp();
    const int cBase = wn * 128 + sub * 64;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int lr = idx >> 4, c4 = (idx & 15) << 2;
      int jg = j0 + wm * 16 + lr;
      if (jg >= n) continue;
      size_t p = (size_t)(i0 + il) * n + jg;
      float nv = norm ? __ldg(norm + p) : 0.f;
      float4 x4 = *reinterpret_cast<const float4*>(Os + lr * 64 + c4);
      float4 b4 = __ldg(reinterpret_cast<const float4*>(outputB + cBase + c4));
      float4 v;
      if (biasAfterNorm) {
        float d = fmaxf(nv, 1.f);
        v = make_float4(xs * x4.x / d + b4.x, xs * x4.y / d + b4.y, xs * x4.z / d + b4.z, xs * x4.w / d + b4.w);
      } else {
        float d = 1e-3f + nv;
        v = make_float4((b4.x + xs * x4.x) / d, (b4.y + xs * x4.y) / d, (b4.z + xs * x4.z) / d, (b4.w + xs * x4.w) / d);
      }
      size_t at = p * 384 + cBase + c4;
      if constexpr (std::is_same_v<PT, float>) {
        float4 p4 = *reinterpret_cast<const float4*>(pair + at);
        *reinterpret_cast<float4*>(pair + at) = make_float4(p4.x + v.x, p4.y + v.y, p4.z + v.z, p4.w + v.w);
      } else {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + at;
        uint2 u2 = *reinterpret_cast<const uint2*>(dst);
        float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
        float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
        __nv_bfloat162 o0 = __floats2bfloat162_rn(q0.x + v.x, q0.y + v.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(q1.x + v.z, q1.y + v.w);
        *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
      }
    }
    __syncwarp();
  }
#endif
}

// ============================================================================
// Wave 42 Pillar 2 Mode 2: Fused OPM Output + Outgoing Triangle Input (C = 384, bf16 pair)
//   384 thr (12 warps), 98304 B SMEM, 0 B spills! Eliminates all 44 MSA triInFused8 calls!
// ============================================================================
__global__ void __launch_bounds__(384, 1)
opmOutTriIn8_384K(const F8* __restrict__ P8, const F8* __restrict__ Wo8,
                  const float* __restrict__ outputB, const float* __restrict__ norm,
                  float* __restrict__ pair, int i0, int n, int np, size_t cs,
                  bool biasAfterNorm, float xs,
                  const float* __restrict__ nextMask,
                  const float* __restrict__ nextTriSc, const float* __restrict__ nextTriOf,
                  const F8* __restrict__ WpNext, float alphaNext,
                  F8* __restrict__ aOut, F8* __restrict__ bOut, F8* __restrict__ t2Out) {
#if W9_SM89
  constexpr int C = 384, NTH = 384, STAGE_BYTES = 2048 + 12288;  // 14336 B -> 4 stages = 57344 B
  constexpr int OS_STRIDE = 388;                                 // 32 rows x 388 floats = 49664 B <= 73728 B
  extern __shared__ __align__(16) unsigned char smem[];          // 98304 B
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int j0 = (int)blockIdx.x * 64;
  const int il = (int)blockIdx.y;
  const int ig = i0 + il;

  // ---- Scope 1: 4-stage OPM GEMM (P8 @ Wo8) + 2-half OsF -> bf16 pair RMW + LN -> Xs [73728..98304) ----
  {
    const int wm = warp / 3, wn = warp - wm * 3;
    auto As = [&](int s) { return smem + s * STAGE_BYTES; };
    auto Bs = [&](int s) { return smem + s * STAGE_BYTES + 2048; };

    const int aLr = tid >> 1, aE16 = (tid & 1) << 4;
    const bool aOk = (tid < 128) && ((j0 + aLr) < n);
    const int aDstOff = w9Sw32b(aLr, aE16);
    const size_t aJOff = (size_t)(aOk ? (j0 + aLr) : 0) * 32 + aE16;

    int bDstOff0, bDstOff1;
    {
      int u0 = tid, u1 = tid + NTH;
      bDstOff0 = (u0 >> 8) * 4096 + w9Sw32b((u0 & 255) >> 1, (u0 & 1) << 4);
      bDstOff1 = (u1 >> 8) * 4096 + w9Sw32b((u1 & 255) >> 1, (u1 & 1) << 4);
    }

    auto issue = [&](int c, int st) {
      unsigned char* Ad = As(st);
      unsigned char* Bd = Bs(st);
      if (tid < 128) {
        w9CpAsync16First(Ad + aDstOff, P8 + (size_t)(il * 32 + c) * (size_t)n * 32 + aJOff, aOk, w9PolicyEvictFirst());
      }
      const unsigned char* wBase = reinterpret_cast<const unsigned char*>(Wo8) + (size_t)c * 12288;
      w9CpAsync16(Bd + bDstOff0, wBase + tid * 16, true);
      w9CpAsync16(Bd + bDstOff1, wBase + (tid + NTH) * 16, true);
      w9CpCommit();
    };

    issue(0, 0);
    issue(1, 1);
    issue(2, 2);

    uint32_t acc[16][2] = {};
    const int aLoc = w9Sw32b(wm * 16 + (lane & 15), (lane >> 4) << 4);
    const int bBase0 = w9Sw32b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

#pragma unroll 1
    for (int c = 0; c < 32; ++c) {
      int st = c & 3, rem = 31 - c;
      if (rem >= 2)      w9CpWait<2>();
      else if (rem == 1) w9CpWait<1>();
      else               w9CpWait<0>();
      __syncthreads();
      if (c + 3 < 32) issue(c + 3, (c + 3) & 3);
      if ((c == 28 || c == 29) && tid < 256) {
        int rP = (c == 28 ? 0 : 32) + (tid >> 3), ln = tid & 7;
        if (ln < 6 && (j0 + rP) < n) {
          const char* pBase = reinterpret_cast<const char*>(pair) + (((size_t)ig * (size_t)n + (size_t)(j0 + rP)) * 384) * sizeof(__nv_bfloat16);
          w9PrefetchL2(pBase + ln * 128);
        }
      }
      const unsigned char* A = As(st);
      const unsigned char* B = Bs(st) + wn * 4096;
      uint32_t a0[4];
      w9Ldsm4(a0, A + aLoc);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4];
        w9Ldsm4(bf0, B + nj * 512 + bBase0);
        w9Mma8h(acc[2 * nj],     a0, bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], a0, bf0[2], bf0[3]);
      }
    }
    __syncthreads();

    unsigned char* Xs = smem + 73728;              // [73728..98304): 6 kc x 4096 B
    constexpr int OS_H_STRIDE = 392;               // 64 rows x 392 half = 50176 B <= 73728 B
    half* OsH = reinterpret_cast<half*>(smem);
    {
      const int rBase = wm * 16;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int cBase = wn * 128 + sub * 64;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = cBase + j * 8 + tig * 2;
          *reinterpret_cast<uint32_t*>(OsH + (rBase + g) * OS_H_STRIDE + col)     = acc[sub * 8 + j][0];
          *reinterpret_cast<uint32_t*>(OsH + (rBase + g + 8) * OS_H_STRIDE + col) = acc[sub * 8 + j][1];
        }
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int step = 0; step < 6; ++step) {
      int r = step * 12 + warp;
      if (r >= 64) continue;
      int jg = j0 + r;
      if (jg < n) {
        size_t p = (size_t)ig * (size_t)n + (size_t)jg;
        float nv = norm ? __ldg(norm + p) : 0.f;
        float d = biasAfterNorm ? fmaxf(nv, 1.f) : (1e-3f + nv);
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + p * C;
        const half* dp = OsH + r * OS_H_STRIDE;
        float s = 0.f, ss = 0.f;
        auto upd = [&](int kk) -> uint2 {
          int c = (lane + 32 * kk) * 4;
          uint2 xh = *reinterpret_cast<const uint2*>(dp + c);
          float2 x0 = w9UnpackH2(xh.x), x1 = w9UnpackH2(xh.y);
          float4 b4 = __ldg(reinterpret_cast<const float4*>(outputB + c));
          float4 v;
          if (biasAfterNorm) {
            v = make_float4(xs * x0.x / d + b4.x, xs * x0.y / d + b4.y, xs * x1.x / d + b4.z, xs * x1.y / d + b4.w);
          } else {
            v = make_float4((b4.x + xs * x0.x) / d, (b4.y + xs * x0.y) / d, (b4.z + xs * x1.x) / d, (b4.w + xs * x1.y) / d);
          }
          uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
          float2 q0 = w9UnpackBf2(pw.x), q1 = w9UnpackBf2(pw.y);
          uint2 nw = make_uint2(w9PackBf2(q0.x + v.x, q0.y + v.y),
                                w9PackBf2(q1.x + v.z, q1.y + v.w));
          *reinterpret_cast<uint2*>(dst + c) = nw;
          float2 r0 = w9UnpackBf2(nw.x), r1 = w9UnpackBf2(nw.y);
          s += r0.x + r0.y + r1.x + r1.y;
          ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
          return nw;
        };
        uint2 nw0 = upd(0), nw1 = upd(1), nw2 = upd(2);
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s * (1.f / 384.f);
        float inv = rsqrtf(fmaxf(ss * (1.f / 384.f) - mean * mean, 0.f) + 1e-5f);
        auto emitLn = [&](int kk, uint2 nw) {
          int c = (lane + 32 * kk) * 4;
          float2 r0 = w9UnpackBf2(nw.x), r1 = w9UnpackBf2(nw.y);
          float4 ts4 = __ldg(reinterpret_cast<const float4*>(nextTriSc + c));
          float4 to4 = __ldg(reinterpret_cast<const float4*>(nextTriOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(Xs + kc * 4096 + w9Sw64b(r, ck)) = w9F4ToE4m3(
            ((r0.x - mean) * inv * ts4.x + to4.x) * XN_SCALE,
            ((r0.y - mean) * inv * ts4.y + to4.y) * XN_SCALE,
            ((r1.x - mean) * inv * ts4.z + to4.z) * XN_SCALE,
            ((r1.y - mean) * inv * ts4.w + to4.w) * XN_SCALE);
        };
        emitLn(0, nw0); emitLn(1, nw1); emitLn(2, nw2);
      } else {
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(Xs + kc * 4096 + w9Sw64b(r, ck)) = 0u;
        }
      }
    }
  }
  __syncthreads();

  // ---- Scope 2: 12-Warp (3 tSub x 4 wm4) 3-Tile-at-a-Time Outgoing triIn (xa[12][4] in regs, 5 exact passes!) ----
  {
    unsigned char* Xs = smem + 73728;
    const int tSub = warp >> 2;   // 0..2
    const int wm4  = warp & 3;    // 0..3 (16 rows/warp)
    const int aLoc = w9Sw64b(wm4 * 16 + (lane & 15), (lane >> 4) << 4);
    uint32_t xa[12][4];
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      w9Ldsm4(xa[2 * kc],     Xs + kc * 4096 + aLoc);
      w9Ldsm4(xa[2 * kc + 1], Xs + kc * 4096 + (aLoc ^ 32));
    }
    __syncthreads();

    auto Wst24 = [&](int s) { return smem + s * 24576; };  // [0..73728): 3 stages x 3 tiles x 8192 B
    unsigned char* EsU8 = smem + 73728;                     // [73728..98304): 24576 B disjoint epilogue!
    const int grp = tid >> 7, loc = tid & 127;              // 3 groups x 128 thr -> 4 cp.async/thr!
    auto issueW24 = [&](int tpI, int kcI, int st) {
      unsigned char* dst = Wst24(st) + grp * 8192;
      const unsigned char* src = reinterpret_cast<const unsigned char*>(WpNext) + (size_t)((tpI * 3 + grp) * 6 + kcI) * 8192;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int u = loc + it * 128;
        w9CpAsync16(dst + w9Sw64b(u >> 2, (u & 3) << 4), src + u * 16, true);
      }
      w9CpCommit();
    };
    issueW24(0, 0, 0);
    issueW24(0, 1, 1);

    const int bBase = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
    const int jBase = j0 + wm4 * 16 + g;
    const float m0 = (jBase < n)     ? (nextMask ? nextMask[(size_t)ig * n + jBase]     : 1.f) : 0.f;
    const float m1 = (jBase + 8 < n) ? (nextMask ? nextMask[(size_t)ig * n + jBase + 8] : 1.f) : 0.f;
    const __half2 alphaNextH2 = __float2half2_rn(alphaNext);

#pragma unroll 1
    for (int tp = 0; tp < 5; ++tp) {
      uint32_t accN[16][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        const int step = tp * 6 + kc;
        const int st = step % 3;
        if (step + 1 < 30) w9CpWait<1>();
        else               w9CpWait<0>();
        __syncthreads();
        if (step + 2 < 30) {
          int ns = step + 2;
          issueW24(ns / 6, ns % 6, ns % 3);
        }
        const unsigned char* Bs = Wst24(st) + tSub * 8192;
#pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase + nj * 1024);
          w9Mma8h(accN[2 * nj],     xa[2 * kc],     bf[0], bf[1]);
          w9Mma8h(accN[2 * nj + 1], xa[2 * kc],     bf[2], bf[3]);
          w9Ldsm4(bf, Bs + (bBase ^ 32) + nj * 1024);
          w9Mma8h(accN[2 * nj],     xa[2 * kc + 1], bf[0], bf[1]);
          w9Mma8h(accN[2 * nj + 1], xa[2 * kc + 1], bf[2], bf[3]);
        }
      }
      if (tp < 4) {
#pragma unroll
        for (int wn2 = 0; wn2 < 2; ++wn2) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;
            int arrA = tSub * 32 + wn2 * 16 + chl;  // 0..95
            int arrB = 96 + arrA;                   // 96..191
            float2 p0 = w9UnpackH2(accN[wn2 * 8 + j][0]),     p1 = w9UnpackH2(accN[wn2 * 8 + j][1]);
            float2 q0 = w9UnpackH2(accN[wn2 * 8 + j + 4][0]), q1 = w9UnpackH2(accN[wn2 * 8 + j + 4][1]);
            unsigned short e0 = w9F2ToE4m3((p0.x * alphaNext) * w9SigmH(q0.x * alphaNext) * m0,
                                            (p0.y * alphaNext) * w9SigmH(q0.y * alphaNext) * m0);
            unsigned short e1 = w9F2ToE4m3((p1.x * alphaNext) * w9SigmH(q1.x * alphaNext) * m1,
                                            (p1.y * alphaNext) * w9SigmH(q1.y * alphaNext) * m1);
            int offA = arrA * 64 + ((wm4 ^ (arrA & 3)) << 4);
            int offB = arrB * 64 + ((wm4 ^ (arrB & 3)) << 4);
            EsU8[offA + g]     = (unsigned char)(e0 & 0xFFu);
            EsU8[offB + g]     = (unsigned char)(e0 >> 8);
            EsU8[offA + g + 8] = (unsigned char)(e1 & 0xFFu);
            EsU8[offB + g + 8] = (unsigned char)(e1 >> 8);
          }
        }
        __syncthreads();
        int seg = tid & 3;   // 0..3 -> 64B coalesced!
        int chL = tid >> 2;  // 0..95 -> all 96 channels in 1 pass!
        int jq = j0 + (seg << 4);
        if (jq < np) {
          size_t off = (size_t)(tp * 96 + chL) * cs + (size_t)ig * np + jq;
          w9Stcs16(aOut + off, *reinterpret_cast<const uint4*>(EsU8 + chL * 64 + ((seg ^ (chL & 3)) << 4)));
          w9Stcs16(bOut + off, *reinterpret_cast<const uint4*>(EsU8 + (96 + chL) * 64 + ((seg ^ ((96 + chL) & 3)) << 4)));
        }
      } else {
        // tp == 4: tiles 12, 13, 14 -> all 384 cols of t2Out!
        const int cBase = tSub * 128;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          int col = cBase + j * 8 + tig * 2;
          *reinterpret_cast<unsigned short*>(EsU8 + (wm4 * 16 + g) * 384 + col)     = w9ScalePackE4m3x2(accN[j][0], alphaNextH2);
          *reinterpret_cast<unsigned short*>(EsU8 + (wm4 * 16 + g + 8) * 384 + col) = w9ScalePackE4m3x2(accN[j][1], alphaNextH2);
        }
        __syncthreads();
        const int rLoc = tid / 24, c16 = (tid - rLoc * 24) << 4;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          int rFull = it * 16 + rLoc;
          int jq = j0 + rFull;
          if (jq < np) {
            w9Stcs16(t2Out + ((size_t)ig * np + jq) * C + c16, *reinterpret_cast<const uint4*>(EsU8 + rFull * 384 + c16));
          }
        }
      }
    }
  }
#endif
}

// ============================================================================
// Host Launchers
// ============================================================================
void launchTriInFusedH16L2_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                               const float* sc, const float* of, const half* Wp,
                               half* a, half* b, half* t2, half* slotBuf,
                               int n, int np, size_t cs, float abScale, cudaStream_t stream) {
  constexpr size_t smem = 49152;
  size_t totalTiles = ((size_t)np * np + 127) / 128;
  unsigned nb = (unsigned)std::min<size_t>(totalTiles, (size_t)(2 * w9NumSMs()));
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(triInFusedH16L2_384K<PT, TR>, done, smem);
    triInFusedH16L2_384K<PT, TR><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a, b, t2, slotBuf, n, np, cs, abScale);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchLnQkvgBiasH16L2_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                               const float* pair, const float* sc, const float* of,
                               const half* Wqkvg, const half* Wbias16,
                               half* Q16, half* K16, half* V16, half* G16, half* bias, half* slotBuf,
                               int n, int heads, int biasStride, size_t r0, size_t rows,
                               float qScaleLog2e, cudaStream_t stream) {
  constexpr size_t smem = 49152;
  size_t totalTiles = (size_t)((n + 127) / 128) * rows;
  unsigned nb = (unsigned)std::min<size_t>(totalTiles, (size_t)(2 * w9NumSMs()));
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(lnQkvgBiasH16L2_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBiasH16L2_384K<PT, TR, SW, DB><<<nb, 128, smem, stream>>>(
      pair, sc, of, Wqkvg, Wbias16, Q16, K16, V16, G16, bias, slotBuf, n, heads, biasStride, r0, rows, qScaleLog2e);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto dDb = [&](auto pt, auto tr_, auto sw) { if (doBias) go(pt, tr_, sw, std::true_type{}); else go(pt, tr_, sw, std::false_type{}); };
  auto dSw = [&](auto pt, auto tr_) { if (swapBias) dDb(pt, tr_, std::true_type{}); else dDb(pt, tr_, std::false_type{}); };
  auto dTr = [&](auto pt) { if (tr) dSw(pt, std::true_type{}); else dSw(pt, std::false_type{}); };
  if (pairBf16) dTr(BF{}); else dTr(FL{});
}

void launchDiffGemmH16_64x64(const half* X, const half* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream) {
  constexpr size_t smem = 3 * 8192;  // 24576 B -> 3-4 blks/SM!
  dim3 g((unsigned)(N / 64), (unsigned)((rows + 63) / 64));
  if (K == 768) {
    static thread_local bool done = false;
    w9SmemOnce(diffGemmH16_64x64K<768>, done, smem);
    diffGemmH16_64x64K<768><<<g, 128, smem, stream>>>(X, Wp, Y, rows, N, alpha);
  } else if (K == 1536) {
    static thread_local bool done = false;
    w9SmemOnce(diffGemmH16_64x64K<1536>, done, smem);
    diffGemmH16_64x64K<1536><<<g, 128, smem, stream>>>(X, Wp, Y, rows, N, alpha);
  }
}

void launchSingleGemmH16_64x64(const half* X, const half* Wp, void* Y, size_t rows, int K, int N, bool addF32, cudaStream_t stream) {
  constexpr size_t smem = 3 * 8192;  // 24576 B -> 3-4 blks/SM!
  dim3 g((unsigned)(N / 64), (unsigned)((rows + 63) / 64));
  auto go = [&](auto kTag, auto addTag) {
    constexpr int KC = decltype(kTag)::value;
    constexpr bool ADD = decltype(addTag)::value;
    static thread_local bool done = false;
    w9SmemOnce((singleGemmH16_64x64K<KC, ADD>), done, smem);
    singleGemmH16_64x64K<KC, ADD><<<g, 128, smem, stream>>>(X, Wp, Y, rows, N);
  };
  auto dAdd = [&](auto kTag) { if (addF32) go(kTag, std::true_type{}); else go(kTag, std::false_type{}); };
  if      (K == 256)  dAdd(std::integral_constant<int, 256>{});
  else if (K == 384)  dAdd(std::integral_constant<int, 384>{});
  else if (K == 768)  dAdd(std::integral_constant<int, 768>{});
  else if (K == 1024) dAdd(std::integral_constant<int, 1024>{});
}

void launchDiffGemm8_64x64(const F8* X8, const F8* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream) {
  constexpr size_t kMaxRows96 = 65535u;
  if (rows >= 512 && rows <= kMaxRows96 && (N % 64) == 0 && (K == 768 || K == 1536)) {
    constexpr size_t smem96 = 4 * (96 * 64 + 64 * 64);  // 40960 B -> 2 CTAs/SM (24 warps/SM)!
    dim3 g96((unsigned)(N / 64), (unsigned)((rows + 95) / 96));
    if (K == 768) {
      static thread_local bool done96_768 = false;
      w9SmemOnce(diffGemm8_96x64_384K<768>, done96_768, smem96);
      diffGemm8_96x64_384K<768><<<g96, 384, smem96, stream>>>(X8, Wp, Y, rows, N, alpha);
    } else {
      static thread_local bool done96_1536 = false;
      w9SmemOnce(diffGemm8_96x64_384K<1536>, done96_1536, smem96);
      diffGemm8_96x64_384K<1536><<<g96, 384, smem96, stream>>>(X8, Wp, Y, rows, N, alpha);
    }
    return;
  }
  constexpr size_t smem = 3 * 8192;  // 24576 B -> 4 blks/SM!
  dim3 g((unsigned)(N / 64), (unsigned)((rows + 63) / 64));
  if (K == 768) {
    static thread_local bool done = false;
    w9SmemOnce(diffGemm8_64x64K<768>, done, smem);
    diffGemm8_64x64K<768><<<g, 128, smem, stream>>>(X8, Wp, Y, rows, N, alpha);
  } else if (K == 1536) {
    static thread_local bool done = false;
    w9SmemOnce(diffGemm8_64x64K<1536>, done, smem);
    diffGemm8_64x64K<1536><<<g, 128, smem, stream>>>(X8, Wp, Y, rows, N, alpha);
  }
}

void launchTriInFused8L2_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                             const float* sc, const float* of, const F8* Wp,
                             F8* a8, F8* b8, F8* t2, F8* slotBuf,
                             int n, int np, size_t cs, float alpha, cudaStream_t stream) {
  constexpr size_t smem = 32768;  // 32 KB -> 3 blks/SM!
  size_t totalTiles = ((size_t)np * np + 127) / 128;
  unsigned nb = (unsigned)std::min<size_t>(totalTiles, (size_t)(3 * w9NumSMs()));
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(triInFused8L2_384K<PT, TR>, done, smem);
    triInFused8L2_384K<PT, TR><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a8, b8, t2, slotBuf, n, np, cs, alpha);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchLnQkvgBias8L2_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                             const float* pair, const float* sc, const float* of,
                             const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                             F8* Q8, F8* K8, F8* Vt8, F8* G8, half* bias, F8* slotBuf,
                             int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                             float alphaQkvg, float qScaleLog2e, cudaStream_t stream) {
  constexpr size_t smem = 32768;  // 32 KB -> 3 blks/SM!
  size_t totalTiles = (size_t)((n + 127) / 128) * rows;
  unsigned nb = (unsigned)std::min<size_t>(totalTiles, (size_t)(3 * w9NumSMs()));
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(lnQkvgBias8L2_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBias8L2_384K<PT, TR, SW, DB><<<nb, 128, smem, stream>>>(
      pair, sc, of, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias, slotBuf, n, NK, heads, biasStride, r0, rows, alphaQkvg, qScaleLog2e);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto dDb = [&](auto pt, auto tr_, auto sw) { if (doBias) go(pt, tr_, sw, std::true_type{}); else go(pt, tr_, sw, std::false_type{}); };
  auto dSw = [&](auto pt, auto tr_) { if (swapBias) dDb(pt, tr_, std::true_type{}); else dDb(pt, tr_, std::false_type{}); };
  auto dTr = [&](auto pt) { if (tr) dSw(pt, std::true_type{}); else dSw(pt, std::false_type{}); };
  if (pairBf16) dTr(BF{}); else dTr(FL{});
}


void launchTriInFused8Reg_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                              const float* sc, const float* of, const F8* Wp,
                              F8* a8, F8* b8, F8* t2, int n, int np, size_t cs,
                              float alpha, cudaStream_t stream, const F8* preXn8) {
  const bool csStore = (n > 320);
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (n > 512) {
    constexpr size_t smem128 = 98304;
    dim3 g128((unsigned)((np + 127) / 128), (unsigned)np);
    auto go128 = [&](auto ptTag, auto trTag, auto csTag) {
      using PT = typename decltype(ptTag)::type;
      constexpr bool TR = decltype(trTag)::value;
      constexpr bool CS = decltype(csTag)::value;
      static thread_local bool done = false;
      w9SmemOnce(triInFused8_1x128_384K<PT, TR, CS>, done, smem128);
      triInFused8_1x128_384K<PT, TR, CS><<<g128, 512, smem128, stream>>>(pair, mask, sc, of, Wp, a8, b8, t2, n, np, cs, alpha, preXn8);
    };
    auto dCs128 = [&](auto pt, auto tr_) { if (csStore) go128(pt, tr_, std::true_type{}); else go128(pt, tr_, std::false_type{}); };
    if (pairBf16) { if (tr) dCs128(BF{}, std::true_type{}); else dCs128(BF{}, std::false_type{}); }
    else          { if (tr) dCs128(FL{}, std::true_type{}); else dCs128(FL{}, std::false_type{}); }
    return;
  }
  if (n > 512) {
    constexpr size_t smem256 = 98304;  // 96 KB -> 512 thr, WM=8 WN=2 MI=2, R=256!
    unsigned nb256 = (unsigned)(((size_t)np * np + 255) / 256);
    auto go256 = [&](auto ptTag, auto trTag, auto csTag) {
      using PT = typename decltype(ptTag)::type;
      constexpr bool TR = decltype(trTag)::value;
      constexpr bool CS = decltype(csTag)::value;
      static thread_local bool done = false;
      w9SmemOnce(triInFused8Reg256_384K<PT, TR, CS>, done, smem256);
      triInFused8Reg256_384K<PT, TR, CS><<<nb256, 512, smem256, stream>>>(pair, mask, sc, of, Wp, a8, b8, t2, n, np, cs, alpha, preXn8);
    };
    auto dCs256 = [&](auto pt, auto tr_) { if (csStore) go256(pt, tr_, std::true_type{}); else go256(pt, tr_, std::false_type{}); };
    if (pairBf16) { if (tr) dCs256(BF{}, std::true_type{}); else dCs256(BF{}, std::false_type{}); }
    else          { if (tr) dCs256(FL{}, std::true_type{}); else dCs256(FL{}, std::false_type{}); }
    return;
  }
  constexpr size_t smem = 40960;  // 40 KB -> 2 CTAs/SM = 16 warps/SM, 48 KB L1, 0 spills!
  unsigned nb = (unsigned)(((size_t)np * np + 63) / 64);
  auto go = [&](auto ptTag, auto trTag, auto csTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    constexpr bool CS = decltype(csTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(triInFused8Reg_384K<PT, TR, CS>, done, smem);
    triInFused8Reg_384K<PT, TR, CS><<<nb, 256, smem, stream>>>(pair, mask, sc, of, Wp, a8, b8, t2, n, np, cs, alpha, preXn8);
  };
  auto dCs = [&](auto pt, auto tr_) { if (csStore) go(pt, tr_, std::true_type{}); else go(pt, tr_, std::false_type{}); };
  if (pairBf16) { if (tr) dCs(BF{}, std::true_type{}); else dCs(BF{}, std::false_type{}); }
  else          { if (tr) dCs(FL{}, std::true_type{}); else dCs(FL{}, std::false_type{}); }
}

void launchLnQkvgBias8Reg_384(bool pairBf16, bool tr, bool swapBias, bool doBias, bool bias8Mode,
                              const float* pair, const float* sc, const float* of,
                              const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                              F8* Q8, F8* K8, F8* Vt8, F8* G8, void* biasOut,
                              int n, int NK, int NP_Q, int heads, int biasStride, size_t r0, size_t rows,
                              float alphaQkvg, float qScaleLog2e, cudaStream_t stream) {
  constexpr size_t smem = 49152;  // 48 KB -> 256 thr x 1 blk/SM (255 regs, 0 spills!)
  dim3 g((unsigned)((n + 127) / 128), (unsigned)rows);
  const bool csStore = (n > 320);
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag, auto b8Tag, auto csTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value;
    constexpr bool DB = decltype(dbTag)::value, B8 = decltype(b8Tag)::value;
    constexpr bool CS = decltype(csTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(lnQkvgBias8Reg_384K<PT, TR, SW, DB, B8, CS>, done, smem);
    lnQkvgBias8Reg_384K<PT, TR, SW, DB, B8, CS><<<g, 256, smem, stream>>>(
      pair, sc, of, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, biasOut, n, NK, NP_Q, heads, biasStride, r0, alphaQkvg, qScaleLog2e);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto dCs = [&](auto pt, auto tr_, auto sw, auto db, auto b8) {
    if (csStore) go(pt, tr_, sw, db, b8, std::true_type{});
    else         go(pt, tr_, sw, db, b8, std::false_type{});
  };
  auto dB8 = [&](auto pt, auto tr_, auto sw, auto db) {
    if (bias8Mode) dCs(pt, tr_, sw, db, std::true_type{});
    else           dCs(pt, tr_, sw, db, std::false_type{});
  };
  auto dDb = [&](auto pt, auto tr_, auto sw) { if (doBias) dB8(pt, tr_, sw, std::true_type{}); else dB8(pt, tr_, sw, std::false_type{}); };
  auto dSw = [&](auto pt, auto tr_) { if (swapBias) dDb(pt, tr_, std::true_type{}); else dDb(pt, tr_, std::false_type{}); };
  auto dTr = [&](auto pt) { if (tr) dSw(pt, std::true_type{}); else dSw(pt, std::false_type{}); };
  if (pairBf16) dTr(BF{}); else dTr(FL{});
}

void launchTriOutInFused8_384(bool pairBf16, const F8* prodOut, const float* cnScale, const float* cnOffset,
                              const F8* WpOut, const F8* t2Out, float* pair,
                              const float* mask, const float* inSc, const float* inOf,
                              const F8* WpIn, F8* aIn, F8* bIn, F8* t2In,
                              int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn,
                              cudaStream_t stream, bool t2OutU4, bool t2InU4) {
  constexpr size_t smem = 49152;  // 48 KB -> 2 CTAs/SM (16 warps/SM, 0 spills!)
  const bool csStore = (n > 320);
  (void)t2OutU4; (void)t2InU4;
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (n <= 512 && (np & 15) == 0 && (np & 63) != 0) {
    dim3 g16((unsigned)(np / 16), (unsigned)((np + 3) / 4));
    auto go16 = [&](auto ptTag, auto csTag) {
      using PT = typename decltype(ptTag)::type;
      constexpr bool CS = decltype(csTag)::value;
      static thread_local bool done = false;
      w9SmemOnce(triOutInFused8_16x4_384K<PT, CS>, done, smem);
      triOutInFused8_16x4_384K<PT, CS><<<g16, 256, smem, stream>>>(
        prodOut, cnScale, cnOffset, WpOut, t2Out, pair, mask, inSc, inOf, WpIn, aIn, bIn, t2In, n, np, cs, alphaOut, epsOut, alphaIn);
    };
    auto dCs16 = [&](auto pt) { if (csStore) go16(pt, std::true_type{}); else go16(pt, std::false_type{}); };
    if (pairBf16) dCs16(BF{}); else dCs16(FL{});
    return;
  }
  if (n > 512) {
    constexpr size_t smem128x1 = 100352;
    dim3 g128x1((unsigned)((np + 127) / 128), (unsigned)np);
    auto go128x1 = [&](auto ptTag, auto csTag, auto oU4Tag, auto iU4Tag) {
      using PT = typename decltype(ptTag)::type;
      constexpr bool CS = decltype(csTag)::value;
      constexpr bool OU4 = decltype(oU4Tag)::value;
      constexpr bool IU4 = decltype(iU4Tag)::value;
      static thread_local bool done = false;
      w9SmemOnce(triOutInFused8_128x1_384K<PT, CS, OU4, IU4>, done, smem128x1);
      triOutInFused8_128x1_384K<PT, CS, OU4, IU4><<<g128x1, 512, smem128x1, stream>>>(
        prodOut, cnScale, cnOffset, WpOut, t2Out, pair, mask, inSc, inOf, WpIn, aIn, bIn, t2In, n, np, cs, alphaOut, epsOut, alphaIn);
    };
    auto dIU4 = [&](auto pt, auto csT, auto oT) {
      if (t2InU4) go128x1(pt, csT, oT, std::true_type{});
      else        go128x1(pt, csT, oT, std::false_type{});
    };
    auto dOU4 = [&](auto pt, auto csT) {
      if (t2OutU4) dIU4(pt, csT, std::true_type{});
      else         dIU4(pt, csT, std::false_type{});
    };
    auto dCs128x1 = [&](auto pt) { if (csStore) dOU4(pt, std::true_type{}); else dOU4(pt, std::false_type{}); };
    if (pairBf16) dCs128x1(BF{}); else dCs128x1(FL{});
    return;
  }
  dim3 g((unsigned)((np + 63) / 64), (unsigned)np);
  auto go = [&](auto ptTag, auto csTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool CS = decltype(csTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(triOutInFused8_384K<PT, CS>, done, smem);
    triOutInFused8_384K<PT, CS><<<g, 256, smem, stream>>>(
      prodOut, cnScale, cnOffset, WpOut, t2Out, pair, mask, inSc, inOf, WpIn, aIn, bIn, t2In, n, np, cs, alphaOut, epsOut, alphaIn);
  };
  auto dCs = [&](auto pt) { if (csStore) go(pt, std::true_type{}); else go(pt, std::false_type{}); };
  if (pairBf16) dCs(BF{}); else dCs(FL{});
}

void launchTriOutGridRowIn8_384(bool pairBf16, const F8* prodIn, const float* cnScale, const float* cnOffset,
                                const F8* WpOut, const F8* t2In, float* pair,
                                const float* gSc, const float* gOf,
                                const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                                F8* Q8, F8* K8, F8* Vt8, F8* G8, F8* bias8,
                                int n, int np, int NK, int NP_Q, int heads, size_t cs,
                                float alphaOut, float epsOut, float alphaQkvg, float qScaleLog2e,
                                cudaStream_t stream, bool g4Mode, bool t2InU4) {
  const bool csStore = (n > 320);
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (n <= 256) {
    constexpr size_t smem16 = 49152;
    dim3 g16((unsigned)((n + 15) / 16), (unsigned)((n + 3) / 4));
    auto go16 = [&](auto ptTag) {
      using PT = typename decltype(ptTag)::type;
      static thread_local bool done = false;
      w9SmemOnce(triOutGridRowIn8_16x4_384K<PT, false>, done, smem16);
      triOutGridRowIn8_16x4_384K<PT, false><<<g16, 256, smem16, stream>>>(
        prodIn, cnScale, cnOffset, WpOut, t2In, pair, gSc, gOf, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
        n, np, NK, NP_Q, heads, cs, alphaOut, epsOut, alphaQkvg, qScaleLog2e);
    };
    if (pairBf16) go16(BF{}); else go16(FL{});
    return;
  }
  if (n > 256) {
    constexpr size_t smem1x128 = 100352;
    dim3 g1x128((unsigned)((NK + 127) / 128), (unsigned)n);
    auto go1x128 = [&](auto ptTag, auto csTag, auto g4Tag, auto u4Tag) {
      using PT = typename decltype(ptTag)::type;
      constexpr bool CS = decltype(csTag)::value;
      constexpr bool G4 = decltype(g4Tag)::value;
      constexpr bool U4 = decltype(u4Tag)::value;
      static thread_local bool done = false;
      w9SmemOnce(triOutGridRowIn8_1x128_384K<PT, CS, G4, U4>, done, smem1x128);
      triOutGridRowIn8_1x128_384K<PT, CS, G4, U4><<<g1x128, 512, smem1x128, stream>>>(
        prodIn, cnScale, cnOffset, WpOut, t2In, pair, gSc, gOf, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
        n, np, NK, NP_Q, heads, cs, alphaOut, epsOut, alphaQkvg, qScaleLog2e);
    };
    auto dU4 = [&](auto pt, auto csT, auto g4T) {
      if (t2InU4) go1x128(pt, csT, g4T, std::true_type{});
      else        go1x128(pt, csT, g4T, std::false_type{});
    };
    auto dG4 = [&](auto pt, auto csT) {
      if (g4Mode) dU4(pt, csT, std::true_type{});
      else        dU4(pt, csT, std::false_type{});
    };
    auto dCs1x128 = [&](auto pt) { if (csStore) dG4(pt, std::true_type{}); else dG4(pt, std::false_type{}); };
    if (pairBf16) dCs1x128(BF{}); else dCs1x128(FL{});
    return;
  }
  (void)g4Mode; (void)t2InU4;
  if (n > 512) {
    constexpr size_t smem192 = 98304;
    dim3 g192((unsigned)(NK / 64), (unsigned)((n + 2) / 3));
    auto go192 = [&](auto ptTag, auto csTag) {
      using PT = typename decltype(ptTag)::type;
      constexpr bool CS = decltype(csTag)::value;
      static thread_local bool done = false;
      w9SmemOnce(triOutGridRowIn8_3x64_384K<PT, CS>, done, smem192);
      triOutGridRowIn8_3x64_384K<PT, CS><<<g192, 384, smem192, stream>>>(
        prodIn, cnScale, cnOffset, WpOut, t2In, pair, gSc, gOf, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
        n, np, NK, NP_Q, heads, cs, alphaOut, epsOut, alphaQkvg, qScaleLog2e);
    };
    auto dCs192 = [&](auto pt) { if (csStore) go192(pt, std::true_type{}); else go192(pt, std::false_type{}); };
    if (pairBf16) dCs192(BF{}); else dCs192(FL{});
    return;
  }
  constexpr size_t smem = 98304;  // 96 KB <= 99 KB!
  dim3 g((unsigned)(NK / 64), (unsigned)((n + 1) / 2));
  auto go = [&](auto ptTag, auto csTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool CS = decltype(csTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(triOutGridRowIn8_384K<PT, CS>, done, smem);
    triOutGridRowIn8_384K<PT, CS><<<g, 512, smem, stream>>>(
      prodIn, cnScale, cnOffset, WpOut, t2In, pair, gSc, gOf, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
      n, np, NK, NP_Q, heads, cs, alphaOut, epsOut, alphaQkvg, qScaleLog2e);
  };
  auto dCs = [&](auto pt) { if (csStore) go(pt, std::true_type{}); else go(pt, std::false_type{}); };
  if (pairBf16) dCs(BF{}); else dCs(FL{});
}

void launchGridOutRowColIn8_384(bool pairBf16, const F8* g8Row, const F8* Wo, float* pair,
                                const float* gSc, const float* gOf,
                                const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                                F8* Q8, F8* K8, F8* Vt8, F8* G8, F8* bias8,
                                int n, int NK, int NP_Q, int heads,
                                float alphaOut, float alphaQkvg, float qScaleLog2e,
                                cudaStream_t stream, bool g4Mode) {
  const bool csStore = (n > 320);
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (n <= 256) {
    constexpr size_t smem16 = 49152;
    dim3 g16((unsigned)((n + 15) / 16), (unsigned)((n + 3) / 4));
    auto go16 = [&](auto ptTag) {
      using PT = typename decltype(ptTag)::type;
      static thread_local bool done = false;
      w9SmemOnce(gridOutRowColIn8_16x4_384K<PT, false>, done, smem16);
      gridOutRowColIn8_16x4_384K<PT, false><<<g16, 256, smem16, stream>>>(
        g8Row, Wo, pair, gSc, gOf, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8, n, NK, NP_Q, heads, alphaOut, alphaQkvg, qScaleLog2e);
    };
    if (pairBf16) go16(BF{}); else go16(FL{});
    return;
  }
  if (n > 256) {
    constexpr size_t smem128x1 = 100352;
    dim3 g128x1(8u, (unsigned)((NK + 127) / 128), (unsigned)((n + 7) / 8));
    auto go128x1 = [&](auto ptTag, auto csTag, auto g4Tag) {
      using PT = typename decltype(ptTag)::type;
      constexpr bool CS = decltype(csTag)::value;
      constexpr bool G4 = decltype(g4Tag)::value;
      static thread_local bool done = false;
      w9SmemOnce(gridOutRowColIn8_128x1_384K<PT, CS, G4>, done, smem128x1);
      gridOutRowColIn8_128x1_384K<PT, CS, G4><<<g128x1, 512, smem128x1, stream>>>(
        g8Row, Wo, pair, gSc, gOf, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
        n, NK, NP_Q, heads, alphaOut, alphaQkvg, qScaleLog2e);
    };
    auto dG4 = [&](auto pt, auto csT) {
      if (g4Mode) go128x1(pt, csT, std::true_type{});
      else        go128x1(pt, csT, std::false_type{});
    };
    auto dCs128x1 = [&](auto pt) { if (csStore) dG4(pt, std::true_type{}); else dG4(pt, std::false_type{}); };
    if (pairBf16) dCs128x1(BF{}); else dCs128x1(FL{});
    return;
  }
  (void)g4Mode;
  if (n > 512) {
    constexpr size_t smem192 = 98304;
    dim3 g192((unsigned)(NK / 64), (unsigned)((n + 2) / 3));
    auto go192 = [&](auto ptTag, auto csTag) {
      using PT = typename decltype(ptTag)::type;
      constexpr bool CS = decltype(csTag)::value;
      static thread_local bool done = false;
      w9SmemOnce(gridOutRowColIn8_64x3_384K<PT, CS>, done, smem192);
      gridOutRowColIn8_64x3_384K<PT, CS><<<g192, 384, smem192, stream>>>(
        g8Row, Wo, pair, gSc, gOf, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
        n, NK, NP_Q, heads, alphaOut, alphaQkvg, qScaleLog2e);
    };
    auto dCs192 = [&](auto pt) { if (csStore) go192(pt, std::true_type{}); else go192(pt, std::false_type{}); };
    if (pairBf16) dCs192(BF{}); else dCs192(FL{});
    return;
  }
  constexpr size_t smem = 98304;  // 96 KB <= 99 KB (64x2 tile, 512 thr WM=8 WN=2 Register-A, 0 spills!)
  dim3 g((unsigned)(NK / 64), (unsigned)((n + 1) / 2));
  auto go = [&](auto ptTag, auto csTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool CS = decltype(csTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(gridOutRowColIn8_384K<PT, CS>, done, smem);
    gridOutRowColIn8_384K<PT, CS><<<g, 512, smem, stream>>>(
      g8Row, Wo, pair, gSc, gOf, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8, n, NK, NP_Q, heads, alphaOut, alphaQkvg, qScaleLog2e);
  };
  auto dCs = [&](auto pt) { if (csStore) go(pt, std::true_type{}); else go(pt, std::false_type{}); };
  if (pairBf16) dCs(BF{}); else dCs(FL{});
}

void launchOpmOutH16_384(bool pairBf16, const half* Pm, const half* Wo, const float* outputB,
                         const float* norm, float* pair, int i0, int bi, int n,
                         bool biasAfterNorm, float xs, cudaStream_t stream) {
  constexpr size_t smem = 3 * (4096 + 24576);  // 86016 B
  dim3 g((unsigned)((n + 63) / 64), (unsigned)bi);
  if (pairBf16) {
    static thread_local bool done = false;
    w9SmemOnce(opmOutH16_384K<__nv_bfloat16>, done, smem);
    opmOutH16_384K<__nv_bfloat16><<<g, 384, smem, stream>>>(Pm, Wo, outputB, norm, pair, i0, n, biasAfterNorm, xs);
  } else {
    static thread_local bool done = false;
    w9SmemOnce(opmOutH16_384K<float>, done, smem);
    opmOutH16_384K<float><<<g, 384, smem, stream>>>(Pm, Wo, outputB, norm, pair, i0, n, biasAfterNorm, xs);
  }
}

void packOpmWo8(const half* Wo, F8* out, float wScale, cudaStream_t stream) {
  packOpmWo8K<<<(393216 + 255) / 256, 256, 0, stream>>>(Wo, out, wScale);
}

void launchOpmTransposeQuantLR8(const half* L, const half* R, F8* L8, F8* R8,
                                int S, int Sp, int nO, float scale, cudaStream_t stream) {
  dim3 g((unsigned)((Sp + 31) / 32), (unsigned)((nO + 31) / 32), 2);
  dim3 b(32, 8);
  opmTransposeQuantLR8K<<<g, b, 0, stream>>>(L, R, L8, R8, S, Sp, nO, scale);
}

void launchOpmOut8_384(bool pairBf16, const F8* P8, const F8* Wo8, const float* outputB,
                       const float* norm, float* pair, int i0, int bi, int n,
                       bool biasAfterNorm, float xs, cudaStream_t stream) {
  constexpr size_t smem = 4 * (2048 + 12288);  // 57344 B (4-stage pipeline, 0 spills!)
  dim3 g((unsigned)((n + 63) / 64), (unsigned)bi);
  if (pairBf16) {
    static thread_local bool done = false;
    w9SmemOnce(opmOut8_384K<__nv_bfloat16>, done, smem);
    opmOut8_384K<__nv_bfloat16><<<g, 384, smem, stream>>>(P8, Wo8, outputB, norm, pair, i0, n, biasAfterNorm, xs);
  } else {
    static thread_local bool done = false;
    w9SmemOnce(opmOut8_384K<float>, done, smem);
    opmOut8_384K<float><<<g, 384, smem, stream>>>(P8, Wo8, outputB, norm, pair, i0, n, biasAfterNorm, xs);
  }
}

void launchOpmOutTriIn8_384(const F8* P8, const F8* Wo8, const float* outputB,
                            const float* norm, float* pair, int i0, int bi, int n, int np, size_t cs,
                            bool biasAfterNorm, float xs,
                            const float* nextMask, const float* nextTriSc, const float* nextTriOf,
                            const F8* WpNext, float alphaNext,
                            F8* aOut, F8* bOut, F8* t2Out, cudaStream_t stream) {
  constexpr size_t smem = 98304;
  dim3 g((unsigned)((np + 63) / 64), (unsigned)bi);
  static thread_local bool done = false;
  w9SmemOnce(opmOutTriIn8_384K, done, smem);
  opmOutTriIn8_384K<<<g, 384, smem, stream>>>(
    P8, Wo8, outputB, norm, pair, i0, n, np, cs, biasAfterNorm, xs,
    nextMask, nextTriSc, nextTriOf, WpNext, alphaNext, aOut, bOut, t2Out);
}

// ============================================================================
// Wave 23 Pillar 23.4: SMEM-Resident FP8 C = 64 Template Stack
// ============================================================================
__global__ void packWeight8_64x64K(const half* __restrict__ W, F8* __restrict__ out, int K, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)K * 64;
  if (idx >= total) return;
  int kc = (int)(idx >> 12);
  int rem = (int)(idx & 4095);
  int ln = rem >> 6, lk = rem & 63;
  out[idx] = F8(__half2float(W[(size_t)(kc * 64 + lk) * 64 + ln]) * s);
}

// 256 thr (8 warps x 16 rows = R=128 rows/CTA), 28672 B SMEM -> 3 CTAs/SM = 24 warps/SM!
template <class PT, bool TR>
__global__ void __launch_bounds__(256, 3)
triInFused8_64K(const float* __restrict__ pair, const float* __restrict__ mask,
                const float* __restrict__ sc, const float* __restrict__ of,
                const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                int n, int np, size_t cs, float alpha) {
#if W9_SM89
  constexpr int C = 64, R = 128;
  extern __shared__ __align__(16) unsigned char smem[];  // 20480 (Wp) + 8192 (8x1024 myXs/myEs) = 28672 B
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * np;
  const size_t row0 = (size_t)blockIdx.x * R;

  // Load entire 20480 B Wp (t=0: 8KB, t=1: 8KB, t=2: 4KB) into smem[0..20480) via 5 unconditional cp.async/thr!
  const unsigned char* wpB = reinterpret_cast<const unsigned char*>(Wp);
  w9CpAsync16(smem + 0     + w9Sw64b(tid >> 2, (tid & 3) << 4),         wpB + tid * 16, true);
  w9CpAsync16(smem + 0     + w9Sw64b((tid + 256) >> 2, (tid & 3) << 4), wpB + (tid + 256) * 16, true);
  w9CpAsync16(smem + 8192  + w9Sw64b(tid >> 2, (tid & 3) << 4),         wpB + 8192 + tid * 16, true);
  w9CpAsync16(smem + 8192  + w9Sw64b((tid + 256) >> 2, (tid & 3) << 4), wpB + 8192 + (tid + 256) * 16, true);
  w9CpAsync16(smem + 16384 + w9Sw64b(tid >> 2, (tid & 3) << 4),         wpB + 16384 + tid * 16, true);
  w9CpCommit();

  // Simultaneously norm each warp's 16 rows into warp-private myXs [20480..28672)
  unsigned char* myXs = smem + 20480 + warp * 1024;
  float2 sc2 = __ldg(reinterpret_cast<const float2*>(sc + lane * 2));
  float2 of2 = __ldg(reinterpret_cast<const float2*>(of + lane * 2));
  const size_t q0 = row0 + (size_t)(warp * 16);
  for (int lr = 0; lr < 16; ++lr) {
    size_t q = q0 + (size_t)lr;
    bool real = false; size_t pr = 0;
    if (q < pp) {
      unsigned uq = (unsigned)q, ii = uq / (unsigned)np, jj = uq - ii * (unsigned)np;
      if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
    }
    float2 v2;
    if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
      uint32_t u = real ? *reinterpret_cast<const uint32_t*>(reinterpret_cast<const __nv_bfloat16*>(pair) + pr * C + lane * 2) : 0u;
      v2 = w9UnpackBf2(u);
    } else {
      v2 = real ? *reinterpret_cast<const float2*>(pair + pr * C + lane * 2) : make_float2(0.f, 0.f);
    }
    float s = v2.x + v2.y, ss = v2.x * v2.x + v2.y * v2.y;
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s * (1.f / 64.f), inv = rsqrtf(fmaxf(ss * (1.f / 64.f) - mean * mean, 0.f) + 1e-5f);
    *reinterpret_cast<unsigned short*>(myXs + w9Sw64b(lr, lane * 2)) = w9F2ToE4m3(
      ((v2.x - mean) * inv * sc2.x + of2.x) * XN_SCALE,
      ((v2.y - mean) * inv * sc2.y + of2.y) * XN_SCALE);
  }
  __syncwarp();

  uint32_t xa0[4], xa1[4];
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  w9Ldsm4(xa0, myXs + aLoc);
  w9Ldsm4(xa1, myXs + (aLoc ^ 32));
  __syncwarp();

  w9CpWait<0>();
  __syncthreads();

  auto maskVal = [&](size_t q) -> float {
    if (q >= pp) return 0.f;
    unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
    if (ii >= (unsigned)n || jj >= (unsigned)n) return 0.f;
    if (!mask) return 1.f;
    size_t pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj);
    return mask[pr];
  };
  float msk0 = maskVal(q0 + (size_t)g);
  float msk1 = maskVal(q0 + (size_t)(g + 8));

  const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const unsigned char* BsT = smem + t * 8192;
#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
      const unsigned char* Bs = BsT + wn * 4096;
      uint32_t acc[8][2] = {};
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
      }
      F8* Tw = reinterpret_cast<F8*>(myXs);  // [32 (16 a + 16 b)][16 r] = 512 B (warp-private!)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        float2 p0 = __half22float2(w9AsH2(acc[j][0])),     p1 = __half22float2(w9AsH2(acc[j][1]));
        float2 qq0 = __half22float2(w9AsH2(acc[j + 4][0])), qq1 = __half22float2(w9AsH2(acc[j + 4][1]));
        Tw[chl * 16 + g]            = F8((p0.x * alpha) * w9SigmH(qq0.x * alpha) * msk0);
        Tw[chl * 16 + g + 8]        = F8((p1.x * alpha) * w9SigmH(qq1.x * alpha) * msk1);
        Tw[(16 + chl) * 16 + g]     = F8((p0.y * alpha) * w9SigmH(qq0.y * alpha) * msk0);
        Tw[(16 + chl) * 16 + g + 8] = F8((p1.y * alpha) * w9SigmH(qq1.y * alpha) * msk1);
      }
      __syncwarp();
      if (q0 < cs) {
        if (lane < 16) {
          w9Store16<true>(a + (size_t)(t * 32 + wn * 16 + lane) * cs + q0, *reinterpret_cast<const uint4*>(Tw + lane * 16));
        } else {
          w9Store16<true>(b + (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + q0, *reinterpret_cast<const uint4*>(Tw + lane * 16));
        }
      }
      __syncwarp();
    }
  }
  {
    const unsigned char* Bs = smem + 16384;
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
      w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
      w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
      w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
      w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
      w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
    }
    F8* Os = reinterpret_cast<F8*>(myXs);  // [16 r][64 c] = 1024 B (warp-private!)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      float2 f0 = __half22float2(w9AsH2(acc[j][0])), f1 = __half22float2(w9AsH2(acc[j][1]));
      *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * alpha, f0.y * alpha);
      *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alpha, f1.y * alpha);
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
      size_t q = q0 + (size_t)lr;
      if (q < pp) {
        size_t dstRow = q;
        if constexpr (TR) {
          unsigned u = (unsigned)q, iq = u / (unsigned)np;
          dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
        }
        w9Store16<true>(t2 + dstRow * C + c16, *reinterpret_cast<const uint4*>(Os + lr * 64 + c16));
      }
    }
  }
#endif
}

// 256 thr (8 warps x 16 rows = R=128 rows/CTA), 28672 B SMEM -> 3 CTAs/SM = 24 warps/SM!
__global__ void __launch_bounds__(256, 3)
triOut8E4_64K(const F8* __restrict__ prod, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
              const F8* __restrict__ Wp, const F8* __restrict__ t2, float* __restrict__ pair,
              int n, int np, size_t cs, float alpha, float eps) {
#if W9_SM89
  constexpr int C = 64, R = 128;
  extern __shared__ __align__(16) unsigned char smem[];  // 4096 (Wout) + 8192 (Ps) + 16384 (8x2048 myOs) = 28672 B
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * np;
  const size_t row0 = (size_t)blockIdx.x * R;

  // Load 4096 B Wout into [0..4096) and 8192 B prod [64 ch x 128 rows] into [4096..12288)
  w9CpAsync16(smem + w9Sw64b(tid >> 2, (tid & 3) << 4), reinterpret_cast<const unsigned char*>(Wp) + tid * 16, true);
  F8* Ps = reinterpret_cast<F8*>(smem + 4096);
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    int u = tid + it * 256;
    int c = u >> 3, r16 = (u & 7) << 4;
    bool ok = (row0 + (size_t)r16) < cs;
    w9CpAsync16(Ps + w9PSw128_16(c, r16), prod + (size_t)c * cs + (ok ? (row0 + (size_t)r16) : 0), ok);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  half* myOs = reinterpret_cast<half*>(smem + 12288 + warp * 2048);
  unsigned char* myXs = reinterpret_cast<unsigned char*>(myOs);
  float2 sc2 = __ldg(reinterpret_cast<const float2*>(cnScale + lane * 2));
  float2 of2 = __ldg(reinterpret_cast<const float2*>(cnOffset + lane * 2));
  const int c0 = lane * 2;
  for (int lr = 0; lr < 16; ++lr) {
    int rFull = warp * 16 + lr;
    float v0 = float(Ps[w9PSw128_16(c0,     rFull)]);
    float v1 = float(Ps[w9PSw128_16(c0 + 1, rFull)]);
    float s = v0 + v1;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s * (1.f / 64.f);
    float d0 = v0 - mean, d1 = v1 - mean;
    float q = d0 * d0 + d1 * d1;
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    float inv = rsqrtf(q * (1.f / 64.f) + eps);
    *reinterpret_cast<unsigned short*>(myXs + w9Sw64b(lr, c0)) = w9F2ToE4m3(
      (d0 * inv * sc2.x + of2.x) * XN_SCALE,
      (d1 * inv * sc2.y + of2.y) * XN_SCALE);
  }
  __syncwarp();

  uint32_t xa0[4], xa1[4];
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  w9Ldsm4(xa0, myXs + aLoc);
  w9Ldsm4(xa1, myXs + (aLoc ^ 32));
  __syncwarp();

  const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  uint32_t acc[8][2] = {};
#pragma unroll
  for (int nj = 0; nj < 4; ++nj) {
    uint32_t bf0[4], bf1[4];
    w9Ldsm4(bf0, smem + bBase0 + nj * 1024);
    w9Ldsm4(bf1, smem + (bBase0 ^ 32) + nj * 1024);
    w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
    w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
    w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
    w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int col = j * 8 + tig * 2;
    *reinterpret_cast<uint32_t*>(myOs + g * C + col)       = acc[j][0];
    *reinterpret_cast<uint32_t*>(myOs + (g + 8) * C + col) = acc[j][1];
  }
  __syncwarp();

  const int c4 = (lane & 15) * 4, rHalf = lane >> 4;
  const size_t q0 = row0 + (size_t)(warp * 16);
#pragma unroll
  for (int lr = 0; lr < 16; lr += 2) {
    size_t q = q0 + (size_t)(lr + rHalf);
    if (q < pp) {
      unsigned uq = (unsigned)q, ii = uq / (unsigned)np, jj = uq - ii * (unsigned)np;
      if (ii < (unsigned)n && jj < (unsigned)n) {
        float* dst = pair + ((size_t)ii * n + jj) * C + c4;
        float4 pv = *reinterpret_cast<const float4*>(dst);
        uint2 dw = *reinterpret_cast<const uint2*>(myOs + (lr + rHalf) * C + c4);
        uint32_t gq = *reinterpret_cast<const uint32_t*>(t2 + q * C + c4);
        __nv_fp8x4_e4m3 g4; g4.__x = gq;
        float4 gf = float4(g4);
        const half2* dd = reinterpret_cast<const half2*>(&dw);
        float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
        pv.x += (y0.x * alpha) * w9SigmH(gf.x);
        pv.y += (y0.y * alpha) * w9SigmH(gf.y);
        pv.z += (y1.x * alpha) * w9SigmH(gf.z);
        pv.w += (y1.y * alpha) * w9SigmH(gf.w);
        *reinterpret_cast<float4*>(dst) = pv;
      }
    }
  }
#endif
}

// 128 thr (4 warps x 16 pos = 64 pos/CTA), SMEM = HEADS*8192 + 1024 + 4*1024 <= 37888 B -> 2 CTAs/SM!
template <bool TR, int HEADS>
__global__ void __launch_bounds__(128, 2)
lnQkvgBias8_64K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                F8* __restrict__ bias8, int n, int NK, int NP_Q, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 64, Wd = HEADS * 32, WQ_BYTES = HEADS * 8192;
  extern __shared__ __align__(16) unsigned char smem[];  // WQ_BYTES + 1024 (Wb) + 4096 (4x1024 myXs/myEs)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int k0 = (int)blockIdx.x * 64;
  const size_t r = (size_t)blockIdx.y;

  // Load entire Wqkvg (HEADS x 8KB) + Wbias8 (1KB) into smem
  const unsigned char* wqB = reinterpret_cast<const unsigned char*>(Wqkvg);
#pragma unroll
  for (int t = 0; t < HEADS; ++t) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int u = tid + it * 128;
      w9CpAsync16(smem + t * 8192 + w9Sw64b(u >> 2, (u & 3) << 4), wqB + (size_t)t * 8192 + u * 16, true);
    }
  }
  unsigned char* Wb = smem + WQ_BYTES;
  if (tid < 64) {
    w9CpAsync16(Wb + w9Sw64b(tid >> 2, (tid & 3) << 4), reinterpret_cast<const unsigned char*>(Wbias8) + tid * 16, true);
  }
  w9CpCommit();

  // Simultaneously norm 16 positions per warp into warp-private myXs
  unsigned char* myXs = smem + WQ_BYTES + 1024 + warp * 1024;
  float2 sc2 = __ldg(reinterpret_cast<const float2*>(sc + lane * 2));
  float2 of2 = __ldg(reinterpret_cast<const float2*>(of + lane * 2));
  const int dcOffW = warp * 16;
  for (int lr = 0; lr < 16; ++lr) {
    int pos = k0 + dcOffW + lr;
    bool real = pos < n;
    size_t pr = real ? (TR ? ((size_t)pos * n + r) : (r * n + (size_t)pos)) : 0;
    float2 v2 = real ? *reinterpret_cast<const float2*>(pair + pr * C + lane * 2) : make_float2(0.f, 0.f);
    float s = v2.x + v2.y, ss = v2.x * v2.x + v2.y * v2.y;
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s * (1.f / 64.f), inv = rsqrtf(fmaxf(ss * (1.f / 64.f) - mean * mean, 0.f) + 1e-5f);
    *reinterpret_cast<unsigned short*>(myXs + w9Sw64b(lr, lane * 2)) = w9F2ToE4m3(
      ((v2.x - mean) * inv * sc2.x + of2.x) * XN_SCALE,
      ((v2.y - mean) * inv * sc2.y + of2.y) * XN_SCALE);
  }
  __syncwarp();

  uint32_t xa0[4], xa1[4];
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  w9Ldsm4(xa0, myXs + aLoc);
  w9Ldsm4(xa1, myXs + (aLoc ^ 32));
  __syncwarp();

  w9CpWait<0>();
  __syncthreads();

  const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
#pragma unroll
  for (int sub = 0; sub < HEADS * 2; ++sub) {
    const int t = sub >> 1, wn = sub & 1;
    const int kind = (HEADS == 2) ? sub : (sub >> 1);
    const int chunk64 = (HEADS == 2) ? 0 : (sub & 1);
    const unsigned char* Bs = smem + t * 8192 + wn * 4096;
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
      w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
      w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
      w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
      w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
      w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
    }
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* myVt = myXs;  // [64 ch][16 pos] = 1024 B (warp-private!)
      int p0 = w9VtPerm64(g), p1 = w9VtPerm64(g + 8);
      bool ok0 = (k0 + dcOffW + g < n), ok1 = (k0 + dcOffW + g + 8 < n);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w9AsH2(acc[j][0]));
          unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
          myVt[col * 16 + p0]       = (unsigned char)(e0 & 0xFF);
          myVt[(col + 1) * 16 + p0] = (unsigned char)(e0 >> 8);
        } else { myVt[col * 16 + p0] = 0; myVt[(col + 1) * 16 + p0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w9AsH2(acc[j][1]));
          unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
          myVt[col * 16 + p1]       = (unsigned char)(e1 & 0xFF);
          myVt[(col + 1) * 16 + p1] = (unsigned char)(e1 >> 8);
        } else { myVt[col * 16 + p1] = 0; myVt[(col + 1) * 16 + p1] = 0; }
      }
      __syncwarp();
      const size_t rowBase = r * Wd + chunk64 * 64;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int ch = it * 32 + lane;
        w9Store16<true>(Vt8 + (rowBase + ch) * (size_t)NK + k0 + dcOffW, *reinterpret_cast<const uint4*>(myVt + ch * 16));
      }
      __syncwarp();
    } else {
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      const int seqStride = (kind == 1) ? NK : n;
      unsigned char* myOs = myXs;  // [16 pos][64 cols] = 1024 B (warp-private!)
      const int hBase = chunk64 * 2;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w9AsH2(acc[j][0])), f1 = __half22float2(w9AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
      int pos = k0 + dcOffW + lr;
      if (pos < n) {
        w9Store16<true>(dst + ((r * HEADS + hBase)     * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + d16));
        w9Store16<true>(dst + ((r * HEADS + hBase + 1) * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + 32 + d16));
      } else if (kind == 1) {
        uint4 z = make_uint4(0, 0, 0, 0);
        w9Store16<true>(dst + ((r * HEADS + hBase)     * (size_t)NK + pos) * 32 + d16, z);
        w9Store16<true>(dst + ((r * HEADS + hBase + 1) * (size_t)NK + pos) * 32 + d16, z);
      }
      __syncwarp();
    }
  }

  // Bias E5M2 head-major [HEADS, NP_Q, NK] (L2-cached CS=false, 0 extra __syncthreads()!)
  uint32_t bf0[4], bf1[4];
  w9Ldsm4(bf0, Wb + bBase0);
  w9Ldsm4(bf1, Wb + (bBase0 ^ 32));
  float bacc[4] = {};
  w9Mma8f(bacc, xa0, bf0[0], bf0[1]);
  w9Mma8f(bacc, xa1, bf1[0], bf1[1]);
  const float kLog = W9_LOG2E / XN_SCALE;
  const int h = tig * 2;
  unsigned char* myB = myXs;  // [HEADS][16] <= 64 B (warp-private!)
  if (h < HEADS) {
    float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
    int d0 = w9Perm16(g), d1 = w9Perm16(g + 8);
    bool ok0 = (k0 + dcOffW + g < n), ok1 = (k0 + dcOffW + g + 8 < n);
    myB[h * 16 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[0] * s0) : (unsigned char)0xFBu;
    myB[(h + 1) * 16 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[1] * s1) : (unsigned char)0xFBu;
    myB[h * 16 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[2] * s0) : (unsigned char)0xFBu;
    myB[(h + 1) * 16 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[3] * s1) : (unsigned char)0xFBu;
  }
  __syncwarp();
  if (lane < HEADS) {
    w9Store16<false>(bias8 + ((size_t)lane * NP_Q + r) * (size_t)NK + k0 + dcOffW,
                     *reinterpret_cast<const uint4*>(myB + lane * 16));
  }
#endif
}

// 256 thr (WM=4 WN=2, 64 pos x 64 C), SMEM <= 24576 B -> 3 CTAs/SM = 24 warps/SM!
template <bool TR_OUT, int HEADS>
__global__ void __launch_bounds__(256, 3)
gridOut8Hm_64K(const F8* __restrict__ X8, const F8* __restrict__ Wp, float* __restrict__ pair,
               int n, float alpha) {
#if W9_SM89
  constexpr int C = 64, Wd = HEADS * 32, KC = HEADS / 2;
  extern __shared__ __align__(16) unsigned char smem[];  // KC*4096 (Wo) + KC*4096 (Xs) + 8192 (Os) <= 24576 B
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=4 (0..3), WN=2 (0..1)
  const int k0 = TR_OUT ? ((int)blockIdx.y * 64) : ((int)blockIdx.x * 64);
  const size_t r = TR_OUT ? (size_t)blockIdx.x : (size_t)blockIdx.y;

  // Load Wo (KC x 4KB) into [0..KC*4096) and X8 (HEADS x 64 pos x 32 B = KC x 4KB) into Xs
  const unsigned char* wpB = reinterpret_cast<const unsigned char*>(Wp);
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    w9CpAsync16(smem + kc * 4096 + w9Sw64b(tid >> 2, (tid & 3) << 4), wpB + (size_t)kc * 4096 + tid * 16, true);
  }
  unsigned char* Xs = smem + KC * 4096;
#pragma unroll
  for (int it = 0; it < KC; ++it) {
    int u = tid + it * 256;
    int h = u >> 7, rem = u & 127;
    int rLd = rem >> 1, d16 = (rem & 1) << 4;
    bool okLd = (k0 + rLd) < n;
    int kc = h >> 1, ck = ((h & 1) << 5) | d16;
    const F8* src = X8 + ((r * HEADS + h) * (size_t)n + (okLd ? (k0 + rLd) : 0)) * 32 + d16;
    w9CpAsync16(Xs + (rLd >> 4) * (16 * Wd) + kc * 1024 + w9Sw64b(rLd & 15, ck), src, okLd);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 32 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);
  uint32_t acc[4][2] = {};
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    const unsigned char* myXs = Xs + wm * (16 * Wd) + kc * 1024;
    uint32_t a0[4], a1[4];
    w9Ldsm4(a0, myXs + aLoc);
    w9Ldsm4(a1, myXs + (aLoc ^ 32));
    const unsigned char* Bs = smem + kc * 4096;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, Bs + bBase + nj * 1024);
      w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
      w9Mma8h(acc[2 * nj],     a0, bf0[0], bf0[1]);
      w9Mma8h(acc[2 * nj + 1], a0, bf0[2], bf0[3]);
      w9Mma8h(acc[2 * nj],     a1, bf1[0], bf1[1]);
      w9Mma8h(acc[2 * nj + 1], a1, bf1[2], bf1[3]);
    }
  }
  half* Os = reinterpret_cast<half*>(smem + KC * 8192);  // [64 pos][64 half] = 8192 B
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int col = wn * 32 + j * 8 + tig * 2;
    *reinterpret_cast<uint32_t*>(Os + (wm * 16 + g) * C + col)     = acc[j][0];
    *reinterpret_cast<uint32_t*>(Os + (wm * 16 + g + 8) * C + col) = acc[j][1];
  }
  __syncthreads();
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int u = tid + it * 256;
    int posRel = u >> 4, c4 = (u & 15) << 2;
    int pos = k0 + posRel;
    if (pos < n) {
      size_t pr = TR_OUT ? ((size_t)pos * n + r) : (r * n + (size_t)pos);
      float* dst = pair + pr * C + c4;
      float4 pv = *reinterpret_cast<const float4*>(dst);
      uint2 dw = *reinterpret_cast<const uint2*>(Os + posRel * C + c4);
      const half2* dd = reinterpret_cast<const half2*>(&dw);
      float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
      pv.x += y0.x * alpha; pv.y += y0.y * alpha; pv.z += y1.x * alpha; pv.w += y1.y * alpha;
      *reinterpret_cast<float4*>(dst) = pv;
    }
  }
#endif
}

void packWeight8_64x64(const half* W, F8* out, int K, float wScale, cudaStream_t stream) {
  size_t total = (size_t)K * 64;
  packWeight8_64x64K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W, out, K, wScale);
}

void launchTriInFused8_64(bool tr, const float* pair, const float* mask,
                          const float* sc, const float* of, const F8* Wp,
                          F8* a8, F8* b8, F8* t2, int n, int np, size_t cs,
                          float alpha, cudaStream_t stream, bool pairBf16) {
  constexpr size_t smem = 28672;
  unsigned nb = (unsigned)(((size_t)np * np + 127) / 128);
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w9SmemOnce((triInFused8_64K<PT, TR>), done, smem);
    triInFused8_64K<PT, TR><<<nb, 256, smem, stream>>>(pair, mask, sc, of, Wp, a8, b8, t2, n, np, cs, alpha);
  };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchTriOut8E4_64(const F8* prod, const float* cnScale, const float* cnOffset,
                        const F8* Wp, const F8* t2, float* pair,
                        int n, int np, size_t cs, float alpha, float eps, cudaStream_t stream) {
  constexpr size_t smem = 28672;
  unsigned nb = (unsigned)(((size_t)np * np + 127) / 128);
  static thread_local bool done = false;
  w9SmemOnce(triOut8E4_64K, done, smem);
  triOut8E4_64K<<<nb, 256, smem, stream>>>(prod, cnScale, cnOffset, Wp, t2, pair, n, np, cs, alpha, eps);
}

void launchLnQkvgBias8_64(bool tr, bool swapBias, const float* pair,
                          const float* sc, const float* of,
                          const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                          F8* Q8, F8* K8, F8* Vt8, F8* G8, F8* bias8,
                          int n, int NK, int NP_Q, int heads,
                          float alphaQkvg, float qScaleLog2e, cudaStream_t stream) {
  (void)swapBias;
  dim3 g((unsigned)(NK / 64), (unsigned)n);
  auto go = [&](auto trTag, auto hTag) {
    constexpr bool TR = decltype(trTag)::value;
    constexpr int H = decltype(hTag)::value;
    constexpr size_t smem = (size_t)H * 8192 + 1024 + 4096;
    static thread_local bool done = false;
    w9SmemOnce(lnQkvgBias8_64K<TR, H>, done, smem);
    lnQkvgBias8_64K<TR, H><<<g, 128, smem, stream>>>(pair, sc, of, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8, n, NK, NP_Q, alphaQkvg, qScaleLog2e);
  };
  if (heads == 2) {
    if (tr) go(std::true_type{}, std::integral_constant<int, 2>{});
    else    go(std::false_type{}, std::integral_constant<int, 2>{});
  } else {
    if (tr) go(std::true_type{}, std::integral_constant<int, 4>{});
    else    go(std::false_type{}, std::integral_constant<int, 4>{});
  }
}

void launchGridOut8Hm_64(bool trOut, const F8* X8, const F8* Wp, float* pair,
                         int n, int heads, float alpha, cudaStream_t stream) {
  dim3 g = trOut ? dim3((unsigned)n, (unsigned)((n + 63) / 64)) : dim3((unsigned)((n + 63) / 64), (unsigned)n);
  auto go = [&](auto trTag, auto hTag) {
    constexpr bool TR = decltype(trTag)::value;
    constexpr int H = decltype(hTag)::value;
    constexpr size_t smem = (size_t)(H / 2) * 8192 + 8192;
    static thread_local bool done = false;
    w9SmemOnce(gridOut8Hm_64K<TR, H>, done, smem);
    gridOut8Hm_64K<TR, H><<<g, 256, smem, stream>>>(X8, Wp, pair, n, alpha);
  };
  if (heads == 2) {
    if (trOut) go(std::true_type{}, std::integral_constant<int, 2>{});
    else       go(std::false_type{}, std::integral_constant<int, 2>{});
  } else {
    if (trOut) go(std::true_type{}, std::integral_constant<int, 4>{});
    else       go(std::false_type{}, std::integral_constant<int, 4>{});
  }
}

// ============================================================================
// Wave 42 Pillar 4: Cross-Fused SMEM-Resident FP8 C = 64 Template Stack (bf16 pair, 0 spills!)
//   1) triOutInFused8_64K        (256 thr, 28672 B = 3 CTAs/SM)
//   2) triOutGridRowIn8_64K      (128 thr, 21504/37888 B = 3/2 CTAs/SM)
//   3) gridOutRowColIn8_64K      (128 thr, 21504/37888 B = 3/2 CTAs/SM)
//   4) gridOutColPairTrans8_64K  (128 thr, 32768 B = 3 CTAs/SM; fuses nextTri OR before+outLN+summed!)
// ============================================================================
template <class PT>
__global__ void __launch_bounds__(256, 3)
triOutInFused8_64K(const F8* __restrict__ prodOut, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                   const F8* __restrict__ WpOut, const F8* __restrict__ t2Out, float* __restrict__ pair,
                   const float* __restrict__ mask, const float* __restrict__ inSc, const float* __restrict__ inOf,
                   const F8* __restrict__ WpIn, F8* __restrict__ aIn, F8* __restrict__ bIn, F8* __restrict__ t2In,
                   int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn) {
#if W9_SM89
  constexpr int C = 64, R = 128;
  extern __shared__ __align__(16) unsigned char smem[];  // 28672 B -> 3 CTAs/SM
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * np;
  const size_t row0 = (size_t)blockIdx.x * R;
  const size_t q0 = row0 + (size_t)(warp * 16);
  const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);

  // Phase 1: WpOut [0..4096) + Ps [4096..12288) -> centerNorm -> WpOut MMA -> myOs [12288..28672)
  w9CpAsync16(smem + w9Sw64b(tid >> 2, (tid & 3) << 4), reinterpret_cast<const unsigned char*>(WpOut) + tid * 16, true);
  F8* Ps = reinterpret_cast<F8*>(smem + 4096);
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    int u = tid + it * 256;
    int c = u >> 3, r16 = (u & 7) << 4;
    bool ok = (row0 + (size_t)r16) < cs;
    w9CpAsync16(Ps + w9PSw128_16(c, r16), prodOut + (size_t)c * cs + (ok ? (row0 + (size_t)r16) : 0), ok);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  half* myOs = reinterpret_cast<half*>(smem + 12288 + warp * 2048);
  unsigned char* myXs = reinterpret_cast<unsigned char*>(myOs);
  {
    float2 sc2 = __ldg(reinterpret_cast<const float2*>(cnScale + lane * 2));
    float2 of2 = __ldg(reinterpret_cast<const float2*>(cnOffset + lane * 2));
    const int c0 = lane * 2;
    for (int lr = 0; lr < 16; ++lr) {
      int rFull = warp * 16 + lr;
      float v0 = float(Ps[w9PSw128_16(c0,     rFull)]);
      float v1 = float(Ps[w9PSw128_16(c0 + 1, rFull)]);
      float s = v0 + v1;
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s * (1.f / 64.f);
      float d0 = v0 - mean, d1 = v1 - mean;
      float q = d0 * d0 + d1 * d1;
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q * (1.f / 64.f) + epsOut);
      *reinterpret_cast<unsigned short*>(myXs + w9Sw64b(lr, c0)) = w9F2ToE4m3(
        (d0 * inv * sc2.x + of2.x) * XN_SCALE,
        (d1 * inv * sc2.y + of2.y) * XN_SCALE);
    }
    __syncwarp();
    uint32_t xa0[4], xa1[4];
    w9Ldsm4(xa0, myXs + aLoc);
    w9Ldsm4(xa1, myXs + (aLoc ^ 32));
    __syncwarp();
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, smem + bBase0 + nj * 1024);
      w9Ldsm4(bf1, smem + (bBase0 ^ 32) + nj * 1024);
      w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
      w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
      w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
      w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(myOs + g * C + col)       = acc[j][0];
      *reinterpret_cast<uint32_t*>(myOs + (g + 8) * C + col) = acc[j][1];
    }
  }
  __syncthreads();

  // Phase 2: pair RMW + inLN into dead [0..8192) -> preload xa0, xa1!
  uint32_t xa0[4], xa1[4];
  {
    unsigned char* myXs2 = smem + warp * 1024;
    float2 sc2 = __ldg(reinterpret_cast<const float2*>(inSc + lane * 2));
    float2 of2 = __ldg(reinterpret_cast<const float2*>(inOf + lane * 2));
    const int c0 = lane * 2;
    for (int lr = 0; lr < 16; ++lr) {
      size_t q = q0 + (size_t)lr;
      bool real = false; unsigned jj = 0, ii = 0;
      if (q < pp) {
        unsigned uq = (unsigned)q; jj = uq / (unsigned)np; ii = uq - jj * (unsigned)np;
        real = (ii < (unsigned)n && jj < (unsigned)n);
      }
      float2 v2 = make_float2(0.f, 0.f);
      if (real) {
        size_t pr = (size_t)ii * n + jj;
        size_t qOrig = (size_t)ii * np + jj;
        float2 y = w9UnpackH2(*reinterpret_cast<const uint32_t*>(myOs + lr * C + c0));
        __nv_fp8x2_e4m3 g2; g2.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(t2Out + qOrig * C + c0);
        float2 gf = float2(g2);
        float d0 = (y.x * alphaOut) * w9SigmH(gf.x), d1 = (y.y * alphaOut) * w9SigmH(gf.y);
        if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
          __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + pr * C + c0;
          float2 p = w9UnpackBf2(*reinterpret_cast<const uint32_t*>(dst));
          uint32_t nw = w9PackBf2(p.x + d0, p.y + d1);
          *reinterpret_cast<uint32_t*>(dst) = nw;
          v2 = w9UnpackBf2(nw);
        } else {
          float* dst = pair + pr * C + c0;
          float2 p = *reinterpret_cast<const float2*>(dst);
          v2 = make_float2(p.x + d0, p.y + d1);
          *reinterpret_cast<float2*>(dst) = v2;
        }
      }
      float s = v2.x + v2.y, ss = v2.x * v2.x + v2.y * v2.y;
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s * (1.f / 64.f), inv = rsqrtf(fmaxf(ss * (1.f / 64.f) - mean * mean, 0.f) + 1e-5f);
      *reinterpret_cast<unsigned short*>(myXs2 + w9Sw64b(lr, c0)) = w9F2ToE4m3(
        ((v2.x - mean) * inv * sc2.x + of2.x) * XN_SCALE,
        ((v2.y - mean) * inv * sc2.y + of2.y) * XN_SCALE);
    }
    __syncwarp();
    w9Ldsm4(xa0, myXs2 + aLoc);
    w9Ldsm4(xa1, myXs2 + (aLoc ^ 32));
  }
  __syncthreads();

  // Phase 3: Load 20480 B WpIn into [0..20480) -> emit aIn, bIn (transposed q) and t2In (untransposed)!
  const unsigned char* wpB = reinterpret_cast<const unsigned char*>(WpIn);
  w9CpAsync16(smem + 0     + w9Sw64b(tid >> 2, (tid & 3) << 4),         wpB + tid * 16, true);
  w9CpAsync16(smem + 0     + w9Sw64b((tid + 256) >> 2, (tid & 3) << 4), wpB + (tid + 256) * 16, true);
  w9CpAsync16(smem + 8192  + w9Sw64b(tid >> 2, (tid & 3) << 4),         wpB + 8192 + tid * 16, true);
  w9CpAsync16(smem + 8192  + w9Sw64b((tid + 256) >> 2, (tid & 3) << 4), wpB + 8192 + (tid + 256) * 16, true);
  w9CpAsync16(smem + 16384 + w9Sw64b(tid >> 2, (tid & 3) << 4),         wpB + 16384 + tid * 16, true);
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  auto maskVal = [&](size_t q) -> float {
    if (q >= pp) return 0.f;
    unsigned u = (unsigned)q, jj = u / (unsigned)np, ii = u - jj * (unsigned)np;
    if (ii >= (unsigned)n || jj >= (unsigned)n) return 0.f;
    return mask ? mask[(size_t)ii * n + jj] : 1.f;
  };
  float msk0 = maskVal(q0 + (size_t)g);
  float msk1 = maskVal(q0 + (size_t)(g + 8));
  unsigned char* myEs = smem + 20480 + warp * 1024;

#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const unsigned char* BsT = smem + t * 8192;
#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
      const unsigned char* Bs = BsT + wn * 4096;
      uint32_t acc[8][2] = {};
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
      }
      F8* Tw = reinterpret_cast<F8*>(myEs);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        float2 p0 = w9UnpackH2(acc[j][0]),     p1 = w9UnpackH2(acc[j][1]);
        float2 qq0 = w9UnpackH2(acc[j + 4][0]), qq1 = w9UnpackH2(acc[j + 4][1]);
        Tw[chl * 16 + g]            = F8((p0.x * alphaIn) * w9SigmH(qq0.x * alphaIn) * msk0);
        Tw[chl * 16 + g + 8]        = F8((p1.x * alphaIn) * w9SigmH(qq1.x * alphaIn) * msk1);
        Tw[(16 + chl) * 16 + g]     = F8((p0.y * alphaIn) * w9SigmH(qq0.y * alphaIn) * msk0);
        Tw[(16 + chl) * 16 + g + 8] = F8((p1.y * alphaIn) * w9SigmH(qq1.y * alphaIn) * msk1);
      }
      __syncwarp();
      if (q0 < cs) {
        if (lane < 16) w9Store16<true>(aIn + (size_t)(t * 32 + wn * 16 + lane) * cs + q0, *reinterpret_cast<const uint4*>(Tw + lane * 16));
        else           w9Store16<true>(bIn + (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + q0, *reinterpret_cast<const uint4*>(Tw + lane * 16));
      }
      __syncwarp();
    }
  }
  {
    const unsigned char* Bs = smem + 16384;
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
      w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
      w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
      w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
      w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
      w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
    }
    F8* Os = reinterpret_cast<F8*>(myEs);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      float2 f0 = w9UnpackH2(acc[j][0]), f1 = w9UnpackH2(acc[j][1]);
      *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * alphaIn, f0.y * alphaIn);
      *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alphaIn, f1.y * alphaIn);
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
      size_t q = q0 + (size_t)lr;
      if (q < pp) {
        unsigned u = (unsigned)q, jj = u / (unsigned)np;
        size_t dstRow = (size_t)(u - jj * (unsigned)np) * (unsigned)np + jj;
        w9Store16<true>(t2In + dstRow * C + c16, *reinterpret_cast<const uint4*>(Os + lr * 64 + c16));
      }
    }
  }
#endif
}

template <class PT, int HEADS, bool G4_MODE = false>
__global__ void __launch_bounds__(128, HEADS == 2 ? 3 : 2)
triOutGridRowIn8_64K(const F8* __restrict__ prodIn, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                     const F8* __restrict__ WpOut, const F8* __restrict__ t2In, float* __restrict__ pair,
                     const float* __restrict__ gSc, const float* __restrict__ gOf,
                     const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                     F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                     F8* __restrict__ bias8, int n, int np, int NK, int NP_Q, size_t cs,
                     float alphaOut, float epsOut, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 64, Wd = HEADS * 32, WQ_BYTES = HEADS * 8192;
  extern __shared__ __align__(16) unsigned char smem[];  // >= 21504 B (H=2) / 37888 B (H=4)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int k0 = (int)blockIdx.x * 64;
  const size_t r = (size_t)blockIdx.y;
  const int dcOffW = warp * 16;
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  // Phase 1: WpOut [0..4096) + Ps [4096..8192) -> centerNorm -> WpOut MMA -> myOs [8192..16384)
  const unsigned char* wpB = reinterpret_cast<const unsigned char*>(WpOut);
  w9CpAsync16(smem + w9Sw64b(tid >> 2, (tid & 3) << 4),         wpB + tid * 16, true);
  w9CpAsync16(smem + w9Sw64b((tid + 128) >> 2, (tid & 3) << 4), wpB + (tid + 128) * 16, true);
  F8* Ps = reinterpret_cast<F8*>(smem + 4096);
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    int u = tid + it * 128;
    int c = u >> 2, r16 = (u & 3) << 4;
    bool ok = (k0 + r16) < np;
    w9CpAsync16(Ps + w9PSw64_16(c, r16), prodIn + (size_t)c * cs + r * (size_t)np + (ok ? (k0 + r16) : 0), ok);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  half* myOs = reinterpret_cast<half*>(smem + 8192 + warp * 2048);
  {
    unsigned char* myXs = reinterpret_cast<unsigned char*>(myOs);
    float2 sc2 = __ldg(reinterpret_cast<const float2*>(cnScale + lane * 2));
    float2 of2 = __ldg(reinterpret_cast<const float2*>(cnOffset + lane * 2));
    const int c0 = lane * 2;
    for (int lr = 0; lr < 16; ++lr) {
      int rFull = dcOffW + lr;
      float v0 = float(Ps[w9PSw64_16(c0,     rFull)]);
      float v1 = float(Ps[w9PSw64_16(c0 + 1, rFull)]);
      float s = v0 + v1;
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s * (1.f / 64.f);
      float d0 = v0 - mean, d1 = v1 - mean;
      float q = d0 * d0 + d1 * d1;
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q * (1.f / 64.f) + epsOut);
      *reinterpret_cast<unsigned short*>(myXs + w9Sw64b(lr, c0)) = w9F2ToE4m3(
        (d0 * inv * sc2.x + of2.x) * XN_SCALE,
        (d1 * inv * sc2.y + of2.y) * XN_SCALE);
    }
    __syncwarp();
    uint32_t xa0[4], xa1[4];
    w9Ldsm4(xa0, myXs + aLoc);
    w9Ldsm4(xa1, myXs + (aLoc ^ 32));
    __syncwarp();
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, smem + bBase0 + nj * 1024);
      w9Ldsm4(bf1, smem + (bBase0 ^ 32) + nj * 1024);
      w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
      w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
      w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
      w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(myOs + g * C + col)       = acc[j][0];
      *reinterpret_cast<uint32_t*>(myOs + (g + 8) * C + col) = acc[j][1];
    }
  }
  __syncthreads();

  // Phase 2: pair RMW + grid.row LN into dead [0..4096) -> preload xa0, xa1!
  uint32_t xa0[4], xa1[4];
  {
    unsigned char* myXs2 = smem + warp * 1024;
    float2 sc2 = __ldg(reinterpret_cast<const float2*>(gSc + lane * 2));
    float2 of2 = __ldg(reinterpret_cast<const float2*>(gOf + lane * 2));
    const int c0 = lane * 2;
    for (int lr = 0; lr < 16; ++lr) {
      int pos = k0 + dcOffW + lr;
      bool real = (pos < n);
      float2 v2 = make_float2(0.f, 0.f);
      if (real) {
        size_t pr = r * (size_t)n + (size_t)pos;
        size_t qOrig = r * (size_t)np + (size_t)pos;
        float2 y = w9UnpackH2(*reinterpret_cast<const uint32_t*>(myOs + lr * C + c0));
        __nv_fp8x2_e4m3 g2; g2.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(t2In + qOrig * C + c0);
        float2 gf = float2(g2);
        float d0 = (y.x * alphaOut) * w9SigmH(gf.x), d1 = (y.y * alphaOut) * w9SigmH(gf.y);
        if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
          __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + pr * C + c0;
          float2 p = w9UnpackBf2(*reinterpret_cast<const uint32_t*>(dst));
          uint32_t nw = w9PackBf2(p.x + d0, p.y + d1);
          *reinterpret_cast<uint32_t*>(dst) = nw;
          v2 = w9UnpackBf2(nw);
        } else {
          float* dst = pair + pr * C + c0;
          float2 p = *reinterpret_cast<const float2*>(dst);
          v2 = make_float2(p.x + d0, p.y + d1);
          *reinterpret_cast<float2*>(dst) = v2;
        }
      }
      float s = v2.x + v2.y, ss = v2.x * v2.x + v2.y * v2.y;
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s * (1.f / 64.f), inv = rsqrtf(fmaxf(ss * (1.f / 64.f) - mean * mean, 0.f) + 1e-5f);
      *reinterpret_cast<unsigned short*>(myXs2 + w9Sw64b(lr, c0)) = w9F2ToE4m3(
        ((v2.x - mean) * inv * sc2.x + of2.x) * XN_SCALE,
        ((v2.y - mean) * inv * sc2.y + of2.y) * XN_SCALE);
    }
    __syncwarp();
    w9Ldsm4(xa0, myXs2 + aLoc);
    w9Ldsm4(xa1, myXs2 + (aLoc ^ 32));
  }
  __syncthreads();

  // Phase 3: Load Wqkvg + Wbias8 -> emit Q8, K8, Vt8, G8, bias8!
  const unsigned char* wqB = reinterpret_cast<const unsigned char*>(Wqkvg);
#pragma unroll
  for (int t = 0; t < HEADS; ++t) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int u = tid + it * 128;
      w9CpAsync16(smem + t * 8192 + w9Sw64b(u >> 2, (u & 3) << 4), wqB + (size_t)t * 8192 + u * 16, true);
    }
  }
  unsigned char* Wb = smem + WQ_BYTES;
  if (tid < 64) {
    w9CpAsync16(Wb + w9Sw64b(tid >> 2, (tid & 3) << 4), reinterpret_cast<const unsigned char*>(Wbias8) + tid * 16, true);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  unsigned char* myEs = smem + WQ_BYTES + 1024 + warp * 1024;
#pragma unroll
  for (int sub = 0; sub < HEADS * 2; ++sub) {
    const int t = sub >> 1, wn = sub & 1;
    const int kind = (HEADS == 2) ? sub : (sub >> 1);
    const int chunk64 = (HEADS == 2) ? 0 : (sub & 1);
    const unsigned char* Bs = smem + t * 8192 + wn * 4096;
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
      w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
      w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
      w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
      w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
      w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
    }
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* myVt = myEs;
      int p0 = w9VtPerm64(g), p1 = w9VtPerm64(g + 8);
      bool ok0 = (k0 + dcOffW + g < n), ok1 = (k0 + dcOffW + g + 8 < n);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = w9UnpackH2(acc[j][0]);
          unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
          myVt[col * 16 + p0]       = (unsigned char)(e0 & 0xFF);
          myVt[(col + 1) * 16 + p0] = (unsigned char)(e0 >> 8);
        } else { myVt[col * 16 + p0] = 0; myVt[(col + 1) * 16 + p0] = 0; }
        if (ok1) {
          float2 f1 = w9UnpackH2(acc[j][1]);
          unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
          myVt[col * 16 + p1]       = (unsigned char)(e1 & 0xFF);
          myVt[(col + 1) * 16 + p1] = (unsigned char)(e1 >> 8);
        } else { myVt[col * 16 + p1] = 0; myVt[(col + 1) * 16 + p1] = 0; }
      }
      __syncwarp();
      const size_t rowBase = r * Wd + chunk64 * 64;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int ch = it * 32 + lane;
        w9Store16<true>(Vt8 + (rowBase + ch) * (size_t)NK + k0 + dcOffW, *reinterpret_cast<const uint4*>(myVt + ch * 16));
      }
      __syncwarp();
    } else {
      if constexpr (G4_MODE) {
        if (kind == 3) {
          unsigned char* myOut = myEs;
          const int hBase = chunk64 * 2;
          const __half2 scOutH2 = __float2half2_rn(scOut);
          const int lr = lane >> 1, hSub = lane & 1;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            myOut[g * 32 + (col >> 1)]       = w9PackGateU4x2(acc[j][0], scOutH2);
            myOut[(g + 8) * 32 + (col >> 1)] = w9PackGateU4x2(acc[j][1], scOutH2);
          }
          __syncwarp();
          int pos = k0 + dcOffW + lr;
          if (pos < n) {
            w9Store16<true>(G8 + ((r * HEADS + hBase + hSub) * (size_t)n + pos) * 16,
                            *reinterpret_cast<const uint4*>(myOut + lr * 32 + hSub * 16));
          }
          __syncwarp();
          continue;
        }
      }
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      const int seqStride = (kind == 1) ? NK : n;
      unsigned char* myOut = myEs;
      const int hBase = chunk64 * 2;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = w9UnpackH2(acc[j][0]), f1 = w9UnpackH2(acc[j][1]);
        *reinterpret_cast<unsigned short*>(myOut + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(myOut + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
      int pos = k0 + dcOffW + lr;
      if (pos < n) {
        w9Store16<true>(dst + ((r * HEADS + hBase)     * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOut + lr * 64 + d16));
        w9Store16<true>(dst + ((r * HEADS + hBase + 1) * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOut + lr * 64 + 32 + d16));
      } else if (kind == 1) {
        uint4 z = make_uint4(0, 0, 0, 0);
        w9Store16<true>(dst + ((r * HEADS + hBase)     * (size_t)NK + pos) * 32 + d16, z);
        w9Store16<true>(dst + ((r * HEADS + hBase + 1) * (size_t)NK + pos) * 32 + d16, z);
      }
      __syncwarp();
    }
  }
  {
    uint32_t bf0[4], bf1[4];
    w9Ldsm4(bf0, Wb + bBase0);
    w9Ldsm4(bf1, Wb + (bBase0 ^ 32));
    float bacc[4] = {};
    w9Mma8f(bacc, xa0, bf0[0], bf0[1]);
    w9Mma8f(bacc, xa1, bf1[0], bf1[1]);
    const float kLog = W9_LOG2E / XN_SCALE;
    const int h = tig * 2;
    unsigned char* myB = myEs;
    if (h < HEADS) {
      float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
      int d0 = w9Perm16(g), d1 = w9Perm16(g + 8);
      bool ok0 = (k0 + dcOffW + g < n), ok1 = (k0 + dcOffW + g + 8 < n);
      myB[h * 16 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[0] * s0) : (unsigned char)0xFBu;
      myB[(h + 1) * 16 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[1] * s1) : (unsigned char)0xFBu;
      myB[h * 16 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[2] * s0) : (unsigned char)0xFBu;
      myB[(h + 1) * 16 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[3] * s1) : (unsigned char)0xFBu;
    }
    __syncwarp();
    if (lane < HEADS) {
      w9Store16<false>(bias8 + ((size_t)lane * NP_Q + r) * (size_t)NK + k0 + dcOffW,
                       *reinterpret_cast<const uint4*>(myB + lane * 16));
    }
  }
#endif
}

template <class PT, int HEADS, bool G4_MODE = false>
__global__ void __launch_bounds__(128, HEADS == 2 ? 3 : 2)
gridOutRowColIn8_64K(const F8* __restrict__ g8Row, const F8* __restrict__ Wo, float* __restrict__ pair,
                     const float* __restrict__ gSc, const float* __restrict__ gOf,
                     const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                     F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                     F8* __restrict__ bias8, int n, int NK, int NP_Q,
                     float alphaOut, float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 64, Wd = HEADS * 32, KC = HEADS / 2, WQ_BYTES = HEADS * 8192;
  extern __shared__ __align__(16) unsigned char smem[];  // >= 21504 B (H=2) / 37888 B (H=4)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t r = (size_t)blockIdx.z * 8 + (size_t)blockIdx.x;  // column j (8-band swizzle!)
  if (r >= (size_t)n) return;
  const int k0 = (int)blockIdx.y * 64;                           // rows i = k0..k0+63
  const int dcOffW = warp * 16;
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  // Phase 1: Wo [0..KC*4096) + g8Row [KC*4096..KC*8192) -> myOs [KC*8192..KC*8192+8192)
  const unsigned char* wpB = reinterpret_cast<const unsigned char*>(Wo);
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    w9CpAsync16(smem + kc * 4096 + w9Sw64b(tid >> 2, (tid & 3) << 4),         wpB + (size_t)kc * 4096 + tid * 16, true);
    w9CpAsync16(smem + kc * 4096 + w9Sw64b((tid + 128) >> 2, (tid & 3) << 4), wpB + (size_t)kc * 4096 + (tid + 128) * 16, true);
  }
  unsigned char* Xs = smem + KC * 4096;
#pragma unroll
  for (int it = 0; it < HEADS; ++it) {
    int u = tid + it * 128;
    int h = u >> 7, rem = u & 127;
    int rLd = rem >> 1, d16 = (rem & 1) << 4;
    int pos = k0 + rLd;
    bool okLd = (pos < n);
    int kc = h >> 1, ck = ((h & 1) << 5) | d16;
    const F8* src = g8Row + (((size_t)(okLd ? pos : 0) * HEADS + h) * (size_t)n + r) * 32 + d16;
    w9CpAsync16(Xs + (rLd >> 4) * (16 * Wd) + kc * 1024 + w9Sw64b(rLd & 15, ck), src, okLd);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  half* myOs = reinterpret_cast<half*>(smem + KC * 8192 + warp * 2048);
  {
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const unsigned char* myX = Xs + warp * (16 * Wd) + kc * 1024;
      uint32_t a0[4], a1[4];
      w9Ldsm4(a0, myX + aLoc);
      w9Ldsm4(a1, myX + (aLoc ^ 32));
      const unsigned char* Bs = smem + kc * 4096;
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     a0, bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], a0, bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     a1, bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], a1, bf1[2], bf1[3]);
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(myOs + g * C + col)       = acc[j][0];
      *reinterpret_cast<uint32_t*>(myOs + (g + 8) * C + col) = acc[j][1];
    }
  }
  __syncthreads();

  // Phase 2: pair[pos, r] RMW + grid.col LN into dead [0..4096) -> preload xa0, xa1!
  uint32_t xa0[4], xa1[4];
  {
    unsigned char* myXs2 = smem + warp * 1024;
    float2 sc2 = __ldg(reinterpret_cast<const float2*>(gSc + lane * 2));
    float2 of2 = __ldg(reinterpret_cast<const float2*>(gOf + lane * 2));
    const int c0 = lane * 2;
    for (int lr = 0; lr < 16; ++lr) {
      int pos = k0 + dcOffW + lr;
      bool real = (pos < n);
      float2 v2 = make_float2(0.f, 0.f);
      if (real) {
        size_t pr = (size_t)pos * (size_t)n + r;
        float2 y = w9UnpackH2(*reinterpret_cast<const uint32_t*>(myOs + lr * C + c0));
        float d0 = y.x * alphaOut, d1 = y.y * alphaOut;
        if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
          __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + pr * C + c0;
          float2 p = w9UnpackBf2(*reinterpret_cast<const uint32_t*>(dst));
          uint32_t nw = w9PackBf2(p.x + d0, p.y + d1);
          *reinterpret_cast<uint32_t*>(dst) = nw;
          v2 = w9UnpackBf2(nw);
        } else {
          float* dst = pair + pr * C + c0;
          float2 p = *reinterpret_cast<const float2*>(dst);
          v2 = make_float2(p.x + d0, p.y + d1);
          *reinterpret_cast<float2*>(dst) = v2;
        }
      }
      float s = v2.x + v2.y, ss = v2.x * v2.x + v2.y * v2.y;
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s * (1.f / 64.f), inv = rsqrtf(fmaxf(ss * (1.f / 64.f) - mean * mean, 0.f) + 1e-5f);
      *reinterpret_cast<unsigned short*>(myXs2 + w9Sw64b(lr, c0)) = w9F2ToE4m3(
        ((v2.x - mean) * inv * sc2.x + of2.x) * XN_SCALE,
        ((v2.y - mean) * inv * sc2.y + of2.y) * XN_SCALE);
    }
    __syncwarp();
    w9Ldsm4(xa0, myXs2 + aLoc);
    w9Ldsm4(xa1, myXs2 + (aLoc ^ 32));
  }
  __syncthreads();

  // Phase 3: Load Wqkvg + Wbias8 -> emit Q8, K8, Vt8, G8, bias8 (TR=true)!
  const unsigned char* wqB = reinterpret_cast<const unsigned char*>(Wqkvg);
#pragma unroll
  for (int t = 0; t < HEADS; ++t) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int u = tid + it * 128;
      w9CpAsync16(smem + t * 8192 + w9Sw64b(u >> 2, (u & 3) << 4), wqB + (size_t)t * 8192 + u * 16, true);
    }
  }
  unsigned char* Wb = smem + WQ_BYTES;
  if (tid < 64) {
    w9CpAsync16(Wb + w9Sw64b(tid >> 2, (tid & 3) << 4), reinterpret_cast<const unsigned char*>(Wbias8) + tid * 16, true);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  unsigned char* myEs = smem + WQ_BYTES + 1024 + warp * 1024;
#pragma unroll
  for (int sub = 0; sub < HEADS * 2; ++sub) {
    const int t = sub >> 1, wn = sub & 1;
    const int kind = (HEADS == 2) ? sub : (sub >> 1);
    const int chunk64 = (HEADS == 2) ? 0 : (sub & 1);
    const unsigned char* Bs = smem + t * 8192 + wn * 4096;
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
      w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
      w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
      w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
      w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
      w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
    }
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* myVt = myEs;
      int p0 = w9VtPerm64(g), p1 = w9VtPerm64(g + 8);
      bool ok0 = (k0 + dcOffW + g < n), ok1 = (k0 + dcOffW + g + 8 < n);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = w9UnpackH2(acc[j][0]);
          unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
          myVt[col * 16 + p0]       = (unsigned char)(e0 & 0xFF);
          myVt[(col + 1) * 16 + p0] = (unsigned char)(e0 >> 8);
        } else { myVt[col * 16 + p0] = 0; myVt[(col + 1) * 16 + p0] = 0; }
        if (ok1) {
          float2 f1 = w9UnpackH2(acc[j][1]);
          unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
          myVt[col * 16 + p1]       = (unsigned char)(e1 & 0xFF);
          myVt[(col + 1) * 16 + p1] = (unsigned char)(e1 >> 8);
        } else { myVt[col * 16 + p1] = 0; myVt[(col + 1) * 16 + p1] = 0; }
      }
      __syncwarp();
      const size_t rowBase = r * Wd + chunk64 * 64;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int ch = it * 32 + lane;
        w9Store16<true>(Vt8 + (rowBase + ch) * (size_t)NK + k0 + dcOffW, *reinterpret_cast<const uint4*>(myVt + ch * 16));
      }
      __syncwarp();
    } else {
      if constexpr (G4_MODE) {
        if (kind == 3) {
          unsigned char* myOut = myEs;
          const int hBase = chunk64 * 2;
          const __half2 scOutH2 = __float2half2_rn(scOut);
          const int lr = lane >> 1, hSub = lane & 1;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            myOut[g * 32 + (col >> 1)]       = w9PackGateU4x2(acc[j][0], scOutH2);
            myOut[(g + 8) * 32 + (col >> 1)] = w9PackGateU4x2(acc[j][1], scOutH2);
          }
          __syncwarp();
          int pos = k0 + dcOffW + lr;
          if (pos < n) {
            w9Store16<true>(G8 + ((r * HEADS + hBase + hSub) * (size_t)n + pos) * 16,
                            *reinterpret_cast<const uint4*>(myOut + lr * 32 + hSub * 16));
          }
          __syncwarp();
          continue;
        }
      }
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      const int seqStride = (kind == 1) ? NK : n;
      unsigned char* myOut = myEs;
      const int hBase = chunk64 * 2;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = w9UnpackH2(acc[j][0]), f1 = w9UnpackH2(acc[j][1]);
        *reinterpret_cast<unsigned short*>(myOut + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(myOut + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
      int pos = k0 + dcOffW + lr;
      if (pos < n) {
        w9Store16<true>(dst + ((r * HEADS + hBase)     * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOut + lr * 64 + d16));
        w9Store16<true>(dst + ((r * HEADS + hBase + 1) * (size_t)seqStride + pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOut + lr * 64 + 32 + d16));
      } else if (kind == 1) {
        uint4 z = make_uint4(0, 0, 0, 0);
        w9Store16<true>(dst + ((r * HEADS + hBase)     * (size_t)NK + pos) * 32 + d16, z);
        w9Store16<true>(dst + ((r * HEADS + hBase + 1) * (size_t)NK + pos) * 32 + d16, z);
      }
      __syncwarp();
    }
  }
  {
    uint32_t bf0[4], bf1[4];
    w9Ldsm4(bf0, Wb + bBase0);
    w9Ldsm4(bf1, Wb + (bBase0 ^ 32));
    float bacc[4] = {};
    w9Mma8f(bacc, xa0, bf0[0], bf0[1]);
    w9Mma8f(bacc, xa1, bf1[0], bf1[1]);
    const float kLog = W9_LOG2E / XN_SCALE;
    const int h = tig * 2;
    unsigned char* myB = myEs;
    if (h < HEADS) {
      float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
      int d0 = w9Perm16(g), d1 = w9Perm16(g + 8);
      bool ok0 = (k0 + dcOffW + g < n), ok1 = (k0 + dcOffW + g + 8 < n);
      myB[h * 16 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[0] * s0) : (unsigned char)0xFBu;
      myB[(h + 1) * 16 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[1] * s1) : (unsigned char)0xFBu;
      myB[h * 16 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[2] * s0) : (unsigned char)0xFBu;
      myB[(h + 1) * 16 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[3] * s1) : (unsigned char)0xFBu;
    }
    __syncwarp();
    if (lane < HEADS) {
      w9Store16<false>(bias8 + ((size_t)lane * NP_Q + r) * (size_t)NK + k0 + dcOffW,
                       *reinterpret_cast<const uint4*>(myB + lane * 16));
    }
  }
#endif
}

template <class PT, int HEADS, bool DO_NEXT_TRI, bool DO_FINAL>
__global__ void __launch_bounds__(128, 3)
gridOutColPairTrans8_64K(const F8* __restrict__ g8Col, const F8* __restrict__ Wo, float alphaGo,
                         float* __restrict__ pair, const float* __restrict__ trSc, const float* __restrict__ trOf,
                         const F8* __restrict__ W1, const F8* __restrict__ W2, int n, int np, size_t cs, int I,
                         float alpha1, float alpha2,
                         const float* __restrict__ nextMask, const float* __restrict__ nextTriSc, const float* __restrict__ nextTriOf,
                         const F8* __restrict__ WpNext, float alphaNext,
                         F8* __restrict__ aOut, F8* __restrict__ bOut, F8* __restrict__ t2Out,
                         const void* __restrict__ before, const float* __restrict__ outLnSc, const float* __restrict__ outLnOf,
                         float* __restrict__ summed, float repeat) {
#if W9_SM89
  constexpr int C = 64, Wd = HEADS * 32, KC = HEADS / 2;
  extern __shared__ __align__(16) unsigned char smem[];  // 32768 B -> 3 CTAs/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int npLim = DO_NEXT_TRI ? np : n;
  const size_t r = (size_t)blockIdx.z * 8 + (size_t)blockIdx.x;  // row i (8-band swizzle!)
  if (r >= (size_t)npLim) return;
  const int k0 = (int)blockIdx.y * 64;                           // cols j = k0..k0+63
  const int dcOffW = warp * 16;

  // Padding rows (r >= n) when DO_NEXT_TRI: zero aOut/bOut and exit!
  if constexpr (DO_NEXT_TRI) {
    if (r >= (size_t)n) {
      int seg = tid & 3;   // 0..3 -> 64 B!
      int c0  = tid >> 2;  // 0..31 -> 2 iters = 64 channels
      int jq  = k0 + (seg << 4);
      if (jq < np) {
        uint4 z = make_uint4(0, 0, 0, 0);
        size_t iOff = r * (size_t)np + (size_t)jq;
        w9Store16<true>(aOut + (size_t)c0 * cs + iOff, z);
        w9Store16<true>(bOut + (size_t)c0 * cs + iOff, z);
        w9Store16<true>(aOut + (size_t)(32 + c0) * cs + iOff, z);
        w9Store16<true>(bOut + (size_t)(32 + c0) * cs + iOff, z);
      }
      return;
    }
  }

  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  uint32_t* myPairBf = reinterpret_cast<uint32_t*>(smem + 24576 + warp * 2048);  // [16 rows][32 bf16x2] = 2048 B

  // Phase 1: grid.col outProj -> pair RMW (held in SMEM myPairBf!) -> transition LN -> xa0, xa1!
  uint32_t xa0[4], xa1[4];
  {
    const unsigned char* wpB = reinterpret_cast<const unsigned char*>(Wo);
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      w9CpAsync16(smem + kc * 4096 + w9Sw64b(tid >> 2, (tid & 3) << 4),         wpB + (size_t)kc * 4096 + tid * 16, true);
      w9CpAsync16(smem + kc * 4096 + w9Sw64b((tid + 128) >> 2, (tid & 3) << 4), wpB + (size_t)kc * 4096 + (tid + 128) * 16, true);
    }
    unsigned char* Xs = smem + KC * 4096;
#pragma unroll
    for (int it = 0; it < HEADS; ++it) {
      int u = tid + it * 128;
      int h = u >> 7, rem = u & 127;
      int rLd = rem >> 1, d16 = (rem & 1) << 4;
      int pos = k0 + rLd;
      bool okLd = (pos < n);
      int kc = h >> 1, ck = ((h & 1) << 5) | d16;
      const F8* src = g8Col + (((size_t)(okLd ? pos : 0) * HEADS + h) * (size_t)n + r) * 32 + d16;
      w9CpAsync16(Xs + (rLd >> 4) * (16 * Wd) + kc * 1024 + w9Sw64b(rLd & 15, ck), src, okLd);
    }
    w9CpCommit();
    w9CpWait<0>();
    __syncthreads();

    half* myOs = reinterpret_cast<half*>(smem + 16384 + warp * 2048);
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const unsigned char* myX = Xs + warp * (16 * Wd) + kc * 1024;
      uint32_t a0[4], a1[4];
      w9Ldsm4(a0, myX + aLoc);
      w9Ldsm4(a1, myX + (aLoc ^ 32));
      const unsigned char* Bs = smem + kc * 4096;
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     a0, bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], a0, bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     a1, bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], a1, bf1[2], bf1[3]);
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(myOs + g * C + col)       = acc[j][0];
      *reinterpret_cast<uint32_t*>(myOs + (g + 8) * C + col) = acc[j][1];
    }
    __syncthreads();

    unsigned char* myXs2 = smem + warp * 1024;
    float2 sc2 = __ldg(reinterpret_cast<const float2*>(trSc + lane * 2));
    float2 of2 = __ldg(reinterpret_cast<const float2*>(trOf + lane * 2));
    const int c0 = lane * 2;
    for (int lr = 0; lr < 16; ++lr) {
      int pos = k0 + dcOffW + lr;
      bool real = (pos < n);
      float2 v2 = make_float2(0.f, 0.f);
      if (real) {
        size_t pr = r * (size_t)n + (size_t)pos;
        float2 y = w9UnpackH2(*reinterpret_cast<const uint32_t*>(myOs + lr * C + c0));
        float d0 = y.x * alphaGo, d1 = y.y * alphaGo;
        if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
          float2 p = w9UnpackBf2(*reinterpret_cast<const uint32_t*>(reinterpret_cast<const __nv_bfloat16*>(pair) + pr * C + c0));
          uint32_t nw = w9PackBf2(p.x + d0, p.y + d1);
          myPairBf[lr * 32 + lane] = nw;
          v2 = w9UnpackBf2(nw);
        } else {
          float2 p = *reinterpret_cast<const float2*>(pair + pr * C + c0);
          v2 = make_float2(p.x + d0, p.y + d1);
          myPairBf[lr * 32 + lane] = w9PackBf2(v2.x, v2.y);
        }
      } else {
        myPairBf[lr * 32 + lane] = 0u;
      }
      float s = v2.x + v2.y, ss = v2.x * v2.x + v2.y * v2.y;
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s * (1.f / 64.f), inv = rsqrtf(fmaxf(ss * (1.f / 64.f) - mean * mean, 0.f) + 1e-5f);
      *reinterpret_cast<unsigned short*>(myXs2 + w9Sw64b(lr, c0)) = w9F2ToE4m3(
        ((v2.x - mean) * inv * sc2.x + of2.x) * XN_SCALE,
        ((v2.y - mean) * inv * sc2.y + of2.y) * XN_SCALE);
    }
    __syncwarp();
    w9Ldsm4(xa0, myXs2 + aLoc);
    w9Ldsm4(xa1, myXs2 + (aLoc ^ 32));
  }
  __syncthreads();

  // Phase 2: FP8 Pair Transition (W1 [0..16384) 2-stage, W2 [16384..20480), myGw [20480..24576), myPairBf [24576..32768))
  uint32_t accOut[8][2] = {};
  {
    const int NTILES = I / 64;
    auto issueW1 = [&](int it, int st) {
      unsigned char* dst = smem + st * 8192;
      const unsigned char* src = reinterpret_cast<const unsigned char*>(W1) + (size_t)it * 8192;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int u = tid + k * 128;
        w9CpAsync16(dst + w9Sw64b(u >> 2, (u & 3) << 4), src + u * 16, true);
      }
      w9CpCommit();
    };
    auto issueW2 = [&](int it) {
      unsigned char* dst = smem + 16384;
      const unsigned char* src = reinterpret_cast<const unsigned char*>(W2) + (size_t)it * 4096;
      w9CpAsync16(dst + w9Sw64b(tid >> 2, (tid & 3) << 4),         src + tid * 16, true);
      w9CpAsync16(dst + w9Sw64b((tid + 128) >> 2, (tid & 3) << 4), src + (tid + 128) * 16, true);
      w9CpCommit();
    };
    unsigned char* myGw = smem + 20480 + warp * 1024;
    issueW1(0, 0);
#pragma unroll 1
    for (int it = 0; it < NTILES; ++it) {
      w9CpWait<0>();
      __syncthreads();
      issueW2(it);
      const unsigned char* B1 = smem + (it & 1) * 8192;
      uint32_t upG[8][2] = {}, upV[8][2] = {};
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, B1 + bBase0 + nj * 1024);
        w9Ldsm4(bf1, B1 + (bBase0 ^ 32) + nj * 1024);
        w9Mma8h(upG[2 * nj],     xa0, bf0[0], bf0[1]);
        w9Mma8h(upG[2 * nj + 1], xa0, bf0[2], bf0[3]);
        w9Mma8h(upG[2 * nj],     xa1, bf1[0], bf1[1]);
        w9Mma8h(upG[2 * nj + 1], xa1, bf1[2], bf1[3]);
        w9Ldsm4(bf0, B1 + 4096 + bBase0 + nj * 1024);
        w9Ldsm4(bf1, B1 + 4096 + (bBase0 ^ 32) + nj * 1024);
        w9Mma8h(upV[2 * nj],     xa0, bf0[0], bf0[1]);
        w9Mma8h(upV[2 * nj + 1], xa0, bf0[2], bf0[3]);
        w9Mma8h(upV[2 * nj],     xa1, bf1[0], bf1[1]);
        w9Mma8h(upV[2 * nj + 1], xa1, bf1[2], bf1[3]);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float2 g0 = w9UnpackH2(upG[j][0]), v0 = w9UnpackH2(upV[j][0]);
        float2 g1 = w9UnpackH2(upG[j][1]), v1 = w9UnpackH2(upV[j][1]);
        float a0 = g0.x * alpha1, b0 = g0.y * alpha1, a1 = g1.x * alpha1, b1 = g1.y * alpha1;
        int col = j * 8 + tig * 2;
        *reinterpret_cast<unsigned short*>(myGw + w9Sw64b(g, col))     = w9F2ToE4m3(a0 * w9SigmH(a0) * (v0.x * alpha1), b0 * w9SigmH(b0) * (v0.y * alpha1));
        *reinterpret_cast<unsigned short*>(myGw + w9Sw64b(g + 8, col)) = w9F2ToE4m3(a1 * w9SigmH(a1) * (v1.x * alpha1), b1 * w9SigmH(b1) * (v1.y * alpha1));
      }
      __syncwarp();
      uint32_t ga0[4], ga1[4];
      w9Ldsm4(ga0, myGw + aLoc);
      w9Ldsm4(ga1, myGw + (aLoc ^ 32));
      w9CpWait<0>();
      __syncthreads();
      if (it + 1 < NTILES) issueW1(it + 1, (it + 1) & 1);
      const unsigned char* B2 = smem + 16384;
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, B2 + bBase0 + nj * 1024);
        w9Ldsm4(bf1, B2 + (bBase0 ^ 32) + nj * 1024);
        w9Mma8h(accOut[2 * nj],     ga0, bf0[0], bf0[1]);
        w9Mma8h(accOut[2 * nj + 1], ga0, bf0[2], bf0[3]);
        w9Mma8h(accOut[2 * nj],     ga1, bf1[0], bf1[1]);
        w9Mma8h(accOut[2 * nj + 1], ga1, bf1[2], bf1[3]);
      }
    }
  }
  __syncthreads();

  // Phase 3: Add transition output to myPairBf -> (DO_FINAL: +before +outLN -> summed) OR (store pair + DO_NEXT_TRI)
  half* myOs = reinterpret_cast<half*>(smem + 16384 + warp * 2048);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int col = j * 8 + tig * 2;
    *reinterpret_cast<uint32_t*>(myOs + g * C + col)       = accOut[j][0];
    *reinterpret_cast<uint32_t*>(myOs + (g + 8) * C + col) = accOut[j][1];
  }
  __syncwarp();

  const int c0 = lane * 2;
  if constexpr (DO_FINAL) {
    float2 sc2 = __ldg(reinterpret_cast<const float2*>(outLnSc + c0));
    float2 of2 = __ldg(reinterpret_cast<const float2*>(outLnOf + c0));
    for (int lr = 0; lr < 16; ++lr) {
      int pos = k0 + dcOffW + lr;
      if (pos >= n) continue;
      size_t pr = r * (size_t)n + (size_t)pos;
      float2 p = w9UnpackBf2(myPairBf[lr * 32 + lane]);
      float2 y = w9UnpackH2(*reinterpret_cast<const uint32_t*>(myOs + lr * C + c0));
      float2 v = make_float2(p.x + y.x * alpha2, p.y + y.y * alpha2);
      if (before != nullptr) {
        if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
          float2 bf = w9UnpackBf2(*reinterpret_cast<const uint32_t*>(reinterpret_cast<const __nv_bfloat16*>(before) + pr * C + c0));
          v.x += bf.x; v.y += bf.y;
        } else {
          float2 bf = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(before) + pr * C + c0);
          v.x += bf.x; v.y += bf.y;
        }
      }
      float s = v.x + v.y, ss = v.x * v.x + v.y * v.y;
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s * (1.f / 64.f), inv = rsqrtf(fmaxf(ss * (1.f / 64.f) - mean * mean, 0.f) + 1e-5f);
      float o0 = (v.x - mean) * inv * sc2.x + of2.x;
      float o1 = (v.y - mean) * inv * sc2.y + of2.y;
      float* sDst = summed + pr * C + c0;
      float2 sv = *reinterpret_cast<const float2*>(sDst);
      *reinterpret_cast<float2*>(sDst) = make_float2(sv.x + repeat * o0, sv.y + repeat * o1);
    }
    return;
  }

  unsigned char* myXsNext = smem + warp * 1024;
  float2 nSc2 = DO_NEXT_TRI ? __ldg(reinterpret_cast<const float2*>(nextTriSc + c0)) : make_float2(0.f, 0.f);
  float2 nOf2 = DO_NEXT_TRI ? __ldg(reinterpret_cast<const float2*>(nextTriOf + c0)) : make_float2(0.f, 0.f);
  for (int lr = 0; lr < 16; ++lr) {
    int pos = k0 + dcOffW + lr;
    bool real = (pos < n);
    float2 v2 = make_float2(0.f, 0.f);
    if (real) {
      size_t pr = r * (size_t)n + (size_t)pos;
      float2 p = w9UnpackBf2(myPairBf[lr * 32 + lane]);
      float2 y = w9UnpackH2(*reinterpret_cast<const uint32_t*>(myOs + lr * C + c0));
      if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
        uint32_t nw = w9PackBf2(p.x + y.x * alpha2, p.y + y.y * alpha2);
        *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(pair) + pr * C + c0) = nw;
        v2 = w9UnpackBf2(nw);
      } else {
        v2 = make_float2(p.x + y.x * alpha2, p.y + y.y * alpha2);
        *reinterpret_cast<float2*>(pair + pr * C + c0) = v2;
      }
    }
    if constexpr (DO_NEXT_TRI) {
      float s = v2.x + v2.y, ss = v2.x * v2.x + v2.y * v2.y;
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s * (1.f / 64.f), inv = rsqrtf(fmaxf(ss * (1.f / 64.f) - mean * mean, 0.f) + 1e-5f);
      *reinterpret_cast<unsigned short*>(myXsNext + w9Sw64b(lr, c0)) = w9F2ToE4m3(
        ((v2.x - mean) * inv * nSc2.x + nOf2.x) * XN_SCALE,
        ((v2.y - mean) * inv * nSc2.y + nOf2.y) * XN_SCALE);
    }
  }
  if constexpr (!DO_NEXT_TRI) return;

  __syncwarp();
  w9Ldsm4(xa0, myXsNext + aLoc);
  w9Ldsm4(xa1, myXsNext + (aLoc ^ 32));
  __syncthreads();

  // Phase 4: Next-Block Outgoing triIn (WpNext 20480 B in [0..20480), myEs [20480..24576))!
  const unsigned char* wpN = reinterpret_cast<const unsigned char*>(WpNext);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int u = tid + it * 128;
    w9CpAsync16(smem + 0    + w9Sw64b(u >> 2, (u & 3) << 4), wpN + u * 16, true);
    w9CpAsync16(smem + 8192 + w9Sw64b(u >> 2, (u & 3) << 4), wpN + 8192 + u * 16, true);
  }
  w9CpAsync16(smem + 16384 + w9Sw64b(tid >> 2, (tid & 3) << 4),         wpN + 16384 + tid * 16, true);
  w9CpAsync16(smem + 16384 + w9Sw64b((tid + 128) >> 2, (tid & 3) << 4), wpN + 16384 + (tid + 128) * 16, true);
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  const int jBase = k0 + dcOffW + g;
  const float msk0 = (jBase < n)     ? (nextMask ? nextMask[r * (size_t)n + jBase]     : 1.f) : 0.f;
  const float msk1 = (jBase + 8 < n) ? (nextMask ? nextMask[r * (size_t)n + jBase + 8] : 1.f) : 0.f;
  unsigned char* myEs = smem + 20480 + warp * 1024;
  const size_t q0 = r * (size_t)np + (size_t)(k0 + dcOffW);

#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const unsigned char* BsT = smem + t * 8192;
#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
      const unsigned char* Bs = BsT + wn * 4096;
      uint32_t acc[8][2] = {};
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
      }
      F8* Tw = reinterpret_cast<F8*>(myEs);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        float2 p0 = w9UnpackH2(acc[j][0]),     p1 = w9UnpackH2(acc[j][1]);
        float2 qq0 = w9UnpackH2(acc[j + 4][0]), qq1 = w9UnpackH2(acc[j + 4][1]);
        Tw[chl * 16 + g]            = F8((p0.x * alphaNext) * w9SigmH(qq0.x * alphaNext) * msk0);
        Tw[chl * 16 + g + 8]        = F8((p1.x * alphaNext) * w9SigmH(qq1.x * alphaNext) * msk1);
        Tw[(16 + chl) * 16 + g]     = F8((p0.y * alphaNext) * w9SigmH(qq0.y * alphaNext) * msk0);
        Tw[(16 + chl) * 16 + g + 8] = F8((p1.y * alphaNext) * w9SigmH(qq1.y * alphaNext) * msk1);
      }
      __syncwarp();
      if (k0 + dcOffW < np) {
        if (lane < 16) w9Store16<true>(aOut + (size_t)(t * 32 + wn * 16 + lane) * cs + q0, *reinterpret_cast<const uint4*>(Tw + lane * 16));
        else           w9Store16<true>(bOut + (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + q0, *reinterpret_cast<const uint4*>(Tw + lane * 16));
      }
      __syncwarp();
    }
  }
  {
    const unsigned char* Bs = smem + 16384;
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, Bs + bBase0 + nj * 1024);
      w9Ldsm4(bf1, Bs + (bBase0 ^ 32) + nj * 1024);
      w9Mma8h(acc[2 * nj],     xa0, bf0[0], bf0[1]);
      w9Mma8h(acc[2 * nj + 1], xa0, bf0[2], bf0[3]);
      w9Mma8h(acc[2 * nj],     xa1, bf1[0], bf1[1]);
      w9Mma8h(acc[2 * nj + 1], xa1, bf1[2], bf1[3]);
    }
    F8* Os = reinterpret_cast<F8*>(myEs);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      float2 f0 = w9UnpackH2(acc[j][0]), f1 = w9UnpackH2(acc[j][1]);
      *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * alphaNext, f0.y * alphaNext);
      *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alphaNext, f1.y * alphaNext);
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
      int jq = k0 + dcOffW + lr;
      if (jq < np) {
        w9Store16<true>(t2Out + (r * (size_t)np + (size_t)jq) * C + c16, *reinterpret_cast<const uint4*>(Os + lr * 64 + c16));
      }
    }
  }
#endif
}

void launchTriOutInFused8_64(bool pairBf16, const F8* prodOut, const float* cnScale, const float* cnOffset,
                             const F8* WpOut, const F8* t2Out, float* pair,
                             const float* mask, const float* inSc, const float* inOf,
                             const F8* WpIn, F8* aIn, F8* bIn, F8* t2In,
                             int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn,
                             cudaStream_t stream) {
  constexpr size_t smem = 28672;
  unsigned nb = (unsigned)(((size_t)np * np + 127) / 128);
  if (pairBf16) {
    static thread_local bool done = false;
    w9SmemOnce(triOutInFused8_64K<__nv_bfloat16>, done, smem);
    triOutInFused8_64K<__nv_bfloat16><<<nb, 256, smem, stream>>>(
      prodOut, cnScale, cnOffset, WpOut, t2Out, pair, mask, inSc, inOf, WpIn, aIn, bIn, t2In,
      n, np, cs, alphaOut, epsOut, alphaIn);
  } else {
    static thread_local bool done = false;
    w9SmemOnce(triOutInFused8_64K<float>, done, smem);
    triOutInFused8_64K<float><<<nb, 256, smem, stream>>>(
      prodOut, cnScale, cnOffset, WpOut, t2Out, pair, mask, inSc, inOf, WpIn, aIn, bIn, t2In,
      n, np, cs, alphaOut, epsOut, alphaIn);
  }
}

void launchTriOutGridRowIn8_64(bool pairBf16, const F8* prodIn, const float* cnScale, const float* cnOffset,
                               const F8* WpOut, const F8* t2In, float* pair,
                               const float* gSc, const float* gOf,
                               const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                               F8* Q8, F8* K8, F8* Vt8, F8* G8, F8* bias8,
                               int n, int np, int NK, int NP_Q, int heads, size_t cs,
                               float alphaOut, float epsOut, float alphaQkvg, float qScaleLog2e,
                               cudaStream_t stream, bool g4Mode) {
  dim3 g((unsigned)(NK / 64), (unsigned)n);
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto go = [&](auto ptTag, auto hTag, auto g4Tag) {
    using PT = typename decltype(ptTag)::type;
    constexpr int H = decltype(hTag)::value;
    constexpr bool G4 = decltype(g4Tag)::value;
    constexpr size_t smem = (size_t)H * 8192 + 1024 + 4096;
    static thread_local bool done = false;
    w9SmemOnce((triOutGridRowIn8_64K<PT, H, G4>), done, smem);
    triOutGridRowIn8_64K<PT, H, G4><<<g, 128, smem, stream>>>(
      prodIn, cnScale, cnOffset, WpOut, t2In, pair, gSc, gOf, Wqkvg, Wbias8, biasInv,
      Q8, K8, Vt8, G8, bias8, n, np, NK, NP_Q, cs, alphaOut, epsOut, alphaQkvg, qScaleLog2e);
  };
  auto dG4 = [&](auto pt, auto hTag) {
    if (g4Mode) go(pt, hTag, std::true_type{});
    else        go(pt, hTag, std::false_type{});
  };
  auto dH = [&](auto pt) {
    if (heads == 2) dG4(pt, std::integral_constant<int, 2>{});
    else            dG4(pt, std::integral_constant<int, 4>{});
  };
  if (pairBf16) dH(BF{}); else dH(FL{});
}

void launchGridOutRowColIn8_64(bool pairBf16, const F8* g8Row, const F8* Wo, float* pair,
                               const float* gSc, const float* gOf,
                               const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                               F8* Q8, F8* K8, F8* Vt8, F8* G8, F8* bias8,
                               int n, int NK, int NP_Q, int heads,
                               float alphaOut, float alphaQkvg, float qScaleLog2e,
                               cudaStream_t stream, bool g4Mode) {
  dim3 g(8u, (unsigned)(NK / 64), (unsigned)((n + 7) / 8));
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto go = [&](auto ptTag, auto hTag, auto g4Tag) {
    using PT = typename decltype(ptTag)::type;
    constexpr int H = decltype(hTag)::value;
    constexpr bool G4 = decltype(g4Tag)::value;
    constexpr size_t smem = (size_t)H * 8192 + 1024 + 4096;
    static thread_local bool done = false;
    w9SmemOnce((gridOutRowColIn8_64K<PT, H, G4>), done, smem);
    gridOutRowColIn8_64K<PT, H, G4><<<g, 128, smem, stream>>>(
      g8Row, Wo, pair, gSc, gOf, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
      n, NK, NP_Q, alphaOut, alphaQkvg, qScaleLog2e);
  };
  auto dG4 = [&](auto pt, auto hTag) {
    if (g4Mode) go(pt, hTag, std::true_type{});
    else        go(pt, hTag, std::false_type{});
  };
  auto dH = [&](auto pt) {
    if (heads == 2) dG4(pt, std::integral_constant<int, 2>{});
    else            dG4(pt, std::integral_constant<int, 4>{});
  };
  if (pairBf16) dH(BF{}); else dH(FL{});
}

void launchGridOutColPairTrans8_64(bool pairBf16, int heads, bool doNextTri, bool doFinal,
                                   const F8* g8Col, const F8* Wo, float alphaGo,
                                   float* pair, const float* trSc, const float* trOf,
                                   const F8* W1, const F8* W2, int n, int np, size_t cs, int I,
                                   float alpha1, float alpha2,
                                   const float* nextMask, const float* nextTriSc, const float* nextTriOf,
                                   const F8* WpNext, float alphaNext,
                                   F8* aOut, F8* bOut, F8* t2Out,
                                   const void* before, const float* outLnSc, const float* outLnOf,
                                   float* summed, float repeat, cudaStream_t stream) {
  constexpr size_t smem = 32768;
  const int npLim = doNextTri ? np : n;
  dim3 g(8u, (unsigned)((npLim + 63) / 64), (unsigned)((npLim + 7) / 8));
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto go = [&](auto ptTag, auto hTag, auto ntTag, auto fnTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr int H = decltype(hTag)::value;
    constexpr bool NT = decltype(ntTag)::value;
    constexpr bool FN = decltype(fnTag)::value;
    static thread_local bool done = false;
    w9SmemOnce((gridOutColPairTrans8_64K<PT, H, NT, FN>), done, smem);
    gridOutColPairTrans8_64K<PT, H, NT, FN><<<g, 128, smem, stream>>>(
      g8Col, Wo, alphaGo, pair, trSc, trOf, W1, W2, n, np, cs, I, alpha1, alpha2,
      nextMask, nextTriSc, nextTriOf, WpNext, alphaNext, aOut, bOut, t2Out,
      before, outLnSc, outLnOf, summed, repeat);
  };
  auto dMode = [&](auto pt, auto hT) {
    if (doFinal)        go(pt, hT, std::false_type{}, std::true_type{});
    else if (doNextTri) go(pt, hT, std::true_type{},  std::false_type{});
    else                go(pt, hT, std::false_type{}, std::false_type{});
  };
  auto dH = [&](auto pt) {
    if (heads == 2) dMode(pt, std::integral_constant<int, 2>{});
    else            dMode(pt, std::integral_constant<int, 4>{});
  };
  if (pairBf16) dH(BF{}); else dH(FL{});
}

}  // namespace sm89
