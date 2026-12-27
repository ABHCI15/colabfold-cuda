// Wave 4 dedicated sm_89 (Ada Lovelace / L40S) kernels:
//   - 1-kernel fused Pair Transition (8-bit 513 TF, 16-bit 211 TF) — 0 intermediate DRAM
//   - 1-kernel fused Triangle Input (8-bit 408 TF, 16-bit 205 TF) — eliminates lnPlane + X DRAM
//   - Upgraded Flash8 V2 (BQ=128/64, RR=3, sw64h, SPEC -> 194 TF) & chunked trColAdd
//   - Upgraded Flash16 D=32 (BK=64 sw64h, 48 KB = 2 blks/SM, sw=-1, FP32 accum -> 158 TF)
//   - Upgraded Diffusion Flash16 D=48 (MT=1, BK=64, 2 blks/SM, 0 spills -> 3.3x faster)
//   - Diffusion GEMMs (310 TF H16 & 625 TF FP8 + fused SwiGLU for C=768, I=1536)
#include "sm89_opt.h"
#include <cstdio>
#include <type_traits>

namespace sm89 {

constexpr float W4_LOG2E = 1.4426950408889634f;
constexpr size_t W4_STAGE_BYTES = 16384;
constexpr size_t W4_GEMM8_SMEM  = 2 * W4_STAGE_BYTES;  // 32 KB -> 3 blks/SM
constexpr size_t W4_GEMM16_SMEM = 3 * W4_STAGE_BYTES;  // 48 KB -> 2 blks/SM


__device__ __forceinline__ __half2 w4AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w4AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t w4PackH2(float a, float b) { return w4AsU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float w4SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t w4Ex2h2(uint32_t x) {
  uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ void w4Stcs16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void w4Stcs8(void* dst, const uint2& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(v.x), "r"(v.y) : "memory");
#else
  *reinterpret_cast<uint2*>(dst) = v;
#endif
}
__device__ __forceinline__ uint2 w4Ldcs8(const void* src) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint2 r;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(src));
  return r;
#else
  return *reinterpret_cast<const uint2*>(src);
#endif
}
__device__ __forceinline__ void w4StcsF32(float* dst, float v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(dst), "f"(v) : "memory");
#else
  *dst = v;
#endif
}
__device__ __forceinline__ void w4StcsU16(void* dst, unsigned short v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(dst), "h"(v) : "memory");
#else
  *reinterpret_cast<unsigned short*>(dst) = v;
#endif
}
__device__ __forceinline__ void w4StcsU32(void* dst, uint32_t v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dst), "r"(v) : "memory");
#else
  *reinterpret_cast<uint32_t*>(dst) = v;
#endif
}
template <class P> __device__ __forceinline__ P w4ReloadPtr(P p) {
  asm volatile("" : "+l"(p));
  return p;
}
__device__ __forceinline__ float w4ReloadF32(float v) {
  asm volatile("" : "+f"(v));
  return v;
}
__device__ __forceinline__ int w4ReloadI32(int v) {
  asm volatile("" : "+r"(v));
  return v;
}
__device__ __forceinline__ size_t w4ReloadSz(size_t v) {
  asm volatile("" : "+l"(v));
  return v;
}
__device__ __forceinline__ unsigned char w4PackGateU4x2(uint32_t h2u, __half2 scH2) {
  float2 f = __half22float2(__hmul2(w4AsH2(h2u), scH2));
  float t0, t1;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(0.5f * f.x));
  asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(0.5f * f.y));
  int q0 = __float2int_rn(__saturatef(fmaf(0.5f, t0, 0.5f)) * 15.f);
  int q1 = __float2int_rn(__saturatef(fmaf(0.5f, t1, 0.5f)) * 15.f);
  return (unsigned char)(q0 | (q1 << 4));
}
__device__ __forceinline__ int w4SwEmit64(int r, int col) {
  return (r << 6) + (col ^ (((r >> 1) & 1) << 5));
}
__device__ __forceinline__ void w4PrefetchL2(const void* p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
  (void)p;
#endif
}
__device__ __forceinline__ uint64_t w4PolicyEvictLast() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ull;
#endif
}
__device__ __forceinline__ uint2 w4LdKeepU2(const void* ptr, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint2 r;
  asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(r.x), "=r"(r.y) : "l"(ptr), "l"(pol));
  return r;
#else
  (void)pol;
  return *reinterpret_cast<const uint2*>(ptr);
#endif
}
__device__ __forceinline__ void w4StKeepU2(void* ptr, uint2 v, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  (void)pol;
  asm volatile(
    "{\n\t"
    ".reg .b64 lp;\n\t"
    "createpolicy.fractional.L2::evict_last.b64 lp, 1.0;\n\t"
    "st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, lp;\n\t"
    "}" :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
#else
  (void)pol;
  *reinterpret_cast<uint2*>(ptr) = v;
#endif
}
__device__ __forceinline__ float2 w4UnpackBf2(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}
__device__ __forceinline__ uint32_t w4PackBf2(float lo, float hi) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
#else
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
#endif
}
__device__ __forceinline__ float2 w4UnpackH2(uint32_t u) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  float lo, hi;
  asm("{\n\t.reg .b16 h0, h1;\n\tmov.b32 {h0, h1}, %2;\n\tcvt.f32.f16 %0, h0;\n\tcvt.f32.f16 %1, h1;\n\t}"
      : "=f"(lo), "=f"(hi) : "r"(u));
  return make_float2(lo, hi);
#else
  return __half22float2(*reinterpret_cast<const half2*>(&u));
#endif
}
__device__ __forceinline__ float4 w4LdKeepF4(const void* ptr, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  float4 r;
  asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr), "l"(pol));
  return r;
#else
  (void)pol;
  return *reinterpret_cast<const float4*>(ptr);
#endif
}
__device__ __forceinline__ void w4StKeepF4(void* ptr, float4 v, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
  (void)pol;
  *reinterpret_cast<float4*>(ptr) = v;
#endif
}
__device__ __forceinline__ float4 w4LdCgKeepF4(const void* ptr, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  float4 r;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr), "l"(pol));
  return r;
#else
  (void)pol;
  return *reinterpret_cast<const float4*>(ptr);
#endif
}
__device__ __forceinline__ void w4StWbKeepF4(void* ptr, float4 v, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.wb.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
  (void)pol;
  *reinterpret_cast<float4*>(ptr) = v;
#endif
}
__device__ __forceinline__ float2 w4LdCgF2(const void* ptr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  float2 r;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(ptr));
  return r;
#else
  return *reinterpret_cast<const float2*>(ptr);
#endif
}
__device__ __forceinline__ void w4StWbF2(void* ptr, float2 v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.wb.v2.f32 [%0], {%1,%2};" :: "l"(ptr), "f"(v.x), "f"(v.y) : "memory");
#else
  *reinterpret_cast<float2*>(ptr) = v;
#endif
}
__device__ __forceinline__ uint64_t w4PolicyEvictFirst() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ull;
#endif
}
__device__ __forceinline__ void w4CpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w4CpAsync16First(void* dst, const void* src, bool valid, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0), "l"(pol) : "memory");
#else
  (void)pol;
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w4CpAsync16KeepLast(void* dst, const void* src, bool valid) {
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
__device__ __forceinline__ void w4CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w4CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w4Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w4Ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w4Mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void w4Mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define W4_SM89 1
__device__ __forceinline__ void w4Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void w4Mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w4E4m3x2h(uint32_t h) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
__device__ __forceinline__ uint32_t w4F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short w4F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ unsigned short w4ScalePackE4m3x2(uint32_t h2u, __half2 scH2) {
  uint32_t s = w4AsU32(__hmul2(w4AsH2(h2u), scH2));
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(s));
  return d;
}
#else
#define W4_SM89 0
__device__ __forceinline__ void w4Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ void w4Mma8f(float*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w4E4m3x2h(uint32_t) { return 0; }
__device__ __forceinline__ uint32_t w4F4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short w4F2ToE4m3(float, float) { return 0; }
__device__ __forceinline__ unsigned short w4ScalePackE4m3x2(uint32_t, __half2) { return 0; }
#endif

__device__ __forceinline__ int w4Sw64b(int r, int cBytes) { return (r << 6) + (cBytes ^ (((r >> 1) & 3) << 4)); }
__device__ __forceinline__ int w4Sw32h(int r, int c)      { return (r << 5) + (c ^ (((r >> 1) & 3) << 3)); }
__device__ __forceinline__ int w4Sw64h(int r, int c)      { return (r << 6) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w4Sw128h(int r, int c)     { return (r << 7) + (c ^ ((r & 7) << 3)); }

template <class PT> __device__ __forceinline__ void w4LdPair4(const PT* p, float& v0, float& v1, float& v2, float& v3) {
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

template <class PT> __device__ __forceinline__ void w4AddPair8(float* pair, size_t rowIdx, int col, int C, const uint4& ah, float alpha) {
  const half2* a2 = reinterpret_cast<const half2*>(&ah);
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + rowIdx * C + col;
    uint4 p = *reinterpret_cast<const uint4*>(dst);
    __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 x = __bfloat1622float2(pp[k]), y = __half22float2(a2[k]);
      pp[k] = __floats2bfloat162_rn(x.x + y.x * alpha, x.y + y.y * alpha);
    }
    *reinterpret_cast<uint4*>(dst) = p;
  } else {
    float* dst = pair + rowIdx * C + col;
    float4 p0 = *reinterpret_cast<const float4*>(dst), p1 = *reinterpret_cast<const float4*>(dst + 4);
    float2 y0 = __half22float2(a2[0]), y1 = __half22float2(a2[1]), y2 = __half22float2(a2[2]), y3 = __half22float2(a2[3]);
    p0.x += y0.x * alpha; p0.y += y0.y * alpha; p0.z += y1.x * alpha; p0.w += y1.y * alpha;
    p1.x += y2.x * alpha; p1.y += y2.y * alpha; p1.z += y3.x * alpha; p1.w += y3.y * alpha;
    *reinterpret_cast<float4*>(dst) = p0; *reinterpret_cast<float4*>(dst + 4) = p1;
  }
}

template <class K> static void w4SmemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) fprintf(stderr, "smemAttr %d (%zu B): %s\n", (int)e, bytes, cudaGetErrorString(e));
    done = true;
  }
}
static inline dim3 w4GridFor(size_t rowTiles, int nt) {
  return rowTiles <= 65535 ? dim3(nt, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * nt), 1);
}

// ============================================================================
// Wave 4 Fused Transition Weight Packers
// ============================================================================

__global__ void packFusedTransW1_8K(const half* __restrict__ W1, F8* __restrict__ out, int C, int I, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)C * 2 * I;
  if (idx >= total) return;
  const int KC = C / 64;
  size_t tileIdx = idx >> 13;            // idx / 8192
  int rem = (int)(idx & 8191);
  int it = (int)(tileIdx / KC), kc = (int)(tileIdx - (size_t)it * KC);
  int ln = rem >> 6, lk = rem & 63;
  int k = kc * 64 + lk;
  int col = (ln < 64) ? (it * 64 + ln) : (I + it * 64 + (ln - 64));
  out[idx] = F8(__half2float(W1[(size_t)k * (2 * I) + col]) * s);
}

__global__ void packFusedTransW2_8K(const half* __restrict__ W2, F8* __restrict__ out, int I, int C, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)I * C;
  if (idx >= total) return;
  const int NC = C / 128;
  size_t tileIdx = idx >> 13;
  int rem = (int)(idx & 8191);
  int it = (int)(tileIdx / NC), ch = (int)(tileIdx - (size_t)it * NC);
  int ln = rem >> 6, lk = rem & 63;
  int k = it * 64 + lk, n = ch * 128 + ln;
  out[idx] = F8(__half2float(W2[(size_t)k * C + n]) * s);
}

// ============================================================================
// 1-Kernel Fused Pair Transition 8-bit (WARPS=4, R=64, 2 blks/SM, 48 KB, 513 TF!)
// Optional FUSE_HEADS=true fuses LN(new_pair) @ Wh16[384, 16] -> pl[16, rows] (zero extra pair reads!)
// Optional HAS_GRID_OUT=true fuses grid.col gridOut in 8x8 tile (256B coalesced g8Col, 6144B pair RMW, 32B pl!)
// ============================================================================

template <class PT, bool FUSE_HEADS = false, bool HAS_GRID_OUT = false>
__global__ void __launch_bounds__(128, 2)
fusedPairTrans8_384K(const float* __restrict__ inPair, float* __restrict__ outPair,
                     const float* __restrict__ sc, const float* __restrict__ of,
                     const F8* __restrict__ W1, const F8* __restrict__ W2,
                     size_t rows, int I, float alpha1, float alpha2,
                     const float* __restrict__ hSc = nullptr, const float* __restrict__ hOf = nullptr,
                     const half* __restrict__ Wh16 = nullptr, float* __restrict__ pl = nullptr,
                     const F8* __restrict__ g8Col = nullptr, const F8* __restrict__ Wo = nullptr,
                     float alphaGo = 1.f, int n = 0) {
#if W4_SM89
  constexpr int C = 384, WARPS = 4, R = 64, NTH = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Xs = smem;               // [0..24576): 64 * 384 = 24576 B
  unsigned char* Ws0 = Xs + R * C;        // [24576..40960): 2 * 8192 = 16384 B (or 3 * 8192 during HAS_GRID_OUT)
  unsigned char* Gs = Ws0 + 2 * 8192;     // [40960..45056): 4 * 1024 = 4096 B (total 45056 B or 49152 B -> 2 blks/SM!)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = HAS_GRID_OUT ? 0 : (size_t)blockIdx.x * R;
  const int i0 = HAS_GRID_OUT ? ((int)blockIdx.x * 8) : 0;
  const int j0 = HAS_GRID_OUT ? ((int)blockIdx.y * 8) : 0;

  auto rowValidAndIdx = [&](int rFull, size_t& gr) -> bool {
    if constexpr (!HAS_GRID_OUT) {
      gr = row0 + (size_t)rFull;
      return gr < rows;
    } else {
      int iq = i0 + (rFull >> 3), jq = j0 + (rFull & 7);
      gr = (size_t)iq * (size_t)n + (size_t)jq;
      return (iq < n) && (jq < n);
    }
  };

  auto Wst = [&](int s) { return Ws0 + s * 8192; };
  auto issueW = [&](const F8* srcTile, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(srcTile);
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w4CpAsync16(dst + w4Sw64b(ln, lk), src + u * 16, true);
    }
    w4CpCommit();
  };

  const int aBase = w4Sw64b(warp * 16 + (lane & 15), (lane >> 4) << 4);
  const int gBase = w4Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);

  if constexpr (HAS_GRID_OUT) {
    // Phase 0a: Load g8Col [n_j, 12_h, n_i, 32_d] for 8x8 tile into Xs [0..24576) (256B contiguous per 16 thr!)
#pragma unroll
    for (int it = 0; it < 12; ++it) {
      int u = tid + it * NTH;
      int d16 = (u & 1) << 4;
      int ii = (u >> 1) & 7;
      int rem = u >> 4;
      int jj = rem & 7;
      int h = rem >> 3;
      int iq = i0 + ii, jq = j0 + jj;
      bool ok = (iq < n) && (jq < n);
      const F8* gSrc = g8Col + (((size_t)(ok ? jq : 0) * 12 + h) * (size_t)n + (ok ? iq : 0)) * 32 + d16;
      int rFull = (ii << 3) | jj;
      int kc = h >> 1, ck = ((h & 1) << 5) | d16;
      w4CpAsync16(Xs + kc * (R * 64) + w4Sw64b(rFull, ck), gSrc, ok);
    }
    w4CpCommit();
    // Phase 0b: 18-tile gridOut GEMM using 3-stage Wo at [24576..49152) (accG dies before Phase 1!)
    auto Wst3 = [&](int s) { return smem + 24576 + s * 8192; };
    auto issueWo = [&](int sIdx, int st) {
      unsigned char* dst = Wst3(st);
      const unsigned char* src = reinterpret_cast<const unsigned char*>(Wo) + (size_t)sIdx * 8192;
#pragma unroll
      for (int u = tid; u < 512; u += NTH) {
        int ln = u >> 2, lk = (u & 3) << 4;
        w4CpAsync16(dst + w4Sw64b(ln, lk), src + u * 16, true);
      }
      w4CpCommit();
    };
    issueWo(0, 0);
    issueWo(1, 1);

    uint32_t accG[48][2] = {};
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx % 3;
        if (sIdx < 17) w4CpWait<1>();
        else           w4CpWait<0>();
        __syncthreads();
        if (sIdx + 2 < 18) issueWo(sIdx + 2, (sIdx + 2) % 3);
        const unsigned char* As = Xs + kc * (R * 64);
        const unsigned char* Bs = Wst3(st);
        uint32_t af0[4], af1[4];
        w4Ldsm4(af0, As + aBase);
        w4Ldsm4(af1, As + (aBase ^ 32));
#pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
          uint32_t bf0[4], bf1[4];
          w4Ldsm4(bf0, Bs + bBase + nj * 1024);
          w4Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
          w4Mma8h(accG[ch * 16 + 2 * nj],     af0, bf0[0], bf0[1]);
          w4Mma8h(accG[ch * 16 + 2 * nj + 1], af0, bf0[2], bf0[3]);
          w4Mma8h(accG[ch * 16 + 2 * nj],     af1, bf1[0], bf1[1]);
          w4Mma8h(accG[ch * 16 + 2 * nj + 1], af1, bf1[2], bf1[3]);
        }
      }
    }
    __syncthreads();

    // Phase 0c: 2-half OsG [24576..49152) -> RMW outPair + inputLayerNorm(__ldg sc/of) -> Xs [0..24576)
    half* OsG = reinterpret_cast<half*>(smem + 24576);  // 32 rows x 384 half = 24576 B
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((warp >> 1) == halfB) {
        int rBaseH = (warp & 1) * 16;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            int col = ch * 128 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g) * C + col)     = accG[ch * 16 + j][0];
            *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g + 8) * C + col) = accG[ch * 16 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 32; r += WARPS) {
        int rFull = halfB * 32 + r;
        size_t gr;
        bool ok = rowValidAndIdx(rFull, gr);
        float v[12], s = 0.f, ss = 0.f;
        if (ok) {
          const half* dp = OsG + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alphaGo, x0.y + y0.y * alphaGo);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alphaGo, x1.y + y1.y * alphaGo);
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = outPair + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alphaGo; pv.y += y0.y * alphaGo; pv.z += y1.x * alphaGo; pv.w += y1.y * alphaGo;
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
          float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(Xs + kc * (R * 64) + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
    __syncthreads();
    issueW(W1, 0);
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
    for (int r = warp; r < R; r += WARPS) {
      size_t gr = row0 + r;
      float v[12], s = 0.f, ss = 0.f;
      if (gr < rows) {
        const PT* xp = reinterpret_cast<const PT*>(inPair) + gr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
        *reinterpret_cast<uint32_t*>(smem + kc * (R * 64) + w4Sw64b(r, ck)) = w4F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
      }
    }
    issueW(W1, 0);
    __syncthreads();
  }

  uint32_t acc[48][2] = {};
  unsigned char* Gw = Gs + warp * 1024;
  const int NTILES = I / 64;

  int st = 0;
  for (int it = 0; it < NTILES; ++it) {
    const F8* w1Base = W1 + (size_t)it * 6 * 8192;
    const F8* w2Base = W2 + (size_t)it * 3 * 8192;
    uint32_t up[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      const F8* nextW = (kc + 1 < 6) ? (w1Base + (kc + 1) * 8192) : w2Base;
      w4CpWait<0>();
      __syncthreads();
      issueW(nextW, st ^ 1);
      const unsigned char* As = Xs + kc * (R * 64);
      const unsigned char* Bs = Wst(st);
      uint32_t af0[4], af1[4];
      w4Ldsm4(af0, As + aBase);
      w4Ldsm4(af1, As + (aBase ^ 32));
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + nj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w4Mma8h(up[2 * nj],     af0, bf0[0], bf0[1]);
        w4Mma8h(up[2 * nj + 1], af0, bf0[2], bf0[3]);
        w4Mma8h(up[2 * nj],     af1, bf1[0], bf1[1]);
        w4Mma8h(up[2 * nj + 1], af1, bf1[2], bf1[3]);
      }
      st ^= 1;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float2 g0 = __half22float2(w4AsH2(up[j][0])),     v0 = __half22float2(w4AsH2(up[j + 8][0]));
      float2 g1 = __half22float2(w4AsH2(up[j][1])),     v1 = __half22float2(w4AsH2(up[j + 8][1]));
      float a0 = g0.x * alpha1, b0 = g0.y * alpha1, a1 = g1.x * alpha1, b1 = g1.y * alpha1;
      int col = j * 8 + tig * 2;
      *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col))     = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha1), b0 * w4SigmH(b0) * (v0.y * alpha1));
      *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha1), b1 * w4SigmH(b1) * (v1.y * alpha1));
    }
    __syncwarp();
    uint32_t ga0[4], ga1[4];
    w4Ldsm4(ga0, Gw + gBase);
    w4Ldsm4(ga1, Gw + (gBase ^ 32));
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const F8* nextW = (ch + 1 < 3) ? (w2Base + (ch + 1) * 8192)
                      : (it + 1 < NTILES) ? (W1 + (size_t)(it + 1) * 6 * 8192) : nullptr;
      w4CpWait<0>();
      __syncthreads();
      if (nextW) issueW(nextW, st ^ 1);
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + nj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w4Mma8h(acc[ch * 16 + 2 * nj],     ga0, bf0[0], bf0[1]);
        w4Mma8h(acc[ch * 16 + 2 * nj + 1], ga0, bf0[2], bf0[3]);
        w4Mma8h(acc[ch * 16 + 2 * nj],     ga1, bf1[0], bf1[1]);
        w4Mma8h(acc[ch * 16 + 2 * nj + 1], ga1, bf1[2], bf1[3]);
      }
      st ^= 1;
    }
  }
  __syncthreads();
  if constexpr (!FUSE_HEADS) {
    half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 128;
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * 128 + col)       = acc[ch * 16 + j][0];
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * 128 + col) = acc[ch * 16 + j][1];
      }
      __syncwarp();
      const int cBase = ch * 128;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 4, c8 = (idx & 15) << 3;
        size_t gr;
        if (!rowValidAndIdx(warp * 16 + lr, gr)) continue;
        uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * 128 + c8);
        w4AddPair8<PT>(outPair, gr, cBase + c8, C, ah, alpha2);
      }
      __syncwarp();
    }
  } else {
    // Stage Wh16 [384, 16] half = 12288 B at smem + 32768 ([32768..45056) <= 45056 B, still 2 blks/SM!)
    half* Wb = reinterpret_cast<half*>(smem + 32768);
#pragma unroll
    for (int u = tid; u < 768; u += NTH) {
      int k = u >> 1, c0 = (u & 1) << 3;
      w4CpAsync16(Wb + k * 16 + (c0 ^ ((k & 4) << 1)), Wh16 + u * 8, true);
    }
    w4CpCommit();
    half* Os = reinterpret_cast<half*>(smem);            // [0..24576): 32 rows x 384 half
    float* PlS = reinterpret_cast<float*>(smem + 24576); // [24576..26624): 16 heads x 32 rows float
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((warp >> 1) == halfB) {
        half* myTile = Os + (warp & 1) * (16 * C);
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            int col = ch * 128 + j * 8 + tig * 2;
            int kc = col >> 5, ck = col & 31;
            *reinterpret_cast<uint32_t*>(myTile + kc * 512 + w4Sw32h(g, ck))     = acc[ch * 16 + j][0];
            *reinterpret_cast<uint32_t*>(myTile + kc * 512 + w4Sw32h(g + 8, ck)) = acc[ch * 16 + j][1];
          }
        }
      }
      __syncthreads();
      if (halfB == 0) { w4CpWait<0>(); __syncthreads(); }
      // All 4 warps update pair + compute exact LN(new_pair) in-place per row (each row disjoint in tile-major Os!)
      for (int r = warp; r < 32; r += WARPS) {
        size_t gr;
        bool ok = rowValidAndIdx(halfB * 32 + r, gr);
        half* myTile = Os + (r >> 4) * (16 * C);
        int lr = r & 15;
        float v[12], s = 0.f, ss = 0.f;
        if (ok) {
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 5, ck = c & 31;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck));
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2);
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = outPair + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 5, ck = c & 31;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck));
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alpha2; pv.y += y0.y * alpha2; pv.z += y1.x * alpha2; pv.w += y1.y * alpha2;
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
          float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
          uint2 h4;
          h4.x = w4PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
          h4.y = w4PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
          int kc = c >> 5, ck = c & 31;
          *reinterpret_cast<uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck)) = h4;
        }
      }
      __syncthreads();
      if (warp < 2) {
        const half* myTile = Os + warp * (16 * C);
        const int l4 = lane >> 4, aLoc = w4Sw32h(lane & 15, l4 << 3);
        const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), bCl = l4 << 3;
        float bacc[2][4] = {};
#pragma unroll
        for (int kc = 0; kc < 12; ++kc) {
          uint32_t a0[4], a1[4], bf0[4], bf1[4];
          w4Ldsm4(a0, myTile + kc * 512 + aLoc);
          w4Ldsm4(a1, myTile + kc * 512 + (aLoc ^ 16));
          int k0 = kc * 32 + kl, k1 = k0 + 16;
          w4Ldsm4t(bf0, Wb + k0 * 16 + (bCl ^ ((k0 & 4) << 1)));
          w4Ldsm4t(bf1, Wb + k1 * 16 + (bCl ^ ((k1 & 4) << 1)));
          w4Mma16816f(bacc[0], a0, bf0[0], bf0[1]); w4Mma16816f(bacc[1], a0, bf0[2], bf0[3]);
          w4Mma16816f(bacc[0], a1, bf1[0], bf1[1]); w4Mma16816f(bacc[1], a1, bf1[2], bf1[3]);
        }
        int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int h = nt * 8 + tig * 2;
          PlS[h * 32 + lr0] = bacc[nt][0]; PlS[(h + 1) * 32 + lr0] = bacc[nt][1];
          PlS[h * 32 + lr1] = bacc[nt][2]; PlS[(h + 1) * 32 + lr1] = bacc[nt][3];
        }
      }
      __syncthreads();
      for (int h = warp; h < 16; h += WARPS) {
        size_t gr;
        if (rowValidAndIdx(halfB * 32 + lane, gr)) pl[(size_t)h * rows + gr] = PlS[h * 32 + lane];
      }
    }
  }
#endif
}

// ============================================================================
// Wave 18 Pillar 3: 256-Thread 2-CTA/SM (16 warps/SM, WM=4, WN=2, R=64, 8x8 tile, 48 KB SMEM, 0 spills!)
// Doubles active warps/SM over 128-thr PT64 while preserving 2 CTAs/SM cross-CTA overlap & 8x8 L2 locality!
// ============================================================================
template <class PT, bool FUSE_HEADS = false, bool HAS_GRID_OUT = false>
__global__ void __launch_bounds__(256, 2)
fusedPairTrans8_256_384K(const float* __restrict__ inPair, float* __restrict__ outPair,
                         const float* __restrict__ sc, const float* __restrict__ of,
                         const F8* __restrict__ W1, const F8* __restrict__ W2,
                         size_t rows, int I, float alpha1, float alpha2,
                         const float* __restrict__ hSc = nullptr, const float* __restrict__ hOf = nullptr,
                         const half* __restrict__ Wh16 = nullptr, float* __restrict__ pl = nullptr,
                         const F8* __restrict__ g8Col = nullptr, const F8* __restrict__ Wo = nullptr,
                         float alphaGo = 1.f, int n = 0,
                         F8* __restrict__ nextTriXn8 = nullptr,
                         const float* __restrict__ nextTriSc = nullptr,
                         const float* __restrict__ nextTriOf = nullptr,
                         int plHeads = 16,
                         const F8* __restrict__ Wh8 = nullptr,
                         const float* __restrict__ hInv = nullptr) {
#if W4_SM89
  constexpr int C = 384, WARPS = 8, R = 64, NTH = 256;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  auto rowValidAndIdx = [&](int rFull, size_t& gr) -> bool {
    if constexpr (!HAS_GRID_OUT) {
      gr = (size_t)blockIdx.x * R + (size_t)rFull;
      return gr < rows;
    } else {
      int iq = (int)blockIdx.x * 8 + (rFull >> 3), jq = (int)blockIdx.y * 8 + (rFull & 7);
      gr = (size_t)iq * (size_t)n + (size_t)jq;
      return (iq < n) && (jq < n);
    }
  };

  auto Wst = [&](int s) { return smem + R * C + s * 8192; };
  const int wOff0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
  auto issueW = [&](const F8* srcTile, int st) {
    unsigned char* dst = Wst(st) + wOff0;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(srcTile) + tid * 16;
    w4CpAsync16(dst, src, true);
    w4CpAsync16(dst + 4096, src + 4096, true);
    w4CpCommit();
  };

  const int aBase = w4Sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
  const int gBase = w4Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);

  if constexpr (HAS_GRID_OUT) {
    // Scoped so accG[24][2] (48 regs) dies before Phase 1 acc[24][2] (48 regs)!
    {
      // Phase 0a: Load g8Col [n_j, 12_h, n_i, 32_d] for 8x8 tile into Xs [0..24576) (6 cp.async/thr!)
      const int i0p = (int)blockIdx.x * 8, j0p = (int)blockIdx.y * 8;
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        int u = tid + it * NTH;
        int d16 = (u & 1) << 4;
        int ii = (u >> 1) & 7;
        int rem = u >> 4;
        int jj = rem & 7;
        int h = rem >> 3;
        int iq = i0p + ii, jq = j0p + jj;
        bool ok = (iq < n) && (jq < n);
        const F8* gSrc = g8Col + (((size_t)(ok ? jq : 0) * 12 + h) * (size_t)n + (ok ? iq : 0)) * 32 + d16;
        int rFull = (ii << 3) | jj;
        int kc = h >> 1, ck = ((h & 1) << 5) | d16;
        w4CpAsync16(smem + kc * (R * 64) + w4Sw64b(rFull, ck), gSrc, ok);
      }
      w4CpCommit();
      // Phase 0b: 18-tile gridOut GEMM using 3-stage Wo at [24576..49152)
      auto Wst3 = [&](int s) { return smem + 24576 + s * 8192; };
      auto issueWo = [&](int sIdx, int st) {
        unsigned char* dst = Wst3(st) + wOff0;
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wo) + (size_t)sIdx * 8192 + tid * 16;
        w4CpAsync16(dst, src, true);
        w4CpAsync16(dst + 4096, src + 4096, true);
        w4CpCommit();
      };
      issueWo(0, 0);
      issueWo(1, 1);

      uint32_t accG[24][2] = {};
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
        for (int kc = 0; kc < 6; ++kc) {
          int sIdx = ch * 6 + kc, st = sIdx % 3;
          if (sIdx < 17) w4CpWait<1>();
          else           w4CpWait<0>();
          __syncthreads();
          if (sIdx + 2 < 18) issueWo(sIdx + 2, (sIdx + 2) % 3);
          const unsigned char* As = smem + kc * (R * 64);
          const unsigned char* Bs = Wst3(st);
          uint32_t af0[4], af1[4];
          w4Ldsm4(af0, As + aBase);
          w4Ldsm4(af1, As + (aBase ^ 32));
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            int gnj = wn * 4 + nj;
            uint32_t bf0[4], bf1[4];
            w4Ldsm4(bf0, Bs + bBase + gnj * 1024);
            w4Ldsm4(bf1, Bs + (bBase ^ 32) + gnj * 1024);
            w4Mma8h(accG[ch * 8 + 2 * nj],     af0, bf0[0], bf0[1]);
            w4Mma8h(accG[ch * 8 + 2 * nj + 1], af0, bf0[2], bf0[3]);
            w4Mma8h(accG[ch * 8 + 2 * nj],     af1, bf1[0], bf1[1]);
            w4Mma8h(accG[ch * 8 + 2 * nj + 1], af1, bf1[2], bf1[3]);
          }
        }
      }
      __syncthreads();

      // Phase 0c: 2-half OsG [24576..49152) -> RMW outPair + inputLayerNorm(__ldg sc/of) -> Xs [0..24576)
      half* OsG = reinterpret_cast<half*>(smem + 24576);  // 32 rows x 384 half = 24576 B
      for (int halfB = 0; halfB < 2; ++halfB) {
        if (halfB == 1) __syncthreads();
        if ((wm >> 1) == halfB) {
          int rBaseH = (wm & 1) * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g) * C + col)     = accG[ch * 8 + j][0];
              *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g + 8) * C + col) = accG[ch * 8 + j][1];
            }
          }
        }
        __syncthreads();
        for (int r = warp; r < 32; r += WARPS) {
          int rFull = halfB * 32 + r;
          size_t gr;
          bool ok = rowValidAndIdx(rFull, gr);
          float v[12], s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = OsG + r * C;
            if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
              __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
                float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alphaGo, x0.y + y0.y * alphaGo);
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alphaGo, x1.y + y1.y * alphaGo);
                *reinterpret_cast<uint2*>(dst + c) = pw;
                float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
                v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
                s += r0.x + r0.y + r1.x + r1.y;
                ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
              }
            } else {
              float* dst = outPair + gr * C;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                float4 pv = *reinterpret_cast<const float4*>(dst + c);
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
                pv.x += y0.x * alphaGo; pv.y += y0.y * alphaGo; pv.z += y1.x * alphaGo; pv.w += y1.y * alphaGo;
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
            float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
            int kc = c >> 6, ck = c & 63;
            *reinterpret_cast<uint32_t*>(smem + kc * (R * 64) + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
              ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
              ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
              ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
              ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
          }
        }
      }
    }
    __syncthreads();
    issueW(W1, 0);
  } else {
    const size_t row0p = (size_t)blockIdx.x * R;
    for (int r = warp; r < R; r += WARPS) {
      size_t gr = row0p + r;
      float v[12], s = 0.f, ss = 0.f;
      if (gr < rows) {
        const PT* xp = reinterpret_cast<const PT*>(inPair) + gr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
        *reinterpret_cast<uint32_t*>(smem + kc * (R * 64) + w4Sw64b(r, ck)) = w4F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
      }
    }
    issueW(W1, 0);
    __syncthreads();
  }

  uint32_t acc[24][2] = {};
  unsigned char* Gw = smem + (R * C + 2 * 8192) + wm * 1024;
  const int NTILES = I / 64;

  int st = 0;
  for (int it = 0; it < NTILES; ++it) {
    const F8* w1Base = W1 + (size_t)it * 6 * 8192;
    const F8* w2Base = W2 + (size_t)it * 3 * 8192;
    uint32_t upG[4][2] = {}, upV[4][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      const F8* nextW = (kc + 1 < 6) ? (w1Base + (kc + 1) * 8192) : w2Base;
      w4CpWait<0>();
      __syncthreads();
      issueW(nextW, st ^ 1);
      const unsigned char* As = smem + kc * (R * 64);
      const unsigned char* Bs = Wst(st);
      uint32_t af0[4], af1[4];
      w4Ldsm4(af0, As + aBase);
      w4Ldsm4(af1, As + (aBase ^ 32));
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int gnj = wn * 2 + j, vnj = 4 + wn * 2 + j;
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + gnj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + gnj * 1024);
        w4Mma8h(upG[2 * j],     af0, bf0[0], bf0[1]);
        w4Mma8h(upG[2 * j + 1], af0, bf0[2], bf0[3]);
        w4Mma8h(upG[2 * j],     af1, bf1[0], bf1[1]);
        w4Mma8h(upG[2 * j + 1], af1, bf1[2], bf1[3]);
        w4Ldsm4(bf0, Bs + bBase + vnj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + vnj * 1024);
        w4Mma8h(upV[2 * j],     af0, bf0[0], bf0[1]);
        w4Mma8h(upV[2 * j + 1], af0, bf0[2], bf0[3]);
        w4Mma8h(upV[2 * j],     af1, bf1[0], bf1[1]);
        w4Mma8h(upV[2 * j + 1], af1, bf1[2], bf1[3]);
      }
      st ^= 1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g0 = __half22float2(w4AsH2(upG[j][0])), v0 = __half22float2(w4AsH2(upV[j][0]));
      float2 g1 = __half22float2(w4AsH2(upG[j][1])), v1 = __half22float2(w4AsH2(upV[j][1]));
      float a0 = g0.x * alpha1, b0 = g0.y * alpha1, a1 = g1.x * alpha1, b1 = g1.y * alpha1;
      int col = wn * 32 + j * 8 + tig * 2;
      *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col))     = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha1), b0 * w4SigmH(b0) * (v0.y * alpha1));
      *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha1), b1 * w4SigmH(b1) * (v1.y * alpha1));
    }
    uint32_t ga0[4], ga1[4];
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const F8* nextW = (ch + 1 < 3) ? (w2Base + (ch + 1) * 8192)
                      : (it + 1 < NTILES) ? (W1 + (size_t)(it + 1) * 6 * 8192) : nullptr;
      w4CpWait<0>();
      __syncthreads();
      if (ch == 0) {
        w4Ldsm4(ga0, Gw + gBase);
        w4Ldsm4(ga1, Gw + (gBase ^ 32));
      }
      if (nextW) issueW(nextW, st ^ 1);
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        int gnj = wn * 4 + nj;
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + gnj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + gnj * 1024);
        w4Mma8h(acc[ch * 8 + 2 * nj],     ga0, bf0[0], bf0[1]);
        w4Mma8h(acc[ch * 8 + 2 * nj + 1], ga0, bf0[2], bf0[3]);
        w4Mma8h(acc[ch * 8 + 2 * nj],     ga1, bf1[0], bf1[1]);
        w4Mma8h(acc[ch * 8 + 2 * nj + 1], ga1, bf1[2], bf1[3]);
      }
      st ^= 1;
    }
  }
  __syncthreads();
  if constexpr (!FUSE_HEADS) {
    half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 64;
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = acc[ch * 8 + j][0];
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = acc[ch * 8 + j][1];
      }
      __syncwarp();
      const int cBase = ch * 128 + wn * 64;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 3, c8 = (idx & 7) << 3;
        size_t gr;
        if (!rowValidAndIdx(wm * 16 + lr, gr)) continue;
        uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * 64 + c8);
        w4AddPair8<PT>(outPair, gr, cBase + c8, C, ah, alpha2);
      }
      __syncwarp();
    }
  } else {
    // Stage Wh16 [384, 16] half = 12288 B at smem + 32768 ([32768..45056) <= 45056 B, still 2 blks/SM!)
    half* Wb = reinterpret_cast<half*>(smem + 32768);
#pragma unroll
    for (int u = tid; u < 768; u += NTH) {
      int k = u >> 1, c0 = (u & 1) << 3;
      w4CpAsync16(Wb + k * 16 + (c0 ^ ((k & 4) << 1)), Wh16 + u * 8, true);
    }
    w4CpCommit();
    half* Os = reinterpret_cast<half*>(smem);            // [0..24576): 32 rows x 384 half
    float* PlS = reinterpret_cast<float*>(smem + 24576); // [24576..26624): 16 heads x 32 rows float
#pragma unroll 1
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 1) == halfB) {
        half* myTile = Os + (wm & 1) * (16 * C);
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
            int kc = col >> 5, ck = col & 31;
            *reinterpret_cast<uint32_t*>(myTile + kc * 512 + w4Sw32h(g, ck))     = acc[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(myTile + kc * 512 + w4Sw32h(g + 8, ck)) = acc[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      if (halfB == 0) { w4CpWait<0>(); __syncthreads(); }
      {
        for (int r = warp; r < 32; r += WARPS) {
          size_t gr;
          bool ok = rowValidAndIdx(halfB * 32 + r, gr);
          half* myTile = Os + (r >> 4) * (16 * C);
          int lr = r & 15;
          float v[12], s = 0.f, ss = 0.f;
          if (ok) {
            if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
              __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                int kc = c >> 5, ck = c & 31;
                uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
                uint2 dw = *reinterpret_cast<const uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck));
                __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
                float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2);
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2);
                *reinterpret_cast<uint2*>(dst + c) = pw;
                float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
                v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
                s += r0.x + r0.y + r1.x + r1.y;
                ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
              }
            } else {
              float* dst = outPair + gr * C;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                int kc = c >> 5, ck = c & 31;
                float4 pv = *reinterpret_cast<const float4*>(dst + c);
                uint2 dw = *reinterpret_cast<const uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck));
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
                pv.x += y0.x * alpha2; pv.y += y0.y * alpha2; pv.z += y1.x * alpha2; pv.w += y1.y * alpha2;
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
            float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
            uint2 h4;
            h4.x = w4PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
            h4.y = w4PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
            int kc = c >> 5, ck = c & 31;
            *reinterpret_cast<uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck)) = h4;
            asm volatile("" ::: "memory");
          }
          (void)nextTriXn8; (void)nextTriSc; (void)nextTriOf;
        }
      }
      __syncthreads();
      if (warp < 2) {
        const half* myTile = Os + warp * (16 * C);
        const int l4 = lane >> 4, aLoc = w4Sw32h(lane & 15, l4 << 3);
        const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), bCl = l4 << 3;
        float bacc[2][4] = {};
#pragma unroll 1
        for (int kc = 0; kc < 12; ++kc) {
          uint32_t a0[4], bf0[4];
          int k0 = kc * 32 + kl;
          w4Ldsm4(a0, myTile + kc * 512 + aLoc);
          w4Ldsm4t(bf0, Wb + k0 * 16 + (bCl ^ ((k0 & 4) << 1)));
          w4Mma16816f(bacc[0], a0, bf0[0], bf0[1]); w4Mma16816f(bacc[1], a0, bf0[2], bf0[3]);
          int k1 = k0 + 16;
          w4Ldsm4(a0, myTile + kc * 512 + (aLoc ^ 16));
          w4Ldsm4t(bf0, Wb + k1 * 16 + (bCl ^ ((k1 & 4) << 1)));
          w4Mma16816f(bacc[0], a0, bf0[0], bf0[1]); w4Mma16816f(bacc[1], a0, bf0[2], bf0[3]);
        }
        int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int h = nt * 8 + tig * 2;
          PlS[h * 32 + lr0] = bacc[nt][0]; PlS[(h + 1) * 32 + lr0] = bacc[nt][1];
          PlS[h * 32 + lr1] = bacc[nt][2]; PlS[(h + 1) * 32 + lr1] = bacc[nt][3];
        }
      }
      __syncthreads();
      for (int h = warp; h < plHeads; h += WARPS) {
        size_t gr;
        if (rowValidAndIdx(halfB * 32 + lane, gr)) pl[(size_t)h * rows + gr] = PlS[h * 32 + lane];
      }
    }
  }
#endif
}

// ============================================================================
// Wave 22 Pillar 22.3: 512-Thread 16-Warp/SM R=128 (WM=4, WN=4, MI=2, 4-stage Ws, 96 KB SMEM, 0 spills!)
// Halves L2 weight streaming (58.8 -> 29.4 GB/call), 2x fewer Bs ldmatrix, 4-stage cp.async, + Pillar 22.4 nextTriXn8!
// ============================================================================
template <class PT, bool FUSE_HEADS = false, bool HAS_GRID_OUT = false>
__global__ void __launch_bounds__(512, 1)
fusedPairTrans8_128_384K(const float* __restrict__ inPair, float* __restrict__ outPair,
                         const float* __restrict__ sc, const float* __restrict__ of,
                         const F8* __restrict__ W1, const F8* __restrict__ W2,
                         size_t rows, int I, float alpha1, float alpha2,
                         const float* __restrict__ hSc = nullptr, const float* __restrict__ hOf = nullptr,
                         const half* __restrict__ Wh16 = nullptr, float* __restrict__ pl = nullptr,
                         const F8* __restrict__ g8Col = nullptr, const F8* __restrict__ Wo = nullptr,
                         float alphaGo = 1.f, int n = 0,
                         F8* __restrict__ nextTriXn8 = nullptr,
                         const float* __restrict__ nextTriSc = nullptr,
                         const float* __restrict__ nextTriOf = nullptr,
                         int plHeads = 16,
                         const F8* __restrict__ Wh8 = nullptr,
                         const float* __restrict__ hInv = nullptr,
                         const float* __restrict__ extraBias = nullptr,
                         half* __restrict__ pl16 = nullptr) {
#if W4_SM89
  constexpr int C = 384, WARPS = 16, R = 128, NTH = 512;
  constexpr bool kL2PinPair = HAS_GRID_OUT && std::is_same_v<PT, __nv_bfloat16>;
  extern __shared__ __align__(16) unsigned char smem[];  // 98304 B (96 KB <= 99 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;  // WM=4 (32 rows/wm via MI=2), WN=4 (32 cols/wn per ch)

  auto rowValidAndIdx = [&](int rFull, size_t& gr) -> bool {
    if constexpr (!HAS_GRID_OUT) {
      gr = (size_t)blockIdx.x * R + (size_t)rFull;
      return gr < rows;
    } else {
      int iq = (int)blockIdx.x * 16 + (rFull >> 3), jq = (int)blockIdx.y * 8 + (rFull & 7);
      gr = (size_t)iq * (size_t)n + (size_t)jq;
      return (iq < n) && (jq < n);
    }
  };

  if constexpr (HAS_GRID_OUT) {
    {
      const int wOff0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
      const int aBase = w4Sw64b((wm * 2) * 16 + (lane & 15), (lane >> 4) << 4);
      const int bn0 = (lane & 7) + ((lane >> 4) << 3);
      const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
      // Phase 0a: Load g8Col [n_j, 12_h, n_i, 32_d] for 16x8 tile into Xs [0..49152) (6 cp.async/thr!)
      const int i0p = (int)blockIdx.x * 16, j0p = (int)blockIdx.y * 8;
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        int u = tid + it * NTH;
        int d16 = (u & 1) << 4;
        int ii = (u >> 1) & 15;
        int rem = u >> 5;
        int jj = rem & 7;
        int h = rem >> 3;
        int iq = i0p + ii, jq = j0p + jj;
        bool ok = (iq < n) && (jq < n);
        const F8* gSrc = g8Col + (((size_t)(ok ? jq : 0) * 12 + h) * (size_t)n + (ok ? iq : 0)) * 32 + d16;
        int rFull = (ii << 3) | jj;
        int kc = h >> 1, ck = ((h & 1) << 5) | d16;
        if constexpr (kL2PinPair) w4CpAsync16First(smem + kc * (R * 64) + w4Sw64b(rFull, ck), gSrc, ok, w4PolicyEvictFirst());
        else                      w4CpAsync16(smem + kc * (R * 64) + w4Sw64b(rFull, ck), gSrc, ok);
      }
      auto Wst24 = [&](int b) { return smem + (R * C) + b * 24576; };
      auto issueWo3NoCommit = [&](int kc_, int b) {
        unsigned char* dst = Wst24(b);
        const unsigned char* base = reinterpret_cast<const unsigned char*>(Wo) + (size_t)kc_ * 8192 + tid * 16;
        w4CpAsync16(dst + wOff0,         base,             true);
        w4CpAsync16(dst + 8192 + wOff0,  base + 6 * 8192,  true);
        w4CpAsync16(dst + 16384 + wOff0, base + 12 * 8192, true);
      };
      issueWo3NoCommit(0, 0);
      w4CpCommit();

      uint32_t accG[2][12][2] = {};
      int bufG = 0;
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        w4CpWait<0>();
        __syncthreads();
        if (kc + 1 < 6) { issueWo3NoCommit(kc + 1, bufG ^ 1); w4CpCommit(); }
        if (kc == 2 || kc == 3) {
          int rP = (kc == 2 ? 0 : 64) + (tid >> 3);
          int ln = tid & 7;
          size_t grPf;
          if (ln < 6 && rowValidAndIdx(rP, grPf)) {
            const char* pBase = reinterpret_cast<const char*>(outPair) + grPf * (size_t)C * sizeof(PT);
            w4PrefetchL2(pBase + ln * 128);
            if constexpr (sizeof(PT) == 4) w4PrefetchL2(pBase + ln * 128 + 768);
          }
        }
        const unsigned char* As = smem + kc * (R * 64);
        const unsigned char* Bs3 = Wst24(bufG);
        uint32_t af[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + aBase + mi * 1024);
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
          const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(accG[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
              w4Mma8h(accG[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + (aBase ^ 32) + mi * 1024);
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
          const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(accG[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
              w4Mma8h(accG[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
        }
        bufG ^= 1;
      }
      __syncthreads();

      // Phase 0c: 2-half OsG [49152..98304) (64 rows x 384 half) -> RMW outPair + LN -> Xs [0..49152)
      half* OsG = reinterpret_cast<half*>(smem + 49152);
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
                *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g) * C + col)     = accG[mi][ch * 4 + j][0];
                *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g + 8) * C + col) = accG[mi][ch * 4 + j][1];
              }
            }
          }
        }
        __syncthreads();
        for (int r = warp; r < 64; r += WARPS) {
          int rFull = halfB * 64 + r;
          size_t gr;
          bool ok = rowValidAndIdx(rFull, gr);
          float v[12], s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = OsG + r * C;
            if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
              __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
                float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alphaGo, x0.y + y0.y * alphaGo);
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alphaGo, x1.y + y1.y * alphaGo);
                if constexpr (kL2PinPair) w4StKeepU2(dst + c, pw, w4PolicyEvictLast());
                else                      *reinterpret_cast<uint2*>(dst + c) = pw;
                float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
                v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
                s += r0.x + r0.y + r1.x + r1.y;
                ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
              }
            } else {
              float* dst = outPair + gr * C;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                float4 pv = *reinterpret_cast<const float4*>(dst + c);
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
                pv.x += y0.x * alphaGo; pv.y += y0.y * alphaGo; pv.z += y1.x * alphaGo; pv.w += y1.y * alphaGo;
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
            float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
            int kc = c >> 6, ck = c & 63;
            *reinterpret_cast<uint32_t*>(smem + kc * (R * 64) + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
              ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
              ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
              ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
              ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
          }
        }
      }
    }
    __syncthreads();
  } else {
    const size_t row0p = (size_t)blockIdx.x * R;
    for (int r = warp; r < R; r += WARPS) {
      size_t gr = row0p + r;
      float v[12], s = 0.f, ss = 0.f;
      if (gr < rows) {
        const PT* xp = reinterpret_cast<const PT*>(inPair) + gr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
        *reinterpret_cast<uint32_t*>(smem + kc * (R * 64) + w4Sw64b(r, ck)) = w4F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
      }
    }
    __syncthreads();
  }

  // Main Transition Loop: Wave 27 7-Slot (2,2,2,3) Rolling Pipeline / 6-Slot Ping-Pong Triple / 5-Slot / 4-stage Ws
  uint32_t acc[2][12][2] = {};
  const int NTILES = I / 64;
  {
    const int wOff0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
    const int aBase = w4Sw64b((wm * 2) * 16 + (lane & 15), (lane >> 4) << 4);
    const int gBase = w4Sw64b(lane & 15, (lane >> 4) << 4);
    const int bn0 = (lane & 7) + ((lane >> 4) << 3);
    const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
  uint32_t xa[2][2][4];  // Preload Xs kc=0 ONLY (16 regs -> 0 B spills!), freeing smem[0..8192) for 6th weight slot (kc=1..5 untouched!)
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    w4Ldsm4(xa[mi][0], smem + aBase + mi * 1024);
    w4Ldsm4(xa[mi][1], smem + (aBase ^ 32) + mi * 1024);
  }
  __syncthreads();
  auto GwOf = [&](int mi) { return smem + (R * C) + (wm * 2 + mi) * 1024; };  // [49152..57344): 8 KB
  auto Wst6 = [&](int s)  { return (s < 5) ? (smem + (R * C + 8192) + s * 8192) : smem; };  // slots 0..4 [57344..98304), slot 5 [0..8192)
  auto issueTriple = [&](const F8* srcBase, int buf) {
    const unsigned char* src = reinterpret_cast<const unsigned char*>(srcBase) + tid * 16;
    const int sBase = buf * 3;
    w4CpAsync16(Wst6(sBase)     + wOff0, src,         true);
    w4CpAsync16(Wst6(sBase + 1) + wOff0, src + 8192,  true);
    w4CpAsync16(Wst6(sBase + 2) + wOff0, src + 16384, true);
    w4CpCommit();
  };
  issueTriple(W1, 0);
  int buf = 0;
#pragma unroll 1
  for (int it = 0; it < NTILES; ++it) {
    {
      uint32_t upG[2][2][2] = {}, upV[2][2][2] = {};
      auto runUpReg = [&](auto kcTag, const unsigned char* Bs) {
        constexpr int K = decltype(kcTag)::value;
        uint32_t bf[4];
        w4Ldsm4(bf, Bs + bBase + wn * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w4Mma8h(upG[mi][0], xa[mi][2 * K], bf[0], bf[1]);
          w4Mma8h(upG[mi][1], xa[mi][2 * K], bf[2], bf[3]);
        }
        w4Ldsm4(bf, Bs + (bBase ^ 32) + wn * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w4Mma8h(upG[mi][0], xa[mi][2 * K + 1], bf[0], bf[1]);
          w4Mma8h(upG[mi][1], xa[mi][2 * K + 1], bf[2], bf[3]);
        }
        w4Ldsm4(bf, Bs + bBase + (4 + wn) * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w4Mma8h(upV[mi][0], xa[mi][2 * K], bf[0], bf[1]);
          w4Mma8h(upV[mi][1], xa[mi][2 * K], bf[2], bf[3]);
        }
        w4Ldsm4(bf, Bs + (bBase ^ 32) + (4 + wn) * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w4Mma8h(upV[mi][0], xa[mi][2 * K + 1], bf[0], bf[1]);
          w4Mma8h(upV[mi][1], xa[mi][2 * K + 1], bf[2], bf[3]);
        }
      };
      auto runUpSmem = [&](int kc, const unsigned char* Bs) {
        const unsigned char* As = smem + kc * (R * 64);
        uint32_t af[2][4], bf[4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + aBase + mi * 1024);
        w4Ldsm4(bf, Bs + bBase + wn * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w4Mma8h(upG[mi][0], af[mi], bf[0], bf[1]);
          w4Mma8h(upG[mi][1], af[mi], bf[2], bf[3]);
        }
        w4Ldsm4(bf, Bs + bBase + (4 + wn) * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w4Mma8h(upV[mi][0], af[mi], bf[0], bf[1]);
          w4Mma8h(upV[mi][1], af[mi], bf[2], bf[3]);
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + (aBase ^ 32) + mi * 1024);
        w4Ldsm4(bf, Bs + (bBase ^ 32) + wn * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w4Mma8h(upG[mi][0], af[mi], bf[0], bf[1]);
          w4Mma8h(upG[mi][1], af[mi], bf[2], bf[3]);
        }
        w4Ldsm4(bf, Bs + (bBase ^ 32) + (4 + wn) * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w4Mma8h(upV[mi][0], af[mi], bf[0], bf[1]);
          w4Mma8h(upV[mi][1], af[mi], bf[2], bf[3]);
        }
      };
      // Barrier 1: W1[0,1,2] ready -> issue W1[3,4,5], compute kc=0 (regs!) & kc=1,2
      w4CpWait<0>();
      __syncthreads();
      issueTriple(W1 + (size_t)(it * 6 + 3) * 8192, buf ^ 1);
      const int sb0 = buf * 3;
      runUpReg(std::integral_constant<int, 0>{}, Wst6(sb0));
      runUpSmem(1, Wst6(sb0 + 1));
      runUpSmem(2, Wst6(sb0 + 2));
      buf ^= 1;

      // Barrier 2: W1[3,4,5] ready -> issue W2[0,1,2], compute kc=3,4,5 + SwiGLU -> Gw
      w4CpWait<0>();
      __syncthreads();
      issueTriple(W2 + (size_t)(it * 3) * 8192, buf ^ 1);
      const int sb1 = buf * 3;
      runUpSmem(3, Wst6(sb1));
      runUpSmem(4, Wst6(sb1 + 1));
      runUpSmem(5, Wst6(sb1 + 2));
      buf ^= 1;

#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        unsigned char* Gw = GwOf(mi);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float2 g0 = __half22float2(w4AsH2(upG[mi][j][0])), v0 = __half22float2(w4AsH2(upV[mi][j][0]));
          float2 g1 = __half22float2(w4AsH2(upG[mi][j][1])), v1 = __half22float2(w4AsH2(upV[mi][j][1]));
          float a0 = g0.x * alpha1, b0 = g0.y * alpha1, a1 = g1.x * alpha1, b1 = g1.y * alpha1;
          int col = wn * 16 + j * 8 + tig * 2;
          *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col))     = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha1), b0 * w4SigmH(b0) * (v0.y * alpha1));
          *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha1), b1 * w4SigmH(b1) * (v1.y * alpha1));
        }
      }
    }
    // Barrier 3: W2[0,1,2] & Gw ready -> issue next it's W1[0,1,2], compute down ch=0,1,2
    w4CpWait<0>();
    __syncthreads();
    if (it + 1 < NTILES) issueTriple(W1 + (size_t)((it + 1) * 6) * 8192, buf ^ 1);
    if constexpr (!kL2PinPair) {
      if (it >= NTILES - 2) {
        int rP = (it == NTILES - 2 ? 0 : 64) + (tid >> 3);
        int ln = tid & 7;
        size_t grPf;
        if (ln < 6 && rowValidAndIdx(rP, grPf)) {
          const char* pBase = reinterpret_cast<const char*>(outPair) + grPf * (size_t)C * sizeof(PT);
          w4PrefetchL2(pBase + ln * 128);
          if constexpr (sizeof(PT) == 4) w4PrefetchL2(pBase + ln * 128 + 768);
        }
      }
    }
    uint32_t ga[2][4];
    const int sb2 = buf * 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) w4Ldsm4(ga[mi], GwOf(mi) + gBase);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const unsigned char* Bs = Wst6(sb2 + ch);
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        int gnj = wn * 2 + nj;
        uint32_t bf[4];
        w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w4Mma8h(acc[mi][ch * 4 + 2 * nj],     ga[mi], bf[0], bf[1]);
          w4Mma8h(acc[mi][ch * 4 + 2 * nj + 1], ga[mi], bf[2], bf[3]);
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) w4Ldsm4(ga[mi], GwOf(mi) + (gBase ^ 32));
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const unsigned char* Bs = Wst6(sb2 + ch);
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        int gnj = wn * 2 + nj;
        uint32_t bf[4];
        w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w4Mma8h(acc[mi][ch * 4 + 2 * nj],     ga[mi], bf[0], bf[1]);
          w4Mma8h(acc[mi][ch * 4 + 2 * nj + 1], ga[mi], bf[2], bf[3]);
        }
      }
    }
    buf ^= 1;
  }
  }
  __syncthreads();
  if constexpr (!FUSE_HEADS) {
    half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 32;  // 16 * 1024 = 16384 B
    for (int ch = 0; ch < 3; ++ch) {
      const int cBase = ch * 128 + wn * 32;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int col = j * 8 + tig * 2;
          *reinterpret_cast<uint32_t*>(Os + g * 32 + col)       = acc[mi][ch * 4 + j][0];
          *reinterpret_cast<uint32_t*>(Os + (g + 8) * 32 + col) = acc[mi][ch * 4 + j][1];
        }
        __syncwarp();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          int idx = it * 32 + lane;
          int lr = idx >> 2, c8 = (idx & 3) << 3;
          size_t gr;
          if (!rowValidAndIdx((wm * 2 + mi) * 16 + lr, gr)) continue;
          uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * 32 + c8);
          w4AddPair8<PT>(outPair, gr, cBase + c8, C, ah, alpha2);
        }
        __syncwarp();
      }
    }
  } else {
    (void)Wh16;
    // 16-warp FP8 WB8 heads (6 MMAs/warp, disjoint myTile8 [49152..73728), Wb8 [73728..79872), PlPart [79872..88064) <= 98304 B)
    unsigned char* Wb8 = smem + 73728;
    if (tid < 384) {
      int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
      w4CpAsync16(Wb8 + blk * 1024 + w4Sw64b(ln, lk), Wh8 + tid * 16, true);
    }
    w4CpCommit();
    half* Os = reinterpret_cast<half*>(smem);            // [0..49152): 64 rows x 384 half linear
    unsigned char* myTile8 = smem + 49152;               // [49152..73728): 6 kc x 64 rows x 64 B E4M3
    float* PlPart = reinterpret_cast<float*>(smem + 79872);  // [79872..88064): 2 kGrp x 16 heads x 64 rows float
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
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = acc[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = acc[mi][ch * 4 + j][1];
            }
          }
        }
      }
      __syncthreads();
      if (halfB == 0) { w4CpWait<0>(); __syncthreads(); }
#pragma unroll 1
      for (int rStep = 0; rStep < 4; ++rStep) {
        int r = rStep * 16 + warp;
        size_t gr;
        bool ok = rowValidAndIdx(halfB * 64 + r, gr);
        float s = 0.f, ss = 0.f;
        uint2 pw[3];
        if (ok) {
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              pw[kk] = kL2PinPair ? w4Ldcs8(dst + c) : *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw[kk]);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2);
              if constexpr (kL2PinPair) w4Stcs8(dst + c, pw[kk]);
              else                      *reinterpret_cast<uint2*>(dst + c) = pw[kk];
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = outPair + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alpha2; pv.y += y0.y * alpha2; pv.z += y1.x * alpha2; pv.w += y1.y * alpha2;
              *reinterpret_cast<float4*>(dst + c) = pv;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#pragma unroll
          for (int kk = 0; kk < 3; ++kk) pw[kk] = make_uint2(0u, 0u);
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 rv;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pw[kk]);
            float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
            rv = make_float4(r0.x, r0.y, r1.x, r1.y);
          } else {
            rv = ok ? *reinterpret_cast<const float4*>(outPair + gr * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
          }
          float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(myTile8 + kc * 4096 + w4Sw64b(r, ck)) = w4F4ToE4m3(
            ((rv.x - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((rv.y - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((rv.z - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((rv.w - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
      __syncthreads();
      {
        const int kGrp = warp >> 3, rTile = (warp >> 1) & 3, nt = warp & 1;
        const int aLoc = rTile * 1024 + w4Sw64b(lane & 15, (lane >> 4) << 4);
        const int bBaseBias = w4Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
        float bacc[4] = {};
#pragma unroll
        for (int s = 0; s < 6; ++s) {
          int k32 = kGrp * 6 + s, kc = k32 >> 1, ks = (k32 & 1) << 5;
          uint32_t af[4], bf[4];
          w4Ldsm4(af, myTile8 + kc * 4096 + (aLoc ^ ks));
          w4Ldsm4(bf, Wb8 + kc * 1024 + (bBaseBias ^ ks));
          w4Mma8f(bacc, af, nt ? bf[2] : bf[0], nt ? bf[3] : bf[1]);
        }
        int h = nt * 8 + tig * 2, lr0 = rTile * 16 + g;
        float* myPl = PlPart + (kGrp * 16 + h) * 64;
        myPl[lr0] = bacc[0]; myPl[64 + lr0] = bacc[1];
        myPl[lr0 + 8] = bacc[2]; myPl[64 + lr0 + 8] = bacc[3];
      }
      __syncthreads();
      if (warp < plHeads) {
        float scH = __ldg(hInv + warp) * (1.f / XN_SCALE);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          int r = it * 32 + lane;
          size_t gr;
          if (rowValidAndIdx(halfB * 64 + r, gr)) {
            float v = (PlPart[warp * 64 + r] + PlPart[(16 + warp) * 64 + r]) * scH;
            if (extraBias) v += __ldg(extraBias + gr);
            if (pl16) w4StcsU16(pl16 + (size_t)warp * rows + gr, __half_as_ushort(__float2half(v)));
            else      w4StcsF32(pl + (size_t)warp * rows + gr, v);
          }
        }
      }
    }
  }
#endif
}

// ============================================================================
// Wave 27 Pillar 27.4 Mode 2: 768-Thread 24-Warp/SM R=96 Pair Transition (WM=6, WN=4, MI=1, 100352 B <= 99 KB, <=80 regs, 0 spills!)
//   +50% active warps/SM over 512-thr, 7-slot (2,2,2,3) w4CpWait<1>() rolling pipeline + xa kc=0..1 preloaded!
// ============================================================================
template <class PT, bool FUSE_HEADS = false, bool HAS_GRID_OUT = false>
__global__ void __launch_bounds__(768, 1)
fusedPairTrans8_96_24w_384K(const float* __restrict__ inPair, float* __restrict__ outPair,
                            const float* __restrict__ sc, const float* __restrict__ of,
                            const F8* __restrict__ W1, const F8* __restrict__ W2,
                            size_t rows, int I, float alpha1, float alpha2,
                            const float* __restrict__ hSc = nullptr, const float* __restrict__ hOf = nullptr,
                            const half* __restrict__ Wh16 = nullptr, float* __restrict__ pl = nullptr,
                            const F8* __restrict__ g8Col = nullptr, const F8* __restrict__ Wo = nullptr,
                            float alphaGo = 1.f, int n = 0, int plHeads = 16) {
#if W4_SM89
  constexpr int C = 384, WARPS = 24, R = 96, NTH = 768;
  extern __shared__ __align__(16) unsigned char smem[];  // 100352 B <= 101376 B (99 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;  // WM=6 (16 rows/wm, MI=1), WN=4 (32 cols/wn per ch)

  auto rowValidAndIdx = [&](int rFull, size_t& gr) -> bool {
    if constexpr (!HAS_GRID_OUT) {
      gr = (size_t)blockIdx.x * R + (size_t)rFull;
      return gr < rows;
    } else {
      int iq = (int)blockIdx.x * 12 + (rFull >> 3), jq = (int)blockIdx.y * 8 + (rFull & 7);
      gr = (size_t)iq * (size_t)n + (size_t)jq;
      return (iq < n) && (jq < n);
    }
  };

  // Phase 0: GridCol Out + Pair RMW + LN (or Pair LN) -> Xs [0..36864) (6 kc x 6144 B)
  if constexpr (HAS_GRID_OUT) {
    {
      const int i0p = (int)blockIdx.x * 12, j0p = (int)blockIdx.y * 8;
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        int u = tid + it * NTH;  // 0..2303
        int d16 = (u & 1) << 4;
        int rem1 = u >> 1;
        int jj = rem1 & 7;
        int rem2 = rem1 >> 3;    // 0..143
        int h = (rem2 * 5462) >> 16;  // exact rem2 / 12 for 0..143
        int ii = rem2 - h * 12;
        int iq = i0p + ii, jq = j0p + jj;
        bool ok = (iq < n) && (jq < n);
        const F8* gSrc = g8Col + (((size_t)(ok ? jq : 0) * 12 + h) * (size_t)n + (ok ? iq : 0)) * 32 + d16;
        int rFull = (ii << 3) | jj;
        int kc = h >> 1, ck = ((h & 1) << 5) | d16;
        w4CpAsync16(smem + kc * 6144 + w4Sw64b(rFull, ck), gSrc, ok);
      }
      auto Wst24 = [&](int b) { return smem + 36864 + b * 24576; };
      const int ch0 = tid >> 9, in0 = tid & 511;
      const int u1 = tid + 768, ch1 = u1 >> 9, in1 = u1 & 511;
      const int dst0 = ch0 * 8192 + w4Sw64b(in0 >> 2, (in0 & 3) << 4);
      const int dst1 = ch1 * 8192 + w4Sw64b(in1 >> 2, (in1 & 3) << 4);
      auto issueWo3NoCommit = [&](int kc_, int b) {
        unsigned char* dst = Wst24(b);
        const unsigned char* base = reinterpret_cast<const unsigned char*>(Wo) + (size_t)kc_ * 8192;
        w4CpAsync16(dst + dst0, base + (size_t)ch0 * 49152 + in0 * 16, true);
        w4CpAsync16(dst + dst1, base + (size_t)ch1 * 49152 + in1 * 16, true);
      };
      issueWo3NoCommit(0, 0);
      w4CpCommit();

      const int aBase = w4Sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
      const int bBase = w4Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
      uint32_t accG[12][2] = {};
      int bufG = 0;
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        w4CpWait<0>();
        __syncthreads();
        if (kc + 1 < 6) { issueWo3NoCommit(kc + 1, bufG ^ 1); w4CpCommit(); }
        const unsigned char* As = smem + kc * 6144;
        const unsigned char* Bs3 = Wst24(bufG);
        uint32_t af0[4], af1[4];
        w4Ldsm4(af0, As + aBase);
        w4Ldsm4(af1, As + (aBase ^ 32));
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
          const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn * 2 + nj;
            uint32_t bf0[4], bf1[4];
            w4Ldsm4(bf0, Bs + bBase + gnj * 1024);
            w4Ldsm4(bf1, Bs + (bBase ^ 32) + gnj * 1024);
            w4Mma8h(accG[ch * 4 + 2 * nj],     af0, bf0[0], bf0[1]);
            w4Mma8h(accG[ch * 4 + 2 * nj + 1], af0, bf0[2], bf0[3]);
            w4Mma8h(accG[ch * 4 + 2 * nj],     af1, bf1[0], bf1[1]);
            w4Mma8h(accG[ch * 4 + 2 * nj + 1], af1, bf1[2], bf1[3]);
          }
        }
        bufG ^= 1;
      }
      __syncthreads();

      half* OsG = reinterpret_cast<half*>(smem + 36864);  // 48 rows x 384 half = 36864 B
#pragma unroll 1
      for (int halfB = 0; halfB < 2; ++halfB) {
        if (halfB == 1) __syncthreads();
        if ((wm >= 3) == (halfB == 1)) {
          int rBaseH = (wm - halfB * 3) * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              int col = ch * 128 + wn * 32 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g) * C + col)     = accG[ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g + 8) * C + col) = accG[ch * 4 + j][1];
            }
          }
        }
        __syncthreads();
        for (int r = warp; r < 48; r += WARPS) {
          int rFull = halfB * 48 + r;
          size_t gr;
          bool ok = rowValidAndIdx(rFull, gr);
          float v[12], s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = OsG + r * C;
            if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
              __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
                float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alphaGo, x0.y + y0.y * alphaGo);
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alphaGo, x1.y + y1.y * alphaGo);
                *reinterpret_cast<uint2*>(dst + c) = pw;
                float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
                v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
                s += r0.x + r0.y + r1.x + r1.y;
                ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
              }
            } else {
              float* dst = outPair + gr * C;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                float4 pv = *reinterpret_cast<const float4*>(dst + c);
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
                pv.x += y0.x * alphaGo; pv.y += y0.y * alphaGo; pv.z += y1.x * alphaGo; pv.w += y1.y * alphaGo;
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
            float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
            int kc = c >> 6, ck = c & 63;
            *reinterpret_cast<uint32_t*>(smem + kc * 6144 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
              ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
              ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
              ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
              ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
          }
        }
      }
    }
    __syncthreads();
  } else {
    const size_t row0p = (size_t)blockIdx.x * R;
    for (int r = warp; r < R; r += WARPS) {
      size_t gr = row0p + r;
      float v[12], s = 0.f, ss = 0.f;
      if (gr < rows) {
        const PT* xp = reinterpret_cast<const PT*>(inPair) + gr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
        *reinterpret_cast<uint32_t*>(smem + kc * 6144 + w4Sw64b(r, ck)) = w4F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
      }
    }
    __syncthreads();
  }

  // Main Transition Loop: 7-slot (2,2,2,3) rolling w4CpWait<1>() pipeline + xa kc=0..1 preloaded!
  uint32_t acc[12][2] = {};
  const int NTILES = I / 64;
  {
    const int aBase = w4Sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
    const int bBase = w4Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
    uint32_t xa[2][4];  // Preload kc=0 ONLY (8 regs -> <= 72 regs, 0 B spills!), full 7-slot rolling (2,2,2,3)!
    w4Ldsm4(xa[0], smem + aBase);
    w4Ldsm4(xa[1], smem + (aBase ^ 32));
    unsigned char* Gw = smem + 36864 + wm * 1024;  // [36864..43008): 6 KB
    auto Wst7 = [&](int s) { return smem + 43008 + s * 8192; };  // [43008..100352): 7 x 8 KB = 56 KB!
    auto add7 = [](int s, int d) { s += d; return (s >= 7) ? (s - 7) : s; };
    auto issuePair7 = [&](const F8* srcBase, int s0) {
      const unsigned char* src = reinterpret_cast<const unsigned char*>(srcBase);
      int s1 = add7(s0, 1);
      int pIn0 = tid & 511;
      w4CpAsync16(((tid >> 9) ? Wst7(s1) : Wst7(s0)) + w4Sw64b(pIn0 >> 2, (pIn0 & 3) << 4), src + tid * 16, true);
      if (tid < 256) {
        int pIn1 = tid + 256;
        w4CpAsync16(Wst7(s1) + w4Sw64b(pIn1 >> 2, (pIn1 & 3) << 4), src + (tid + 768) * 16, true);
      }
      w4CpCommit();
    };
    auto issueTriple7 = [&](const F8* srcBase, int s0) {
      const unsigned char* src = reinterpret_cast<const unsigned char*>(srcBase);
      int s1 = add7(s0, 1), s2 = add7(s0, 2);
      int pIn0 = tid & 511;
      w4CpAsync16(((tid >> 9) ? Wst7(s1) : Wst7(s0)) + w4Sw64b(pIn0 >> 2, (pIn0 & 3) << 4), src + tid * 16, true);
      int tU1 = tid + 768, tIn1 = tU1 & 511;
      w4CpAsync16((((tU1 >> 9) == 1) ? Wst7(s1) : Wst7(s2)) + w4Sw64b(tIn1 >> 2, (tIn1 & 3) << 4), src + tU1 * 16, true);
      w4CpCommit();
    };
    issuePair7(W1, 0);
    issuePair7(W1 + 2 * 8192, 2);
    int curS = 0;

#pragma unroll 1
    for (int it = 0; it < NTILES; ++it) {
      {
        uint32_t upG[2][2] = {}, upV[2][2] = {};
        auto runUpReg0 = [&](const unsigned char* Bs) {
          uint32_t bf[4];
          w4Ldsm4(bf, Bs + bBase + wn * 1024);
          w4Mma8h(upG[0], xa[0], bf[0], bf[1]);
          w4Mma8h(upG[1], xa[0], bf[2], bf[3]);
          w4Ldsm4(bf, Bs + (bBase ^ 32) + wn * 1024);
          w4Mma8h(upG[0], xa[1], bf[0], bf[1]);
          w4Mma8h(upG[1], xa[1], bf[2], bf[3]);
          w4Ldsm4(bf, Bs + bBase + (4 + wn) * 1024);
          w4Mma8h(upV[0], xa[0], bf[0], bf[1]);
          w4Mma8h(upV[1], xa[0], bf[2], bf[3]);
          w4Ldsm4(bf, Bs + (bBase ^ 32) + (4 + wn) * 1024);
          w4Mma8h(upV[0], xa[1], bf[0], bf[1]);
          w4Mma8h(upV[1], xa[1], bf[2], bf[3]);
        };
        auto runUpSmem = [&](int kc, const unsigned char* Bs) {
          const unsigned char* As = smem + kc * 6144;
          uint32_t af[4], bf[4];
          w4Ldsm4(af, As + aBase);
          w4Ldsm4(bf, Bs + bBase + wn * 1024);
          w4Mma8h(upG[0], af, bf[0], bf[1]);
          w4Mma8h(upG[1], af, bf[2], bf[3]);
          w4Ldsm4(bf, Bs + bBase + (4 + wn) * 1024);
          w4Mma8h(upV[0], af, bf[0], bf[1]);
          w4Mma8h(upV[1], af, bf[2], bf[3]);
          w4Ldsm4(af, As + (aBase ^ 32));
          w4Ldsm4(bf, Bs + (bBase ^ 32) + wn * 1024);
          w4Mma8h(upG[0], af, bf[0], bf[1]);
          w4Mma8h(upG[1], af, bf[2], bf[3]);
          w4Ldsm4(bf, Bs + (bBase ^ 32) + (4 + wn) * 1024);
          w4Mma8h(upV[0], af, bf[0], bf[1]);
          w4Mma8h(upV[1], af, bf[2], bf[3]);
        };

        w4CpWait<1>();
        __syncthreads();
        issuePair7(W1 + (size_t)(it * 6 + 4) * 8192, add7(curS, 4));
        runUpReg0(Wst7(curS));
        runUpSmem(1, Wst7(add7(curS, 1)));
        curS = add7(curS, 2);

        w4CpWait<1>();
        __syncthreads();
        issueTriple7(W2 + (size_t)(it * 3) * 8192, add7(curS, 4));
        runUpSmem(2, Wst7(curS));
        runUpSmem(3, Wst7(add7(curS, 1)));
        curS = add7(curS, 2);

        w4CpWait<1>();
        __syncthreads();
        if (it + 1 < NTILES) issuePair7(W1 + (size_t)((it + 1) * 6) * 8192, add7(curS, 5));
        runUpSmem(4, Wst7(curS));
        runUpSmem(5, Wst7(add7(curS, 1)));
        curS = add7(curS, 2);

#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float2 g0 = __half22float2(w4AsH2(upG[j][0])), v0 = __half22float2(w4AsH2(upV[j][0]));
          float2 g1 = __half22float2(w4AsH2(upG[j][1])), v1 = __half22float2(w4AsH2(upV[j][1]));
          float a0 = g0.x * alpha1, b0 = g0.y * alpha1, a1 = g1.x * alpha1, b1 = g1.y * alpha1;
          int col = wn * 16 + j * 8 + tig * 2;
          *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col))     = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha1), b0 * w4SigmH(b0) * (v0.y * alpha1));
          *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha1), b1 * w4SigmH(b1) * (v1.y * alpha1));
        }
      }
      if (it + 1 < NTILES) w4CpWait<1>();
      else                 w4CpWait<0>();
      __syncthreads();
      if (it + 1 < NTILES) issuePair7(W1 + (size_t)((it + 1) * 6 + 2) * 8192, add7(curS, 5));
      {
        const int gBaseL = w4Sw64b(lane & 15, (lane >> 4) << 4);
        uint32_t ga[4], bf[4];
        w4Ldsm4(ga, Gw + gBaseL);
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
          const unsigned char* Bs = Wst7((ch == 0) ? curS : add7(curS, ch));
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn * 2 + nj;
            w4Ldsm4(bf, Bs + bBase + gnj * 1024);
            w4Mma8h(acc[ch * 4 + 2 * nj],     ga, bf[0], bf[1]);
            w4Mma8h(acc[ch * 4 + 2 * nj + 1], ga, bf[2], bf[3]);
          }
        }
        w4Ldsm4(ga, Gw + (gBaseL ^ 32));
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
          const unsigned char* Bs = Wst7((ch == 0) ? curS : add7(curS, ch));
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn * 2 + nj;
            w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
            w4Mma8h(acc[ch * 4 + 2 * nj],     ga, bf[0], bf[1]);
            w4Mma8h(acc[ch * 4 + 2 * nj + 1], ga, bf[2], bf[3]);
          }
        }
      }
      curS = add7(curS, 3);
    }
  }
  __syncthreads();

  if constexpr (!FUSE_HEADS) {
    half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 32;  // 24 * 1024 = 24576 B <= 100352 B
    for (int ch = 0; ch < 3; ++ch) {
      const int cBase = ch * 128 + wn * 32;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * 32 + col)       = acc[ch * 4 + j][0];
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * 32 + col) = acc[ch * 4 + j][1];
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 2, c8 = (idx & 3) << 3;
        size_t gr;
        if (!rowValidAndIdx(wm * 16 + lr, gr)) continue;
        uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * 32 + c8);
        w4AddPair8<PT>(outPair, gr, cBase + c8, C, ah, alpha2);
      }
      __syncwarp();
    }
  } else {
    // Stage Wh16 [384, 16] half = 12288 B at smem + 65536 ([65536..77824) <= 100352 B)
    half* Wb = reinterpret_cast<half*>(smem + 65536);
    {
      int k = tid >> 1, c0 = (tid & 1) << 3;
      w4CpAsync16(Wb + k * 16 + (c0 ^ ((k & 4) << 1)), Wh16 + tid * 8, true);
    }
    w4CpCommit();
    half* Os = reinterpret_cast<half*>(smem);             // [0..36864): 48 rows x 384 half
    float* PlS = reinterpret_cast<float*>(smem + 36864);  // [36864..55296): 6 kGrps x 16 heads x 48 rows float
#pragma unroll 1
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >= 3) == (halfB == 1)) {
        half* myTile = Os + (wm - halfB * 3) * (16 * C);
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int col = ch * 128 + wn * 32 + j * 8 + tig * 2;
            int kc = col >> 5, ck = col & 31;
            *reinterpret_cast<uint32_t*>(myTile + kc * 512 + w4Sw32h(g, ck))     = acc[ch * 4 + j][0];
            *reinterpret_cast<uint32_t*>(myTile + kc * 512 + w4Sw32h(g + 8, ck)) = acc[ch * 4 + j][1];
          }
        }
      }
      __syncthreads();
      if (halfB == 0) { w4CpWait<0>(); __syncthreads(); }
      for (int r = warp; r < 48; r += WARPS) {
        size_t gr;
        bool ok = rowValidAndIdx(halfB * 48 + r, gr);
        half* myTile = Os + (r >> 4) * (16 * C);
        int lr = r & 15;
        float v[12], s = 0.f, ss = 0.f;
        if (ok) {
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 5, ck = c & 31;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck));
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2);
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = outPair + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 5, ck = c & 31;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck));
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alpha2; pv.y += y0.y * alpha2; pv.z += y1.x * alpha2; pv.w += y1.y * alpha2;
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
          float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
          uint2 h4;
          h4.x = w4PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
          h4.y = w4PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
          int kc = c >> 5, ck = c & 31;
          *reinterpret_cast<uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck)) = h4;
          asm volatile("" ::: "memory");
        }
      }
      __syncthreads();
      if (warp < 18) {
        const int kGrp = warp / 3, rTile = warp - kGrp * 3;  // 6 kGrps x 3 rTiles = 18 warps
        const half* myTile = Os + rTile * (16 * C);
        const int l4 = lane >> 4, aLoc = w4Sw32h(lane & 15, l4 << 3);
        const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), bCl = l4 << 3;
        float bacc[2][4] = {};
        const int kc0 = kGrp * 2;
#pragma unroll
        for (int dk = 0; dk < 2; ++dk) {
          int kc = kc0 + dk;
          uint32_t a0[4], bf0[4];
          int k0 = kc * 32 + kl;
          w4Ldsm4(a0, myTile + kc * 512 + aLoc);
          w4Ldsm4t(bf0, Wb + k0 * 16 + (bCl ^ ((k0 & 4) << 1)));
          w4Mma16816f(bacc[0], a0, bf0[0], bf0[1]); w4Mma16816f(bacc[1], a0, bf0[2], bf0[3]);
          int k1 = k0 + 16;
          w4Ldsm4(a0, myTile + kc * 512 + (aLoc ^ 16));
          w4Ldsm4t(bf0, Wb + k1 * 16 + (bCl ^ ((k1 & 4) << 1)));
          w4Mma16816f(bacc[0], a0, bf0[0], bf0[1]); w4Mma16816f(bacc[1], a0, bf0[2], bf0[3]);
        }
        int lr0 = rTile * 16 + g, lr1 = lr0 + 8;
        float* myPl = PlS + kGrp * (16 * 48);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int h = nt * 8 + tig * 2;
          myPl[h * 48 + lr0] = bacc[nt][0]; myPl[(h + 1) * 48 + lr0] = bacc[nt][1];
          myPl[h * 48 + lr1] = bacc[nt][2]; myPl[(h + 1) * 48 + lr1] = bacc[nt][3];
        }
      }
      __syncthreads();
      if (warp < plHeads) {
        int h = warp;
        for (int r = lane; r < 48; r += 32) {
          size_t gr;
          if (rowValidAndIdx(halfB * 48 + r, gr)) {
            pl[(size_t)h * rows + gr] = PlS[h * 48 + r] + PlS[(16 + h) * 48 + r]
                                      + PlS[(32 + h) * 48 + r] + PlS[(48 + h) * 48 + r]
                                      + PlS[(64 + h) * 48 + r] + PlS[(80 + h) * 48 + r];
          }
        }
      }
    }
  }
#endif
}

// ============================================================================
// Wave 26 Pillar 26.2b: 1x128 Cross-Block Fused GridOutCol + PairTransition + Heads + Next-Block Outgoing triIn!
//   Grid: dim3(np, (np + 127) / 128) -> iq = blockIdx.x, jq0 = blockIdx.y * 128 (142 concurrent CTAs share same jq0,
//   coalescing g8Col[jq, h, iq=0..141, 32] into 4.5 KB L2 streams while outPair, pl, aOut, bOut, t2Out are 128B coalesced!)
//   512 thr (16 warps/SM), 101,376 B (99 KB) SMEM, 4 strictly scoped register phases -> 0 B spills!
// ============================================================================
template <class PT, bool FUSE_HEADS = false, bool DO_NEXT_TRI = true, bool PL16 = false, bool T2OUT_U4 = false>
__global__ void __launch_bounds__(512, 1)
fusedPairTransTriIn8_1x128_384K(const F8* __restrict__ g8Col, const F8* __restrict__ Wo, float alphaGo,
                                float* __restrict__ outPair, const float* __restrict__ sc, const float* __restrict__ of,
                                const F8* __restrict__ W1, const F8* __restrict__ W2, int n, int np, size_t cs, int I,
                                float alpha1, float alpha2,
                                const float* __restrict__ hSc, const float* __restrict__ hOf,
                                void* __restrict__ plOut, int plHeads,
                                const float* __restrict__ nextMask, const float* __restrict__ nextTriSc,
                                const float* __restrict__ nextTriOf, const F8* __restrict__ WpNext, float alphaNext,
                                F8* __restrict__ aOut, F8* __restrict__ bOut, F8* __restrict__ t2Out,
                                const F8* __restrict__ Wh8 = nullptr, const float* __restrict__ hInv = nullptr,
                                const float* __restrict__ extraBias = nullptr) {
#if W4_SM89
  constexpr int C = 384, WARPS = 16, R = 128, NTH = 512;
  constexpr int OS_STRIDE = 392;
  constexpr bool kL2PinPair = std::is_same_v<PT, __nv_bfloat16>;
  extern __shared__ __align__(16) unsigned char smem[];  // 101376 B (99 KB)
  auto iqIdx = []() -> int {
    int r;
    asm volatile("mad.lo.s32 %0, %1, 16, %2;" : "=r"(r) : "r"((int)blockIdx.z), "r"((int)blockIdx.x));
    return r;
  };
  if (iqIdx() >= (DO_NEXT_TRI ? np : n)) return;

  // Padding rows (iq >= n): zero aOut and bOut with 128B full cache-line stores and exit immediately!
  if constexpr (DO_NEXT_TRI) {
    if (iqIdx() >= n) {
      const int tid = (int)threadIdx.x;
      const int iq = iqIdx(), jq0 = (int)blockIdx.y * 128;
      int seg = tid & 7;      // 0..7 -> 8 * 16B = 128B full cache line!
      int cStart = tid >> 3;  // 0..63 -> 64 channels/iter x 6 = 384 channels!
      int jq = jq0 + (seg << 4);
      if (jq < np) {
        uint4 z = make_uint4(0, 0, 0, 0);
        size_t iOff = (size_t)iq * np + jq;
#pragma unroll
        for (int it = 0; it < 6; ++it) {
          size_t off = (size_t)(it * 64 + cStart) * cs + iOff;
          w4Stcs16(aOut + off, z);
          w4Stcs16(bOut + off, z);
        }
      }
      return;
    }
  }

  // ---- Scope 1: Phase 0a (g8Col 1x128) + 0b (Wo GEMM) + 0c (2-half OsG -> pair RMW + LN -> Xs) ----
  {
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int iq  = iqIdx();
    const int jq0 = (int)blockIdx.y * 128;
    const int wOff0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
    const int bn0 = (lane & 7) + ((lane >> 4) << 3);
    const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
    auto issueG8Col = [&](int it) {
      int u = tid + it * NTH;  // 0..3071
      int d16 = (u & 1) << 4;
      int rFull = (u >> 1) & 127;
      int h = u >> 8;          // 0..11
      int jq = jq0 + rFull;
      bool ok = (jq < n);
      const F8* gSrc = g8Col + (((size_t)(ok ? jq : 0) * 12 + h) * (size_t)n + (size_t)iq) * 32 + d16;
      int kc = h >> 1, ck = ((h & 1) << 5) | d16;
      w4CpAsync16First(smem + kc * 8192 + w4Sw64b(rFull, ck), gSrc, ok, w4PolicyEvictFirst());
    };
    const int wm = warp >> 2, wn = warp & 3;  // WM=4 (32 rows/wm via MI=2), WN=4 (32 cols/wn per ch)
    const int aBase = w4Sw64b((wm * 2) * 16 + (lane & 15), (lane >> 4) << 4);
    auto Wst24 = [&](int b) { return smem + 49152 + b * 24576; };
    auto issueWo3NoCommit = [&](int kc_, int b) {
      unsigned char* dst = Wst24(b);
      const unsigned char* base = reinterpret_cast<const unsigned char*>(Wo) + (size_t)kc_ * 8192 + tid * 16;
      w4CpAsync16KeepLast(dst + wOff0,         base,             true);
      w4CpAsync16KeepLast(dst + 8192 + wOff0,  base + 6 * 8192,  true);
      w4CpAsync16KeepLast(dst + 16384 + wOff0, base + 12 * 8192, true);
    };
    issueG8Col(0);
    issueWo3NoCommit(0, 0);
    w4CpCommit();
#pragma unroll
    for (int it = 1; it < 6; ++it) issueG8Col(it);
    issueWo3NoCommit(1, 1);
    w4CpCommit();

    uint32_t accG[2][12][2] = {};
    int bufG = 0;
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      if (kc == 0) w4CpWait<1>();
      else         w4CpWait<0>();
      __syncthreads();
      if (kc >= 1 && kc + 1 < 6) { issueWo3NoCommit(kc + 1, bufG ^ 1); w4CpCommit(); }
      if (kc == 2 || kc == 3) {
        int rP = (kc == 2 ? 0 : 64) + (tid >> 3);
        int ln = tid & 7;
        if (ln < 6 && jq0 + rP < n) {
          const char* pBase = reinterpret_cast<const char*>(outPair) + (((size_t)iq * (size_t)n + (size_t)(jq0 + rP)) * C) * sizeof(PT);
          w4PrefetchL2(pBase + ln * 128);
          if constexpr (sizeof(PT) == 4) w4PrefetchL2(pBase + ln * 128 + 768);
        }
      }
      const unsigned char* As = smem + kc * 8192;
      const unsigned char* Bs3 = Wst24(bufG);
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + aBase + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w4Mma8h(accG[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w4Mma8h(accG[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + (aBase ^ 32) + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w4Mma8h(accG[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w4Mma8h(accG[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
      bufG ^= 1;
    }
    __syncthreads();

    half* OsG = reinterpret_cast<half*>(smem + 49152);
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
              *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g) * OS_STRIDE + col)     = accG[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g + 8) * OS_STRIDE + col) = accG[mi][ch * 4 + j][1];
            }
          }
        }
      }
      __syncthreads();
#pragma unroll 1
      for (int step = 0; step < 2; ++step) {
        const int rA = warp + step * 32, rB = rA + 16;
        const int rFullA = halfB * 64 + rA, rFullB = halfB * 64 + rB;
        const int jqA = jq0 + rFullA, jqB = jq0 + rFullB;
        const bool okA = (jqA < n), okB = (jqB < n);
        const size_t grA = (size_t)iq * (size_t)n + (size_t)jqA;
        const size_t grB = (size_t)iq * (size_t)n + (size_t)jqB;
        if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
          __nv_bfloat16* dstA = reinterpret_cast<__nv_bfloat16*>(outPair) + grA * C;
          __nv_bfloat16* dstB = reinterpret_cast<__nv_bfloat16*>(outPair) + grB * C;
          uint2 pwA0 = okA ? *reinterpret_cast<const uint2*>(dstA + lane * 4)        : make_uint2(0u, 0u);
          uint2 pwA1 = okA ? *reinterpret_cast<const uint2*>(dstA + (lane + 32) * 4) : make_uint2(0u, 0u);
          uint2 pwA2 = okA ? *reinterpret_cast<const uint2*>(dstA + (lane + 64) * 4) : make_uint2(0u, 0u);
          uint2 pwB0 = okB ? *reinterpret_cast<const uint2*>(dstB + lane * 4)        : make_uint2(0u, 0u);
          uint2 pwB1 = okB ? *reinterpret_cast<const uint2*>(dstB + (lane + 32) * 4) : make_uint2(0u, 0u);
          uint2 pwB2 = okB ? *reinterpret_cast<const uint2*>(dstB + (lane + 64) * 4) : make_uint2(0u, 0u);
          auto finRowBf = [&](int r, int rFull, bool ok, __nv_bfloat16* dst, uint2 pw0, uint2 pw1, uint2 pw2) {
            float s = 0.f, ss = 0.f;
            if (ok) {
              const half* dp = OsG + r * OS_STRIDE;
              auto upd = [&](int kk, uint2 pw) -> uint2 {
                int c = (lane + 32 * kk) * 4;
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                float2 x0 = w4UnpackBf2(pw.x), x1 = w4UnpackBf2(pw.y);
                float2 y0 = w4UnpackH2(dw.x),  y1 = w4UnpackH2(dw.y);
                uint2 nw = make_uint2(w4PackBf2(x0.x + y0.x * alphaGo, x0.y + y0.y * alphaGo),
                                      w4PackBf2(x1.x + y1.x * alphaGo, x1.y + y1.y * alphaGo));
                if constexpr (kL2PinPair) w4StKeepU2(dst + c, nw, 0ull);
                else                      *reinterpret_cast<uint2*>(dst + c) = nw;
                float2 r0 = w4UnpackBf2(nw.x), r1 = w4UnpackBf2(nw.y);
                s += r0.x + r0.y + r1.x + r1.y;
                ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
                return nw;
              };
              pw0 = upd(0, pw0); pw1 = upd(1, pw1); pw2 = upd(2, pw2);
            }
            for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
            float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
            auto emitLn = [&](int kk, uint2 pw) {
              int c = (lane + 32 * kk) * 4;
              float2 r0 = w4UnpackBf2(pw.x), r1 = w4UnpackBf2(pw.y);
              float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
              float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
              int kc = c >> 6, ck = c & 63;
              *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
                ((r0.x - mean) * inv * s4.x + o4.x) * XN_SCALE,
                ((r0.y - mean) * inv * s4.y + o4.y) * XN_SCALE,
                ((r1.x - mean) * inv * s4.z + o4.z) * XN_SCALE,
                ((r1.y - mean) * inv * s4.w + o4.w) * XN_SCALE);
            };
            emitLn(0, pw0); emitLn(1, pw1); emitLn(2, pw2);
          };
          finRowBf(rA, rFullA, okA, dstA, pwA0, pwA1, pwA2);
          asm volatile("" ::: "memory");
          finRowBf(rB, rFullB, okB, dstB, pwB0, pwB1, pwB2);
        } else {
          float4 pvA[3], pvB[3];
          float* dstA = outPair + grA * C;
          float* dstB = outPair + grB * C;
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
              const half* dp = OsG + r * OS_STRIDE;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
                pv[kk].x += y0.x * alphaGo; pv[kk].y += y0.y * alphaGo; pv[kk].z += y1.x * alphaGo; pv[kk].w += y1.y * alphaGo;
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
              float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
              float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
              int kc = c >> 6, ck = c & 63;
              *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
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

  // ---- Scope 2 + Scope 3: Pair Transition + 4-Quarter Epilogue (pair RMW + Heads + Xs_next) ----
  {
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int NTILES = I / 64;
    const int wm = warp >> 2, wn = warp & 3;
    uint32_t acc[2][12][2] = {};
    {
      const int wOff0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
      const int aBase = w4Sw64b((wm * 2) * 16 + (lane & 15), (lane >> 4) << 4);
      const int gBase = w4Sw64b(lane & 15, (lane >> 4) << 4);
      const int bn0 = (lane & 7) + ((lane >> 4) << 3);
      const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
      auto GwOf = [&](int mi) { return smem + 49152 + (wm * 2 + mi) * 1024; };
      uint32_t xa[2][2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        w4Ldsm4(xa[mi][0], smem + aBase + mi * 1024);
        w4Ldsm4(xa[mi][1], smem + (aBase ^ 32) + mi * 1024);
      }
      __syncthreads();
      auto Wst6 = [&](int s)  { return (s < 5) ? (smem + 57344 + s * 8192) : smem; };
      auto issueTriple = [&](const F8* srcBase, int buf) {
        const unsigned char* src = reinterpret_cast<const unsigned char*>(srcBase) + tid * 16;
        const int sBase = buf * 3;
        w4CpAsync16KeepLast(Wst6(sBase)     + wOff0, src,         true);
        w4CpAsync16KeepLast(Wst6(sBase + 1) + wOff0, src + 8192,  true);
        w4CpAsync16KeepLast(Wst6(sBase + 2) + wOff0, src + 16384, true);
        w4CpCommit();
      };
      issueTriple(W1, 0);
      int buf = 0;
#pragma unroll 1
      for (int it = 0; it < NTILES; ++it) {
        {
          uint32_t upG[2][2][2] = {}, upV[2][2][2] = {};
          auto runUpReg = [&](auto kcTag, const unsigned char* Bs) {
            constexpr int K = decltype(kcTag)::value;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase + wn * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upG[mi][0], xa[mi][2 * K], bf[0], bf[1]);
              w4Mma8h(upG[mi][1], xa[mi][2 * K], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + (bBase ^ 32) + wn * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upG[mi][0], xa[mi][2 * K + 1], bf[0], bf[1]);
              w4Mma8h(upG[mi][1], xa[mi][2 * K + 1], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + bBase + (4 + wn) * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upV[mi][0], xa[mi][2 * K], bf[0], bf[1]);
              w4Mma8h(upV[mi][1], xa[mi][2 * K], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + (bBase ^ 32) + (4 + wn) * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upV[mi][0], xa[mi][2 * K + 1], bf[0], bf[1]);
              w4Mma8h(upV[mi][1], xa[mi][2 * K + 1], bf[2], bf[3]);
            }
          };
          auto runUpSmem = [&](int kc, const unsigned char* Bs) {
            const unsigned char* As = smem + kc * 8192;
            uint32_t af[2][4], bf[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + aBase + mi * 1024);
            w4Ldsm4(bf, Bs + bBase + wn * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upG[mi][0], af[mi], bf[0], bf[1]);
              w4Mma8h(upG[mi][1], af[mi], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + bBase + (4 + wn) * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upV[mi][0], af[mi], bf[0], bf[1]);
              w4Mma8h(upV[mi][1], af[mi], bf[2], bf[3]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + (aBase ^ 32) + mi * 1024);
            w4Ldsm4(bf, Bs + (bBase ^ 32) + wn * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upG[mi][0], af[mi], bf[0], bf[1]);
              w4Mma8h(upG[mi][1], af[mi], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + (bBase ^ 32) + (4 + wn) * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upV[mi][0], af[mi], bf[0], bf[1]);
              w4Mma8h(upV[mi][1], af[mi], bf[2], bf[3]);
            }
          };
          w4CpWait<0>();
          __syncthreads();
          issueTriple(W1 + (size_t)(it * 6 + 3) * 8192, buf ^ 1);
          const int sb0 = buf * 3;
          runUpReg(std::integral_constant<int, 0>{}, Wst6(sb0));
          runUpSmem(1, Wst6(sb0 + 1));
          runUpSmem(2, Wst6(sb0 + 2));
          buf ^= 1;

          w4CpWait<0>();
          __syncthreads();
          issueTriple(W2 + (size_t)(it * 3) * 8192, buf ^ 1);
          const int sb1 = buf * 3;
          runUpSmem(3, Wst6(sb1));
          runUpSmem(4, Wst6(sb1 + 1));
          runUpSmem(5, Wst6(sb1 + 2));
          buf ^= 1;

          const float halfAlpha1 = 0.5f * alpha1;
          const float alpha1Sq   = alpha1 * alpha1;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            unsigned char* Gw = GwOf(mi);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              float2 g0 = __half22float2(w4AsH2(upG[mi][j][0])), v0 = __half22float2(w4AsH2(upV[mi][j][0]));
              float2 g1 = __half22float2(w4AsH2(upG[mi][j][1])), v1 = __half22float2(w4AsH2(upV[mi][j][1]));
              int col = wn * 16 + j * 8 + tig * 2;
              if (n > 256) {
                float t0x, t0y, t1x, t1y;
                asm("tanh.approx.f32 %0, %1;" : "=f"(t0x) : "f"(g0.x * halfAlpha1));
                asm("tanh.approx.f32 %0, %1;" : "=f"(t0y) : "f"(g0.y * halfAlpha1));
                asm("tanh.approx.f32 %0, %1;" : "=f"(t1x) : "f"(g1.x * halfAlpha1));
                asm("tanh.approx.f32 %0, %1;" : "=f"(t1y) : "f"(g1.y * halfAlpha1));
                *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col)) = w4F2ToE4m3(
                  (g0.x * v0.x) * (alpha1Sq * fmaf(0.5f, t0x, 0.5f)),
                  (g0.y * v0.y) * (alpha1Sq * fmaf(0.5f, t0y, 0.5f)));
                *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(
                  (g1.x * v1.x) * (alpha1Sq * fmaf(0.5f, t1x, 0.5f)),
                  (g1.y * v1.y) * (alpha1Sq * fmaf(0.5f, t1y, 0.5f)));
              } else {
                float a0 = g0.x * alpha1, b0 = g0.y * alpha1, a1 = g1.x * alpha1, b1 = g1.y * alpha1;
                *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col))     = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha1), b0 * w4SigmH(b0) * (v0.y * alpha1));
                *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha1), b1 * w4SigmH(b1) * (v1.y * alpha1));
              }
            }
          }
        }
        w4CpWait<0>();
        __syncthreads();
        if (it + 1 < NTILES) {
          issueTriple(W1 + (size_t)((it + 1) * 6) * 8192, buf ^ 1);
        } else if constexpr (FUSE_HEADS && !(!DO_NEXT_TRI && std::is_same_v<PT, __nv_bfloat16>)) {
          // Prefetch Wb8 (6144 B) into smem[37376..43520) (inside dead Xs [8192..49152)) overlapped with final W2 MMAs!
          const F8* Wh8L = w4ReloadPtr(Wh8);
          if (tid < 384) {
            int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
            w4CpAsync16KeepLast(smem + 37376 + blk * 1024 + w4Sw64b(ln, lk), Wh8L + tid * 16, true);
          }
          w4CpCommit();
        }
        if constexpr (!kL2PinPair) {
          if (it >= NTILES - 2) {
            int rP = (it == NTILES - 2 ? 0 : 64) + (tid >> 3);
            int ln = tid & 7;
            int jqP = (int)blockIdx.y * 128 + rP;
            if (ln < 6 && jqP < n) {
              const char* pBase = reinterpret_cast<const char*>(outPair) + (((size_t)iqIdx() * (size_t)n + (size_t)jqP) * C) * sizeof(PT);
              w4PrefetchL2(pBase + ln * 128);
              if constexpr (sizeof(PT) == 4) w4PrefetchL2(pBase + ln * 128 + 768);
            }
          }
        }
        {
          uint32_t ga[2][4];
          const int sb2 = buf * 3;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(ga[mi], GwOf(mi) + gBase);
#pragma unroll
          for (int ch = 0; ch < 2; ++ch) {
            const unsigned char* Bs = Wst6(sb2 + ch);
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
              int gnj = wn * 2 + nj;
              uint32_t bf[4];
              w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
              for (int mi = 0; mi < 2; ++mi) {
                w4Mma8h(acc[mi][ch * 4 + 2 * nj],     ga[mi], bf[0], bf[1]);
                w4Mma8h(acc[mi][ch * 4 + 2 * nj + 1], ga[mi], bf[2], bf[3]);
              }
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(ga[mi], GwOf(mi) + (gBase ^ 32));
#pragma unroll
          for (int ch = 0; ch < 2; ++ch) {
            const unsigned char* Bs = Wst6(sb2 + ch);
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
              int gnj = wn * 2 + nj;
              uint32_t bf[4];
              w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
              for (int mi = 0; mi < 2; ++mi) {
                w4Mma8h(acc[mi][ch * 4 + 2 * nj],     ga[mi], bf[0], bf[1]);
                w4Mma8h(acc[mi][ch * 4 + 2 * nj + 1], ga[mi], bf[2], bf[3]);
              }
            }
          }
        }
        {
          uint32_t ga[2][4];
          const unsigned char* Bs = Wst6(buf * 3 + 2);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(ga[mi], GwOf(mi) + gBase);
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc[mi][8 + 2 * nj],     ga[mi], bf[0], bf[1]);
              w4Mma8h(acc[mi][8 + 2 * nj + 1], ga[mi], bf[2], bf[3]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(ga[mi], GwOf(mi) + (gBase ^ 32));
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc[mi][8 + 2 * nj],     ga[mi], bf[0], bf[1]);
              w4Mma8h(acc[mi][8 + 2 * nj + 1], ga[mi], bf[2], bf[3]);
            }
          }
        }
        buf ^= 1;
      }
      if constexpr (FUSE_HEADS && !(!DO_NEXT_TRI && std::is_same_v<PT, __nv_bfloat16>)) w4CpWait<0>();
    }
    __syncthreads();

    // Scope 3: 4-quarter epilogue (32 rows/quarter)
    if constexpr (!DO_NEXT_TRI && std::is_same_v<PT, __nv_bfloat16> && FUSE_HEADS) {
      // Wave 47 Pillar 3A: Stage all 4 quarters of Os into disjoint SMEM BEFORE Scope 3 so acc[2][12][2] (48 regs) dies!
      // Os(0): [0..24576), Os(1): [27648..52224), Os(2): [52224..76800), Os(3): [76800..101376) (stride 384 halfs = 768 B).
      // After qB=0 reads Os(0), [0..26624) holds myTile8 [0..12288), Wb8 [12288..18432), PlPart [18432..26624) - 100% disjoint!
      {
        half* dstQ = reinterpret_cast<half*>(smem + (wm == 0 ? 0 : (27648 + (wm - 1) * 24576)));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rBaseH = mi * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              int col = ch * 128 + wn * 32 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(dstQ + (rBaseH + g) * 384 + col)     = acc[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(dstQ + (rBaseH + g + 8) * 384 + col) = acc[mi][ch * 4 + j][1];
            }
          }
        }
      }
      __syncthreads();
      auto myTile8Ptr = [&]() -> unsigned char* { return smem; };
      auto Wb8Ptr     = [&]() -> unsigned char* { return smem + 12288; };
      auto PlPartPtr  = [&]() -> float*         { return reinterpret_cast<float*>(smem + 18432); };
      auto emitPlQuarter = [&](int qDone) {
        if (warp < plHeads) {
          float scH = __ldg(hInv + warp) * (1.f / XN_SCALE);
          float v = ((PlPartPtr()[warp * 32 + lane] + PlPartPtr()[(16 + warp) * 32 + lane]) +
                     (PlPartPtr()[(32 + warp) * 32 + lane] + PlPartPtr()[(48 + warp) * 32 + lane])) * scH;
          int jqE = (int)blockIdx.y * 128 + qDone * 32 + lane;
          if (jqE < n) {
            const int iqE = iqIdx();
            if (extraBias) v += __ldg(extraBias + (size_t)iqE * (size_t)n + (size_t)jqE);
            size_t pOff = (size_t)warp * ((size_t)n * (size_t)n) + (size_t)iqE * (size_t)n + (size_t)jqE;
            if constexpr (PL16) w4StcsU16(static_cast<half*>(plOut)  + pOff, __half_as_ushort(__float2half(v)));
            else                w4StcsF32(static_cast<float*>(plOut) + pOff, v);
          }
        }
      };
      auto runWb8Mma = [&]() {
        const int kGrp = warp >> 2, rTile = (warp >> 1) & 1, nt = warp & 1;
        const int aLoc = rTile * 1024 + w4Sw64b(lane & 15, (lane >> 4) << 4);
        const int bBaseBias = w4Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
        uint32_t bh[2] = {};
#pragma unroll
        for (int s = 0; s < 3; ++s) {
          int k32 = kGrp * 3 + s, kc = k32 >> 1, ks = (k32 & 1) << 5;
          uint32_t af[4], bf[4];
          w4Ldsm4(af, myTile8Ptr() + kc * 2048 + (aLoc ^ ks));
          w4Ldsm4(bf, Wb8Ptr() + kc * 1024 + (bBaseBias ^ ks));
          w4Mma8h(bh, af, nt ? bf[2] : bf[0], nt ? bf[3] : bf[1]);
        }
        float2 b01 = __half22float2(w4AsH2(bh[0])), b23 = __half22float2(w4AsH2(bh[1]));
        int h = nt * 8 + tig * 2, lr0 = rTile * 16 + g;
        float* myPl = PlPartPtr() + (kGrp * 16 + h) * 32;
        myPl[lr0] = b01.x; myPl[32 + lr0] = b01.y;
        myPl[lr0 + 8] = b23.x; myPl[32 + lr0 + 8] = b23.y;
      };
      // qB = 0: read Os(0) [0..24576), RMW outPair, keep pwA/pwB in regs, sync, then load Wb8 + write myTile8(0)
      {
        const int iq = iqIdx();
        const int jq0 = (int)blockIdx.y * 128;
        const half* os0 = reinterpret_cast<const half*>(smem);
        uint2 pwA[3], pwB[3];
        float meanA, invA, meanB, invB;
        auto doRow0 = [&](int r, uint2 (&pwOut)[3], float& meanOut, float& invOut) {
          const int jq = jq0 + r;
          const bool ok = (jq < n);
          __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + ((size_t)iq * (size_t)n + (size_t)jq) * C;
          float s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = os0 + r * 384;
            uint2 pwL0 = w4Ldcs8(dst + lane * 4);
            uint2 pwL1 = w4Ldcs8(dst + (lane + 32) * 4);
            uint2 pwL2 = w4Ldcs8(dst + (lane + 64) * 4);
            uint2 dwL0 = *reinterpret_cast<const uint2*>(dp + lane * 4);
            uint2 dwL1 = *reinterpret_cast<const uint2*>(dp + (lane + 32) * 4);
            uint2 dwL2 = *reinterpret_cast<const uint2*>(dp + (lane + 64) * 4);
            auto fin0 = [&](int kk, uint2 pw, uint2 dw) -> uint2 {
              int c = (lane + 32 * kk) * 4;
              float2 x0 = w4UnpackBf2(pw.x), x1 = w4UnpackBf2(pw.y);
              float2 y0 = w4UnpackH2(dw.x),  y1 = w4UnpackH2(dw.y);
              uint2 nw = make_uint2(w4PackBf2(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2),
                                    w4PackBf2(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2));
              w4Stcs8(dst + c, nw);
              float2 f0 = w4UnpackBf2(nw.x), f1 = w4UnpackBf2(nw.y);
              s += f0.x + f0.y + f1.x + f1.y;
              ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
              return nw;
            };
            pwOut[0] = fin0(0, pwL0, dwL0);
            pwOut[1] = fin0(1, pwL1, dwL1);
            pwOut[2] = fin0(2, pwL2, dwL2);
          } else {
            pwOut[0] = pwOut[1] = pwOut[2] = make_uint2(0u, 0u);
          }
          for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
          meanOut = s / C;
          invOut = rsqrtf(fmaxf(ss / C - meanOut * meanOut, 0.f) + 1e-5f);
        };
        doRow0(warp,      pwA, meanA, invA);
        doRow0(warp + 16, pwB, meanB, invB);
        __syncthreads();
        if (tid < 384) {
          int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
          w4CpAsync16KeepLast(Wb8Ptr() + blk * 1024 + w4Sw64b(ln, lk), Wh8 + tid * 16, true);
        }
        w4CpCommit();
        auto emitRow0 = [&](int r, const uint2 (&pwIn)[3], float mean, float inv) {
#pragma unroll
          for (int kk = 0; kk < 3; ++kk) {
            int c = (lane + 32 * kk) * 4;
            int kc = c >> 6, ck = c & 63;
            float2 f0 = w4UnpackBf2(pwIn[kk].x), f1 = w4UnpackBf2(pwIn[kk].y);
            float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
            *reinterpret_cast<uint32_t*>(myTile8Ptr() + kc * 2048 + w4Sw64b(r, ck)) = w4F4ToE4m3(
              ((f0.x - mean) * inv * s4.x + o4.x) * XN_SCALE, ((f0.y - mean) * inv * s4.y + o4.y) * XN_SCALE,
              ((f1.x - mean) * inv * s4.z + o4.z) * XN_SCALE, ((f1.y - mean) * inv * s4.w + o4.w) * XN_SCALE);
          }
        };
        emitRow0(warp,      pwA, meanA, invA);
        emitRow0(warp + 16, pwB, meanB, invB);
        w4CpWait<0>();
        __syncthreads();
        runWb8Mma();
        __syncthreads();
      }
#pragma unroll 1
      for (int qB = 1; qB < 4; ++qB) {
        emitPlQuarter(qB - 1);
        const half* osQ = reinterpret_cast<const half*>(smem + 27648 + (qB - 1) * 24576);
#pragma unroll 1
        for (int rr = 0; rr < 2; ++rr) {
          const int iq = iqIdx();
          const int jq0 = (int)blockIdx.y * 128;
          const int r = warp + rr * 16;
          const int jq = jq0 + qB * 32 + r;
          const bool ok = (jq < n);
          __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + ((size_t)iq * (size_t)n + (size_t)jq) * C;
          uint2 pw0 = make_uint2(0u, 0u), pw1 = make_uint2(0u, 0u), pw2 = make_uint2(0u, 0u);
          float s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = osQ + r * 384;
            uint2 pwL0 = w4Ldcs8(dst + lane * 4);
            uint2 pwL1 = w4Ldcs8(dst + (lane + 32) * 4);
            uint2 pwL2 = w4Ldcs8(dst + (lane + 64) * 4);
            uint2 dwL0 = *reinterpret_cast<const uint2*>(dp + lane * 4);
            uint2 dwL1 = *reinterpret_cast<const uint2*>(dp + (lane + 32) * 4);
            uint2 dwL2 = *reinterpret_cast<const uint2*>(dp + (lane + 64) * 4);
            auto upd = [&](int kk, uint2 pw, uint2 dw) -> uint2 {
              int c = (lane + 32 * kk) * 4;
              float2 x0 = w4UnpackBf2(pw.x), x1 = w4UnpackBf2(pw.y);
              float2 y0 = w4UnpackH2(dw.x),  y1 = w4UnpackH2(dw.y);
              uint2 nw = make_uint2(w4PackBf2(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2),
                                    w4PackBf2(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2));
              w4Stcs8(dst + c, nw);
              float2 f0 = w4UnpackBf2(nw.x), f1 = w4UnpackBf2(nw.y);
              s += f0.x + f0.y + f1.x + f1.y;
              ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
              return nw;
            };
            pw0 = upd(0, pwL0, dwL0); pw1 = upd(1, pwL1, dwL1); pw2 = upd(2, pwL2, dwL2);
          }
          for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
          float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
          auto emitH = [&](int kk, uint2 pw) {
            int c = (lane + 32 * kk) * 4;
            int kc = c >> 6, ck = c & 63;
            float2 f0 = w4UnpackBf2(pw.x), f1 = w4UnpackBf2(pw.y);
            float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
            *reinterpret_cast<uint32_t*>(myTile8Ptr() + kc * 2048 + w4Sw64b(r, ck)) = w4F4ToE4m3(
              ((f0.x - mean) * inv * s4.x + o4.x) * XN_SCALE, ((f0.y - mean) * inv * s4.y + o4.y) * XN_SCALE,
              ((f1.x - mean) * inv * s4.z + o4.z) * XN_SCALE, ((f1.y - mean) * inv * s4.w + o4.w) * XN_SCALE);
          };
          emitH(0, pw0); emitH(1, pw1); emitH(2, pw2);
        }
        __syncthreads();
        runWb8Mma();
        __syncthreads();
      }
      emitPlQuarter(3);
    } else {
    // Wave 33 Pillar 2: Disjoint Os [0..25088), myTile8 [25088..37376), Wb8 [37376..43520), PlPart [43520..51712), XsNext [52224..101376)
    // Pipelined 9-barrier epilogue (18 -> 9 barriers): overlaps Os(qB+1) store with Wb8 MMA(qB) and PlPart(qB-1) reduce with pair RMW(qB)!
    const float* hScL       = w4ReloadPtr(hSc);
    const float* hOfL       = w4ReloadPtr(hOf);
    void*        plOutL     = w4ReloadPtr(plOut);
    int          plHeadsL   = w4ReloadI32(plHeads);
    const float* nextTriScL = w4ReloadPtr(nextTriSc);
    const float* nextTriOfL = w4ReloadPtr(nextTriOf);
    const float* hInvL      = w4ReloadPtr(hInv);
    const float* extraBiasL = w4ReloadPtr(extraBias);
    const float  alpha2L    = w4ReloadF32(alpha2);
    auto OsPtr      = [&]() -> half*          { return reinterpret_cast<half*>(smem); };
    auto myTile8Ptr = [&]() -> unsigned char* { return smem + 25088; };
    auto Wb8Ptr     = [&]() -> unsigned char* { return smem + 37376; };
    auto PlPartPtr  = [&]() -> float*         { return reinterpret_cast<float*>(smem + 43520); };
    auto XsNextPtr  = [&]() -> unsigned char* { return smem + 52224; };
    auto storeOsQuarter = [&](int qTarget) {
      if (wm == qTarget) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rBaseH = mi * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              int col = ch * 128 + wn * 32 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(OsPtr() + (rBaseH + g) * OS_STRIDE + col)     = acc[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(OsPtr() + (rBaseH + g + 8) * OS_STRIDE + col) = acc[mi][ch * 4 + j][1];
            }
          }
        }
      }
    };
    auto emitPlQuarter = [&](int qDone) {
      if (warp < plHeadsL) {
        float scH = __ldg(hInvL + warp) * (1.f / XN_SCALE);
        float v = ((PlPartPtr()[warp * 32 + lane] + PlPartPtr()[(16 + warp) * 32 + lane]) +
                   (PlPartPtr()[(32 + warp) * 32 + lane] + PlPartPtr()[(48 + warp) * 32 + lane])) * scH;
        int jqE = (int)blockIdx.y * 128 + qDone * 32 + lane;
        if (jqE < n) {
          const int iqE = iqIdx();
          if (extraBiasL) v += __ldg(extraBiasL + (size_t)iqE * (size_t)n + (size_t)jqE);
          size_t pOff = (size_t)warp * ((size_t)n * (size_t)n) + (size_t)iqE * (size_t)n + (size_t)jqE;
          if constexpr (PL16) w4StcsU16(static_cast<half*>(plOutL)  + pOff, __half_as_ushort(__float2half(v)));
          else                w4StcsF32(static_cast<float*>(plOutL) + pOff, v);
        }
      }
    };
    storeOsQuarter(0);
    __syncthreads();
#pragma unroll 1
    for (int qB = 0; qB < 4; ++qB) {
      if constexpr (FUSE_HEADS) {
        if (qB > 0) emitPlQuarter(qB - 1);
      }
      if constexpr (std::is_same_v<PT, __nv_bfloat16> && !FUSE_HEADS) {
        const int iq = iqIdx();
        const int jq0 = (int)blockIdx.y * 128;
        const int r0 = warp, r1 = warp + 16;
        const int rFull0 = qB * 32 + r0, rFull1 = qB * 32 + r1;
        const int jqA = jq0 + rFull0, jqB = jq0 + rFull1;
        const bool okA = (jqA < n), okB = (jqB < n);
        __nv_bfloat16* dstA = reinterpret_cast<__nv_bfloat16*>(outPair) + ((size_t)iq * (size_t)n + (size_t)jqA) * C;
        __nv_bfloat16* dstB = reinterpret_cast<__nv_bfloat16*>(outPair) + ((size_t)iq * (size_t)n + (size_t)jqB) * C;
        uint2 pw0_0 = okA ? w4Ldcs8(dstA + lane * 4)        : make_uint2(0u, 0u);
        uint2 pw0_1 = okA ? w4Ldcs8(dstA + (lane + 32) * 4) : make_uint2(0u, 0u);
        uint2 pw0_2 = okA ? w4Ldcs8(dstA + (lane + 64) * 4) : make_uint2(0u, 0u);
        uint2 pw1_0 = okB ? w4Ldcs8(dstB + lane * 4)        : make_uint2(0u, 0u);
        uint2 pw1_1 = okB ? w4Ldcs8(dstB + (lane + 32) * 4) : make_uint2(0u, 0u);
        uint2 pw1_2 = okB ? w4Ldcs8(dstB + (lane + 64) * 4) : make_uint2(0u, 0u);
        auto finQ3Row = [&](int r, int rFull, bool ok, __nv_bfloat16* dst, uint2 pw0, uint2 pw1, uint2 pw2) {
          float s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = OsPtr() + r * OS_STRIDE;
            auto upd = [&](int kk, uint2 pw) -> uint2 {
              int c = (lane + 32 * kk) * 4;
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              float2 x0 = w4UnpackBf2(pw.x), x1 = w4UnpackBf2(pw.y);
              float2 y0 = w4UnpackH2(dw.x),  y1 = w4UnpackH2(dw.y);
              uint2 nw = make_uint2(w4PackBf2(x0.x + y0.x * alpha2L, x0.y + y0.y * alpha2L),
                                    w4PackBf2(x1.x + y1.x * alpha2L, x1.y + y1.y * alpha2L));
              w4Stcs8(dst + c, nw);
              float2 f0 = w4UnpackBf2(nw.x), f1 = w4UnpackBf2(nw.y);
              s += f0.x + f0.y + f1.x + f1.y;
              ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
              return nw;
            };
            pw0 = upd(0, pw0); pw1 = upd(1, pw1); pw2 = upd(2, pw2);
          }
          if constexpr (DO_NEXT_TRI) {
            for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
            float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
            auto emitT = [&](int kk, uint2 pw) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 6, ck = c & 63;
              float2 f0 = w4UnpackBf2(pw.x), f1 = w4UnpackBf2(pw.y);
              float4 ts4 = __ldg(reinterpret_cast<const float4*>(nextTriScL + c));
              float4 to4 = __ldg(reinterpret_cast<const float4*>(nextTriOfL + c));
              *reinterpret_cast<uint32_t*>(XsNextPtr() + kc * 8192 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
                ((f0.x - mean) * inv * ts4.x + to4.x) * XN_SCALE, ((f0.y - mean) * inv * ts4.y + to4.y) * XN_SCALE,
                ((f1.x - mean) * inv * ts4.z + to4.z) * XN_SCALE, ((f1.y - mean) * inv * ts4.w + to4.w) * XN_SCALE);
            };
            emitT(0, pw0); emitT(1, pw1); emitT(2, pw2);
          }
        };
        finQ3Row(r0, rFull0, okA, dstA, pw0_0, pw0_1, pw0_2);
        asm volatile("" ::: "memory");
        finQ3Row(r1, rFull1, okB, dstB, pw1_0, pw1_1, pw1_2);
      } else if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#pragma unroll 1
        for (int rr = 0; rr < 2; ++rr) {
          const int iq = iqIdx();
          const int jq0 = (int)blockIdx.y * 128;
          const int r = warp + rr * 16;
          const int rFull = qB * 32 + r;
          const int jq = jq0 + rFull;
          const bool ok = (jq < n);
          __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + ((size_t)iq * (size_t)n + (size_t)jq) * C;
          uint2 pw0 = make_uint2(0u, 0u), pw1 = make_uint2(0u, 0u), pw2 = make_uint2(0u, 0u);
          float s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = OsPtr() + r * OS_STRIDE;
            uint2 pwL0 = w4Ldcs8(dst + lane * 4);
            uint2 pwL1 = w4Ldcs8(dst + (lane + 32) * 4);
            uint2 pwL2 = w4Ldcs8(dst + (lane + 64) * 4);
            uint2 dwL0 = *reinterpret_cast<const uint2*>(dp + lane * 4);
            uint2 dwL1 = *reinterpret_cast<const uint2*>(dp + (lane + 32) * 4);
            uint2 dwL2 = *reinterpret_cast<const uint2*>(dp + (lane + 64) * 4);
            auto upd = [&](int kk, uint2 pw, uint2 dw) -> uint2 {
              int c = (lane + 32 * kk) * 4;
              float2 x0 = w4UnpackBf2(pw.x), x1 = w4UnpackBf2(pw.y);
              float2 y0 = w4UnpackH2(dw.x),  y1 = w4UnpackH2(dw.y);
              uint2 nw = make_uint2(w4PackBf2(x0.x + y0.x * alpha2L, x0.y + y0.y * alpha2L),
                                    w4PackBf2(x1.x + y1.x * alpha2L, x1.y + y1.y * alpha2L));
              w4Stcs8(dst + c, nw);
              float2 f0 = w4UnpackBf2(nw.x), f1 = w4UnpackBf2(nw.y);
              s += f0.x + f0.y + f1.x + f1.y;
              ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
              return nw;
            };
            pw0 = upd(0, pwL0, dwL0);
            pw1 = upd(1, pwL1, dwL1);
            pw2 = upd(2, pwL2, dwL2);
          }
          for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
          float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
          auto emitH = [&](int kk, uint2 pw) {
            int c = (lane + 32 * kk) * 4;
            int kc = c >> 6, ck = c & 63;
            float2 f0 = w4UnpackBf2(pw.x), f1 = w4UnpackBf2(pw.y);
            float4 s4 = __ldg(reinterpret_cast<const float4*>(hScL + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(hOfL + c));
            *reinterpret_cast<uint32_t*>(myTile8Ptr() + kc * 2048 + w4Sw64b(r, ck)) = w4F4ToE4m3(
              ((f0.x - mean) * inv * s4.x + o4.x) * XN_SCALE, ((f0.y - mean) * inv * s4.y + o4.y) * XN_SCALE,
              ((f1.x - mean) * inv * s4.z + o4.z) * XN_SCALE, ((f1.y - mean) * inv * s4.w + o4.w) * XN_SCALE);
          };
          emitH(0, pw0); emitH(1, pw1); emitH(2, pw2);
          if constexpr (DO_NEXT_TRI) {
            asm volatile("" ::: "memory");
            auto emitT = [&](int kk, uint2 pw) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 6, ck = c & 63;
              float2 f0 = w4UnpackBf2(pw.x), f1 = w4UnpackBf2(pw.y);
              float4 ts4 = __ldg(reinterpret_cast<const float4*>(nextTriScL + c));
              float4 to4 = __ldg(reinterpret_cast<const float4*>(nextTriOfL + c));
              *reinterpret_cast<uint32_t*>(XsNextPtr() + kc * 8192 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
                ((f0.x - mean) * inv * ts4.x + to4.x) * XN_SCALE, ((f0.y - mean) * inv * ts4.y + to4.y) * XN_SCALE,
                ((f1.x - mean) * inv * ts4.z + to4.z) * XN_SCALE, ((f1.y - mean) * inv * ts4.w + to4.w) * XN_SCALE);
            };
            emitT(0, pw0); emitT(1, pw1); emitT(2, pw2);
          }
        }
      } else
#pragma unroll 1
      for (int rr = 0; rr < 2; ++rr) {
        const int iq = iqIdx();
        const int jq0 = (int)blockIdx.y * 128;
        int r = warp + rr * 16;
        int rFull = qB * 32 + r;
        int jq = jq0 + rFull;
        bool ok = (jq < n);
        size_t gr = (size_t)iq * (size_t)n + (size_t)jq;
        uint2 pw[3];
        float s = 0.f, ss = 0.f;
        if (ok) {
          const half* dp = OsPtr() + r * OS_STRIDE;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              pw[kk] = kL2PinPair ? w4Ldcs8(dst + c) : *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw[kk]);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2);
              if constexpr (kL2PinPair) w4Stcs8(dst + c, pw[kk]);
              else                      *reinterpret_cast<uint2*>(dst + c) = pw[kk];
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = outPair + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alpha2; pv.y += y0.y * alpha2; pv.z += y1.x * alpha2; pv.w += y1.y * alpha2;
              *reinterpret_cast<float4*>(dst + c) = pv;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#pragma unroll
          for (int kk = 0; kk < 3; ++kk) pw[kk] = make_uint2(0u, 0u);
        }
        if constexpr (FUSE_HEADS || DO_NEXT_TRI) {
          for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
          float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
          if constexpr (FUSE_HEADS) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 6, ck = c & 63;
              float4 rv;
              if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
                const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pw[kk]);
                float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
                rv = make_float4(r0.x, r0.y, r1.x, r1.y);
              } else {
                rv = ok ? *reinterpret_cast<const float4*>(outPair + gr * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
              }
              float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
              float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
              *reinterpret_cast<uint32_t*>(myTile8Ptr() + kc * 2048 + w4Sw64b(r, ck)) = w4F4ToE4m3(
                ((rv.x - mean) * inv * s4.x + o4.x) * XN_SCALE, ((rv.y - mean) * inv * s4.y + o4.y) * XN_SCALE,
                ((rv.z - mean) * inv * s4.z + o4.z) * XN_SCALE, ((rv.w - mean) * inv * s4.w + o4.w) * XN_SCALE);
            }
          }
          if constexpr (FUSE_HEADS && DO_NEXT_TRI) asm volatile("" ::: "memory");
          if constexpr (DO_NEXT_TRI) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 6, ck = c & 63;
              float4 rv;
              if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
                const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pw[kk]);
                float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
                rv = make_float4(r0.x, r0.y, r1.x, r1.y);
              } else {
                rv = ok ? *reinterpret_cast<const float4*>(outPair + gr * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
              }
              float4 ts4 = __ldg(reinterpret_cast<const float4*>(nextTriSc + c));
              float4 to4 = __ldg(reinterpret_cast<const float4*>(nextTriOf + c));
              *reinterpret_cast<uint32_t*>(XsNextPtr() + kc * 8192 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
                ((rv.x - mean) * inv * ts4.x + to4.x) * XN_SCALE, ((rv.y - mean) * inv * ts4.y + to4.y) * XN_SCALE,
                ((rv.z - mean) * inv * ts4.z + to4.z) * XN_SCALE, ((rv.w - mean) * inv * ts4.w + to4.w) * XN_SCALE);
            }
          }
        }
      }
      __syncthreads();
      if (qB + 1 < 4) storeOsQuarter(qB + 1);
      if constexpr (FUSE_HEADS) {
        {
          const int kGrp = warp >> 2, rTile = (warp >> 1) & 1, nt = warp & 1;
          const int aLoc = rTile * 1024 + w4Sw64b(lane & 15, (lane >> 4) << 4);
          const int bBaseBias = w4Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
          uint32_t bh[2] = {};
#pragma unroll
          for (int s = 0; s < 3; ++s) {
            int k32 = kGrp * 3 + s, kc = k32 >> 1, ks = (k32 & 1) << 5;
            uint32_t af[4], bf[4];
            w4Ldsm4(af, myTile8Ptr() + kc * 2048 + (aLoc ^ ks));
            w4Ldsm4(bf, Wb8Ptr() + kc * 1024 + (bBaseBias ^ ks));
            w4Mma8h(bh, af, nt ? bf[2] : bf[0], nt ? bf[3] : bf[1]);
          }
          float2 b01 = __half22float2(w4AsH2(bh[0])), b23 = __half22float2(w4AsH2(bh[1]));
          int h = nt * 8 + tig * 2, lr0 = rTile * 16 + g;
          float* myPl = PlPartPtr() + (kGrp * 16 + h) * 32;
          myPl[lr0] = b01.x; myPl[32 + lr0] = b01.y;
          myPl[lr0 + 8] = b23.x; myPl[32 + lr0 + 8] = b23.y;
        }
        __syncthreads();
      } else if (qB + 1 < 4) {
        __syncthreads();
      }
    }
    if constexpr (FUSE_HEADS) {
      emitPlQuarter(3);
    }
    }
  }
  if constexpr (!DO_NEXT_TRI) return;
  if constexpr (!FUSE_HEADS) __syncthreads();

  // ---- Scope 4: Phase 4 — 16-Warp (tSub=2, wm4=4, wn2=2) Next-Block Outgoing triIn (128B coalesced aOut/bOut!) ----
  {
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int iq  = iqIdx();
    const int jq0 = (int)blockIdx.y * 128;
    const int wOff0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
    const float* nextMaskL  = w4ReloadPtr(nextMask);
    const F8*    WpNextL    = w4ReloadPtr(WpNext);
    const float  alphaNextL = w4ReloadF32(alphaNext);
    F8*          aOutL      = w4ReloadPtr(aOut);
    F8*          bOutL      = w4ReloadPtr(bOut);
    F8*          t2OutL     = w4ReloadPtr(t2Out);
    const size_t csL        = w4ReloadSz(cs);
    unsigned char* XsNext = smem + 52224;  // [52224..101376): 6 x 8192 B
    const int tSub = warp >> 3;            // 0..1
    const int wm4  = (warp & 7) >> 1;      // 0..3
    const int wn2  = warp & 1;             // 0..1
    const int aLoc4 = (wm4 * 32) * 64 + w4Sw64b(lane & 15, (lane >> 4) << 4);
    auto maskVal = [&](int jq) -> float {
      if (jq >= n) return 0.f;
      return nextMaskL ? nextMaskL[(size_t)iq * n + jq] : 1.f;
    };
    float msk[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int jBase = jq0 + (wm4 * 2 + mi) * 16 + g;
      msk[mi][0] = maskVal(jBase);
      msk[mi][1] = maskVal(jBase + 8);
    }
    const int bn2 = wn2 * 64 + (lane & 7) + ((lane >> 4) << 3);
    const int bBase2 = w4Sw64b(bn2, ((lane >> 3) & 1) << 4);
    const __half2 alphaNextH2 = __float2half2_rn(alphaNextL);

    uint32_t xa2[2][4][4];  // Preload XsNext kc=0..1 (32 regs), freeing [52224..68608) for Es!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        w4Ldsm4(xa2[mi][2 * kc],     XsNext + kc * 8192 + aLoc4 + mi * 1024);
        w4Ldsm4(xa2[mi][2 * kc + 1], XsNext + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
      }
    }
    __syncthreads();

    auto Wst16 = [&](int s) { return smem + s * 16384; };  // [0..49152): 3-stage x 16 KB
    auto issuePairW16 = [&](int tpI, int kcI, int st) {
      unsigned char* dst = Wst16(st);
      if (tpI < 7) {
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(WpNextL) + (size_t)((2 * tpI) * 6 + kcI) * 8192 + tid * 16;
        w4CpAsync16KeepLast(dst + wOff0,        src0,         true);
        w4CpAsync16KeepLast(dst + 8192 + wOff0, src0 + 49152, true);
      } else {
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(WpNextL) + (size_t)(84 + kcI) * 8192 + tid * 16;
        w4CpAsync16KeepLast(dst + wOff0, src0, true);
      }
      w4CpCommit();
    };
    issuePairW16(0, 0, 0);
    issuePairW16(0, 1, 1);

#pragma unroll 1
    for (int tp = 0; tp < 7; ++tp) {
      uint32_t accN[2][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        const int st = kc % 3;
        w4CpWait<1>();
        __syncthreads();
        issuePairW16((kc < 4) ? tp : (tp + 1), (kc < 4) ? (kc + 2) : (kc - 4), (kc + 2) % 3);
        if (kc == 0 && tp > 0) {
          const F8* EsPrev = reinterpret_cast<const F8*>(smem + 52224);
          const int seg = tid & 7;
          const int g64 = tid >> 3;
          const int jq = jq0 + (seg << 4);
          if (jq < np) {
            const size_t off = (size_t)((tp - 1) * 64 + g64) * csL + (size_t)iq * np + jq;
            w4Stcs16(aOutL + off, *reinterpret_cast<const uint4*>(EsPrev + g64 * 128 + ((seg ^ (g64 & 7)) << 4)));
            w4Stcs16(bOutL + off, *reinterpret_cast<const uint4*>(EsPrev + (64 + g64) * 128 + ((seg ^ ((64 + g64) & 7)) << 4)));
          }
        }
        const unsigned char* Bs = Wst16(st) + tSub * 8192;
        if (kc < 2) {
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(accN[mi][2 * nj],     xa2[mi][2 * kc], bf[0], bf[1]);
              w4Mma8h(accN[mi][2 * nj + 1], xa2[mi][2 * kc], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(accN[mi][2 * nj],     xa2[mi][2 * kc + 1], bf[0], bf[1]);
              w4Mma8h(accN[mi][2 * nj + 1], xa2[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], XsNext + kc * 8192 + aLoc4 + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(accN[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w4Mma8h(accN[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], XsNext + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(accN[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w4Mma8h(accN[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
        }
      }
      if (tp < 6) {
        F8* Es = reinterpret_cast<F8*>(smem + 52224);  // [128 arr: 64 aOut + 64 bOut][128 jq] = 16 KB
        unsigned char* EsU8 = smem + 52224;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int sub16 = wm4 * 2 + mi;  // 0..7
          float m0 = msk[mi][0], m1 = msk[mi][1];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;   // 0..15
            int arrA = tSub * 32 + wn2 * 16 + chl;  // 0..63
            int arrB = 64 + arrA;                   // 64..127
            float2 p0 = __half22float2(w4AsH2(accN[mi][j][0])),     p1 = __half22float2(w4AsH2(accN[mi][j][1]));
            float2 q0 = __half22float2(w4AsH2(accN[mi][j + 4][0])), q1 = __half22float2(w4AsH2(accN[mi][j + 4][1]));
            unsigned short e0 = w4F2ToE4m3((p0.x * alphaNextL) * w4SigmH(q0.x * alphaNextL) * m0,
                                            (p0.y * alphaNextL) * w4SigmH(q0.y * alphaNextL) * m0);
            unsigned short e1 = w4F2ToE4m3((p1.x * alphaNextL) * w4SigmH(q1.x * alphaNextL) * m1,
                                            (p1.y * alphaNextL) * w4SigmH(q1.y * alphaNextL) * m1);
            int offA = arrA * 128 + ((sub16 ^ (arrA & 7)) << 4);
            int offB = arrB * 128 + ((sub16 ^ (arrB & 7)) << 4);
            EsU8[offA + g]     = (unsigned char)(e0 & 0xFFu);
            EsU8[offB + g]     = (unsigned char)(e0 >> 8);
            EsU8[offA + g + 8] = (unsigned char)(e1 & 0xFFu);
            EsU8[offB + g + 8] = (unsigned char)(e1 >> 8);
          }
        }
      } else {
        // tp == 6: tiles 12 (tSub=0) and 13 (tSub=1) -> t2Out cols 0..255
        const int cBase = tSub * 128 + wn2 * 64;
        if constexpr (T2OUT_U4) {
          unsigned char* OsU4 = smem + 52224;  // [128 rows][128 B] = 16384 B in dead [52224..68608)
          const int cByte = cBase >> 1;        // 0, 32, 64, 96
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            int r0 = wm4 * 32 + mi * 16 + g;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int colByte = cByte + j * 4 + tig;
              OsU4[r0 * 128 + colByte]       = w4PackGateU4x2(accN[mi][j][0], alphaNextH2);
              OsU4[(r0 + 8) * 128 + colByte] = w4PackGateU4x2(accN[mi][j][1], alphaNextH2);
            }
          }
          __syncthreads();
          {
            const int seg = tid & 7;     // 8 * 16B = 128B full cache line per jq row!
            const int rHalf = tid >> 3;  // 0..63
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
              int rFull = pass * 64 + rHalf;
              int jq = jq0 + rFull;
              if (jq < np) {
                w4Stcs16(t2OutL + ((size_t)iq * np + jq) * 192 + (seg << 4),
                         *reinterpret_cast<const uint4*>(OsU4 + rFull * 128 + (seg << 4)));
              }
            }
          }
        } else {
          F8* myOs = reinterpret_cast<F8*>(smem + 52224 + warp * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int col = j * 8 + tig * 2;
              *reinterpret_cast<unsigned short*>(myOs + w4SwEmit64(g, col))     = w4ScalePackE4m3x2(accN[mi][j][0], alphaNextH2);
              *reinterpret_cast<unsigned short*>(myOs + w4SwEmit64(g + 8, col)) = w4ScalePackE4m3x2(accN[mi][j][1], alphaNextH2);
            }
            __syncwarp();
#pragma unroll
            for (int it = 0; it < 2; ++it) {
              int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
              int jq = jq0 + wm4 * 32 + mi * 16 + lr;
              if (jq < np) {
                const uint4 v = *reinterpret_cast<const uint4*>(myOs + w4SwEmit64(lr, c16));
                w4Stcs16(t2OutL + ((size_t)iq * np + jq) * C + cBase + c16, v);
              }
            }
            __syncwarp();
          }
        }
      }
    }

    // Tile t = 14 -> t2Out cols 256..383: all 16 warps (wm4=0..3, wn4=tSub*2+wn2=0..3 -> 32 cols/warp) reuse live xa2!
    {
      const int wn4 = tSub * 2 + wn2;  // 0..3
      const int bn0 = (lane & 7) + ((lane >> 4) << 3);
      const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
      uint32_t acc14[2][4][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        const int st = kc % 3;
        if (kc < 5) w4CpWait<1>();
        else        w4CpWait<0>();
        __syncthreads();
        if (kc < 4) issuePairW16(7, kc + 2, (kc + 2) % 3);
        const unsigned char* Bs = Wst16(st);
        if (kc < 2) {
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc14[mi][2 * nj],     xa2[mi][2 * kc], bf[0], bf[1]);
              w4Mma8h(acc14[mi][2 * nj + 1], xa2[mi][2 * kc], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc14[mi][2 * nj],     xa2[mi][2 * kc + 1], bf[0], bf[1]);
              w4Mma8h(acc14[mi][2 * nj + 1], xa2[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], XsNext + kc * 8192 + aLoc4 + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc14[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w4Mma8h(acc14[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], XsNext + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc14[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w4Mma8h(acc14[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
        }
      }
      const int cBase = 256 + wn4 * 32;
      if constexpr (T2OUT_U4) {
        unsigned char* OsU4 = smem + 52224;  // [128 rows][64 B] = 8192 B in dead [52224..60416)
        const int cByte = wn4 * 16;          // 0, 16, 32, 48 -> bytes 128..191
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int r0 = wm4 * 32 + mi * 16 + g;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int colByte = cByte + j * 4 + tig;
            OsU4[r0 * 64 + colByte]       = w4PackGateU4x2(acc14[mi][j][0], alphaNextH2);
            OsU4[(r0 + 8) * 64 + colByte] = w4PackGateU4x2(acc14[mi][j][1], alphaNextH2);
          }
        }
        __syncthreads();
        {
          const int seg = tid & 3;     // 4 * 16B = 64B (2 full 32B sectors!) per jq row
          const int rFull = tid >> 2;  // 0..127
          const int jq = jq0 + rFull;
          if (jq < np) {
            w4Stcs16(t2OutL + ((size_t)iq * np + jq) * 192 + 128 + (seg << 4),
                     *reinterpret_cast<const uint4*>(OsU4 + rFull * 64 + (seg << 4)));
          }
        }
      } else {
        F8* myOs = reinterpret_cast<F8*>(smem + 52224 + warp * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<unsigned short*>(myOs + g * 32 + col)       = w4ScalePackE4m3x2(acc14[mi][j][0], alphaNextH2);
            *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 32 + col) = w4ScalePackE4m3x2(acc14[mi][j][1], alphaNextH2);
          }
          __syncwarp();
          int lr = lane >> 1, c16 = (lane & 1) << 4;
          int jq = jq0 + wm4 * 32 + mi * 16 + lr;
          if (jq < np) {
            const uint4 v = *reinterpret_cast<const uint4*>(myOs + lr * 32 + c16);
            w4Stcs16(t2OutL + ((size_t)iq * np + jq) * C + cBase + c16, v);
          }
          __syncwarp();
        }
      }
    }
  }
#endif
}
//   1) smallTransUp8_384K:   BM=32, BN=64 (128 thr, 4 CTAs/SM, 24 KB, xa[12][4] regs, 3-stage W1, mma8f)
//   2) smallTransDown8_384K: BM=32, BN=16 (64 thr,  6 CTAs/SM, 12 KB, 4-stage G8+W2, mma8f)
// ============================================================================
template <class PT>
__global__ void __launch_bounds__(128, 4)
smallTransUp8_384K(const float* __restrict__ inPair, const float* __restrict__ sc, const float* __restrict__ of,
                   const F8* __restrict__ W1, F8* __restrict__ G8, size_t rows, int I, float alpha1) {
#if W4_SM89
  constexpr int C = 384, R = 32, NTH = 128;
  extern __shared__ __align__(16) unsigned char smem[];  // 24576 B -> 4 CTAs/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int it = (int)blockIdx.x;
  const size_t row0 = (size_t)blockIdx.y * R;

  for (int r = warp; r < R; r += 4) {
    size_t gr = row0 + (size_t)r;
    float v[12], s = 0.f, ss = 0.f;
    if (gr < rows) {
      const PT* xp = reinterpret_cast<const PT*>(inPair) + gr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
        ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
      }
    } else {
#pragma unroll
      for (int k = 0; k < 12; ++k) v[k] = 0.f;
    }
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
    unsigned char* dstXs = smem + (r >> 4) * (16 * C);
    int lr = r & 15;
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
      int kc = c >> 6, ck = c & 63;
      *reinterpret_cast<uint32_t*>(dstXs + kc * 1024 + w4Sw64b(lr, ck)) = w4F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
    }
  }
  __syncthreads();

  uint32_t xa[12][4];
  const int aLoc = w4Sw64b(lane & 15, (lane >> 4) << 4);
  const unsigned char* myXs = smem + wm * (16 * C);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w4Ldsm4(xa[2 * kc],     myXs + kc * 1024 + aLoc);
    w4Ldsm4(xa[2 * kc + 1], myXs + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  const F8* w1Base = W1 + (size_t)it * 6 * 8192;
  auto issueW = [&](int kc, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(w1Base + (size_t)kc * 8192);
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w4CpAsync16(dst + w4Sw64b(ln, lk), src + u * 16, true);
    }
    w4CpCommit();
  };
  issueW(0, 0);
  issueW(1, 1);

  float upG[4][4] = {}, upV[4][4] = {};
  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    int st = kc % 3;
    if (kc < 5) w4CpWait<1>();
    else        w4CpWait<0>();
    __syncthreads();
    if (kc + 2 < 6) issueW(kc + 2, (kc + 2) % 3);
    const unsigned char* Bs = Wst(st);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int gnj = wn * 2 + j, vnj = 4 + wn * 2 + j;
      uint32_t bf0[4], bf1[4];
      w4Ldsm4(bf0, Bs + bBase + gnj * 1024);
      w4Ldsm4(bf1, Bs + (bBase ^ 32) + gnj * 1024);
      w4Mma8f(upG[2 * j],     xa[2 * kc],     bf0[0], bf0[1]);
      w4Mma8f(upG[2 * j + 1], xa[2 * kc],     bf0[2], bf0[3]);
      w4Mma8f(upG[2 * j],     xa[2 * kc + 1], bf1[0], bf1[1]);
      w4Mma8f(upG[2 * j + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      w4Ldsm4(bf0, Bs + bBase + vnj * 1024);
      w4Ldsm4(bf1, Bs + (bBase ^ 32) + vnj * 1024);
      w4Mma8f(upV[2 * j],     xa[2 * kc],     bf0[0], bf0[1]);
      w4Mma8f(upV[2 * j + 1], xa[2 * kc],     bf0[2], bf0[3]);
      w4Mma8f(upV[2 * j],     xa[2 * kc + 1], bf1[0], bf1[1]);
      w4Mma8f(upV[2 * j + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
    }
  }
  __syncthreads();
  unsigned char* Os = smem + warp * 512;  // 16 rows x 32 B
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int col = j * 8 + tig * 2;
    float a0 = upG[j][0] * alpha1, b0 = upG[j][1] * alpha1;
    float a1 = upG[j][2] * alpha1, b1 = upG[j][3] * alpha1;
    *reinterpret_cast<unsigned short*>(Os + g * 32 + col)       = w4F2ToE4m3(a0 * w4SigmH(a0) * (upV[j][0] * alpha1), b0 * w4SigmH(b0) * (upV[j][1] * alpha1));
    *reinterpret_cast<unsigned short*>(Os + (g + 8) * 32 + col) = w4F2ToE4m3(a1 * w4SigmH(a1) * (upV[j][2] * alpha1), b1 * w4SigmH(b1) * (upV[j][3] * alpha1));
  }
  __syncwarp();
  int lr = lane >> 1, c16 = (lane & 1) << 4;
  size_t gr = row0 + (size_t)(wm * 16 + lr);
  if (gr < rows) {
    *reinterpret_cast<uint4*>(G8 + gr * (size_t)I + it * 64 + wn * 32 + c16) = *reinterpret_cast<const uint4*>(Os + lr * 32 + c16);
  }
#endif
}

template <class PT>
__global__ void __launch_bounds__(64, 6)
smallTransDown8_384K(const F8* __restrict__ G8, const F8* __restrict__ W2, float* __restrict__ outPair,
                     size_t rows, int I, float alpha2) {
#if W4_SM89
  constexpr int C = 384, R = 32, STAGE = 3072;  // As[32*64=2048] + Bs[16*64=1024], 4 stages = 12288 B -> 6 CTAs/SM!
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int t16 = (int)blockIdx.x, ch = t16 >> 3, sub16 = t16 & 7;
  const size_t row0 = (size_t)blockIdx.y * R;
  const int NTILES = I / 64;

  auto As = [&](int s) { return smem + s * STAGE; };
  auto Bs = [&](int s) { return smem + s * STAGE + 2048; };

  const int aLr0 = tid >> 2, aC16 = (tid & 3) << 4;
  const int aOff0 = w4Sw64b(aLr0, aC16);
  const int aOff1 = w4Sw64b(aLr0 + 16, aC16);
  const size_t gr0 = row0 + (size_t)aLr0, gr1 = row0 + (size_t)(aLr0 + 16);
  const bool ok0 = gr0 < rows, ok1 = gr1 < rows;
  const unsigned char* sA0 = reinterpret_cast<const unsigned char*>(G8) + (ok0 ? gr0 : (size_t)0) * (size_t)I + aC16;
  const unsigned char* sA1 = reinterpret_cast<const unsigned char*>(G8) + (ok1 ? gr1 : (size_t)0) * (size_t)I + aC16;
  const int bOff = w4Sw64b(aLr0, aC16);
  const unsigned char* w2Base = reinterpret_cast<const unsigned char*>(W2) + (size_t)ch * 8192 + sub16 * 1024 + tid * 16;

  auto issue = [&](int it, int st) {
    unsigned char *Ad = As(st), *Bd = Bs(st);
    w4CpAsync16(Ad + aOff0, sA0 + it * 64, ok0);
    w4CpAsync16(Ad + aOff1, sA1 + it * 64, ok1);
    w4CpAsync16(Bd + bOff,  w2Base + (size_t)it * 3 * 8192, true);
    w4CpCommit();
  };
  issue(0, 0);
  if (NTILES > 1) issue(1, 1);
  if (NTILES > 2) issue(2, 2);

  float acc0[4] = {}, acc1[4] = {};
  const int aBase = w4Sw64b(warp * 16 + (lane & 15), (lane >> 4) << 4);
  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);

  for (int it = 0; it < NTILES; ++it) {
    int st = it & 3, rem = NTILES - 1 - it;
    if (rem >= 2)      w4CpWait<2>();
    else if (rem == 1) w4CpWait<1>();
    else               w4CpWait<0>();
    __syncthreads();
    if (it + 3 < NTILES) issue(it + 3, (it + 3) & 3);
    const unsigned char *A = As(st), *B = Bs(st);
    uint32_t af0[4], af1[4], bf0[4], bf1[4];
    w4Ldsm4(af0, A + aBase);
    w4Ldsm4(af1, A + (aBase ^ 32));
    w4Ldsm4(bf0, B + bBase);
    w4Ldsm4(bf1, B + (bBase ^ 32));
    w4Mma8f(acc0, af0, bf0[0], bf0[1]);
    w4Mma8f(acc1, af0, bf0[2], bf0[3]);
    w4Mma8f(acc0, af1, bf1[0], bf1[1]);
    w4Mma8f(acc1, af1, bf1[2], bf1[3]);
  }
  __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 16;  // 512 B/warp
  *reinterpret_cast<uint32_t*>(Os + g * 16 + tig * 2)           = w4PackH2(acc0[0] * alpha2, acc0[1] * alpha2);
  *reinterpret_cast<uint32_t*>(Os + (g + 8) * 16 + tig * 2)     = w4PackH2(acc0[2] * alpha2, acc0[3] * alpha2);
  *reinterpret_cast<uint32_t*>(Os + g * 16 + 8 + tig * 2)       = w4PackH2(acc1[0] * alpha2, acc1[1] * alpha2);
  *reinterpret_cast<uint32_t*>(Os + (g + 8) * 16 + 8 + tig * 2) = w4PackH2(acc1[2] * alpha2, acc1[3] * alpha2);
  __syncwarp();
  int lr = lane >> 1, c8 = (lane & 1) << 3;
  size_t gr = row0 + (size_t)(warp * 16 + lr);
  if (gr < rows) {
    uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * 16 + c8);
    w4AddPair8<PT>(outPair, gr, t16 * 16 + c8, C, ah, 1.f);
  }
#endif
}

// ============================================================================
// Wave 21 Pillar 21.6: 2-Wave 10x8 (R=80, 320 thr, 2 CTAs/SM = 20 warps/SM, 48 KB)
//   grid.col gridOut + PairTransition (+ optional FUSE_HEADS) for n <= 256 (500 CTAs = 2.0 waves!)
// ============================================================================
template <class PT, bool FUSE_HEADS = false>
__global__ void __launch_bounds__(320, 2)
fusedPairTrans8_80_384K(float* __restrict__ outPair,
                        const float* __restrict__ sc, const float* __restrict__ of,
                        const F8* __restrict__ W1, const F8* __restrict__ W2,
                        size_t rows, int I, float alpha1, float alpha2,
                        const float* __restrict__ hSc, const float* __restrict__ hOf,
                        const half* __restrict__ Wh16, float* __restrict__ pl,
                        const F8* __restrict__ g8Col, const F8* __restrict__ Wo,
                        float alphaGo, int n, int plHeads = 16) {
#if W4_SM89
  constexpr int C = 384, WARPS = 10, R = 80, NTH = 320;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B -> 2 CTAs/SM (20 warps/SM)!
  unsigned char* Xs  = smem;              // [0..30720): 80 * 384 = 30720 B
  unsigned char* Ws0 = Xs + R * C;        // [30720..47104): 2 * 8192 = 16384 B
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // wm in 0..4, wn in 0..1
  const int i0 = (int)blockIdx.x * 10;
  const int j0 = (int)blockIdx.y * 8;

  auto rowValidAndIdx = [&](int rFull, size_t& gr) -> bool {
    int iq = i0 + (rFull >> 3), jq = j0 + (rFull & 7);
    gr = (size_t)iq * (size_t)n + (size_t)jq;
    return (iq < n) && (jq < n);
  };
  auto Wst = [&](int s) { return Ws0 + s * 8192; };
  const int wOff0 = w4Sw64b((tid & 255) >> 2, (tid & 3) << 4);
  auto issueW = [&](const F8* srcTile, int st) {
    if (tid < 256) {
      unsigned char* dst = Wst(st) + wOff0;
      const unsigned char* src = reinterpret_cast<const unsigned char*>(srcTile) + tid * 16;
      w4CpAsync16(dst, src, true);
      w4CpAsync16(dst + 4096, src + 4096, true);
    }
    w4CpCommit();
  };

  const int aBase = w4Sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
  const int gBase = w4Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);

  {
    // Phase 0a: Load g8Col [n_j, 12_h, n_i, 32_d] for 10x8 tile (1920 uint4s = 6/thr!) into Xs [0..30720)
#pragma unroll
    for (int it = 0; it < 6; ++it) {
      int u = tid + it * NTH;
      int d16 = (u & 1) << 4;
      int u2 = u >> 1;
      int ii = u2 % 10;
      int u3 = u2 / 10;
      int jj = u3 & 7;
      int h = u3 >> 3;
      int iq = i0 + ii, jq = j0 + jj;
      bool ok = (iq < n) && (jq < n);
      const F8* gSrc = g8Col + (((size_t)(ok ? jq : 0) * 12 + h) * (size_t)n + (ok ? iq : 0)) * 32 + d16;
      int rFull = (ii << 3) | jj;
      int kc = h >> 1, ck = ((h & 1) << 5) | d16;
      w4CpAsync16(Xs + kc * (R * 64) + w4Sw64b(rFull, ck), gSrc, ok);
    }
    w4CpCommit();
    issueW(Wo, 0);
    w4CpWait<1>();
    __syncthreads();

    // Phase 0b: 18-tile gridOut GEMM using 2-stage Wo at [30720..47104)
    uint32_t accG[24][2] = {};
    int stG = 0;
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc;
        w4CpWait<0>();
        __syncthreads();
        if (sIdx + 1 < 18) issueW(Wo + (size_t)(sIdx + 1) * 8192, stG ^ 1);
        const unsigned char* As = Xs + kc * (R * 64);
        const unsigned char* Bs = Wst(stG);
        uint32_t af0[4], af1[4];
        w4Ldsm4(af0, As + aBase);
        w4Ldsm4(af1, As + (aBase ^ 32));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn * 4 + nj;
          uint32_t bf0[4], bf1[4];
          w4Ldsm4(bf0, Bs + bBase + gnj * 1024);
          w4Ldsm4(bf1, Bs + (bBase ^ 32) + gnj * 1024);
          w4Mma8h(accG[ch * 8 + 2 * nj],     af0, bf0[0], bf0[1]);
          w4Mma8h(accG[ch * 8 + 2 * nj + 1], af0, bf0[2], bf0[3]);
          w4Mma8h(accG[ch * 8 + 2 * nj],     af1, bf1[0], bf1[1]);
          w4Mma8h(accG[ch * 8 + 2 * nj + 1], af1, bf1[2], bf1[3]);
        }
        stG ^= 1;
      }
    }
    __syncthreads();

    // Phase 0c: 5 wm-steps of 16 rows in OsG [30720..43008) (12288 B) -> RMW outPair + LN -> Xs [0..30720)
    half* OsG = reinterpret_cast<half*>(smem + 30720);
#pragma unroll 1
    for (int step = 0; step < 5; ++step) {
      if (step > 0) __syncthreads();
      if (wm == step) {
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(OsG + g * C + col)       = accG[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(OsG + (g + 8) * C + col) = accG[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 16; r += WARPS) {
        int rFull = step * 16 + r;
        size_t gr;
        bool ok = rowValidAndIdx(rFull, gr);
        float v[12], s = 0.f, ss = 0.f;
        if (ok) {
          const half* dp = OsG + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alphaGo, x0.y + y0.y * alphaGo);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alphaGo, x1.y + y1.y * alphaGo);
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = outPair + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alphaGo; pv.y += y0.y * alphaGo; pv.z += y1.x * alphaGo; pv.w += y1.y * alphaGo;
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
          float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(Xs + kc * (R * 64) + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
        }
      }
    }
  }
  __syncthreads();
  issueW(W1, 0);

  uint32_t acc[24][2] = {};
  const int NTILES = I / 64;
  int st = 0;
  for (int it = 0; it < NTILES; ++it) {
    const F8* w1Base = W1 + (size_t)it * 6 * 8192;
    const F8* w2Base = W2 + (size_t)it * 3 * 8192;
    uint32_t upG[4][2] = {}, upV[4][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      const F8* nextW = (kc + 1 < 6) ? (w1Base + (kc + 1) * 8192) : w2Base;
      w4CpWait<0>();
      __syncthreads();
      issueW(nextW, st ^ 1);
      const unsigned char* As = Xs + kc * (R * 64);
      const unsigned char* Bs = Wst(st);
      uint32_t af0[4], af1[4];
      w4Ldsm4(af0, As + aBase);
      w4Ldsm4(af1, As + (aBase ^ 32));
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int gnj = wn * 2 + j, vnj = 4 + wn * 2 + j;
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + gnj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + gnj * 1024);
        w4Mma8h(upG[2 * j],     af0, bf0[0], bf0[1]);
        w4Mma8h(upG[2 * j + 1], af0, bf0[2], bf0[3]);
        w4Mma8h(upG[2 * j],     af1, bf1[0], bf1[1]);
        w4Mma8h(upG[2 * j + 1], af1, bf1[2], bf1[3]);
        w4Ldsm4(bf0, Bs + bBase + vnj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + vnj * 1024);
        w4Mma8h(upV[2 * j],     af0, bf0[0], bf0[1]);
        w4Mma8h(upV[2 * j + 1], af0, bf0[2], bf0[3]);
        w4Mma8h(upV[2 * j],     af1, bf1[0], bf1[1]);
        w4Mma8h(upV[2 * j + 1], af1, bf1[2], bf1[3]);
      }
      if (kc < 5) st ^= 1;
    }
    __syncthreads();
    unsigned char* Gw = Wst(st) + wm * 1024;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g0 = __half22float2(w4AsH2(upG[j][0])), v0 = __half22float2(w4AsH2(upV[j][0]));
      float2 g1 = __half22float2(w4AsH2(upG[j][1])), v1 = __half22float2(w4AsH2(upV[j][1]));
      float a0 = g0.x * alpha1, b0 = g0.y * alpha1, a1 = g1.x * alpha1, b1 = g1.y * alpha1;
      int col = wn * 32 + j * 8 + tig * 2;
      *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col))     = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha1), b0 * w4SigmH(b0) * (v0.y * alpha1));
      *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha1), b1 * w4SigmH(b1) * (v1.y * alpha1));
    }
    w4CpWait<0>();
    __syncthreads();
    uint32_t ga0[4], ga1[4];
    w4Ldsm4(ga0, Gw + gBase);
    w4Ldsm4(ga1, Gw + (gBase ^ 32));
    __syncthreads();
    st ^= 1;
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const F8* nextW = (ch + 1 < 3) ? (w2Base + (ch + 1) * 8192)
                      : (it + 1 < NTILES) ? (W1 + (size_t)(it + 1) * 6 * 8192) : nullptr;
      if (ch > 0) { w4CpWait<0>(); __syncthreads(); }
      if (nextW) issueW(nextW, st ^ 1);
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        int gnj = wn * 4 + nj;
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + gnj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + gnj * 1024);
        w4Mma8h(acc[ch * 8 + 2 * nj],     ga0, bf0[0], bf0[1]);
        w4Mma8h(acc[ch * 8 + 2 * nj + 1], ga0, bf0[2], bf0[3]);
        w4Mma8h(acc[ch * 8 + 2 * nj],     ga1, bf1[0], bf1[1]);
        w4Mma8h(acc[ch * 8 + 2 * nj + 1], ga1, bf1[2], bf1[3]);
      }
      st ^= 1;
    }
  }
  __syncthreads();
  if constexpr (!FUSE_HEADS) {
    half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 64;  // 10 * 2048 = 20480 B
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = acc[ch * 8 + j][0];
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = acc[ch * 8 + j][1];
      }
      __syncwarp();
      const int cBase = ch * 128 + wn * 64;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 3, c8 = (idx & 7) << 3;
        size_t gr;
        if (!rowValidAndIdx(wm * 16 + lr, gr)) continue;
        uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * 64 + c8);
        w4AddPair8<PT>(outPair, gr, cBase + c8, C, ah, alpha2);
      }
      __syncwarp();
    }
  } else {
    half* Wb = reinterpret_cast<half*>(smem + 32768);
    for (int u = tid; u < 768; u += NTH) {
      int k = u >> 1, c0 = (u & 1) << 3;
      w4CpAsync16(Wb + k * 16 + (c0 ^ ((k & 4) << 1)), Wh16 + u * 8, true);
    }
    w4CpCommit();
    half* Os = reinterpret_cast<half*>(smem);            // [0..24576): 32 rows x 384 half
    float* PlS = reinterpret_cast<float*>(smem + 24576); // [24576..26624): 16 heads x 32 rows float
#pragma unroll 1
    for (int halfB = 0; halfB < 3; ++halfB) {
      const int numR = (halfB < 2) ? 32 : 16;
      if (halfB > 0) __syncthreads();
      if ((wm >> 1) == halfB) {
        half* myTile = Os + (wm & 1) * (16 * C);
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
            int kc = col >> 5, ck = col & 31;
            *reinterpret_cast<uint32_t*>(myTile + kc * 512 + w4Sw32h(g, ck))     = acc[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(myTile + kc * 512 + w4Sw32h(g + 8, ck)) = acc[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      if (halfB == 0) { w4CpWait<0>(); __syncthreads(); }
      {
        for (int r = warp; r < numR; r += WARPS) {
          size_t gr;
          bool ok = rowValidAndIdx(halfB * 32 + r, gr);
          half* myTile = Os + (r >> 4) * (16 * C);
          int lr = r & 15;
          float v[12], s = 0.f, ss = 0.f;
          if (ok) {
            if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
              __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                int kc = c >> 5, ck = c & 31;
                uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
                uint2 dw = *reinterpret_cast<const uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck));
                __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
                float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2);
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2);
                *reinterpret_cast<uint2*>(dst + c) = pw;
                float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
                v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
                s += r0.x + r0.y + r1.x + r1.y;
                ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
              }
            } else {
              float* dst = outPair + gr * C;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                int kc = c >> 5, ck = c & 31;
                float4 pv = *reinterpret_cast<const float4*>(dst + c);
                uint2 dw = *reinterpret_cast<const uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck));
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
                pv.x += y0.x * alpha2; pv.y += y0.y * alpha2; pv.z += y1.x * alpha2; pv.w += y1.y * alpha2;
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
            float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
            uint2 h4;
            h4.x = w4PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
            h4.y = w4PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
            int kc = c >> 5, ck = c & 31;
            *reinterpret_cast<uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck)) = h4;
            if (nextTriXn8 && ok) {
              float4 ts4 = __ldg(reinterpret_cast<const float4*>(nextTriSc + c));
              float4 to4 = __ldg(reinterpret_cast<const float4*>(nextTriOf + c));
              *reinterpret_cast<uint32_t*>(nextTriXn8 + gr * C + c) = w4F4ToE4m3(
                ((v[kk * 4 + 0] - mean) * inv * ts4.x + to4.x) * XN_SCALE,
                ((v[kk * 4 + 1] - mean) * inv * ts4.y + to4.y) * XN_SCALE,
                ((v[kk * 4 + 2] - mean) * inv * ts4.z + to4.z) * XN_SCALE,
                ((v[kk * 4 + 3] - mean) * inv * ts4.w + to4.w) * XN_SCALE);
            }
          }
        }
      }
      __syncthreads();
      if (warp < (numR >> 4)) {
        const half* myTile = Os + warp * (16 * C);
        const int l4 = lane >> 4, aLoc = w4Sw32h(lane & 15, l4 << 3);
        const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), bCl = l4 << 3;
        float bacc[2][4] = {};
#pragma unroll 1
        for (int kc = 0; kc < 12; ++kc) {
          uint32_t a0[4], a1[4], bf0[4], bf1[4];
          w4Ldsm4(a0, myTile + kc * 512 + aLoc);
          w4Ldsm4(a1, myTile + kc * 512 + (aLoc ^ 16));
          int k0 = kc * 32 + kl, k1 = k0 + 16;
          w4Ldsm4t(bf0, Wb + k0 * 16 + (bCl ^ ((k0 & 4) << 1)));
          w4Ldsm4t(bf1, Wb + k1 * 16 + (bCl ^ ((k1 & 4) << 1)));
          w4Mma16816f(bacc[0], a0, bf0[0], bf0[1]); w4Mma16816f(bacc[1], a0, bf0[2], bf0[3]);
          w4Mma16816f(bacc[0], a1, bf1[0], bf1[1]); w4Mma16816f(bacc[1], a1, bf1[2], bf1[3]);
        }
        int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int h = nt * 8 + tig * 2;
          PlS[h * 32 + lr0] = bacc[nt][0]; PlS[(h + 1) * 32 + lr0] = bacc[nt][1];
          PlS[h * 32 + lr1] = bacc[nt][2]; PlS[(h + 1) * 32 + lr1] = bacc[nt][3];
        }
      }
      __syncthreads();
      if (lane < numR) {
        for (int h = warp; h < plHeads; h += WARPS) {
          size_t gr;
          if (rowValidAndIdx(halfB * 32 + lane, gr)) pl[(size_t)h * rows + gr] = PlS[h * 32 + lane];
        }
      }
    }
  }
#endif
}

// ============================================================================
// Wave 21 Pillar 21.8: 1-Kernel Fused FP8 Atom FFN (C=128, I=256, 256 thr, 2 CTAs/SM, 36 KB, mma8f!)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
atomFfn8_128K(const half* __restrict__ tn, const F8* __restrict__ W1, const F8* __restrict__ W2,
              half* __restrict__ out, size_t rows, int I, float alpha1, float alpha2) {
#if W4_SM89
  constexpr int C = 128, R = 64, NTH = 256;
  extern __shared__ __align__(16) unsigned char smem[];  // 36864 B (32 KB 4-stage Ws + 4 KB Gs -> 2 CTAs/SM!)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * R;

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int u = tid + it * NTH;
    int r = u >> 4, c8 = (u & 15) << 3;
    size_t gr = row0 + (size_t)r;
    uint2 q2 = make_uint2(0u, 0u);
    if (gr < rows) {
      uint4 h8 = *reinterpret_cast<const uint4*>(tn + gr * C + c8);
      const half2* h2 = reinterpret_cast<const half2*>(&h8);
      float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]), f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
      q2.x = w4F4ToE4m3(f0.x, f0.y, f1.x, f1.y);
      q2.y = w4F4ToE4m3(f2.x, f2.y, f3.x, f3.y);
    }
    int kc = c8 >> 6, ck = c8 & 63;
    *reinterpret_cast<uint2*>(smem + kc * 4096 + w4Sw64b(r, ck)) = q2;
  }
  __syncthreads();

  uint32_t xa[4][4];
  const int aBase = w4Sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
#pragma unroll
  for (int kc = 0; kc < 2; ++kc) {
    w4Ldsm4(xa[2 * kc],     smem + kc * 4096 + aBase);
    w4Ldsm4(xa[2 * kc + 1], smem + kc * 4096 + (aBase ^ 32));
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  unsigned char* Gw = smem + 32768 + wm * 1024;
  const int wOff0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
  const int NTILES = I / 64, TOTAL_S = NTILES * 3;
  auto tilePtr = [&](int idx) -> const F8* {
    int it = idx / 3, rem = idx - it * 3;
    return rem < 2 ? (W1 + (size_t)(it * 2 + rem) * 8192) : (W2 + (size_t)it * 8192);
  };
  auto issueW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st) + wOff0;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(tilePtr(sIdx)) + tid * 16;
    w4CpAsync16(dst, src, true);
    w4CpAsync16(dst + 4096, src + 4096, true);
    w4CpCommit();
  };
  issueW(0, 0);
  if (TOTAL_S > 1) issueW(1, 1);
  if (TOTAL_S > 2) issueW(2, 2);

  float acc[8][4] = {};
  const int gBase = w4Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
  int sIdx = 0;
  for (int it = 0; it < NTILES; ++it) {
    float upG[4][4] = {}, upV[4][4] = {};
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      int st = sIdx & 3, rem = TOTAL_S - 1 - sIdx;
      if (rem >= 2)      w4CpWait<2>();
      else if (rem == 1) w4CpWait<1>();
      else               w4CpWait<0>();
      __syncthreads();
      if (sIdx + 3 < TOTAL_S) issueW(sIdx + 3, (sIdx + 3) & 3);
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int gnj = wn * 2 + j, vnj = 4 + wn * 2 + j;
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + gnj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + gnj * 1024);
        w4Mma8f(upG[2 * j],     xa[2 * kc],     bf0[0], bf0[1]);
        w4Mma8f(upG[2 * j + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w4Mma8f(upG[2 * j],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w4Mma8f(upG[2 * j + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
        w4Ldsm4(bf0, Bs + bBase + vnj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + vnj * 1024);
        w4Mma8f(upV[2 * j],     xa[2 * kc],     bf0[0], bf0[1]);
        w4Mma8f(upV[2 * j + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w4Mma8f(upV[2 * j],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w4Mma8f(upV[2 * j + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
      ++sIdx;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a0 = upG[j][0] * alpha1, b0 = upG[j][1] * alpha1;
      float a1 = upG[j][2] * alpha1, b1 = upG[j][3] * alpha1;
      int col = wn * 32 + j * 8 + tig * 2;
      *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col))     = w4F2ToE4m3(a0 * w4SigmH(a0) * (upV[j][0] * alpha1), b0 * w4SigmH(b0) * (upV[j][1] * alpha1));
      *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(a1 * w4SigmH(a1) * (upV[j][2] * alpha1), b1 * w4SigmH(b1) * (upV[j][3] * alpha1));
    }
    int st = sIdx & 3, rem = TOTAL_S - 1 - sIdx;
    if (rem >= 2)      w4CpWait<2>();
    else if (rem == 1) w4CpWait<1>();
    else               w4CpWait<0>();
    __syncthreads();
    if (sIdx + 3 < TOTAL_S) issueW(sIdx + 3, (sIdx + 3) & 3);
    uint32_t ga0[4], ga1[4];
    w4Ldsm4(ga0, Gw + gBase);
    w4Ldsm4(ga1, Gw + (gBase ^ 32));
    const unsigned char* Bs = Wst(st);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      int gnj = wn * 4 + nj;
      uint32_t bf0[4], bf1[4];
      w4Ldsm4(bf0, Bs + bBase + gnj * 1024);
      w4Ldsm4(bf1, Bs + (bBase ^ 32) + gnj * 1024);
      w4Mma8f(acc[2 * nj],     ga0, bf0[0], bf0[1]);
      w4Mma8f(acc[2 * nj + 1], ga0, bf0[2], bf0[3]);
      w4Mma8f(acc[2 * nj],     ga1, bf1[0], bf1[1]);
      w4Mma8f(acc[2 * nj + 1], ga1, bf1[2], bf1[3]);
    }
    ++sIdx;
  }
  __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 64;  // 8 * 2048 = 16384 B
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int col = j * 8 + tig * 2;
    *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = w4PackH2(acc[j][0] * alpha2, acc[j][1] * alpha2);
    *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = w4PackH2(acc[j][2] * alpha2, acc[j][3] * alpha2);
  }
  __syncwarp();
  const int cBase = wn * 64;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane;
    int lr = idx >> 3, c8 = (idx & 7) << 3;
    size_t gr = row0 + (size_t)(wm * 16 + lr);
    if (gr < rows) {
      *reinterpret_cast<uint4*>(out + gr * C + cBase + c8) = *reinterpret_cast<const uint4*>(Os + lr * 64 + c8);
    }
  }
#endif
}

// ============================================================================
// Blocked-Rectangle Fused Triangle Input 8-bit (for Structural Refiner triangleBlockedTN!)
// MODE: 1 = onlyB (skips t2 tiles, 20% less compute, half write DRAM), 2 = onlyAT2 (writes a + t2)
// ============================================================================
template <class PT, bool TR, int MODE>
__global__ void __launch_bounds__(128, 2)
triInFused8Rect_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                     const float* __restrict__ sc, const float* __restrict__ of,
                     const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                     int n, int i0, int j0, int wRow, int wCol, size_t cs, float alpha) {
#if W4_SM89
  constexpr int C = 384, R = 64, NTH = 128, NAB = 12, NT = (MODE == 1 ? 12 : 15);
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)wRow * wCol, row0 = (size_t)blockIdx.x * R;

  unsigned char* myXs = smem + warp * (16 * C);  // 24 KB
  float msk0 = 0.f, msk1 = 0.f;
  for (int lr = 0; lr < 16; ++lr) {
    size_t q = row0 + warp * 16 + lr;
    bool real = false; size_t pr = 0;
    if (q < pp) {
      unsigned u = (unsigned)q, li = u / (unsigned)wCol, lj = u - li * (unsigned)wCol;
      unsigned ii = (unsigned)i0 + li, jj = (unsigned)j0 + lj;
      if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
    }
    float mv = real ? (mask ? mask[pr] : 1.f) : 0.f;
    if (lr == g) msk0 = mv;
    if (lr == g + 8) msk1 = mv;
    float v[12], s = 0.f, ss = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w4Sw64b(lr, ck)) = w4F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
    }
  }
  __syncwarp();
  uint32_t xa[12][4];
  const int aLoc = w4Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w4Ldsm4(xa[2 * kc],     myXs + kc * 1024 + aLoc);
    w4Ldsm4(xa[2 * kc + 1], myXs + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  auto issueW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp) + (size_t)sIdx * 8192;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w4CpAsync16(dst + w4Sw64b(ln, lk), src + u * 16, true);
    }
    w4CpCommit();
  };
  constexpr int TOTAL_S = NT * 6;
  issueW(0, 0);
  issueW(1, 1);

  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
  for (int t = 0; t < NT; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc;
      w4CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w4CpCommit();
      const unsigned char* Bs = Wst(sIdx % 3);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + nj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w4Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w4Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w4Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w4Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < NAB) {
      // Per-warp Tbuf (32 channels x 16 rows = 512 B/warp -> 2 KB total, ZERO __syncthreads()!)
      F8* Tw = reinterpret_cast<F8*>(smem + 3 * 8192) + warp * (32 * 16);
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = h2 * 16 + j * 4 + tig;
          float2 p0 = __half22float2(w4AsH2(acc[h2 * 8 + j][0])),     p1 = __half22float2(w4AsH2(acc[h2 * 8 + j][1]));
          float2 q0 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][0])), q1 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][1]));
          if constexpr (MODE == 1) {
            Tw[chl * 16 + g]     = F8((p0.y * alpha) * w4SigmH(q0.y * alpha) * msk0);
            Tw[chl * 16 + g + 8] = F8((p1.y * alpha) * w4SigmH(q1.y * alpha) * msk1);
          } else {
            Tw[chl * 16 + g]     = F8((p0.x * alpha) * w4SigmH(q0.x * alpha) * msk0);
            Tw[chl * 16 + g + 8] = F8((p1.x * alpha) * w4SigmH(q1.x * alpha) * msk1);
          }
        }
      }
      __syncwarp();
      size_t q = row0 + warp * 16;
      if (q < cs) {
        F8* dstBuf = (MODE == 1) ? b : a;
        *reinterpret_cast<uint4*>(dstBuf + (size_t)(t * 32 + lane) * cs + q) = *reinterpret_cast<const uint4*>(Tw + lane * 16);
      }
      __syncwarp();
    } else if constexpr (MODE == 2) {
      F8* Os = reinterpret_cast<F8*>(smem + 3 * 8192) + warp * 16 * 128;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w4AsH2(acc[j][0])), f1 = __half22float2(w4AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 128 + col)       = w4F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 128 + col) = w4F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
      __syncwarp();
      const int cBase = (t - NAB) * 128;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane, lr = idx >> 3, c16 = (idx & 7) << 4;
        size_t q = row0 + warp * 16 + lr;
        if (q < pp) {
          size_t dstRow = q;
          if constexpr (TR) {
            unsigned u = (unsigned)q, li = u / (unsigned)wCol, lj = u - li * (unsigned)wCol;
            dstRow = (size_t)lj * (unsigned)wRow + li;
          }
          *reinterpret_cast<uint4*>(t2 + dstRow * C + cBase + c16) = *reinterpret_cast<const uint4*>(Os + lr * 128 + c16);
        }
      }
      __syncwarp();
    }
  }
  w4CpWait<0>();
#endif
}

// ============================================================================
// 1-Kernel Fused Triangle Input 8-bit & 16-bit (eliminates lnPlane + X DRAM!)
// ============================================================================
template <class PT, bool TR>
__global__ void __launch_bounds__(128, 2)
triInFused8_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                 const float* __restrict__ sc, const float* __restrict__ of,
                 const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                 int n, int np, size_t cs, float alpha) {
#if W4_SM89
  constexpr int C = 384, R = 64, NTH = 128, NAB = 12, NT = 15, LDT = 80;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * np, row0 = (size_t)blockIdx.x * R;

  unsigned char* myXs = smem + warp * (16 * C);  // 4 * 6 KB = 24 KB
  float msk0 = 0.f, msk1 = 0.f;
  for (int lr = 0; lr < 16; ++lr) {
    size_t q = row0 + warp * 16 + lr;
    bool real = false; size_t pr = 0;
    if (q < pp) {
      unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
      if (i < (unsigned)n && j < (unsigned)n) { real = true; pr = TR ? ((size_t)j * n + i) : ((size_t)i * n + j); }
    }
    float mv = real ? (mask ? mask[pr] : 1.f) : 0.f;
    if (lr == g) msk0 = mv;
    if (lr == g + 8) msk1 = mv;
    float v[12], s = 0.f, ss = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w4Sw64b(lr, ck)) = w4F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
    }
  }
  __syncwarp();
  uint32_t xa[12][4];
  const int aLoc = w4Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w4Ldsm4(xa[2 * kc],     myXs + kc * 1024 + aLoc);
    w4Ldsm4(xa[2 * kc + 1], myXs + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  F8* Ta = reinterpret_cast<F8*>(smem + 3 * 8192);
  F8* Tb = Ta + 32 * LDT;
  auto issueW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp) + (size_t)sIdx * 8192;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w4CpAsync16(dst + w4Sw64b(ln, lk), src + u * 16, true);
    }
    w4CpCommit();
  };
  constexpr int TOTAL_S = NT * 6;
  issueW(0, 0);
  issueW(1, 1);

  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
  for (int t = 0; t < NT; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc;
      w4CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w4CpCommit();
      const unsigned char* Bs = Wst(sIdx % 3);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + nj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w4Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w4Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w4Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w4Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < NAB) {
      int r0 = warp * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = h2 * 16 + j * 4 + tig;
          float2 p0 = __half22float2(w4AsH2(acc[h2 * 8 + j][0])),     p1 = __half22float2(w4AsH2(acc[h2 * 8 + j][1]));
          float2 q0 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][0])), q1 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][1]));
          Ta[chl * LDT + r0] = F8((p0.x * alpha) * w4SigmH(q0.x * alpha) * msk0);
          Tb[chl * LDT + r0] = F8((p0.y * alpha) * w4SigmH(q0.y * alpha) * msk0);
          Ta[chl * LDT + r1] = F8((p1.x * alpha) * w4SigmH(q1.x * alpha) * msk1);
          Tb[chl * LDT + r1] = F8((p1.y * alpha) * w4SigmH(q1.y * alpha) * msk1);
        }
      }
      __syncthreads();
      int chl = tid >> 2, rOff = (tid & 3) * 16;
      size_t q = row0 + rOff;
      if (q < cs) {
        size_t at = (size_t)(t * 32 + chl) * cs + q;
        *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + rOff);
        *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + rOff);
      }
      __syncthreads();
    } else {
      F8* Os = Ta + warp * 16 * 128;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w4AsH2(acc[j][0])), f1 = __half22float2(w4AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 128 + col)       = w4F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 128 + col) = w4F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
      __syncwarp();
      const int cBase = (t - NAB) * 128;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 3, c16 = (idx & 7) << 4;
        size_t q = row0 + warp * 16 + lr;
        if (q < pp) {
          size_t dstRow = q;
          if constexpr (TR) {
            unsigned u = (unsigned)q, iq = u / (unsigned)np;
            dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
          }
          *reinterpret_cast<uint4*>(t2 + dstRow * C + cBase + c16) = *reinterpret_cast<const uint4*>(Os + lr * 128 + c16);
        }
      }
      __syncwarp();
    }
  }
  w4CpWait<0>();
#endif
}

template <class PT, bool TR>
__global__ void __launch_bounds__(128, 2)
triInFusedH16_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                   const float* __restrict__ sc, const float* __restrict__ of,
                   const half* __restrict__ Wp, __nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b,
                   half* __restrict__ t2, int n, int np, size_t cs) {
  constexpr int C = 384, R = 64, NTH = 128, NAB = 12, NT = 15, LDT = 72;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * np, row0 = (size_t)blockIdx.x * R;

  uint32_t xa[24][4];
  const int l4 = lane >> 4, aLoc = w4Sw32h(lane & 15, l4 << 3);
  half* myXs = reinterpret_cast<half*>(smem) + warp * (16 * C);  // 48 KB
  float msk0 = 0.f, msk1 = 0.f;
  for (int lr = 0; lr < 16; ++lr) {
    size_t q = row0 + warp * 16 + lr;
    bool real = false; size_t pr = 0;
    if (q < pp) {
      unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
      if (i < (unsigned)n && j < (unsigned)n) { real = true; pr = TR ? ((size_t)j * n + i) : ((size_t)i * n + j); }
    }
    float mv = real ? (mask ? mask[pr] : 1.f) : 0.f;
    if (lr == g) msk0 = mv;
    if (lr == g + 8) msk1 = mv;
    float v[12], s = 0.f, ss = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      int kc = c >> 5, ck = c & 31;
      uint2 h4;
      h4.x = w4PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
      h4.y = w4PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
      *reinterpret_cast<uint2*>(myXs + kc * 512 + w4Sw32h(lr, ck)) = h4;
    }
  }
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < 12; ++kc) {
    w4Ldsm4(xa[2 * kc],     myXs + kc * 512 + aLoc);
    w4Ldsm4(xa[2 * kc + 1], myXs + kc * 512 + (aLoc ^ 16));
  }
  __syncthreads();

  auto Wst = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + 3 * 8192);
  __nv_bfloat16* Tb = Ta + 32 * LDT;
  auto issueW = [&](int sIdx, int st) {
    half* dst = Wst(st);
    const half* src = Wp + (size_t)sIdx * 4096;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int k = u >> 4, c = (u & 15) << 3;
      w4CpAsync16(dst + w4Sw128h(k, c), src + u * 8, true);
    }
    w4CpCommit();
  };
  constexpr int TOTAL_S = NT * 12;
  issueW(0, 0);
  issueW(1, 1);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
  for (int t = 0; t < NT; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
      int sIdx = t * 12 + kc;
      w4CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w4CpCommit();
      const half* Bs = Wst(sIdx % 3);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w4Ldsm4t(bf0, Bs + (bBase0 ^ (nj * 16)));
        w4Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (nj * 16)));
        w4Mma16816h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w4Mma16816h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w4Mma16816h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w4Mma16816h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < NAB) {
      int r0 = warp * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = h2 * 16 + j * 4 + tig;
          float2 p0 = __half22float2(w4AsH2(acc[h2 * 8 + j][0])),     p1 = __half22float2(w4AsH2(acc[h2 * 8 + j][1]));
          float2 q0 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][0])), q1 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][1]));
          Ta[chl * LDT + r0] = __float2bfloat16(p0.x * w4SigmH(q0.x) * msk0);
          Tb[chl * LDT + r0] = __float2bfloat16(p0.y * w4SigmH(q0.y) * msk0);
          Ta[chl * LDT + r1] = __float2bfloat16(p1.x * w4SigmH(q1.x) * msk1);
          Tb[chl * LDT + r1] = __float2bfloat16(p1.y * w4SigmH(q1.y) * msk1);
        }
      }
      __syncthreads();
#pragma unroll
      for (int u = tid; u < 32 * 8; u += NTH) {
        int chl = u >> 3, rOff = (u & 7) * 8;
        size_t q = row0 + rOff;
        if (q < cs) {
          size_t at = (size_t)(t * 32 + chl) * cs + q;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + rOff);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + rOff);
        }
      }
      __syncthreads();
    } else {
      half* Os = reinterpret_cast<half*>(Ta) + warp * 16 * 128;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * 128 + col)       = acc[j][0];
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * 128 + col) = acc[j][1];
      }
      __syncwarp();
      const int cBase = (t - NAB) * 128;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 4, c8 = (idx & 15) << 3;
        size_t q = row0 + warp * 16 + lr;
        if (q < pp) {
          size_t dstRow = q;
          if constexpr (TR) {
            unsigned u = (unsigned)q, iq = u / (unsigned)np;
            dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
          }
          *reinterpret_cast<uint4*>(t2 + dstRow * C + cBase + c8) = *reinterpret_cast<const uint4*>(Os + lr * 128 + c8);
        }
      }
      __syncwarp();
    }
  }
  w4CpWait<0>();
}

// ============================================================================
// Core 2-stage FP8 & 3-stage H16 GEMMs (for trColAdd & Diffusion GEMMs!)
// ============================================================================
template <int K, bool STREAM_X = false>
__device__ __forceinline__ void w4Gemm8Main(const F8* __restrict__ X, const F8* __restrict__ Wt,
                                            size_t row0, size_t rows, unsigned char* smem,
                                            uint32_t (&acc)[4][8][2]) {
#if W4_SM89
  constexpr int KC = K / 64;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  auto As = [&](int s) { return smem + s * W4_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w4Sw64b(r_t, c_t);
  const int ar = wm * 64 + (lane & 15);
  const int aBase = w4Sw64b(ar, (lane >> 4) << 4);
  const int bn = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn, ((lane >> 3) & 1) << 4);
  const unsigned char* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    size_t q = row0 + r_t + 32 * i;
    okA[i] = q < rows;
    sA[i] = reinterpret_cast<const unsigned char*>(X) + (okA[i] ? q : (size_t)0) * K + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wt) + r_t * 64 + c_t;
  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
      if constexpr (STREAM_X) {
        const uint64_t pol = w4PolicyEvictFirst();
#pragma unroll
        for (int i = 0; i < 4; ++i) w4CpAsync16First(A + dAB + i * 2048, sA[i] + kc * 64, okA[i], pol);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) w4CpAsync16(A + dAB + i * 2048, sA[i] + kc * 64, okA[i]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) w4CpAsync16(B + dAB + i * 2048, sB + (size_t)kc * 8192 + i * 2048, true);
    }
    w4CpCommit();
  };
  issue(0);
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const unsigned char *A = As(st), *B = Bs(st);
    const unsigned char *a0 = A + (aBase ^ (ks_ * 32)), *b0 = B + (bBase ^ (ks_ * 32));
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) w4Ldsm4(af[buf][mi], a0 + mi * 1024);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) w4Ldsm4(bf[buf][nj], b0 + nj * 1024);
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        w4Mma8h(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        w4Mma8h(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  w4CpWait<0>(); __syncthreads();
  issue(1); load(0, 0, 0);
  if constexpr (KC <= 12) {
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      load(1, kc & 1, 1); mmas(0);
      if (kc + 1 < KC) { w4CpWait<0>(); __syncthreads(); issue(kc + 2); load(0, (kc + 1) & 1, 0); }
      mmas(1);
    }
  } else {
#pragma unroll 2
    for (int kc = 0; kc < KC; ++kc) {
      load(1, kc & 1, 1); mmas(0);
      if (kc + 1 < KC) { w4CpWait<0>(); __syncthreads(); issue(kc + 2); load(0, (kc + 1) & 1, 0); }
      mmas(1);
    }
  }
  w4CpWait<0>();
#endif
}

template <int K>
__device__ __forceinline__ void w4GemmH16Main(const half* __restrict__ X, const half* __restrict__ Wt,
                                              size_t row0, size_t rows, unsigned char* smem,
                                              uint32_t (&acc)[4][8][2]) {
  constexpr int KC = K / 32;
  static_assert(KC % 3 == 0, "KC multiple of 3");
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * W4_STAGE_BYTES); };
  auto Bs = [&](int s) { return As(s) + 128 * 32; };
  const int l4 = lane >> 4, ar = wm * 64 + (lane & 15), kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int aBase = w4Sw32h(ar, l4 << 3);
  const int bBase = kl * 128 + wn * 64 + ((l4 ^ (lane & 7)) << 3);
  const int dA = w4Sw32h(tid >> 2, (tid & 3) * 8);
  const int dB = w4Sw128h(tid >> 4, (tid & 15) * 8);
  const half* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    size_t q = row0 + (tid >> 2) + 32 * i;
    okA[i] = q < rows;
    sA[i] = X + (okA[i] ? q : (size_t)0) * K + (tid & 3) * 8;
  }
  const half* sB = Wt + (size_t)(tid >> 4) * 128 + (tid & 15) * 8;
  auto issue = [&](int kc, int st) {
    if (kc < KC) {
      half *A = As(st), *B = Bs(st);
#pragma unroll
      for (int i = 0; i < 4; ++i) w4CpAsync16(A + dA + i * 1024, sA[i] + kc * 32, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) w4CpAsync16(B + dB + i * 1024, sB + (size_t)kc * 4096 + i * 1024, true);
    }
    w4CpCommit();
  };
  issue(0, 0); issue(1, 1);
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const half *A = As(st), *B = Bs(st);
    const half *a0 = A + (aBase ^ (ks_ * 16)), *b0 = B + ks_ * 2048;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) w4Ldsm4(af[buf][mi], a0 + mi * 512);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) w4Ldsm4t(bf[buf][nj], b0 + (bBase ^ (nj * 16)));
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        w4Mma16816h(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        w4Mma16816h(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  w4CpWait<1>(); __syncthreads();
  issue(2, 2); load(0, 0, 0);
  for (int kc0 = 0; kc0 < KC; kc0 += 3) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      int kc = kc0 + d;
      load(1, d, 1); mmas(0);
      if (kc + 1 < KC) { w4CpWait<1>(); __syncthreads(); issue(kc + 3, d); load(0, (d + 1) % 3, 0); }
      mmas(1);
    }
  }
  w4CpWait<0>();
}

// Chunked transposed column residual add for gridAttn8_384 when tr==true and R < n!
template <int K, class PT>
__global__ void __launch_bounds__(128, 3)
gemmAddPair8TrColK(const F8* __restrict__ X8, const F8* __restrict__ Wp, float* __restrict__ pair,
                   int n, size_t r0, size_t chunkRows, int C, float alpha) {
#if W4_SM89
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = C / 128;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t totalRows = chunkRows * n;
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  w4Gemm8Main<K>(X8, Wp + (size_t)t * K * 128, row0, totalRows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 64;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0l = mi * 16 + g, r1l = r0l + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + r0l * 64 + col) = acc[mi][j][0];
      *reinterpret_cast<uint32_t*>(Os + r1l * 64 + col) = acc[mi][j][1];
    }
  }
  __syncwarp();
  const int cBase = t * 128 + wn * 64;
#pragma unroll
  for (int it = 0; it < 16; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 3, c8 = (idx & 7) << 3;
    size_t gr = row0 + wm * 64 + r;
    if (gr >= totalRows) continue;
    size_t localCol = gr / (size_t)n, pos = gr - localCol * (size_t)n;
    size_t dstRow = pos * (size_t)n + (r0 + localCol);
    uint4 ah = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
    w4AddPair8<PT>(pair, dstRow, cBase + c8, C, ah, alpha);
  }
#endif
}

// ============================================================================
// Upgraded Flash8 V2 (sw64h B, BQ=128 RR=3 194 TF for n>256, BQ=64 RR=3 191 TF for n<=256)
// ============================================================================
template <int WARPS, int MT, int RR, int MINB, bool SPEC>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flash8PreQV2K(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
              const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
              F8* __restrict__ out8, int n, int NK, int heads, size_t rows,
              size_t outRowStride, size_t outPosStride) {
#if W4_SM89
  constexpr int D = 32, BK = 64, BQ = 16 * MT * WARPS, NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr int KSTR = BK * D, VSTR = D * BK, KV = KSTR + VSTR, BSTR = BQ * BK * 2, STAGE = RR * KV + BSTR;
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const size_t perHead = (rows + RR - 1) / RR;
  const int bh = (int)blockIdx.y, h = (int)(bh / perHead);
  const size_t rBase = (size_t)(bh % perHead) * RR;
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const size_t rl = rBase + rw;
  const bool live = rl < rows;

  auto Kst = [&](int s) { return smem + s * STAGE + rw * KV; };
  auto Vst = [&](int s) { return Kst(s) + KSTR; };
  auto Bst = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE + RR * KV); };
  auto kOff = [](int key, int c16) { return key * D + ((c16 ^ ((key >> 2) & 1)) << 4); };
  auto vOff = [](int dim, int k16) { return dim * BK + ((k16 ^ ((dim >> 1) & 3)) << 4); };

  const uint8_t* kRow = reinterpret_cast<const uint8_t*>(K8) + (live ? rl : (size_t)0) * n * W + h * D;
  const uint8_t* vtRow = reinterpret_cast<const uint8_t*>(Vt8) + ((live ? rl : (size_t)0) * W + h * D) * (size_t)NK;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto issue = [&](int j0, int st) {
    uint8_t* Ks = Kst(st); uint8_t* Vs = Vst(st); half* Bs = Bst(st);
#pragma unroll
    for (int u = tloc; u < BK * 2; u += NTR) {
      int lk = u >> 1, c16 = u & 1, pos = j0 + lk;
      bool ok = live && pos < n;
      w4CpAsync16(Ks + kOff(lk, c16), ok ? kRow + (size_t)pos * W + (c16 << 4) : kRow, ok);
    }
#pragma unroll
    for (int u = tloc; u < D * (BK / 16); u += NTR) {
      int dim = u / (BK / 16), k16 = u % (BK / 16);
      w4CpAsync16(Vs + vOff(dim, k16), live ? vtRow + (size_t)dim * NK + j0 + (k16 << 4) : vtRow, live);
    }
#pragma unroll
    for (int u = tid; u < BQ * (BK / 8); u += NT) {
      int qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      w4CpAsync16(Bs + w4Sw64h(qi, c), ok ? biasHead + (size_t)i * biasStride + j0 + c : bias, ok);
    }
    w4CpCommit();
  };

  issue(0, 0);
  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + (live ? rl : (size_t)0) * n * W + h * D;
  auto q4 = [&](int i, int e) -> uint32_t {
    if (!live || i >= n) return 0u;
    return *reinterpret_cast<const uint32_t*>(qBase + (size_t)i * W + e);
  };
  uint32_t qa[MT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    qa[mt][0] = q4(i0, 4 * tig);      qa[mt][1] = q4(i1, 4 * tig);
    qa[mt][2] = q4(i0, 16 + 4 * tig); qa[mt][3] = q4(i1, 16 + 4 * tig);
  }

  float o[MT][4][4] = {}, lsum[MT][4] = {};
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;
  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issue((tile + 1) * BK, st ^ 1); w4CpWait<1>(); } else w4CpWait<0>();
    __syncthreads();
    const uint8_t* Ks = Kst(st); const uint8_t* Vs = Vst(st); const half* Bs = Bst(st);
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int bRow = warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4]; w4Ldsm4(r4, Bs + w4Sw64h(bRow, nt * 8 + bCol));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
      if (tile == tiles - 1)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          int jg = tile * BK + nt * 8 + tig * 2;
          if (jg >= n)     { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t kb[4];
      int qm = lane >> 3, key = nt * 8 + (qm >> 1) * 8 + (lane & 7);
      w4Ldsm4(kb, Ks + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { w4Mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]); w4Mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]); }
    }
    __half2 hn[MT][2];
    float t0_[MT], t1_[MT];
    bool over = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = w4AsH2(sh[mt][0][0]), x1 = w4AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, w4AsH2(sh[mt][nt][0])); x1 = __hmax2(x1, w4AsH2(sh[mt][nt][1])); }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      if constexpr (SPEC) over |= t0_[mt] > mx[mt][0] + 0.7f || t1_[mt] > mx[mt][1] + 0.7f;
    }
    bool full = (!SPEC) || (tile == 0) || __any_sync(~0u, over);
    if (full) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
        float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
        mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
        lsum[mt][0] *= c0; lsum[mt][1] *= c0; lsum[mt][2] *= c1; lsum[mt][3] *= c1;
        hn[mt][0] = __float2half2_rn(n0 - 8.f); hn[mt][1] = __float2half2_rn(n1 - 8.f);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0] - 8.f); hn[mt][1] = __float2half2_rn(mx[mt][1] - 8.f); }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        auto e = [&](int nt, int hr) { return w4E4m3x2h(w4Ex2h2(w4AsU32(__hsub2(w4AsH2(sh[mt][nt][hr]), hn[mt][hr])))); };
        pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
        pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
        pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        w4Mma8f(lsum[mt], pa[mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        w4Ldsm4(vb, Vs + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { w4Mma8f(o[mt][et], pa[mt], vb[0], vb[1]); w4Mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]); }
      }
    }
    __syncthreads();
  }
  const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + (live ? rl : (size_t)0) * n * W + h * D;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][2];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      int e = et * 8 + tig * 2;
      if (live && i0 < n) {
        __nv_fp8x2_e4m3 ge; ge.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(gBase + (size_t)i0 * W + e);
        float2 a = float2(ge);
        *reinterpret_cast<unsigned short*>(out8 + rl * outRowStride + (size_t)i0 * outPosStride + h * D + e) =
          w4F2ToE4m3(o[mt][et][0] * inv0 * w4SigmH(a.x), o[mt][et][1] * inv0 * w4SigmH(a.y));
      }
      if (live && i1 < n) {
        __nv_fp8x2_e4m3 ge; ge.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(gBase + (size_t)i1 * W + e);
        float2 a = float2(ge);
        *reinterpret_cast<unsigned short*>(out8 + rl * outRowStride + (size_t)i1 * outPosStride + h * D + e) =
          w4F2ToE4m3(o[mt][et][2] * inv1 * w4SigmH(a.x), o[mt][et][3] * inv1 * w4SigmH(a.y));
      }
    }
  }
#endif
}

// ============================================================================
// Upgraded 16-bit Grid Attention D=32 (BK=64 sw64h, 48 KB = 2 blks/SM, sw=-1, FP32 accum -> 158 TF!)
// ============================================================================
template <class OT>
__global__ void __launch_bounds__(128, 2)
flash16_D32_GridK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                  OT* __restrict__ out, int n, int heads, size_t rows, float qScaleLog2e,
                  const float* __restrict__ qBias, size_t outRowStride, size_t outPosStride, int sw) {
  constexpr int D = 32, MT = 2, BK = 64, RR = 2, BQ = 64, NT = 128, NTR = 64;
  constexpr int KVH = 2 * BK * D, BH = BQ * BK, STAGEH = RR * KVH + BH;  // 2 * STAGE = 49152 B = 48 KB!
  extern __shared__ __align__(16) unsigned char smemRaw[];
  half* smem = reinterpret_cast<half*>(smemRaw);
  const int W = heads * D, W4 = 4 * W;
  const size_t perHead = (rows + RR - 1) / RR;
  unsigned bh = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, grp = r / ((unsigned)sw * nq), w = r % ((unsigned)sw * nq);
    const unsigned left = ph - grp * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    bh = (L / phb) * ph + grp * (unsigned)sw + w % gsz;
    qt = w / gsz;
  } else if (sw < 0) {
    bh = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
  }
  const int q0 = (int)qt * BQ;
  const int h = (int)(bh / (unsigned)perHead);
  const size_t rBase = (size_t)(bh % (unsigned)perHead) * RR;
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const size_t rl = rBase + rw;
  const bool live = rl < rows;
  const half* base = qkvg + (live ? rl : (size_t)0) * n * W4 + h * D;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto Kst = [&](int s) { return smem + s * STAGEH + rw * KVH; };
  auto Vst = [&](int s) { return Kst(s) + BK * D; };
  auto Bst = [&](int s) { return smem + s * STAGEH + RR * KVH; };

  constexpr int KV_PER = 4, B_PER = 4;  // 256/64 = 4, 512/128 = 4 (exact multiples!)
  const half* kvCur[KV_PER]; int kvOff[KV_PER], kvJ[KV_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    int u = k * NTR + tloc, jj = u >> 2, c = (u & 3) << 3;
    kvJ[k] = jj; kvOff[k] = w4Sw32h(jj, c);
    kvCur[k] = base + (size_t)jj * W4 + W + c;
  }
  const half* bCur[B_PER]; int bSmem[B_PER], bC[B_PER]; bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    int u = k * NT + tid, qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
    bRow[k] = i < n; bC[k] = c; bSmem[k] = w4Sw64h(qi, c);
    bCur[k] = biasHead + (size_t)(bRow[k] ? i : 0) * biasStride + c;
  }
  const size_t kvStep = (size_t)BK * W4;
  auto issue = [&](int j0, int st) {
    half *Ks = Kst(st), *Vs = Vst(st), *Bs = Bst(st);
    if (j0 + BK <= n) {
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        w4CpAsync16(Ks + kvOff[k], kvCur[k], live);
        w4CpAsync16(Vs + kvOff[k], kvCur[k] + W, live);
        kvCur[k] += kvStep;
      }
#pragma unroll
      for (int k = 0; k < B_PER; ++k) {
        w4CpAsync16(Bs + bSmem[k], bRow[k] ? bCur[k] : biasHead, bRow[k]);
        bCur[k] += BK;
      }
      w4CpCommit(); return;
    }
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      bool ok = live && j0 + kvJ[k] < n;
      w4CpAsync16(Ks + kvOff[k], ok ? kvCur[k] : base, ok);
      w4CpAsync16(Vs + kvOff[k], (ok ? kvCur[k] : base) + W, ok);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      bool ok = bRow[k] && j0 + bC[k] < n;
      w4CpAsync16(Bs + bSmem[k], ok ? bCur[k] : biasHead, ok);
    }
    w4CpCommit();
  };

  issue(0, 0);
  auto q2 = [&](int i, int e) -> uint32_t {
    if (!live || i >= n) return 0u;
    float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * W4 + e));
    if (qBias) { f.x += __ldg(qBias + h * D + e); f.y += __ldg(qBias + h * D + e + 1); }
    return w4PackH2(f.x * qScaleLog2e, f.y * qScaleLog2e);
  };
  uint32_t qa[MT][2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int e = ks * 16 + tig * 2;
      qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i1, e);
      qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i1, e + 8);
    }
  }
  float o[MT][4][4] = {};
  float mx[MT][2], l0[MT] = {}, l1[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;
  const int vk = ((lane >> 3) & 1) * 8 + (lane & 7), vc = (lane >> 4) * 8;
  const uint32_t ONES_H2 = 0x3C003C00u;

  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issue((tile + 1) * BK, st ^ 1); w4CpWait<1>(); } else w4CpWait<0>();
    __syncthreads();
    const half *Ks = Kst(st), *Vs = Vst(st), *Bs = Bst(st);
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int bRow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4]; w4Ldsm4(r4, Bs + w4Sw64h(bRow, nt * 8 + bCol));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
      if (tile == tiles - 1)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          int jg = tile * BK + nt * 8 + tig * 2;
          if (jg >= n)     { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
    uint32_t kb[2][4];
    w4Ldsm4(kb[0], Ks + w4Sw32h(lane & 7, (lane >> 3) * 8));
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int cur = nt & 1;
      if (nt + 1 < 8) w4Ldsm4(kb[cur ^ 1], Ks + w4Sw32h((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        w4Mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        w4Mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }
    float t0_[MT], t1_[MT];
    bool over = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = w4AsH2(sh[mt][0][0]), x1 = w4AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, w4AsH2(sh[mt][nt][0])); x1 = __hmax2(x1, w4AsH2(sh[mt][nt][1])); }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      over |= t0_[mt] > mx[mt][0] + 8.f || t1_[mt] > mx[mt][1] + 8.f;
    }
    __half2 hn[MT][2];
    if (tile == 0 || __any_sync(~0u, over)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (tile == 0) {
          mx[mt][0] = __half2float(__float2half(t0)); mx[mt][1] = __half2float(__float2half(t1));
        } else {
          float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
          float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
          mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          l0[mt] *= c0; l1[mt] *= c1;
        }
        hn[mt][0] = __float2half2_rn(mx[mt][0]); hn[mt][1] = __float2half2_rn(mx[mt][1]);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0]); hn[mt][1] = __float2half2_rn(mx[mt][1]); }
    }
    uint32_t vb[2][4];
    w4Ldsm4t(vb[0], Vs + w4Sw32h(vk, vc));
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        pa[mt][0] = w4Ex2h2(w4AsU32(__hsub2(w4AsH2(sh[mt][2 * t][0]),     hn[mt][0])));
        pa[mt][1] = w4Ex2h2(w4AsU32(__hsub2(w4AsH2(sh[mt][2 * t][1]),     hn[mt][1])));
        pa[mt][2] = w4Ex2h2(w4AsU32(__hsub2(w4AsH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
        pa[mt][3] = w4Ex2h2(w4AsU32(__hsub2(w4AsH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
        float ls[4] = { l0[mt], 0.f, l1[mt], 0.f };
        w4Mma16816f(ls, pa[mt], ONES_H2, ONES_H2);
        l0[mt] = ls[0]; l1[mt] = ls[2];
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        int cur = (t * 2 + (et >> 1)) & 1;
        if (et + 2 < 4) w4Ldsm4t(vb[cur ^ 1], Vs + w4Sw32h(t * 16 + vk, (et + 2) * 8 + vc));
        else if (t + 1 < 4) w4Ldsm4t(vb[cur ^ 1], Vs + w4Sw32h((t + 1) * 16 + vk, vc));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          w4Mma16816f(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
          w4Mma16816f(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
    }
    __syncthreads();
  }
  OT* Ys = reinterpret_cast<OT*>(smem) + (size_t)(tid >> 5) * 32 * 40;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
    float inv0 = 1.f / l0[mt], inv1 = 1.f / l1[mt];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      int e = et * 8 + tig * 2;
      float2 a = (live && i0 < n) ? __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i0 * W4 + 3 * W + e)) : make_float2(0.f, 0.f);
      float2 b = (live && i1 < n) ? __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i1 * W4 + 3 * W + e)) : make_float2(0.f, 0.f);
      auto cv = [](float x, float y) {
        if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
        else return __floats2bfloat162_rn(x, y);
      };
      using OT2 = decltype(cv(0.f, 0.f));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g) * 40 + e)     = cv(o[mt][et][0] * inv0 * w4SigmH(a.x), o[mt][et][1] * inv0 * w4SigmH(a.y));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g + 8) * 40 + e) = cv(o[mt][et][2] * inv1 * w4SigmH(b.x), o[mt][et][3] * inv1 * w4SigmH(b.y));
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 32; r0 += 8) {
    int r = r0 + (lane >> 2), c = (lane & 3) << 3;
    int i = q0 + warp * 32 + r;
    if (live && i < n)
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c) =
        *reinterpret_cast<const uint4*>(Ys + r * 40 + c);
  }
}

// ============================================================================
// Diffusion High-Throughput GEMMs (310 TF H16 & 625 TF FP8) + Fused SwiGLU
// ============================================================================
__global__ void __launch_bounds__(256, 6)
quantHalfToF8K(const half* __restrict__ in, F8* __restrict__ out, size_t count8, float scale) {
#if W4_SM89
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count8) return;
  uint4 w = *reinterpret_cast<const uint4*>(in + i * 8);
  const half2* h = reinterpret_cast<const half2*>(&w);
  float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), d = __half22float2(h[3]);
  uint2 o;
  o.x = w4F4ToE4m3(a.x * scale, a.y * scale, b.x * scale, b.y * scale);
  o.y = w4F4ToE4m3(c.x * scale, c.y * scale, d.x * scale, d.y * scale);
  *reinterpret_cast<uint2*>(out + i * 8) = o;
#endif
}

template <int K>
__global__ void __launch_bounds__(128, 2)
diffGemmH16K(const half* __restrict__ X, const half* __restrict__ Wp, half* __restrict__ Y,
             size_t rows, int N, float alpha) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = N / 128;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  w4GemmH16Main<K>(X, Wp + (size_t)t * K * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 64;
  if (alpha == 1.f) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + r0 * 64 + col) = acc[mi][j][0];
        *reinterpret_cast<uint32_t*>(Os + r1 * 64 + col) = acc[mi][j][1];
      }
    }
  } else {
    const __half2 ah = __float2half2_rn(alpha);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + r0 * 64 + col) = w4AsU32(__hmul2(w4AsH2(acc[mi][j][0]), ah));
        *reinterpret_cast<uint32_t*>(Os + r1 * 64 + col) = w4AsU32(__hmul2(w4AsH2(acc[mi][j][1]), ah));
      }
    }
  }
  __syncwarp();
  const int cBase = t * 128 + wn * 64;
#pragma unroll
  for (int it = 0; it < 16; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 3, c8 = (idx & 7) << 3;
    size_t gr = row0 + wm * 64 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(Y + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
  }
}

template <int K>
__global__ void __launch_bounds__(256, 3)
diffGemm8_256K(const F8* __restrict__ X8, const F8* __restrict__ Wp, half* __restrict__ Y,
               size_t rows, int N, float alpha) {
#if W4_SM89
  constexpr int KC = K / 64;
  extern __shared__ __align__(16) unsigned char smem[];  // 32768 B -> 3 CTAs/SM = 24 warps/SM!
  const int NT = N / 128;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  auto As = [&](int s) { return smem + s * W4_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w4Sw64b(r_t, c_t);
  const int aBase = w4Sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w4Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  const unsigned char* sA[2]; bool okA[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    size_t q = row0 + (size_t)(r_t + 64 * i);
    okA[i] = q < rows;
    sA[i] = reinterpret_cast<const unsigned char*>(X8) + (okA[i] ? q : (size_t)0) * K + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wp + (size_t)t * K * 128) + r_t * 64 + c_t;
  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
      w4CpAsync16(A + dAB,        sA[0] + kc * 64, okA[0]);
      w4CpAsync16(A + dAB + 4096, sA[1] + kc * 64, okA[1]);
      w4CpAsync16(B + dAB,        sB + (size_t)kc * 8192,        true);
      w4CpAsync16(B + dAB + 4096, sB + (size_t)kc * 8192 + 4096, true);
    }
    w4CpCommit();
  };
  issue(0);
  uint32_t acc[2][8][2] = {};
#pragma unroll 1
  for (int kc = 0; kc < KC; ++kc) {
    int st = kc & 1;
    w4CpWait<0>();
    __syncthreads();
    if (kc + 1 < KC) issue(kc + 1);
    const unsigned char *A = As(st), *B = Bs(st);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const unsigned char *a0 = A + (aBase ^ (ks * 32)), *b0 = B + (bBase ^ (ks * 32));
      uint32_t af[2][4];
      w4Ldsm4(af[0], a0);
      w4Ldsm4(af[1], a0 + 1024);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf[4];
        w4Ldsm4(bf, b0 + nj * 1024);
        w4Mma8h(acc[0][2 * nj],     af[0], bf[0], bf[1]);
        w4Mma8h(acc[0][2 * nj + 1], af[0], bf[2], bf[3]);
        w4Mma8h(acc[1][2 * nj],     af[1], bf[0], bf[1]);
        w4Mma8h(acc[1][2 * nj + 1], af[1], bf[2], bf[3]);
      }
    }
  }
  __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 64;  // 8 * 2048 = 16384 B <= 32768 B
  const __half2 ah = __float2half2_rn(alpha);
  const int cBase = t * 128 + wn * 64;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = w4AsU32(__hmul2(w4AsH2(acc[mi][j][0]), ah));
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = w4AsU32(__hmul2(w4AsH2(acc[mi][j][1]), ah));
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 3, c8 = (idx & 7) << 3;
      size_t gr = row0 + (size_t)(wm * 32 + mi * 16 + r);
      if (gr < rows) {
        *reinterpret_cast<uint4*>(Y + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
      }
    }
    __syncwarp();
  }
#endif
}

// ============================================================================
// Wave 42 Pillar 3: Deadlock-Free L2-Coherent Fused Diffusion GEMM + GatedAdd + AdaLN->F8 (C = 768)
//   256 thr, 32768 B SMEM (3 CTAs/SM), 0 B spills, CUDA-Graph-safe, bit-deterministic!
// ============================================================================
template <int K, bool RAW, bool DO_ADALN>
__global__ void __launch_bounds__(256, 3)
diffGemmGatedAddAdaLn8_256K(const F8* __restrict__ X8, const F8* __restrict__ Wp,
                            float* __restrict__ act, const half* __restrict__ gate, int ldg,
                            const half* __restrict__ scale, const half* __restrict__ shift, int lds,
                            F8* __restrict__ out8, float2* __restrict__ partials, unsigned* __restrict__ doneCnt,
                            size_t rows, int period, float alpha) {
#if W4_SM89
  constexpr int KC = K / 64;
  extern __shared__ __align__(16) unsigned char smem[];  // 32768 B -> 3 CTAs/SM = 24 warps/SM
  const int t = (int)blockIdx.x;                         // 0..5 (N = 768 = 6 x 128)
  const int rb = (int)blockIdx.y;
  const size_t row0 = (size_t)rb * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  auto As = [&](int s) { return smem + s * W4_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w4Sw64b(r_t, c_t);
  const int aBase = w4Sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w4Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  const unsigned char* sA[2]; bool okA[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    size_t q = row0 + (size_t)(r_t + 64 * i);
    okA[i] = q < rows;
    sA[i] = reinterpret_cast<const unsigned char*>(X8) + (okA[i] ? q : (size_t)0) * K + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wp + (size_t)t * K * 128) + r_t * 64 + c_t;
  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
      w4CpAsync16(A + dAB,        sA[0] + kc * 64, okA[0]);
      w4CpAsync16(A + dAB + 4096, sA[1] + kc * 64, okA[1]);
      w4CpAsync16(B + dAB,        sB + (size_t)kc * 8192,        true);
      w4CpAsync16(B + dAB + 4096, sB + (size_t)kc * 8192 + 4096, true);
    }
    w4CpCommit();
  };
  issue(0);
  uint32_t acc[2][8][2] = {};
#pragma unroll 1
  for (int kc = 0; kc < KC; ++kc) {
    int st = kc & 1;
    w4CpWait<0>();
    __syncthreads();
    if (kc + 1 < KC) issue(kc + 1);
    const unsigned char *A = As(st), *B = Bs(st);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const unsigned char *a0 = A + (aBase ^ (ks * 32)), *b0 = B + (bBase ^ (ks * 32));
      uint32_t af[2][4];
      w4Ldsm4(af[0], a0);
      w4Ldsm4(af[1], a0 + 1024);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf[4];
        w4Ldsm4(bf, b0 + nj * 1024);
        w4Mma8h(acc[0][2 * nj],     af[0], bf[0], bf[1]);
        w4Mma8h(acc[0][2 * nj + 1], af[0], bf[2], bf[3]);
        w4Mma8h(acc[1][2 * nj],     af[1], bf[0], bf[1]);
        w4Mma8h(acc[1][2 * nj + 1], af[1], bf[2], bf[3]);
      }
    }
  }
  __syncthreads();

  // Stage full 128x128 tile into SMEM [0..32768) so each warp owns all 128 cols of 16 rows!
  half* Os = reinterpret_cast<half*>(smem);
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int r0 = wm * 32 + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = wn * 64 + j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + r0 * 128 + col) = acc[mi][j][0];
      *reinterpret_cast<uint32_t*>(Os + r1 * 128 + col) = acc[mi][j][1];
    }
  }
  __syncthreads();

  const uint64_t keepPol = w4PolicyEvictLast();
  const int colTile = t * 128 + lane * 4;
  int tok = (int)((row0 + (size_t)(warp * 16)) % (size_t)period);
#pragma unroll 1
  for (int lr = 0; lr < 16; ++lr) {
    int r = warp * 16 + lr;
    size_t gr = row0 + (size_t)r;
    if (gr >= rows) break;
    uint2 dw = *reinterpret_cast<const uint2*>(Os + r * 128 + lane * 4);
    uint2 gw = __ldg(reinterpret_cast<const uint2*>(gate + (size_t)tok * ldg + colTile));
    float2 y0 = w4UnpackH2(dw.x), y1 = w4UnpackH2(dw.y);
    float2 g0 = w4UnpackH2(gw.x), g1 = w4UnpackH2(gw.y);
    float4 x = w4LdCgKeepF4(act + gr * 768 + colTile, keepPol);
    x.x += (y0.x * alpha) * (1.f / (1.f + expf(-g0.x)));
    x.y += (y0.y * alpha) * (1.f / (1.f + expf(-g0.y)));
    x.z += (y1.x * alpha) * (1.f / (1.f + expf(-g1.x)));
    x.w += (y1.y * alpha) * (1.f / (1.f + expf(-g1.y)));
    w4StWbKeepF4(act + gr * 768 + colTile, x, keepPol);
    if constexpr (DO_ADALN) {
      float sm = (x.x + x.y) + (x.z + x.w);
      float sq = (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        sm += __shfl_xor_sync(~0u, sm, o);
        sq += __shfl_xor_sync(~0u, sq, o);
      }
      if (lane == 0) w4StWbF2(partials + ((size_t)rb * 128 + r) * 6 + t, make_float2(sm, sq));
    }
    if (++tok >= period) tok = 0;
  }

  if constexpr (!DO_ADALN) return;

  __syncthreads();
  unsigned* sLast = reinterpret_cast<unsigned*>(smem);
  if (tid == 0) {
    __threadfence();
    unsigned prev = atomicAdd(doneCnt + rb, 1u);
    if (prev == 5u) atomicExch(doneCnt + rb, 0u);
    sLast[0] = (prev == 5u) ? 1u : 0u;
  }
  __syncthreads();
  if (!sLast[0]) return;

  // Last-Tile Deterministic Finisher: fixed-order sum across t=0..5 -> AdaLN -> F8 out8!
  constexpr float eps = RAW ? 0.1f : 1e-5f;
  int tokF = (int)((row0 + (size_t)(warp * 16)) % (size_t)period);
#pragma unroll 1
  for (int lr = 0; lr < 16; ++lr) {
    int r = warp * 16 + lr;
    size_t gr = row0 + (size_t)r;
    if (gr >= rows) break;
    float2 p = (lane < 6) ? w4LdCgF2(partials + ((size_t)rb * 128 + r) * 6 + lane) : make_float2(0.f, 0.f);
    float sm0 = __shfl_sync(~0u, p.x, 0), sm1 = __shfl_sync(~0u, p.x, 1), sm2 = __shfl_sync(~0u, p.x, 2);
    float sm3 = __shfl_sync(~0u, p.x, 3), sm4 = __shfl_sync(~0u, p.x, 4), sm5 = __shfl_sync(~0u, p.x, 5);
    float sq0 = __shfl_sync(~0u, p.y, 0), sq1 = __shfl_sync(~0u, p.y, 1), sq2 = __shfl_sync(~0u, p.y, 2);
    float sq3 = __shfl_sync(~0u, p.y, 3), sq4 = __shfl_sync(~0u, p.y, 4), sq5 = __shfl_sync(~0u, p.y, 5);
    float smTot = ((sm0 + sm1) + (sm2 + sm3)) + (sm4 + sm5);
    float sqTot = ((sq0 + sq1) + (sq2 + sq3)) + (sq4 + sq5);
    float mean = smTot * (1.f / 768.f);
    float inv  = rsqrtf(fmaxf(sqTot * (1.f / 768.f) - mean * mean, 0.f) + eps);
#pragma unroll
    for (int kk = 0; kk < 6; ++kk) {
      int c = kk * 128 + lane * 4;
      float4 x = w4LdCgKeepF4(act + gr * 768 + c, keepPol);
      uint2 scw = __ldg(reinterpret_cast<const uint2*>(scale + (size_t)tokF * lds + c));
      uint2 shw = __ldg(reinterpret_cast<const uint2*>(shift + (size_t)tokF * lds + c));
      float2 s0 = w4UnpackH2(scw.x), s1 = w4UnpackH2(scw.y);
      float2 b0 = w4UnpackH2(shw.x), b1 = w4UnpackH2(shw.y);
      float a0 = RAW ? s0.x : w4SigmH(s0.x), a1 = RAW ? s0.y : w4SigmH(s0.y);
      float a2 = RAW ? s1.x : w4SigmH(s1.x), a3 = RAW ? s1.y : w4SigmH(s1.y);
      uint32_t out4 = w4F4ToE4m3(
        a0 * (x.x - mean) * inv + b0.x, a1 * (x.y - mean) * inv + b0.y,
        a2 * (x.z - mean) * inv + b1.x, a3 * (x.w - mean) * inv + b1.y);
      *reinterpret_cast<uint32_t*>(out8 + gr * 768 + c) = out4;
    }
    if (++tokF >= period) tokF = 0;
  }
#endif
}

template <int K>
__global__ void __launch_bounds__(256, 2)
diffGemm8_256_3SK(const F8* __restrict__ X8, const F8* __restrict__ Wp, half* __restrict__ Y,
                  size_t rows, int N, float alpha) {
#if W4_SM89
  constexpr int KC = K / 64;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B -> 2 CTAs/SM = 16 warps/SM, 0 drains!
  const int NT = N / 128;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  auto As = [&](int s) { return smem + s * W4_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w4Sw64b(r_t, c_t);
  const int aBase = w4Sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w4Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  const unsigned char* sA[2]; bool okA[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    size_t q = row0 + (size_t)(r_t + 64 * i);
    okA[i] = q < rows;
    sA[i] = reinterpret_cast<const unsigned char*>(X8) + (okA[i] ? q : (size_t)0) * K + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wp + (size_t)t * K * 128) + r_t * 64 + c_t;
  auto issue = [&](int kc, int st) {
    unsigned char *A = As(st), *B = Bs(st);
    w4CpAsync16(A + dAB,        sA[0] + kc * 64, okA[0]);
    w4CpAsync16(A + dAB + 4096, sA[1] + kc * 64, okA[1]);
    w4CpAsync16(B + dAB,        sB + (size_t)kc * 8192,        true);
    w4CpAsync16(B + dAB + 4096, sB + (size_t)kc * 8192 + 4096, true);
    w4CpCommit();
  };
  issue(0, 0);
  issue(1, 1);
  uint32_t acc[2][8][2] = {};
  int st = 0;
#pragma unroll 1
  for (int kc = 0; kc < KC; ++kc) {
    int stRefill = (st == 0) ? 2 : (st - 1);
    if (kc + 1 < KC) w4CpWait<1>();
    else             w4CpWait<0>();
    __syncthreads();
    if (kc + 2 < KC) issue(kc + 2, stRefill);
    const unsigned char *A = As(st), *B = Bs(st);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const unsigned char *a0 = A + (aBase ^ (ks * 32)), *b0 = B + (bBase ^ (ks * 32));
      uint32_t af[2][4];
      w4Ldsm4(af[0], a0);
      w4Ldsm4(af[1], a0 + 1024);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf[4];
        w4Ldsm4(bf, b0 + nj * 1024);
        w4Mma8h(acc[0][2 * nj],     af[0], bf[0], bf[1]);
        w4Mma8h(acc[0][2 * nj + 1], af[0], bf[2], bf[3]);
        w4Mma8h(acc[1][2 * nj],     af[1], bf[0], bf[1]);
        w4Mma8h(acc[1][2 * nj + 1], af[1], bf[2], bf[3]);
      }
    }
    if (++st == 3) st = 0;
  }
  __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 64;
  const __half2 ah = __float2half2_rn(alpha);
  const int cBase = t * 128 + wn * 64;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = w4AsU32(__hmul2(w4AsH2(acc[mi][j][0]), ah));
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = w4AsU32(__hmul2(w4AsH2(acc[mi][j][1]), ah));
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 3, c8 = (idx & 7) << 3;
      size_t gr = row0 + (size_t)(wm * 32 + mi * 16 + r);
      if (gr < rows) *reinterpret_cast<uint4*>(Y + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
    }
    __syncwarp();
  }
#endif
}

template <int K>
__global__ void __launch_bounds__(128, 3)
diffGemm8K(const F8* __restrict__ X8, const F8* __restrict__ Wp, half* __restrict__ Y,
           size_t rows, int N, float alpha) {
#if W4_SM89
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = N / 128;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  w4Gemm8Main<K, true>(X8, Wp + (size_t)t * K * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 64;
  const __half2 ah = __float2half2_rn(alpha);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + r0 * 64 + col) = w4AsU32(__hmul2(w4AsH2(acc[mi][j][0]), ah));
      *reinterpret_cast<uint32_t*>(Os + r1 * 64 + col) = w4AsU32(__hmul2(w4AsH2(acc[mi][j][1]), ah));
    }
  }
  __syncwarp();
  const int cBase = t * 128 + wn * 64;
#pragma unroll
  for (int it = 0; it < 16; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 3, c8 = (idx & 7) << 3;
    size_t gr = row0 + wm * 64 + r;
    if (gr < rows) {
      uint4 v = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
      w4Stcs16(Y + gr * N + cBase + c8, v);
    }
  }
#endif
}

template <int C>
__global__ void __launch_bounds__(128, 2)
diffTransUpH16K(const half* __restrict__ xn, const half* __restrict__ W1p, half* __restrict__ gated,
                size_t rows, int I) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = I / 64;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  w4GemmH16Main<C>(xn, W1p + (size_t)t * C * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 32;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g0 = __half22float2(w4AsH2(acc[mi][j][0])), v0 = __half22float2(w4AsH2(acc[mi][j + 4][0]));
      float2 g1 = __half22float2(w4AsH2(acc[mi][j][1])), v1 = __half22float2(w4AsH2(acc[mi][j + 4][1]));
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + r0 * 32 + col) = w4PackH2(g0.x * w4SigmH(g0.x) * v0.x, g0.y * w4SigmH(g0.y) * v0.y);
      *reinterpret_cast<uint32_t*>(Os + r1 * 32 + col) = w4PackH2(g1.x * w4SigmH(g1.x) * v1.x, g1.y * w4SigmH(g1.y) * v1.y);
    }
  }
  __syncwarp();
  const int cBase = t * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 2, c8 = (idx & 3) << 3;
    size_t gr = row0 + wm * 64 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(gated + gr * I + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 32 + c8);
  }
}

template <int C>
__global__ void __launch_bounds__(384, 2)
diffTransUp8_96x64_3S_384K(const F8* __restrict__ xn8, const F8* __restrict__ W1p, F8* __restrict__ gated8,
                           size_t rows, int I, float alpha, float gScale) {
#if W4_SM89
  constexpr int KC = C / 64;
  constexpr int STAGE = 96 * 64 + 128 * 64;  // 14336 B; 3 stages = 43008 B <= 49152 B -> 2 CTAs/SM (24 warps/SM)!
  extern __shared__ __align__(16) unsigned char smem[];
  const int t = (int)blockIdx.x;  // 0 .. I/64 - 1
  const size_t row0 = (size_t)blockIdx.y * 96;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=6 (16 rows/warp), WN=2 (32 gated cols/warp)

  auto As = [&](int s) { return smem + s * STAGE; };
  auto Bs = [&](int s) { return smem + s * STAGE + 6144; };

  const int rA = tid >> 2, cA = (tid & 3) << 4, dA = w4Sw64b(rA, cA);
  const size_t grA = row0 + (size_t)rA;
  const bool okA = grA < rows;
  const unsigned char* sA = reinterpret_cast<const unsigned char*>(xn8) + (okA ? grA : (size_t)0) * C + cA;
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(W1p + (size_t)t * C * 128);
  const int dB0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
  const int u1 = tid - 128;
  const int dB1 = 4096 + w4Sw64b(u1 >> 2, (u1 & 3) << 4);

  auto issue = [&](int kc, int st) {
    unsigned char *A = As(st), *B = Bs(st);
    w4CpAsync16(A + dA, sA + kc * 64, okA);
    const unsigned char* bSrc = sB + (size_t)kc * 8192;
    if (tid < 256)  w4CpAsync16(B + dB0, bSrc + tid * 16, true);
    if (tid >= 128) w4CpAsync16(B + dB1, bSrc + 4096 + u1 * 16, true);
    w4CpCommit();
  };
  issue(0, 0);
  issue(1, 1);

  uint32_t acc[8][2] = {};
  const int aBase = w4Sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w4Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  int st = 0;
#pragma unroll 1
  for (int kc = 0; kc < KC; ++kc) {
    int stRefill = (st == 0) ? 2 : (st - 1);
    if (kc + 1 < KC) w4CpWait<1>();
    else             w4CpWait<0>();
    __syncthreads();
    if (kc + 2 < KC) issue(kc + 2, stRefill);
    const unsigned char *A = As(st), *B = Bs(st);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const unsigned char *a0 = A + (aBase ^ (ks * 32)), *b0 = B + (bBase ^ (ks * 32));
      uint32_t af[4];
      w4Ldsm4(af, a0);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf[4];
        w4Ldsm4(bf, b0 + nj * 1024);
        w4Mma8h(acc[2 * nj],     af, bf[0], bf[1]);
        w4Mma8h(acc[2 * nj + 1], af, bf[2], bf[3]);
      }
    }
    if (++st == 3) st = 0;
  }
  __syncthreads();
  unsigned char* Os = smem + warp * 512;  // 12 * 512 = 6144 B
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 g0 = __half22float2(w4AsH2(acc[j][0])), v0 = __half22float2(w4AsH2(acc[j + 4][0]));
    float2 g1 = __half22float2(w4AsH2(acc[j][1])), v1 = __half22float2(w4AsH2(acc[j + 4][1]));
    float a0 = g0.x * alpha, b0 = g0.y * alpha, a1 = g1.x * alpha, b1 = g1.y * alpha;
    int col = j * 8 + tig * 2;
    *reinterpret_cast<unsigned short*>(Os + g * 32 + col)       = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha) * gScale, b0 * w4SigmH(b0) * (v0.y * alpha) * gScale);
    *reinterpret_cast<unsigned short*>(Os + (g + 8) * 32 + col) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha) * gScale, b1 * w4SigmH(b1) * (v1.y * alpha) * gScale);
  }
  __syncwarp();
  const int cBase = t * 64 + wn * 32;
  int lr = lane >> 1, c16 = (lane & 1) << 4;
  size_t gr = row0 + (size_t)(wm * 16 + lr);
  if (gr < rows) *reinterpret_cast<uint4*>(gated8 + gr * I + cBase + c16) = *reinterpret_cast<const uint4*>(Os + lr * 32 + c16);
#endif
}

template <int C>
__global__ void __launch_bounds__(256, 3)
diffTransUp8_256K(const F8* __restrict__ xn8, const F8* __restrict__ W1p, F8* __restrict__ gated8,
                  size_t rows, int I, float alpha, float gScale) {
#if W4_SM89
  constexpr int KC = C / 64;
  extern __shared__ __align__(16) unsigned char smem[];  // 32768 B -> 3 CTAs/SM = 24 warps/SM!
  const int NT = I / 64;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  auto As = [&](int s) { return smem + s * W4_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w4Sw64b(r_t, c_t);
  const int aBase = w4Sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w4Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  const unsigned char* sA[2]; bool okA[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    size_t q = row0 + (size_t)(r_t + 64 * i);
    okA[i] = q < rows;
    sA[i] = reinterpret_cast<const unsigned char*>(xn8) + (okA[i] ? q : (size_t)0) * C + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(W1p + (size_t)t * C * 128) + r_t * 64 + c_t;
  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
      w4CpAsync16(A + dAB,        sA[0] + kc * 64, okA[0]);
      w4CpAsync16(A + dAB + 4096, sA[1] + kc * 64, okA[1]);
      w4CpAsync16(B + dAB,        sB + (size_t)kc * 8192,        true);
      w4CpAsync16(B + dAB + 4096, sB + (size_t)kc * 8192 + 4096, true);
    }
    w4CpCommit();
  };
  issue(0);
  uint32_t acc[2][8][2] = {};
#pragma unroll 1
  for (int kc = 0; kc < KC; ++kc) {
    int st = kc & 1;
    w4CpWait<0>();
    __syncthreads();
    if (kc + 1 < KC) issue(kc + 1);
    const unsigned char *A = As(st), *B = Bs(st);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const unsigned char *a0 = A + (aBase ^ (ks * 32)), *b0 = B + (bBase ^ (ks * 32));
      uint32_t af[2][4];
      w4Ldsm4(af[0], a0);
      w4Ldsm4(af[1], a0 + 1024);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf[4];
        w4Ldsm4(bf, b0 + nj * 1024);
        w4Mma8h(acc[0][2 * nj],     af[0], bf[0], bf[1]);
        w4Mma8h(acc[0][2 * nj + 1], af[0], bf[2], bf[3]);
        w4Mma8h(acc[1][2 * nj],     af[1], bf[0], bf[1]);
        w4Mma8h(acc[1][2 * nj + 1], af[1], bf[2], bf[3]);
      }
    }
  }
  __syncthreads();
  unsigned char* Os = smem + warp * 32 * 32;  // 8 * 1024 = 8192 B
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g0 = __half22float2(w4AsH2(acc[mi][j][0])), v0 = __half22float2(w4AsH2(acc[mi][j + 4][0]));
      float2 g1 = __half22float2(w4AsH2(acc[mi][j][1])), v1 = __half22float2(w4AsH2(acc[mi][j + 4][1]));
      float a0 = g0.x * alpha, b0 = g0.y * alpha, a1 = g1.x * alpha, b1 = g1.y * alpha;
      int col = j * 8 + tig * 2;
      *reinterpret_cast<unsigned short*>(Os + r0 * 32 + col) = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha) * gScale, b0 * w4SigmH(b0) * (v0.y * alpha) * gScale);
      *reinterpret_cast<unsigned short*>(Os + r1 * 32 + col) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha) * gScale, b1 * w4SigmH(b1) * (v1.y * alpha) * gScale);
    }
  }
  __syncwarp();
  const int cBase = t * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 1, c16 = (idx & 1) << 4;
    size_t gr = row0 + (size_t)(wm * 32 + r);
    if (gr < rows) {
      *reinterpret_cast<uint4*>(gated8 + gr * I + cBase + c16) = *reinterpret_cast<const uint4*>(Os + r * 32 + c16);
    }
  }
#endif
}

template <int C>
__global__ void __launch_bounds__(256, 2)
diffTransUp8_256_3SK(const F8* __restrict__ xn8, const F8* __restrict__ W1p, F8* __restrict__ gated8,
                     size_t rows, int I, float alpha, float gScale) {
#if W4_SM89
  constexpr int KC = C / 64;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B -> 2 CTAs/SM = 16 warps/SM, 0 drains!
  const int NT = I / 64;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  auto As = [&](int s) { return smem + s * W4_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w4Sw64b(r_t, c_t);
  const int aBase = w4Sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w4Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  const unsigned char* sA[2]; bool okA[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    size_t q = row0 + (size_t)(r_t + 64 * i);
    okA[i] = q < rows;
    sA[i] = reinterpret_cast<const unsigned char*>(xn8) + (okA[i] ? q : (size_t)0) * C + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(W1p + (size_t)t * C * 128) + r_t * 64 + c_t;
  auto issue = [&](int kc, int st) {
    unsigned char *A = As(st), *B = Bs(st);
    w4CpAsync16(A + dAB,        sA[0] + kc * 64, okA[0]);
    w4CpAsync16(A + dAB + 4096, sA[1] + kc * 64, okA[1]);
    w4CpAsync16(B + dAB,        sB + (size_t)kc * 8192,        true);
    w4CpAsync16(B + dAB + 4096, sB + (size_t)kc * 8192 + 4096, true);
    w4CpCommit();
  };
  issue(0, 0);
  issue(1, 1);
  uint32_t acc[2][8][2] = {};
  int st = 0;
#pragma unroll 1
  for (int kc = 0; kc < KC; ++kc) {
    int stRefill = (st == 0) ? 2 : (st - 1);
    if (kc + 1 < KC) w4CpWait<1>();
    else             w4CpWait<0>();
    __syncthreads();
    if (kc + 2 < KC) issue(kc + 2, stRefill);
    const unsigned char *A = As(st), *B = Bs(st);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const unsigned char *a0 = A + (aBase ^ (ks * 32)), *b0 = B + (bBase ^ (ks * 32));
      uint32_t af[2][4];
      w4Ldsm4(af[0], a0);
      w4Ldsm4(af[1], a0 + 1024);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf[4];
        w4Ldsm4(bf, b0 + nj * 1024);
        w4Mma8h(acc[0][2 * nj],     af[0], bf[0], bf[1]);
        w4Mma8h(acc[0][2 * nj + 1], af[0], bf[2], bf[3]);
        w4Mma8h(acc[1][2 * nj],     af[1], bf[0], bf[1]);
        w4Mma8h(acc[1][2 * nj + 1], af[1], bf[2], bf[3]);
      }
    }
    if (++st == 3) st = 0;
  }
  __syncthreads();
  unsigned char* Os = smem + warp * 32 * 32;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g0 = __half22float2(w4AsH2(acc[mi][j][0])), v0 = __half22float2(w4AsH2(acc[mi][j + 4][0]));
      float2 g1 = __half22float2(w4AsH2(acc[mi][j][1])), v1 = __half22float2(w4AsH2(acc[mi][j + 4][1]));
      float a0 = g0.x * alpha, b0 = g0.y * alpha, a1 = g1.x * alpha, b1 = g1.y * alpha;
      int col = j * 8 + tig * 2;
      *reinterpret_cast<unsigned short*>(Os + r0 * 32 + col) = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha) * gScale, b0 * w4SigmH(b0) * (v0.y * alpha) * gScale);
      *reinterpret_cast<unsigned short*>(Os + r1 * 32 + col) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha) * gScale, b1 * w4SigmH(b1) * (v1.y * alpha) * gScale);
    }
  }
  __syncwarp();
  const int cBase = t * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 1, c16 = (idx & 1) << 4;
    size_t gr = row0 + (size_t)(wm * 32 + r);
    if (gr < rows) {
      *reinterpret_cast<uint4*>(gated8 + gr * I + cBase + c16) = *reinterpret_cast<const uint4*>(Os + r * 32 + c16);
    }
  }
#endif
}

template <int C>
__global__ void __launch_bounds__(128, 3)
diffTransUp8K(const F8* __restrict__ xn8, const F8* __restrict__ W1p, F8* __restrict__ gated8,
              size_t rows, int I, float alpha, float gScale) {
#if W4_SM89
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = I / 64;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  w4Gemm8Main<C, true>(xn8, W1p + (size_t)t * C * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  unsigned char* Os = smem + warp * 64 * 32;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g0 = __half22float2(w4AsH2(acc[mi][j][0])), v0 = __half22float2(w4AsH2(acc[mi][j + 4][0]));
      float2 g1 = __half22float2(w4AsH2(acc[mi][j][1])), v1 = __half22float2(w4AsH2(acc[mi][j + 4][1]));
      float a0 = g0.x * alpha, b0 = g0.y * alpha, a1 = g1.x * alpha, b1 = g1.y * alpha;
      int col = j * 8 + tig * 2;
      *reinterpret_cast<unsigned short*>(Os + r0 * 32 + col) = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha) * gScale, b0 * w4SigmH(b0) * (v0.y * alpha) * gScale);
      *reinterpret_cast<unsigned short*>(Os + r1 * 32 + col) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha) * gScale, b1 * w4SigmH(b1) * (v1.y * alpha) * gScale);
    }
  }
  __syncwarp();
  const int cBase = t * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 1, c16 = (idx & 1) << 4;
    size_t gr = row0 + wm * 64 + r;
    if (gr < rows) {
      w4Stcs16(gated8 + gr * I + cBase + c16, *reinterpret_cast<const uint4*>(Os + r * 32 + c16));
    }
  }
#endif
}

// ============================================================================
// Host Launchers
// ============================================================================

void packFusedTransW1_8(const half* W1, F8* out, int C, int I, float wScale, cudaStream_t stream) {
  size_t total = (size_t)C * 2 * I;
  packFusedTransW1_8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W1, out, C, I, wScale);
}
void packFusedTransW2_8(const half* W2, F8* out, int I, int C, float wScale, cudaStream_t stream) {
  size_t total = (size_t)I * C;
  packFusedTransW2_8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W2, out, I, C, wScale);
}

void launchSmallTrans8_384(bool pairBf16, const float* inPair, float* outPair,
                           const float* sc, const float* of, const F8* W1, const F8* W2,
                           F8* G8, size_t rows, int I, float alpha1, float alpha2, cudaStream_t stream) {
  constexpr size_t smemUp = 24576, smemDn = 12288;
  dim3 gUp((unsigned)(I / 64), (unsigned)((rows + 31) / 32));
  dim3 gDn(24u, (unsigned)((rows + 31) / 32));
  if (pairBf16) {
    static thread_local bool doneUp = false, doneDn = false;
    w4SmemOnce(smallTransUp8_384K<__nv_bfloat16>, doneUp, smemUp);
    w4SmemOnce(smallTransDown8_384K<__nv_bfloat16>, doneDn, smemDn);
    smallTransUp8_384K<__nv_bfloat16><<<gUp, 128, smemUp, stream>>>(inPair, sc, of, W1, G8, rows, I, alpha1);
    smallTransDown8_384K<__nv_bfloat16><<<gDn, 64, smemDn, stream>>>(G8, W2, outPair, rows, I, alpha2);
  } else {
    static thread_local bool doneUp = false, doneDn = false;
    w4SmemOnce(smallTransUp8_384K<float>, doneUp, smemUp);
    w4SmemOnce(smallTransDown8_384K<float>, doneDn, smemDn);
    smallTransUp8_384K<float><<<gUp, 128, smemUp, stream>>>(inPair, sc, of, W1, G8, rows, I, alpha1);
    smallTransDown8_384K<float><<<gDn, 64, smemDn, stream>>>(G8, W2, outPair, rows, I, alpha2);
  }
}

void launchAtomFfn8_128(const half* tn, const F8* W1, const F8* W2, half* out,
                        size_t rows, int I, float alpha1, float alpha2, cudaStream_t stream) {
  constexpr size_t smem = 36864;
  unsigned nb = (unsigned)((rows + 63) / 64);
  static thread_local bool done = false;
  w4SmemOnce(atomFfn8_128K, done, smem);
  atomFfn8_128K<<<nb, 256, smem, stream>>>(tn, W1, W2, out, rows, I, alpha1, alpha2);
}

void launchFusedPairTrans8_384(bool pairBf16, const float* inPair, float* outPair,
                               const float* sc, const float* of, const F8* W1, const F8* W2,
                               size_t rows, int I, float alpha1, float alpha2, cudaStream_t stream,
                               F8* nextTriXn8, const float* nextTriSc, const float* nextTriOf) {
  if (rows > 65536) {
    constexpr size_t smem128 = 98304;
    unsigned nb128 = (unsigned)((rows + 127) / 128);
    if (pairBf16) {
      static thread_local bool done = false;
      w4SmemOnce(fusedPairTrans8_128_384K<__nv_bfloat16, false, false>, done, smem128);
      fusedPairTrans8_128_384K<__nv_bfloat16, false, false><<<nb128, 512, smem128, stream>>>(
        inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, 1.f, 0, nextTriXn8, nextTriSc, nextTriOf);
    } else {
      static thread_local bool done = false;
      w4SmemOnce(fusedPairTrans8_128_384K<float, false, false>, done, smem128);
      fusedPairTrans8_128_384K<float, false, false><<<nb128, 512, smem128, stream>>>(
        inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, 1.f, 0, nextTriXn8, nextTriSc, nextTriOf);
    }
    return;
  }
  constexpr size_t smem = 64 * 384 + 2 * 8192 + 4 * 1024;  // 45056 B -> 2 CTAs/SM!
  unsigned nb = (unsigned)((rows + 63) / 64);
  if (pairBf16) {
    static thread_local bool done = false;
    w4SmemOnce(fusedPairTrans8_256_384K<__nv_bfloat16, false, false>, done, smem);
    fusedPairTrans8_256_384K<__nv_bfloat16, false, false><<<nb, 256, smem, stream>>>(
      inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, 1.f, 0, nextTriXn8, nextTriSc, nextTriOf);
  } else {
    static thread_local bool done = false;
    w4SmemOnce(fusedPairTrans8_256_384K<float, false, false>, done, smem);
    fusedPairTrans8_256_384K<float, false, false><<<nb, 256, smem, stream>>>(
      inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, 1.f, 0, nextTriXn8, nextTriSc, nextTriOf);
  }
}

void launchFusedPairTrans8Heads_384(bool pairBf16, const float* inPair, float* outPair,
                                    const float* sc, const float* of, const F8* W1, const F8* W2,
                                    const float* hSc, const float* hOf, const half* Wh16, float* pl,
                                    size_t rows, int I, float alpha1, float alpha2, cudaStream_t stream,
                                    F8* nextTriXn8, const float* nextTriSc, const float* nextTriOf,
                                    int plHeads, const F8* Wh8, const float* hInv,
                                    const float* extraBias, half* pl16) {
  if (rows > 65536) {
    constexpr size_t smem128 = 98304;
    unsigned nb128 = (unsigned)((rows + 127) / 128);
    if (pairBf16) {
      static thread_local bool done = false;
      w4SmemOnce(fusedPairTrans8_128_384K<__nv_bfloat16, true, false>, done, smem128);
      fusedPairTrans8_128_384K<__nv_bfloat16, true, false><<<nb128, 512, smem128, stream>>>(
        inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2, hSc, hOf, Wh16, pl,
        nullptr, nullptr, 1.f, 0, nextTriXn8, nextTriSc, nextTriOf, plHeads, Wh8, hInv, extraBias, pl16);
    } else {
      static thread_local bool done = false;
      w4SmemOnce(fusedPairTrans8_128_384K<float, true, false>, done, smem128);
      fusedPairTrans8_128_384K<float, true, false><<<nb128, 512, smem128, stream>>>(
        inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2, hSc, hOf, Wh16, pl,
        nullptr, nullptr, 1.f, 0, nextTriXn8, nextTriSc, nextTriOf, plHeads, Wh8, hInv, extraBias, pl16);
    }
    return;
  }
  (void)Wh8; (void)hInv; (void)extraBias; (void)pl16;
  constexpr size_t smem = 64 * 384 + 2 * 8192 + 4 * 1024;  // 45056 B -> 2 CTAs/SM!
  unsigned nb = (unsigned)((rows + 63) / 64);
  if (pairBf16) {
    static thread_local bool done = false;
    w4SmemOnce(fusedPairTrans8_256_384K<__nv_bfloat16, true, false>, done, smem);
    fusedPairTrans8_256_384K<__nv_bfloat16, true, false><<<nb, 256, smem, stream>>>(
      inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2, hSc, hOf, Wh16, pl,
      nullptr, nullptr, 1.f, 0, nextTriXn8, nextTriSc, nextTriOf, plHeads);
  } else {
    static thread_local bool done = false;
    w4SmemOnce(fusedPairTrans8_256_384K<float, true, false>, done, smem);
    fusedPairTrans8_256_384K<float, true, false><<<nb, 256, smem, stream>>>(
      inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2, hSc, hOf, Wh16, pl,
      nullptr, nullptr, 1.f, 0, nextTriXn8, nextTriSc, nextTriOf, plHeads);
  }
}

void launchGridOutColPairTrans8_384(bool pairBf16, bool fuseHeads,
                                    const F8* g8Col, const F8* Wo, float alphaGo,
                                    float* pair, const float* sc, const float* of,
                                    const F8* W1, const F8* W2, int n, int I, float alpha1, float alpha2,
                                    const float* hSc, const float* hOf, const half* Wh16, float* pl,
                                    cudaStream_t stream,
                                    F8* nextTriXn8, const float* nextTriSc, const float* nextTriOf,
                                    int plHeads, const F8* Wh8, const float* hInv,
                                    const float* extraBias, half* pl16) {
  const size_t rows = (size_t)n * (size_t)n;
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (rows > 65536 && nextTriXn8 == nullptr && (I % 64) == 0 && (!fuseHeads || (Wh8 != nullptr && hInv != nullptr))) {
    constexpr size_t smem1x128 = 101376;
    dim3 g1x128(16u, (unsigned)((n + 127) / 128), (unsigned)((n + 15) / 16));
    void* plOut = pl16 ? static_cast<void*>(pl16) : static_cast<void*>(pl);
    auto go1x128 = [&](auto ptTag, auto fhTag, auto p16Tag) {
      using PT = typename decltype(ptTag)::type;
      constexpr bool FH = decltype(fhTag)::value;
      constexpr bool P16 = decltype(p16Tag)::value;
      static thread_local bool done = false;
      w4SmemOnce((fusedPairTransTriIn8_1x128_384K<PT, FH, false, P16, false>), done, smem1x128);
      fusedPairTransTriIn8_1x128_384K<PT, FH, false, P16, false><<<g1x128, 512, smem1x128, stream>>>(
        g8Col, Wo, alphaGo, pair, sc, of, W1, W2, n, n, 0, I, alpha1, alpha2,
        hSc, hOf, plOut, plHeads, nullptr, nullptr, nullptr, nullptr, 0.f,
        nullptr, nullptr, nullptr, Wh8, hInv, extraBias);
    };
    auto dP16 = [&](auto pt, auto fh) {
      if (pl16 != nullptr) go1x128(pt, fh, std::true_type{});
      else                 go1x128(pt, fh, std::false_type{});
    };
    if (pairBf16) { if (fuseHeads) dP16(BF{}, std::true_type{}); else dP16(BF{}, std::false_type{}); }
    else          { if (fuseHeads) dP16(FL{}, std::true_type{}); else dP16(FL{}, std::false_type{}); }
    return;
  }
  if (rows > 65536) {
    constexpr size_t smem128 = 98304;
    dim3 g128((unsigned)((n + 15) / 16), (unsigned)((n + 7) / 8));
    auto go128 = [&](auto ptTag, auto fhTag) {
      using PT = typename decltype(ptTag)::type;
      constexpr bool FH = decltype(fhTag)::value;
      static thread_local bool done = false;
      w4SmemOnce(fusedPairTrans8_128_384K<PT, FH, true>, done, smem128);
      fusedPairTrans8_128_384K<PT, FH, true><<<g128, 512, smem128, stream>>>(
        pair, pair, sc, of, W1, W2, rows, I, alpha1, alpha2, hSc, hOf, Wh16, pl, g8Col, Wo, alphaGo, n,
        nextTriXn8, nextTriSc, nextTriOf, plHeads, Wh8, hInv, extraBias, pl16);
    };
    if (pairBf16) { if (fuseHeads) go128(BF{}, std::true_type{}); else go128(BF{}, std::false_type{}); }
    else          { if (fuseHeads) go128(FL{}, std::true_type{}); else go128(FL{}, std::false_type{}); }
    return;
  }
  (void)Wh8; (void)hInv; (void)extraBias; (void)pl16;
  constexpr size_t smem = 49152;  // 48 KB -> 2 CTAs/SM!
  dim3 g((unsigned)((n + 7) / 8), (unsigned)((n + 7) / 8));
  auto go = [&](auto ptTag, auto fhTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool FH = decltype(fhTag)::value;
    static thread_local bool done = false;
    w4SmemOnce(fusedPairTrans8_256_384K<PT, FH, true>, done, smem);
    fusedPairTrans8_256_384K<PT, FH, true><<<g, 256, smem, stream>>>(
      pair, pair, sc, of, W1, W2, rows, I, alpha1, alpha2, hSc, hOf, Wh16, pl, g8Col, Wo, alphaGo, n,
      nextTriXn8, nextTriSc, nextTriOf, plHeads);
  };
  if (pairBf16) { if (fuseHeads) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (fuseHeads) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchGridOutColPairTransTriIn8_384(bool pairBf16, bool fuseHeads,
                                         const F8* g8Col, const F8* Wo, float alphaGo,
                                         float* pair, const float* sc, const float* of,
                                         const F8* W1, const F8* W2, int n, int np, size_t cs, int I,
                                         float alpha1, float alpha2,
                                         const float* hSc, const float* hOf, const half* Wh16, float* pl, int plHeads,
                                         const float* nextMask, const float* nextTriSc, const float* nextTriOf,
                                         const F8* WpNext, float alphaNext,
                                         F8* aOut, F8* bOut, F8* t2Out, cudaStream_t stream,
                                         const F8* Wh8, const float* hInv,
                                         const float* extraBias, half* pl16, bool t2OutU4) {
  (void)Wh16;
  constexpr size_t smem = 101376;
  dim3 g(16u, (unsigned)((np + 127) / 128), (unsigned)((np + 15) / 16));
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  void* plOut = pl16 ? static_cast<void*>(pl16) : static_cast<void*>(pl);
  auto go = [&](auto ptTag, auto fhTag, auto p16Tag, auto u4Tag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool FH = decltype(fhTag)::value;
    constexpr bool P16 = decltype(p16Tag)::value;
    constexpr bool U4 = decltype(u4Tag)::value;
    static thread_local bool done = false;
    w4SmemOnce((fusedPairTransTriIn8_1x128_384K<PT, FH, true, P16, U4>), done, smem);
    fusedPairTransTriIn8_1x128_384K<PT, FH, true, P16, U4><<<g, 512, smem, stream>>>(
      g8Col, Wo, alphaGo, pair, sc, of, W1, W2, n, np, cs, I, alpha1, alpha2,
      hSc, hOf, plOut, plHeads, nextMask, nextTriSc, nextTriOf, WpNext, alphaNext, aOut, bOut, t2Out, Wh8, hInv, extraBias);
  };
  auto dU4 = [&](auto pt, auto fh, auto p16) {
    if (t2OutU4) go(pt, fh, p16, std::true_type{});
    else         go(pt, fh, p16, std::false_type{});
  };
  auto dP16 = [&](auto pt, auto fh) {
    if (pl16 != nullptr) dU4(pt, fh, std::true_type{});
    else                 dU4(pt, fh, std::false_type{});
  };
  if (pairBf16) { if (fuseHeads) dP16(BF{}, std::true_type{}); else dP16(BF{}, std::false_type{}); }
  else          { if (fuseHeads) dP16(FL{}, std::true_type{}); else dP16(FL{}, std::false_type{}); }
}

void launchTriInFused8Rect_384(bool pairBf16, bool tr, int mode, const float* pair, const float* mask,
                               const float* sc, const float* of, const F8* Wp,
                               F8* a8, F8* b8, F8* t2, int n, int i0, int j0, int wRow, int wCol, size_t cs,
                               float alpha, cudaStream_t stream) {
  constexpr size_t smem = 32768;  // 32 KB -> 2 blocks/SM!
  unsigned nb = (unsigned)(((size_t)wRow * wCol + 63) / 64);
  auto go = [&](auto ptTag, auto trTag, auto mdTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    constexpr int MD = decltype(mdTag)::value;
    static thread_local bool done = false;
    w4SmemOnce(triInFused8Rect_384K<PT, TR, MD>, done, smem);
    triInFused8Rect_384K<PT, TR, MD><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a8, b8, t2, n, i0, j0, wRow, wCol, cs, alpha);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto goMd = [&](auto ptTag, auto trTag) {
    if (mode == 1) go(ptTag, trTag, std::integral_constant<int, 1>{});
    else           go(ptTag, trTag, std::integral_constant<int, 2>{});
  };
  if (pairBf16) { if (tr) goMd(BF{}, std::true_type{}); else goMd(BF{}, std::false_type{}); }
  else          { if (tr) goMd(FL{}, std::true_type{}); else goMd(FL{}, std::false_type{}); }
}

void launchTriInFused8_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                           const float* sc, const float* of, const F8* Wp,
                           F8* a8, F8* b8, F8* t2, int n, int np, size_t cs,
                           float alpha, cudaStream_t stream) {
  constexpr size_t smem = 32768;  // 32 KB -> 2 blocks/SM!
  unsigned nb = (unsigned)(((size_t)np * np + 63) / 64);
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w4SmemOnce(triInFused8_384K<PT, TR>, done, smem);
    triInFused8_384K<PT, TR><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a8, b8, t2, n, np, cs, alpha);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchTriInFusedH16_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                             const float* sc, const float* of, const half* Wp,
                             __nv_bfloat16* a, __nv_bfloat16* b, half* t2, int n, int np, size_t cs,
                             cudaStream_t stream) {
  constexpr size_t smem = 49152;  // 48 KB -> 2 blocks/SM!
  unsigned nb = (unsigned)(((size_t)np * np + 63) / 64);
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w4SmemOnce(triInFusedH16_384K<PT, TR>, done, smem);
    triInFusedH16_384K<PT, TR><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a, b, t2, n, np, cs);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchGemmAddPair8TrCol(bool pairBf16, const F8* X8, const F8* Wp, float* pair,
                             int n, size_t r0, size_t chunkRows, int K, int C, float alpha, cudaStream_t stream) {
  size_t totalRows = chunkRows * (size_t)n;
  dim3 grid = w4GridFor((totalRows + 127) / 128, C / 128);
  if (K == 384) {
    if (pairBf16) {
      static thread_local bool done = false;
      w4SmemOnce(gemmAddPair8TrColK<384, __nv_bfloat16>, done, W4_GEMM8_SMEM);
      gemmAddPair8TrColK<384, __nv_bfloat16><<<grid, 128, W4_GEMM8_SMEM, stream>>>(X8, Wp, pair, n, r0, chunkRows, C, alpha);
    } else {
      static thread_local bool done = false;
      w4SmemOnce(gemmAddPair8TrColK<384, float>, done, W4_GEMM8_SMEM);
      gemmAddPair8TrColK<384, float><<<grid, 128, W4_GEMM8_SMEM, stream>>>(X8, Wp, pair, n, r0, chunkRows, C, alpha);
    }
  }
}

void launchFlash8PreQV2(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8, const half* bias, int biasStride,
                        F8* out8, int n, int NK, int heads, size_t rows, bool trOut, cudaStream_t stream) {
  const int W = heads * 32;
  const size_t oRS = trOut ? (size_t)W : (size_t)n * W;
  const size_t oPS = trOut ? (size_t)n * W : (size_t)W;
  if (n > 256) {
    constexpr int WARPS = 4, MT = 2, RR = 3, BQ = 128;
    constexpr int bytes = 2 * (RR * 4096 + BQ * 64 * 2);  // 57344 B
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    static thread_local bool done = false;
    w4SmemOnce(flash8PreQV2K<WARPS, MT, RR, 1, true>, done, bytes);
    flash8PreQV2K<WARPS, MT, RR, 1, true><<<g, WARPS * RR * 32, bytes, stream>>>(
      Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows, oRS, oPS);
  } else {
    constexpr int WARPS = 2, MT = 2, RR = 2, BQ = 64;
    constexpr int bytes = 2 * (RR * 4096 + BQ * 64 * 2);  // 32768 B -> 2 blks/SM, 0 spills!
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    static thread_local bool done = false;
    w4SmemOnce(flash8PreQV2K<WARPS, MT, RR, 2, false>, done, bytes);
    flash8PreQV2K<WARPS, MT, RR, 2, false><<<g, WARPS * RR * 32, bytes, stream>>>(
      Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows, oRS, oPS);
  }
}

void launchFlash16_D32(bool outBf16, const half* qkvg, const half* bias, int biasStride, void* out,
                       int n, int heads, size_t rows, float scale, bool trOut, const float* qBias, cudaStream_t stream) {
  constexpr int BQ = 64, RR = 2, bytes = 49152;
  const size_t W = (size_t)heads * 32;
  const size_t oRS = trOut ? W : (size_t)n * W;
  const size_t oPS = trOut ? (size_t)n * W : W;
  const float qs = scale * W4_LOG2E;
  const int sw = n >= 3500 ? 4 : -1;
  dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
  if (outBf16) {
    static thread_local bool done = false;
    w4SmemOnce(flash16_D32_GridK<__nv_bfloat16>, done, bytes);
    flash16_D32_GridK<__nv_bfloat16><<<g, 128, bytes, stream>>>(qkvg, bias, biasStride, (__nv_bfloat16*)out, n, heads, rows, qs, qBias, oRS, oPS, sw);
  } else {
    static thread_local bool done = false;
    w4SmemOnce(flash16_D32_GridK<half>, done, bytes);
    flash16_D32_GridK<half><<<g, 128, bytes, stream>>>(qkvg, bias, biasStride, (half*)out, n, heads, rows, qs, qBias, oRS, oPS, sw);
  }
}

void launchQuantHalfToF8(const half* in, F8* out, size_t count, float scale, cudaStream_t stream) {
  size_t c8 = count >> 3;
  quantHalfToF8K<<<(unsigned)((c8 + 255) / 256), 256, 0, stream>>>(in, out, c8, scale);
}

void launchDiffGemmH16(const half* X, const half* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream) {
  dim3 g = w4GridFor((rows + 127) / 128, N / 128);
  if (K == 768) {
    static thread_local bool done = false;
    w4SmemOnce(diffGemmH16K<768>, done, W4_GEMM16_SMEM);
    diffGemmH16K<768><<<g, 128, W4_GEMM16_SMEM, stream>>>(X, Wp, Y, rows, N, alpha);
  } else if (K == 1536) {
    static thread_local bool done = false;
    w4SmemOnce(diffGemmH16K<1536>, done, W4_GEMM16_SMEM);
    diffGemmH16K<1536><<<g, 128, W4_GEMM16_SMEM, stream>>>(X, Wp, Y, rows, N, alpha);
  }
}

void launchDiffGemm8(const F8* X8, const F8* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream) {
  dim3 g = w4GridFor((rows + 127) / 128, N / 128);
  if (K == 768) {
    static thread_local bool done = false;
    w4SmemOnce(diffGemm8K<768>, done, W4_GEMM8_SMEM);
    diffGemm8K<768><<<g, 128, W4_GEMM8_SMEM, stream>>>(X8, Wp, Y, rows, N, alpha);
  } else if (K == 1536) {
    static thread_local bool done = false;
    w4SmemOnce(diffGemm8K<1536>, done, W4_GEMM8_SMEM);
    diffGemm8K<1536><<<g, 128, W4_GEMM8_SMEM, stream>>>(X8, Wp, Y, rows, N, alpha);
  }
}

void launchDiffGemmGatedAddAdaLn8(const F8* X8, const F8* Wp, float* act,
                                  const half* gate, int ldg,
                                  const half* scale, const half* shift, int lds,
                                  F8* out8, float* partials, unsigned* doneCnt,
                                  size_t rows, int K, int period, float alpha,
                                  bool raw, bool doAdaLn, cudaStream_t stream) {
  dim3 g(6u, (unsigned)((rows + 127) / 128));
  float2* p2 = reinterpret_cast<float2*>(partials);
  auto go = [&](auto kTag, auto rawTag, auto adaTag) {
    constexpr int KC = decltype(kTag)::value;
    constexpr bool R = decltype(rawTag)::value;
    constexpr bool DA = decltype(adaTag)::value;
    static thread_local bool done = false;
    w4SmemOnce((diffGemmGatedAddAdaLn8_256K<KC, R, DA>), done, W4_GEMM8_SMEM);
    diffGemmGatedAddAdaLn8_256K<KC, R, DA><<<g, 256, W4_GEMM8_SMEM, stream>>>(
      X8, Wp, act, gate, ldg, scale, shift, lds, out8, p2, doneCnt, rows, period, alpha);
  };
  auto dAda = [&](auto kT, auto rT) {
    if (doAdaLn) go(kT, rT, std::true_type{});
    else         go(kT, rT, std::false_type{});
  };
  auto dRaw = [&](auto kT) {
    if (raw) dAda(kT, std::true_type{});
    else     dAda(kT, std::false_type{});
  };
  if (K == 768)       dRaw(std::integral_constant<int, 768>{});
  else if (K == 1536) dRaw(std::integral_constant<int, 1536>{});
}

void launchTransUpH16_768(const half* xn, const half* W1p, half* gated, size_t rows, int I, cudaStream_t stream) {
  static thread_local bool done = false;
  w4SmemOnce(diffTransUpH16K<768>, done, W4_GEMM16_SMEM);
  dim3 g = w4GridFor((rows + 127) / 128, I / 64);
  diffTransUpH16K<768><<<g, 128, W4_GEMM16_SMEM, stream>>>(xn, W1p, gated, rows, I);
}

void launchTransUp8_768(const F8* xn8, const F8* W1p, F8* gated8, size_t rows, int I, float alpha, float gScale, cudaStream_t stream) {
  dim3 g = w4GridFor((rows + 127) / 128, I / 64);
  static thread_local bool done = false;
  w4SmemOnce(diffTransUp8K<768>, done, W4_GEMM8_SMEM);
  diffTransUp8K<768><<<g, 128, W4_GEMM8_SMEM, stream>>>(xn8, W1p, gated8, rows, I, alpha, gScale);
}

// ============================================================================
// Wave 44 Pillar 4: Fused Tail Kernels (Trunk Recycle, Confidence PAE, Diffusion Cond Quant)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
recyclePrevPair8_384K(float* __restrict__ pairBf16, const float* __restrict__ left, const float* __restrict__ right,
                      const float* __restrict__ sc, const float* __restrict__ of, const F8* __restrict__ Wp,
                      int n, float alpha) {
#if W4_SM89
  constexpr int C = 384;
  extern __shared__ __align__(16) unsigned char smem[];  // 40960 B (24576 Xs + 16384 Ws/Os) -> 2 CTAs/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int i = (int)blockIdx.x, j0 = (int)blockIdx.y * 64;
  const int wm = warp >> 1, wn = warp & 1;  // WM=4 (16 rows/wm), WN=2 (64 cols/wn)

  // Phase 1: Read 64 bf16 rows (i, j0..j0+63) -> LN * XN_SCALE -> E4M3 Xs [0..24576)
  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }
  const __nv_bfloat16* pBase = reinterpret_cast<const __nv_bfloat16*>(pairBf16);
  for (int lr = warp; lr < 64; lr += 8) {
    int j = j0 + lr;
    float v[12], s = 0.f, ss = 0.f;
    if (j < n) {
      const __nv_bfloat16* xp = pBase + ((size_t)i * n + (size_t)j) * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      *reinterpret_cast<uint32_t*>(smem + kc * 4096 + w4Sw64b(lr, ck)) = w4F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
    }
  }
  __syncthreads();

  // Phase 2: 3 x 128-col tiles via w4Mma8f against double-buffered Wp [24576..40960) + left[i]+right[j] -> pairBf16
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dB = w4Sw64b(r_t, c_t);
  const int aBase = w4Sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w4Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  auto Ws = [&](int s) { return smem + 24576 + s * 8192; };

#pragma unroll 1
  for (int t = 0; t < 3; ++t) {
    const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wp + (size_t)t * 384 * 128) + r_t * 64 + c_t;
    auto issueW = [&](int kc) {
      unsigned char* B = Ws(kc & 1);
      w4CpAsync16(B + dB,        sB + (size_t)kc * 8192,        true);
      w4CpAsync16(B + dB + 4096, sB + (size_t)kc * 8192 + 4096, true);
      w4CpCommit();
    };
    issueW(0);
    float acc[8][4] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      w4CpWait<0>();
      __syncthreads();
      if (kc + 1 < 6) issueW(kc + 1);
      const unsigned char *A = smem + kc * 4096, *B = Ws(kc & 1);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af[4];
        w4Ldsm4(af, A + (aBase ^ (ks * 32)));
        const unsigned char* b0 = B + (bBase ^ (ks * 32));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w4Ldsm4(bf, b0 + nj * 1024);
          w4Mma8f(acc[2 * nj],     af, bf[0], bf[1]);
          w4Mma8f(acc[2 * nj + 1], af, bf[2], bf[3]);
        }
      }
    }
    __syncthreads();

    float* Os = reinterpret_cast<float*>(smem + 24576);  // 32 rows x 128 floats = 16384 B
    const int cOff = t * 128 + lane * 4;
    const float4 l4 = __ldg(reinterpret_cast<const float4*>(left + (size_t)i * C + cOff));
#pragma unroll 1
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 1) == halfB) {
        int r0 = (wm & 1) * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = wn * 64 + j * 8 + tig * 2;
          Os[r0 * 128 + col]     = acc[j][0] * alpha;
          Os[r0 * 128 + col + 1] = acc[j][1] * alpha;
          Os[r1 * 128 + col]     = acc[j][2] * alpha;
          Os[r1 * 128 + col + 1] = acc[j][3] * alpha;
        }
      }
      __syncthreads();
      for (int r = warp; r < 32; r += 8) {
        int j = j0 + halfB * 32 + r;
        if (j < n) {
          float4 r4 = __ldg(reinterpret_cast<const float4*>(right + (size_t)j * C + cOff));
          float4 p4 = *reinterpret_cast<const float4*>(Os + r * 128 + lane * 4);
          float b0 = __bfloat162float(__float2bfloat16(l4.x + r4.x)) + p4.x;
          float b1 = __bfloat162float(__float2bfloat16(l4.y + r4.y)) + p4.y;
          float b2 = __bfloat162float(__float2bfloat16(l4.z + r4.z)) + p4.z;
          float b3 = __bfloat162float(__float2bfloat16(l4.w + r4.w)) + p4.w;
          *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(pairBf16) + ((size_t)i * n + (size_t)j) * C + cOff) =
            make_uint2(w4PackBf2(b0, b1), w4PackBf2(b2, b3));
        }
      }
    }
    if (t < 2) __syncthreads();
  }
#endif
}

template <class PT>
__global__ void __launch_bounds__(256, 2)
paeLnGemm8_384_64K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                   const F8* __restrict__ Wpae8, float* __restrict__ logits, size_t rows, float alpha) {
#if W4_SM89
  constexpr int C = 384;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B (24576 Wpae8 + 24576 Xs/Os) -> 2 CTAs/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * 64;
  const int wm = warp >> 1, wn = warp & 1;  // WM=4 (16 rows/wm), WN=2 (32 cols/wn)

  // Async-load all 24576 B of Wpae8 into smem[0..24576) overlapped with pair LN -> Xs [24576..49152)!
  const int dB = w4Sw64b(tid >> 2, (tid & 3) << 4);
  const unsigned char* wpSrc = reinterpret_cast<const unsigned char*>(Wpae8) + tid * 16;
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w4CpAsync16(smem + kc * 4096 + dB, wpSrc + kc * 4096, true);
  }
  w4CpCommit();

  unsigned char* Xs = smem + 24576;
  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }
  const PT* pBase = reinterpret_cast<const PT*>(pair);
  for (int lr = warp; lr < 64; lr += 8) {
    size_t gr = row0 + (size_t)lr;
    float v[12], s = 0.f, ss = 0.f;
    if (gr < rows) {
      const PT* xp = pBase + gr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      *reinterpret_cast<uint32_t*>(Xs + kc * 4096 + w4Sw64b(lr, ck)) = w4F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
    }
  }
  w4CpWait<0>();
  __syncthreads();

  const int aBase = w4Sw64b(wm * 16 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w4Sw64b(wn * 32 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  float acc[4][4] = {};
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    const unsigned char *A = Xs + kc * 4096, *B = smem + kc * 4096;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[4];
      w4Ldsm4(af, A + (aBase ^ (ks * 32)));
      const unsigned char* b0 = B + (bBase ^ (ks * 32));
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        uint32_t bf[4];
        w4Ldsm4(bf, b0 + nj * 1024);
        w4Mma8f(acc[2 * nj],     af, bf[0], bf[1]);
        w4Mma8f(acc[2 * nj + 1], af, bf[2], bf[3]);
      }
    }
  }
  __syncthreads();

  float* Os = reinterpret_cast<float*>(smem + 24576);  // 64 rows x 64 floats = 16384 B <= 24576 B
  const int r0 = wm * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int col = wn * 32 + j * 8 + tig * 2;
    Os[r0 * 64 + col]     = acc[j][0] * alpha;
    Os[r0 * 64 + col + 1] = acc[j][1] * alpha;
    Os[r1 * 64 + col]     = acc[j][2] * alpha;
    Os[r1 * 64 + col + 1] = acc[j][3] * alpha;
  }
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int u = tid + it * 256;
    int lr = u >> 4, c4 = (u & 15) << 2;
    size_t gr = row0 + (size_t)lr;
    if (gr < rows) {
      *reinterpret_cast<float4*>(logits + gr * 64 + c4) = *reinterpret_cast<const float4*>(Os + lr * 64 + c4);
    }
  }
#endif
}

__global__ void __launch_bounds__(256, 6)
layerNormCondF8_384K(const float* __restrict__ cond, F8* __restrict__ cn8, F8* __restrict__ condT8,
                     int held, int nCondRows) {
  const int row = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
  const int lane = (int)threadIdx.x & 31;
  if (row >= nCondRows) return;
  if (row >= held) {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      *reinterpret_cast<uint32_t*>(cn8 + (size_t)row * 384 + c) = 0u;
      *reinterpret_cast<uint32_t*>(condT8 + (size_t)row * 384 + c) = 0u;
    }
    return;
  }
  const float* x = cond + (size_t)row * 384;
  float4 v[3];
  float s = 0.f, ss = 0.f;
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    v[kk] = *reinterpret_cast<const float4*>(x + c);
    s += (v[kk].x + v[kk].y) + (v[kk].z + v[kk].w);
    ss += (v[kk].x * v[kk].x + v[kk].y * v[kk].y) + (v[kk].z * v[kk].z + v[kk].w * v[kk].w);
  }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  const float mean = s * (1.f / 384.f);
  const float inv = rsqrtf(fmaxf(ss * (1.f / 384.f) - mean * mean, 0.f) + 1e-5f);
  const float inv4 = inv * 4.f;
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    *reinterpret_cast<uint32_t*>(cn8 + (size_t)row * 384 + c) = w4F4ToE4m3(
      (v[kk].x - mean) * inv4, (v[kk].y - mean) * inv4,
      (v[kk].z - mean) * inv4, (v[kk].w - mean) * inv4);
    *reinterpret_cast<uint32_t*>(condT8 + (size_t)row * 384 + c) = w4F4ToE4m3(
      v[kk].x, v[kk].y, v[kk].z, v[kk].w);
  }
}

void launchRecyclePrevPair8_384(float* pairBf16, const float* left, const float* right,
                                const float* sc, const float* of, const F8* Wp,
                                int n, float alpha, cudaStream_t stream) {
  constexpr size_t smem = 40960;
  static thread_local bool done = false;
  w4SmemOnce(recyclePrevPair8_384K, done, smem);
  dim3 g((unsigned)n, (unsigned)((n + 63) / 64));
  recyclePrevPair8_384K<<<g, 256, smem, stream>>>(pairBf16, left, right, sc, of, Wp, n, alpha);
}

void launchPaeLnGemm8_384_64(bool pairBf16, const float* pair, const float* sc, const float* of,
                             const F8* Wpae8, float* logits, size_t rows, float alpha, cudaStream_t stream) {
  constexpr size_t smem = 49152;
  unsigned nb = (unsigned)((rows + 63) / 64);
  if (pairBf16) {
    static thread_local bool done = false;
    w4SmemOnce(paeLnGemm8_384_64K<__nv_bfloat16>, done, smem);
    paeLnGemm8_384_64K<__nv_bfloat16><<<nb, 256, smem, stream>>>(pair, sc, of, Wpae8, logits, rows, alpha);
  } else {
    static thread_local bool done = false;
    w4SmemOnce(paeLnGemm8_384_64K<float>, done, smem);
    paeLnGemm8_384_64K<float><<<nb, 256, smem, stream>>>(pair, sc, of, Wpae8, logits, rows, alpha);
  }
}

void launchLayerNormCondF8_384(const float* cond, F8* cn8, F8* condT8, int held, int nCondRows, cudaStream_t stream) {
  unsigned nb = (unsigned)((nCondRows + 7) / 8);
  layerNormCondF8_384K<<<nb, 256, 0, stream>>>(cond, cn8, condT8, held, nCondRows);
}

}  // namespace sm89
