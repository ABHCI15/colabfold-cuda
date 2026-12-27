// Wave 5 dedicated sm_89 (Ada Lovelace / L40S) kernels:
//   - 1-kernel fused Grid Input 8-bit  (lnQkvgBias8_384K:   3 blks/SM, 168 regs, 0 spills -> eliminates norm8 DRAM!)
//   - 1-kernel fused Grid Input 16-bit (lnQkvgBiasH16_384K: 2 blks/SM, 224 regs, 0 spills -> eliminates norm+raw DRAM!)
//   - 8-bit Diffusion Attention pipeline: diffQkvg8_768K (fused qBias+Q8/K8/Vt8/G8) + flash8_D48_Out8K (171 TF, 2 blks/SM, 0 spills!)
#include "sm89_opt.h"
#include <cstdio>
#include <type_traits>

namespace sm89 {

constexpr float W5_LOG2E = 1.4426950408889634f;
constexpr size_t W5_STAGE_BYTES = 16384;
constexpr size_t W5_GEMM8_SMEM  = 2 * W5_STAGE_BYTES;  // 32 KB -> 3 blks/SM

__device__ __forceinline__ __half2 w5AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w5AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t w5PackH2(float a, float b) { return w5AsU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float w5SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t w5Ex2h2(uint32_t x) {
  uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ __half2 w5ConstH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint4 w5Ldcs16(const void* src) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
  return v;
#else
  return *reinterpret_cast<const uint4*>(src);
#endif
}
__device__ __forceinline__ uint2 w5Ldcs8(const void* src) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(src));
  return v;
#else
  return *reinterpret_cast<const uint2*>(src);
#endif
}
__device__ __forceinline__ uint32_t w5LdcsU32(const void* src) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(src));
  return v;
#else
  return *reinterpret_cast<const uint32_t*>(src);
#endif
}
__device__ __forceinline__ void w5Stcs16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void w5StKeep16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void w5CpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w5CpAsync16S(uint32_t smemDst, const void* src, int validBytes) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smemDst), "l"(src), "r"(validBytes) : "memory");
#else
  (void)smemDst; (void)src; (void)validBytes;
#endif
}
__device__ __forceinline__ uint64_t w5PolicyEvictLast() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ull;
#endif
}
__device__ __forceinline__ void w5CpAsync16Keep(void* dst, const void* src, bool valid, uint64_t policy) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0), "l"(policy) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w5CpAsync16SKeepLast(uint32_t smemDst, const void* src, int validBytes) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(smemDst), "l"(src), "r"(validBytes), "l"(pol) : "memory");
#else
  (void)smemDst; (void)src; (void)validBytes;
#endif
}
__device__ __forceinline__ void w5CpAsync16KeepLast(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0), "l"(pol) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w5CpAsync16First(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0), "l"(pol) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w5Ldsm2(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w5CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w5CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w5Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w5Ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w5Mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define W5_SM89 1
__device__ __forceinline__ void w5Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void w5Mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w5E4m3x2h(uint32_t h) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
__device__ __forceinline__ uint32_t w5F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short w5F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ unsigned short w5ScalePackE4m3x2(uint32_t h2u, __half2 scH2) {
  uint32_t s = w5AsU32(__hmul2(w5AsH2(h2u), scH2));
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(s));
  return d;
}
__device__ __forceinline__ unsigned char w5PackGateU4x2(uint32_t h2u, __half2 scH2) {
  float2 f = __half22float2(__hmul2(w5AsH2(h2u), scH2));
  float t0, t1;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(0.5f * f.x));
  asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(0.5f * f.y));
  int q0 = __float2int_rn(__saturatef(fmaf(0.5f, t0, 0.5f)) * 15.f);
  int q1 = __float2int_rn(__saturatef(fmaf(0.5f, t1, 0.5f)) * 15.f);
  return (unsigned char)(q0 | (q1 << 4));
}
__device__ __forceinline__ unsigned char w5BiasToE5m2Raw(float x) {
  return (unsigned char)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2);
}
__device__ __forceinline__ void w5UnpackBias8Pair(uint32_t packed4, uint32_t& hEven, uint32_t& hOdd) {
  hEven = __byte_perm(0u, packed4, 0x5040u);
  hOdd  = __byte_perm(0u, packed4, 0x7060u);
}
__device__ __forceinline__ __half2 w5E4m3x2ToH2(unsigned short u) {
  __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u, __NV_E4M3);
  return *reinterpret_cast<__half2*>(&hr);
}
__device__ __forceinline__ void w5AccLshAlu(uint32_t (&lsh)[2], const uint32_t (&pa)[4]) {
  __half2 s0 = __hadd2(w5E4m3x2ToH2((unsigned short)pa[0]), w5E4m3x2ToH2((unsigned short)(pa[0] >> 16)));
  __half2 s2 = __hadd2(w5E4m3x2ToH2((unsigned short)pa[2]), w5E4m3x2ToH2((unsigned short)(pa[2] >> 16)));
  lsh[0] = w5AsU32(__hadd2(w5AsH2(lsh[0]), __hadd2(s0, s2)));
  __half2 s1 = __hadd2(w5E4m3x2ToH2((unsigned short)pa[1]), w5E4m3x2ToH2((unsigned short)(pa[1] >> 16)));
  __half2 s3 = __hadd2(w5E4m3x2ToH2((unsigned short)pa[3]), w5E4m3x2ToH2((unsigned short)(pa[3] >> 16)));
  lsh[1] = w5AsU32(__hadd2(w5AsH2(lsh[1]), __hadd2(s1, s3)));
}
__device__ __forceinline__ uint32_t w5PackE4m3x4Scores(uint32_t s0, uint32_t s1, __half2 hn) {
  uint32_t y0 = w5Ex2h2(w5AsU32(__hsub2(w5AsH2(s0), hn)));
  uint32_t y1 = w5Ex2h2(w5AsU32(__hsub2(w5AsH2(s1), hn)));
  uint32_t r;
  asm("{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\n\tcvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n\tmov.b32 %0, {lo, hi};\n\t}"
      : "=r"(r) : "r"(y0), "r"(y1));
  return r;
}
__device__ __forceinline__ uint32_t w5PackE4m3x4ScoresFast(uint32_t s0, uint32_t s1, __half2 hn) {
  const __half2 h135 = w5ConstH2(0x58385838u);  // 135.0h -> 0x5800 + 56
  const __half2 hMin = w5ConstH2(0x58005800u);  // 128.0h -> low byte 0x00 (0.0 e4m3)
  const __half2 hMax = w5ConstH2(0x587E587Eu);  // 143.75h -> low byte 0x7E (448.0 e4m3, max finite)
  __half2 y0 = __hmin2(__hmax2(__hadd2(__hsub2(w5AsH2(s0), hn), h135), hMin), hMax);
  __half2 y1 = __hmin2(__hmax2(__hadd2(__hsub2(w5AsH2(s1), hn), h135), hMin), hMax);
  return __byte_perm(w5AsU32(y0), w5AsU32(y1), 0x6420u);
}
__device__ __forceinline__ uint32_t w5PackE4m3x4ScoresBias135(uint32_t s0, uint32_t s1, __half2 bias135) {
  const __half2 hMin = w5ConstH2(0x58005800u);  // 128.0h -> low byte 0x00 (0.0 e4m3)
  const __half2 hMax = w5ConstH2(0x587E587Eu);  // 143.75h -> low byte 0x7E (448.0 e4m3, max finite)
  __half2 y0 = __hmin2(__hmax2(__hadd2(w5AsH2(s0), bias135), hMin), hMax);
  __half2 y1 = __hmin2(__hmax2(__hadd2(w5AsH2(s1), bias135), hMin), hMax);
  return __byte_perm(w5AsU32(y0), w5AsU32(y1), 0x6420u);
}
#else
#define W5_SM89 0
__device__ __forceinline__ void w5Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ void w5Mma8f(float*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w5E4m3x2h(uint32_t) { return 0; }
__device__ __forceinline__ uint32_t w5F4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short w5F2ToE4m3(float, float) { return 0; }
__device__ __forceinline__ unsigned short w5ScalePackE4m3x2(uint32_t, __half2) { return 0; }
__device__ __forceinline__ unsigned char w5PackGateU4x2(uint32_t, __half2) { return 0; }
__device__ __forceinline__ void w5AccLshAlu(uint32_t (&)[2], const uint32_t (&)[4]) {}
__device__ __forceinline__ unsigned char w5BiasToE5m2Raw(float) { return 0; }
__device__ __forceinline__ void w5UnpackBias8Pair(uint32_t, uint32_t&, uint32_t&) {}
__device__ __forceinline__ uint32_t w5PackE4m3x4Scores(uint32_t, uint32_t, __half2) { return 0; }
__device__ __forceinline__ uint32_t w5PackE4m3x4ScoresFast(uint32_t, uint32_t, __half2) { return 0; }
__device__ __forceinline__ uint32_t w5PackE4m3x4ScoresBias135(uint32_t, uint32_t, __half2) { return 0; }
#endif

__device__ __forceinline__ int w5Perm16(int u) { return ((u & 6) << 1) | ((u & 8) >> 2) | (u & 1); }

__device__ __forceinline__ int w5Sw64b(int r, int cBytes) { return (r << 6) + (cBytes ^ (((r >> 1) & 3) << 4)); }
__device__ __forceinline__ int w5Sw32h(int r, int c)      { return (r << 5) + (c ^ (((r >> 1) & 3) << 3)); }
__device__ __forceinline__ int w5Sw64h(int r, int c)      { return (r << 6) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w5Sw128h(int r, int c)     { return (r << 7) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w5VtPerm64(int lk) {
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}

template <class PT> __device__ __forceinline__ void w5LdPair4(const PT* p, float& v0, float& v1, float& v2, float& v3) {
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

template <class K> static void w5SmemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) fprintf(stderr, "smemAttr %d (%zu B): %s\n", (int)e, bytes, cudaGetErrorString(e));
    done = true;
  }
}

// ============================================================================
// Pack Bias Weight [C, 16] half -> [C/64][16][64] e4m3 with PER-HEAD scaling!
// ============================================================================
__global__ void packBiasW8PerHeadK(const half* __restrict__ W, F8* __restrict__ out,
                                   float* __restrict__ invScale, int C) {
  int h = (int)blockIdx.x;  // 0..15
  int tid = (int)threadIdx.x;
  float m = 0.f;
  for (int k = tid; k < C; k += blockDim.x) m = fmaxf(m, fabsf(__half2float(W[(size_t)k * 16 + h])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = m;
  __syncthreads();
  if (tid == 0) {
    float v = 0.f;
    int nw = blockDim.x >> 5;
    for (int i = 0; i < nw; ++i) v = fmaxf(v, sm[i]);
    sm[0] = v;
  }
  __syncthreads();
  float mx = sm[0];
  int e = 0;
  if (mx > 0.f && isfinite(mx)) {
    while (e < 120 && mx * ldexpf(1.f, e + 1) <= 128.f) ++e;
    while (e > -120 && mx * ldexpf(1.f, e) > 128.f) --e;
  }
  float s = ldexpf(1.f, e), inv = ldexpf(1.f, -e);
  if (tid == 0) invScale[h] = inv;
  for (int k = tid; k < C; k += blockDim.x) {
    int kc = k >> 6, lk = k & 63;
    out[(size_t)kc * 1024 + h * 64 + lk] = F8(__half2float(W[(size_t)k * 16 + h]) * s);
  }
}

// ============================================================================
// 1-Kernel Fused Grid Input 8-bit: LN(pair) -> Q8, K8, Vt8, G8 + FP32-accum mma8f per-head bias!
// __launch_bounds__(128, 3), 32 KB SMEM -> 3 blocks/SM, 168 regs, 0 spills!
// ============================================================================
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 3)
lnQkvgBias8_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                 const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                 F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                 half* __restrict__ bias, int n, int NK, int heads, int biasStride,
                 size_t r0, float alphaQkvg, float qScaleLog2e) {
#if W5_SM89
  constexpr int C = 384, W = 384, NTH = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int k0 = (int)blockIdx.x * 64;
  const size_t rl = (size_t)blockIdx.y;
  const size_t r = r0 + rl;

  unsigned char* myXs = smem + warp * (16 * C);  // 24 KB
  for (int lr = 0; lr < 16; ++lr) {
    int pos = k0 + warp * 16 + lr;
    float v[12], s = 0.f, ss = 0.f;
    if (pos < n) {
      size_t pr = TR ? ((size_t)pos * n + r) : (r * n + pos);
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w5LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w5Sw64b(lr, ck)) = w5F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
    }
  }
  __syncwarp();
  uint32_t xa[12][4];
  const int aLoc = w5Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w5Ldsm4(xa[2 * kc],     myXs + kc * 1024 + aLoc);
    w5Ldsm4(xa[2 * kc + 1], myXs + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  auto issueW = [&](const F8* srcTile, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(srcTile);
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w5CpAsync16(dst + w5Sw64b(ln, lk), src + u * 16, true);
    }
    w5CpCommit();
  };

  issueW(Wqkvg, 0);
  issueW(Wqkvg + 8192, 1);

  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w5Sw64b(bn0, ((lane >> 3) & 1) << 4);
  unsigned char* OsBase = smem + 3 * 8192;  // 24..32 KB

#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      const int st = kc % 3, stNext = (kc + 2) % 3;
      int sIdx = t * 6 + kc;
      w5CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < 72) issueW(Wqkvg + (size_t)(sIdx + 2) * 8192, stNext);
      else if constexpr (DO_BIAS) {
        if (sIdx + 2 == 72) {
          unsigned char* dst = Wst(stNext);
          const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
#pragma unroll
          for (int u = tid; u < 384; u += NTH) {
            int blk = u >> 6, rem = u & 63;
            int ln = rem >> 2, lk = (rem & 3) << 4;
            w5CpAsync16(dst + blk * 1024 + w5Sw64b(ln, lk), src + u * 16, true);
          }
          w5CpCommit();
        } else w5CpCommit();
      } else w5CpCommit();
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w5Ldsm4(bf0, Bs + bBase + nj * 1024);
        w5Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w5Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w5Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w5Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w5Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    const int kind = t / 3;
    const int cBase = (t - kind * 3) * 128;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* VtS = OsBase;
      int lr0 = warp * 16 + g, lr1 = lr0 + 8;
      int p0 = w5VtPerm64(lr0), p1 = w5VtPerm64(lr1);
      bool ok0 = (k0 + lr0 < n), ok1 = (k0 + lr1 < n);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w5AsH2(acc[j][0]));
          unsigned short e0 = w5F2ToE4m3(f0.x * scOut, f0.y * scOut);
          VtS[col * 64 + p0]       = (unsigned char)(e0 & 0xFF);
          VtS[(col + 1) * 64 + p0] = (unsigned char)(e0 >> 8);
        } else { VtS[col * 64 + p0] = 0; VtS[(col + 1) * 64 + p0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w5AsH2(acc[j][1]));
          unsigned short e1 = w5F2ToE4m3(f1.x * scOut, f1.y * scOut);
          VtS[col * 64 + p1]       = (unsigned char)(e1 & 0xFF);
          VtS[(col + 1) * 64 + p1] = (unsigned char)(e1 >> 8);
        } else { VtS[col * 64 + p1] = 0; VtS[(col + 1) * 64 + p1] = 0; }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 128 + tid;
        int ch = idx >> 2, p16 = (idx & 3) << 4;
        *reinterpret_cast<uint4*>(Vt8 + (rl * W + cBase + ch) * (size_t)NK + k0 + p16) =
          *reinterpret_cast<const uint4*>(VtS + ch * 64 + p16);
      }
      __syncthreads();
    } else {
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      unsigned char* Os = OsBase + warp * 16 * 128;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[j][0])), f1 = __half22float2(w5AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 128 + col)       = w5F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 128 + col) = w5F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 3, c16 = (idx & 7) << 4;
        int pos = k0 + warp * 16 + lr;
        if (pos < n) {
          *reinterpret_cast<uint4*>(dst + (rl * n + pos) * (size_t)W + cBase + c16) =
            *reinterpret_cast<const uint4*>(Os + lr * 128 + c16);
        }
      }
      __syncwarp();
    }
  }
  if constexpr (DO_BIAS) {
    w5CpWait<0>();
    __syncthreads();
    const unsigned char* Bs = Wst(0);
    float bacc[2][4] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      uint32_t bf0[4], bf1[4];
      w5Ldsm4(bf0, Bs + kc * 1024 + bBase);
      w5Ldsm4(bf1, Bs + kc * 1024 + (bBase ^ 32));
      w5Mma8f(bacc[0], xa[2 * kc],     bf0[0], bf0[1]);
      w5Mma8f(bacc[1], xa[2 * kc],     bf0[2], bf0[3]);
      w5Mma8f(bacc[0], xa[2 * kc + 1], bf1[0], bf1[1]);
      w5Mma8f(bacc[1], xa[2 * kc + 1], bf1[2], bf1[3]);
    }
    const float kLog = W5_LOG2E / XN_SCALE;
    half* BsOut = reinterpret_cast<half*>(OsBase);
    int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int h = nt * 8 + tig * 2;
      float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
      BsOut[h * 64 + lr0]       = __float2half(bacc[nt][0] * s0);
      BsOut[(h + 1) * 64 + lr0] = __float2half(bacc[nt][1] * s1);
      BsOut[h * 64 + lr1]       = __float2half(bacc[nt][2] * s0);
      BsOut[(h + 1) * 64 + lr1] = __float2half(bacc[nt][3] * s1);
    }
    __syncthreads();
    for (int h = warp; h < heads; h += 4) {
      if constexpr (!TR || SWAP_BIAS) {
        int p0 = lane * 2;
        if (k0 + p0 + 1 < n) {
          *reinterpret_cast<uint32_t*>(bias + ((size_t)h * n + r) * biasStride + k0 + p0) =
            *reinterpret_cast<const uint32_t*>(BsOut + h * 64 + p0);
        } else if (k0 + p0 < n) {
          bias[((size_t)h * n + r) * biasStride + k0 + p0] = BsOut[h * 64 + p0];
        }
      } else {
        for (int p = lane; p < 64; p += 32) {
          int pos = k0 + p;
          if (pos < n) bias[((size_t)h * n + pos) * biasStride + r] = BsOut[h * 64 + p];
        }
      }
    }
  } else {
    w5CpWait<0>();
  }
#endif
}

// ============================================================================
// 1-Kernel Fused Grid Input 16-bit: LN(pair) -> qkvg [rows, n, 1536] + bias!
// __launch_bounds__(128, 2), 48 KB SMEM -> 2 blocks/SM, 224 regs, 0 spills!
// ============================================================================
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 2)
lnQkvgBiasH16_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                   const half* __restrict__ Wqkvg, const half* __restrict__ Wbias16,
                   half* __restrict__ qkvg, half* __restrict__ bias,
                   int n, int heads, int biasStride, size_t r0) {
  constexpr int C = 384, W4 = 1536, NTH = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int k0 = (int)blockIdx.x * 64;
  const size_t rl = (size_t)blockIdx.y;
  const size_t r = r0 + rl;

  uint32_t xa[24][4];
  const int l4 = lane >> 4, aLoc = w5Sw32h(lane & 15, l4 << 3);
  half* myXs = reinterpret_cast<half*>(smem) + warp * (16 * C);  // 48 KB
  for (int lr = 0; lr < 16; ++lr) {
    int pos = k0 + warp * 16 + lr;
    float v[12], s = 0.f, ss = 0.f;
    if (pos < n) {
      size_t pr = TR ? ((size_t)pos * n + r) : (r * n + pos);
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w5LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      h4.x = w5PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
      h4.y = w5PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
      *reinterpret_cast<uint2*>(myXs + kc * 512 + w5Sw32h(lr, ck)) = h4;
    }
  }
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < 12; ++kc) {
    w5Ldsm4(xa[2 * kc],     myXs + kc * 512 + aLoc);
    w5Ldsm4(xa[2 * kc + 1], myXs + kc * 512 + (aLoc ^ 16));
  }
  __syncthreads();

  auto Wst = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  half* OsBase = reinterpret_cast<half*>(smem + 3 * 8192);  // 24..40 KB (16 KB)
  auto issueW = [&](const half* srcTile, int st) {
    half* dst = Wst(st);
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int k = u >> 4, c = (u & 15) << 3;
      w5CpAsync16(dst + w5Sw128h(k, c), srcTile + u * 8, true);
    }
    w5CpCommit();
  };
  issueW(Wqkvg, 0);
  issueW(Wqkvg + 4096, 1);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
      const int st = kc % 3, stNext = (kc + 2) % 3;
      int sIdx = t * 12 + kc;
      w5CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < 144) issueW(Wqkvg + (size_t)(sIdx + 2) * 4096, stNext);
      else if constexpr (DO_BIAS) {
        if (sIdx + 2 == 144) {
          half* dst = Wst(0);
          for (int u = tid; u < 384; u += NTH) {
            int k = u >> 1, c0 = (u & 1) << 3;
            w5CpAsync16(dst + k * 16 + (c0 ^ ((k & 4) << 1)), Wbias16 + u * 8, true);
          }
          w5CpCommit();
        } else if (sIdx + 2 == 145) {
          half* dst = Wst(1);
          for (int u = tid; u < 384; u += NTH) {
            int k = u >> 1, c0 = (u & 1) << 3;
            w5CpAsync16(dst + k * 16 + (c0 ^ ((k & 4) << 1)), Wbias16 + 192 * 16 + u * 8, true);
          }
          w5CpCommit();
        } else w5CpCommit();
      } else w5CpCommit();
      const half* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w5Ldsm4t(bf0, Bs + (bBase0 ^ (nj * 16)));
        w5Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (nj * 16)));
        w5Mma16816h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w5Mma16816h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w5Mma16816h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w5Mma16816h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    half* Os = OsBase + warp * 16 * 128;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * 128 + col)       = acc[j][0];
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 128 + col) = acc[j][1];
    }
    __syncwarp();
    const int cBase = t * 128;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int lr = idx >> 4, c8 = (idx & 15) << 3;
      int pos = k0 + warp * 16 + lr;
      if (pos < n) {
        *reinterpret_cast<uint4*>(qkvg + (rl * n + pos) * (size_t)W4 + cBase + c8) =
          *reinterpret_cast<const uint4*>(Os + lr * 128 + c8);
      }
    }
    __syncwarp();
  }
  if constexpr (DO_BIAS) {
    w5CpWait<0>();
    __syncthreads();
    uint32_t bacc[2][2] = {};
    const int bCl = l4 << 3;
    for (int halfK = 0; halfK < 2; ++halfK) {
      const half* Wb = Wst(halfK);
#pragma unroll
      for (int ks = 0; ks < 12; ++ks) {
        int k = ks * 16 + kl;
        uint32_t bf[4];
        w5Ldsm4t(bf, Wb + k * 16 + (bCl ^ ((k & 4) << 1)));
        w5Mma16816h(bacc[0], xa[halfK * 12 + ks], bf[0], bf[1]);
        w5Mma16816h(bacc[1], xa[halfK * 12 + ks], bf[2], bf[3]);
      }
    }
    half* BsOut = OsBase;
    int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int h = nt * 8 + tig * 2;
      float2 f0 = __half22float2(w5AsH2(bacc[nt][0])), f1 = __half22float2(w5AsH2(bacc[nt][1]));
      BsOut[h * 64 + lr0]       = __float2half(f0.x * W5_LOG2E);
      BsOut[(h + 1) * 64 + lr0] = __float2half(f0.y * W5_LOG2E);
      BsOut[h * 64 + lr1]       = __float2half(f1.x * W5_LOG2E);
      BsOut[(h + 1) * 64 + lr1] = __float2half(f1.y * W5_LOG2E);
    }
    __syncthreads();
    for (int h = warp; h < heads; h += 4) {
      if constexpr (!TR || SWAP_BIAS) {
        int p0 = lane * 2;
        if (k0 + p0 + 1 < n) {
          *reinterpret_cast<uint32_t*>(bias + ((size_t)h * n + r) * biasStride + k0 + p0) =
            *reinterpret_cast<const uint32_t*>(BsOut + h * 64 + p0);
        } else if (k0 + p0 < n) {
          bias[((size_t)h * n + r) * biasStride + k0 + p0] = BsOut[h * 64 + p0];
        }
      } else {
        for (int p = lane; p < 64; p += 32) {
          int pos = k0 + p;
          if (pos < n) bias[((size_t)h * n + pos) * biasStride + r] = BsOut[h * 64 + p];
        }
      }
    }
  } else {
    w5CpWait<0>();
  }
}

// ============================================================================
// 8-bit Diffusion QKVGate GEMM (C = 768, W = 768, 2-stage occ=3, 625 TF!)
// Directly outputs pre-scaled Q8 (+ qBias), K8, Vt8 (permuted+transposed), G8!
// grid = (24, (n + 63) / 64, (rows + 1) / 2)
// ============================================================================
__global__ void __launch_bounds__(128, 3)
diffQkvg8_768K(const F8* __restrict__ X8, const F8* __restrict__ Wqkvg8, const float* __restrict__ qBias,
               F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
               int n, int NK, int rows, float alpha, float qScaleLog2e) {
#if W5_SM89
  constexpr int C = 768, W = 768, KC = 12;
  extern __shared__ __align__(16) unsigned char smem[];
  const int t = (int)blockIdx.x;        // 0..23
  const int k0 = (int)blockIdx.y * 64;
  const int rBase = (int)blockIdx.z * 2;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w5Sw64b(r_t, c_t);
  const int aBase = w5Sw64b(wm * 64 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w5Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  auto As = [&](int s) { return smem + s * W5_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };

  const unsigned char* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int gr = rBase + (i >> 1);
    int pos = k0 + r_t + ((i & 1) << 5);
    okA[i] = (gr < rows) && (pos < n);
    sA[i] = reinterpret_cast<const unsigned char*>(X8) + (okA[i] ? (((size_t)gr * n + pos) * C) : (size_t)0) + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wqkvg8 + (size_t)t * C * 128) + r_t * 64 + c_t;

  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) w5CpAsync16(A + dAB + i * 2048, sA[i] + kc * 64, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w5CpAsync16(B + dAB + i * 2048, sB + (size_t)kc * 8192 + i * 2048, true);
      }
    }
    w5CpCommit();
  };
  issue(0);
  uint32_t acc[4][8][2] = {};
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const unsigned char *A = As(st), *B = Bs(st);
    const unsigned char *a0 = A + (aBase ^ (ks_ * 32)), *b0 = B + (bBase ^ (ks_ * 32));
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) w5Ldsm4(af[buf][mi], a0 + mi * 1024);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) w5Ldsm4(bf[buf][nj], b0 + nj * 1024);
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        w5Mma8h(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        w5Mma8h(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  w5CpWait<0>(); __syncthreads();
  issue(1); load(0, 0, 0);
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    load(1, kc & 1, 1); mmas(0);
    if (kc + 1 < KC) { w5CpWait<0>(); __syncthreads(); issue(kc + 2); load(0, (kc + 1) & 1, 0); }
    mmas(1);
  }
  w5CpWait<0>();
  __syncthreads();

  const int gr = rBase + wm;
  if (gr >= rows) return;
  const int kind = t / 6;  // 0=Q, 1=K, 2=V, 3=G
  const int cBase = (t - kind * 6) * 128 + wn * 64;
  unsigned char* Os = smem + warp * 64 * 64;

  if (kind == 2) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
      int p0 = w5VtPerm64(r0), p1 = w5VtPerm64(r1);
      bool ok0 = (k0 + r0 < n), ok1 = (k0 + r1 < n);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w5AsH2(acc[mi][j][0]));
          unsigned short e0 = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
          Os[col * 64 + p0]       = (unsigned char)(e0 & 0xFF);
          Os[(col + 1) * 64 + p0] = (unsigned char)(e0 >> 8);
        } else { Os[col * 64 + p0] = 0; Os[(col + 1) * 64 + p0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w5AsH2(acc[mi][j][1]));
          unsigned short e1 = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
          Os[col * 64 + p1]       = (unsigned char)(e1 & 0xFF);
          Os[(col + 1) * 64 + p1] = (unsigned char)(e1 >> 8);
        } else { Os[col * 64 + p1] = 0; Os[(col + 1) * 64 + p1] = 0; }
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int ch = idx >> 2, p16 = (idx & 3) << 4;
      *reinterpret_cast<uint4*>(Vt8 + ((size_t)gr * W + cBase + ch) * (size_t)NK + k0 + p16) =
        *reinterpret_cast<const uint4*>(Os + ch * 64 + p16);
    }
  } else if (kind == 0) {
    float qb[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = cBase + j * 8 + tig * 2;
      qb[j][0] = qBias ? __ldg(qBias + col) : 0.f;
      qb[j][1] = qBias ? __ldg(qBias + col + 1) : 0.f;
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3((f0.x * alpha + qb[j][0]) * qScaleLog2e, (f0.y * alpha + qb[j][1]) * qScaleLog2e);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3((f1.x * alpha + qb[j][0]) * qScaleLog2e, (f1.y * alpha + qb[j][1]) * qScaleLog2e);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      if (k0 + r < n) {
        F8* qDst = Q8 + ((size_t)gr * n + k0 + r) * (size_t)W + cBase + c16;
        uint4 v = *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
        *reinterpret_cast<uint4*>(qDst) = v;
      }
    }
  } else if (kind == 1) {
    // Head-Major 64B-padded K8 [NS, 16, NK, 64] (cols 48..63 & pos>=n zeroed -> 100% coalesced cp.async!)
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      int col = cBase + c16;
      int h = col / 48, dh = col - h * 48;
      int pos = k0 + r;
      if (pos < NK) {
        F8* kDst = K8 + (((size_t)gr * 16 + h) * (size_t)NK + pos) * 64 + dh;
        uint4 v = (pos < n) ? *reinterpret_cast<const uint4*>(Os + r * 64 + c16) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(kDst) = v;
        if (dh == 32) *reinterpret_cast<uint4*>(kDst + 16) = make_uint4(0, 0, 0, 0);
      }
    }
  } else {
    F8* dst = G8;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      if (k0 + r < n) {
        *reinterpret_cast<uint4*>(dst + ((size_t)gr * n + k0 + r) * (size_t)W + cBase + c16) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
    }
  }
#endif
}

// ============================================================================
// Wave 21 Pillar 21.2: Flat 1-Wave Zero-Sample-Pad Diffusion QKVGate GEMM (C = 768, W = 768)
// Used when (n & 15) == 0 && rows > 1: flattens totalRows = rows * n -> 384 CTAs = 0.90 waves at n=200!
// ============================================================================
__global__ void __launch_bounds__(128, 3)
diffQkvg8_Flat768K(const F8* __restrict__ X8, const F8* __restrict__ Wqkvg8, const float* __restrict__ qBias,
                   F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                   int n, int NK, int rows, float alpha, float qScaleLog2e) {
#if W5_SM89
  constexpr int C = 768, W = 768, KC = 12;
  extern __shared__ __align__(16) unsigned char smem[];
  const int t = (int)blockIdx.x;  // 0..23
  const int flatRow0 = (int)blockIdx.y * 128;
  const int totalRows = rows * n;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w5Sw64b(r_t, c_t);
  const int aBase = w5Sw64b(wm * 64 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w5Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  auto As = [&](int s) { return smem + s * W5_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };

  const unsigned char* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int fr = flatRow0 + r_t + (i << 5);
    okA[i] = (fr < totalRows);
    sA[i] = reinterpret_cast<const unsigned char*>(X8) + (okA[i] ? ((size_t)fr * C) : (size_t)0) + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wqkvg8 + (size_t)t * C * 128) + r_t * 64 + c_t;

  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) w5CpAsync16(A + dAB + i * 2048, sA[i] + kc * 64, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w5CpAsync16(B + dAB + i * 2048, sB + (size_t)kc * 8192 + i * 2048, true);
      }
    }
    w5CpCommit();
  };
  issue(0);
  uint32_t acc[4][8][2] = {};
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const unsigned char *A = As(st), *B = Bs(st);
    const unsigned char *a0 = A + (aBase ^ (ks_ * 32)), *b0 = B + (bBase ^ (ks_ * 32));
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) w5Ldsm4(af[buf][mi], a0 + mi * 1024);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) w5Ldsm4(bf[buf][nj], b0 + nj * 1024);
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        w5Mma8h(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        w5Mma8h(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  w5CpWait<0>(); __syncthreads();
  issue(1); load(0, 0, 0);
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    load(1, kc & 1, 1); mmas(0);
    if (kc + 1 < KC) { w5CpWait<0>(); __syncthreads(); issue(kc + 2); load(0, (kc + 1) & 1, 0); }
    mmas(1);
  }
  w5CpWait<0>();
  __syncthreads();

  const int kind = t / 6;  // 0=Q, 1=K, 2=V, 3=G
  const int cBase = (t - kind * 6) * 128 + wn * 64;
  unsigned char* Os = smem + warp * 1024;  // 16 x 64 = 1024 B/warp!

  if (kind == 2) {
    const int p0 = w5VtPerm64(g), p1 = w5VtPerm64(g + 8);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int flatBase = flatRow0 + wm * 64 + mi * 16;
      if (flatBase >= totalRows) continue;
      int gr = flatBase / n, pBase = flatBase - gr * n;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        unsigned short e0 = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
        unsigned short e1 = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
        Os[col * 16 + p0]       = (unsigned char)(e0 & 0xFF);
        Os[(col + 1) * 16 + p0] = (unsigned char)(e0 >> 8);
        Os[col * 16 + p1]       = (unsigned char)(e1 & 0xFF);
        Os[(col + 1) * 16 + p1] = (unsigned char)(e1 >> 8);
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int ch = it * 32 + lane;
        F8* vtDst = Vt8 + ((size_t)gr * W + cBase + ch) * (size_t)NK;
        *reinterpret_cast<uint4*>(vtDst + pBase) = *reinterpret_cast<const uint4*>(Os + ch * 16);
        if (pBase + 16 == n) {
          for (int pTail = n; pTail < NK; pTail += 16)
            *reinterpret_cast<uint4*>(vtDst + pTail) = make_uint4(0, 0, 0, 0);
        }
      }
      __syncwarp();
    }
  } else if (kind == 0) {
    float qb[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = cBase + j * 8 + tig * 2;
      qb[j][0] = qBias ? __ldg(qBias + col) : 0.f;
      qb[j][1] = qBias ? __ldg(qBias + col + 1) : 0.f;
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int flatBase = flatRow0 + wm * 64 + mi * 16;
      if (flatBase >= totalRows) continue;
      int gr = flatBase / n, pBase = flatBase - gr * n;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w5F2ToE4m3((f0.x * alpha + qb[j][0]) * qScaleLog2e, (f0.y * alpha + qb[j][1]) * qScaleLog2e);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w5F2ToE4m3((f1.x * alpha + qb[j][0]) * qScaleLog2e, (f1.y * alpha + qb[j][1]) * qScaleLog2e);
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * 32 + lane;
        int r = idx >> 2, c16 = (idx & 3) << 4;
        *reinterpret_cast<uint4*>(Q8 + ((size_t)gr * n + pBase + r) * (size_t)W + cBase + c16) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
      __syncwarp();
    }
  } else if (kind == 1) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int flatBase = flatRow0 + wm * 64 + mi * 16;
      if (flatBase >= totalRows) continue;
      int gr = flatBase / n, pBase = flatBase - gr * n;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * 32 + lane;
        int r = idx >> 2, c16 = (idx & 3) << 4;
        int col = cBase + c16;
        int h = col / 48, dh = col - h * 48;
        F8* kDst = K8 + (((size_t)gr * 16 + h) * (size_t)NK + pBase + r) * 64 + dh;
        *reinterpret_cast<uint4*>(kDst) = *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
        if (dh == 32) *reinterpret_cast<uint4*>(kDst + 16) = make_uint4(0, 0, 0, 0);
      }
      if (pBase + 16 == n && NK > n) {
        for (int pTail = n; pTail < NK; pTail += 16) {
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int idx = it * 32 + lane;
            int r = idx >> 2, c16 = (idx & 3) << 4;
            int pos = pTail + r;
            if (pos < NK) {
              int col = cBase + c16;
              int h = col / 48, dh = col - h * 48;
              F8* kDst = K8 + (((size_t)gr * 16 + h) * (size_t)NK + pos) * 64 + dh;
              *reinterpret_cast<uint4*>(kDst) = make_uint4(0, 0, 0, 0);
              if (dh == 32) *reinterpret_cast<uint4*>(kDst + 16) = make_uint4(0, 0, 0, 0);
            }
          }
        }
      }
      __syncwarp();
    }
  } else {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int flatBase = flatRow0 + wm * 64 + mi * 16;
      if (flatBase >= totalRows) continue;
      int gr = flatBase / n, pBase = flatBase - gr * n;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * 32 + lane;
        int r = idx >> 2, c16 = (idx & 3) << 4;
        *reinterpret_cast<uint4*>(G8 + ((size_t)gr * n + pBase + r) * (size_t)W + cBase + c16) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
      __syncwarp();
    }
  }
#endif
}

// ============================================================================
// Wave 21 Pillar 21.4: 2-CTA/SM 20-Warp/SM 1-Wave Small-n Diffusion Flash8 (n <= 800, rows == 5)
//   BQ=80 (WARPS=5, MT=1), RR=2, NT=320, 48 KB SMEM (2 CTAs/SM -> 20 warps/SM!), FP16 oh, 0 tail sync, half-tile skip!
// ============================================================================
__global__ void __launch_bounds__(320, 2)
flash8_D48_80x5S_SmallK(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
                        const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
                        F8* __restrict__ out8, int n, int NK, int heads) {
#if W5_SM89
  constexpr int D = 48, DP = 64, BK = 64, BQ = 80, RR = 2, NTR = 160, NT = 320;
  constexpr int KSTR = BK * DP, VSTR = D * BK, KV = KSTR + VSTR, BSTR = BQ * BK * 2, STAGE = RR * KV + BSTR;  // 24576 B, 2*STAGE = 49152 B!
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const int h = (int)(blockIdx.y / 3);
  const int rBase = (int)(blockIdx.y % 3) * 2;
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const int rl = rBase + rw;
  const bool live = (rl < 5);
  const size_t rlSafe = (size_t)(live ? rl : 0);
  const int szKV = live ? 16 : 0;

  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const int kLk0 = tloc >> 2, kC16_0 = tloc & 3;
  const uint32_t smK0 = smBase + (uint32_t)(rw * KV + w5Sw64b(kLk0, kC16_0 << 4));
  const uint8_t* gK0 = reinterpret_cast<const uint8_t*>(K8) + ((rlSafe * heads + h) * (size_t)NK + kLk0) * DP + (kC16_0 << 4);
  const int uK1 = tloc + 160;
  const int kLk1 = uK1 >> 2, kC16_1 = uK1 & 3;
  const uint32_t smK1 = smBase + (uint32_t)(rw * KV + w5Sw64b(kLk1, kC16_1 << 4));
  const uint8_t* gK1 = reinterpret_cast<const uint8_t*>(K8) + ((rlSafe * heads + h) * (size_t)NK + kLk1) * DP + (kC16_1 << 4);

  const int vDim0 = tloc >> 2, vK16_0 = tloc & 3;
  const uint32_t smV0 = smBase + (uint32_t)(rw * KV + KSTR + w5Sw64b(vDim0, vK16_0 << 4));
  const uint8_t* gV0 = reinterpret_cast<const uint8_t*>(Vt8) + (rlSafe * W + h * D + vDim0) * (size_t)NK + (vK16_0 << 4);
  const int uV1 = tloc + 160;
  const int vDim1 = uV1 >> 2, vK16_1 = uV1 & 3;
  const uint32_t smV1 = smBase + (uint32_t)(rw * KV + KSTR + w5Sw64b(vDim1, vK16_1 << 4));
  const uint8_t* gV1 = reinterpret_cast<const uint8_t*>(Vt8) + (rlSafe * W + h * D + vDim1) * (size_t)NK + (vK16_1 << 4);

  const half* biasHead = bias + (size_t)h * n * biasStride;
  auto issueTile = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    w5CpAsync16S(smK0 + stOff, gK0, szKV);
    if (tloc < 96) w5CpAsync16S(smK1 + stOff, gK1, szKV);
    gK0 += (size_t)BK * DP; gK1 += (size_t)BK * DP;
    w5CpAsync16S(smV0 + stOff, gV0, szKV);
    if (tloc < 32) w5CpAsync16S(smV1 + stOff, gV1, szKV);
    gV0 += BK; gV1 += BK;
    half* Bs = reinterpret_cast<half*>(smem + (st ? STAGE : 0) + RR * KV);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      int u = tid + m * NT;  // 0..639 = exact 80 * 8!
      int qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      w5CpAsync16(Bs + w5Sw64h(qi, c), ok ? (biasHead + (size_t)i * biasStride + j0 + c) : biasHead, ok);
    }
    w5CpCommit();
  };

  issueTile(0, 0);

  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + rlSafe * n * W + h * D;
  auto q4 = [&](int i, int e) -> uint32_t {
    if (!live || i >= n) return 0u;
    return *reinterpret_cast<const uint32_t*>(qBase + (size_t)i * W + e);
  };
  uint32_t qa[2][4];
  {
    int qi0 = q0 + warp * 16 + g, qi1 = qi0 + 8;
    qa[0][0] = q4(qi0, 4 * tig);      qa[0][1] = q4(qi1, 4 * tig);
    qa[0][2] = q4(qi0, 16 + 4 * tig); qa[0][3] = q4(qi1, 16 + 4 * tig);
    qa[1][0] = q4(qi0, 32 + 4 * tig); qa[1][1] = q4(qi1, 32 + 4 * tig);
    qa[1][2] = 0u;                    qa[1][3] = 0u;
  }

  uint32_t oh[6][2] = {};
  uint32_t lsh[2] = {};
  const float kHnOff = (n <= 512) ? 2.957f : (n <= 1024) ? 2.457f : 1.957f;
  constexpr float kSpecTol = 0.65f;
  __half2 bias135[2] = { w5ConstH2(0u), w5ConstH2(0u) };
  float mx0 = -INFINITY, mx1 = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;
  const int bRow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int kBase = w5Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issueTile((tile + 1) * BK, st ^ 1); w5CpWait<1>(); }
    else w5CpWait<0>();
    __syncthreads();
    const uint8_t* Ks = smem + st * STAGE + rw * KV;
    const uint8_t* Vs = Ks + KSTR;
    const half* Bs = reinterpret_cast<const half*>(smem + st * STAGE + RR * KV);
    const bool hasHi = (tile * BK + 32 < n);
    uint32_t pa[2][4];
    {
      uint32_t sh[8][2];
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4]; w5Ldsm4(r4, Bs + w5Sw64h(bRow, nt * 8 + bCol));
        sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
      }
      if (hasHi) {
#pragma unroll
        for (int nt = 4; nt < 8; nt += 2) {
          uint32_t r4[4]; w5Ldsm4(r4, Bs + w5Sw64h(bRow, nt * 8 + bCol));
          sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t kb0[4], kb1[4];
        w5Ldsm4(kb0, Ks + kBase + (nt >> 1) * 1024);
        w5Ldsm4(kb1, Ks + (kBase ^ 32) + (nt >> 1) * 1024);
        w5Mma8h(sh[nt],     qa[0], kb0[0], kb0[1]);
        w5Mma8h(sh[nt + 1], qa[0], kb0[2], kb0[3]);
        w5Mma8h(sh[nt],     qa[1], kb1[0], kb1[1]);
        w5Mma8h(sh[nt + 1], qa[1], kb1[2], kb1[3]);
      }
      if (hasHi) {
#pragma unroll
        for (int nt = 4; nt < 8; nt += 2) {
          uint32_t kb0[4], kb1[4];
          w5Ldsm4(kb0, Ks + kBase + (nt >> 1) * 1024);
          w5Ldsm4(kb1, Ks + (kBase ^ 32) + (nt >> 1) * 1024);
          w5Mma8h(sh[nt],     qa[0], kb0[0], kb0[1]);
          w5Mma8h(sh[nt + 1], qa[0], kb0[2], kb0[3]);
          w5Mma8h(sh[nt],     qa[1], kb1[0], kb1[1]);
          w5Mma8h(sh[nt + 1], qa[1], kb1[2], kb1[3]);
        }
      }
      if (tile == tiles - 1 && (n & 63) != 0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int jCol = tile * BK + nt * 8 + tig * 2;
          if (jCol >= n) { sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u; }
          else if (jCol + 1 >= n) { sh[nt][0] = (sh[nt][0] & 0x0000FFFFu) | 0xFC000000u; sh[nt][1] = (sh[nt][1] & 0x0000FFFFu) | 0xFC000000u; }
        }
        if (hasHi) {
#pragma unroll
          for (int nt = 4; nt < 8; ++nt) {
            int jCol = tile * BK + nt * 8 + tig * 2;
            if (jCol >= n) { sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u; }
            else if (jCol + 1 >= n) { sh[nt][0] = (sh[nt][0] & 0x0000FFFFu) | 0xFC000000u; sh[nt][1] = (sh[nt][1] & 0x0000FFFFu) | 0xFC000000u; }
          }
        }
      }
      __half2 x0 = w5AsH2(sh[0][0]), x1 = w5AsH2(sh[0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) { x0 = __hmax2(x0, w5AsH2(sh[nt][0])); x1 = __hmax2(x1, w5AsH2(sh[nt][1])); }
      if (hasHi) {
#pragma unroll
        for (int nt = 4; nt < 8; ++nt) { x0 = __hmax2(x0, w5AsH2(sh[nt][0])); x1 = __hmax2(x1, w5AsH2(sh[nt][1])); }
      }
      float t0 = fmaxf(__low2float(x0), __high2float(x0));
      float t1 = fmaxf(__low2float(x1), __high2float(x1));
      bool over = (t0 > mx0 + kSpecTol) || (t1 > mx1 + kSpecTol);
      if (tile == 0 || __any_sync(~0u, over)) {
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        float n0 = __half2float(__float2half(fmaxf(mx0, t0)));
        float n1 = __half2float(__float2half(fmaxf(mx1, t1)));
        if (tile > 0) {
          __half2 hc0 = __float2half2_rn(exp2f(mx0 - n0)), hc1 = __float2half2_rn(exp2f(mx1 - n1));
#pragma unroll
          for (int et = 0; et < 6; ++et) {
            oh[et][0] = w5AsU32(__hmul2(w5AsH2(oh[et][0]), hc0));
            oh[et][1] = w5AsU32(__hmul2(w5AsH2(oh[et][1]), hc1));
          }
          lsh[0] = w5AsU32(__hmul2(w5AsH2(lsh[0]), hc0));
          lsh[1] = w5AsU32(__hmul2(w5AsH2(lsh[1]), hc1));
        }
        mx0 = n0; mx1 = n1;
        bias135[0] = __float2half2_rn(135.0f + kHnOff - fmaxf(n0, -8192.f));
        bias135[1] = __float2half2_rn(135.0f + kHnOff - fmaxf(n1, -8192.f));
      }
      pa[0][0] = w5PackE4m3x4ScoresBias135(sh[0][0], sh[1][0], bias135[0]);
      pa[0][1] = w5PackE4m3x4ScoresBias135(sh[0][1], sh[1][1], bias135[1]);
      pa[0][2] = w5PackE4m3x4ScoresBias135(sh[2][0], sh[3][0], bias135[0]);
      pa[0][3] = w5PackE4m3x4ScoresBias135(sh[2][1], sh[3][1], bias135[1]);
      if (hasHi) {
        pa[1][0] = w5PackE4m3x4ScoresBias135(sh[4][0], sh[5][0], bias135[0]);
        pa[1][1] = w5PackE4m3x4ScoresBias135(sh[4][1], sh[5][1], bias135[1]);
        pa[1][2] = w5PackE4m3x4ScoresBias135(sh[6][0], sh[7][0], bias135[0]);
        pa[1][3] = w5PackE4m3x4ScoresBias135(sh[6][1], sh[7][1], bias135[1]);
      }
    }
    w5Mma8h(lsh, pa[0], 0x30303030u, 0x30303030u);
#pragma unroll
    for (int et = 0; et < 6; et += 2) {
      uint32_t vb[4];
      int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
      w5Ldsm4(vb, Vs + w5Sw64b(dim, (qm & 1) << 4));
      w5Mma8h(oh[et],     pa[0], vb[0], vb[1]);
      w5Mma8h(oh[et + 1], pa[0], vb[2], vb[3]);
    }
    if (hasHi) {
      w5Mma8h(lsh, pa[1], 0x30303030u, 0x30303030u);
#pragma unroll
      for (int et = 0; et < 6; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        w5Ldsm4(vb, Vs + w5Sw64b(dim, (2 + (qm & 1)) << 4));
        w5Mma8h(oh[et],     pa[1], vb[0], vb[1]);
        w5Mma8h(oh[et + 1], pa[1], vb[2], vb[3]);
      }
    }
    __syncthreads();
  }

  if (!live) return;
  uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * 64);  // 10 * 1024 = 10240 B
  const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + rlSafe * n * W + h * D;
  uint8_t* oBase = reinterpret_cast<uint8_t*>(out8) + rlSafe * n * W + h * D;
  {
    int r = lane / 3, c16 = (lane - r * 3) << 4;
    int qi = q0 + warp * 16 + r;
    *reinterpret_cast<uint4*>(Os + r * 64 + c16) =
      (qi < n) ? *reinterpret_cast<const uint4*>(gBase + (size_t)qi * W + c16) : make_uint4(0, 0, 0, 0);
  }
  if (lane < 16) {
    int idx = 32 + lane;
    int r = idx / 3, c16 = (idx - r * 3) << 4;
    int qi = q0 + warp * 16 + r;
    *reinterpret_cast<uint4*>(Os + r * 64 + c16) =
      (qi < n) ? *reinterpret_cast<const uint4*>(gBase + (size_t)qi * W + c16) : make_uint4(0, 0, 0, 0);
  }
  __syncwarp();
  float inv0 = 0.5f / fmaxf(__low2float(w5AsH2(lsh[0])), 1e-6f);
  float inv1 = 0.5f / fmaxf(__low2float(w5AsH2(lsh[1])), 1e-6f);
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    int e = et * 8 + tig * 2;
    __nv_fp8x2_e4m3 g0, g1;
    g0.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + g * 64 + e);
    g1.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + (g + 8) * 64 + e);
    float2 a = float2(g0), b = float2(g1);
    float2 o0 = __half22float2(w5AsH2(oh[et][0]));
    float2 o1 = __half22float2(w5AsH2(oh[et][1]));
    *reinterpret_cast<unsigned short*>(Os + g * 64 + e)       = w5F2ToE4m3(o0.x * inv0 * w5SigmH(a.x), o0.y * inv0 * w5SigmH(a.y));
    *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + e) = w5F2ToE4m3(o1.x * inv1 * w5SigmH(b.x), o1.y * inv1 * w5SigmH(b.y));
  }
  __syncwarp();
  {
    int r = lane / 3, c16 = (lane - r * 3) << 4;
    int qi = q0 + warp * 16 + r;
    if (qi < n) *reinterpret_cast<uint4*>(oBase + (size_t)qi * W + c16) = *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
  }
  if (lane < 16) {
    int idx = 32 + lane;
    int r = idx / 3, c16 = (idx - r * 3) << 4;
    int qi = q0 + warp * 16 + r;
    if (qi < n) *reinterpret_cast<uint4*>(oBase + (size_t)qi * W + c16) = *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
  }
#endif
}

// ============================================================================
// Wave 22 Pillar 22.5a: Flat-64-Tile Zero-Sample-Pad Diffusion QKVGate GEMM (works for ANY nStruct!)
// ============================================================================
template <bool G4_MODE = false>
__global__ void __launch_bounds__(128, 3)
diffQkvg8_Flat64_768K(const F8* __restrict__ X8, const F8* __restrict__ Wqkvg8, const float* __restrict__ qBias,
                      F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                      int n, int NK, int rows, float alpha, float qScaleLog2e) {
#if W5_SM89
  constexpr int C = 768, W = 768, KC = 12;
  extern __shared__ __align__(16) unsigned char smem[];
  const int t = (int)blockIdx.x;  // 0..23
  const int nTiles64 = (n + 63) >> 6;
  const int totalTiles64 = rows * nTiles64;
  const int tile0 = (int)blockIdx.y * 2;
  const int tile1 = tile0 + 1;
  const int gr0 = tile0 / nTiles64, k0_0 = (tile0 - gr0 * nTiles64) << 6;
  const int gr1 = (tile1 < totalTiles64) ? (tile1 / nTiles64) : rows;
  const int k0_1 = (tile1 < totalTiles64) ? ((tile1 - gr1 * nTiles64) << 6) : 0;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w5Sw64b(r_t, c_t);
  const int aBase = w5Sw64b(wm * 64 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w5Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  auto As = [&](int s) { return smem + s * W5_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };

  const unsigned char* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int gr = (i < 2) ? gr0 : gr1;
    int k0i = (i < 2) ? k0_0 : k0_1;
    int pos = k0i + r_t + ((i & 1) << 5);
    okA[i] = (gr < rows) && (pos < n);
    sA[i] = reinterpret_cast<const unsigned char*>(X8) + (okA[i] ? (((size_t)gr * n + pos) * C) : (size_t)0) + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wqkvg8 + (size_t)t * C * 128) + r_t * 64 + c_t;

  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) w5CpAsync16First(A + dAB + i * 2048, sA[i] + kc * 64, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w5CpAsync16(B + dAB + i * 2048, sB + (size_t)kc * 8192 + i * 2048, true);
      }
    }
    w5CpCommit();
  };
  issue(0);
  uint32_t acc[4][8][2] = {};
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const unsigned char *A = As(st), *B = Bs(st);
    const unsigned char *a0 = A + (aBase ^ (ks_ * 32)), *b0 = B + (bBase ^ (ks_ * 32));
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) w5Ldsm4(af[buf][mi], a0 + mi * 1024);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) w5Ldsm4(bf[buf][nj], b0 + nj * 1024);
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        w5Mma8h(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        w5Mma8h(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  w5CpWait<0>(); __syncthreads();
  issue(1); load(0, 0, 0);
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    load(1, kc & 1, 1); mmas(0);
    if (kc + 1 < KC) { w5CpWait<0>(); __syncthreads(); issue(kc + 2); load(0, (kc + 1) & 1, 0); }
    mmas(1);
  }
  w5CpWait<0>();
  __syncthreads();

  const int gr = wm ? gr1 : gr0;
  const int k0 = wm ? k0_1 : k0_0;
  if (gr >= rows) return;
  const int kind = t / 6;
  const int cBase = (t - kind * 6) * 128 + wn * 64;
  unsigned char* Os = smem + warp * 64 * 64;
  const __half2 alphaH2 = __float2half2_rn(alpha);

  if (kind == 2) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
      int p0 = w5VtPerm64(r0), p1 = w5VtPerm64(r1);
      bool ok0 = (k0 + r0 < n), ok1 = (k0 + r1 < n);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          unsigned short e0;
          if (n > 256) {
            e0 = w5ScalePackE4m3x2(acc[mi][j][0], alphaH2);
          } else {
            float2 f0 = __half22float2(w5AsH2(acc[mi][j][0]));
            e0 = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
          }
          Os[col * 64 + p0]       = (unsigned char)(e0 & 0xFF);
          Os[(col + 1) * 64 + p0] = (unsigned char)(e0 >> 8);
        } else { Os[col * 64 + p0] = 0; Os[(col + 1) * 64 + p0] = 0; }
        if (ok1) {
          unsigned short e1;
          if (n > 256) {
            e1 = w5ScalePackE4m3x2(acc[mi][j][1], alphaH2);
          } else {
            float2 f1 = __half22float2(w5AsH2(acc[mi][j][1]));
            e1 = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
          }
          Os[col * 64 + p1]       = (unsigned char)(e1 & 0xFF);
          Os[(col + 1) * 64 + p1] = (unsigned char)(e1 >> 8);
        } else { Os[col * 64 + p1] = 0; Os[(col + 1) * 64 + p1] = 0; }
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int ch = idx >> 2, p16 = (idx & 3) << 4;
      *reinterpret_cast<uint4*>(Vt8 + ((size_t)gr * W + cBase + ch) * (size_t)NK + k0 + p16) =
        *reinterpret_cast<const uint4*>(Os + ch * 64 + p16);
    }
  } else if (kind == 0) {
    float qb[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = cBase + j * 8 + tig * 2;
      qb[j][0] = qBias ? __ldg(qBias + col) : 0.f;
      qb[j][1] = qBias ? __ldg(qBias + col + 1) : 0.f;
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3((f0.x * alpha + qb[j][0]) * qScaleLog2e, (f0.y * alpha + qb[j][1]) * qScaleLog2e);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3((f1.x * alpha + qb[j][0]) * qScaleLog2e, (f1.y * alpha + qb[j][1]) * qScaleLog2e);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      if (k0 + r < n) {
        w5Stcs16(Q8 + ((size_t)gr * n + k0 + r) * (size_t)W + cBase + c16, *reinterpret_cast<const uint4*>(Os + r * 64 + c16));
      }
    }
  } else if (kind == 1) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        if (n > 256) {
          *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5ScalePackE4m3x2(acc[mi][j][0], alphaH2);
          *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5ScalePackE4m3x2(acc[mi][j][1], alphaH2);
        } else {
          float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
          *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
          *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
        }
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      int col = cBase + c16;
      int h = col / 48, dh = col - h * 48;
      int pos = k0 + r;
      if (pos < NK) {
        F8* kDst = K8 + (((size_t)gr * 16 + h) * (size_t)NK + pos) * 64 + dh;
        uint4 v = (pos < n) ? *reinterpret_cast<const uint4*>(Os + r * 64 + c16) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(kDst) = v;
        if (dh == 32) *reinterpret_cast<uint4*>(kDst + 16) = make_uint4(0, 0, 0, 0);
      }
    }
  } else {
    if constexpr (G4_MODE) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          Os[r0 * 32 + (col >> 1)] = w5PackGateU4x2(acc[mi][j][0], alphaH2);
          Os[r1 * 32 + (col >> 1)] = w5PackGateU4x2(acc[mi][j][1], alphaH2);
        }
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane;
        int r = idx >> 1, b16 = (idx & 1) << 4;
        if (k0 + r < n) {
          w5Stcs16(G8 + ((size_t)gr * n + k0 + r) * (size_t)384 + (cBase >> 1) + b16, *reinterpret_cast<const uint4*>(Os + r * 32 + b16));
        }
      }
    } else {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          if (n > 256) {
            *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5ScalePackE4m3x2(acc[mi][j][0], alphaH2);
            *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5ScalePackE4m3x2(acc[mi][j][1], alphaH2);
          } else {
            float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
            *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
            *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int idx = it * 32 + lane;
        int r = idx >> 2, c16 = (idx & 3) << 4;
        if (k0 + r < n) {
          w5Stcs16(G8 + ((size_t)gr * n + k0 + r) * (size_t)W + cBase + c16, *reinterpret_cast<const uint4*>(Os + r * 64 + c16));
        }
      }
    }
  }
#endif
}

// ============================================================================
// Wave 24 Pillar 24.3a: 256-Thread 24-Warp/SM Flat-64 Diffusion QKVGate GEMM (2x warps/SM, <=80 regs, 0 spills!)
// ============================================================================
template <bool G4_MODE = false>
__global__ void __launch_bounds__(256, 3)
diffQkvg8_Flat64_256_768K(const F8* __restrict__ X8, const F8* __restrict__ Wqkvg8, const float* __restrict__ qBias,
                          F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                          int n, int NK, int rows, float alpha, float qScaleLog2e) {
#if W5_SM89
  constexpr int C = 768, W = 768, KC = 12;
  extern __shared__ __align__(16) unsigned char smem[];  // 32768 B -> 3 CTAs/SM = 24 warps/SM!
  const int t = (int)blockIdx.x;  // 0..23
  const int nTiles64 = (n + 63) >> 6;
  const int totalTiles64 = rows * nTiles64;
  const int tile0 = (int)blockIdx.y * 2;
  const int tile1 = tile0 + 1;
  const int gr0 = tile0 / nTiles64, k0_0 = (tile0 - gr0 * nTiles64) << 6;
  const int gr1 = (tile1 < totalTiles64) ? (tile1 / nTiles64) : rows;
  const int k0_1 = (tile1 < totalTiles64) ? ((tile1 - gr1 * nTiles64) << 6) : 0;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=4 (32 rows/warp), WN=2 (64 cols/warp)
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w5Sw64b(r_t, c_t);
  const int aBase = w5Sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w5Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  auto As = [&](int s) { return smem + s * W5_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };

  const int pos0 = k0_0 + r_t, pos1 = k0_1 + r_t;
  const bool okA0 = (gr0 < rows) && (pos0 < n);
  const bool okA1 = (gr1 < rows) && (pos1 < n);
  const unsigned char* sA0 = reinterpret_cast<const unsigned char*>(X8) + (okA0 ? (((size_t)gr0 * n + pos0) * C) : (size_t)0) + c_t;
  const unsigned char* sA1 = reinterpret_cast<const unsigned char*>(X8) + (okA1 ? (((size_t)gr1 * n + pos1) * C) : (size_t)0) + c_t;
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wqkvg8 + (size_t)t * C * 128) + r_t * 64 + c_t;

  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
      w5CpAsync16(A + dAB,        sA0 + kc * 64, okA0);
      w5CpAsync16(A + dAB + 4096, sA1 + kc * 64, okA1);
      w5CpAsync16(B + dAB,        sB + (size_t)kc * 8192,        true);
      w5CpAsync16(B + dAB + 4096, sB + (size_t)kc * 8192 + 4096, true);
    }
    w5CpCommit();
  };
  issue(0);
  uint32_t acc[2][8][2] = {};
#pragma unroll 1
  for (int kc = 0; kc < KC; ++kc) {
    int st = kc & 1;
    w5CpWait<0>();
    __syncthreads();
    if (kc + 1 < KC) issue(kc + 1);
    const unsigned char *A = As(st), *B = Bs(st);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const unsigned char *a0 = A + (aBase ^ (ks * 32)), *b0 = B + (bBase ^ (ks * 32));
      uint32_t af[2][4];
      w5Ldsm4(af[0], a0);
      w5Ldsm4(af[1], a0 + 1024);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf[4];
        w5Ldsm4(bf, b0 + nj * 1024);
        w5Mma8h(acc[0][2 * nj],     af[0], bf[0], bf[1]);
        w5Mma8h(acc[0][2 * nj + 1], af[0], bf[2], bf[3]);
        w5Mma8h(acc[1][2 * nj],     af[1], bf[0], bf[1]);
        w5Mma8h(acc[1][2 * nj + 1], af[1], bf[2], bf[3]);
      }
    }
  }
  __syncthreads();

  const int gr = (wm >= 2) ? gr1 : gr0;
  const int k0 = (wm >= 2) ? k0_1 : k0_0;
  const int rHalf = (wm & 1) * 32;
  if (gr >= rows) return;
  const int kind = t / 6;
  const int cBase = (t - kind * 6) * 128 + wn * 64;
  unsigned char* Os = smem + warp * 2048;  // 8 warps x 2048 B = 16384 B <= 32768 B!

  if (kind == 2) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int r0 = rHalf + mi * 16 + g, r1 = r0 + 8;
      int p0 = w5VtPerm64(mi * 16 + g), p1 = w5VtPerm64(mi * 16 + g + 8);
      bool ok0 = (k0 + r0 < n), ok1 = (k0 + r1 < n);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w5AsH2(acc[mi][j][0]));
          unsigned short e0 = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
          Os[col * 32 + p0]       = (unsigned char)(e0 & 0xFF);
          Os[(col + 1) * 32 + p0] = (unsigned char)(e0 >> 8);
        } else { Os[col * 32 + p0] = 0; Os[(col + 1) * 32 + p0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w5AsH2(acc[mi][j][1]));
          unsigned short e1 = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
          Os[col * 32 + p1]       = (unsigned char)(e1 & 0xFF);
          Os[(col + 1) * 32 + p1] = (unsigned char)(e1 >> 8);
        } else { Os[col * 32 + p1] = 0; Os[(col + 1) * 32 + p1] = 0; }
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int ch = idx >> 1, p16 = (idx & 1) << 4;
      *reinterpret_cast<uint4*>(Vt8 + ((size_t)gr * W + cBase + ch) * (size_t)NK + k0 + rHalf + p16) =
        *reinterpret_cast<const uint4*>(Os + ch * 32 + p16);
    }
  } else if (kind == 0) {
    float qb[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = cBase + j * 8 + tig * 2;
      qb[j][0] = qBias ? __ldg(qBias + col) : 0.f;
      qb[j][1] = qBias ? __ldg(qBias + col + 1) : 0.f;
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3((f0.x * alpha + qb[j][0]) * qScaleLog2e, (f0.y * alpha + qb[j][1]) * qScaleLog2e);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3((f1.x * alpha + qb[j][0]) * qScaleLog2e, (f1.y * alpha + qb[j][1]) * qScaleLog2e);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      if (k0 + rHalf + r < n) {
        *reinterpret_cast<uint4*>(Q8 + ((size_t)gr * n + k0 + rHalf + r) * (size_t)W + cBase + c16) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
    }
  } else if (kind == 1) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      int col = cBase + c16;
      int h = col / 48, dh = col - h * 48;
      int pos = k0 + rHalf + r;
      if (pos < NK) {
        F8* kDst = K8 + (((size_t)gr * 16 + h) * (size_t)NK + pos) * 64 + dh;
        uint4 v = (pos < n) ? *reinterpret_cast<const uint4*>(Os + r * 64 + c16) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(kDst) = v;
        if (dh == 32) *reinterpret_cast<uint4*>(kDst + 16) = make_uint4(0, 0, 0, 0);
      }
    }
  } else {
    if constexpr (G4_MODE) {
      const __half2 alphaH2 = __float2half2_rn(alpha);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          Os[r0 * 32 + (col >> 1)] = w5PackGateU4x2(acc[mi][j][0], alphaH2);
          Os[r1 * 32 + (col >> 1)] = w5PackGateU4x2(acc[mi][j][1], alphaH2);
        }
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * 32 + lane;
        int r = idx >> 1, b16 = (idx & 1) << 4;
        if (k0 + rHalf + r < n) {
          *reinterpret_cast<uint4*>(G8 + ((size_t)gr * n + k0 + rHalf + r) * (size_t)384 + (cBase >> 1) + b16) =
            *reinterpret_cast<const uint4*>(Os + r * 32 + b16);
        }
      }
    } else {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
          *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
          *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
        }
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane;
        int r = idx >> 2, c16 = (idx & 3) << 4;
        if (k0 + rHalf + r < n) {
          *reinterpret_cast<uint4*>(G8 + ((size_t)gr * n + k0 + rHalf + r) * (size_t)W + cBase + c16) =
            *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
        }
      }
    }
  }
#endif
}

// ============================================================================
// Wave 27 Pillar 27.6:
//   1) packDiffBiasHalfToE5m2K: pre-pack static diffusion biasHalf [heads, n, biasStride] -> MMA-permuted E5M2 [heads, NP_Q, NK]
//   2) diffQkvg8_Flat64_3S_256_768K: 3-stage rolling 256-thr (2 CTAs/SM = 16w/SM, 48 KB) + 2-op FP8 epilogue, 0 spills!
// ============================================================================
__global__ void packDiffBiasHalfToE5m2K(const half* __restrict__ biasHalf, F8* __restrict__ bias8,
                                        int heads, int n, int biasStride, int NP_Q, int NK) {
#if W5_SM89
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)heads * (size_t)NP_Q * (size_t)NK;
  if (idx >= total) return;
  int j = (int)(idx % (size_t)NK);
  size_t rest = idx / (size_t)NK;
  int r = (int)(rest % (size_t)NP_Q);
  int h = (int)(rest / (size_t)NP_Q);
  int jPerm = (j & ~15) + w5Perm16(j & 15);
  unsigned char raw;
  if (r >= n) {
    raw = (unsigned char)0u;
  } else if (j >= n) {
    raw = (unsigned char)0xFBu;  // E5M2 -57344.0 (safe -inf)
  } else {
    raw = w5BiasToE5m2Raw(__half2float(biasHalf[((size_t)h * (size_t)n + (size_t)r) * (size_t)biasStride + (size_t)j]));
  }
  reinterpret_cast<unsigned char*>(bias8)[((size_t)h * (size_t)NP_Q + (size_t)r) * (size_t)NK + (size_t)jPerm] = raw;
#else
  (void)biasHalf; (void)bias8; (void)heads; (void)n; (void)biasStride; (void)NP_Q; (void)NK;
#endif
}

__global__ void __launch_bounds__(256, 2)
diffQkvg8_Flat64_3S_256_768K(const F8* __restrict__ X8, const F8* __restrict__ Wqkvg8, const float* __restrict__ qBias,
                             F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                             int n, int NK, int rows, float alpha, float qScaleLog2e) {
#if W5_SM89
  constexpr int C = 768, W = 768, KC = 12;
  extern __shared__ __align__(16) unsigned char smem[];  // 3 * 16384 = 49152 B -> 2 CTAs/SM = 16 warps/SM, 3-stage rolling!
  const int t = (int)blockIdx.x;  // 0..23
  const int nTiles64 = (n + 63) >> 6;
  const int totalTiles64 = rows * nTiles64;
  const int tile0 = (int)blockIdx.y * 2;
  const int tile1 = tile0 + 1;
  const int gr0 = tile0 / nTiles64, k0_0 = (tile0 - gr0 * nTiles64) << 6;
  const int gr1 = (tile1 < totalTiles64) ? (tile1 / nTiles64) : rows;
  const int k0_1 = (tile1 < totalTiles64) ? ((tile1 - gr1 * nTiles64) << 6) : 0;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // WM=4 (32 rows/warp), WN=2 (64 cols/warp)
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w5Sw64b(r_t, c_t);
  const int aBase = w5Sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w5Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  auto As = [&](int s) { return smem + s * W5_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };

  const int pos0 = k0_0 + r_t, pos1 = k0_1 + r_t;
  const bool okA0 = (gr0 < rows) && (pos0 < n);
  const bool okA1 = (gr1 < rows) && (pos1 < n);
  const unsigned char* sA0 = reinterpret_cast<const unsigned char*>(X8) + (okA0 ? (((size_t)gr0 * n + pos0) * C) : (size_t)0) + c_t;
  const unsigned char* sA1 = reinterpret_cast<const unsigned char*>(X8) + (okA1 ? (((size_t)gr1 * n + pos1) * C) : (size_t)0) + c_t;
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wqkvg8 + (size_t)t * C * 128) + r_t * 64 + c_t;

  auto issue = [&](int kc, int st) {
    unsigned char *A = As(st), *B = Bs(st);
    w5CpAsync16(A + dAB,        sA0 + kc * 64, okA0);
    w5CpAsync16(A + dAB + 4096, sA1 + kc * 64, okA1);
    w5CpAsync16(B + dAB,        sB + (size_t)kc * 8192,        true);
    w5CpAsync16(B + dAB + 4096, sB + (size_t)kc * 8192 + 4096, true);
    w5CpCommit();
  };
  issue(0, 0);
  issue(1, 1);
  uint32_t acc[2][8][2] = {};
  int st = 0;
#pragma unroll 1
  for (int kc = 0; kc < KC; ++kc) {
    int stRefill = (st == 0) ? 2 : (st - 1);
    if (kc + 1 < KC) w5CpWait<1>();
    else             w5CpWait<0>();
    __syncthreads();
    if (kc + 2 < KC) issue(kc + 2, stRefill);
    const unsigned char *A = As(st), *B = Bs(st);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const unsigned char *a0 = A + (aBase ^ (ks * 32)), *b0 = B + (bBase ^ (ks * 32));
      uint32_t af[2][4];
      w5Ldsm4(af[0], a0);
      w5Ldsm4(af[1], a0 + 1024);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf[4];
        w5Ldsm4(bf, b0 + nj * 1024);
        w5Mma8h(acc[0][2 * nj],     af[0], bf[0], bf[1]);
        w5Mma8h(acc[0][2 * nj + 1], af[0], bf[2], bf[3]);
        w5Mma8h(acc[1][2 * nj],     af[1], bf[0], bf[1]);
        w5Mma8h(acc[1][2 * nj + 1], af[1], bf[2], bf[3]);
      }
    }
    if (++st == 3) st = 0;
  }
  __syncthreads();

  const int gr = (wm >= 2) ? gr1 : gr0;
  const int k0 = (wm >= 2) ? k0_1 : k0_0;
  const int rHalf = (wm & 1) * 32;
  if (gr >= rows) return;
  const int kind = t / 6;
  const int cBase = (t - kind * 6) * 128 + wn * 64;
  unsigned char* Os = smem + warp * 2048;
  const __half2 alphaH2 = __float2half2_rn(alpha);

  if (kind == 2) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int r0 = rHalf + mi * 16 + g, r1 = r0 + 8;
      int p0 = w5VtPerm64(mi * 16 + g), p1 = w5VtPerm64(mi * 16 + g + 8);
      bool ok0 = (k0 + r0 < n), ok1 = (k0 + r1 < n);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          unsigned short e0 = w5ScalePackE4m3x2(acc[mi][j][0], alphaH2);
          Os[col * 32 + p0]       = (unsigned char)(e0 & 0xFF);
          Os[(col + 1) * 32 + p0] = (unsigned char)(e0 >> 8);
        } else { Os[col * 32 + p0] = 0; Os[(col + 1) * 32 + p0] = 0; }
        if (ok1) {
          unsigned short e1 = w5ScalePackE4m3x2(acc[mi][j][1], alphaH2);
          Os[col * 32 + p1]       = (unsigned char)(e1 & 0xFF);
          Os[(col + 1) * 32 + p1] = (unsigned char)(e1 >> 8);
        } else { Os[col * 32 + p1] = 0; Os[(col + 1) * 32 + p1] = 0; }
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int ch = idx >> 1, p16 = (idx & 1) << 4;
      *reinterpret_cast<uint4*>(Vt8 + ((size_t)gr * W + cBase + ch) * (size_t)NK + k0 + rHalf + p16) =
        *reinterpret_cast<const uint4*>(Os + ch * 32 + p16);
    }
  } else if (kind == 0) {
    float qb[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = cBase + j * 8 + tig * 2;
      qb[j][0] = qBias ? __ldg(qBias + col) : 0.f;
      qb[j][1] = qBias ? __ldg(qBias + col + 1) : 0.f;
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3((f0.x * alpha + qb[j][0]) * qScaleLog2e, (f0.y * alpha + qb[j][1]) * qScaleLog2e);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3((f1.x * alpha + qb[j][0]) * qScaleLog2e, (f1.y * alpha + qb[j][1]) * qScaleLog2e);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      if (k0 + rHalf + r < n) {
        *reinterpret_cast<uint4*>(Q8 + ((size_t)gr * n + k0 + rHalf + r) * (size_t)W + cBase + c16) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
    }
  } else if (kind == 1) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5ScalePackE4m3x2(acc[mi][j][0], alphaH2);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5ScalePackE4m3x2(acc[mi][j][1], alphaH2);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      int col = cBase + c16;
      int h = col / 48, dh = col - h * 48;
      int pos = k0 + rHalf + r;
      if (pos < NK) {
        F8* kDst = K8 + (((size_t)gr * 16 + h) * (size_t)NK + pos) * 64 + dh;
        uint4 v = (pos < n) ? *reinterpret_cast<const uint4*>(Os + r * 64 + c16) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(kDst) = v;
        if (dh == 32) *reinterpret_cast<uint4*>(kDst + 16) = make_uint4(0, 0, 0, 0);
      }
    }
  } else {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5ScalePackE4m3x2(acc[mi][j][0], alphaH2);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5ScalePackE4m3x2(acc[mi][j][1], alphaH2);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      if (k0 + rHalf + r < n) {
        *reinterpret_cast<uint4*>(G8 + ((size_t)gr * n + k0 + rHalf + r) * (size_t)W + cBase + c16) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
    }
  }
#endif
}

// ============================================================================
// Wave 24 Pillar 24.3b + Wave 27 Pillar 27.6: 640-Thread 20-Warp/SM Sample-Shared Diffusion Flash8 (rows == 5, n > 800)
//   WARPS=4, MT=1, BQ=64, RR=5 -> 640 thr (20 warps/SM), optional E5M2 bias8 (halves Bs DRAM & ldmatrix!),
//   pre-issued Vs/Ks ldmatrix pipeline (0 stalls, <=96 regs, 0 spills)!
// ============================================================================
template <bool USE_BIAS8 = false, bool G4_MODE = false>
__global__ void __launch_bounds__(640, 1)
flash8_D48_5S_20wK(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
                   const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
                   F8* __restrict__ out8, int n, int NK, int heads,
                   const F8* __restrict__ bias8 = nullptr, int bias8NPQ = 0) {
#if W5_SM89
  constexpr int D = 48, DP = 64, BK = 64, BQ = 64, RR = 5, NTR = 128;
  constexpr bool kSingleBar  = USE_BIAS8;
  constexpr bool kW36Attn    = kSingleBar;
  constexpr int KSTR = BK * DP, VSTR = D * BK, KV = KSTR + VSTR;
  constexpr int BSTR = USE_BIAS8 ? (BQ * BK) : (BQ * BK * 2);
  constexpr int STAGE = RR * KV + BSTR;
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, rw = tid >> 7, tloc = tid & 127;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const int rl = rw;

  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const int kLk = tloc >> 2, kC16 = tloc & 3;
  const uint32_t smK0 = smBase + (uint32_t)(rw * KV + w5Sw64b(kLk, kC16 << 4));
  const uint8_t* gK = reinterpret_cast<const uint8_t*>(K8) + (((size_t)rl * heads + h) * (size_t)NK + kLk) * DP + (kC16 << 4);

  const int vDim = tloc >> 2, vK16 = tloc & 3;
  const uint32_t smV0 = smBase + (uint32_t)(rw * KV + KSTR + w5Sw64b(vDim, vK16 << 4));
  const uint8_t* gV = reinterpret_cast<const uint8_t*>(Vt8) + ((size_t)rl * W + h * D + vDim) * (size_t)NK + (vK16 << 4);

  const half* biasHead = bias + (size_t)h * n * biasStride;
  const uint8_t* bias8Head = USE_BIAS8 ? (reinterpret_cast<const uint8_t*>(bias8) + ((size_t)h * (size_t)bias8NPQ + (size_t)q0) * (size_t)NK) : nullptr;
  const int tiles = (n + BK - 1) / BK;
  const int bodyTiles = USE_BIAS8 ? ((n + 31) >> 6) : (n >> 6);
  const int startTile = (kW36Attn && bodyTiles > 0)
    ? (((q0 >> 6) < bodyTiles) ? (q0 >> 6) : (bodyTiles - 1)) : 0;
  const int bfLeft  = startTile;
  const int bfRight = (bodyTiles > 0) ? (bodyTiles - 1 - startTile) : 0;
  const int bfLim   = 2 * ((bfLeft < bfRight) ? bfLeft : bfRight);
  auto tileOf = [&](int seq) -> int {
    if constexpr (kW36Attn) {
      if (seq >= bodyTiles) return seq;
      if (seq == 0) return startTile;
      if (seq <= bfLim) {
        int d = (seq + 1) >> 1;
        return (seq & 1) ? (startTile + d) : (startTile - d);
      }
      return (bfLeft < bfRight) ? seq : (bodyTiles - 1 - seq);
    } else {
      return seq;
    }
  };
  auto issueTile = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    w5CpAsync16S(smK0 + stOff,         gK,                    16);
    w5CpAsync16S(smK0 + stOff + 2048u, gK + (size_t)32 * DP,  16);
    gK += (size_t)BK * DP;
    w5CpAsync16S(smV0 + stOff, gV, 16);
    if (tloc < 64) w5CpAsync16S(smV0 + stOff + 2048u, gV + (size_t)32 * NK, 16);
    gV += BK;
    if constexpr (USE_BIAS8) {
      if (tid < 256) {
        uint8_t* Bs8 = smem + (st ? STAGE : 0) + RR * KV;
        int qi = tid >> 2, c16 = (tid & 3) << 4;
        w5CpAsync16First(Bs8 + w5Sw64b(qi, c16), bias8Head + (size_t)qi * (size_t)NK + j0 + c16, true);
      }
    } else {
      if (tid < 512) {
        half* Bs = reinterpret_cast<half*>(smem + (st ? STAGE : 0) + RR * KV);
        int qi = tid >> 3, c = (tid & 7) << 3, i = q0 + qi;
        bool ok = i < n && j0 + c < n;
        w5CpAsync16(Bs + w5Sw64h(qi, c), ok ? (biasHead + (size_t)i * biasStride + j0 + c) : biasHead, ok);
      }
    }
    w5CpCommit();
  };
  auto issueTileAt = [&](int seq, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const int t = tileOf(seq);
    const int j0 = t * BK;
    const uint8_t* kp = gK + (size_t)t * ((size_t)BK * DP);
    const uint8_t* vp = gV + (size_t)t * BK;
    w5CpAsync16S(smK0 + stOff,         kp,                    16);
    w5CpAsync16S(smK0 + stOff + 2048u, kp + (size_t)32 * DP,  16);
    w5CpAsync16S(smV0 + stOff, vp, 16);
    if (tloc < 64) w5CpAsync16S(smV0 + stOff + 2048u, vp + (size_t)32 * NK, 16);
    if constexpr (USE_BIAS8) {
      if (tid < 256) {
        uint8_t* Bs8 = smem + (st ? STAGE : 0) + RR * KV;
        int qi = tid >> 2, c16 = (tid & 3) << 4;
        w5CpAsync16First(Bs8 + w5Sw64b(qi, c16), bias8Head + (size_t)qi * (size_t)NK + j0 + c16, true);
      }
    }
    w5CpCommit();
  };
  if constexpr (kW36Attn) {
    issueTileAt(0, 0);
    if (tiles > 1) issueTileAt(1, 1);
  } else {
    issueTile(0, 0);
    if constexpr (kSingleBar) {
      if (tiles > 1) issueTile(BK, 1);
    }
  }

  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + (size_t)rl * n * W + h * D;
  auto q4 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    return *reinterpret_cast<const uint32_t*>(qBase + (size_t)i * W + e);
  };
  uint32_t qa[2][4];
  {
    int qi0 = q0 + warp * 16 + g, qi1 = qi0 + 8;
    qa[0][0] = q4(qi0, 4 * tig);      qa[0][1] = q4(qi1, 4 * tig);
    qa[0][2] = q4(qi0, 16 + 4 * tig); qa[0][3] = q4(qi1, 16 + 4 * tig);
    qa[1][0] = q4(qi0, 32 + 4 * tig); qa[1][1] = q4(qi1, 32 + 4 * tig);
    qa[1][2] = 0u;                    qa[1][3] = 0u;
  }

  uint32_t oh[6][2] = {};
  uint32_t lsh[2] = {};
  const float kHnOff = (n <= 1536) ? 1.957f : 1.457f;
  const float kSpecTol = 0.65f;
  __half2 bias135[2] = { w5ConstH2(0u), w5ConstH2(0u) };
  float mx0 = -INFINITY, mx1 = -INFINITY;
  __half2 mxTol0 = w5ConstH2(0u), mxTol1 = w5ConstH2(0u);
  const int bCol = (lane >> 4) * 8;
  const int bColB = (lane >> 4) << 4;
  const int bRow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int kBase = w5Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  const int qmV = lane >> 3;
  const int vDim0 = (qmV >> 1) * 8 + (lane & 7);
  const int vDim1 = 16 + vDim0;
  const int vDim2 = 32 + vDim0;

  auto runTile = [&](int seq, int tile, int st, auto hasHiTag, auto isTailTag) {
    constexpr bool HAS_HI = decltype(hasHiTag)::value;
    constexpr bool IS_TAIL = decltype(isTailTag)::value;
    const uint8_t* Ks = smem + st * STAGE + rw * KV;
    const uint8_t* Vs = Ks + KSTR;
    {
      uint32_t sh[HAS_HI ? 8 : 4][2];
      if constexpr (USE_BIAS8) {
        const uint8_t* Bs8 = smem + st * STAGE + RR * KV;
        uint32_t bTmp[4];
        w5Ldsm4(bTmp, Bs8 + w5Sw64b(bRow, bColB));
        w5UnpackBias8Pair(bTmp[0], sh[0][0], sh[1][0]);
        w5UnpackBias8Pair(bTmp[1], sh[0][1], sh[1][1]);
        w5UnpackBias8Pair(bTmp[2], sh[2][0], sh[3][0]);
        w5UnpackBias8Pair(bTmp[3], sh[2][1], sh[3][1]);
        if constexpr (HAS_HI) {
          w5Ldsm4(bTmp, Bs8 + w5Sw64b(bRow, bColB + 32));
          w5UnpackBias8Pair(bTmp[0], sh[4][0], sh[5][0]);
          w5UnpackBias8Pair(bTmp[1], sh[4][1], sh[5][1]);
          w5UnpackBias8Pair(bTmp[2], sh[6][0], sh[7][0]);
          w5UnpackBias8Pair(bTmp[3], sh[6][1], sh[7][1]);
        }
      } else {
        const half* Bs = reinterpret_cast<const half*>(smem + st * STAGE + RR * KV);
#pragma unroll
        for (int nt = 0; nt < (HAS_HI ? 8 : 4); nt += 2) {
          uint32_t r4[4]; w5Ldsm4(r4, Bs + w5Sw64h(bRow, nt * 8 + bCol));
          sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
        }
      }
      {
        uint32_t kb0[4], kb1[4];
        w5Ldsm4(kb0, Ks + kBase);
#pragma unroll
        for (int nt = 0; nt < (HAS_HI ? 8 : 4); nt += 2) {
          w5Ldsm4(kb1, Ks + (kBase ^ 32) + (nt >> 1) * 1024);
          w5Mma8h(sh[nt],     qa[0], kb0[0], kb0[1]);
          w5Mma8h(sh[nt + 1], qa[0], kb0[2], kb0[3]);
          if (nt + 2 < (HAS_HI ? 8 : 4)) w5Ldsm4(kb0, Ks + kBase + ((nt >> 1) + 1) * 1024);
          w5Mma8h(sh[nt],     qa[1], kb1[0], kb1[1]);
          w5Mma8h(sh[nt + 1], qa[1], kb1[2], kb1[3]);
        }
      }
      if constexpr (IS_TAIL && !USE_BIAS8) {
#pragma unroll
        for (int nt = 0; nt < (HAS_HI ? 8 : 4); ++nt) {
          int jCol = tile * BK + nt * 8 + tig * 2;
          if (jCol >= n) { sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u; }
          else if (jCol + 1 >= n) { sh[nt][0] = (sh[nt][0] & 0x0000FFFFu) | 0xFC000000u; sh[nt][1] = (sh[nt][1] & 0x0000FFFFu) | 0xFC000000u; }
        }
      }
      __half2 x0, x1;
      __half2 x0Lo, x1Lo, x0Hi, x1Hi;
      uint32_t nzMask = 0u;
      const __half2 hMin = w5ConstH2(0x58025802u);
      if constexpr (kW36Attn) {
        x0Lo = w5AsH2(sh[0][0]); x1Lo = w5AsH2(sh[0][1]);
#pragma unroll
        for (int nt = 1; nt < 4; ++nt) {
          x0Lo = __hmax2(x0Lo, w5AsH2(sh[nt][0]));
          x1Lo = __hmax2(x1Lo, w5AsH2(sh[nt][1]));
        }
        if constexpr (HAS_HI) {
          x0Hi = w5AsH2(sh[4][0]); x1Hi = w5AsH2(sh[4][1]);
#pragma unroll
          for (int nt = 5; nt < 8; ++nt) {
            x0Hi = __hmax2(x0Hi, w5AsH2(sh[nt][0]));
            x1Hi = __hmax2(x1Hi, w5AsH2(sh[nt][1]));
          }
          x0 = __hmax2(x0Lo, x0Hi);
          x1 = __hmax2(x1Lo, x1Hi);
        } else {
          x0 = x0Lo; x1 = x1Lo;
        }
      } else {
        x0 = w5AsH2(sh[0][0]); x1 = w5AsH2(sh[0][1]);
#pragma unroll
        for (int nt = 1; nt < (HAS_HI ? 8 : 4); ++nt) {
          x0 = __hmax2(x0, w5AsH2(sh[nt][0]));
          x1 = __hmax2(x1, w5AsH2(sh[nt][1]));
        }
      }
      bool over = (seq > 0) && ((w5AsU32(__hgt2(x0, mxTol0)) | w5AsU32(__hgt2(x1, mxTol1))) != 0u);
      bool full = (seq == 0) || __any_sync(~0u, over);
      if (full) {
        __half2 lo2 = w5AsH2(__byte_perm(w5AsU32(x0), w5AsU32(x1), 0x5410u));
        __half2 hi2 = w5AsH2(__byte_perm(w5AsU32(x0), w5AsU32(x1), 0x7632u));
        __half2 r = __hmax2(lo2, hi2);
        r = __hmax2(r, w5AsH2(__shfl_xor_sync(~0u, w5AsU32(r), 1)));
        r = __hmax2(r, w5AsH2(__shfl_xor_sync(~0u, w5AsU32(r), 2)));
        float2 rf = __half22float2(r);
        float n0 = __half2float(__float2half(fmaxf(mx0, rf.x)));
        float n1 = __half2float(__float2half(fmaxf(mx1, rf.y)));
        if (seq > 0) {
          float c0, c1;
          if (n > 256) {
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(c0) : "f"(mx0 - n0));
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(c1) : "f"(mx1 - n1));
          } else {
            c0 = exp2f(mx0 - n0); c1 = exp2f(mx1 - n1);
          }
          __half2 hc0 = __float2half2_rn(c0), hc1 = __float2half2_rn(c1);
#pragma unroll
          for (int et = 0; et < 6; ++et) {
            oh[et][0] = w5AsU32(__hmul2(w5AsH2(oh[et][0]), hc0));
            oh[et][1] = w5AsU32(__hmul2(w5AsH2(oh[et][1]), hc1));
          }
          lsh[0] = w5AsU32(__hmul2(w5AsH2(lsh[0]), hc0));
          lsh[1] = w5AsU32(__hmul2(w5AsH2(lsh[1]), hc1));
        }
        mx0 = n0; mx1 = n1;
        mxTol0 = __float2half2_rn(n0 + kSpecTol);
        mxTol1 = __float2half2_rn(n1 + kSpecTol);
        bias135[0] = __float2half2_rn(135.0f + kHnOff - fmaxf(n0, -8192.f));
        bias135[1] = __float2half2_rn(135.0f + kHnOff - fmaxf(n1, -8192.f));
      }
      if constexpr (kW36Attn) {
        if ((w5AsU32(__hgt2(__hadd2(x0Lo, bias135[0]), hMin)) |
             w5AsU32(__hgt2(__hadd2(x1Lo, bias135[1]), hMin))) != 0u) nzMask |= 1u;
        if constexpr (HAS_HI) {
          if ((w5AsU32(__hgt2(__hadd2(x0Hi, bias135[0]), hMin)) |
               w5AsU32(__hgt2(__hadd2(x1Hi, bias135[1]), hMin))) != 0u) nzMask |= 2u;
        }
        asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(nzMask) : "r"(nzMask));
      }
      if constexpr (kSingleBar && HAS_HI) {
        uint32_t paLo[4], paHi[4], vbLo2[4], vbHi0[4], vbHi1[4], vbHi2[4];
        if ((nzMask & 1u) != 0u) {
          paLo[0] = w5PackE4m3x4ScoresBias135(sh[0][0], sh[1][0], bias135[0]);
          paLo[1] = w5PackE4m3x4ScoresBias135(sh[0][1], sh[1][1], bias135[1]);
          paLo[2] = w5PackE4m3x4ScoresBias135(sh[2][0], sh[3][0], bias135[0]);
          paLo[3] = w5PackE4m3x4ScoresBias135(sh[2][1], sh[3][1], bias135[1]);
        }
        if ((nzMask & 2u) != 0u) {
          paHi[0] = w5PackE4m3x4ScoresBias135(sh[4][0], sh[5][0], bias135[0]);
          paHi[1] = w5PackE4m3x4ScoresBias135(sh[4][1], sh[5][1], bias135[1]);
          paHi[2] = w5PackE4m3x4ScoresBias135(sh[6][0], sh[7][0], bias135[0]);
          paHi[3] = w5PackE4m3x4ScoresBias135(sh[6][1], sh[7][1], bias135[1]);
        }
        if ((nzMask & 1u) != 0u) {
          uint32_t vb0[4], vb1[4];
          w5Ldsm4(vb0, Vs + w5Sw64b(vDim0, (qmV & 1) << 4));
          w5Ldsm4(vb1, Vs + w5Sw64b(vDim1, (qmV & 1) << 4));
          w5Mma8h(lsh, paLo, 0x30303030u, 0x30303030u);
          w5Mma8h(oh[0], paLo, vb0[0], vb0[1]);
          w5Mma8h(oh[1], paLo, vb0[2], vb0[3]);
          w5Ldsm4(vbLo2, Vs + w5Sw64b(vDim2, (qmV & 1) << 4));
          w5Mma8h(oh[2], paLo, vb1[0], vb1[1]);
          w5Mma8h(oh[3], paLo, vb1[2], vb1[3]);
        }
        if ((nzMask & 2u) != 0u) {
          w5Ldsm4(vbHi0, Vs + w5Sw64b(vDim0, (2 + (qmV & 1)) << 4));
          w5Ldsm4(vbHi1, Vs + w5Sw64b(vDim1, (2 + (qmV & 1)) << 4));
          w5Ldsm4(vbHi2, Vs + w5Sw64b(vDim2, (2 + (qmV & 1)) << 4));
        }
        if (seq + 1 < tiles) {
          w5CpWait<0>();
          __syncthreads();
          if (seq + 2 < tiles) issueTileAt(seq + 2, st);
        }
        if ((nzMask & 1u) != 0u) {
          w5Mma8h(oh[4], paLo, vbLo2[0], vbLo2[1]);
          w5Mma8h(oh[5], paLo, vbLo2[2], vbLo2[3]);
        }
        if ((nzMask & 2u) != 0u) {
          w5Mma8h(lsh, paHi, 0x30303030u, 0x30303030u);
          w5Mma8h(oh[0], paHi, vbHi0[0], vbHi0[1]);
          w5Mma8h(oh[1], paHi, vbHi0[2], vbHi0[3]);
          w5Mma8h(oh[2], paHi, vbHi1[0], vbHi1[1]);
          w5Mma8h(oh[3], paHi, vbHi1[2], vbHi1[3]);
          w5Mma8h(oh[4], paHi, vbHi2[0], vbHi2[1]);
          w5Mma8h(oh[5], paHi, vbHi2[2], vbHi2[3]);
        }
      } else
      {
      uint32_t pa0[4], vb0[4], vb1[4];
      if (!kW36Attn || (nzMask & 1u) != 0u) {
        w5Ldsm4(vb0, Vs + w5Sw64b(vDim0, (qmV & 1) << 4));
        pa0[0] = w5PackE4m3x4ScoresBias135(sh[0][0], sh[1][0], bias135[0]);
        pa0[1] = w5PackE4m3x4ScoresBias135(sh[0][1], sh[1][1], bias135[1]);
        pa0[2] = w5PackE4m3x4ScoresBias135(sh[2][0], sh[3][0], bias135[0]);
        pa0[3] = w5PackE4m3x4ScoresBias135(sh[2][1], sh[3][1], bias135[1]);
        w5Ldsm4(vb1, Vs + w5Sw64b(vDim1, (qmV & 1) << 4));
        w5Mma8h(lsh, pa0, 0x30303030u, 0x30303030u);
        w5Mma8h(oh[0], pa0, vb0[0], vb0[1]);
        w5Mma8h(oh[1], pa0, vb0[2], vb0[3]);
        w5Ldsm4(vb0, Vs + w5Sw64b(vDim2, (qmV & 1) << 4));
        w5Mma8h(oh[2], pa0, vb1[0], vb1[1]);
        w5Mma8h(oh[3], pa0, vb1[2], vb1[3]);
        w5Mma8h(oh[4], pa0, vb0[0], vb0[1]);
        w5Mma8h(oh[5], pa0, vb0[2], vb0[3]);
      }
      if constexpr (HAS_HI) {
        if (!kW36Attn || (nzMask & 2u) != 0u) {
          w5Ldsm4(vb0, Vs + w5Sw64b(vDim0, (2 + (qmV & 1)) << 4));
          pa0[0] = w5PackE4m3x4ScoresBias135(sh[4][0], sh[5][0], bias135[0]);
          pa0[1] = w5PackE4m3x4ScoresBias135(sh[4][1], sh[5][1], bias135[1]);
          pa0[2] = w5PackE4m3x4ScoresBias135(sh[6][0], sh[7][0], bias135[0]);
          pa0[3] = w5PackE4m3x4ScoresBias135(sh[6][1], sh[7][1], bias135[1]);
          w5Ldsm4(vb1, Vs + w5Sw64b(vDim1, (2 + (qmV & 1)) << 4));
          w5Mma8h(lsh, pa0, 0x30303030u, 0x30303030u);
          w5Mma8h(oh[0], pa0, vb0[0], vb0[1]);
          w5Mma8h(oh[1], pa0, vb0[2], vb0[3]);
          w5Ldsm4(vb0, Vs + w5Sw64b(vDim2, (2 + (qmV & 1)) << 4));
        }
        if constexpr (kSingleBar) {
          if (seq + 1 < tiles) {
            w5CpWait<0>();
            __syncthreads();
            if (seq + 2 < tiles) {
              if constexpr (kW36Attn) issueTileAt(seq + 2, st);
              else                    issueTile((seq + 2) * BK, st);
            }
          }
        }
        if (!kW36Attn || (nzMask & 2u) != 0u) {
          w5Mma8h(oh[2], pa0, vb1[0], vb1[1]);
          w5Mma8h(oh[3], pa0, vb1[2], vb1[3]);
          w5Mma8h(oh[4], pa0, vb0[0], vb0[1]);
          w5Mma8h(oh[5], pa0, vb0[2], vb0[3]);
        }
      }
      }
    }
  };

  if constexpr (kSingleBar) {
    if (tiles > 1) w5CpWait<1>();
    else           w5CpWait<0>();
    __syncthreads();
    for (int seq = 0; seq < bodyTiles; ++seq) {
      runTile(seq, seq, seq & 1, std::true_type{}, std::false_type{});
    }
    if (bodyTiles < tiles) {
      runTile(bodyTiles, bodyTiles, bodyTiles & 1, std::false_type{}, std::false_type{});
    }
    __syncthreads();
  } else {
    for (int seq = 0; seq < bodyTiles; ++seq) {
      int st = seq & 1;
      if (seq + 1 < tiles) { issueTile((seq + 1) * BK, st ^ 1); w5CpWait<1>(); }
      else w5CpWait<0>();
      __syncthreads();
      runTile(seq, seq, st, std::true_type{}, std::false_type{});
      __syncthreads();
    }
    if (bodyTiles < tiles) {
      int st = bodyTiles & 1;
      w5CpWait<0>();
      __syncthreads();
      if constexpr (USE_BIAS8) {
        runTile(bodyTiles, bodyTiles, st, std::false_type{}, std::false_type{});
      } else {
        if ((n & 63) > 32) runTile(bodyTiles, bodyTiles, st, std::true_type{},  std::true_type{});
        else               runTile(bodyTiles, bodyTiles, st, std::false_type{}, std::true_type{});
      }
      __syncthreads();
    }
  }

  uint8_t* oBase = reinterpret_cast<uint8_t*>(out8) + (size_t)rl * n * W + h * D;
  const float inv0 = 0.5f / fmaxf(__low2float(w5AsH2(lsh[0])), 1e-6f);
  const float inv1 = 0.5f / fmaxf(__low2float(w5AsH2(lsh[1])), 1e-6f);
  if constexpr (G4_MODE) {
    constexpr int OS_EPI_STRIDE = 80;  // 20 * 16 * 80 = 25600 B <= 79872 B; [0..48) out, [48..72) G4 (8B aligned!)
    uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * OS_EPI_STRIDE);
    const uint8_t* gBase4 = reinterpret_cast<const uint8_t*>(G8) + (size_t)rl * n * 384 + h * 24;
    {
      int r = lane / 3, c8 = (lane - r * 3) << 3;
      int qi = q0 + warp * 16 + r;
      *reinterpret_cast<uint2*>(Os + r * OS_EPI_STRIDE + 48 + c8) =
        (qi < n) ? *reinterpret_cast<const uint2*>(gBase4 + (size_t)qi * 384 + c8) : make_uint2(0, 0);
    }
    if (lane < 16) {
      int idx = 32 + lane;
      int r = idx / 3, c8 = (idx - r * 3) << 3;
      int qi = q0 + warp * 16 + r;
      *reinterpret_cast<uint2*>(Os + r * OS_EPI_STRIDE + 48 + c8) =
        (qi < n) ? *reinterpret_cast<const uint2*>(gBase4 + (size_t)qi * 384 + c8) : make_uint2(0, 0);
    }
    __syncwarp();
    const float inv0g = inv0 * (1.f / 15.f), inv1g = inv1 * (1.f / 15.f);
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      int e = et * 8 + tig * 2;
      unsigned char b0 = Os[g * OS_EPI_STRIDE + 48 + (e >> 1)];
      unsigned char b1 = Os[(g + 8) * OS_EPI_STRIDE + 48 + (e >> 1)];
      float2 o0 = __half22float2(w5AsH2(oh[et][0]));
      float2 o1 = __half22float2(w5AsH2(oh[et][1]));
      *reinterpret_cast<unsigned short*>(Os + g * OS_EPI_STRIDE + e)       = w5F2ToE4m3(o0.x * inv0g * (float)(b0 & 0xFu), o0.y * inv0g * (float)(b0 >> 4));
      *reinterpret_cast<unsigned short*>(Os + (g + 8) * OS_EPI_STRIDE + e) = w5F2ToE4m3(o1.x * inv1g * (float)(b1 & 0xFu), o1.y * inv1g * (float)(b1 >> 4));
    }
    __syncwarp();
    {
      int r = lane / 3, c16 = (lane - r * 3) << 4;
      int qi = q0 + warp * 16 + r;
      if (qi < n) {
        *reinterpret_cast<uint4*>(oBase + (size_t)qi * W + c16) = *reinterpret_cast<const uint4*>(Os + r * OS_EPI_STRIDE + c16);
      }
    }
    if (lane < 16) {
      int idx = 32 + lane;
      int r = idx / 3, c16 = (idx - r * 3) << 4;
      int qi = q0 + warp * 16 + r;
      if (qi < n) {
        *reinterpret_cast<uint4*>(oBase + (size_t)qi * W + c16) = *reinterpret_cast<const uint4*>(Os + r * OS_EPI_STRIDE + c16);
      }
    }
  } else {
    uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * 64);  // 20 * 1024 = 20480 B <= 88064 B
    const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + (size_t)rl * n * W + h * D;
    {
      int r = lane / 3, c16 = (lane - r * 3) << 4;
      int qi = q0 + warp * 16 + r;
      uint4 gv = (qi < n) ? *reinterpret_cast<const uint4*>(gBase + (size_t)qi * W + c16) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(Os + r * 64 + c16) = gv;
    }
    if (lane < 16) {
      int idx = 32 + lane;
      int r = idx / 3, c16 = (idx - r * 3) << 4;
      int qi = q0 + warp * 16 + r;
      uint4 gv = (qi < n) ? *reinterpret_cast<const uint4*>(gBase + (size_t)qi * W + c16) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(Os + r * 64 + c16) = gv;
    }
    __syncwarp();
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      int e = et * 8 + tig * 2;
      __nv_fp8x2_e4m3 g0, g1;
      g0.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + g * 64 + e);
      g1.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + (g + 8) * 64 + e);
      float2 a = float2(g0), b = float2(g1);
      float2 o0 = __half22float2(w5AsH2(oh[et][0]));
      float2 o1 = __half22float2(w5AsH2(oh[et][1]));
      *reinterpret_cast<unsigned short*>(Os + g * 64 + e)       = w5F2ToE4m3(o0.x * inv0 * w5SigmH(a.x), o0.y * inv0 * w5SigmH(a.y));
      *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + e) = w5F2ToE4m3(o1.x * inv1 * w5SigmH(b.x), o1.y * inv1 * w5SigmH(b.y));
    }
    __syncwarp();
    {
      int r = lane / 3, c16 = (lane - r * 3) << 4;
      int qi = q0 + warp * 16 + r;
      if (qi < n) {
        *reinterpret_cast<uint4*>(oBase + (size_t)qi * W + c16) = *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
    }
    if (lane < 16) {
      int idx = 32 + lane;
      int r = idx / 3, c16 = (idx - r * 3) << 4;
      int qi = q0 + warp * 16 + r;
      if (qi < n) {
        *reinterpret_cast<uint4*>(oBase + (size_t)qi * W + c16) = *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
    }
  }
#endif
}

// ============================================================================
// Wave 22 Pillar 22.5b: 2-CTA/SM 20-Warp Zero-Waste Diffusion Flash8 (rows == 5, n > 800)
//   WARPS=2, MT=1, BQ=32, BK=32, RR=5 -> 320 thr x 2 CTAs/SM = 20 warps/SM, 39936 B SMEM, FP32 o[6][4], 0 spills!
// ============================================================================
__global__ void __launch_bounds__(320, 2)
flash8_D48_32x5S_2CtaK(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
                       const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
                       F8* __restrict__ out8, int n, int NK, int heads) {
#if W5_SM89
  constexpr int D = 48, DP = 64, BK = 32, BQ = 32, RR = 5, NTR = 64;
  constexpr int KSTR = BK * DP, VSTR = D * BK, KV = KSTR + VSTR, BSTR = BQ * BK * 2, STAGE = RR * KV + BSTR;  // 19968 B, 2*STAGE=39936 B!
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const int rl = rw;

  auto vOff32 = [](int dim, int k16) { return dim * 32 + ((k16 ^ ((dim >> 2) & 1)) << 4); };
  auto bSw32h = [](int r, int c) { return (r << 5) + (c ^ (((r >> 1) & 3) << 3)); };

  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const int kLk = tloc >> 2, kC16 = tloc & 3;
  const uint32_t smK0 = smBase + (uint32_t)(rw * KV + w5Sw64b(kLk, kC16 << 4));
  const uint8_t* gK = reinterpret_cast<const uint8_t*>(K8) + (((size_t)rl * heads + h) * (size_t)NK + kLk) * DP + (kC16 << 4);

  const int vDim = tloc >> 1, vK16 = tloc & 1;
  const uint32_t smV0 = smBase + (uint32_t)(rw * KV + KSTR + vOff32(vDim, vK16));
  const uint8_t* gV = reinterpret_cast<const uint8_t*>(Vt8) + ((size_t)rl * W + h * D + vDim) * (size_t)NK + (vK16 << 4);

  const half* biasHead = bias + (size_t)h * n * biasStride;
  auto issueTile = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    w5CpAsync16S(smK0 + stOff, gK, 16);
    w5CpAsync16S(smK0 + stOff + 1024u, gK + (size_t)16 * DP, 16);
    gK += (size_t)BK * DP;
    w5CpAsync16S(smV0 + stOff, gV, 16);
    if (tloc < 32) w5CpAsync16S(smV0 + stOff + 1024u, gV + (size_t)32 * NK, 16);
    gV += BK;
    if (tid < 128) {
      half* Bs = reinterpret_cast<half*>(smem + (st ? STAGE : 0) + RR * KV);
      int qi = tid >> 2, c = (tid & 3) << 3, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      w5CpAsync16(Bs + bSw32h(qi, c), ok ? (biasHead + (size_t)i * biasStride + j0 + c) : biasHead, ok);
    }
    w5CpCommit();
  };

  issueTile(0, 0);

  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + (size_t)rl * n * W + h * D;
  auto q4 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    return *reinterpret_cast<const uint32_t*>(qBase + (size_t)i * W + e);
  };
  uint32_t qa[2][4];
  {
    int qi0 = q0 + warp * 16 + g, qi1 = qi0 + 8;
    qa[0][0] = q4(qi0, 4 * tig);      qa[0][1] = q4(qi1, 4 * tig);
    qa[0][2] = q4(qi0, 16 + 4 * tig); qa[0][3] = q4(qi1, 16 + 4 * tig);
    qa[1][0] = q4(qi0, 32 + 4 * tig); qa[1][1] = q4(qi1, 32 + 4 * tig);
    qa[1][2] = 0u;                    qa[1][3] = 0u;
  }

  float o[6][4] = {};
  float lsum0 = 0.f, lsum1 = 0.f;
  constexpr float kHnOff = 7.957f, kSpecTol = 0.65f;
  __half2 bias135[2] = { w5ConstH2(0u), w5ConstH2(0u) };
  float mx0 = -INFINITY, mx1 = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;
  const int bRow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int kBase = w5Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issueTile((tile + 1) * BK, st ^ 1); w5CpWait<1>(); }
    else w5CpWait<0>();
    __syncthreads();
    const uint8_t* Ks = smem + st * STAGE + rw * KV;
    const uint8_t* Vs = Ks + KSTR;
    const half* Bs = reinterpret_cast<const half*>(smem + st * STAGE + RR * KV);

    uint32_t pa[4];
    {
      uint32_t sh[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4]; w5Ldsm4(r4, Bs + bSw32h(bRow, nt * 8 + bCol));
        sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
      }
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t kb0[4], kb1[4];
        w5Ldsm4(kb0, Ks + kBase + (nt >> 1) * 1024);
        w5Ldsm4(kb1, Ks + (kBase ^ 32) + (nt >> 1) * 1024);
        w5Mma8h(sh[nt],     qa[0], kb0[0], kb0[1]);
        w5Mma8h(sh[nt + 1], qa[0], kb0[2], kb0[3]);
        w5Mma8h(sh[nt],     qa[1], kb1[0], kb1[1]);
        w5Mma8h(sh[nt + 1], qa[1], kb1[2], kb1[3]);
      }
      if (tile == tiles - 1 && (n & 31) != 0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int jCol = tile * BK + nt * 8 + tig * 2;
          if (jCol >= n) { sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u; }
          else if (jCol + 1 >= n) { sh[nt][0] = (sh[nt][0] & 0x0000FFFFu) | 0xFC000000u; sh[nt][1] = (sh[nt][1] & 0x0000FFFFu) | 0xFC000000u; }
        }
      }
      __half2 x0 = w5AsH2(sh[0][0]), x1 = w5AsH2(sh[0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) { x0 = __hmax2(x0, w5AsH2(sh[nt][0])); x1 = __hmax2(x1, w5AsH2(sh[nt][1])); }
      float t0 = fmaxf(__low2float(x0), __high2float(x0));
      float t1 = fmaxf(__low2float(x1), __high2float(x1));
      bool over = (t0 > mx0 + kSpecTol) || (t1 > mx1 + kSpecTol);
      if (tile == 0 || __any_sync(~0u, over)) {
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        float n0 = __half2float(__float2half(fmaxf(mx0, t0)));
        float n1 = __half2float(__float2half(fmaxf(mx1, t1)));
        if (tile > 0) {
          float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
#pragma unroll
          for (int et = 0; et < 6; ++et) { o[et][0] *= c0; o[et][1] *= c0; o[et][2] *= c1; o[et][3] *= c1; }
          lsum0 *= c0; lsum1 *= c1;
        }
        mx0 = n0; mx1 = n1;
        bias135[0] = __float2half2_rn(135.0f + kHnOff - fmaxf(n0, -8192.f));
        bias135[1] = __float2half2_rn(135.0f + kHnOff - fmaxf(n1, -8192.f));
      }
      pa[0] = w5PackE4m3x4ScoresBias135(sh[0][0], sh[1][0], bias135[0]);
      pa[1] = w5PackE4m3x4ScoresBias135(sh[0][1], sh[1][1], bias135[1]);
      pa[2] = w5PackE4m3x4ScoresBias135(sh[2][0], sh[3][0], bias135[0]);
      pa[3] = w5PackE4m3x4ScoresBias135(sh[2][1], sh[3][1], bias135[1]);
    }
    uint32_t lsh[2] = {};
    w5Mma8h(lsh, pa, 0x38383838u, 0x38383838u);
#pragma unroll
    for (int et = 0; et < 6; et += 2) {
      uint32_t vb[4];
      int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
      w5Ldsm4(vb, Vs + vOff32(dim, qm & 1));
      w5Mma8f(o[et],     pa, vb[0], vb[1]);
      w5Mma8f(o[et + 1], pa, vb[2], vb[3]);
    }
    lsum0 += __low2float(w5AsH2(lsh[0]));
    lsum1 += __low2float(w5AsH2(lsh[1]));
    __syncthreads();
  }

  uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * 64);  // 10 * 1024 = 10240 B <= 39936 B
  const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + (size_t)rl * n * W + h * D;
  uint8_t* oBase = reinterpret_cast<uint8_t*>(out8) + (size_t)rl * n * W + h * D;
  {
    int r = lane / 3, c16 = (lane - r * 3) << 4;
    int qi = q0 + warp * 16 + r;
    *reinterpret_cast<uint4*>(Os + r * 64 + c16) =
      (qi < n) ? *reinterpret_cast<const uint4*>(gBase + (size_t)qi * W + c16) : make_uint4(0, 0, 0, 0);
  }
  if (lane < 16) {
    int idx = 32 + lane;
    int r = idx / 3, c16 = (idx - r * 3) << 4;
    int qi = q0 + warp * 16 + r;
    *reinterpret_cast<uint4*>(Os + r * 64 + c16) =
      (qi < n) ? *reinterpret_cast<const uint4*>(gBase + (size_t)qi * W + c16) : make_uint4(0, 0, 0, 0);
  }
  __syncwarp();
  float inv0 = 1.f / lsum0, inv1 = 1.f / lsum1;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    int e = et * 8 + tig * 2;
    __nv_fp8x2_e4m3 g0, g1;
    g0.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + g * 64 + e);
    g1.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + (g + 8) * 64 + e);
    float2 a = float2(g0), b = float2(g1);
    *reinterpret_cast<unsigned short*>(Os + g * 64 + e)       = w5F2ToE4m3(o[et][0] * inv0 * w5SigmH(a.x), o[et][1] * inv0 * w5SigmH(a.y));
    *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + e) = w5F2ToE4m3(o[et][2] * inv1 * w5SigmH(b.x), o[et][3] * inv1 * w5SigmH(b.y));
  }
  __syncwarp();
  {
    int r = lane / 3, c16 = (lane - r * 3) << 4;
    int qi = q0 + warp * 16 + r;
    if (qi < n) *reinterpret_cast<uint4*>(oBase + (size_t)qi * W + c16) = *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
  }
  if (lane < 16) {
    int idx = 32 + lane;
    int r = idx / 3, c16 = (idx - r * 3) << 4;
    int qi = q0 + warp * 16 + r;
    if (qi < n) *reinterpret_cast<uint4*>(oBase + (size_t)qi * W + c16) = *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
  }
#endif
}

// ============================================================================
// Wave 14 Pillar D: 8-bit Diffusion Attention D=48
//   1) flash8_D48_5S_Out8K: NS=5 sample-shared Bs (320 thr = 10 warps: 2 Q-warps MT=2 BQ=64 x 5 samples,
//      86 KB SMEM, 0 spills, 2.5x less Bs L2 traffic, coalesced 64B Head-Major K8, hardware ex2.approx.f16x2!)
//   2) flash8_D48_Out8K: general NS fallback (128 thr = 4 warps MT=2 BQ=128, 46 KB -> 2 CTAs/SM? 1 CTA/SM 255 regs 0 spills)
// ============================================================================

__global__ void __launch_bounds__(320, 1)
flash8_D48_5S_Out8K(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
                    const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
                    F8* __restrict__ out8, int n, int NK, int heads) {
#if W5_SM89
  constexpr int D = 48, DP = 64, BK = 64, MT = 2, BQ = 64, RR = 5, NTR = 64, NT = 320;
  constexpr int KSTR = BK * DP, VSTR = D * BK, KV = KSTR + VSTR, BSTR = BQ * BK * 2, STAGE = RR * KV + BSTR;  // 44032 B, 2*STAGE=88064 B (86 KB)
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const int rl = rw;

  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const int kLk = tloc >> 2, kC16 = tloc & 3;
  const uint32_t smK0 = smBase + (uint32_t)(rw * KV + w5Sw64b(kLk, kC16 << 4));
  const uint8_t* gK = reinterpret_cast<const uint8_t*>(K8) + (((size_t)rl * heads + h) * (size_t)NK + kLk) * DP + (kC16 << 4);

  const int vDim = tloc >> 2, vK16 = tloc & 3;
  const uint32_t smV0 = smBase + (uint32_t)(rw * KV + KSTR + w5Sw64b(vDim, vK16 << 4));
  const uint8_t* gV = reinterpret_cast<const uint8_t*>(Vt8) + ((size_t)rl * W + h * D + vDim) * (size_t)NK + (vK16 << 4);

  const half* biasHead = bias + (size_t)h * n * biasStride;
  auto issueTile = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      w5CpAsync16S(smK0 + stOff + (uint32_t)(m * 1024), gK + (size_t)(m * 16) * DP, 16);
    }
    gK += (size_t)BK * DP;
#pragma unroll
    for (int m = 0; m < 3; ++m) {
      w5CpAsync16S(smV0 + stOff + (uint32_t)(m * 1024), gV + (size_t)(m * 16) * NK, 16);
    }
    gV += BK;
    half* Bs = reinterpret_cast<half*>(smem + (st ? STAGE : 0) + RR * KV);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      int u = tid + m * NT;
      if (u < BQ * 8) {
        int qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
        bool ok = i < n && j0 + c < n;
        w5CpAsync16(Bs + w5Sw64h(qi, c), ok ? (biasHead + (size_t)i * biasStride + j0 + c) : biasHead, ok);
      }
    }
    w5CpCommit();
  };

  issueTile(0, 0);

  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + (size_t)rl * n * W + h * D;
  auto q4 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    return *reinterpret_cast<const uint32_t*>(qBase + (size_t)i * W + e);
  };
  uint32_t qa[MT][2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int qi0 = q0 + warp * 32 + mt * 16 + g, qi1 = qi0 + 8;
    qa[mt][0][0] = q4(qi0, 4 * tig);      qa[mt][0][1] = q4(qi1, 4 * tig);
    qa[mt][0][2] = q4(qi0, 16 + 4 * tig); qa[mt][0][3] = q4(qi1, 16 + 4 * tig);
    qa[mt][1][0] = q4(qi0, 32 + 4 * tig); qa[mt][1][1] = q4(qi1, 32 + 4 * tig);
    qa[mt][1][2] = 0u;                    qa[mt][1][3] = 0u;
  }

  float o[MT][6][4] = {};
  float lsum0[MT] = {}, lsum1[MT] = {};
  constexpr float kHnOff = 7.957f;
  constexpr float kSpecTol = 0.65f;
  __half2 bias135[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) bias135[mt][0] = bias135[mt][1] = w5ConstH2(0u);
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;
  const int kBase = w5Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issueTile((tile + 1) * BK, st ^ 1); w5CpWait<1>(); }
    else w5CpWait<0>();
    __syncthreads();
    const uint8_t* Ks = smem + st * STAGE + rw * KV;
    const uint8_t* Vs = Ks + KSTR;
    half* Bs = reinterpret_cast<half*>(smem + st * STAGE + RR * KV);
    if (tile == tiles - 1 && (n & 63) != 0) {
      int jBase = tile * BK;
      for (int idx = tid; idx < BQ * BK; idx += NT) {
        int qi = idx >> 6, kj = idx & 63;
        if (jBase + kj >= n) Bs[w5Sw64h(qi, kj)] = __ushort_as_half(0xFC00u);
      }
      __syncthreads();
    }
    uint32_t pa[2][MT][4];
    {
      uint32_t sh[MT][8][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        int bRow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          uint32_t r4[4]; w5Ldsm4(r4, Bs + w5Sw64h(bRow, nt * 8 + bCol));
          sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t kb0[4], kb1[4];
        w5Ldsm4(kb0, Ks + kBase + (nt >> 1) * 1024);
        w5Ldsm4(kb1, Ks + (kBase ^ 32) + (nt >> 1) * 1024);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          w5Mma8h(sh[mt][nt],     qa[mt][0], kb0[0], kb0[1]);
          w5Mma8h(sh[mt][nt + 1], qa[mt][0], kb0[2], kb0[3]);
          w5Mma8h(sh[mt][nt],     qa[mt][1], kb1[0], kb1[1]);
          w5Mma8h(sh[mt][nt + 1], qa[mt][1], kb1[2], kb1[3]);
        }
      }
      float t0_[MT], t1_[MT];
      bool over = false;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = w5AsH2(sh[mt][0][0]), x1 = w5AsH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, w5AsH2(sh[mt][nt][0])); x1 = __hmax2(x1, w5AsH2(sh[mt][nt][1])); }
        t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
        t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
        over |= (t0_[mt] > mx[mt][0] + kSpecTol) || (t1_[mt] > mx[mt][1] + kSpecTol);
      }
      if (tile == 0 || __any_sync(~0u, over)) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
          if (tile > 0) {
            float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
#pragma unroll
            for (int et = 0; et < 6; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
            lsum0[mt] *= c0; lsum1[mt] *= c1;
          }
          mx[mt][0] = n0; mx[mt][1] = n1;
          bias135[mt][0] = __float2half2_rn(135.0f + kHnOff - fmaxf(n0, -8192.f));
          bias135[mt][1] = __float2half2_rn(135.0f + kHnOff - fmaxf(n1, -8192.f));
        }
      }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[t][mt][0] = w5PackE4m3x4ScoresBias135(sh[mt][4 * t][0],     sh[mt][4 * t + 1][0], bias135[mt][0]);
          pa[t][mt][1] = w5PackE4m3x4ScoresBias135(sh[mt][4 * t][1],     sh[mt][4 * t + 1][1], bias135[mt][1]);
          pa[t][mt][2] = w5PackE4m3x4ScoresBias135(sh[mt][4 * t + 2][0], sh[mt][4 * t + 3][0], bias135[mt][0]);
          pa[t][mt][3] = w5PackE4m3x4ScoresBias135(sh[mt][4 * t + 2][1], sh[mt][4 * t + 3][1], bias135[mt][1]);
        }
      }
    }
    uint32_t lsh[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        w5Mma8h(lsh[mt], pa[t][mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 6; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        w5Ldsm4(vb, Vs + w5Sw64b(dim, (t * 2 + (qm & 1)) << 4));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { w5Mma8f(o[mt][et], pa[t][mt], vb[0], vb[1]); w5Mma8f(o[mt][et + 1], pa[t][mt], vb[2], vb[3]); }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      lsum0[mt] += __low2float(w5AsH2(lsh[mt][0]));
      lsum1[mt] += __low2float(w5AsH2(lsh[mt][1]));
    }
    __syncthreads();
  }
  // SMEM-staged coalesced uint4 G8 load & out8 store (stride 64 = 16B-aligned, 3 adjacent lanes = 48B contiguous!)
  uint8_t* Os = smem + (size_t)(tid >> 5) * (32 * 64);
  const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + (size_t)rl * n * W + h * D;
  uint8_t* oBase = reinterpret_cast<uint8_t*>(out8) + (size_t)rl * n * W + h * D;
#pragma unroll
  for (int it = 0; it < 3; ++it) {
    int idx = it * 32 + lane;
    int r = idx / 3, c16 = (idx - r * 3) << 4;
    int qi = q0 + warp * 32 + r;
    *reinterpret_cast<uint4*>(Os + r * 64 + c16) =
      (qi < n) ? *reinterpret_cast<const uint4*>(gBase + (size_t)qi * W + c16) : make_uint4(0, 0, 0, 0);
  }
  __syncwarp();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r0 = mt * 16 + g, r1 = r0 + 8;
    float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum1[mt];
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      int e = et * 8 + tig * 2;
      __nv_fp8x2_e4m3 g0, g1;
      g0.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + r0 * 64 + e);
      g1.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + r1 * 64 + e);
      float2 a = float2(g0), b = float2(g1);
      *reinterpret_cast<unsigned short*>(Os + r0 * 64 + e) = w5F2ToE4m3(o[mt][et][0] * inv0 * w5SigmH(a.x), o[mt][et][1] * inv0 * w5SigmH(a.y));
      *reinterpret_cast<unsigned short*>(Os + r1 * 64 + e) = w5F2ToE4m3(o[mt][et][2] * inv1 * w5SigmH(b.x), o[mt][et][3] * inv1 * w5SigmH(b.y));
    }
  }
  __syncwarp();
#pragma unroll
  for (int it = 0; it < 3; ++it) {
    int idx = it * 32 + lane;
    int r = idx / 3, c16 = (idx - r * 3) << 4;
    int qi = q0 + warp * 32 + r;
    if (qi < n) *reinterpret_cast<uint4*>(oBase + (size_t)qi * W + c16) = *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
  }
#endif
}

__global__ void __launch_bounds__(128, 2)
flash8_D48_Out8K(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
                 const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
                 F8* __restrict__ out8, int n, int NK, int heads, int rows) {
#if W5_SM89
  constexpr int D = 48, DP = 64, BK = 64, MT = 2, BQ = 128, NT = 128;
  constexpr int KSTR = BK * DP, VSTR = D * BK, KV = KSTR + VSTR, BSTR = BQ * BK * 2, STAGE = KV + BSTR;  // 2 * STAGE = 47104 B -> 2 CTAs/SM!
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const int bh = (int)blockIdx.y, h = bh / rows;
  const int rl = bh % rows;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const int kLk = tid >> 2, kC16 = tid & 3;
  const uint32_t smK0 = smBase + (uint32_t)w5Sw64b(kLk, kC16 << 4);
  const uint8_t* gK = reinterpret_cast<const uint8_t*>(K8) + (((size_t)rl * heads + h) * (size_t)NK + kLk) * DP + (kC16 << 4);
  const uint8_t* vtRow = reinterpret_cast<const uint8_t*>(Vt8) + ((size_t)rl * W + h * D) * (size_t)NK;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto issueTile = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    w5CpAsync16S(smK0 + stOff, gK, 16);
    w5CpAsync16S(smK0 + stOff + 2048u, gK + (size_t)32 * DP, 16);
    gK += (size_t)BK * DP;
    uint8_t* Vs = smem + (st ? STAGE : 0) + KSTR;
    for (int u = tid; u < D * 4; u += NT) {
      int dim = u >> 2, k16 = u & 3;
      w5CpAsync16(Vs + w5Sw64b(dim, k16 << 4), vtRow + (size_t)dim * NK + j0 + (k16 << 4), true);
    }
    half* Bs = reinterpret_cast<half*>(smem + (st ? STAGE : 0) + KV);
#pragma unroll
    for (int u = tid; u < BQ * 8; u += NT) {
      int qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      w5CpAsync16(Bs + w5Sw64h(qi, c), ok ? (biasHead + (size_t)i * biasStride + j0 + c) : biasHead, ok);
    }
    w5CpCommit();
  };

  issueTile(0, 0);

  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + (size_t)rl * n * W + h * D;
  auto q4 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    return *reinterpret_cast<const uint32_t*>(qBase + (size_t)i * W + e);
  };
  uint32_t qa[MT][2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int qi0 = q0 + warp * 32 + mt * 16 + g, qi1 = qi0 + 8;
    qa[mt][0][0] = q4(qi0, 4 * tig);      qa[mt][0][1] = q4(qi1, 4 * tig);
    qa[mt][0][2] = q4(qi0, 16 + 4 * tig); qa[mt][0][3] = q4(qi1, 16 + 4 * tig);
    qa[mt][1][0] = q4(qi0, 32 + 4 * tig); qa[mt][1][1] = q4(qi1, 32 + 4 * tig);
    qa[mt][1][2] = 0u;                    qa[mt][1][3] = 0u;
  }

  float o[MT][6][4] = {}, lsum[MT][4] = {};
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;
  const int kBase = w5Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issueTile((tile + 1) * BK, st ^ 1); w5CpWait<1>(); }
    else w5CpWait<0>();
    __syncthreads();
    const uint8_t* Ks = smem + st * STAGE;
    const uint8_t* Vs = Ks + KSTR;
    half* Bs = reinterpret_cast<half*>(smem + st * STAGE + KV);
    if (tile == tiles - 1 && (n & 63) != 0) {
      int jBase = tile * BK;
      for (int idx = tid; idx < BQ * BK; idx += NT) {
        int qi = idx >> 6, kj = idx & 63;
        if (jBase + kj >= n) Bs[w5Sw64h(qi, kj)] = __ushort_as_half(0xFC00u);
      }
      __syncthreads();
    }
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int bRow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4]; w5Ldsm4(r4, Bs + w5Sw64h(bRow, nt * 8 + bCol));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t kb0[4], kb1[4];
      w5Ldsm4(kb0, Ks + kBase + (nt >> 1) * 1024);
      w5Ldsm4(kb1, Ks + (kBase ^ 32) + (nt >> 1) * 1024);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        w5Mma8h(sh[mt][nt],     qa[mt][0], kb0[0], kb0[1]);
        w5Mma8h(sh[mt][nt + 1], qa[mt][0], kb0[2], kb0[3]);
        w5Mma8h(sh[mt][nt],     qa[mt][1], kb1[0], kb1[1]);
        w5Mma8h(sh[mt][nt + 1], qa[mt][1], kb1[2], kb1[3]);
      }
    }
    __half2 hn[MT][2];
    float t0_[MT], t1_[MT];
    bool over = false;
    constexpr float kSpecTol = 0.65f, kHnOff = 7.957f;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = w5AsH2(sh[mt][0][0]), x1 = w5AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, w5AsH2(sh[mt][nt][0])); x1 = __hmax2(x1, w5AsH2(sh[mt][nt][1])); }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
      t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      over |= (t0_[mt] > mx[mt][0] + kSpecTol) || (t1_[mt] > mx[mt][1] + kSpecTol);
    }
    if (tile == 0 || __any_sync(~0u, over)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
        float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
        mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
        for (int et = 0; et < 6; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
        lsum[mt][0] *= c0; lsum[mt][1] *= c0; lsum[mt][2] *= c1; lsum[mt][3] *= c1;
        hn[mt][0] = __float2half2_rn(n0 - kHnOff); hn[mt][1] = __float2half2_rn(n1 - kHnOff);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0] - kHnOff); hn[mt][1] = __float2half2_rn(mx[mt][1] - kHnOff); }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        pa[mt][0] = w5PackE4m3x4ScoresFast(sh[mt][4 * t][0],     sh[mt][4 * t + 1][0], hn[mt][0]);
        pa[mt][1] = w5PackE4m3x4ScoresFast(sh[mt][4 * t][1],     sh[mt][4 * t + 1][1], hn[mt][1]);
        pa[mt][2] = w5PackE4m3x4ScoresFast(sh[mt][4 * t + 2][0], sh[mt][4 * t + 3][0], hn[mt][0]);
        pa[mt][3] = w5PackE4m3x4ScoresFast(sh[mt][4 * t + 2][1], sh[mt][4 * t + 3][1], hn[mt][1]);
        w5Mma8f(lsum[mt], pa[mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 6; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        w5Ldsm4(vb, Vs + w5Sw64b(dim, (t * 2 + (qm & 1)) << 4));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { w5Mma8f(o[mt][et], pa[mt], vb[0], vb[1]); w5Mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]); }
      }
    }
    __syncthreads();
  }
  const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + (size_t)rl * n * W + h * D;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int qi0 = q0 + warp * 32 + mt * 16 + g, qi1 = qi0 + 8;
    float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][2];
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      int e = et * 8 + tig * 2;
      if (qi0 < n) {
        __nv_fp8x2_e4m3 ge; ge.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(gBase + (size_t)qi0 * W + e);
        float2 a = float2(ge);
        *reinterpret_cast<unsigned short*>(out8 + ((size_t)rl * n + qi0) * W + h * D + e) =
          w5F2ToE4m3(o[mt][et][0] * inv0 * w5SigmH(a.x), o[mt][et][1] * inv0 * w5SigmH(a.y));
      }
      if (qi1 < n) {
        __nv_fp8x2_e4m3 ge; ge.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(gBase + (size_t)qi1 * W + e);
        float2 a = float2(ge);
        *reinterpret_cast<unsigned short*>(out8 + ((size_t)rl * n + qi1) * W + h * D + e) =
          w5F2ToE4m3(o[mt][et][2] * inv1 * w5SigmH(a.x), o[mt][et][3] * inv1 * w5SigmH(a.y));
      }
    }
  }
#endif
}

// ============================================================================
// Host Launchers
// ============================================================================
void packBiasW8PerHead(const half* WbPad16, F8* out, float* invScale, int C, cudaStream_t stream) {
  packBiasW8PerHeadK<<<16, 128, 0, stream>>>(WbPad16, out, invScale, C);
}

void launchLnQkvgBias8_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                           const float* pair, const float* sc, const float* of,
                           const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                           F8* Q8, F8* K8, F8* Vt8, F8* G8, half* bias,
                           int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                           float alphaQkvg, float qScaleLog2e, cudaStream_t stream) {
  constexpr size_t smem = 32768;  // 32 KB -> 3 blks/SM!
  dim3 g((n + 63) / 64, (unsigned)rows);
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w5SmemOnce(lnQkvgBias8_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBias8_384K<PT, TR, SW, DB><<<g, 128, smem, stream>>>(
      pair, sc, of, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias, n, NK, heads, biasStride, r0, alphaQkvg, qScaleLog2e);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto dispatchDb = [&](auto ptTag, auto trTag, auto swTag) {
    if (doBias) go(ptTag, trTag, swTag, std::true_type{});
    else        go(ptTag, trTag, swTag, std::false_type{});
  };
  auto dispatchSw = [&](auto ptTag, auto trTag) {
    if (swapBias) dispatchDb(ptTag, trTag, std::true_type{});
    else          dispatchDb(ptTag, trTag, std::false_type{});
  };
  auto dispatchTr = [&](auto ptTag) {
    if (tr) dispatchSw(ptTag, std::true_type{});
    else    dispatchSw(ptTag, std::false_type{});
  };
  if (pairBf16) dispatchTr(BF{}); else dispatchTr(FL{});
}

void launchLnQkvgBiasH16_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                             const float* pair, const float* sc, const float* of,
                             const half* Wqkvg, const half* Wbias16,
                             half* qkvg, half* bias,
                             int n, int heads, int biasStride, size_t r0, size_t rows, cudaStream_t stream) {
  constexpr size_t smem = 49152;  // 48 KB -> 2 blks/SM!
  dim3 g((n + 63) / 64, (unsigned)rows);
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w5SmemOnce(lnQkvgBiasH16_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBiasH16_384K<PT, TR, SW, DB><<<g, 128, smem, stream>>>(
      pair, sc, of, Wqkvg, Wbias16, qkvg, bias, n, heads, biasStride, r0);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto dispatchDb = [&](auto ptTag, auto trTag, auto swTag) {
    if (doBias) go(ptTag, trTag, swTag, std::true_type{});
    else        go(ptTag, trTag, swTag, std::false_type{});
  };
  auto dispatchSw = [&](auto ptTag, auto trTag) {
    if (swapBias) dispatchDb(ptTag, trTag, std::true_type{});
    else          dispatchDb(ptTag, trTag, std::false_type{});
  };
  auto dispatchTr = [&](auto ptTag) {
    if (tr) dispatchSw(ptTag, std::true_type{});
    else    dispatchSw(ptTag, std::false_type{});
  };
  if (pairBf16) dispatchTr(BF{}); else dispatchTr(FL{});
}

void packDiffBiasHalfToE5m2(const half* biasHalf, F8* bias8, int heads, int n, int biasStride,
                            int NP_Q, int NK, cudaStream_t stream) {
  size_t total = (size_t)heads * (size_t)NP_Q * (size_t)NK;
  packDiffBiasHalfToE5m2K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(
    biasHalf, bias8, heads, n, biasStride, NP_Q, NK);
}

void launchDiffQkvg8_768(const F8* X8, const F8* Wqkvg8, const float* qBias,
                         F8* Q8, F8* K8, F8* Vt8, F8* G8,
                         int n, int NK, int rows, float alpha, float qScaleLog2e, cudaStream_t stream,
                         bool g4Mode) {
  if (rows > 1) {
    const int totalTiles64 = rows * ((n + 63) / 64);
    dim3 g(24u, (unsigned)((totalTiles64 + 1) / 2));
    if (g4Mode) {
      static thread_local bool doneFlat64G4 = false;
      w5SmemOnce(diffQkvg8_Flat64_768K<true>, doneFlat64G4, W5_GEMM8_SMEM);
      diffQkvg8_Flat64_768K<true><<<g, 128, W5_GEMM8_SMEM, stream>>>(X8, Wqkvg8, qBias, Q8, K8, Vt8, G8, n, NK, rows, alpha, qScaleLog2e);
    } else {
      static thread_local bool doneFlat64 = false;
      w5SmemOnce(diffQkvg8_Flat64_768K<false>, doneFlat64, W5_GEMM8_SMEM);
      diffQkvg8_Flat64_768K<false><<<g, 128, W5_GEMM8_SMEM, stream>>>(X8, Wqkvg8, qBias, Q8, K8, Vt8, G8, n, NK, rows, alpha, qScaleLog2e);
    }
    return;
  }
  (void)g4Mode;
  if ((n & 15) == 0 && rows > 1) {
    static thread_local bool doneFlat = false;
    w5SmemOnce(diffQkvg8_Flat768K, doneFlat, W5_GEMM8_SMEM);
    const int totalRows = rows * n;
    dim3 g(24u, (unsigned)((totalRows + 127) / 128));
    diffQkvg8_Flat768K<<<g, 128, W5_GEMM8_SMEM, stream>>>(X8, Wqkvg8, qBias, Q8, K8, Vt8, G8, n, NK, rows, alpha, qScaleLog2e);
    return;
  }
  static thread_local bool done = false;
  w5SmemOnce(diffQkvg8_768K, done, W5_GEMM8_SMEM);
  dim3 g(24, (n + 63) / 64, (rows + 1) / 2);
  diffQkvg8_768K<<<g, 128, W5_GEMM8_SMEM, stream>>>(X8, Wqkvg8, qBias, Q8, K8, Vt8, G8, n, NK, rows, alpha, qScaleLog2e);
}

void launchFlash8_D48_Out8(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8,
                           const half* bias, int biasStride, F8* out8,
                           int n, int NK, int heads, int rows, cudaStream_t stream,
                           const F8* bias8, int bias8NPQ, bool g4Mode) {
  if (rows == 5 && n >= 128 && n <= 800) {
    constexpr int BQ = 80, bytes = 2 * (2 * (64 * 64 + 48 * 64) + 80 * 64 * 2);  // 49152 B -> 2 CTAs/SM (20 warps/SM)!
    static thread_local bool doneSmall = false;
    w5SmemOnce(flash8_D48_80x5S_SmallK, doneSmall, bytes);
    dim3 g((unsigned)((n + BQ - 1) / BQ), 3u * (unsigned)heads);
    flash8_D48_80x5S_SmallK<<<g, 320, bytes, stream>>>(Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads);
    return;
  }
  if (rows == 5 && n > 800) {
    constexpr int BQ = 64;
    dim3 g((unsigned)((n + BQ - 1) / BQ), (unsigned)heads);
    if (bias8 != nullptr && bias8NPQ >= ((n + 63) / 64 * 64)) {
      constexpr int bytes8 = 2 * (5 * (64 * 64 + 48 * 64) + 64 * 64);
      if (g4Mode) {
        static thread_local bool done20wB8G4 = false;
        w5SmemOnce((flash8_D48_5S_20wK<true, true>), done20wB8G4, bytes8);
        flash8_D48_5S_20wK<true, true><<<g, 640, bytes8, stream>>>(Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, bias8, bias8NPQ);
      } else {
        static thread_local bool done20wB8 = false;
        w5SmemOnce((flash8_D48_5S_20wK<true, false>), done20wB8, bytes8);
        flash8_D48_5S_20wK<true, false><<<g, 640, bytes8, stream>>>(Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, bias8, bias8NPQ);
      }
      return;
    }
    (void)g4Mode;
    constexpr int bytes = 2 * (5 * (64 * 64 + 48 * 64) + 64 * 64 * 2);  // 88064 B (86 KB), 640 thr = 20 warps/SM!
    static thread_local bool done20w = false;
    w5SmemOnce((flash8_D48_5S_20wK<false, false>), done20w, bytes);
    flash8_D48_5S_20wK<false, false><<<g, 640, bytes, stream>>>(Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads);
    return;
  }
  (void)g4Mode;
  if (rows == 5 && n >= 128) {
    constexpr int BQ = 64, bytes = 2 * (5 * (64 * 64 + 48 * 64) + 64 * 64 * 2);  // 88064 B (86 KB)
    static thread_local bool done = false;
    w5SmemOnce(flash8_D48_5S_Out8K, done, bytes);
    dim3 g((n + BQ - 1) / BQ, (unsigned)heads);
    flash8_D48_5S_Out8K<<<g, 320, bytes, stream>>>(Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads);
    return;
  }
  constexpr int BQ = 128, bytes = 2 * (64 * 64 + 48 * 64 + 128 * 64 * 2);  // 47104 B -> 2 blks/SM
  static thread_local bool done = false;
  w5SmemOnce(flash8_D48_Out8K, done, bytes);
  dim3 g((n + BQ - 1) / BQ, (unsigned)(rows * heads));
  flash8_D48_Out8K<<<g, 128, bytes, stream>>>(Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows);
}

}  // namespace sm89
