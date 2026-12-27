// Wave 6 (Round 2) dedicated sm_89 (Ada Lovelace / L40S) kernels:
//   16-bit:
//     - 1-kernel fused Pair Transition H16 (WM=6 WN=4, R=96, 24w, 96 KB, 79 regs, 0 spills, with FUSE_HEADS)
//     - 3-stage per-warp scaled-FP16 Triangle Input H16 (small-n fallback for LtF16 NT)
//   8-bit:
//     - ALL-HEAD-MAJOR [rows, 12, n, 32] Grid Attention pipeline:
//         lnQkvgBias8HM_384K (small-n fallback) -> flash8AllHmK -> gridOutAll384_8HmK
#include "sm89_opt.h"
#include <cstdio>
#include <type_traits>

namespace sm89 {

constexpr float W6_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ __half2 w6AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w6AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t w6PackH2(float a, float b) { return w6AsU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float w6SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t w6Ex2h2(uint32_t x) {
  uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ __half2 w6ConstH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint4 w6Ldcs16(const void* src) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
  return v;
#else
  return *reinterpret_cast<const uint4*>(src);
#endif
}
__device__ __forceinline__ void w6Stcs16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void w6CpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w6CpAsync16First(void* dst, const void* src, bool valid) {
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
__device__ __forceinline__ void w6CpAsync16S(uint32_t smemDst, const void* src, int validBytes) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smemDst), "l"(src), "r"(validBytes) : "memory");
#else
  (void)smemDst; (void)src; (void)validBytes;
#endif
}
__device__ __forceinline__ uint64_t w6PolicyEvictLast() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ull;
#endif
}
__device__ __forceinline__ void w6CpAsync16SKeep(uint32_t smemDst, const void* src, int validBytes, uint64_t policy) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(smemDst), "l"(src), "r"(validBytes), "l"(policy) : "memory");
#else
  (void)smemDst; (void)src; (void)validBytes; (void)policy;
#endif
}
__device__ __forceinline__ void w6CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w6CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w6BarSync128(int rw) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  if (rw == 0)      asm volatile("bar.sync 1, 128;" ::: "memory");
  else if (rw == 1) asm volatile("bar.sync 2, 128;" ::: "memory");
  else if (rw == 2) asm volatile("bar.sync 3, 128;" ::: "memory");
  else              asm volatile("bar.sync 4, 128;" ::: "memory");
#else
  (void)rw;
  __syncthreads();
#endif
}
__device__ __forceinline__ void w6Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w6Ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w6Mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void w6Mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define W6_SM89 1
__device__ __forceinline__ void w6Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void w6Mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w6E4m3x2h(uint32_t h) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
__device__ __forceinline__ uint32_t w6F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short w6F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t w6PackE4m3x4Scores(uint32_t s0, uint32_t s1, __half2 hn) {
  uint32_t y0 = w6Ex2h2(w6AsU32(__hsub2(w6AsH2(s0), hn)));
  uint32_t y1 = w6Ex2h2(w6AsU32(__hsub2(w6AsH2(s1), hn)));
  uint32_t r;
  asm("{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\n\tcvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n\tmov.b32 %0, {lo, hi};\n\t}"
      : "=r"(r) : "r"(y0), "r"(y1));
  return r;
}
__device__ __forceinline__ uint32_t w6PackE4m3x4ScoresFast(uint32_t s0, uint32_t s1, __half2 hn) {
  const __half2 h135 = w6ConstH2(0x58385838u);  // 135.0h -> 0x5800 + 56 (1 ULP = 1/8 = E4M3 mantissa step!)
  const __half2 hMin = w6ConstH2(0x58005800u);  // 128.0h -> low byte 0x00 (0.0 e4m3)
  const __half2 hMax = w6ConstH2(0x587E587Eu);  // 143.75h -> low byte 0x7E (448.0 e4m3, max finite, never 0x7F NaN)
  __half2 y0 = __hmin2(__hmax2(__hadd2(__hsub2(w6AsH2(s0), hn), h135), hMin), hMax);
  __half2 y1 = __hmin2(__hmax2(__hadd2(__hsub2(w6AsH2(s1), hn), h135), hMin), hMax);
  return __byte_perm(w6AsU32(y0), w6AsU32(y1), 0x6420u);
}
__device__ __forceinline__ uint32_t w6PackE4m3x4ScoresBias135(uint32_t s0, uint32_t s1, __half2 bias135) {
  const __half2 hMin = w6ConstH2(0x58005800u);  // 128.0h -> low byte 0x00 (0.0 e4m3)
  // With kHnOff=2.957f and kSpecTol=0.65f, s + bias135 <= 140.0h (0x5860) << 143.75h (0x587E) across all FP16 mx in [-8192,8192]!
  __half2 y0 = __hmax2(__hadd2(w6AsH2(s0), bias135), hMin);
  __half2 y1 = __hmax2(__hadd2(w6AsH2(s1), bias135), hMin);
  return __byte_perm(w6AsU32(y0), w6AsU32(y1), 0x6420u);
}
__device__ __forceinline__ void w6UnpackBias8Pair(uint32_t packed4, uint32_t& hEven, uint32_t& hOdd) {
  // E5M2 byte is the exact high byte of IEEE FP16 -> 0 CVT, 0 HMUL2, pure 1-cycle PRMT!
  hEven = __byte_perm(0u, packed4, 0x5040u);
  hOdd  = __byte_perm(0u, packed4, 0x7060u);
}
__device__ __forceinline__ __half2 w6E4m3x2ToH2(unsigned short u) {
  __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u, __NV_E4M3);
  return *reinterpret_cast<__half2*>(&hr);
}
__device__ __forceinline__ void w6AccLshAlu(uint32_t (&lsh)[2], const uint32_t (&pa)[4]) {
  __half2 s0 = __hadd2(w6E4m3x2ToH2((unsigned short)pa[0]), w6E4m3x2ToH2((unsigned short)(pa[0] >> 16)));
  __half2 s2 = __hadd2(w6E4m3x2ToH2((unsigned short)pa[2]), w6E4m3x2ToH2((unsigned short)(pa[2] >> 16)));
  lsh[0] = w6AsU32(__hadd2(w6AsH2(lsh[0]), __hadd2(s0, s2)));
  __half2 s1 = __hadd2(w6E4m3x2ToH2((unsigned short)pa[1]), w6E4m3x2ToH2((unsigned short)(pa[1] >> 16)));
  __half2 s3 = __hadd2(w6E4m3x2ToH2((unsigned short)pa[3]), w6E4m3x2ToH2((unsigned short)(pa[3] >> 16)));
  lsh[1] = w6AsU32(__hadd2(w6AsH2(lsh[1]), __hadd2(s1, s3)));
}
#else
#define W6_SM89 0
__device__ __forceinline__ void w6Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ void w6Mma8f(float*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w6E4m3x2h(uint32_t) { return 0; }
__device__ __forceinline__ uint32_t w6F4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short w6F2ToE4m3(float, float) { return 0; }
__device__ __forceinline__ uint32_t w6PackE4m3x4Scores(uint32_t, uint32_t, __half2) { return 0; }
__device__ __forceinline__ uint32_t w6PackE4m3x4ScoresFast(uint32_t, uint32_t, __half2) { return 0; }
__device__ __forceinline__ uint32_t w6PackE4m3x4ScoresBias135(uint32_t, uint32_t, __half2) { return 0; }
__device__ __forceinline__ void w6UnpackBias8Pair(uint32_t, uint32_t&, uint32_t&) {}
__device__ __forceinline__ void w6AccLshAlu(uint32_t (&)[2], const uint32_t (&)[4]) {}
#endif

__device__ __forceinline__ int w6Sw64b(int r, int cBytes)  { return (r << 6) + (cBytes ^ (((r >> 1) & 3) << 4)); }
__device__ __forceinline__ int w6Sw128b(int r, int cBytes) { return (r << 7) + (cBytes ^ ((r & 7) << 4)); }
__device__ __forceinline__ int w6Sw32h(int r, int c)       { return (r << 5) + (c ^ (((r >> 1) & 3) << 3)); }
__device__ __forceinline__ int w6Sw64h(int r, int c)       { return (r << 6) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w6Sw128h(int r, int c)      { return (r << 7) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w6PSw64_8(int c, int r)     { return (c << 6) + (r ^ ((c & 3) << 4)); }
__device__ __forceinline__ int w6VtPerm64(int lk) {
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}

template <class PT> __device__ __forceinline__ void w6LdPair4(const PT* p, float& v0, float& v1, float& v2, float& v3) {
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

template <class PT> __device__ __forceinline__ void w6AddPair8(float* pair, size_t rowIdx, int col, int C, const uint4& ah, float alpha) {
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

template <class K> static void w6SmemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) fprintf(stderr, "smemAttr %d (%zu B): %s\n", (int)e, bytes, cudaGetErrorString(e));
    done = true;
  }
}

// ============================================================================
// 1) 16-bit 1-Kernel Fused Pair Transition (WM=6, WN=4 -> R=96, 24w, 96 KB, 79 regs, 0 spills!)
// ============================================================================
__global__ void packFusedTransW1_H16K(const half* __restrict__ W1, half* __restrict__ out, int C, int I) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)C * 2 * I;
  if (idx >= total) return;
  const int KC = C / 32;  // 12
  size_t tileIdx = idx >> 12;  // idx / 4096
  int rem = (int)(idx & 4095);
  int it = (int)(tileIdx / KC), kc = (int)(tileIdx - (size_t)it * KC);
  int lk = rem >> 7, ln = rem & 127;
  int k = kc * 32 + lk;
  int col = (ln < 64) ? (it * 64 + ln) : (I + it * 64 + (ln - 64));
  out[idx] = W1[(size_t)k * (2 * I) + col];
}

__global__ void packFusedTransW2_H16K(const half* __restrict__ W2, half* __restrict__ out, int I, int C) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)I * C;
  if (idx >= total) return;
  const int NC = C / 128;  // 3
  size_t tileIdx = idx >> 12;  // idx / 4096
  int rem = (int)(idx & 4095);
  int it = (int)(tileIdx / (2 * NC));
  int remT = (int)(tileIdx - (size_t)it * (2 * NC));
  int k2 = remT / NC, ch = remT - k2 * NC;
  int lk = rem >> 7, ln = rem & 127;
  int k = it * 64 + k2 * 32 + lk;
  int n = ch * 128 + ln;
  out[idx] = W2[(size_t)k * C + n];
}

template <class PT, bool FUSE_HEADS = false>
__global__ void __launch_bounds__(6 * 4 * 32, 1)
fusedPairTransH16_384K(const float* __restrict__ inPair, float* __restrict__ outPair,
                       const float* __restrict__ sc, const float* __restrict__ of,
                       const half* __restrict__ W1, const half* __restrict__ W2,
                       size_t rows, int I,
                       const float* __restrict__ hSc = nullptr, const float* __restrict__ hOf = nullptr,
                       const half* __restrict__ Wh16 = nullptr, float* __restrict__ pl = nullptr) {
  constexpr int C = 384, WM = 6, WN = 4, R = 16 * WM;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / WN, wn = warp % WN;
  const size_t row0 = (size_t)blockIdx.x * R;

  half* Xs = reinterpret_cast<half*>(smem);
  half* myXs = Xs + wm * (16 * C);
  for (int lr = wn; lr < 16; lr += WN) {
    size_t gr = row0 + wm * 16 + lr;
    float v[12], s = 0.f, ss = 0.f;
    if (gr < rows) {
      const PT* xp = reinterpret_cast<const PT*>(inPair) + gr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w6LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      h4.x = w6PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
      h4.y = w6PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
      *reinterpret_cast<uint2*>(myXs + kc * 512 + w6Sw32h(lr, ck)) = h4;
    }
  }
  __syncthreads();

  unsigned char* WsBase = smem + R * C * 2;
  auto Wst = [&](int s) { return reinterpret_cast<half*>(WsBase + s * 8192); };
  half* Gw = reinterpret_cast<half*>(WsBase + 16384) + wm * 512;  // 1 KB/wm, reused for k2=0 & k2=1! Total 96256 B <= 99 KB!
  auto issueW = [&](const half* srcTile, int st) {
    half* dst = Wst(st);
    if (tid < 512) {
      int k = tid >> 4, c = (tid & 15) << 3;
      w6CpAsync16(dst + w6Sw128h(k, c), srcTile + tid * 8, true);
    }
    w6CpCommit();
  };

  const int NTILES = I / 64, TOTAL_T = NTILES * 18;
  auto tilePtr = [&](int idx) -> const half* {
    int it = idx / 18, rem = idx - it * 18;
    return rem < 12 ? (W1 + (size_t)(it * 12 + rem) * 4096) : (W2 + (size_t)(it * 6 + rem - 12) * 4096);
  };
  issueW(tilePtr(0), 0);

  uint32_t acc[12][2] = {};  // 48 / 4 = 12
  const int l4 = lane >> 4, aLoc = w6Sw32h(lane & 15, l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);

  int tIdx = 0;
  for (int it = 0; it < NTILES; ++it) {
    uint32_t upG[2][2] = {}, upV[2][2] = {};
#pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
      int st = tIdx & 1;
      w6CpWait<0>();
      __syncthreads();
      if (tIdx + 1 < TOTAL_T) issueW(tilePtr(tIdx + 1), st ^ 1);
      const half* Bs = Wst(st);
      uint32_t a0[4], a1[4];
      w6Ldsm4(a0, myXs + kc * 512 + aLoc);
      w6Ldsm4(a1, myXs + kc * 512 + (aLoc ^ 16));
      int gnj = wn, vnj = 4 + wn;
      uint32_t bf0[4], bf1[4];
      w6Ldsm4t(bf0, Bs + (bBase0 ^ (gnj * 16)));
      w6Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (gnj * 16)));
      w6Mma16816h(upG[0], a0, bf0[0], bf0[1]); w6Mma16816h(upG[1], a0, bf0[2], bf0[3]);
      w6Mma16816h(upG[0], a1, bf1[0], bf1[1]); w6Mma16816h(upG[1], a1, bf1[2], bf1[3]);
      w6Ldsm4t(bf0, Bs + (bBase0 ^ (vnj * 16)));
      w6Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (vnj * 16)));
      w6Mma16816h(upV[0], a0, bf0[0], bf0[1]); w6Mma16816h(upV[1], a0, bf0[2], bf0[3]);
      w6Mma16816h(upV[0], a1, bf1[0], bf1[1]); w6Mma16816h(upV[1], a1, bf1[2], bf1[3]);
      ++tIdx;
    }
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      if (k2 == 1) __syncthreads();
      if ((wn >> 1) == k2) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          int gj = (wn & 1) * 2 + j;
          float2 g0 = __half22float2(w6AsH2(upG[j][0])), v0 = __half22float2(w6AsH2(upV[j][0]));
          float2 g1 = __half22float2(w6AsH2(upG[j][1])), v1 = __half22float2(w6AsH2(upV[j][1]));
          int col = gj * 8 + tig * 2;
          *reinterpret_cast<uint32_t*>(Gw + w6Sw32h(g, col))     = w6PackH2(g0.x * w6SigmH(g0.x) * v0.x, g0.y * w6SigmH(g0.y) * v0.y);
          *reinterpret_cast<uint32_t*>(Gw + w6Sw32h(g + 8, col)) = w6PackH2(g1.x * w6SigmH(g1.x) * v1.x, g1.y * w6SigmH(g1.y) * v1.y);
        }
      }
      __syncthreads();
      uint32_t ga0[4], ga1[4];
      w6Ldsm4(ga0, Gw + aLoc);
      w6Ldsm4(ga1, Gw + (aLoc ^ 16));
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        int st = tIdx & 1;
        w6CpWait<0>();
        __syncthreads();
        if (tIdx + 1 < TOTAL_T) issueW(tilePtr(tIdx + 1), st ^ 1);
        const half* Bs = Wst(st);
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf0[4], bf1[4];
          w6Ldsm4t(bf0, Bs + (bBase0 ^ (gnj * 16)));
          w6Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (gnj * 16)));
          int baseIdx = ch * 4 + 2 * nj;
          w6Mma16816h(acc[baseIdx],     ga0, bf0[0], bf0[1]);
          w6Mma16816h(acc[baseIdx + 1], ga0, bf0[2], bf0[3]);
          w6Mma16816h(acc[baseIdx],     ga1, bf1[0], bf1[1]);
          w6Mma16816h(acc[baseIdx + 1], ga1, bf1[2], bf1[3]);
        }
        ++tIdx;
      }
    }
  }
  __syncthreads();
  constexpr int COLS_W = 32;  // 128 / 4
  if constexpr (!FUSE_HEADS) {
    half* Os = reinterpret_cast<half*>(smem) + warp * 16 * COLS_W;
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * COLS_W + col)       = acc[ch * 4 + j][0];
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * COLS_W + col) = acc[ch * 4 + j][1];
      }
      __syncwarp();
      const int cBase = ch * 128 + wn * COLS_W;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 2, c8 = (idx & 3) << 3;
        size_t gr = row0 + wm * 16 + lr;
        if (gr >= rows) continue;
        uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * COLS_W + c8);
        w6AddPair8<PT>(outPair, gr, cBase + c8, C, ah, 1.f);
      }
      __syncwarp();
    }
  } else {
    // Stage Wh16 [384, 16] half = 12288 B at smem + 81920 ([81920..94208) <= 96256 B, ZERO extra SMEM!)
    half* Wb = reinterpret_cast<half*>(smem + 81920);
    if (tid < 768) {
      int k = tid >> 1, c0 = (tid & 1) << 3;
      w6CpAsync16(Wb + k * 16 + (c0 ^ ((k & 4) << 1)), Wh16 + tid * 8, true);
    }
    w6CpCommit();
    half* Os  = reinterpret_cast<half*>(smem);            // [0..36864): 48 rows x 384 half (row-major acc)
    half* LnS = reinterpret_cast<half*>(smem + 36864);    // [36864..73728): 48 rows x 384 half (tile-major LN, disjoint!)
    float* PlS = reinterpret_cast<float*>(smem + 73728);  // [73728..76800): 16 heads x 48 rows float
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm / 3) == halfB) {
        int lwm = wm - halfB * 3;
        half* myRow = Os + lwm * 16 * C;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int col = ch * 128 + wn * COLS_W + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(myRow + g * C + col)       = acc[ch * 4 + j][0];
            *reinterpret_cast<uint32_t*>(myRow + (g + 8) * C + col) = acc[ch * 4 + j][1];
          }
        }
      }
      __syncthreads();
      if (halfB == 0) { w6CpWait<0>(); __syncthreads(); }
      // All 24 warps cooperate on the 48 rows (2 rows/warp!): update pair + compute exact LN(new_pair)
      for (int r = warp; r < 48; r += 24) {
        size_t gr = row0 + halfB * 48 + r;
        float v[12], s = 0.f, ss = 0.f;
        if (gr < rows) {
          half* dlt = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dlt + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x, x0.y + y0.y);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x, x1.y + y1.y);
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
              uint2 dw = *reinterpret_cast<const uint2*>(dlt + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x; pv.y += y0.y; pv.z += y1.x; pv.w += y1.y;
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
        half* myTile = LnS + (r >> 4) * (16 * C);
        int lr = r & 15;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
          uint2 h4;
          h4.x = w6PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
          h4.y = w6PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
          int kc = c >> 5, ck = c & 31;
          *reinterpret_cast<uint2*>(myTile + kc * 512 + w6Sw32h(lr, ck)) = h4;
        }
      }
      __syncthreads();
      if (warp < 3) {
        const half* myTile = LnS + warp * (16 * C);
        const int bCl = l4 << 3;
        float bacc[2][4] = {};
#pragma unroll
        for (int kc = 0; kc < 12; ++kc) {
          uint32_t a0[4], a1[4], bf0[4], bf1[4];
          w6Ldsm4(a0, myTile + kc * 512 + aLoc);
          w6Ldsm4(a1, myTile + kc * 512 + (aLoc ^ 16));
          int k0 = kc * 32 + kl, k1 = k0 + 16;
          w6Ldsm4t(bf0, Wb + k0 * 16 + (bCl ^ ((k0 & 4) << 1)));
          w6Ldsm4t(bf1, Wb + k1 * 16 + (bCl ^ ((k1 & 4) << 1)));
          w6Mma16816f(bacc[0], a0, bf0[0], bf0[1]); w6Mma16816f(bacc[1], a0, bf0[2], bf0[3]);
          w6Mma16816f(bacc[0], a1, bf1[0], bf1[1]); w6Mma16816f(bacc[1], a1, bf1[2], bf1[3]);
        }
        int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int h = nt * 8 + tig * 2;
          PlS[h * 48 + lr0] = bacc[nt][0]; PlS[(h + 1) * 48 + lr0] = bacc[nt][1];
          PlS[h * 48 + lr1] = bacc[nt][2]; PlS[(h + 1) * 48 + lr1] = bacc[nt][3];
        }
      }
      __syncthreads();
      if (warp < 16) {
        for (int r = lane; r < 48; r += 32) {
          size_t gr = row0 + halfB * 48 + r;
          if (gr < rows) pl[(size_t)warp * rows + gr] = PlS[warp * 48 + r];
        }
      }
    }
  }
}

// ============================================================================
// 2) 16-bit 2-Stage Per-Warp Scaled-FP16 Triangle Input (feeds LtF16 NT for BOTH directions!)
// ============================================================================
template <class PT, bool TR>
__global__ void __launch_bounds__(128, 2)
triInFusedH16V2_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                     const float* __restrict__ sc, const float* __restrict__ of,
                     const half* __restrict__ Wp, half* __restrict__ a, half* __restrict__ b,
                     half* __restrict__ t2, int n, int np, size_t cs, float abScale) {
  constexpr int C = 384, R = 64, NTH = 128, NAB = 12, NT = 15;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * np, row0 = (size_t)blockIdx.x * R;

  uint32_t xa[24][4];
  const int l4 = lane >> 4, aLoc = w6Sw32h(lane & 15, l4 << 3);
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
    if (lr == g) msk0 = mv * abScale;
    if (lr == g + 8) msk1 = mv * abScale;
    float v[12], s = 0.f, ss = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w6LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      h4.x = w6PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
      h4.y = w6PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
      *reinterpret_cast<uint2*>(myXs + kc * 512 + w6Sw32h(lr, ck)) = h4;
    }
  }
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < 12; ++kc) {
    w6Ldsm4(xa[2 * kc],     myXs + kc * 512 + aLoc);
    w6Ldsm4(xa[2 * kc + 1], myXs + kc * 512 + (aLoc ^ 16));
  }
  __syncthreads();

  auto Wst = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  auto issueW = [&](int sIdx, int st) {
    half* dst = Wst(st);
    const half* src = Wp + (size_t)sIdx * 4096;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int k = u >> 4, c = (u & 15) << 3;
      w6CpAsync16(dst + w6Sw128h(k, c), src + u * 8, true);
    }
    w6CpCommit();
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
      int sIdx = t * 12 + kc, st = sIdx % 3;
      w6CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w6CpCommit();
      const half* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w6Ldsm4t(bf0, Bs + (bBase0 ^ (nj * 16)));
        w6Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (nj * 16)));
        w6Mma16816h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w6Mma16816h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w6Mma16816h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w6Mma16816h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < NAB) {
      // Per-warp Ta/Tb (2 KB/warp = 8 KB total at smem + 24 KB <= 48 KB, ZERO __syncthreads()!)
      half* Ta = reinterpret_cast<half*>(smem + 3 * 8192) + warp * (2 * 32 * 16);
      half* Tb = Ta + 32 * 16;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = h2 * 16 + j * 4 + tig;
          float2 p0 = __half22float2(w6AsH2(acc[h2 * 8 + j][0])),     p1 = __half22float2(w6AsH2(acc[h2 * 8 + j][1]));
          float2 q0 = __half22float2(w6AsH2(acc[h2 * 8 + j + 4][0])), q1 = __half22float2(w6AsH2(acc[h2 * 8 + j + 4][1]));
          Ta[chl * 16 + g]     = __float2half(p0.x * w6SigmH(q0.x) * msk0);
          Tb[chl * 16 + g]     = __float2half(p0.y * w6SigmH(q0.y) * msk0);
          Ta[chl * 16 + g + 8] = __float2half(p1.x * w6SigmH(q1.x) * msk1);
          Tb[chl * 16 + g + 8] = __float2half(p1.y * w6SigmH(q1.y) * msk1);
        }
      }
      __syncwarp();
      size_t q = row0 + warp * 16;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int idx = lane + 32 * i, chl = idx >> 1, r8 = (idx & 1) << 3;
        if (q + r8 < cs) {
          size_t at = (size_t)(t * 32 + chl) * cs + q + r8;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * 16 + r8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * 16 + r8);
        }
      }
      __syncwarp();
    } else {
      half* Os = reinterpret_cast<half*>(smem + 3 * 8192) + warp * 16 * 128;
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
        int idx = it * 32 + lane, lr = idx >> 4, c8 = (idx & 15) << 3;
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
  w6CpWait<0>();
}

// ============================================================================
// 5) 8-bit ALL-HEAD-MAJOR [rows, 12, n, 32] Grid Attention Pipeline!
// ============================================================================

// 5a) 2-stage LnQkvgBias8 writing Head-Major Q8, K8, G8 [rows, 12, n, 32] + Vt8 [rows, 384, NK] + bias!
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 3)
lnQkvgBias8HM_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                   const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                   F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                   half* __restrict__ bias, int n, int NK, int heads, int biasStride,
                   size_t r0, float alphaQkvg, float qScaleLog2e) {
#if W6_SM89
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
        w6LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w6Sw64b(lr, ck)) = w6F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
    }
  }
  __syncwarp();
  uint32_t xa[12][4];
  const int aLoc = w6Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w6Ldsm4(xa[2 * kc],     myXs + kc * 1024 + aLoc);
    w6Ldsm4(xa[2 * kc + 1], myXs + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  auto issueW = [&](const F8* srcTile, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(srcTile);
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w6CpAsync16(dst + w6Sw64b(ln, lk), src + u * 16, true);
    }
    w6CpCommit();
  };
  issueW(Wqkvg, 0);

  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w6Sw64b(bn0, ((lane >> 3) & 1) << 4);
  unsigned char* OsBase = smem + 2 * 8192;  // 16..24 KB (8 KB)

#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 1;
      w6CpWait<0>();
      __syncthreads();
      if (sIdx + 1 < 72) {
        issueW(Wqkvg + (size_t)(sIdx + 1) * 8192, st ^ 1);
      } else if constexpr (DO_BIAS) {
        // sIdx == 71 (st == 1): load Wbias8 (6 KB) into Wst(0) (all warps finished Wst(0) at sIdx==70!)
        unsigned char* dst = Wst(0);
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
#pragma unroll
        for (int u = tid; u < 384; u += NTH) {
          int blk = u >> 6, rem = u & 63;
          int ln = rem >> 2, lk = (rem & 3) << 4;
          w6CpAsync16(dst + blk * 1024 + w6Sw64b(ln, lk), src + u * 16, true);
        }
        w6CpCommit();
      }
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w6Ldsm4(bf0, Bs + bBase + nj * 1024);
        w6Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w6Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w6Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w6Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w6Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    const int kind = t / 3;
    const int chunk = t - kind * 3;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* VtS = OsBase;
      int lr0 = warp * 16 + g, lr1 = lr0 + 8;
      int p0 = w6VtPerm64(lr0), p1 = w6VtPerm64(lr1);
      bool ok0 = (k0 + lr0 < n), ok1 = (k0 + lr1 < n);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w6AsH2(acc[j][0]));
          unsigned short e0 = w6F2ToE4m3(f0.x * scOut, f0.y * scOut);
          VtS[col * 64 + p0]       = (unsigned char)(e0 & 0xFF);
          VtS[(col + 1) * 64 + p0] = (unsigned char)(e0 >> 8);
        } else { VtS[col * 64 + p0] = 0; VtS[(col + 1) * 64 + p0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w6AsH2(acc[j][1]));
          unsigned short e1 = w6F2ToE4m3(f1.x * scOut, f1.y * scOut);
          VtS[col * 64 + p1]       = (unsigned char)(e1 & 0xFF);
          VtS[(col + 1) * 64 + p1] = (unsigned char)(e1 >> 8);
        } else { VtS[col * 64 + p1] = 0; VtS[(col + 1) * 64 + p1] = 0; }
      }
      __syncthreads();
      const int cBase = chunk * 128;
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
        float2 f0 = __half22float2(w6AsH2(acc[j][0])), f1 = __half22float2(w6AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 128 + col)       = w6F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 128 + col) = w6F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
      // Write Head-Major [rows, 12, n, 32]: 512B (4 full 128B cache lines!) per coalesced warp store!
      const int h0 = chunk * 4;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
      const int pos = k0 + warp * 16 + lr;
      if (pos < n) {
#pragma unroll
        for (int dh = 0; dh < 4; ++dh) {
          *reinterpret_cast<uint4*>(dst + ((rl * 12 + h0 + dh) * (size_t)n + pos) * 32 + d16) =
            *reinterpret_cast<const uint4*>(Os + lr * 128 + dh * 32 + d16);
        }
      }
      __syncwarp();
    }
  }
  if constexpr (DO_BIAS) {
    w6CpWait<0>();
    __syncthreads();
    const unsigned char* Bs = Wst(0);
    float bacc[2][4] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      uint32_t bf0[4], bf1[4];
      w6Ldsm4(bf0, Bs + kc * 1024 + bBase);
      w6Ldsm4(bf1, Bs + kc * 1024 + (bBase ^ 32));
      w6Mma8f(bacc[0], xa[2 * kc],     bf0[0], bf0[1]);
      w6Mma8f(bacc[1], xa[2 * kc],     bf0[2], bf0[3]);
      w6Mma8f(bacc[0], xa[2 * kc + 1], bf1[0], bf1[1]);
      w6Mma8f(bacc[1], xa[2 * kc + 1], bf1[2], bf1[3]);
    }
    const float kLog = W6_LOG2E / XN_SCALE;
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
  }
#endif
}

// 5b) ALL-HEAD-MAJOR Flash8 D=32 (half-bias fallback: clean inline issue, hardware ex2.approx.f16x2, 0 pointer-array spills!)
template <int WARPS, int MT, int RR, int MINB, bool SPEC, int SW>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flash8AllHmK(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
             const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
             F8* __restrict__ out8, int n, int NK, int heads, size_t rows) {
#if W6_SM89
  constexpr int D = 32, BK = 64, BQ = 16 * MT * WARPS, NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr int KSTR = BK * D, VSTR = D * BK, KV = KSTR + VSTR, BSTR = BQ * BK * 2, STAGE = RR * KV + BSTR;
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const size_t perHead = (rows + RR - 1) / RR;
  unsigned bh = blockIdx.y;
  if constexpr (SW == -1) bh = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
  const int h = (int)(bh / (unsigned)perHead);
  const size_t rBase = (size_t)(bh % (unsigned)perHead) * RR;
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const size_t rl = rBase + rw;
  const bool live = rl < rows;

  auto Kst = [&](int s) { return smem + s * STAGE + rw * KV; };
  auto Vst = [&](int s) { return Kst(s) + KSTR; };
  auto Bst = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE + RR * KV); };
  auto kOff = [](int key, int c16) { return key * D + ((c16 ^ ((key >> 2) & 1)) << 4); };
  auto vOff = [](int dim, int k16) { return dim * BK + ((k16 ^ ((dim >> 1) & 3)) << 4); };

  const size_t rlSafe = live ? rl : (size_t)0;
  const size_t hmOff = (rlSafe * heads + h) * (size_t)n * D;
  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + hmOff;
  const uint8_t* kRow  = reinterpret_cast<const uint8_t*>(K8) + hmOff;
  const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + hmOff;
  uint8_t* oBase = reinterpret_cast<uint8_t*>(out8) + hmOff;
  const uint8_t* vtRow = reinterpret_cast<const uint8_t*>(Vt8) + (rlSafe * W + h * D) * (size_t)NK;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto issueTile = [&](int j0, int st) {
    uint8_t* Ks = Kst(st); uint8_t* Vs = Vst(st); half* Bs = Bst(st);
#pragma unroll
    for (int u = tloc; u < BK * 2; u += NTR) {
      int lk = u >> 1, c16 = u & 1, pos = j0 + lk;
      bool ok = live && pos < n;
      w6CpAsync16(Ks + kOff(lk, c16), ok ? (kRow + (size_t)pos * D + (c16 << 4)) : kRow, ok);
    }
#pragma unroll
    for (int u = tloc; u < D * 4; u += NTR) {
      int dim = u >> 2, k16 = u & 3;
      w6CpAsync16(Vs + vOff(dim, k16), live ? (vtRow + (size_t)dim * NK + j0 + (k16 << 4)) : vtRow, live);
    }
#pragma unroll
    for (int u = tid; u < BQ * 8; u += NT) {
      int qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      w6CpAsync16(Bs + w6Sw64h(qi, c), ok ? (biasHead + (size_t)i * biasStride + j0 + c) : biasHead, ok);
    }
    w6CpCommit();
  };

  issueTile(0, 0);
  // Coalesced uint4 load of Q8 into stage-1 SMEM (8 * 1024 = 8 KB <= STAGE!)
  uint8_t* Qs = smem + STAGE + (size_t)(tid >> 5) * (16 * MT) * 32;
#pragma unroll
  for (int it = 0; it < MT; ++it) {
    int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
    int qi = q0 + warp * 16 * MT + r;
    if (live && qi < n) *reinterpret_cast<uint4*>(Qs + r * 32 + c16) = *reinterpret_cast<const uint4*>(qBase + (size_t)qi * D + c16);
    else                *reinterpret_cast<uint4*>(Qs + r * 32 + c16) = make_uint4(0, 0, 0, 0);
  }
  __syncwarp();
  uint32_t qa[MT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r0 = mt * 16 + g, r1 = r0 + 8;
    qa[mt][0] = *reinterpret_cast<const uint32_t*>(Qs + r0 * 32 + 4 * tig);
    qa[mt][1] = *reinterpret_cast<const uint32_t*>(Qs + r1 * 32 + 4 * tig);
    qa[mt][2] = *reinterpret_cast<const uint32_t*>(Qs + r0 * 32 + 16 + 4 * tig);
    qa[mt][3] = *reinterpret_cast<const uint32_t*>(Qs + r1 * 32 + 16 + 4 * tig);
  }
  __syncthreads();

  float o[MT][4][4] = {}, lsum[MT][4] = {};
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;

  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issueTile((tile + 1) * BK, st ^ 1); w6CpWait<1>(); }
    else w6CpWait<0>();
    __syncthreads();
    const uint8_t* Ks = Kst(st); const uint8_t* Vs = Vst(st); half* Bs = Bst(st);
    if (tile == tiles - 1 && (n & 63) != 0) {
      int jBase = tile * BK;
      for (int idx = tid; idx < BQ * BK; idx += NT) {
        int qi = idx >> 6, kj = idx & 63;
        if (jBase + kj >= n) Bs[w6Sw64h(qi, kj)] = __ushort_as_half(0xFC00u);
      }
      __syncthreads();
    }
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int bRow = warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4]; w6Ldsm4(r4, Bs + w6Sw64h(bRow, nt * 8 + bCol));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t kb[4];
      int qm = lane >> 3, key = nt * 8 + (qm >> 1) * 8 + (lane & 7);
      w6Ldsm4(kb, Ks + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { w6Mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]); w6Mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]); }
    }
    __half2 hn[MT][2];
    float t0_[MT], t1_[MT];
    bool over = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = w6AsH2(sh[mt][0][0]), x1 = w6AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, w6AsH2(sh[mt][nt][0])); x1 = __hmax2(x1, w6AsH2(sh[mt][nt][1])); }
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
        pa[mt][0] = w6PackE4m3x4Scores(sh[mt][4 * t][0],     sh[mt][4 * t + 1][0], hn[mt][0]);
        pa[mt][1] = w6PackE4m3x4Scores(sh[mt][4 * t][1],     sh[mt][4 * t + 1][1], hn[mt][1]);
        pa[mt][2] = w6PackE4m3x4Scores(sh[mt][4 * t + 2][0], sh[mt][4 * t + 3][0], hn[mt][0]);
        pa[mt][3] = w6PackE4m3x4Scores(sh[mt][4 * t + 2][1], sh[mt][4 * t + 3][1], hn[mt][1]);
        w6Mma8f(lsum[mt], pa[mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        w6Ldsm4(vb, Vs + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { w6Mma8f(o[mt][et], pa[mt], vb[0], vb[1]); w6Mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]); }
      }
    }
    __syncthreads();
  }
  // SMEM-staged coalesced uint4 G8 load & out8 store (stride 48 is 16B-aligned + bank-conflict-free!)
  uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * MT) * 48;
#pragma unroll
  for (int it = 0; it < MT; ++it) {
    int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
    int qi = q0 + warp * 16 * MT + r;
    if (live && qi < n) *reinterpret_cast<uint4*>(Os + r * 48 + c16) = *reinterpret_cast<const uint4*>(gBase + (size_t)qi * D + c16);
    else                *reinterpret_cast<uint4*>(Os + r * 48 + c16) = make_uint4(0, 0, 0, 0);
  }
  __syncwarp();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r0 = mt * 16 + g, r1 = r0 + 8;
    float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][2];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      int e = et * 8 + tig * 2;
      __nv_fp8x2_e4m3 g0, g1;
      g0.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + r0 * 48 + e);
      g1.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + r1 * 48 + e);
      float2 a = float2(g0), b = float2(g1);
      *reinterpret_cast<unsigned short*>(Os + r0 * 48 + e) = w6F2ToE4m3(o[mt][et][0] * inv0 * w6SigmH(a.x), o[mt][et][1] * inv0 * w6SigmH(a.y));
      *reinterpret_cast<unsigned short*>(Os + r1 * 48 + e) = w6F2ToE4m3(o[mt][et][2] * inv1 * w6SigmH(b.x), o[mt][et][3] * inv1 * w6SigmH(b.y));
    }
  }
  __syncwarp();
#pragma unroll
  for (int it = 0; it < MT; ++it) {
    int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
    int qi = q0 + warp * 16 * MT + r;
    if (live && qi < n) *reinterpret_cast<uint4*>(oBase + (size_t)qi * D + c16) = *reinterpret_cast<const uint4*>(Os + r * 48 + c16);
  }
#endif
}

// ============================================================================
// 5b-W14) Pillar A: Interleaved 8-bit bias8 + NK-padded K8 + 3-Stage Zero-Spill Flash8 D=32!
// - Zero bounds checks on j0/qi inside cp.async (K8 padded to NK, bias8 padded to [NP_Q, NK] with 0xFE for j>=n!)
// - Zero tail-mask instructions inside K-tile loop!
// - Single-pointer constant-offset LDGSTS (3-4 LDGSTS/thread/tile, 0 pointer-array spills!)
// - 2 w6Ldsm4 calls per mt unpack interleaved perm16 bias8 via native cvt.rn.f16x2.e4m3x2 * 0.25h!
// ============================================================================

template <int WARPS, int MT, int RR, int IR, int STAGES, int MINB, bool SPEC, bool G4_MODE = false>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flash8AllHmBias8K(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
                  const F8* __restrict__ G8, const F8* __restrict__ bias8, int NP_Q,
                  F8* __restrict__ out8, int n, int NK, int heads, size_t rows) {
#if W6_SM89
  constexpr int D = 32, BK = 64, BQ = 16 * MT * WARPS, NR = RR * IR;
  constexpr int NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr int KSTR = BK * D, VSTR = D * BK, KV = KSTR + VSTR, BSTR8 = BQ * BK, STAGE = NR * KV + BSTR8;
  static_assert(BQ * 4 <= 2 * NT, "flash8AllHmBias8K Bs8 max 2 loads/thr");
  static_assert(BQ * 4 <= NT || (NT >> 2) % 8 == 0, "Bs8 row step must preserve swizzle");
  static_assert(NTR >= 128 || (128 % NTR) == 0, "flash8AllHmBias8K KV divisibility");
  constexpr int NK_LD = NTR < 128 ? (128 / NTR) : 1;
  constexpr int NB_LD = (BQ * 4 >= NT) ? ((BQ * 4) / NT) : 1;
  constexpr int B_ROW_STEP = NT >> 2;  // rows added per m in Bs8 cp.async (multiple of 8 -> swizzle invariant!)
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const int rowsI = (int)rows;
  int h, rBase;
  if constexpr (STAGES == 4) {
    h = (int)blockIdx.z;
    rBase = (int)blockIdx.y * NR;
  } else {
    const unsigned perHead = (unsigned)((rowsI + NR - 1) / NR);
    h = (int)(blockIdx.y / perHead);
    rBase = (int)((blockIdx.y % perHead) * (unsigned)NR);
  }
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const int rGroupI = rBase + rw * IR;

  auto kOff = [](int key, int c16) { return key * D + ((c16 ^ ((key >> 2) & 1)) << 4); };
  auto vOff = [](int dim, int k16) { return dim * BK + ((k16 ^ ((dim >> 1) & 3)) << 4); };

  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const int tKV = tloc < 128 ? tloc : 0;
  const int lk_t = tKV >> 1, kc16_t = tKV & 1;
  const int vdim_t = tKV >> 2, vk16_t = tKV & 3;
  const int bTidRow = (BQ * 4 < NT) ? (tid < BQ * 4 ? (tid >> 2) : 0) : (tid >> 2);
  const uint32_t smK0 = smBase + (uint32_t)((rw * IR) * KV + kOff(lk_t, kc16_t));
  const uint32_t smV0 = smBase + (uint32_t)((rw * IR) * KV + KSTR + vOff(vdim_t, vk16_t));
  const uint32_t smB0 = smBase + (uint32_t)(NR * KV + w6Sw64b(bTidRow, (tid & 3) << 4));

  const uint8_t* gK[IR];
  const uint8_t* gV[IR];
  int szKV[IR];
#pragma unroll
  for (int ir = 0; ir < IR; ++ir) {
    int rl = rGroupI + ir;
    bool live = rl < rowsI;
    size_t rlSafe = (size_t)(live ? rl : 0);
    szKV[ir] = live ? 16 : 0;
    gK[ir] = reinterpret_cast<const uint8_t*>(K8) + ((rlSafe * heads + h) * (size_t)NK + lk_t) * D + (kc16_t << 4);
    gV[ir] = reinterpret_cast<const uint8_t*>(Vt8) + (rlSafe * W + h * D + vdim_t) * (size_t)NK + (vk16_t << 4);
  }
  const uint8_t* gB = reinterpret_cast<const uint8_t*>(bias8) + ((size_t)h * NP_Q + q0 + bTidRow) * (size_t)NK + ((tid & 3) << 4);
  const uint32_t bStepBytes = (uint32_t)B_ROW_STEP * (uint32_t)NK;
  const int tiles = NK >> 6;
  const int fullTiles = (n + 31) >> 6;
  constexpr bool kW36Attn = (STAGES == 4 && IR == 1);
  const int startTile = (kW36Attn && fullTiles > 0)
    ? (((int)blockIdx.x * 2 < fullTiles) ? ((int)blockIdx.x * 2) : (fullTiles - 1)) : 0;
  const int bfLeft  = startTile;
  const int bfRight = (fullTiles > 0) ? (fullTiles - 1 - startTile) : 0;
  const int bfLim   = 2 * ((bfLeft < bfRight) ? bfLeft : bfRight);
  auto tileOf = [&](int seq) -> int {
    if constexpr (kW36Attn) {
      if (seq >= fullTiles) return seq;
      if (seq == 0) return startTile;
      if (seq <= bfLim) {
        int d = (seq + 1) >> 1;
        return (seq & 1) ? (startTile + d) : (startTile - d);
      }
      return (bfLeft < bfRight) ? seq : (fullTiles - 1 - seq);
    } else {
      return seq;
    }
  };
  auto issueBs16 = [&](uint32_t dst, const void* src) {
    if constexpr (STAGES == 4) w6CpAsync16SKeep(dst, src, 16, w6PolicyEvictLast());
    else                       w6CpAsync16S(dst, src, 16);
  };

  auto issueKvAtNoCommit = [&](int seq, int st) {
    const uint32_t stOff = (uint32_t)(st * STAGE);
    const int t = tileOf(seq);
    if (NTR <= 128 || tloc < 128) {
#pragma unroll
      for (int ir = 0; ir < IR; ++ir) {
        const uint8_t* kp = gK[ir] + (size_t)t * (BK * D);
        const uint8_t* vp = gV[ir] + (size_t)t * BK;
#pragma unroll
        for (int m = 0; m < NK_LD; ++m) {
          w6CpAsync16S(smK0 + stOff + (uint32_t)(ir * KV + m * (NTR * 16)), kp + (size_t)m * (NTR >> 1) * D, szKV[ir]);
          w6CpAsync16S(smV0 + stOff + (uint32_t)(ir * KV + m * (NTR * 16)), vp + (size_t)m * (NTR >> 2) * NK, szKV[ir]);
        }
      }
    }
  };
  auto issueBsAtNoCommit = [&](int seq, int st) {
    const uint32_t stOff = (uint32_t)(st * STAGE);
    const int t = tileOf(seq);
    const uint8_t* bp = gB + (size_t)t * BK;
    if constexpr (BQ * 4 < NT) {
      if (tid < BQ * 4) issueBs16(smB0 + stOff, bp);
    } else if constexpr (BQ * 4 == NT) {
      issueBs16(smB0 + stOff, bp);
    } else if constexpr ((BQ * 4) % NT == 0) {
#pragma unroll
      for (int m = 0; m < NB_LD; ++m) {
        issueBs16(smB0 + stOff + (uint32_t)(m * B_ROW_STEP * 64), bp + (size_t)m * bStepBytes);
      }
    } else {
      issueBs16(smB0 + stOff, bp);
      if (tid < BQ * 4 - NT) {
        issueBs16(smB0 + stOff + (uint32_t)(B_ROW_STEP * 64), bp + (size_t)bStepBytes);
      }
    }
  };
  auto issueStageAtNoCommit = [&](int seq, int st) {
    issueKvAtNoCommit(seq, st);
    issueBsAtNoCommit(seq, st);
  };
  auto issueStageNoCommit = [&](int st) {
    const uint32_t stOff = (uint32_t)(st * STAGE);
    if (NTR <= 128 || tloc < 128) {
#pragma unroll
      for (int ir = 0; ir < IR; ++ir) {
#pragma unroll
        for (int m = 0; m < NK_LD; ++m) {
          w6CpAsync16S(smK0 + stOff + (uint32_t)(ir * KV + m * (NTR * 16)), gK[ir] + (size_t)m * (NTR >> 1) * D, szKV[ir]);
          w6CpAsync16S(smV0 + stOff + (uint32_t)(ir * KV + m * (NTR * 16)), gV[ir] + (size_t)m * (NTR >> 2) * NK, szKV[ir]);
        }
        gK[ir] += BK * D;
        gV[ir] += BK;
      }
    }
    if constexpr (BQ * 4 < NT) {
      if (tid < BQ * 4) issueBs16(smB0 + stOff, gB);
    } else if constexpr (BQ * 4 == NT) {
      issueBs16(smB0 + stOff, gB);
    } else if constexpr ((BQ * 4) % NT == 0) {
#pragma unroll
      for (int m = 0; m < NB_LD; ++m) {
        issueBs16(smB0 + stOff + (uint32_t)(m * B_ROW_STEP * 64), gB + (size_t)m * bStepBytes);
      }
    } else {
      issueBs16(smB0 + stOff, gB);
      if (tid < BQ * 4 - NT) {
        issueBs16(smB0 + stOff + (uint32_t)(B_ROW_STEP * 64), gB + (size_t)bStepBytes);
      }
    }
    gB += BK;
  };
  auto issueNext = [&](int st) {
    issueStageNoCommit(st);
    w6CpCommit();
  };

  constexpr bool kZeroDrain = false;
  constexpr bool kPrologueOverlap = (STAGES == 4 && IR == 1) && ((STAGES - 2) * STAGE >= (WARPS * RR) * (16 * MT) * 32);
  const bool didPrologue01 = kPrologueOverlap && (fullTiles >= 2);
  if (didPrologue01) {
    if constexpr (kZeroDrain) {
      if constexpr (kW36Attn) {
        issueStageAtNoCommit(0, 0); w6CpCommit();
        if (tiles > 1) { issueStageAtNoCommit(1, 1); w6CpCommit(); }
      } else {
        issueNext(0);
        if (tiles > 1) issueNext(1);
      }
    } else {
      if constexpr (kW36Attn) {
        issueStageAtNoCommit(0, 0);
        if (tiles > 1) issueStageAtNoCommit(1, 1);
        w6CpCommit();
      } else {
        issueStageNoCommit(0);
        if (tiles > 1) issueStageNoCommit(1);
        w6CpCommit();
      }
    }
  }

  // Load Q8 into registers using smem[0..] (or smem[2*STAGE..] overlapped with Stages 0 & 1 cp.async!)
  uint32_t qa[IR][MT][4];
  {
    constexpr int Q_STRIDE = 32;
    uint8_t* Qs = smem + (didPrologue01 ? (2 * STAGE) : 0) + (tid >> 5) * (16 * MT) * Q_STRIDE;
#pragma unroll
    for (int ir = 0; ir < IR; ++ir) {
      int rl = rGroupI + ir;
      bool live = rl < rowsI;
      const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + (((size_t)(live ? rl : 0) * heads + h) * (size_t)n) * D;
#pragma unroll
      for (int it = 0; it < MT; ++it) {
        int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
        int qi = q0 + warp * 16 * MT + r;
        if (live && qi < n) *reinterpret_cast<uint4*>(Qs + r * Q_STRIDE + c16) = w6Ldcs16(qBase + (size_t)qi * D + c16);
        else                *reinterpret_cast<uint4*>(Qs + r * Q_STRIDE + c16) = make_uint4(0, 0, 0, 0);
      }
      __syncwarp();
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        int r0 = mt * 16 + g, r1 = r0 + 8;
        qa[ir][mt][0] = *reinterpret_cast<const uint32_t*>(Qs + r0 * Q_STRIDE + 4 * tig);
        qa[ir][mt][1] = *reinterpret_cast<const uint32_t*>(Qs + r1 * Q_STRIDE + 4 * tig);
        qa[ir][mt][2] = *reinterpret_cast<const uint32_t*>(Qs + r0 * Q_STRIDE + 16 + 4 * tig);
        qa[ir][mt][3] = *reinterpret_cast<const uint32_t*>(Qs + r1 * Q_STRIDE + 16 + 4 * tig);
      }
      __syncwarp();
    }
  }
  __syncthreads();


  uint32_t oh[IR][MT][4][2] = {};
  uint32_t lsh[IR][MT][2] = {};
  const float kSpecTol = 0.65f;
  const float bBase135 = (n <= 1024) ? 136.957f : 136.457f;
  __half2 bias135[IR][MT][2];
#pragma unroll
  for (int ir = 0; ir < IR; ++ir)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) bias135[ir][mt][0] = bias135[ir][mt][1] = w6ConstH2(0u);
  __half2 mxH2[IR][MT];
  __half2 mxTol0[IR][MT];
  __half2 mxTol1[IR][MT];
#pragma unroll
  for (int ir = 0; ir < IR; ++ir)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mxH2[ir][mt] = w6ConstH2(0xFBFFFBFFu);  // -65504.h
      mxTol0[ir][mt] = w6ConstH2(0u);
      mxTol1[ir][mt] = w6ConstH2(0u);
    }

  int st = 0;

  const int bSw0 = w6Sw64b(warp * 16 * MT + (lane & 7) + ((lane >> 3) & 1) * 8, (lane >> 4) << 4);
  const int kSw0 = kOff(((lane >> 4) << 3) + (lane & 7), (lane >> 3) & 1);
  const int vSw0 = vOff(((lane >> 4) << 3) + (lane & 7), (lane >> 3) & 1);

  auto runTile = [&](int tile, int stCur, auto hasHiTag) {
    constexpr bool HAS_HI = decltype(hasHiTag)::value;
    const uint8_t* stagePtr = smem + stCur * STAGE;
    const uint8_t* Bs8 = stagePtr + NR * KV;
#pragma unroll
    for (int ir = 0; ir < IR; ++ir) {
      const uint8_t* Ks = stagePtr + (rw * IR + ir) * KV;
      const uint8_t* Vs = Ks + KSTR;
      {
        uint32_t sh[MT][HAS_HI ? 8 : 4][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t bTmp[4];
          w6Ldsm4(bTmp, Bs8 + bSw0 + mt * 1024);
          w6UnpackBias8Pair(bTmp[0], sh[mt][0][0], sh[mt][1][0]);
          w6UnpackBias8Pair(bTmp[1], sh[mt][0][1], sh[mt][1][1]);
          w6UnpackBias8Pair(bTmp[2], sh[mt][2][0], sh[mt][3][0]);
          w6UnpackBias8Pair(bTmp[3], sh[mt][2][1], sh[mt][3][1]);
          if constexpr (HAS_HI) {
            w6Ldsm4(bTmp, Bs8 + (bSw0 ^ 32) + mt * 1024);
            w6UnpackBias8Pair(bTmp[0], sh[mt][4][0], sh[mt][5][0]);
            w6UnpackBias8Pair(bTmp[1], sh[mt][4][1], sh[mt][5][1]);
            w6UnpackBias8Pair(bTmp[2], sh[mt][6][0], sh[mt][7][0]);
            w6UnpackBias8Pair(bTmp[3], sh[mt][6][1], sh[mt][7][1]);
          }
        }
#pragma unroll
        for (int nt = 0; nt < (HAS_HI ? 8 : 4); nt += 2) {
          uint32_t kb[4];
          w6Ldsm4(kb, Ks + kSw0 + nt * 256);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            w6Mma8h(sh[mt][nt],     qa[ir][mt], kb[0], kb[1]);
            w6Mma8h(sh[mt][nt + 1], qa[ir][mt], kb[2], kb[3]);
          }
        }
        __half2 x0_[MT], x1_[MT];
        __half2 x0Lo_[MT], x1Lo_[MT], x0Hi_[MT], x1Hi_[MT];
        uint32_t overMask = 0u;
        uint32_t nzMask = 0u;
        const __half2 hMin = w6ConstH2((STAGES == 4) ? 0x58035803u : 0x58005800u);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          __half2 x0, x1;
          if constexpr (kW36Attn) {
            __half2 x0Lo = w6AsH2(sh[mt][0][0]), x1Lo = w6AsH2(sh[mt][0][1]);
#pragma unroll
            for (int nt = 1; nt < 4; ++nt) {
              x0Lo = __hmax2(x0Lo, w6AsH2(sh[mt][nt][0]));
              x1Lo = __hmax2(x1Lo, w6AsH2(sh[mt][nt][1]));
            }
            x0Lo_[mt] = x0Lo; x1Lo_[mt] = x1Lo;
            if constexpr (HAS_HI) {
              __half2 x0Hi = w6AsH2(sh[mt][4][0]), x1Hi = w6AsH2(sh[mt][4][1]);
#pragma unroll
              for (int nt = 5; nt < 8; ++nt) {
                x0Hi = __hmax2(x0Hi, w6AsH2(sh[mt][nt][0]));
                x1Hi = __hmax2(x1Hi, w6AsH2(sh[mt][nt][1]));
              }
              x0Hi_[mt] = x0Hi; x1Hi_[mt] = x1Hi;
              x0 = __hmax2(x0Lo, x0Hi);
              x1 = __hmax2(x1Lo, x1Hi);
            } else {
              x0 = x0Lo; x1 = x1Lo;
            }
          } else {
            x0 = w6AsH2(sh[mt][0][0]); x1 = w6AsH2(sh[mt][0][1]);
#pragma unroll
            for (int nt = 1; nt < (HAS_HI ? 8 : 4); ++nt) {
              x0 = __hmax2(x0, w6AsH2(sh[mt][nt][0]));
              x1 = __hmax2(x1, w6AsH2(sh[mt][nt][1]));
            }
          }
          x0_[mt] = x0; x1_[mt] = x1;
          if constexpr (SPEC) {
            if (tile > 0 && ((w6AsU32(__hgt2(x0, mxTol0[ir][mt])) | w6AsU32(__hgt2(x1, mxTol1[ir][mt]))) != 0u))
              overMask |= (1u << mt);
          }
        }
        if (!SPEC || tile == 0) overMask = (1u << MT) - 1u;
        else asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(overMask) : "r"(overMask));
        if (overMask) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (overMask & (1u << mt)) {
              __half2 lo2 = w6AsH2(__byte_perm(w6AsU32(x0_[mt]), w6AsU32(x1_[mt]), 0x5410u));
              __half2 hi2 = w6AsH2(__byte_perm(w6AsU32(x0_[mt]), w6AsU32(x1_[mt]), 0x7632u));
              __half2 r = __hmax2(lo2, hi2);
              r = __hmax2(r, w6AsH2(__shfl_xor_sync(~0u, w6AsU32(r), 1)));
              r = __hmax2(r, w6AsH2(__shfl_xor_sync(~0u, w6AsU32(r), 2)));
              float2 rf = __half22float2(r);
              float2 mp = __half22float2(mxH2[ir][mt]);
              float n0 = __half2float(__float2half((tile == 0) ? rf.x : fmaxf(mp.x, rf.x)));
              float n1 = __half2float(__float2half((tile == 0) ? rf.y : fmaxf(mp.y, rf.y)));
              if (tile > 0) {
                float c0, c1;
                if constexpr (STAGES == 4) {
                  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(c0) : "f"(mp.x - n0));
                  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(c1) : "f"(mp.y - n1));
                } else {
                  c0 = exp2f(mp.x - n0); c1 = exp2f(mp.y - n1);
                }
                __half2 hc0 = __float2half2_rn(c0), hc1 = __float2half2_rn(c1);
#pragma unroll
                for (int et = 0; et < 4; ++et) {
                  oh[ir][mt][et][0] = w6AsU32(__hmul2(w6AsH2(oh[ir][mt][et][0]), hc0));
                  oh[ir][mt][et][1] = w6AsU32(__hmul2(w6AsH2(oh[ir][mt][et][1]), hc1));
                }
                lsh[ir][mt][0] = w6AsU32(__hmul2(w6AsH2(lsh[ir][mt][0]), hc0));
                lsh[ir][mt][1] = w6AsU32(__hmul2(w6AsH2(lsh[ir][mt][1]), hc1));
              }
              mxH2[ir][mt] = __floats2half2_rn(n0, n1);
              mxTol0[ir][mt] = __float2half2_rn(n0 + kSpecTol);
              mxTol1[ir][mt] = __float2half2_rn(n1 + kSpecTol);
              bias135[ir][mt][0] = __float2half2_rn(bBase135 - fmaxf(n0, -8192.f));
              bias135[ir][mt][1] = __float2half2_rn(bBase135 - fmaxf(n1, -8192.f));
            }
          }
        }
        if constexpr (kW36Attn) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if ((w6AsU32(__hgt2(__hadd2(x0Lo_[mt], bias135[ir][mt][0]), hMin)) |
                 w6AsU32(__hgt2(__hadd2(x1Lo_[mt], bias135[ir][mt][1]), hMin))) != 0u) nzMask |= (1u << mt);
            if constexpr (HAS_HI) {
              if ((w6AsU32(__hgt2(__hadd2(x0Hi_[mt], bias135[ir][mt][0]), hMin)) |
                   w6AsU32(__hgt2(__hadd2(x1Hi_[mt], bias135[ir][mt][1]), hMin))) != 0u) nzMask |= (4u << mt);
            }
          }
          asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(nzMask) : "r"(nzMask));
        }
        uint32_t pa0[MT][4], vb0[4], vb1[4];
        if (!kW36Attn || (nzMask & 3u) != 0u) {
          w6Ldsm4(vb0, Vs + vSw0);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (!kW36Attn || (nzMask & (1u << mt))) {
              pa0[mt][0] = w6PackE4m3x4ScoresBias135(sh[mt][0][0], sh[mt][1][0], bias135[ir][mt][0]);
              pa0[mt][1] = w6PackE4m3x4ScoresBias135(sh[mt][0][1], sh[mt][1][1], bias135[ir][mt][1]);
              pa0[mt][2] = w6PackE4m3x4ScoresBias135(sh[mt][2][0], sh[mt][3][0], bias135[ir][mt][0]);
              pa0[mt][3] = w6PackE4m3x4ScoresBias135(sh[mt][2][1], sh[mt][3][1], bias135[ir][mt][1]);
            }
          }
          w6Ldsm4(vb1, Vs + vSw0 + 1024);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (!kW36Attn || (nzMask & (1u << mt))) {
              w6Mma8h(lsh[ir][mt],   pa0[mt], 0x30303030u, 0x30303030u);
              w6Mma8h(oh[ir][mt][0], pa0[mt], vb0[0], vb0[1]);
              w6Mma8h(oh[ir][mt][1], pa0[mt], vb0[2], vb0[3]);
              w6Mma8h(oh[ir][mt][2], pa0[mt], vb1[0], vb1[1]);
              w6Mma8h(oh[ir][mt][3], pa0[mt], vb1[2], vb1[3]);
            }
          }
        }
        if constexpr (HAS_HI) {
          if (!kW36Attn || (nzMask & 12u) != 0u) {
            w6Ldsm4(vb0, Vs + (vSw0 ^ 32));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (!kW36Attn || (nzMask & (4u << mt))) {
                pa0[mt][0] = w6PackE4m3x4ScoresBias135(sh[mt][4][0], sh[mt][5][0], bias135[ir][mt][0]);
                pa0[mt][1] = w6PackE4m3x4ScoresBias135(sh[mt][4][1], sh[mt][5][1], bias135[ir][mt][1]);
                pa0[mt][2] = w6PackE4m3x4ScoresBias135(sh[mt][6][0], sh[mt][7][0], bias135[ir][mt][0]);
                pa0[mt][3] = w6PackE4m3x4ScoresBias135(sh[mt][6][1], sh[mt][7][1], bias135[ir][mt][1]);
              }
            }
            w6Ldsm4(vb1, Vs + (vSw0 ^ 32) + 1024);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (!kW36Attn || (nzMask & (4u << mt))) {
                w6Mma8h(lsh[ir][mt],   pa0[mt], 0x30303030u, 0x30303030u);
                w6Mma8h(oh[ir][mt][0], pa0[mt], vb0[0], vb0[1]);
                w6Mma8h(oh[ir][mt][1], pa0[mt], vb0[2], vb0[3]);
                w6Mma8h(oh[ir][mt][2], pa0[mt], vb1[0], vb1[1]);
                w6Mma8h(oh[ir][mt][3], pa0[mt], vb1[2], vb1[3]);
              }
            }
          }
        }
      }
    }
  };

  if constexpr (STAGES == 4 && IR == 1) {
    if (fullTiles >= 2) {
      int tile = 0;
      {
        uint32_t sh[MT][8][2];
        auto unpackBiasFull = [&](int stIdx) {
          const uint8_t* Bs8 = smem + stIdx * STAGE + NR * KV;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            uint32_t bTmp[4];
            w6Ldsm4(bTmp, Bs8 + bSw0 + mt * 1024);
            w6UnpackBias8Pair(bTmp[0], sh[mt][0][0], sh[mt][1][0]);
            w6UnpackBias8Pair(bTmp[1], sh[mt][0][1], sh[mt][1][1]);
            w6UnpackBias8Pair(bTmp[2], sh[mt][2][0], sh[mt][3][0]);
            w6UnpackBias8Pair(bTmp[3], sh[mt][2][1], sh[mt][3][1]);
            w6Ldsm4(bTmp, Bs8 + (bSw0 ^ 32) + mt * 1024);
            w6UnpackBias8Pair(bTmp[0], sh[mt][4][0], sh[mt][5][0]);
            w6UnpackBias8Pair(bTmp[1], sh[mt][4][1], sh[mt][5][1]);
            w6UnpackBias8Pair(bTmp[2], sh[mt][6][0], sh[mt][7][0]);
            w6UnpackBias8Pair(bTmp[3], sh[mt][6][1], sh[mt][7][1]);
          }
        };
        auto runQkMaxPa0 = [&](int tCur, const uint8_t* Ks, const uint8_t* Vs, uint32_t (&pa0)[MT][4], uint32_t (&vb0)[4], uint32_t (&vb1)[4], uint32_t& nzMaskOut) {
          __half2 x0_[MT], x1_[MT];
          __half2 x0Lo_[MT], x1Lo_[MT], x0Hi_[MT], x1Hi_[MT];
          uint32_t nzMask = 0u;
          const __half2 hMin = w6ConstH2((STAGES == 4) ? 0x58035803u : 0x58005800u);
          if constexpr (kW36Attn) {
#pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
              uint32_t kb[4];
              w6Ldsm4(kb, Ks + kSw0 + nt * 256);
#pragma unroll
              for (int mt = 0; mt < MT; ++mt) {
                w6Mma8h(sh[mt][nt],     qa[0][mt], kb[0], kb[1]);
                w6Mma8h(sh[mt][nt + 1], qa[0][mt], kb[2], kb[3]);
              }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              __half2 x0Lo = w6AsH2(sh[mt][0][0]), x1Lo = w6AsH2(sh[mt][0][1]);
#pragma unroll
              for (int nt = 1; nt < 4; ++nt) {
                x0Lo = __hmax2(x0Lo, w6AsH2(sh[mt][nt][0]));
                x1Lo = __hmax2(x1Lo, w6AsH2(sh[mt][nt][1]));
              }
              x0Lo_[mt] = x0Lo; x1Lo_[mt] = x1Lo;
            }
          } else {
#pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
              uint32_t kb[4];
              w6Ldsm4(kb, Ks + kSw0 + nt * 256);
#pragma unroll
              for (int mt = 0; mt < MT; ++mt) {
                w6Mma8h(sh[mt][nt],     qa[0][mt], kb[0], kb[1]);
                w6Mma8h(sh[mt][nt + 1], qa[0][mt], kb[2], kb[3]);
              }
            }
          }
          uint32_t overMask = 0u;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            __half2 x0, x1;
            if constexpr (kW36Attn) {
              __half2 x0Hi = w6AsH2(sh[mt][4][0]), x1Hi = w6AsH2(sh[mt][4][1]);
#pragma unroll
              for (int nt = 5; nt < 8; ++nt) {
                x0Hi = __hmax2(x0Hi, w6AsH2(sh[mt][nt][0]));
                x1Hi = __hmax2(x1Hi, w6AsH2(sh[mt][nt][1]));
              }
              x0Hi_[mt] = x0Hi; x1Hi_[mt] = x1Hi;
              x0 = __hmax2(x0Lo_[mt], x0Hi);
              x1 = __hmax2(x1Lo_[mt], x1Hi);
            } else {
              x0 = w6AsH2(sh[mt][0][0]); x1 = w6AsH2(sh[mt][0][1]);
#pragma unroll
              for (int nt = 1; nt < 8; ++nt) {
                x0 = __hmax2(x0, w6AsH2(sh[mt][nt][0]));
                x1 = __hmax2(x1, w6AsH2(sh[mt][nt][1]));
              }
            }
            x0_[mt] = x0; x1_[mt] = x1;
            if constexpr (SPEC) {
              if (tCur > 0 && ((w6AsU32(__hgt2(x0, mxTol0[0][mt])) | w6AsU32(__hgt2(x1, mxTol1[0][mt]))) != 0u))
                overMask |= (1u << mt);
            }
          }
          if (!SPEC || tCur == 0) {
            overMask = (1u << MT) - 1u;
          } else {
            asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(overMask) : "r"(overMask));
          }
          if (overMask) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (overMask & (1u << mt)) {
                __half2 lo2 = w6AsH2(__byte_perm(w6AsU32(x0_[mt]), w6AsU32(x1_[mt]), 0x5410u));
                __half2 hi2 = w6AsH2(__byte_perm(w6AsU32(x0_[mt]), w6AsU32(x1_[mt]), 0x7632u));
                __half2 r = __hmax2(lo2, hi2);
                r = __hmax2(r, w6AsH2(__shfl_xor_sync(~0u, w6AsU32(r), 1)));
                r = __hmax2(r, w6AsH2(__shfl_xor_sync(~0u, w6AsU32(r), 2)));
                float2 rf = __half22float2(r);
                float2 mp = __half22float2(mxH2[0][mt]);
                float n0 = __half2float(__float2half((tCur == 0) ? rf.x : fmaxf(mp.x, rf.x)));
                float n1 = __half2float(__float2half((tCur == 0) ? rf.y : fmaxf(mp.y, rf.y)));
                if (tCur > 0) {
                  float c0, c1;
                  if constexpr (STAGES == 4) {
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(c0) : "f"(mp.x - n0));
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(c1) : "f"(mp.y - n1));
                  } else {
                    c0 = exp2f(mp.x - n0); c1 = exp2f(mp.y - n1);
                  }
                  __half2 hc0 = __float2half2_rn(c0), hc1 = __float2half2_rn(c1);
#pragma unroll
                  for (int et = 0; et < 4; ++et) {
                    oh[0][mt][et][0] = w6AsU32(__hmul2(w6AsH2(oh[0][mt][et][0]), hc0));
                    oh[0][mt][et][1] = w6AsU32(__hmul2(w6AsH2(oh[0][mt][et][1]), hc1));
                  }
                  lsh[0][mt][0] = w6AsU32(__hmul2(w6AsH2(lsh[0][mt][0]), hc0));
                  lsh[0][mt][1] = w6AsU32(__hmul2(w6AsH2(lsh[0][mt][1]), hc1));
                }
                mxH2[0][mt] = __floats2half2_rn(n0, n1);
                mxTol0[0][mt] = __float2half2_rn(n0 + kSpecTol);
                mxTol1[0][mt] = __float2half2_rn(n1 + kSpecTol);
                bias135[0][mt][0] = __float2half2_rn(bBase135 - fmaxf(n0, -8192.f));
                bias135[0][mt][1] = __float2half2_rn(bBase135 - fmaxf(n1, -8192.f));
              }
            }
          }
          if constexpr (kW36Attn) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if ((w6AsU32(__hgt2(__hadd2(x0Lo_[mt], bias135[0][mt][0]), hMin)) |
                   w6AsU32(__hgt2(__hadd2(x1Lo_[mt], bias135[0][mt][1]), hMin))) != 0u) nzMask |= (1u << mt);
              if ((w6AsU32(__hgt2(__hadd2(x0Hi_[mt], bias135[0][mt][0]), hMin)) |
                   w6AsU32(__hgt2(__hadd2(x1Hi_[mt], bias135[0][mt][1]), hMin))) != 0u) nzMask |= (4u << mt);
            }
            asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(nzMask) : "r"(nzMask));
          }
          if (!kW36Attn || (nzMask & 3u) != 0u) {
            w6Ldsm4(vb0, Vs + vSw0);
            w6Ldsm4(vb1, Vs + vSw0 + 1024);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (!kW36Attn || (nzMask & (1u << mt))) {
                pa0[mt][0] = w6PackE4m3x4ScoresBias135(sh[mt][0][0], sh[mt][1][0], bias135[0][mt][0]);
                pa0[mt][1] = w6PackE4m3x4ScoresBias135(sh[mt][0][1], sh[mt][1][1], bias135[0][mt][1]);
                pa0[mt][2] = w6PackE4m3x4ScoresBias135(sh[mt][2][0], sh[mt][3][0], bias135[0][mt][0]);
                pa0[mt][3] = w6PackE4m3x4ScoresBias135(sh[mt][2][1], sh[mt][3][1], bias135[0][mt][1]);
              }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (!kW36Attn || (nzMask & (1u << mt))) {
                w6Mma8h(lsh[0][mt],   pa0[mt], 0x30303030u, 0x30303030u);
                w6Mma8h(oh[0][mt][0], pa0[mt], vb0[0], vb0[1]);
                w6Mma8h(oh[0][mt][1], pa0[mt], vb0[2], vb0[3]);
                w6Mma8h(oh[0][mt][2], pa0[mt], vb1[0], vb1[1]);
                w6Mma8h(oh[0][mt][3], pa0[mt], vb1[2], vb1[3]);
              }
            }
          }
          if (!kW36Attn || (nzMask & 12u) != 0u) {
            w6Ldsm4(vb0, Vs + (vSw0 ^ 32));
            w6Ldsm4(vb1, Vs + (vSw0 ^ 32) + 1024);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (!kW36Attn || (nzMask & (4u << mt))) {
                pa0[mt][0] = w6PackE4m3x4ScoresBias135(sh[mt][4][0], sh[mt][5][0], bias135[0][mt][0]);
                pa0[mt][1] = w6PackE4m3x4ScoresBias135(sh[mt][4][1], sh[mt][5][1], bias135[0][mt][1]);
                pa0[mt][2] = w6PackE4m3x4ScoresBias135(sh[mt][6][0], sh[mt][7][0], bias135[0][mt][0]);
                pa0[mt][3] = w6PackE4m3x4ScoresBias135(sh[mt][6][1], sh[mt][7][1], bias135[0][mt][1]);
              }
            }
          }
          nzMaskOut = nzMask;
        };

        // Wave 27 Pillar 27.3 Mode 1 + Wave 29 Pillar 29.4: 2-group rolling pair-commit + Q8/Stage0-1 overlap & interleaved Bs8 unpack!
        if (!didPrologue01) {
          if constexpr (kW36Attn) {
            issueStageAtNoCommit(0, 0);
            if (tiles > 1) issueStageAtNoCommit(1, 1);
          } else {
            issueStageNoCommit(0);
            if (tiles > 1) issueStageNoCommit(1);
          }
          w6CpCommit();
        }
        if (tiles > 2) {
          if constexpr (kW36Attn) {
            issueStageAtNoCommit(2, 2);
            if (tiles > 3) issueStageAtNoCommit(3, 3);
          } else {
            issueStageNoCommit(2);
            if (tiles > 3) issueStageNoCommit(3);
          }
          w6CpCommit();
          w6CpWait<1>();
        } else {
          w6CpWait<0>();
        }
        __syncthreads();
        auto pv1AndUnpackBias = [&](int nextSt, bool doUnpack, const uint32_t (&pa0)[MT][4], const uint32_t (&vb0)[4], const uint32_t (&vb1)[4], uint32_t nzMask) {
          const uint8_t* BsN = smem + nextSt * STAGE + NR * KV;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (!kW36Attn || (nzMask & (4u << mt))) {
              w6Mma8h(lsh[0][mt],   pa0[mt], 0x30303030u, 0x30303030u);
              w6Mma8h(oh[0][mt][0], pa0[mt], vb0[0], vb0[1]);
              w6Mma8h(oh[0][mt][1], pa0[mt], vb0[2], vb0[3]);
              w6Mma8h(oh[0][mt][2], pa0[mt], vb1[0], vb1[1]);
              w6Mma8h(oh[0][mt][3], pa0[mt], vb1[2], vb1[3]);
            }
            if (doUnpack) {
              uint32_t bTmp[4];
              w6Ldsm4(bTmp, BsN + bSw0 + mt * 1024);
              w6UnpackBias8Pair(bTmp[0], sh[mt][0][0], sh[mt][1][0]);
              w6UnpackBias8Pair(bTmp[1], sh[mt][0][1], sh[mt][1][1]);
              w6UnpackBias8Pair(bTmp[2], sh[mt][2][0], sh[mt][3][0]);
              w6UnpackBias8Pair(bTmp[3], sh[mt][2][1], sh[mt][3][1]);
              w6Ldsm4(bTmp, BsN + (bSw0 ^ 32) + mt * 1024);
              w6UnpackBias8Pair(bTmp[0], sh[mt][4][0], sh[mt][5][0]);
              w6UnpackBias8Pair(bTmp[1], sh[mt][4][1], sh[mt][5][1]);
              w6UnpackBias8Pair(bTmp[2], sh[mt][6][0], sh[mt][7][0]);
              w6UnpackBias8Pair(bTmp[3], sh[mt][6][1], sh[mt][7][1]);
            }
          }
        };
        unpackBiasFull(0);
#pragma unroll 1
        for (; tile + 1 < fullTiles; tile += 2) {
          const int st0 = tile & 3, st1 = (tile + 1) & 3;
          uint32_t pa0[MT][4], vb0[4], vb1[4], nzMask = 0xFu;
          // Even tile: sh already holds Bs8(st0)!
          {
            const uint8_t* Ks0 = smem + st0 * STAGE + rw * KV;
            runQkMaxPa0(tile, Ks0, Ks0 + KSTR, pa0, vb0, vb1, nzMask);
            pv1AndUnpackBias(st1, true, pa0, vb0, vb1, nzMask);
          }
          // Odd tile + 1: sh already holds Bs8(st1)!
          {
            const uint8_t* Ks1 = smem + st1 * STAGE + rw * KV;
            runQkMaxPa0(tile + 1, Ks1, Ks1 + KSTR, pa0, vb0, vb1, nzMask);
            // All SMEM reads of st0 & st1 are done -> wait, sync, and refill st0/st1 BEFORE PV(pa1)!
            w6CpWait<0>();
            __syncthreads();
            if (tile + 4 < tiles) {
              if constexpr (kW36Attn) {
                issueStageAtNoCommit(tile + 4, st0);
                if (tile + 5 < tiles) issueStageAtNoCommit(tile + 5, st1);
              } else {
                issueStageNoCommit(st0);
                if (tile + 5 < tiles) issueStageNoCommit(st1);
              }
              w6CpCommit();
            }
            pv1AndUnpackBias((tile + 2) & 3, tile + 3 < fullTiles, pa0, vb0, vb1, nzMask);
          }
        }
      }
      if (tile < fullTiles) {
        runTile(tile, tile & 3, std::true_type{});
        ++tile;
      }
      if (fullTiles < tiles) {
        w6CpWait<0>();
        __syncthreads();
        runTile(fullTiles, fullTiles & 3, std::false_type{});
      }
    } else {
      issueNext(0);
      if (tiles > 1) issueNext(1);
      if constexpr (STAGES == 4) {
        if (tiles > 2) issueNext(2);
      }
      for (int tile = 0; tile < fullTiles; ++tile) {
        int stCur = (STAGES == 4) ? (tile & 3) : st;
        if constexpr (STAGES == 4) {
          if (tile + 2 < tiles)      w6CpWait<2>();
          else if (tile + 1 < tiles) w6CpWait<1>();
          else                       w6CpWait<0>();
          __syncthreads();
          if (tile + 3 < tiles) issueNext((tile + 3) & 3);
        } else {
          int stNext = (st == 0 ? 2 : st - 1);
          if (tile + 1 < tiles) w6CpWait<1>();
          else                  w6CpWait<0>();
          __syncthreads();
          if (tile + 2 < tiles) issueNext(stNext);
        }
        runTile(tile, stCur, std::true_type{});
        if constexpr (STAGES == 3) { if (++st == STAGES) st = 0; }
      }
      if (fullTiles < tiles) {
        int stCur = (STAGES == 4) ? (fullTiles & 3) : st;
        w6CpWait<0>();
        __syncthreads();
        runTile(fullTiles, stCur, std::false_type{});
      }
    }
  } else {
    issueNext(0);
    if constexpr (STAGES >= 3) {
      if (tiles > 1) issueNext(1);
    }
    for (int tile = 0; tile < fullTiles; ++tile) {
      int stCur = st;
      if constexpr (STAGES == 3) {
        int stNext = (st == 0 ? 2 : st - 1);
        if (tile + 1 < tiles) w6CpWait<1>();
        else                  w6CpWait<0>();
        __syncthreads();
        if (tile + 2 < tiles) issueNext(stNext);
      } else {
        w6CpWait<0>();
        __syncthreads();
        if (tile + 1 < tiles) issueNext(st ^ 1);
      }
      runTile(tile, stCur, std::true_type{});
      if constexpr (STAGES == 2) st ^= 1;
      else if constexpr (STAGES == 3) { if (++st == STAGES) st = 0; }
    }
    if (fullTiles < tiles) {
      w6CpWait<0>();
      __syncthreads();
      runTile(fullTiles, st, std::false_type{});
    }
  }
  __syncthreads();

  // Epilogue: recompute q0/h/rGroup from blockIdx to keep loop register pressure minimal!
  {
    const int q0E = (int)blockIdx.x * BQ;
    int hE, rGroupE;
    if constexpr (STAGES == 4) {
      hE = (int)blockIdx.z;
      rGroupE = (int)blockIdx.y * NR + rw * IR;
    } else {
      const unsigned perHeadE = (unsigned)(((int)rows + NR - 1) / NR);
      hE = (int)(blockIdx.y / perHeadE);
      rGroupE = (int)((blockIdx.y % perHeadE) * (unsigned)NR) + rw * IR;
    }
    uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * MT) * 48;
#pragma unroll
    for (int ir = 0; ir < IR; ++ir) {
      int rl = rGroupE + ir;
      bool live = rl < (int)rows;
      size_t hmOff = ((size_t)(live ? rl : 0) * heads + hE) * (size_t)n * D;
      const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + (G4_MODE ? (hmOff >> 1) : hmOff);
      uint8_t* oBase = reinterpret_cast<uint8_t*>(out8) + hmOff;
      if constexpr (G4_MODE) {
#pragma unroll
        for (int r = lane; r < 16 * MT; r += 32) {
          int qi = q0E + warp * 16 * MT + r;
          uint4 gv = make_uint4(0, 0, 0, 0);
          if (live && qi < n) {
            if (n > 320) gv = w6Ldcs16(gBase + (size_t)qi * 16);
            else         gv = *reinterpret_cast<const uint4*>(gBase + (size_t)qi * 16);
          }
          *reinterpret_cast<uint4*>(Os + r * 48 + 32) = gv;
        }
      } else {
#pragma unroll
        for (int it = 0; it < MT; ++it) {
          int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
          int qi = q0E + warp * 16 * MT + r;
          if (live && qi < n) {
            if (n > 320) *reinterpret_cast<uint4*>(Os + r * 48 + c16) = w6Ldcs16(gBase + (size_t)qi * D + c16);
            else         *reinterpret_cast<uint4*>(Os + r * 48 + c16) = *reinterpret_cast<const uint4*>(gBase + (size_t)qi * D + c16);
          } else *reinterpret_cast<uint4*>(Os + r * 48 + c16) = make_uint4(0, 0, 0, 0);
        }
      }
      __syncwarp();
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        int r0 = mt * 16 + g, r1 = r0 + 8;
        const float inv0 = 0.5f / fmaxf(__low2float(w6AsH2(lsh[ir][mt][0])), 1e-6f);
        const float inv1 = 0.5f / fmaxf(__low2float(w6AsH2(lsh[ir][mt][1])), 1e-6f);
        if constexpr (G4_MODE) {
          const float inv0g = inv0 * (1.f / 15.f), inv1g = inv1 * (1.f / 15.f);
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            int e = et * 8 + tig * 2;
            unsigned char b0 = Os[r0 * 48 + 32 + (e >> 1)];
            unsigned char b1 = Os[r1 * 48 + 32 + (e >> 1)];
            float ga0 = (float)(b0 & 0xFu), ga1 = (float)(b0 >> 4);
            float gb0 = (float)(b1 & 0xFu), gb1 = (float)(b1 >> 4);
            float2 o0 = __half22float2(w6AsH2(oh[ir][mt][et][0]));
            float2 o1 = __half22float2(w6AsH2(oh[ir][mt][et][1]));
            *reinterpret_cast<unsigned short*>(Os + r0 * 48 + e) = w6F2ToE4m3(o0.x * inv0g * ga0, o0.y * inv0g * ga1);
            *reinterpret_cast<unsigned short*>(Os + r1 * 48 + e) = w6F2ToE4m3(o1.x * inv1g * gb0, o1.y * inv1g * gb1);
          }
        } else {
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            int e = et * 8 + tig * 2;
            __nv_fp8x2_e4m3 g0, g1;
            g0.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + r0 * 48 + e);
            g1.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + r1 * 48 + e);
            float2 a = float2(g0), b = float2(g1);
            float2 o0 = __half22float2(w6AsH2(oh[ir][mt][et][0]));
            float2 o1 = __half22float2(w6AsH2(oh[ir][mt][et][1]));
            *reinterpret_cast<unsigned short*>(Os + r0 * 48 + e) = w6F2ToE4m3(o0.x * inv0 * w6SigmH(a.x), o0.y * inv0 * w6SigmH(a.y));
            *reinterpret_cast<unsigned short*>(Os + r1 * 48 + e) = w6F2ToE4m3(o1.x * inv1 * w6SigmH(b.x), o1.y * inv1 * w6SigmH(b.y));
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < MT; ++it) {
        int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
        int qi = q0E + warp * 16 * MT + r;
        if (live && qi < n) {
          if (n > 320) w6Stcs16(oBase + (size_t)qi * D + c16, *reinterpret_cast<const uint4*>(Os + r * 48 + c16));
          else         *reinterpret_cast<uint4*>(oBase + (size_t)qi * D + c16) = *reinterpret_cast<const uint4*>(Os + r * 48 + c16);
        }
      }
      __syncwarp();
    }
  }
#endif
}

// 5c) Single-read all-384-cols GridOut 8-bit directly from Head-Major X8 [rows, 12, n, 32] -> pair!
// Wave 13A: WM=4, WN=2, R=64, 256 thr x 2 CTAs/SM = 16 warps/SM (49152 B SMEM, 3-stage Ws, r-major grid when TR_OUT!)
template <class PT, bool TR_OUT>
__global__ void __launch_bounds__(256, 2)
gridOutAll384_8HmK(const F8* __restrict__ X8, const F8* __restrict__ Wp, float* __restrict__ pair,
                   int n, size_t r0, float alpha) {
#if W6_SM89
  constexpr int C = 384, R = 64, NTH = 256;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int k0 = TR_OUT ? ((int)blockIdx.y * R) : ((int)blockIdx.x * R);
  const size_t rl = TR_OUT ? (size_t)blockIdx.x : (size_t)blockIdx.y;
  const size_t r = r0 + rl;

  // Load 12 heads x 64 pos x 32 B = 24576 B (6 cp.async per thread, 100% coalesced 128B lines!)
  unsigned char* Xs = smem;
#pragma unroll
  for (int it = 0; it < 6; ++it) {
    int u = tid + it * NTH;
    int h = u >> 7, rem = u & 127;
    int rLd = rem >> 1, d16 = (rem & 1) << 4;
    bool okLd = (k0 + rLd) < n;
    int kc = h >> 1, ck = ((h & 1) << 5) | d16;
    const F8* src = X8 + ((rl * 12 + h) * (size_t)n + (okLd ? (k0 + rLd) : 0)) * 32 + d16;
    w6CpAsync16(Xs + (rLd >> 4) * (16 * C) + kc * 1024 + w6Sw64b(rLd & 15, ck), src, okLd);
  }
  w6CpCommit();

  unsigned char* WsBase = Xs + R * C;  // 24576..49152 B (3 stages x 8192 B)
  auto Wst = [&](int s) { return WsBase + s * 8192; };
  auto issueW = [&](int idx, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp) + (size_t)idx * 8192;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w6CpAsync16(dst + w6Sw64b(ln, lk), src + u * 16, true);
    }
    w6CpCommit();
  };
  issueW(0, 0);
  issueW(1, 1);
  w6CpWait<2>();
  __syncthreads();

  const int aLoc = w6Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w6Sw64b(bn0, ((lane >> 3) & 1) << 4);
  const unsigned char* myXs = Xs + wm * (16 * C);
  uint32_t acc[3][8][2] = {};

#pragma unroll
  for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = ch * 6 + kc, st = sIdx % 3;
      w6CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < 18) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w6CpCommit();
      const unsigned char* Bs = Wst(st);
      uint32_t a0[4], a1[4];
      w6Ldsm4(a0, myXs + kc * 1024 + aLoc);
      w6Ldsm4(a1, myXs + kc * 1024 + (aLoc ^ 32));
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w6Ldsm4(bf0, Bs + bBase + nj * 1024);
        w6Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w6Mma8h(acc[ch][2 * nj],     a0, bf0[0], bf0[1]);
        w6Mma8h(acc[ch][2 * nj + 1], a0, bf0[2], bf0[3]);
        w6Mma8h(acc[ch][2 * nj],     a1, bf1[0], bf1[1]);
        w6Mma8h(acc[ch][2 * nj + 1], a1, bf1[2], bf1[3]);
      }
    }
  }
  w6CpWait<0>();
  __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 64;
#pragma unroll
  for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = acc[ch][j][0];
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = acc[ch][j][1];
    }
    __syncwarp();
    const int cBase = ch * 128 + wn * 64;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int lr = idx >> 3, c8 = (idx & 7) << 3;
      int pos = k0 + wm * 16 + lr;
      if (pos >= n) continue;
      size_t dstRow = TR_OUT ? ((size_t)pos * n + r) : (r * (size_t)n + pos);
      uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * 64 + c8);
      w6AddPair8<PT>(pair, dstRow, cBase + c8, C, ah, alpha);
    }
    __syncwarp();
  }
#endif
}

// ============================================================================
// Host Launchers
// ============================================================================
void packFusedTransW1_H16(const half* W1, half* out, int C, int I, cudaStream_t stream) {
  size_t total = (size_t)C * 2 * I;
  packFusedTransW1_H16K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W1, out, C, I);
}
void packFusedTransW2_H16(const half* W2, half* out, int I, int C, cudaStream_t stream) {
  size_t total = (size_t)I * C;
  packFusedTransW2_H16K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W2, out, I, C);
}

void launchFusedPairTransH16_384(bool pairBf16, const float* inPair, float* outPair,
                                 const float* sc, const float* of, const half* W1, const half* W2,
                                 size_t rows, int I, cudaStream_t stream) {
  constexpr size_t smem = 96 * 384 * 2 + 2 * 8192 + 6 * 1024;  // 96256 B <= 99 KB!
  unsigned nb = (unsigned)((rows + 95) / 96);
  if (pairBf16) {
    static thread_local bool done = false;
    w6SmemOnce(fusedPairTransH16_384K<__nv_bfloat16, false>, done, smem);
    fusedPairTransH16_384K<__nv_bfloat16, false><<<nb, 768, smem, stream>>>(inPair, outPair, sc, of, W1, W2, rows, I);
  } else {
    static thread_local bool done = false;
    w6SmemOnce(fusedPairTransH16_384K<float, false>, done, smem);
    fusedPairTransH16_384K<float, false><<<nb, 768, smem, stream>>>(inPair, outPair, sc, of, W1, W2, rows, I);
  }
}

void launchFusedPairTransH16Heads_384(bool pairBf16, const float* inPair, float* outPair,
                                      const float* sc, const float* of, const half* W1, const half* W2,
                                      const float* hSc, const float* hOf, const half* Wh16, float* pl,
                                      size_t rows, int I, cudaStream_t stream) {
  constexpr size_t smem = 96 * 384 * 2 + 2 * 8192 + 6 * 1024;  // 96256 B <= 99 KB!
  unsigned nb = (unsigned)((rows + 95) / 96);
  if (pairBf16) {
    static thread_local bool done = false;
    w6SmemOnce(fusedPairTransH16_384K<__nv_bfloat16, true>, done, smem);
    fusedPairTransH16_384K<__nv_bfloat16, true><<<nb, 768, smem, stream>>>(
      inPair, outPair, sc, of, W1, W2, rows, I, hSc, hOf, Wh16, pl);
  } else {
    static thread_local bool done = false;
    w6SmemOnce(fusedPairTransH16_384K<float, true>, done, smem);
    fusedPairTransH16_384K<float, true><<<nb, 768, smem, stream>>>(
      inPair, outPair, sc, of, W1, W2, rows, I, hSc, hOf, Wh16, pl);
  }
}

void launchTriInFusedH16V2_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                               const float* sc, const float* of, const half* Wp,
                               half* a, half* b, half* t2, int n, int np, size_t cs,
                               float abScale, cudaStream_t stream) {
  constexpr size_t smem = 49152;
  unsigned nb = (unsigned)(((size_t)np * np + 63) / 64);
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w6SmemOnce(triInFusedH16V2_384K<PT, TR>, done, smem);
    triInFusedH16V2_384K<PT, TR><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a, b, t2, n, np, cs, abScale);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchLnQkvgBias8HM_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                             const float* pair, const float* sc, const float* of,
                             const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                             F8* Q8, F8* K8, F8* Vt8, F8* G8, half* bias,
                             int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                             float alphaQkvg, float qScaleLog2e, cudaStream_t stream) {
  constexpr size_t smem = 24576;  // 24 KB -> 3 blks/SM!
  dim3 g((n + 63) / 64, (unsigned)rows);
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w6SmemOnce(lnQkvgBias8HM_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBias8HM_384K<PT, TR, SW, DB><<<g, 128, smem, stream>>>(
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

void launchFlash8AllHm(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8, const half* bias, int biasStride,
                       F8* out8, int n, int NK, int heads, size_t rows, cudaStream_t stream) {
  if (n > 256) {
    constexpr int WARPS = 4, MT = 2, RR = 2, MINB = 2, BQ = 128;
    constexpr int bytes = 2 * (RR * 4096 + BQ * 64 * 2);  // 49152 B -> 2 blks/SM (16 warps/SM)
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    if (n <= 1024) {
      static thread_local bool done = false;
      w6SmemOnce(flash8AllHmK<WARPS, MT, RR, MINB, true, -1>, done, bytes);
      flash8AllHmK<WARPS, MT, RR, MINB, true, -1><<<g, WARPS * RR * 32, bytes, stream>>>(
        Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows);
    } else {
      static thread_local bool done = false;
      w6SmemOnce(flash8AllHmK<WARPS, MT, RR, MINB, true, 0>, done, bytes);
      flash8AllHmK<WARPS, MT, RR, MINB, true, 0><<<g, WARPS * RR * 32, bytes, stream>>>(
        Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows);
    }
  } else {
    constexpr int WARPS = 2, MT = 2, RR = 2, BQ = 64;
    constexpr int bytes = 2 * (RR * 4096 + BQ * 64 * 2);  // 32768 B -> 2 blks/SM
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    static thread_local bool done = false;
    w6SmemOnce(flash8AllHmK<WARPS, MT, RR, 2, false, -1>, done, bytes);
    flash8AllHmK<WARPS, MT, RR, 2, false, -1><<<g, WARPS * RR * 32, bytes, stream>>>(
      Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows);
  }
}

void launchFlash8AllHmBias8(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8,
                            const F8* bias8, int NP_Q, F8* out8, int n, int NK, int heads, size_t rows,
                            cudaStream_t stream, bool g4Mode) {
  if (n <= 256) {
    constexpr int WARPS = 2, MT = 1, RR = 2, IR = 1, STAGES = 3, MINB = 3, BQ = 32;
    constexpr size_t bytes = STAGES * (RR * IR * 4096 + BQ * 64);  // 30720 B -> 3 blks/SM, 3-stage
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR * IR - 1) / (RR * IR) * heads));
    if (n < 160) {
      static thread_local bool doneExact = false;
      w6SmemOnce(flash8AllHmBias8K<WARPS, MT, RR, IR, STAGES, MINB, false>, doneExact, bytes);
      flash8AllHmBias8K<WARPS, MT, RR, IR, STAGES, MINB, false><<<g, WARPS * RR * 32, bytes, stream>>>(
        Q8, K8, Vt8, G8, bias8, NP_Q, out8, n, NK, heads, rows);
    } else {
      static thread_local bool done = false;
      w6SmemOnce(flash8AllHmBias8K<WARPS, MT, RR, IR, STAGES, MINB, true>, done, bytes);
      flash8AllHmBias8K<WARPS, MT, RR, IR, STAGES, MINB, true><<<g, WARPS * RR * 32, bytes, stream>>>(
        Q8, K8, Vt8, G8, bias8, NP_Q, out8, n, NK, heads, rows);
    }
    return;
  }
  constexpr int WARPS = 4, MT = 2, RR = 4, IR = 1, STAGES = 4, MINB = 1;  // 512 thr x 1 CTA/SM, BQ=128 RR=4 4-stage, 96 KB, FP16 max + CS epi!
  constexpr int BQ = 16 * MT * WARPS, NR = RR * IR;
  constexpr size_t loopBytes = (size_t)STAGES * (NR * 4096 + BQ * 64);
  constexpr size_t epiBytes  = (size_t)WARPS * RR * (16 * MT) * 48;
  constexpr size_t bytes = loopBytes > epiBytes ? loopBytes : epiBytes;
  dim3 g = (STAGES == 4)
    ? dim3((n + BQ - 1) / BQ, (unsigned)((rows + NR - 1) / NR), (unsigned)heads)
    : dim3((n + BQ - 1) / BQ, (unsigned)((rows + NR - 1) / NR * heads));
  if (g4Mode) {
    static thread_local bool doneG4 = false;
    w6SmemOnce(flash8AllHmBias8K<WARPS, MT, RR, IR, STAGES, MINB, true, true>, doneG4, bytes);
    flash8AllHmBias8K<WARPS, MT, RR, IR, STAGES, MINB, true, true><<<g, WARPS * RR * 32, bytes, stream>>>(
      Q8, K8, Vt8, G8, bias8, NP_Q, out8, n, NK, heads, rows);
  } else {
    static thread_local bool done = false;
    w6SmemOnce(flash8AllHmBias8K<WARPS, MT, RR, IR, STAGES, MINB, true, false>, done, bytes);
    flash8AllHmBias8K<WARPS, MT, RR, IR, STAGES, MINB, true, false><<<g, WARPS * RR * 32, bytes, stream>>>(
      Q8, K8, Vt8, G8, bias8, NP_Q, out8, n, NK, heads, rows);
  }
}

void launchGridOutAll384_8Hm(bool pairBf16, bool trOut, const F8* X8, const F8* Wp, float* pair,
                             int n, size_t r0, size_t rows, float alpha, cudaStream_t stream) {
  constexpr size_t smem = 64 * 384 + 3 * 8192;  // 49152 B -> 2 blks/SM (16 warps/SM)!
  dim3 g = trOut ? dim3((unsigned)rows, (n + 63) / 64) : dim3((n + 63) / 64, (unsigned)rows);
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w6SmemOnce(gridOutAll384_8HmK<PT, TR>, done, smem);
    gridOutAll384_8HmK<PT, TR><<<g, 256, smem, stream>>>(X8, Wp, pair, n, r0, alpha);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (trOut) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (trOut) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

}  // namespace sm89
