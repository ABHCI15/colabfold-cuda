// Ampere (sm_80..sm_88) INT8 IMMA (--fp8) cross-module pairformer fusion for C=128 PAIR16.
//
// Dissolves the #411 (pairfuse80.cuh 16-bit register fusion) vs #412/#414 (unfused INT8) tradeoff
// by putting mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 INSIDE #411's register-fused kernels:
//   1. toutTin80I8K   (TriOut outgoing -> TriIn incoming)    : 19.0 KB SMEM, 4 warps, 0 extra pair HBM
//   2. toutGin80I8K   (TriOut incoming -> GridRow In + bias) : 19.0 KB SMEM, 4 warps, 0 extra pair HBM
//   3. goutGin80I8K   (GridRow Out -> GridCol In + bias)     : 16.0 KB SMEM, 4 warps, 0 extra pair HBM
//   4. goutTrans80I8K (GridCol Out -> PairTransition SwiGLU) : 41.25 KB SMEM, 4 warps, 0 extra pair HBM
//
// Zero-shuffle Phase1 -> LN -> Phase2 handoff via offline k_log(k_phys) + perm32 weight packing.
// Full CZ numerical safety: two-pass centered variance (+1e-5f), uint32_t bit-max NaN detection,
// branchless 2-op FP16-max inline exact-FP32 fixup (0 B spills), CTA-uniform overflow guard in
// goutTrans80I8K (0 B spills), 0 B stack/spills across sm_75..sm_120a, CUDA-Graph safe.
// On for OpenBind-0, Boltz-2 and RosettaFold3 since FoldBench passed them on an A100 (--fp8, seeds 42 and 43);
// --define=LF_PAIRFUSE80_I8=0: off. MODEL_ON is set as a model loads.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <cstdint>
#include <cstddef>
#else
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long long size_t;
#ifndef SIZE_MAX
#define SIZE_MAX (~(size_t)0)
#endif
#endif
#ifndef LF_PAIRFUSE80_I8_STANDALONE
#include <map>
#include <string>
#include <tuple>
#include <vector>
#endif

#ifndef LF_PAIRFUSE80_I8
#define LF_PAIRFUSE80_I8 1
#endif
// Calibration rule (sm_86 vs sm_80): goutTrans80I8K (555 F/B compute-bound) clears >2.2x on sm_86 (2.65x);
// toutTin/toutGin/goutGin (82-110 F/B) are HBM-bound on sm_80 & sm_86 (1.03-1.12x) -> keep #411 16-bit by default.
#ifndef LF_PAIRFUSE80_I8_TIN
#define LF_PAIRFUSE80_I8_TIN 0
#endif
#ifndef LF_PAIRFUSE80_I8_GIN
#define LF_PAIRFUSE80_I8_GIN 0
#endif
#ifndef LF_PAIRFUSE80_I8_GOUT_GIN
#define LF_PAIRFUSE80_I8_GOUT_GIN 0
#endif
#ifndef LF_PAIRFUSE80_I8_TRANS
#define LF_PAIRFUSE80_I8_TRANS 1
#endif
#ifndef LF_PAIRFUSE80_I8_SM89
#define LF_PAIRFUSE80_I8_SM89 0
#endif

namespace pairfuse80_i8 {

constexpr int C128 = 128;
constexpr int NQ128 = 512;
constexpr float PF8_LOG2E = 1.4426950408889634074f;

[[maybe_unused]] constexpr size_t SMEM_TOUT_TIN_I8   = 19456; // max(128*72*2 + 512 = 18944, 2*8192 = 16384, 2*4096 + 2*8*72*2 = 10496)
[[maybe_unused]] constexpr size_t SMEM_TOUT_GIN_I8   = 19456; // max(18944, 2*8192 = 16384)
[[maybe_unused]] constexpr size_t SMEM_GOUT_GIN_I8   = 16384; // 2 * 8192 (0 Gs SMEM)
[[maybe_unused]] constexpr size_t SMEM_GOUT_TRANS_I8 = 42240; // 16384 Zmid + 3 * 8448 ring + 512 invW2 = 41.25 KB (<= 48 KB)

constexpr uint32_t TR_STG_BYTES = 64u * 128u + 64u * 4u; // 8,448 B per transition stage

[[maybe_unused]] constexpr size_t WOUT_PACKED_BYTES = 16384 + 128 * sizeof(float);                           // 16,896 B
[[maybe_unused]] constexpr size_t WTIN_PACKED_BYTES = 20 * 4096 + (256 + 256 + 128) * sizeof(float);         // 84,480 B
[[maybe_unused]] constexpr size_t WGIN_PACKED_BYTES = 65536 + 2048 + (512 + 16) * sizeof(float);             // 69,696 B

__host__ __device__ constexpr size_t transPackedBytes(int I) {
  return (size_t)(I >> 6) * 3u * TR_STG_BYTES + (size_t)C128 * sizeof(float);
}

// -----------------------------------------------------------------------------
// Low-level Ampere PTX & bit helpers
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t pf8_sm(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void pf8_cp16(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)ok; __trap();
#endif
}

__device__ __forceinline__ void pf8_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void pf8_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void pf8_ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)a; __trap();
#endif
}

__device__ __forceinline__ void pf8_mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void pf8_mmaS8_0(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1; __trap();
#endif
}

// Exact int32->float for |n| < 2^22 (C=128 max = 128*127^2 = 2,064,512 < 4,194,304).
__device__ __forceinline__ float pf8_i2f(int n) {
  return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f;
}

__device__ __forceinline__ float pf8_sigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float pf8_rcp(float x) {
  float r;
  asm("rcp.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float pf8_siluHalf(float ha) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(ha));
  return fmaf(ha, t, ha);
}

__device__ __forceinline__ float pf8_fmaScaled(int d, float invH, float invW, float acc) {
  float out = acc;
  const float df = pf8_i2f(d);
  const float s = invH * invW;
  asm("{ .reg .pred p; setp.ne.s32 p, %1, 0; @p fma.rn.f32 %0, %2, %3, %0; }"
      : "+f"(out) : "r"(d), "f"(df), "f"(s));
  return out;
}

__device__ __forceinline__ uint32_t pf8_absBits(float v) {
  return __float_as_uint(v) & 0x7fffffffu;
}

__device__ __forceinline__ uint32_t pf8_quadMaxBits(uint32_t u) {
  u = max(u, __shfl_xor_sync(~0u, u, 1));
  u = max(u, __shfl_xor_sync(~0u, u, 2));
  return u;
}

// Round-to-nearest-even float -> int8x4 for |x| <= 127 via IEEE-754 magic bias + __byte_perm.
__device__ __forceinline__ uint32_t pf8_packS8x4(float a, float b, float c, float d, float qs) {
  const uint32_t b0 = __float_as_uint(a * qs + 12582912.f);
  const uint32_t b1 = __float_as_uint(b * qs + 12582912.f);
  const uint32_t b2 = __float_as_uint(c * qs + 12582912.f);
  const uint32_t b3 = __float_as_uint(d * qs + 12582912.f);
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}

__device__ __forceinline__ uint32_t pf8_packBf2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
#else
  (void)a; (void)b; return 0u;
#endif
}

__device__ __forceinline__ float2 pf8_bf2f(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
#else
  (void)u; return make_float2(0.f, 0.f);
#endif
}

__device__ __forceinline__ uint32_t pf8_packH2(float a, float b) {
  half2 v = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Branchless 2-op IEEE-754 half2 Inf/NaN detector (bit 15 or bit 31 set iff either half has exp==31).
__device__ __forceinline__ uint32_t pf8_h2NfBits(uint32_t u) {
  return (u & 0x7C007C00u) + 0x04000400u;
}
__device__ __forceinline__ uint32_t pf8_h1NfBits(half h) {
  return (((uint32_t)__half_as_ushort(h) & 0x7C00u) + 0x0400u);
}

// -----------------------------------------------------------------------------
// Index bijections (verified 1-to-1)
// -----------------------------------------------------------------------------
// Output column perm32: maps physical n-tile col cl (0..31) to logical col so each lane (g,tig)
// holds 8 contiguous logical cols tig*8 + 0..7 across nt=0..3 (ZERO q4Transpose shuffles!).
__host__ __device__ __forceinline__ int pf8_perm32(int cl) {
  return (cl & ~31) + ((cl >> 1) & 3) * 8 + ((cl >> 3) & 3) * 2 + (cl & 1);
}

// Input k_log(k_phys) for quad-contiguous 8-element lane layout (tig*8 + 0..7):
// maps physical k in 0..127 of m16n8k32 A-fragment to logical k = ks*32 + tig*8 + hi*4 + b (ZERO shuffles!).
__host__ __device__ __forceinline__ int pf8_klog128(int kPhys) {
  const int ks = kPhys >> 5, kp = kPhys & 31;
  return (ks << 5) | (((kp >> 2) & 3) << 3) | ((kp >> 4) << 2) | (kp & 3);
}

// Input kperm32 for W2 (matching m16n8k32 C-fragment output order of W1 -> h):
// maps physical k in 0..31 to logical h col in 0..31 (ZERO shuffles!).
__host__ __device__ __forceinline__ int pf8_kperm32_w2(int kPhys) {
  const int hi16 = kPhys >> 4, tig = (kPhys >> 2) & 3, sub = kPhys & 3;
  const int nt = (hi16 << 1) + (sub >> 1);
  return (nt << 3) + (tig << 1) + (sub & 1);
}

// Bank-conflict-free 32-byte-row swizzle for ldmatrix.m8n8.x4.b16 on [N][32 B] int8 tiles.
__host__ __device__ __forceinline__ int pf8_sw32(int r, int c16) {
  return r * 32 + ((c16 ^ ((r >> 2) & 1)) << 4);
}
__host__ __device__ __forceinline__ int pf8_sw128(int r, int c) {
  return r * 128 + (c ^ ((r & 7) << 3));
}
__host__ __device__ __forceinline__ int pf8_sw128b(int r, int c16) {
  return r * 128 + ((c16 ^ (r & 7)) << 4);
}
__host__ __device__ __forceinline__ int pf8_sw64b(int r, int c16) {
  return r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4);
}

// -----------------------------------------------------------------------------
// Offline Weight Packers (run once per layer outside CUDA Graph capture)
// -----------------------------------------------------------------------------

// 1. Pack Wout [128, 128] row-major half -> 2 chunks of [4 ks][64 r][32 B sw32] int8 (16 KB) + wScale[128] f32.
//    Uses k_log128 along K and perm32 within each 32-col group along N.
__global__ void packWoutI8K(const half* __restrict__ Wout, uint8_t* __restrict__ out) {
  const int bidx = (int)blockIdx.x; // 0..127 (physical col index)
  const int kPhys = (int)threadIdx.x; // 0..127
  const int hh = bidx >> 6, in64 = bidx & 63;
  const int t32 = in64 >> 5, cl = in64 & 31;
  const int logCol = hh * 64 + t32 * 32 + pf8_perm32(cl);
  const int logK = pf8_klog128(kPhys);
  const float wv = __half2float(Wout[(size_t)logK * C128 + logCol]);

  __shared__ uint32_t mxu[C128];
  mxu[kPhys] = pf8_absBits(wv);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (kPhys < s) mxu[kPhys] = max(mxu[kPhys], mxu[kPhys + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool ok = (uMax > 0x0d800000u && uMax < 0x7f800000u); // > ~1e-30 && finite
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;

  const int ks = kPhys >> 5, kl = kPhys & 31;
  // Layout: [hh=0..1][ks=0..3][r=0..63][sw32] -> 2 * 8192 = 16384 B
  reinterpret_cast<int8_t*>(out)[((size_t)hh * 4 + ks) * 2048 + pf8_sw32(in64, kl >> 4) + (kl & 15)] = qv;
  if (kPhys == 0) {
    float* wScale = reinterpret_cast<float*>(out + 16384);
    wScale[logCol] = ok ? mx * (1.f / 127.f) : 0.f;
  }
}

// 2. Pack WtIn (from triInTiles(Wp, Wgate, Wg, 128, 16)) ->
//    - 16 ab stages (j = 0..15): 32 rows ([0..15] = Wp chunk j, [16..31] = Wgate chunk j) -> [4 ks][32 r][32 B sw32] (4 KB/stage)
//    -  4 t2 stages (j = 16..19): 32 rows (Wg chunks 2*(j-16), 2*(j-16)+1 with perm32!) -> [4 ks][32 r][32 B sw32] (4 KB/stage)
//    - Scales: scP[256] (logical), scQ[256] (logical), scT2[128] (logical).
__global__ void packWtInI8K(const half* __restrict__ WtIn, uint8_t* __restrict__ out) {
  const int bidx = (int)blockIdx.x; // 0..639 (20 stages * 32 rows)
  const int kPhys = (int)threadIdx.x; // 0..127
  const int stg = bidx >> 5, r = bidx & 31;
  const int logK = pf8_klog128(kPhys);
  float wv = 0.f;
  int scIdx = 0;
  if (stg < 16) {
    const bool isGate = (r >= 16);
    const int c16 = r & 15;
    const size_t segOff = isGate ? (size_t)2 * C128 * C128 : 0u;
    wv = __half2float(WtIn[segOff + ((size_t)stg * C128 + logK) * 16 + c16]);
    scIdx = (isGate ? 256 : 0) + stg * 16 + c16;
  } else {
    const int t4 = stg - 16; // 0..3
    const int logIn32 = pf8_perm32(r); // 0..31
    const int sub16 = logIn32 >> 4, c16 = logIn32 & 15;
    const int chunk = t4 * 2 + sub16; // 0..7
    wv = __half2float(WtIn[(size_t)4 * C128 * C128 + ((size_t)chunk * C128 + logK) * 16 + c16]);
    scIdx = 512 + t4 * 32 + logIn32;
  }

  __shared__ uint32_t mxu[C128];
  mxu[kPhys] = pf8_absBits(wv);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (kPhys < s) mxu[kPhys] = max(mxu[kPhys], mxu[kPhys + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool ok = (uMax > 0x0d800000u && uMax < 0x7f800000u);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;

  const int ks = kPhys >> 5, kl = kPhys & 31;
  // Layout: [stg=0..19][ks=0..3][r=0..31][sw32] -> 20 * 4096 = 81920 B
  reinterpret_cast<int8_t*>(out)[((size_t)stg * 4 + ks) * 1024 + pf8_sw32(r, kl >> 4) + (kl & 15)] = qv;
  if (kPhys == 0) {
    float* wScale = reinterpret_cast<float*>(out + 20 * 4096);
    wScale[scIdx] = ok ? mx * (1.f / 127.f) : 0.f;
  }
}

// 3. Pack Wq [128, 512] row-major half + Wb [128, 16] row-major half ->
//    - Wq: 8 chunks of [4 ks][64 r][32 B sw32] int8 (64 KB), k_log128 along K, perm32 per 32-col along N
//    - Wb: [4 ks][16 r][32 B sw32] int8 (2 KB), k_log128 along K, natural head order 0..15 along N
//    - Scales: wQSc[512] (logical), wBSc[16] (natural head order).
__global__ void packWqkvgWbI8K(const half* __restrict__ Wq, const half* __restrict__ Wb,
                               int heads, uint8_t* __restrict__ out) {
  const int bidx = (int)blockIdx.x; // 0..527
  const int kPhys = (int)threadIdx.x; // 0..127
  const int logK = pf8_klog128(kPhys);
  float wv = 0.f;
  int logCol = 0;
  if (bidx < NQ128) {
    const int j = bidx >> 6, in64 = bidx & 63;
    const int t32 = in64 >> 5, cl = in64 & 31;
    logCol = j * 64 + t32 * 32 + pf8_perm32(cl);
    wv = __half2float(Wq[(size_t)logK * NQ128 + logCol]);
  } else {
    const int h = bidx - NQ128;
    if (h < heads) wv = __half2float(Wb[(size_t)logK * 16 + h]);
  }

  __shared__ uint32_t mxu[C128];
  mxu[kPhys] = pf8_absBits(wv);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (kPhys < s) mxu[kPhys] = max(mxu[kPhys], mxu[kPhys + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool ok = (uMax > 0x0d800000u && uMax < 0x7f800000u);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;

  const int ks = kPhys >> 5, kl = kPhys & 31;
  if (bidx < NQ128) {
    const int j = bidx >> 6, in64 = bidx & 63;
    reinterpret_cast<int8_t*>(out)[((size_t)j * 4 + ks) * 2048 + pf8_sw32(in64, kl >> 4) + (kl & 15)] = qv;
    if (kPhys == 0) {
      float* wQSc = reinterpret_cast<float*>(out + 65536 + 2048);
      wQSc[logCol] = ok ? mx * (1.f / 127.f) : 0.f;
    }
  } else {
    const int h = bidx - NQ128;
    reinterpret_cast<int8_t*>(out + 65536)[ks * 512 + pf8_sw32(h, kl >> 4) + (kl & 15)] = qv;
    if (kPhys == 0) {
      float* wBSc = reinterpret_cast<float*>(out + 65536 + 2048 + NQ128 * sizeof(float));
      wBSc[h] = ok ? mx * (1.f / 127.f) : 0.f;
    }
  }
}

// 4. Pack Transition W1 [128, 2*I] + W2 [I, 128] into NC=64 macro-chunks (3 * TR_STG_BYTES per chunk + invW2[128]):
//    - sub=0,1: W1a(32) interleaved with W1b(32) as [nt=0..3][Wa 8, Wb 8][k_log128 -> sw128b] + invWa/invWb (0.5 folded in invWa)
//    - w2:      W2[mc*64..mc*64+63, 0..127] packed as [cPhys=0..127 (perm32)][kPhys=0..63 (kperm32_w2) -> sw64b]
__global__ void packTransW1I8K(const half* __restrict__ W1, uint8_t* __restrict__ out, int I) {
  const int gCol = (int)blockIdx.x; // 0 .. 2*I-1
  const int kPhys = (int)threadIdx.x; // 0..127
  const bool isB = (gCol >= I);
  const int col = isB ? (gCol - I) : gCol;
  const int mc = col >> 6, in64 = col & 63, sub = in64 >> 5, in32 = in64 & 31;
  const int nt = in32 >> 3, n8 = in32 & 7;
  const int logK = pf8_klog128(kPhys);
  const float wv = __half2float(W1[(size_t)logK * (size_t)(2 * I) + (size_t)gCol]);

  __shared__ uint32_t mxu[C128];
  mxu[kPhys] = pf8_absBits(wv);
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (kPhys < s) mxu[kPhys] = max(mxu[kPhys], mxu[kPhys + s]);
    __syncthreads();
  }
  const uint32_t uMax = mxu[0];
  const float mx = __uint_as_float(uMax);
  const bool ok = (uMax > 0x0d800000u && uMax < 0x7f800000u);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const float inv = ok ? (isB ? mx * (1.f / 127.f) : mx * (0.5f / 127.f)) : 0.f;
  const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;

  uint8_t* stg = out + ((size_t)mc * 3u + (size_t)sub) * TR_STG_BYTES;
  const int r = nt * 16 + (isB ? 8 : 0) + n8;
  const int c16 = kPhys >> 4, kl = kPhys & 15;
  reinterpret_cast<int8_t*>(stg)[pf8_sw128b(r, c16) + kl] = qv;
  if (kPhys == 0) {
    float* invPtr = reinterpret_cast<float*>(stg + 64u * 128u);
    invPtr[r] = inv;
  }
}

__global__ void packTransW2I8K(const half* __restrict__ W2, uint8_t* __restrict__ out, int I) {
  const int cPhys = (int)blockIdx.x; // 0..127
  const int tid = (int)threadIdx.x;  // 0..127
  const int logCol = pf8_perm32(cPhys);
  uint32_t uMax = 0u;
  for (int k = tid; k < I; k += 128) {
    const float wv = __half2float(W2[(size_t)k * C128 + logCol]);
    uMax = max(uMax, pf8_absBits(wv));
  }
  __shared__ uint32_t sm[128];
  sm[tid] = uMax;
  __syncthreads();
#pragma unroll
  for (int s = 64; s > 0; s >>= 1) {
    if (tid < s) sm[tid] = max(sm[tid], sm[tid + s]);
    __syncthreads();
  }
  uMax = sm[0];
  const float mx = __uint_as_float(uMax);
  const bool ok = (uMax > 0x0d800000u && uMax < 0x7f800000u);
  const float sc = ok ? __fdiv_rn(127.f, mx) : 0.f;
  const float inv = ok ? mx * (1.f / 127.f) : 0.f;
  if (tid == 0) {
    float* invW2 = reinterpret_cast<float*>(out + (size_t)(I >> 6) * 3u * TR_STG_BYTES);
    invW2[logCol] = inv;
  }
  const int chunks = I >> 6;
  for (int mc = 0; mc < chunks; ++mc) {
    uint8_t* stg = out + ((size_t)mc * 3u + 2u) * TR_STG_BYTES;
    if (tid < 64) {
      const int kPhys = tid;
      const int kSub = kPhys >> 5, kIn32 = kPhys & 31;
      const int logK = mc * 64 + kSub * 32 + pf8_kperm32_w2(kIn32);
      const float wv = __half2float(W2[(size_t)logK * C128 + logCol]);
      const int8_t qv = ok ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;
      const int c16 = kPhys >> 4, kl = kPhys & 15;
      reinterpret_cast<int8_t*>(stg)[pf8_sw64b(cPhys, c16) + kl] = qv;
    }
  }
}

// -----------------------------------------------------------------------------
// Device helper: Two-pass centered LN + quad bit-max + k_log128 register quant
// -----------------------------------------------------------------------------
__device__ __forceinline__ void pf8_lnQuantZNew(
    const uint32_t (&zNew)[2][16], const float (&sumZ)[2], const bool (&live)[2],
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    int tig, uint32_t (&xa)[4][4], float (&xInv)[2]) {
  float s0 = sumZ[0], s1 = sumZ[1];
  s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
  s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
  const float mean0 = s0 * (1.f / 128.f), mean1 = s1 * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float2 v0 = pf8_bf2f(zNew[0][k]);
    const float2 v1 = pf8_bf2f(zNew[1][k]);
    const float d0x = v0.x - mean0, d0y = v0.y - mean0;
    const float d1x = v1.x - mean1, d1y = v1.y - mean1;
    q0 += d0x * d0x + d0y * d0y;
    q1 += d1x * d1x + d1y * d1y;
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);

  uint32_t uMax0 = 0u, uMax1 = 0u;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase + 4));
    const float2 v00 = pf8_bf2f(zNew[0][nC * 4 + 0]), v01 = pf8_bf2f(zNew[0][nC * 4 + 1]);
    const float2 v02 = pf8_bf2f(zNew[0][nC * 4 + 2]), v03 = pf8_bf2f(zNew[0][nC * 4 + 3]);
    const float2 v10 = pf8_bf2f(zNew[1][nC * 4 + 0]), v11 = pf8_bf2f(zNew[1][nC * 4 + 1]);
    const float2 v12 = pf8_bf2f(zNew[1][nC * 4 + 2]), v13 = pf8_bf2f(zNew[1][nC * 4 + 3]);
    if (live[0]) {
      uMax0 = max(uMax0, max(pf8_absBits((v00.x - mean0) * inv0 * sc0.x + of0.x), pf8_absBits((v00.y - mean0) * inv0 * sc0.y + of0.y)));
      uMax0 = max(uMax0, max(pf8_absBits((v01.x - mean0) * inv0 * sc0.z + of0.z), pf8_absBits((v01.y - mean0) * inv0 * sc0.w + of0.w)));
      uMax0 = max(uMax0, max(pf8_absBits((v02.x - mean0) * inv0 * sc1.x + of1.x), pf8_absBits((v02.y - mean0) * inv0 * sc1.y + of1.y)));
      uMax0 = max(uMax0, max(pf8_absBits((v03.x - mean0) * inv0 * sc1.z + of1.z), pf8_absBits((v03.y - mean0) * inv0 * sc1.w + of1.w)));
    }
    if (live[1]) {
      uMax1 = max(uMax1, max(pf8_absBits((v10.x - mean1) * inv1 * sc0.x + of0.x), pf8_absBits((v10.y - mean1) * inv1 * sc0.y + of0.y)));
      uMax1 = max(uMax1, max(pf8_absBits((v11.x - mean1) * inv1 * sc0.z + of0.z), pf8_absBits((v11.y - mean1) * inv1 * sc0.w + of0.w)));
      uMax1 = max(uMax1, max(pf8_absBits((v12.x - mean1) * inv1 * sc1.x + of1.x), pf8_absBits((v12.y - mean1) * inv1 * sc1.y + of1.y)));
      uMax1 = max(uMax1, max(pf8_absBits((v13.x - mean1) * inv1 * sc1.z + of1.z), pf8_absBits((v13.y - mean1) * inv1 * sc1.w + of1.w)));
    }
  }
  uMax0 = pf8_quadMaxBits(uMax0);
  uMax1 = pf8_quadMaxBits(uMax1);
  const float mx0 = __uint_as_float(uMax0), mx1 = __uint_as_float(uMax1);
  const bool ok0 = live[0] && (uMax0 > 0x0d800000u && uMax0 < 0x7f800000u);
  const bool ok1 = live[1] && (uMax1 > 0x0d800000u && uMax1 < 0x7f800000u);
  const float qs0 = ok0 ? (126.999f * pf8_rcp(mx0)) : 0.f;
  const float qs1 = ok1 ? (126.999f * pf8_rcp(mx1)) : 0.f;
  xInv[0] = !live[0] ? 0.f : (uMax0 >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok0 ? mx0 * (1.f / 126.999f) : 0.f));
  xInv[1] = !live[1] ? 0.f : (uMax1 >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok1 ? mx1 * (1.f / 126.999f) : 0.f));
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(lnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(lnOffset + cBase + 4));
    const float2 v00 = pf8_bf2f(zNew[0][ks * 4 + 0]), v01 = pf8_bf2f(zNew[0][ks * 4 + 1]);
    const float2 v02 = pf8_bf2f(zNew[0][ks * 4 + 2]), v03 = pf8_bf2f(zNew[0][ks * 4 + 3]);
    const float2 v10 = pf8_bf2f(zNew[1][ks * 4 + 0]), v11 = pf8_bf2f(zNew[1][ks * 4 + 1]);
    const float2 v12 = pf8_bf2f(zNew[1][ks * 4 + 2]), v13 = pf8_bf2f(zNew[1][ks * 4 + 3]);
    xa[ks][0] = ok0 ? pf8_packS8x4((v00.x - mean0) * inv0 * sc0.x + of0.x, (v00.y - mean0) * inv0 * sc0.y + of0.y,
                                   (v01.x - mean0) * inv0 * sc0.z + of0.z, (v01.y - mean0) * inv0 * sc0.w + of0.w, qs0) : 0u;
    xa[ks][1] = ok1 ? pf8_packS8x4((v10.x - mean1) * inv1 * sc0.x + of0.x, (v10.y - mean1) * inv1 * sc0.y + of0.y,
                                   (v11.x - mean1) * inv1 * sc0.z + of0.z, (v11.y - mean1) * inv1 * sc0.w + of0.w, qs1) : 0u;
    xa[ks][2] = ok0 ? pf8_packS8x4((v02.x - mean0) * inv0 * sc1.x + of1.x, (v02.y - mean0) * inv0 * sc1.y + of1.y,
                                   (v03.x - mean0) * inv0 * sc1.z + of1.z, (v03.y - mean0) * inv0 * sc1.w + of1.w, qs0) : 0u;
    xa[ks][3] = ok1 ? pf8_packS8x4((v12.x - mean1) * inv1 * sc1.x + of1.x, (v12.y - mean1) * inv1 * sc1.y + of1.y,
                                   (v13.x - mean1) * inv1 * sc1.z + of1.z, (v13.y - mean1) * inv1 * sc1.w + of1.w, qs1) : 0u;
  }
}

// Cold inline exact-FP32 fixup for GridIn (row or col) when FP16-max overshoot or NaN occurs.
// Recomputes qkvgOut & biasOut for this warp's 16 rows from already-written BF16 pair + FP16 Wq/Wb.
// Zero local arrays + inlined after hot registers are dead -> 0 B stack/spills, STL=0, LDL=0!
__device__ __forceinline__ void pf8_fixupGinWarp(
    const __nv_bfloat16* __restrict__ pair,
    const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
    const half* __restrict__ Wq, const half* __restrict__ Wb, const float* __restrict__ qb,
    half* __restrict__ qkvgOut, half* __restrict__ biasOut,
    int n, int heads, int biasStride, bool swapBias,
    size_t rowIdx0, size_t rowIdx1, size_t outIdx0, size_t outIdx1,
    unsigned pi0, unsigned pj0, unsigned pi1, unsigned pj1,
    bool live0, bool live1, int lane) {
  const int tig = lane & 3;
  const unsigned quadMask = 0xfu << (lane & ~3);
  const unsigned nu = (unsigned)n;
  auto fixOne = [&](size_t rIdx, size_t oIdx, unsigned pi, unsigned pj, bool isLive) {
    if (!isLive) return;
    const __nv_bfloat16* pr = pair + rIdx * C128;
    float s = 0.f;
#pragma unroll 1
    for (int k = 0; k < 32; ++k) s += __bfloat162float(pr[tig * 32 + k]);
    s += __shfl_xor_sync(quadMask, s, 1); s += __shfl_xor_sync(quadMask, s, 2);
    const float mean = s * (1.f / 128.f);
    float q = 0.f;
#pragma unroll 1
    for (int k = 0; k < 32; ++k) { const float d = __bfloat162float(pr[tig * 32 + k]) - mean; q += d * d; }
    q += __shfl_xor_sync(quadMask, q, 1); q += __shfl_xor_sync(quadMask, q, 2);
    const float inv = rsqrtf(q * (1.f / 128.f) + 1e-5f);
#pragma unroll 1
    for (int col = 0; col < NQ128; ++col) {
      float acc = 0.f;
#pragma unroll 1
      for (int k = 0; k < 32; ++k) {
        const int c = tig * 32 + k;
        const float xn = (__bfloat162float(pr[c]) - mean) * inv * __ldg(gLnScale + c) + __ldg(gLnOffset + c);
        acc += xn * __half2float(Wq[(size_t)c * NQ128 + col]);
      }
      acc += __shfl_xor_sync(quadMask, acc, 1); acc += __shfl_xor_sync(quadMask, acc, 2);
      if (tig == 0) {
        if (qb && col >= 384) acc += qb[col - 384];
        qkvgOut[oIdx * NQ128 + col] = __float2half(acc);
      }
    }
    const unsigned bi = swapBias ? pj : pi, bj = swapBias ? pi : pj;
#pragma unroll 1
    for (int hd = 0; hd < heads; ++hd) {
      float acc = 0.f;
#pragma unroll 1
      for (int k = 0; k < 32; ++k) {
        const int c = tig * 32 + k;
        const float xn = (__bfloat162float(pr[c]) - mean) * inv * __ldg(gLnScale + c) + __ldg(gLnOffset + c);
        acc += xn * __half2float(Wb[(size_t)c * 16 + hd]);
      }
      acc += __shfl_xor_sync(quadMask, acc, 1); acc += __shfl_xor_sync(quadMask, acc, 2);
      if (tig == 0) {
        half* d0 = biasOut + ((size_t)hd * nu + bi) * biasStride;
        d0[bj] = __float2half(acc * PF8_LOG2E);
        if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      }
    }
  };
  fixOne(rowIdx0, outIdx0, pi0, pj0, live0);
  fixOne(rowIdx1, outIdx1, pi1, pj1, live1);
}

// Cold inline safe FP32-exact fallback for PairTransition (overflow / non-finite xInv).
// Called BEFORE acc[16][4] is allocated -> 0 B stack/spills, STL=0, LDL=0!
__device__ __forceinline__ void pf8_fixupTransWarp(
    const __nv_bfloat16* __restrict__ Zmid,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const half* __restrict__ W1, const half* __restrict__ W2,
    __nv_bfloat16* __restrict__ pair,
    size_t pIdx0, size_t pIdx1, bool live0, bool live1,
    int warp, int lane, int I) {
  const int g = lane >> 2, tig = lane & 3;
  const unsigned quadMask = 0xfu << (lane & ~3);
  auto fixOne = [&](size_t pIdx, int sr, bool isLive) {
    if (!isLive) return;
    float s = 0.f;
#pragma unroll 1
    for (int k = 0; k < 32; ++k) s += __bfloat162float(Zmid[pf8_sw128(sr, tig * 32 + k)]);
    s += __shfl_xor_sync(quadMask, s, 1); s += __shfl_xor_sync(quadMask, s, 2);
    const float mean = s * (1.f / 128.f);
    float q = 0.f;
#pragma unroll 1
    for (int k = 0; k < 32; ++k) {
      const float d = __bfloat162float(Zmid[pf8_sw128(sr, tig * 32 + k)]) - mean;
      q += d * d;
    }
    q += __shfl_xor_sync(quadMask, q, 1); q += __shfl_xor_sync(quadMask, q, 2);
    const float inv = rsqrtf(q * (1.f / 128.f) + 1e-5f);
#pragma unroll 1
    for (int cBlk = 0; cBlk < 8; ++cBlk) {
      const int c0 = cBlk * 16 + tig * 4;
      float a0 = __bfloat162float(Zmid[pf8_sw128(sr, c0 + 0)]);
      float a1 = __bfloat162float(Zmid[pf8_sw128(sr, c0 + 1)]);
      float a2 = __bfloat162float(Zmid[pf8_sw128(sr, c0 + 2)]);
      float a3 = __bfloat162float(Zmid[pf8_sw128(sr, c0 + 3)]);
#pragma unroll 1
      for (int j = 0; j < I; ++j) {
        float ha = 0.f, hb = 0.f;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) {
          const int c = tig * 32 + k;
          const float xn = (__bfloat162float(Zmid[pf8_sw128(sr, c)]) - mean) * inv * __ldg(lnScale + c) + __ldg(lnOffset + c);
          ha += xn * __half2float(W1[(size_t)c * (size_t)(2 * I) + j]);
          hb += xn * __half2float(W1[(size_t)c * (size_t)(2 * I) + I + j]);
        }
        ha += __shfl_xor_sync(quadMask, ha, 1); ha += __shfl_xor_sync(quadMask, ha, 2);
        hb += __shfl_xor_sync(quadMask, hb, 1); hb += __shfl_xor_sync(quadMask, hb, 2);
        const float hv = (ha * pf8_sigm(ha)) * hb;
        const float w0 = __half2float(W2[(size_t)j * C128 + c0 + 0]);
        const float w1 = __half2float(W2[(size_t)j * C128 + c0 + 1]);
        const float w2 = __half2float(W2[(size_t)j * C128 + c0 + 2]);
        const float w3 = __half2float(W2[(size_t)j * C128 + c0 + 3]);
        if (w0 != 0.f || !isfinite(hv)) a0 = fmaf(hv, w0, a0);
        if (w1 != 0.f || !isfinite(hv)) a1 = fmaf(hv, w1, a1);
        if (w2 != 0.f || !isfinite(hv)) a2 = fmaf(hv, w2, a2);
        if (w3 != 0.f || !isfinite(hv)) a3 = fmaf(hv, w3, a3);
      }
      pair[pIdx * C128 + c0 + 0] = __float2bfloat16(a0);
      pair[pIdx * C128 + c0 + 1] = __float2bfloat16(a1);
      pair[pIdx * C128 + c0 + 2] = __float2bfloat16(a2);
      pair[pIdx * C128 + c0 + 3] = __float2bfloat16(a3);
    }
  };
  fixOne(pIdx0, warp * 16 + g, live0);
  fixOne(pIdx1, warp * 16 + g + 8, live1);
}

// -----------------------------------------------------------------------------
// Kernel 1: toutTin80I8K — TriOut(outgoing) + TriIn(incoming), C=128 PAIR16 BF16
//   19.0 KB SMEM (4 CTAs/SM on sm_80/sm_86), 4 warps (128t), 0 B spills.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
toutTin80I8K(const __nv_bfloat16* __restrict__ prod,
             const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
             const uint8_t* __restrict__ wOutPack, half* __restrict__ t2, float* __restrict__ pair,
             const float* __restrict__ mask,
             const float* __restrict__ inLnScale, const float* __restrict__ inLnOffset,
             const uint8_t* __restrict__ wInPack,
             __nv_bfloat16* __restrict__ aIn, __nv_bfloat16* __restrict__ bIn,
             int n, int np, size_t cs, int abLim) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int C = 128, WARPS = 4, R = 64, NTH = 128, LDP = R + 8, LDT = R + 8;
  constexpr uint32_t ST_OUT = 8192u; // 64 cols * 128 k * 1 B
  constexpr uint32_t ST_IN  = 4096u; // 32 cols * 128 k * 1 B
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = pf8_sm(smem);
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t / (R / 8), r = (t % (R / 8)) * 8;
    size_t row = row0 + r;
    pf8_cp16(pf8_sm(Ps + c * LDP + r), prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  pf8_cpCommit();
  pf8_cpWait<0>();
  __syncthreads();

  // Exact two-pass centered center-norm statistics (STATS8, W=8, G=4)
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
          for (int k = 0; k < 4; ++k) sum[j] += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e]);
        const float mean = reduce(sum) * (1.f / 128.f);
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e]) - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) * (1.f / 128.f);
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();

  // Normalize & dynamically quantize prod -> xa[4][4] in k_log128 order
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  uint32_t uMaxA = 0u, uMaxB = 0u;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase + 4));
    auto nA = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + ra]) - ma) * ia * sc + of; };
    auto nB = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + rb]) - mb) * ib * sc + of; };
    uMaxA = max(uMaxA, max(pf8_absBits(nA(0, sc0.x, of0.x)), pf8_absBits(nA(1, sc0.y, of0.y))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(2, sc0.z, of0.z)), pf8_absBits(nA(3, sc0.w, of0.w))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(4, sc1.x, of1.x)), pf8_absBits(nA(5, sc1.y, of1.y))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(6, sc1.z, of1.z)), pf8_absBits(nA(7, sc1.w, of1.w))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(0, sc0.x, of0.x)), pf8_absBits(nB(1, sc0.y, of0.y))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(2, sc0.z, of0.z)), pf8_absBits(nB(3, sc0.w, of0.w))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(4, sc1.x, of1.x)), pf8_absBits(nB(5, sc1.y, of1.y))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(6, sc1.z, of1.z)), pf8_absBits(nB(7, sc1.w, of1.w))));
  }
  uMaxA = pf8_quadMaxBits(uMaxA);
  uMaxB = pf8_quadMaxBits(uMaxB);
  const float mxA = __uint_as_float(uMaxA), mxB = __uint_as_float(uMaxB);
  const bool okA = (uMaxA > 0x0d800000u && uMaxA < 0x7f800000u);
  const bool okB = (uMaxB > 0x0d800000u && uMaxB < 0x7f800000u);
  const float qsA = okA ? (126.999f * pf8_rcp(mxA)) : 0.f;
  const float qsB = okB ? (126.999f * pf8_rcp(mxB)) : 0.f;
  float xInv[2] = {
    (uMaxA >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okA ? mxA * (1.f / 126.999f) : 0.f),
    (uMaxB >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okB ? mxB * (1.f / 126.999f) : 0.f)
  };
  uint32_t xa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase + 4));
    auto nA = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + ra]) - ma) * ia * sc + of; };
    auto nB = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + rb]) - mb) * ib * sc + of; };
    xa[ks][0] = okA ? pf8_packS8x4(nA(0, sc0.x, of0.x), nA(1, sc0.y, of0.y), nA(2, sc0.z, of0.z), nA(3, sc0.w, of0.w), qsA) : 0u;
    xa[ks][1] = okB ? pf8_packS8x4(nB(0, sc0.x, of0.x), nB(1, sc0.y, of0.y), nB(2, sc0.z, of0.z), nB(3, sc0.w, of0.w), qsB) : 0u;
    xa[ks][2] = okA ? pf8_packS8x4(nA(4, sc1.x, of1.x), nA(5, sc1.y, of1.y), nA(6, sc1.z, of1.z), nA(7, sc1.w, of1.w), qsA) : 0u;
    xa[ks][3] = okB ? pf8_packS8x4(nB(4, sc1.x, of1.x), nB(5, sc1.y, of1.y), nB(6, sc1.z, of1.z), nB(7, sc1.w, of1.w), qsB) : 0u;
  }
  __syncthreads();

  auto issueOut = [&](int hh, int st) {
    const uint32_t dstBase = sb + (uint32_t)st * ST_OUT;
    const uint8_t* src = wOutPack + (size_t)hh * ST_OUT;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t off = (uint32_t)(it * 128 + tid) * 16u;
      pf8_cp16(dstBase + off, src + off, true);
    }
    pf8_cpCommit();
  };
  auto issueIn = [&](int j, int st) {
    const uint32_t dstBase = sb + (uint32_t)st * ST_IN;
    const uint8_t* src = wInPack + (size_t)j * ST_IN;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const uint32_t off = (uint32_t)(it * 128 + tid) * 16u;
      pf8_cp16(dstBase + off, src + off, true);
    }
    pf8_cpCommit();
  };

  const int steps = abLim + 4;
  auto stepJ = [&](int it) { return it < abLim ? it : 16 + (it - abLim); };

  issueOut(0, 0);
  issueOut(1, 1);

  size_t prIdx[2];
  bool live[2];
  const __nv_bfloat16* pr2[2];
  const half* gr2[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
    pr2[h] = reinterpret_cast<const __nv_bfloat16*>(pair) + (live[h] ? prIdx[h] : 0) * C + tig * 8;
    gr2[h] = t2 + (live[h] ? row : 0) * C + tig * 8;
  }

  const float* wOutSc = reinterpret_cast<const float*>(wOutPack + 16384);
  const int bRowL = (lane & 7) + ((lane >> 4) << 3), bC16L = (lane >> 3) & 1;
  const uint32_t bSwL = (uint32_t)pf8_sw32(bRowL, bC16L);

  uint32_t zNew[2][16];
  float sumZ[2] = { 0.f, 0.f };

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    uint4 pw[2][2], gw[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h][0] = *reinterpret_cast<const uint4*>(gr2[h] + hh * 64);
        gw[h][1] = *reinterpret_cast<const uint4*>(gr2[h] + hh * 64 + 32);
        pw[h][0] = *reinterpret_cast<const uint4*>(pr2[h] + hh * 64);
        pw[h][1] = *reinterpret_cast<const uint4*>(pr2[h] + hh * 64 + 32);
      }
    }
    if (hh == 0) { pf8_cpWait<1>(); __syncthreads(); }
    else         { pf8_cpWait<0>(); __syncthreads(); issueIn(stepJ(0), 0); } // stage 0 [0..4KB) is FREE!

    const uint32_t wBase = sb + (uint32_t)hh * ST_OUT + bSwL;
    int acc[8][4] = {};
    uint32_t fb[2][4];
    pf8_ldsm4(fb[0], wBase);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) pf8_ldsm4(fb[cur ^ 1], wBase + (uint32_t)(ks * 2048 + (n2 + 1) * 512));
        else if (ks + 1 < 4) pf8_ldsm4(fb[cur ^ 1], wBase + (uint32_t)((ks + 1) * 2048));
        pf8_mmaS8(acc[2 * n2],     xa[ks], fb[cur][0], fb[cur][1]);
        pf8_mmaS8(acc[2 * n2 + 1], xa[ks], fb[cur][2], fb[cur][3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int cBase = hh * 64 + h4 * 32 + tig * 8;
      const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase));
      const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase + 4));
      const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (!live[h]) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zNew[h][(hh * 2 + h4) * 4 + s] = 0u;
          continue;
        }
        const uint32_t ps[4] = { pw[h][h4].x, pw[h][h4].y, pw[h][h4].z, pw[h][h4].w };
        const uint32_t gs[4] = { gw[h][h4].x, gw[h][h4].y, gw[h][h4].z, gw[h][h4].w };
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
          float2 v = pf8_bf2f(ps[s]);
          const float ox = pf8_i2f(acc[h4 * 4 + s][2 * h])     * (xInv[h] * ws[2 * s]);
          const float oy = pf8_i2f(acc[h4 * 4 + s][2 * h + 1]) * (xInv[h] * ws[2 * s + 1]);
          v.x += ox * pf8_sigm(g2.x);
          v.y += oy * pf8_sigm(g2.y);
          o[s] = pf8_packBf2(v.x, v.y);
          zNew[h][(hh * 2 + h4) * 4 + s] = o[s];
          const float2 zf = pf8_bf2f(o[s]);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(const_cast<__nv_bfloat16*>(pr2[h]) + hh * 64 + h4 * 32) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

  // Zero-shuffle in-register LN + dynamic int8 quant -> xa[4][4], xInv[2]
  pf8_lnQuantZNew(zNew, sumZ, live, inLnScale, inLnOffset, tig, xa, xInv);

  // Phase 2: TriIn Incoming (aIn, bIn, in-place t2) via IMMA.16832
  __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + 2u * ST_IN);
  __nv_bfloat16* Tb = Ta + 8 * LDT;
  const float* wInSc = reinterpret_cast<const float*>(wInPack + 20 * 4096);
  const float m0 = live[0] ? (mask ? mask[prIdx[0]] : 1.f) : 0.f;
  const float m1 = live[1] ? (mask ? mask[prIdx[1]] : 1.f) : 0.f;
  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const int ch0 = tid >> 3, r8 = (tid & 7) * 8;

  for (int it = 0; it < steps; ++it) {
    const int j = stepJ(it), st = it & 1;
    pf8_cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issueIn(stepJ(it + 1), st ^ 1);
    const uint32_t wBase = sb + (uint32_t)st * ST_IN + bSwL;
    int p[2][4] = {}, q[2][4] = {};
    uint32_t f0[4], f1[4];
    pf8_ldsm4(f0, wBase);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      pf8_ldsm4(f1, wBase + (uint32_t)(ks * 1024 + 512));
      pf8_mmaS8(p[0], xa[ks], f0[0], f0[1]); pf8_mmaS8(p[1], xa[ks], f0[2], f0[3]);
      if (ks + 1 < 4) pf8_ldsm4(f0, wBase + (uint32_t)((ks + 1) * 1024));
      pf8_mmaS8(q[0], xa[ks], f1[0], f1[1]); pf8_mmaS8(q[1], xa[ks], f1[2], f1[3]);
    }
    if (j >= 16) {
      const int c0 = (j - 16) * 32;
      const size_t rA = row0 + lr0, rB = row0 + lr1;
      const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wInSc + 512 + c0 + tig * 8));
      const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wInSc + 512 + c0 + tig * 8 + 4));
      uint32_t wA[4] = {
        pf8_packH2(pf8_i2f(p[0][0]) * (xInv[0] * ws0.x), pf8_i2f(p[0][1]) * (xInv[0] * ws0.y)),
        pf8_packH2(pf8_i2f(p[1][0]) * (xInv[0] * ws0.z), pf8_i2f(p[1][1]) * (xInv[0] * ws0.w)),
        pf8_packH2(pf8_i2f(q[0][0]) * (xInv[0] * ws1.x), pf8_i2f(q[0][1]) * (xInv[0] * ws1.y)),
        pf8_packH2(pf8_i2f(q[1][0]) * (xInv[0] * ws1.z), pf8_i2f(q[1][1]) * (xInv[0] * ws1.w))
      };
      uint32_t wB[4] = {
        pf8_packH2(pf8_i2f(p[0][2]) * (xInv[1] * ws0.x), pf8_i2f(p[0][3]) * (xInv[1] * ws0.y)),
        pf8_packH2(pf8_i2f(p[1][2]) * (xInv[1] * ws0.z), pf8_i2f(p[1][3]) * (xInv[1] * ws0.w)),
        pf8_packH2(pf8_i2f(q[0][2]) * (xInv[1] * ws1.x), pf8_i2f(q[0][3]) * (xInv[1] * ws1.y)),
        pf8_packH2(pf8_i2f(q[1][2]) * (xInv[1] * ws1.z), pf8_i2f(q[1][3]) * (xInv[1] * ws1.w))
      };
      if (rA < pp) *reinterpret_cast<uint4*>(t2 + rA * C + c0 + tig * 8) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
      if (rB < pp) *reinterpret_cast<uint4*>(t2 + rB * C + c0 + tig * 8) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
    } else {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ch = nt * 4 + tig;
        const int col0 = j * 16 + nt * 8 + tig * 2;
        const float2 sp = __ldg(reinterpret_cast<const float2*>(wInSc + col0));
        const float2 sq = __ldg(reinterpret_cast<const float2*>(wInSc + 256 + col0));
        const float p00 = pf8_i2f(p[nt][0]) * (xInv[0] * sp.x), q00 = pf8_i2f(q[nt][0]) * (xInv[0] * sq.x);
        const float p01 = pf8_i2f(p[nt][1]) * (xInv[0] * sp.y), q01 = pf8_i2f(q[nt][1]) * (xInv[0] * sq.y);
        const float p10 = pf8_i2f(p[nt][2]) * (xInv[1] * sp.x), q10 = pf8_i2f(q[nt][2]) * (xInv[1] * sq.x);
        const float p11 = pf8_i2f(p[nt][3]) * (xInv[1] * sp.y), q11 = pf8_i2f(q[nt][3]) * (xInv[1] * sq.y);
        Ta[ch * LDT + lr0] = __float2bfloat16(p00 * pf8_sigm(q00) * m0);
        Tb[ch * LDT + lr0] = __float2bfloat16(p01 * pf8_sigm(q01) * m0);
        Ta[ch * LDT + lr1] = __float2bfloat16(p10 * pf8_sigm(q10) * m1);
        Tb[ch * LDT + lr1] = __float2bfloat16(p11 * pf8_sigm(q11) * m1);
      }
      __syncthreads();
      if (ch0 < 8 && row0 + r8 < cs) {
        const size_t at = (size_t)(j * 8 + ch0) * cs + row0 + r8;
        *reinterpret_cast<uint4*>(aIn + at) = *reinterpret_cast<const uint4*>(Ta + ch0 * LDT + r8);
        *reinterpret_cast<uint4*>(bIn + at) = *reinterpret_cast<const uint4*>(Tb + ch0 * LDT + r8);
      }
    }
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)wOutPack; (void)t2; (void)pair; (void)mask;
  (void)inLnScale; (void)inLnOffset; (void)wInPack; (void)aIn; (void)bIn; (void)n; (void)np; (void)cs; (void)abLim;
  __trap();
#endif
}

// -----------------------------------------------------------------------------
// Kernel 2: toutGin80I8K — TriOut(incoming) + GridRow In (+bias), C=128 PAIR16
//   19.0 KB SMEM (4 CTAs/SM on sm_80/sm_86), 4 warps (128t), 0 B spills.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
toutGin80I8K(const __nv_bfloat16* __restrict__ prod,
             const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
             const uint8_t* __restrict__ wOutPack, const half* __restrict__ t2In, float* __restrict__ pair,
             const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
             const uint8_t* __restrict__ wGinPack, const half* __restrict__ WqRaw, const half* __restrict__ WbRaw,
             const float* __restrict__ qb,
             half* __restrict__ qkvgOut, half* __restrict__ biasOut,
             int n, int np, size_t cs, int heads, int biasStride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int C = 128, NQ = 512, WARPS = 4, R = 64, NTH = 128, LDP = R + 8;
  constexpr uint32_t ST_64 = 8192u; // 64 cols * 128 k * 1 B
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = pf8_sm(smem);
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t / (R / 8), r = (t % (R / 8)) * 8;
    size_t row = row0 + r;
    pf8_cp16(pf8_sm(Ps + c * LDP + r), prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  pf8_cpCommit();
  pf8_cpWait<0>();
  __syncthreads();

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
          for (int k = 0; k < 4; ++k) sum[j] += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e]);
        const float mean = reduce(sum) * (1.f / 128.f);
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e]) - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) * (1.f / 128.f);
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  uint32_t uMaxA = 0u, uMaxB = 0u;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase + 4));
    auto nA = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + ra]) - ma) * ia * sc + of; };
    auto nB = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + rb]) - mb) * ib * sc + of; };
    uMaxA = max(uMaxA, max(pf8_absBits(nA(0, sc0.x, of0.x)), pf8_absBits(nA(1, sc0.y, of0.y))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(2, sc0.z, of0.z)), pf8_absBits(nA(3, sc0.w, of0.w))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(4, sc1.x, of1.x)), pf8_absBits(nA(5, sc1.y, of1.y))));
    uMaxA = max(uMaxA, max(pf8_absBits(nA(6, sc1.z, of1.z)), pf8_absBits(nA(7, sc1.w, of1.w))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(0, sc0.x, of0.x)), pf8_absBits(nB(1, sc0.y, of0.y))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(2, sc0.z, of0.z)), pf8_absBits(nB(3, sc0.w, of0.w))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(4, sc1.x, of1.x)), pf8_absBits(nB(5, sc1.y, of1.y))));
    uMaxB = max(uMaxB, max(pf8_absBits(nB(6, sc1.z, of1.z)), pf8_absBits(nB(7, sc1.w, of1.w))));
  }
  uMaxA = pf8_quadMaxBits(uMaxA);
  uMaxB = pf8_quadMaxBits(uMaxB);
  const float mxA = __uint_as_float(uMaxA), mxB = __uint_as_float(uMaxB);
  const bool okA = (uMaxA > 0x0d800000u && uMaxA < 0x7f800000u);
  const bool okB = (uMaxB > 0x0d800000u && uMaxB < 0x7f800000u);
  const float qsA = okA ? (126.999f * pf8_rcp(mxA)) : 0.f;
  const float qsB = okB ? (126.999f * pf8_rcp(mxB)) : 0.f;
  float xInv[2] = {
    (uMaxA >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okA ? mxA * (1.f / 126.999f) : 0.f),
    (uMaxB >= 0x7f800000u) ? __int_as_float(0x7fc00000) : (okB ? mxB * (1.f / 126.999f) : 0.f)
  };
  uint32_t xa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int cBase = ks * 32 + tig * 8;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(cnScale + cBase + 4));
    const float4 of0 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase));
    const float4 of1 = __ldg(reinterpret_cast<const float4*>(cnOffset + cBase + 4));
    auto nA = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + ra]) - ma) * ia * sc + of; };
    auto nB = [&](int e, float sc, float of) { return (__bfloat162float(Ps[(cBase + e) * LDP + rb]) - mb) * ib * sc + of; };
    xa[ks][0] = okA ? pf8_packS8x4(nA(0, sc0.x, of0.x), nA(1, sc0.y, of0.y), nA(2, sc0.z, of0.z), nA(3, sc0.w, of0.w), qsA) : 0u;
    xa[ks][1] = okB ? pf8_packS8x4(nB(0, sc0.x, of0.x), nB(1, sc0.y, of0.y), nB(2, sc0.z, of0.z), nB(3, sc0.w, of0.w), qsB) : 0u;
    xa[ks][2] = okA ? pf8_packS8x4(nA(4, sc1.x, of1.x), nA(5, sc1.y, of1.y), nA(6, sc1.z, of1.z), nA(7, sc1.w, of1.w), qsA) : 0u;
    xa[ks][3] = okB ? pf8_packS8x4(nB(4, sc1.x, of1.x), nB(5, sc1.y, of1.y), nB(6, sc1.z, of1.z), nB(7, sc1.w, of1.w), qsB) : 0u;
  }
  __syncthreads();

  auto issue64 = [&](const uint8_t* src, int st) {
    const uint32_t dstBase = sb + (uint32_t)st * ST_64;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t off = (uint32_t)(it * 128 + tid) * 16u;
      pf8_cp16(dstBase + off, src + off, true);
    }
    pf8_cpCommit();
  };

  issue64(wOutPack, 0);
  issue64(wOutPack + ST_64, 1);

  size_t prIdx[2];
  bool live[2];
  const __nv_bfloat16* pr2[2];
  const half* gr2[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
    pr2[h] = reinterpret_cast<const __nv_bfloat16*>(pair) + (live[h] ? prIdx[h] : 0) * C + tig * 8;
    gr2[h] = t2In + (live[h] ? row : 0) * C + tig * 8;
  }

  const float* wOutSc = reinterpret_cast<const float*>(wOutPack + 16384);
  const int bRowL = (lane & 7) + ((lane >> 4) << 3), bC16L = (lane >> 3) & 1;
  const uint32_t bSwL = (uint32_t)pf8_sw32(bRowL, bC16L);

  uint32_t zNew[2][16];
  float sumZ[2] = { 0.f, 0.f };

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    uint4 pw[2][2], gw[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h][0] = *reinterpret_cast<const uint4*>(gr2[h] + hh * 64);
        gw[h][1] = *reinterpret_cast<const uint4*>(gr2[h] + hh * 64 + 32);
        pw[h][0] = *reinterpret_cast<const uint4*>(pr2[h] + hh * 64);
        pw[h][1] = *reinterpret_cast<const uint4*>(pr2[h] + hh * 64 + 32);
      }
    }
    if (hh == 0) { pf8_cpWait<1>(); __syncthreads(); }
    else         { pf8_cpWait<0>(); __syncthreads(); issue64(wGinPack, 0); } // stage 0 [0..8KB) FREE!

    const uint32_t wBase = sb + (uint32_t)hh * ST_64 + bSwL;
    int acc[8][4] = {};
    uint32_t fb[2][4];
    pf8_ldsm4(fb[0], wBase);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) pf8_ldsm4(fb[cur ^ 1], wBase + (uint32_t)(ks * 2048 + (n2 + 1) * 512));
        else if (ks + 1 < 4) pf8_ldsm4(fb[cur ^ 1], wBase + (uint32_t)((ks + 1) * 2048));
        pf8_mmaS8(acc[2 * n2],     xa[ks], fb[cur][0], fb[cur][1]);
        pf8_mmaS8(acc[2 * n2 + 1], xa[ks], fb[cur][2], fb[cur][3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int cBase = hh * 64 + h4 * 32 + tig * 8;
      const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase));
      const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase + 4));
      const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (!live[h]) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zNew[h][(hh * 2 + h4) * 4 + s] = 0u;
          continue;
        }
        const uint32_t ps[4] = { pw[h][h4].x, pw[h][h4].y, pw[h][h4].z, pw[h][h4].w };
        const uint32_t gs[4] = { gw[h][h4].x, gw[h][h4].y, gw[h][h4].z, gw[h][h4].w };
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
          float2 v = pf8_bf2f(ps[s]);
          const float ox = pf8_i2f(acc[h4 * 4 + s][2 * h])     * (xInv[h] * ws[2 * s]);
          const float oy = pf8_i2f(acc[h4 * 4 + s][2 * h + 1]) * (xInv[h] * ws[2 * s + 1]);
          v.x += ox * pf8_sigm(g2.x);
          v.y += oy * pf8_sigm(g2.y);
          o[s] = pf8_packBf2(v.x, v.y);
          zNew[h][(hh * 2 + h4) * 4 + s] = o[s];
          const float2 zf = pf8_bf2f(o[s]);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(const_cast<__nv_bfloat16*>(pr2[h]) + hh * 64 + h4 * 32) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

  pf8_lnQuantZNew(zNew, sumZ, live, gLnScale, gLnOffset, tig, xa, xInv);

  // Phase 2: GridRow QKVG (8 chunks of 64 cols, ZERO q4Transpose) + inline bias + branchless FP16-max detect
  const float* wQSc = reinterpret_cast<const float*>(wGinPack + 65536 + 2048);
  const float* wBSc = wQSc + NQ;
  uint32_t nfAcc = 0u;
  const bool anyLive = __any_sync(~0u, live[0] || live[1]);

  for (int j = 0; j < 8; ++j) {
    const int st = j & 1;
    pf8_cpWait<0>();
    __syncthreads();
    if (j + 1 < 8) issue64(wGinPack + (size_t)(j + 1) * ST_64, st ^ 1);
    else {
      const uint32_t dstB = sb + (uint32_t)(st ^ 1) * ST_64;
      pf8_cp16(dstB + (uint32_t)tid * 16u, wGinPack + 65536 + (size_t)tid * 16u, true);
      pf8_cpCommit();
    }
    const uint32_t wBase = sb + (uint32_t)st * ST_64 + bSwL;
    int acc[8][4] = {};
    uint32_t f[2][4];
    pf8_ldsm4(f[0], wBase);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) pf8_ldsm4(f[cur ^ 1], wBase + (uint32_t)(ks * 2048 + (n2 + 1) * 512));
        else if (ks + 1 < 4) pf8_ldsm4(f[cur ^ 1], wBase + (uint32_t)((ks + 1) * 2048));
        pf8_mmaS8(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        pf8_mmaS8(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (anyLive) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        const int col = j * 64 + h4 * 32 + tig * 8;
        const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wQSc + col));
        const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wQSc + col + 4));
        const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
        float qbv[8] = {};
        if (qb && j >= 6) {
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(qb + col - 384));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(qb + col - 384 + 4));
          qbv[0] = b0.x; qbv[1] = b0.y; qbv[2] = b0.z; qbv[3] = b0.w;
          qbv[4] = b1.x; qbv[5] = b1.y; qbv[6] = b1.z; qbv[7] = b1.w;
        }
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float ax = pf8_i2f(acc[h4 * 4 + s][0]) * (xInv[0] * ws[2 * s])     + qbv[2 * s];
          const float ay = pf8_i2f(acc[h4 * 4 + s][1]) * (xInv[0] * ws[2 * s + 1]) + qbv[2 * s + 1];
          const float bx = pf8_i2f(acc[h4 * 4 + s][2]) * (xInv[1] * ws[2 * s])     + qbv[2 * s];
          const float by = pf8_i2f(acc[h4 * 4 + s][3]) * (xInv[1] * ws[2 * s + 1]) + qbv[2 * s + 1];
          wA[s] = pf8_packH2(ax, ay);
          wB[s] = pf8_packH2(bx, by);
          if (live[0]) nfAcc |= pf8_h2NfBits(wA[s]);
          if (live[1]) nfAcc |= pf8_h2NfBits(wB[s]);
        }
        if (live[0]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }

  pf8_cpWait<0>();
  __syncthreads();
  const uint32_t wbBase = sb + bSwL; // st^1 when j==7 is 0!
  int bacc[2][4] = {};
  uint32_t fb[2][4];
  pf8_ldsm4(fb[0], wbBase);
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < 4) pf8_ldsm4(fb[cur ^ 1], wbBase + (uint32_t)((ks + 1) * 512));
      pf8_mmaS8(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < 4) pf8_ldsm4(fb[cur ^ 1], wbBase + (uint32_t)((ks + 1) * 512));
      pf8_mmaS8(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      pf8_mmaS8(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    const float2 bs = __ldg(reinterpret_cast<const float2*>(wBSc + h0));
    auto stB = [&](int h, float v0, float v1) {
      if (!live[h]) return;
      const unsigned pu = (unsigned)prIdx[h], pi = pu / nu, pj = pu - pi * nu;
      half* d0 = biasOut + ((size_t)h0 * nu + pi) * biasStride;
      const half hv0 = __float2half(v0 * PF8_LOG2E);
      d0[pj] = hv0;
      nfAcc |= pf8_h1NfBits(hv0) << 16;
      if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasOut + ((size_t)(h0 + 1) * nu + pi) * biasStride;
        const half hv1 = __float2half(v1 * PF8_LOG2E);
        d1[pj] = hv1;
        nfAcc |= pf8_h1NfBits(hv1) << 16;
        if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(0, pf8_i2f(bacc[nt][0]) * (xInv[0] * bs.x), pf8_i2f(bacc[nt][1]) * (xInv[0] * bs.y));
    stB(1, pf8_i2f(bacc[nt][2]) * (xInv[1] * bs.x), pf8_i2f(bacc[nt][3]) * (xInv[1] * bs.y));
  }
  if (__any_sync(~0u, (nfAcc & 0x80008000u) != 0u)) {
    __syncwarp();
    const unsigned pu0 = live[0] ? (unsigned)prIdx[0] : 0u, pu1 = live[1] ? (unsigned)prIdx[1] : 0u;
    const unsigned pi0 = pu0 / nu, pj0 = pu0 - pi0 * nu;
    const unsigned pi1 = pu1 / nu, pj1 = pu1 - pi1 * nu;
    pf8_fixupGinWarp(reinterpret_cast<const __nv_bfloat16*>(pair), gLnScale, gLnOffset,
                     WqRaw, WbRaw, qb, qkvgOut, biasOut, n, heads, biasStride, false,
                     prIdx[0], prIdx[1], prIdx[0], prIdx[1], pi0, pj0, pi1, pj1, live[0], live[1], lane);
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)wOutPack; (void)t2In; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)wGinPack; (void)WqRaw; (void)WbRaw; (void)qb;
  (void)qkvgOut; (void)biasOut; (void)n; (void)np; (void)cs; (void)heads; (void)biasStride;
  __trap();
#endif
}

// -----------------------------------------------------------------------------
// Kernel 3: goutGin80I8K — GridRow Out + GridCol In (+bias), 8x8 2D Tile, C=128
//   16.0 KB SMEM (5 CTAs/SM SMEM-wise, 4 reg-wise), 4 warps (128t), 0 Gs SMEM, 0 B spills.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
goutGin80I8K(const half* __restrict__ gatheredRow, const uint8_t* __restrict__ wOutPack, const float* __restrict__ obRow,
             float* __restrict__ pair,
             const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
             const uint8_t* __restrict__ wGinPack, const half* __restrict__ WqColRaw, const half* __restrict__ WbColRaw,
             const float* __restrict__ qbCol,
             half* __restrict__ qkvgCol, half* __restrict__ biasCol,
             int n, int heads, int biasStride, bool swapBias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int C = 128, NQ = 512;
  constexpr uint32_t ST_64 = 8192u;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = pf8_sm(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto ijOf = [&](int r, unsigned& iOut, unsigned& jOut) -> bool {
    iOut = blockIdx.y * 8u + (unsigned)(r >> 3);
    jOut = blockIdx.x * 8u + (unsigned)(r & 7);
    return iOut < nu && jOut < nu;
  };
  auto issue64 = [&](const uint8_t* src, int st) {
    const uint32_t dstBase = sb + (uint32_t)st * ST_64;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t off = (uint32_t)(it * 128 + tid) * 16u;
      pf8_cp16(dstBase + off, src + off, true);
    }
    pf8_cpCommit();
  };

  // Prefetch BOTH halves of WoutRow (16 KB total) overlapped with direct quad load+quant of gatheredRow!
  issue64(wOutPack, 0);
  issue64(wOutPack + ST_64, 1);

  unsigned pi[2], pj[2];
  bool live[2];
  size_t rowIdx[2], colIdx[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    live[h] = ijOf(warp * 16 + g + 8 * h, pi[h], pj[h]);
    rowIdx[h] = live[h] ? (size_t)pi[h] * nu + pj[h] : 0;
    colIdx[h] = live[h] ? (size_t)pj[h] * nu + pi[h] : 0;
  }

  // Zero-Gs-SMEM coalesced quad load & quantize of gatheredRow -> xa[4][4] in k_log128 order
  uint4 gv[2][4];
  uint32_t uMax[2] = { 0u, 0u };
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (live[h]) {
      const half* gp = gatheredRow + rowIdx[h] * C + tig * 8;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        gv[h][ks] = *reinterpret_cast<const uint4*>(gp + ks * 32);
        const uint32_t w[4] = { gv[h][ks].x, gv[h][ks].y, gv[h][ks].z, gv[h][ks].w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w[s]));
          uMax[h] = max(uMax[h], max(pf8_absBits(f.x), pf8_absBits(f.y)));
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) gv[h][ks] = make_uint4(0, 0, 0, 0);
    }
  }
  uMax[0] = pf8_quadMaxBits(uMax[0]);
  uMax[1] = pf8_quadMaxBits(uMax[1]);
  const float mx0 = __uint_as_float(uMax[0]), mx1 = __uint_as_float(uMax[1]);
  const bool ok0 = live[0] && (uMax[0] > 0x0d800000u && uMax[0] < 0x7f800000u);
  const bool ok1 = live[1] && (uMax[1] > 0x0d800000u && uMax[1] < 0x7f800000u);
  const float qs0 = ok0 ? (126.999f * pf8_rcp(mx0)) : 0.f;
  const float qs1 = ok1 ? (126.999f * pf8_rcp(mx1)) : 0.f;
  float xInv[2] = {
    !live[0] ? 0.f : (uMax[0] >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok0 ? mx0 * (1.f / 126.999f) : 0.f)),
    !live[1] ? 0.f : (uMax[1] >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok1 ? mx1 * (1.f / 126.999f) : 0.f))
  };
  uint32_t xa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].x));
    const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].y));
    const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].z));
    const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].w));
    const float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].x));
    const float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].y));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].z));
    const float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].w));
    xa[ks][0] = ok0 ? pf8_packS8x4(a0.x, a0.y, a1.x, a1.y, qs0) : 0u;
    xa[ks][1] = ok1 ? pf8_packS8x4(b0.x, b0.y, b1.x, b1.y, qs1) : 0u;
    xa[ks][2] = ok0 ? pf8_packS8x4(a2.x, a2.y, a3.x, a3.y, qs0) : 0u;
    xa[ks][3] = ok1 ? pf8_packS8x4(b2.x, b2.y, b3.x, b3.y, qs1) : 0u;
  }

  const float* wOutSc = reinterpret_cast<const float*>(wOutPack + 16384);
  const int bRowL = (lane & 7) + ((lane >> 4) << 3), bC16L = (lane >> 3) & 1;
  const uint32_t bSwL = (uint32_t)pf8_sw32(bRowL, bC16L);

  uint32_t zNew[2][16];
  float sumZ[2] = { 0.f, 0.f };

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    uint4 pw[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        const __nv_bfloat16* pr = reinterpret_cast<const __nv_bfloat16*>(pair) + rowIdx[h] * C + hh * 64 + tig * 8;
        pw[h][0] = *reinterpret_cast<const uint4*>(pr);
        pw[h][1] = *reinterpret_cast<const uint4*>(pr + 32);
      }
    }
    if (hh == 0) { pf8_cpWait<1>(); __syncthreads(); }
    else         { pf8_cpWait<0>(); __syncthreads(); issue64(wGinPack, 0); } // stage 0 [0..8KB) FREE!

    const uint32_t wBase = sb + (uint32_t)hh * ST_64 + bSwL;
    int acc[8][4] = {};
    uint32_t f[2][4];
    pf8_ldsm4(f[0], wBase);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) pf8_ldsm4(f[cur ^ 1], wBase + (uint32_t)(ks * 2048 + (n2 + 1) * 512));
        else if (ks + 1 < 4) pf8_ldsm4(f[cur ^ 1], wBase + (uint32_t)((ks + 1) * 2048));
        pf8_mmaS8(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        pf8_mmaS8(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int colOff = hh * 64 + h4 * 32 + tig * 8;
      const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wOutSc + colOff));
      const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wOutSc + colOff + 4));
      const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
      float ob[8] = {};
      if (obRow) {
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(obRow + colOff));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(obRow + colOff + 4));
        ob[0] = b0.x; ob[1] = b0.y; ob[2] = b0.z; ob[3] = b0.w;
        ob[4] = b1.x; ob[5] = b1.y; ob[6] = b1.z; ob[7] = b1.w;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (!live[h]) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zNew[h][(hh * 2 + h4) * 4 + s] = 0u;
          continue;
        }
        const uint32_t ps[4] = { pw[h][h4].x, pw[h][h4].y, pw[h][h4].z, pw[h][h4].w };
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 v = pf8_bf2f(ps[s]);
          const float ox = pf8_i2f(acc[h4 * 4 + s][2 * h])     * (xInv[h] * ws[2 * s])     + ob[2 * s];
          const float oy = pf8_i2f(acc[h4 * 4 + s][2 * h + 1]) * (xInv[h] * ws[2 * s + 1]) + ob[2 * s + 1];
          o[s] = pf8_packBf2(v.x + ox, v.y + oy);
          zNew[h][(hh * 2 + h4) * 4 + s] = o[s];
          const float2 zf = pf8_bf2f(o[s]);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(pair) + rowIdx[h] * C + colOff) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

  pf8_lnQuantZNew(zNew, sumZ, live, gLnScale, gLnOffset, tig, xa, xInv);

  // Phase 2: GridCol QKVG + inline bias + branchless FP16-max detect
  const float* wQSc = reinterpret_cast<const float*>(wGinPack + 65536 + 2048);
  const float* wBSc = wQSc + NQ;
  uint32_t nfAcc = 0u;
  const bool anyLive = __any_sync(~0u, live[0] || live[1]);

  for (int j = 0; j < 8; ++j) {
    const int st = j & 1;
    pf8_cpWait<0>();
    __syncthreads();
    if (j + 1 < 8) issue64(wGinPack + (size_t)(j + 1) * ST_64, st ^ 1);
    else {
      const uint32_t dstB = sb + (uint32_t)(st ^ 1) * ST_64;
      pf8_cp16(dstB + (uint32_t)tid * 16u, wGinPack + 65536 + (size_t)tid * 16u, true);
      pf8_cpCommit();
    }
    const uint32_t wBase = sb + (uint32_t)st * ST_64 + bSwL;
    int acc[8][4] = {};
    uint32_t f[2][4];
    pf8_ldsm4(f[0], wBase);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) pf8_ldsm4(f[cur ^ 1], wBase + (uint32_t)(ks * 2048 + (n2 + 1) * 512));
        else if (ks + 1 < 4) pf8_ldsm4(f[cur ^ 1], wBase + (uint32_t)((ks + 1) * 2048));
        pf8_mmaS8(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        pf8_mmaS8(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (anyLive) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        const int col = j * 64 + h4 * 32 + tig * 8;
        const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wQSc + col));
        const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wQSc + col + 4));
        const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
        float qbv[8] = {};
        if (qbCol && j >= 6) {
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(qbCol + col - 384));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(qbCol + col - 384 + 4));
          qbv[0] = b0.x; qbv[1] = b0.y; qbv[2] = b0.z; qbv[3] = b0.w;
          qbv[4] = b1.x; qbv[5] = b1.y; qbv[6] = b1.z; qbv[7] = b1.w;
        }
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float ax = pf8_i2f(acc[h4 * 4 + s][0]) * (xInv[0] * ws[2 * s])     + qbv[2 * s];
          const float ay = pf8_i2f(acc[h4 * 4 + s][1]) * (xInv[0] * ws[2 * s + 1]) + qbv[2 * s + 1];
          const float bx = pf8_i2f(acc[h4 * 4 + s][2]) * (xInv[1] * ws[2 * s])     + qbv[2 * s];
          const float by = pf8_i2f(acc[h4 * 4 + s][3]) * (xInv[1] * ws[2 * s + 1]) + qbv[2 * s + 1];
          wA[s] = pf8_packH2(ax, ay);
          wB[s] = pf8_packH2(bx, by);
          if (live[0]) nfAcc |= pf8_h2NfBits(wA[s]);
          if (live[1]) nfAcc |= pf8_h2NfBits(wB[s]);
        }
        if (live[0]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }

  pf8_cpWait<0>();
  __syncthreads();
  const uint32_t wbBase = sb + bSwL;
  int bacc[2][4] = {};
  uint32_t fb[2][4];
  pf8_ldsm4(fb[0], wbBase);
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < 4) pf8_ldsm4(fb[cur ^ 1], wbBase + (uint32_t)((ks + 1) * 512));
      pf8_mmaS8(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < 4) pf8_ldsm4(fb[cur ^ 1], wbBase + (uint32_t)((ks + 1) * 512));
      pf8_mmaS8(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      pf8_mmaS8(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    const float2 bs = __ldg(reinterpret_cast<const float2*>(wBSc + h0));
    auto stB = [&](int h, float v0, float v1) {
      if (!live[h]) return;
      const unsigned bi = swapBias ? pj[h] : pi[h], bj = swapBias ? pi[h] : pj[h];
      half* d0 = biasCol + ((size_t)h0 * nu + bi) * biasStride;
      const half hv0 = __float2half(v0 * PF8_LOG2E);
      d0[bj] = hv0;
      nfAcc |= pf8_h1NfBits(hv0) << 16;
      if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasCol + ((size_t)(h0 + 1) * nu + bi) * biasStride;
        const half hv1 = __float2half(v1 * PF8_LOG2E);
        d1[bj] = hv1;
        nfAcc |= pf8_h1NfBits(hv1) << 16;
        if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(0, pf8_i2f(bacc[nt][0]) * (xInv[0] * bs.x), pf8_i2f(bacc[nt][1]) * (xInv[0] * bs.y));
    stB(1, pf8_i2f(bacc[nt][2]) * (xInv[1] * bs.x), pf8_i2f(bacc[nt][3]) * (xInv[1] * bs.y));
  }
  if (__any_sync(~0u, (nfAcc & 0x80008000u) != 0u)) {
    __syncwarp();
    pf8_fixupGinWarp(reinterpret_cast<const __nv_bfloat16*>(pair), gLnScale, gLnOffset,
                     WqColRaw, WbColRaw, qbCol, qkvgCol, biasCol, n, heads, biasStride, swapBias,
                     rowIdx[0], rowIdx[1], colIdx[0], colIdx[1], pi[0], pj[0], pi[1], pj[1], live[0], live[1], lane);
  }
#else
  (void)gatheredRow; (void)wOutPack; (void)obRow; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)wGinPack; (void)WqColRaw; (void)WbColRaw; (void)qbCol;
  (void)qkvgCol; (void)biasCol; (void)n; (void)heads; (void)biasStride; (void)swapBias;
  __trap();
#endif
}

// -----------------------------------------------------------------------------
// Kernel 4: goutTrans80I8K — GridCol Out + PairTransition (SwiGLU), 8x8 2D Tile, C=128
//   41.25 KB SMEM (3 CTAs/SM on 164 KB sm_80, 2 on 100 KB sm_86), 4 warps (128t), 0 B spills.
//   Zero Gs SMEM, Zmid kept in SMEM [0..16KB), NC=64 3-stage ring [16KB..41.75KB), resident invW2.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
goutTrans80I8K(const half* __restrict__ gathered, const uint8_t* __restrict__ wOutPack, const float* __restrict__ ob,
               float* __restrict__ pair,
               const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
               const uint8_t* __restrict__ wTrPack, const half* __restrict__ W1Raw, const half* __restrict__ W2Raw,
               int n, size_t r0Chunk, size_t rowsChunk, int I) {
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_PAIRFUSE80_I8_SM89 && __CUDA_ARCH__ == 890))
  constexpr int C = 128;
  constexpr uint32_t ST_OUT = 8192u;
  constexpr uint32_t RING_OFF = 16384u;
  constexpr uint32_t INVW2_OFF = RING_OFF + 3u * TR_STG_BYTES; // 41,728 B
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = pf8_sm(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto idxOf = [&](int r, size_t& gIdx, size_t& pIdx) -> bool {
    const size_t rl = (size_t)blockIdx.y * 8 + (unsigned)(r >> 3);
    const unsigned j = blockIdx.x * 8u + (unsigned)(r & 7);
    if (rl >= rowsChunk || j >= nu) { gIdx = 0; pIdx = 0; return false; }
    gIdx = rl * nu + j;
    pIdx = (size_t)j * nu + (r0Chunk + rl);
    return true;
  };
  auto issueOut = [&](int hh) {
    const uint32_t dst = sb + RING_OFF + (uint32_t)hh * ST_OUT;
    const uint8_t* src = wOutPack + (size_t)hh * ST_OUT;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const uint32_t off = (uint32_t)(it * 128 + tid) * 16u;
      pf8_cp16(dst + off, src + off, true);
    }
    pf8_cpCommit();
  };

  // Prefetch BOTH halves of Wout into [16KB..32KB) + resident invW2[128] into [41728..42240)
  issueOut(0);
  issueOut(1);
  if (tid < 32) {
    pf8_cp16(sb + INVW2_OFF + (uint32_t)tid * 16u,
             wTrPack + (size_t)(I >> 6) * 3u * TR_STG_BYTES + (size_t)tid * 16u, true);
  }
  pf8_cpCommit();

  size_t gIdx[2], pIdx[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) live[h] = idxOf(warp * 16 + g + 8 * h, gIdx[h], pIdx[h]);

  // Direct quad load+quant of gathered -> xa[4][4] (ZERO Gs SMEM!)
  uint4 gv[2][4];
  uint32_t uMax[2] = { 0u, 0u };
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (live[h]) {
      const half* gp = gathered + gIdx[h] * C + tig * 8;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        gv[h][ks] = *reinterpret_cast<const uint4*>(gp + ks * 32);
        const uint32_t w[4] = { gv[h][ks].x, gv[h][ks].y, gv[h][ks].z, gv[h][ks].w };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w[s]));
          uMax[h] = max(uMax[h], max(pf8_absBits(f.x), pf8_absBits(f.y)));
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) gv[h][ks] = make_uint4(0, 0, 0, 0);
    }
  }
  uMax[0] = pf8_quadMaxBits(uMax[0]);
  uMax[1] = pf8_quadMaxBits(uMax[1]);
  const float mx0 = __uint_as_float(uMax[0]), mx1 = __uint_as_float(uMax[1]);
  const bool ok0 = live[0] && (uMax[0] > 0x0d800000u && uMax[0] < 0x7f800000u);
  const bool ok1 = live[1] && (uMax[1] > 0x0d800000u && uMax[1] < 0x7f800000u);
  const float qs0 = ok0 ? (126.999f * pf8_rcp(mx0)) : 0.f;
  const float qs1 = ok1 ? (126.999f * pf8_rcp(mx1)) : 0.f;
  float xInv[2] = {
    !live[0] ? 0.f : (uMax[0] >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok0 ? mx0 * (1.f / 126.999f) : 0.f)),
    !live[1] ? 0.f : (uMax[1] >= 0x7f800000u ? __int_as_float(0x7fc00000) : (ok1 ? mx1 * (1.f / 126.999f) : 0.f))
  };
  uint32_t xa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].x));
    const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].y));
    const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].z));
    const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&gv[0][ks].w));
    const float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].x));
    const float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].y));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].z));
    const float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&gv[1][ks].w));
    xa[ks][0] = ok0 ? pf8_packS8x4(a0.x, a0.y, a1.x, a1.y, qs0) : 0u;
    xa[ks][1] = ok1 ? pf8_packS8x4(b0.x, b0.y, b1.x, b1.y, qs1) : 0u;
    xa[ks][2] = ok0 ? pf8_packS8x4(a2.x, a2.y, a3.x, a3.y, qs0) : 0u;
    xa[ks][3] = ok1 ? pf8_packS8x4(b2.x, b2.y, b3.x, b3.y, qs1) : 0u;
  }

  __nv_bfloat16* Zmid = reinterpret_cast<__nv_bfloat16*>(smem); // [0..16KB)
  const float* wOutSc = reinterpret_cast<const float*>(wOutPack + 16384);
  const int bRowL = (lane & 7) + ((lane >> 4) << 3), bC16L = (lane >> 3) & 1;
  const uint32_t bSwL = (uint32_t)pf8_sw32(bRowL, bC16L);

  uint32_t zReg[2][16];
  float sumZ[2] = { 0.f, 0.f };

  pf8_cpWait<0>();
  __syncthreads();

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    uint4 pw[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        const __nv_bfloat16* pr = reinterpret_cast<const __nv_bfloat16*>(pair) + pIdx[h] * C + hh * 64 + tig * 8;
        pw[h][0] = *reinterpret_cast<const uint4*>(pr);
        pw[h][1] = *reinterpret_cast<const uint4*>(pr + 32);
      }
    }
    const uint32_t wBase = sb + RING_OFF + (uint32_t)hh * ST_OUT + bSwL;
    int acc[8][4] = {};
    uint32_t f[2][4];
    pf8_ldsm4(f[0], wBase);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) pf8_ldsm4(f[cur ^ 1], wBase + (uint32_t)(ks * 2048 + (n2 + 1) * 512));
        else if (ks + 1 < 4) pf8_ldsm4(f[cur ^ 1], wBase + (uint32_t)((ks + 1) * 2048));
        pf8_mmaS8(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        pf8_mmaS8(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int cBase = hh * 64 + h4 * 32 + tig * 8;
      const float4 ws0 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase));
      const float4 ws1 = __ldg(reinterpret_cast<const float4*>(wOutSc + cBase + 4));
      const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
      float obv[8] = {};
      if (ob) {
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(ob + cBase));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(ob + cBase + 4));
        obv[0] = b0.x; obv[1] = b0.y; obv[2] = b0.z; obv[3] = b0.w;
        obv[4] = b1.x; obv[5] = b1.y; obv[6] = b1.z; obv[7] = b1.w;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (!live[h]) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zReg[h][(hh * 2 + h4) * 4 + s] = 0u;
          continue;
        }
        const uint32_t ps[4] = { pw[h][h4].x, pw[h][h4].y, pw[h][h4].z, pw[h][h4].w };
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float2 v = pf8_bf2f(ps[s]);
          const float ox = pf8_i2f(acc[h4 * 4 + s][2 * h])     * (xInv[h] * ws[2 * s])     + obv[2 * s];
          const float oy = pf8_i2f(acc[h4 * 4 + s][2 * h + 1]) * (xInv[h] * ws[2 * s + 1]) + obv[2 * s + 1];
          o[s] = pf8_packBf2(v.x + ox, v.y + oy);
          zReg[h][(hh * 2 + h4) * 4 + s] = o[s];
          const float2 zf = pf8_bf2f(o[s]);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(Zmid + pf8_sw128(warp * 16 + g + 8 * h, cBase)) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }
  __syncthreads(); // Wout [16KB..32KB) is now FREE for 3-stage Transition ring!

  // Zero-shuffle in-register LN + dynamic int8 quant -> xa[4][4], xInv[2]
  pf8_lnQuantZNew(zReg, sumZ, live, lnScale, lnOffset, tig, xa, xInv);

  // Recompute pIdx/live right before needSafe/epilogue (never kept live across Phase 2 -> 0 B spills, STL=0, LDL=0!)
  const bool needSafe = __syncthreads_or(!(xInv[0] < 1024.f) || !(xInv[1] < 1024.f));
  if (needSafe) {
    size_t g0, g1, p0, p1;
    const bool l0 = idxOf(warp * 16 + g, g0, p0);
    const bool l1 = idxOf(warp * 16 + g + 8, g1, p1);
    pf8_fixupTransWarp(Zmid, lnScale, lnOffset, W1Raw, W2Raw,
                       reinterpret_cast<__nv_bfloat16*>(pair), p0, p1, l0, l1, warp, lane, I);
    return;
  }

  // Phase 2: Fast NC=64 SwiGLU + W2 via IMMA.16832 (invW2 applied once in epilogue!)
  const int chunks = I >> 6;
  const int totalStgs = chunks * 3;
  const uint8_t* wTrCur = wTrPack + (size_t)tid * 16u;
  auto issueNextTr = [&](int ringSlot) {
    const uint32_t dst = sb + RING_OFF + (uint32_t)ringSlot * TR_STG_BYTES + (uint32_t)tid * 16u;
    pf8_cp16(dst,         wTrCur,         true);
    pf8_cp16(dst + 2048u, wTrCur + 2048u, true);
    pf8_cp16(dst + 4096u, wTrCur + 4096u, true);
    pf8_cp16(dst + 6144u, wTrCur + 6144u, true);
    if (tid < 16) pf8_cp16(dst + 8192u, wTrCur + 8192u, true);
    pf8_cpCommit();
    wTrCur += TR_STG_BYTES;
  };
  issueNextTr(0);
  if (totalStgs > 1) issueNextTr(1);

  float acc[16][4] = {};
  for (int mc = 0; mc < chunks; ++mc) {
    uint32_t h0A[4], h0B[4], h1A[4], h1B[4];
    uint32_t uMaxH0 = 0u, uMaxH1 = 0u;

    // sub = 0 (ring slot 0): W1a[0..31], W1b[0..31] -> h0A[4], h0B[4]
    {
      const int stgIdx = mc * 3;
      pf8_cpWait<1>();
      __syncthreads();
      if (stgIdx + 2 < totalStgs) issueNextTr(2);
      const uint32_t base = sb + RING_OFF;
      const float* invPtr = reinterpret_cast<const float*>(smem + RING_OFF + 8192u);
      const int bR = (lane & 7) + ((lane >> 4) << 3), bC = (lane >> 3) & 1;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t rOff = base + (uint32_t)(nt * 16 * 128);
        int ha[4], hb[4];
        uint32_t f0[4], f1[4];
        pf8_ldsm4(f0, rOff + (uint32_t)pf8_sw128b(bR, bC));
        pf8_ldsm4(f1, rOff + (uint32_t)pf8_sw128b(bR, 2 + bC));
        pf8_mmaS8_0(ha, xa[0], f0[0], f0[1]);
        pf8_mmaS8_0(hb, xa[0], f0[2], f0[3]);
        pf8_ldsm4(f0, rOff + (uint32_t)pf8_sw128b(bR, 4 + bC));
        pf8_mmaS8(ha, xa[1], f1[0], f1[1]);
        pf8_mmaS8(hb, xa[1], f1[2], f1[3]);
        pf8_ldsm4(f1, rOff + (uint32_t)pf8_sw128b(bR, 6 + bC));
        pf8_mmaS8(ha, xa[2], f0[0], f0[1]);
        pf8_mmaS8(hb, xa[2], f0[2], f0[3]);
        pf8_mmaS8(ha, xa[3], f1[0], f1[1]);
        pf8_mmaS8(hb, xa[3], f1[2], f1[3]);
        const float2 sa = *reinterpret_cast<const float2*>(invPtr + nt * 16 + tig * 2);
        const float2 sb_ = *reinterpret_cast<const float2*>(invPtr + nt * 16 + 8 + tig * 2);
        const float a0 = pf8_siluHalf(pf8_i2f(ha[0]) * (xInv[0] * sa.x)) * (pf8_i2f(hb[0]) * (xInv[0] * sb_.x));
        const float a1 = pf8_siluHalf(pf8_i2f(ha[1]) * (xInv[0] * sa.y)) * (pf8_i2f(hb[1]) * (xInv[0] * sb_.y));
        const float b0 = pf8_siluHalf(pf8_i2f(ha[2]) * (xInv[1] * sa.x)) * (pf8_i2f(hb[2]) * (xInv[1] * sb_.x));
        const float b1 = pf8_siluHalf(pf8_i2f(ha[3]) * (xInv[1] * sa.y)) * (pf8_i2f(hb[3]) * (xInv[1] * sb_.y));
        h0A[nt] = pf8_packBf2(a0, a1);
        h0B[nt] = pf8_packBf2(b0, b1);
        uMaxH0 = max(uMaxH0, max(pf8_absBits(a0), pf8_absBits(a1)));
        uMaxH1 = max(uMaxH1, max(pf8_absBits(b0), pf8_absBits(b1)));
        asm volatile("" : "+r"(h0A[nt]), "+r"(h0B[nt]), "+r"(uMaxH0), "+r"(uMaxH1));
      }
    }

    // sub = 1 (ring slot 1): W1a[32..63], W1b[32..63] -> h1A[4], h1B[4]
    {
      const int stgIdx = mc * 3 + 1;
      pf8_cpWait<1>();
      __syncthreads();
      if (stgIdx + 2 < totalStgs) issueNextTr(0);
      const uint32_t base = sb + RING_OFF + TR_STG_BYTES;
      const float* invPtr = reinterpret_cast<const float*>(smem + RING_OFF + TR_STG_BYTES + 8192u);
      const int bR = (lane & 7) + ((lane >> 4) << 3), bC = (lane >> 3) & 1;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t rOff = base + (uint32_t)(nt * 16 * 128);
        int ha[4], hb[4];
        uint32_t f0[4], f1[4];
        pf8_ldsm4(f0, rOff + (uint32_t)pf8_sw128b(bR, bC));
        pf8_ldsm4(f1, rOff + (uint32_t)pf8_sw128b(bR, 2 + bC));
        pf8_mmaS8_0(ha, xa[0], f0[0], f0[1]);
        pf8_mmaS8_0(hb, xa[0], f0[2], f0[3]);
        pf8_ldsm4(f0, rOff + (uint32_t)pf8_sw128b(bR, 4 + bC));
        pf8_mmaS8(ha, xa[1], f1[0], f1[1]);
        pf8_mmaS8(hb, xa[1], f1[2], f1[3]);
        pf8_ldsm4(f1, rOff + (uint32_t)pf8_sw128b(bR, 6 + bC));
        pf8_mmaS8(ha, xa[2], f0[0], f0[1]);
        pf8_mmaS8(hb, xa[2], f0[2], f0[3]);
        pf8_mmaS8(ha, xa[3], f1[0], f1[1]);
        pf8_mmaS8(hb, xa[3], f1[2], f1[3]);
        const float2 sa = *reinterpret_cast<const float2*>(invPtr + nt * 16 + tig * 2);
        const float2 sb_ = *reinterpret_cast<const float2*>(invPtr + nt * 16 + 8 + tig * 2);
        const float a0 = pf8_siluHalf(pf8_i2f(ha[0]) * (xInv[0] * sa.x)) * (pf8_i2f(hb[0]) * (xInv[0] * sb_.x));
        const float a1 = pf8_siluHalf(pf8_i2f(ha[1]) * (xInv[0] * sa.y)) * (pf8_i2f(hb[1]) * (xInv[0] * sb_.y));
        const float b0 = pf8_siluHalf(pf8_i2f(ha[2]) * (xInv[1] * sa.x)) * (pf8_i2f(hb[2]) * (xInv[1] * sb_.x));
        const float b1 = pf8_siluHalf(pf8_i2f(ha[3]) * (xInv[1] * sa.y)) * (pf8_i2f(hb[3]) * (xInv[1] * sb_.y));
        h1A[nt] = pf8_packBf2(a0, a1);
        h1B[nt] = pf8_packBf2(b0, b1);
        uMaxH0 = max(uMaxH0, max(pf8_absBits(a0), pf8_absBits(a1)));
        uMaxH1 = max(uMaxH1, max(pf8_absBits(b0), pf8_absBits(b1)));
        asm volatile("" : "+r"(h1A[nt]), "+r"(h1B[nt]), "+r"(uMaxH0), "+r"(uMaxH1));
      }
    }

    // Dynamic per-row-per-64 quantization of h -> hh[2][4] directly in kperm32_w2 order!
    uMaxH0 = pf8_quadMaxBits(uMaxH0);
    uMaxH1 = pf8_quadMaxBits(uMaxH1);
    const float mxH0 = __uint_as_float(uMaxH0), mxH1 = __uint_as_float(uMaxH1);
    const bool okH0 = (uMaxH0 > 0x0d800000u && uMaxH0 < 0x7f800000u);
    const bool okH1 = (uMaxH1 > 0x0d800000u && uMaxH1 < 0x7f800000u);
    const float qsH0 = okH0 ? (126.999f * pf8_rcp(mxH0)) : 0.f;
    const float qsH1 = okH1 ? (126.999f * pf8_rcp(mxH1)) : 0.f;
    const float invH0 = okH0 ? mxH0 * (1.f / 126.999f) : 0.f;
    const float invH1 = okH1 ? mxH1 * (1.f / 126.999f) : 0.f;

    const float2 f00 = pf8_bf2f(h0A[0]), f01 = pf8_bf2f(h0A[1]), f02 = pf8_bf2f(h0A[2]), f03 = pf8_bf2f(h0A[3]);
    const float2 g00 = pf8_bf2f(h0B[0]), g01 = pf8_bf2f(h0B[1]), g02 = pf8_bf2f(h0B[2]), g03 = pf8_bf2f(h0B[3]);
    const float2 f10 = pf8_bf2f(h1A[0]), f11 = pf8_bf2f(h1A[1]), f12 = pf8_bf2f(h1A[2]), f13 = pf8_bf2f(h1A[3]);
    const float2 g10 = pf8_bf2f(h1B[0]), g11 = pf8_bf2f(h1B[1]), g12 = pf8_bf2f(h1B[2]), g13 = pf8_bf2f(h1B[3]);
    uint32_t hh[2][4];
    hh[0][0] = okH0 ? pf8_packS8x4(f00.x, f00.y, f01.x, f01.y, qsH0) : 0u;
    hh[0][1] = okH1 ? pf8_packS8x4(g00.x, g00.y, g01.x, g01.y, qsH1) : 0u;
    hh[0][2] = okH0 ? pf8_packS8x4(f02.x, f02.y, f03.x, f03.y, qsH0) : 0u;
    hh[0][3] = okH1 ? pf8_packS8x4(g02.x, g02.y, g03.x, g03.y, qsH1) : 0u;
    hh[1][0] = okH0 ? pf8_packS8x4(f10.x, f10.y, f11.x, f11.y, qsH0) : 0u;
    hh[1][1] = okH1 ? pf8_packS8x4(g10.x, g10.y, g11.x, g11.y, qsH1) : 0u;
    hh[1][2] = okH0 ? pf8_packS8x4(f12.x, f12.y, f13.x, f13.y, qsH0) : 0u;
    hh[1][3] = okH1 ? pf8_packS8x4(g12.x, g12.y, g13.x, g13.y, qsH1) : 0u;

    // w2 (ring slot 2): 64 -> 128 via IMMA.16832
    {
      const int stgIdx = mc * 3 + 2;
      if (stgIdx + 1 < totalStgs) pf8_cpWait<1>(); else pf8_cpWait<0>();
      __syncthreads();
      if (stgIdx + 2 < totalStgs) issueNextTr(1);
      const uint32_t base = sb + RING_OFF + 2u * TR_STG_BYTES;
      const int bR = (lane & 7) + ((lane >> 4) << 3), bC = (lane >> 3) & 1;
      const uint32_t w2Sw0 = (uint32_t)pf8_sw64b(bR, bC);
      const uint32_t w2Sw1 = (uint32_t)pf8_sw64b(bR, 2 + bC);
      uint32_t f0[4], f1[4];
      pf8_ldsm4(f0, base + w2Sw0);
#pragma unroll
      for (int et = 0; et < 16; et += 2) {
        const uint32_t rOff = (uint32_t)(et * 8 * 64);
        pf8_ldsm4(f1, base + rOff + w2Sw1);
        int d0[4], d1[4];
        pf8_mmaS8_0(d0, hh[0], f0[0], f0[1]);
        pf8_mmaS8_0(d1, hh[0], f0[2], f0[3]);
        if (et + 2 < 16) pf8_ldsm4(f0, base + (uint32_t)((et + 2) * 8 * 64) + w2Sw0);
        pf8_mmaS8(d0, hh[1], f1[0], f1[1]);
        pf8_mmaS8(d1, hh[1], f1[2], f1[3]);
        acc[et][0]     = fmaf(pf8_i2f(d0[0]), invH0, acc[et][0]);
        acc[et][1]     = fmaf(pf8_i2f(d0[1]), invH0, acc[et][1]);
        acc[et][2]     = fmaf(pf8_i2f(d0[2]), invH1, acc[et][2]);
        acc[et][3]     = fmaf(pf8_i2f(d0[3]), invH1, acc[et][3]);
        acc[et + 1][0] = fmaf(pf8_i2f(d1[0]), invH0, acc[et + 1][0]);
        acc[et + 1][1] = fmaf(pf8_i2f(d1[1]), invH0, acc[et + 1][1]);
        acc[et + 1][2] = fmaf(pf8_i2f(d1[2]), invH1, acc[et + 1][2]);
        acc[et + 1][3] = fmaf(pf8_i2f(d1[3]), invH1, acc[et + 1][3]);
        asm volatile("" : "+f"(acc[et][0]), "+f"(acc[et][1]), "+f"(acc[et][2]), "+f"(acc[et][3]));
      }
    }
  }

  // Epilogue: recompute pIdx/live via fresh %tid.x (prevents predicate CSE across Phase 2 -> 0 B spills, STL=0, LDL=0!)
  int eTid;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(eTid));
  const int eWarp = eTid >> 5, eLane = eTid & 31, eG = eLane >> 2, eTig = eLane & 3;
  size_t eg0, eg1, epIdx[2];
  bool eLive[2];
  eLive[0] = idxOf(eWarp * 16 + eG, eg0, epIdx[0]);
  eLive[1] = idxOf(eWarp * 16 + eG + 8, eg1, epIdx[1]);
  const float* invW2 = reinterpret_cast<const float*>(smem + INVW2_OFF);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + eTig * 8;
    const float4 ws0 = *reinterpret_cast<const float4*>(invW2 + cBase);
    const float4 ws1 = *reinterpret_cast<const float4*>(invW2 + cBase + 4);
    const float ws[8] = { ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w };
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (!eLive[h]) continue;
      const uint4 zm = *reinterpret_cast<const uint4*>(Zmid + pf8_sw128(eWarp * 16 + eG + 8 * h, cBase));
      const uint32_t zs[4] = { zm.x, zm.y, zm.z, zm.w };
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 z = pf8_bf2f(zs[s]);
        o[s] = pf8_packBf2(fmaf(acc[nC * 4 + s][2 * h],     ws[2 * s],     z.x),
                           fmaf(acc[nC * 4 + s][2 * h + 1], ws[2 * s + 1], z.y));
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(pair) + epIdx[h] * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
#else
  (void)gathered; (void)wOutPack; (void)ob; (void)pair;
  (void)lnScale; (void)lnOffset; (void)wTrPack; (void)W1Raw; (void)W2Raw;
  (void)n; (void)r0Chunk; (void)rowsChunk; (void)I;
  __trap();
#endif
}

// -----------------------------------------------------------------------------
// Host cache & AF3 integration (compiled only inside AF3)
// -----------------------------------------------------------------------------
#ifndef LF_PAIRFUSE80_I8_STANDALONE

inline bool MODEL_ON = false;
inline bool enabled() {
#if (LF_PAIRFUSE80_I8 || LF_PAIRFUSE80_I8_SM89) && !LF_REG_STAGES && !LF_PAIR_FP16
  const int cc = ccOf();
  const bool sm80Ok = LF_PAIRFUSE80_I8 && cc >= 80 && cc < 89 && int8Asked();
  const bool sm89Ok = LF_PAIRFUSE80_I8_SM89 && cc == 89 && fp8Tensor() && !lfmath::allowApprox();
  return MODEL_ON && (sm80Ok || sm89Ok) && bf16Kernels() && PAIR16;
#else
  return false;
#endif
}

template <class Kern>
inline bool ptxReady(Kern k, int minPtx = 80) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return false; }
  return a.ptxVersion >= minPtx;
}

struct TransPackEntry {
  const uint8_t* wout = nullptr;
  const uint8_t* wtr  = nullptr;
};

inline bool allocHeldPack(uint8_t*& p, size_t bytes, bool& fromPool) {
  p = nullptr;
  fromPool = false;
  ++MEM_GEN;
  cudaError_t e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  if (e != cudaSuccess) {
    cudaGetLastError();
    trimPool();
    e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  }
  if (e == cudaSuccess) { fromPool = true; return true; }
  cudaGetLastError();
  if (keptMalloc(&p, bytes) == cudaSuccess) { fromPool = false; return true; }
  cudaGetLastError();
  p = nullptr;
  return false;
}

struct PackCache {
  uint8_t* transSlab = nullptr;
  size_t   transBytes = 0;
  bool     transFromPool = false;
  std::map<std::tuple<const half*, const half*, const half*, int>, TransPackEntry> trans;
  int transPtx = 0;
#if LF_PAIRFUSE80_I8_TIN || LF_PAIRFUSE80_I8_GIN || LF_PAIRFUSE80_I8_GOUT_GIN
  std::map<const half*, uint8_t*> woutTin;
  std::map<const half*, uint8_t*> wtin;
  std::map<const half*, uint8_t*> woutTGin;
  std::map<std::tuple<const half*, const half*, int>, uint8_t*> wginTGin;
  std::map<const half*, uint8_t*> woutGGin;
  std::map<std::tuple<const half*, const half*, int>, uint8_t*> wginGGin;
#endif
  bool hooked = false;

  void evictTrans() {
    if (transSlab) {
      if (transFromPool) {
        CK(cudaFreeAsync(transSlab, STREAM));
        CK(cudaStreamSynchronize(STREAM));
      } else {
        CK(lfDeviceSynchronize());
        CK(lfFree(transSlab));
      }
      transSlab = nullptr;
      ++MEM_GEN;
    }
    transBytes = 0;
    transFromPool = false;
    trans.clear();
  }

#if LF_PAIRFUSE80_I8_TIN || LF_PAIRFUSE80_I8_GIN || LF_PAIRFUSE80_I8_GOUT_GIN
  template <class M1, class M2>
  void evictOptPair(M1& m1, M2& m2) {
    if (m1.empty() && m2.empty()) return;
    CK(lfDeviceSynchronize());
    for (auto& kv : m1) if (kv.second) CK(lfFree(kv.second));
    for (auto& kv : m2) if (kv.second) CK(lfFree(kv.second));
    m1.clear();
    m2.clear();
    ++MEM_GEN;
  }
  void evictOpt() {
    evictOptPair(woutTin, wtin);
    evictOptPair(woutTGin, wginTGin);
    evictOptPair(woutGGin, wginGGin);
  }
#endif

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] {
      evictTrans();
      transPtx = 0;
#if LF_PAIRFUSE80_I8_TIN || LF_PAIRFUSE80_I8_GIN || LF_PAIRFUSE80_I8_GOUT_GIN
      evictOpt();
#endif
    });
    hooked = true;
  }
};
inline LF_TLS PackCache CACHE;

// Upfront all-or-nothing admission for goutTrans80I8K Wout + Wtr packs across all eligible C=128 blocks.
// Asks ONE question per trunk via lever("pf80.goutTransI8", extra) — counting any already-resident slab
// as held so a warm server matches a cold process identically, and evicting the slab (with ++MEM_GEN)
// whenever the lever declines. Allocates ONE contiguous heldPool() slab (aligned with #586's resident
// cache accounting, with non-fatal keptMalloc fallback) and packs all eligible blocks upfront outside
// capture, holding one uniform decision across every block, eager pass, CUDA graph capture, and replay.
inline bool admitGoutTrans() {
#if (LF_PAIRFUSE80_I8 || LF_PAIRFUSE80_I8_SM89) && LF_PAIRFUSE80_I8_TRANS && !LF_REG_STAGES
  CACHE.ensureHook();
  const int needPtx = (ccOf() == 89) ? 89 : 80;
  if (CACHE.transPtx == 0) {
    if (capturingNow()) return false;
    CACHE.transPtx = ptxReady(goutTrans80I8K, needPtx) ? needPtx : -1;
  }
  if (CACHE.transPtx < needPtx) return false;
  auto lit = LEVERS.find("pf80.goutTransI8");
  if (lit != LEVERS.end() && lit->second.decided)
    return lit->second.taken && CACHE.transSlab != nullptr;
  if (capturingNow()) return false;

  auto isWarmHalf = [](const std::string& k) -> bool {
    if (WH.count(k)) return true;
    auto it = M.index.find(k);
    if (it == M.index.end()) return false;
    const Entry& e = it->second;
    if (e.seg < 0 || e.seg >= (int)M.segs.size()) return false;
    const Segment& s = M.segs[e.seg];
    const auto& hm = s.halfMirrors;
    auto mit = hm.find(halfGroup(k));
    if (mit == hm.end() || mit->second == nullptr) return false;
    auto wfit = WF.find(k);
    if (wfit != WF.end()) {
      if (!s.device || e.devOffset == Model::DROPPED || wfit->second != s.device + e.devOffset)
        return false;
    }
    return true;
  };

  struct BlockSpec {
    const half* Wout = nullptr;
    const half* W1   = nullptr;
    const half* W2   = nullptr;
    int I = 0;
  };
  std::vector<BlockSpec> specs;
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kSuffix = ".pairTransition.transition1";
  for (const auto& kv : M.index) {
    const std::string& name = kv.first;
    if (kv.second.kind != 't' || kv.second.devOffset == Model::DROPPED || name.size() <= kSuffix.size()) continue;
    if (name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) continue;
    const std::string B = name.substr(0, name.size() - kSuffix.size());
    if (msaFree && B.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    const std::string a2 = B + ".pairAttention2";
    const std::string trP = B + ".pairTransition";
    const std::string woutName = a2 + ".outputProjection";
    const std::string w2Name = trP + ".transition2";
    if (!hasW(woutName) || !hasW(w2Name)) continue;
    if (lenW(woutName) != (size_t)C128 * C128) continue;
    const size_t w1Len = lenW(name);
    if (w1Len == 0 || (w1Len % (2 * (size_t)C128)) != 0) continue;
    const int I = (int)(w1Len / (2 * (size_t)C128));
    if (I <= 0 || (I & 63) != 0) continue;
    if (lenW(w2Name) != (size_t)I * C128) continue;
    if (isDeadGridAttention(a2) || isDeadTransition(trP)) continue;
    // All-or-none: if any eligible C=128 block has a cold half mirror, decline uniformly
    // instead of triggering a cold segmentHalf() allocation or running a mixed INT8/FP16 trunk.
    if (!isWarmHalf(woutName) || !isWarmHalf(name) || !isWarmHalf(w2Name)) {
      CACHE.evictTrans();
      LEVERS["pf80.goutTransI8"].decided = true;
      LEVERS["pf80.goutTransI8"].taken = false;
      if (LEVERS["pf80.goutTransI8"].phase.empty()) LEVERS["pf80.goutTransI8"].phase = MEM_PHASE;
      return false;
    }
    const half* Wout = Wh(woutName);
    const half* W1   = Wh(name);
    const half* W2   = Wh(w2Name);
    if (!Wout || !W1 || !W2) {
      CACHE.evictTrans();
      LEVERS["pf80.goutTransI8"].decided = true;
      LEVERS["pf80.goutTransI8"].taken = false;
      if (LEVERS["pf80.goutTransI8"].phase.empty()) LEVERS["pf80.goutTransI8"].phase = MEM_PHASE;
      return false;
    }
    specs.push_back({ Wout, W1, W2, I });
  }
  if (specs.empty()) {
    CACHE.evictTrans();
    LEVERS["pf80.goutTransI8"].decided = true;
    LEVERS["pf80.goutTransI8"].taken = false;
    if (LEVERS["pf80.goutTransI8"].phase.empty()) LEVERS["pf80.goutTransI8"].phase = MEM_PHASE;
    return false;
  }

  size_t totalBytes = 0;
  for (const auto& s : specs) totalBytes += WOUT_PACKED_BYTES + transPackedBytes(s.I);
  const size_t heldBytes = CACHE.transSlab ? CACHE.transBytes : 0;
  const size_t extra = totalBytes > heldBytes ? totalBytes - heldBytes : 0;
  if (!lever("pf80.goutTransI8", extra)) {
    CACHE.evictTrans();
    return false;
  }

  bool reuse = (CACHE.transSlab != nullptr && CACHE.transBytes == totalBytes && CACHE.trans.size() == specs.size());
  if (reuse) {
    for (const auto& s : specs) {
      if (!CACHE.trans.count(std::make_tuple(s.Wout, s.W1, s.W2, s.I))) { reuse = false; break; }
    }
  }
  if (reuse) return true;

  CACHE.evictTrans();
  uint8_t* slab = nullptr;
  bool fromPool = false;
  if (!allocHeldPack(slab, totalBytes, fromPool)) {
    LEVERS["pf80.goutTransI8"].decided = true;
    LEVERS["pf80.goutTransI8"].taken = false;
    return false;
  }

  size_t off = 0;
  for (const auto& s : specs) {
    uint8_t* dOut = slab + off; off += WOUT_PACKED_BYTES;
    uint8_t* dTr  = slab + off; off += transPackedBytes(s.I);
    packWoutI8K<<<128, 128, 0, STREAM>>>(s.Wout, dOut);
    packTransW1I8K<<<(unsigned)(2 * s.I), 128, 0, STREAM>>>(s.W1, dTr, s.I);
    packTransW2I8K<<<128, 128, 0, STREAM>>>(s.W2, dTr, s.I);
    CACHE.trans[std::make_tuple(s.Wout, s.W1, s.W2, s.I)] = { dOut, dTr };
  }
  CACHE.transSlab = slab;
  CACHE.transBytes = totalBytes;
  CACHE.transFromPool = fromPool;
  return true;
#else
  return false;
#endif
}

#if LF_PAIRFUSE80_I8_TIN || LF_PAIRFUSE80_I8_GIN || LF_PAIRFUSE80_I8_GOUT_GIN
inline size_t countC128OptBlocks() {
  size_t cnt = 0;
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kSuffix = ".pairTransition.transition1";
  for (const auto& kv : M.index) {
    const std::string& name = kv.first;
    if (kv.second.kind != 't' || kv.second.devOffset == Model::DROPPED || name.size() <= kSuffix.size()) continue;
    if (name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) continue;
    const std::string B = name.substr(0, name.size() - kSuffix.size());
    if (msaFree && B.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    const std::string woutName = B + ".pairAttention2.outputProjection";
    if (hasW(woutName) && lenW(woutName) == (size_t)C128 * C128) ++cnt;
  }
  return cnt;
}

template <class M1, class K1, class M2, class K2>
inline bool admitOptionalLever(const char* leverName, M1& map1, const K1& key1, size_t bytes1,
                               M2& map2, const K2& key2, size_t bytes2) {
  auto lit = LEVERS.find(leverName);
  if (lit != LEVERS.end() && lit->second.decided) return lit->second.taken;
  if (capturingNow()) return false;
  const size_t cnt = countC128OptBlocks();
  if (cnt == 0) {
    CACHE.evictOptPair(map1, map2);
    return false;
  }
  size_t miss1 = cnt > map1.size() ? cnt - map1.size() : 0;
  if (!map1.count(key1) && miss1 == 0) miss1 = 1;
  size_t miss2 = cnt > map2.size() ? cnt - map2.size() : 0;
  if (!map2.count(key2) && miss2 == 0) miss2 = 1;
  const size_t extra = miss1 * bytes1 + miss2 * bytes2;
  if (!lever(leverName, extra)) {
    CACHE.evictOptPair(map1, map2);
    return false;
  }
  return true;
}

inline const uint8_t* getWoutOpt(std::map<const half*, uint8_t*>& cacheMap, const half* Wout) {
  CACHE.ensureHook();
  auto it = cacheMap.find(Wout);
  if (it != cacheMap.end()) return it->second;
  if (capturingNow()) return nullptr;
  uint8_t* d = nullptr;
  if (keptMalloc(&d, WOUT_PACKED_BYTES) != cudaSuccess) { cudaGetLastError(); return nullptr; }
  packWoutI8K<<<128, 128, 0, STREAM>>>(Wout, d);
  return cacheMap[Wout] = d;
}

inline const uint8_t* getWtIn(const half* WtIn) {
  CACHE.ensureHook();
  auto it = CACHE.wtin.find(WtIn);
  if (it != CACHE.wtin.end()) return it->second;
  if (capturingNow()) return nullptr;
  uint8_t* d = nullptr;
  if (keptMalloc(&d, WTIN_PACKED_BYTES) != cudaSuccess) { cudaGetLastError(); return nullptr; }
  packWtInI8K<<<640, 128, 0, STREAM>>>(WtIn, d);
  return CACHE.wtin[WtIn] = d;
}

inline const uint8_t* getWGin(std::map<std::tuple<const half*, const half*, int>, uint8_t*>& cacheMap,
                              const half* Wq, const half* Wb, int heads) {
  CACHE.ensureHook();
  auto key = std::make_tuple(Wq, Wb, heads);
  auto it = cacheMap.find(key);
  if (it != cacheMap.end()) return it->second;
  if (capturingNow()) return nullptr;
  uint8_t* d = nullptr;
  if (keptMalloc(&d, WGIN_PACKED_BYTES) != cudaSuccess) { cudaGetLastError(); return nullptr; }
  packWqkvgWbI8K<<<528, 128, 0, STREAM>>>(Wq, Wb, heads, d);
  return cacheMap[key] = d;
}
#endif

inline bool tryRunToutTin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                          const half* Wout, half* t2, float* pair, const float* mask,
                          const float* inLnScale, const float* inLnOffset, const half* WtIn,
                          __nv_bfloat16* aIn, __nv_bfloat16* bIn, int n, int np, size_t cs, int abLim, int Kout) {
#if LF_PAIRFUSE80_I8 && LF_PAIRFUSE80_I8_TIN && !LF_REG_STAGES
  if (!enabled() || ccOf() >= 89 || !fitsSmem(SMEM_TOUT_TIN_I8)) return false;
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = ptxReady(toutTin80I8K) ? 80 : -1;
  if (ptx < 80 || !admitOptionalLever("pf80.toutTinI8", CACHE.woutTin, Wout, WOUT_PACKED_BYTES,
                                      CACHE.wtin, WtIn, WTIN_PACKED_BYTES)) return false;
  const uint8_t* wOutP = getWoutOpt(CACHE.woutTin, Wout);
  const uint8_t* wInP  = wOutP ? getWtIn(WtIn) : nullptr;
  if (!wOutP || !wInP) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  toutTin80I8K<<<(unsigned)((cs + 63) / 64), 128, SMEM_TOUT_TIN_I8, STREAM>>>(
      prod, cnScale, cnOffset, wOutP, t2, pair, mask, inLnScale, inLnOffset, wInP, aIn, bIn, n, np, cs, abLim);
  return true;
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)t2; (void)pair; (void)mask;
  (void)inLnScale; (void)inLnOffset; (void)WtIn; (void)aIn; (void)bIn; (void)n; (void)np; (void)cs; (void)abLim; (void)Kout;
  return false;
#endif
}

inline bool tryRunToutGin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                          const half* Wout, const half* t2In, float* pair,
                          const float* gLnScale, const float* gLnOffset, const half* Wq, const half* Wb,
                          const float* qb, half* qkvgOut, half* biasOut,
                          int n, int np, size_t cs, int heads, int stride, int Kout) {
#if LF_PAIRFUSE80_I8 && LF_PAIRFUSE80_I8_GIN && !LF_REG_STAGES
  if (!enabled() || ccOf() >= 89 || !fitsSmem(SMEM_TOUT_GIN_I8)) return false;
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = ptxReady(toutGin80I8K) ? 80 : -1;
  if (ptx < 80 || !admitOptionalLever("pf80.toutGinI8", CACHE.woutTGin, Wout, WOUT_PACKED_BYTES,
                                      CACHE.wginTGin, std::make_tuple(Wq, Wb, heads), WGIN_PACKED_BYTES)) return false;
  const uint8_t* wOutP = getWoutOpt(CACHE.woutTGin, Wout);
  const uint8_t* wGinP = wOutP ? getWGin(CACHE.wginTGin, Wq, Wb, heads) : nullptr;
  if (!wOutP || !wGinP) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  toutGin80I8K<<<(unsigned)((cs + 63) / 64), 128, SMEM_TOUT_GIN_I8, STREAM>>>(
      prod, cnScale, cnOffset, wOutP, t2In, pair, gLnScale, gLnOffset, wGinP, Wq, Wb, qb,
      qkvgOut, biasOut, n, np, cs, heads, stride);
  return true;
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)t2In; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)Wq; (void)Wb; (void)qb; (void)qkvgOut; (void)biasOut;
  (void)n; (void)np; (void)cs; (void)heads; (void)stride; (void)Kout;
  return false;
#endif
}

inline bool tryRunGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow, float* pair,
                          const float* gLnScale, const float* gLnOffset, const half* WqCol, const half* WbCol,
                          const float* qbCol, half* qkvgCol, half* biasCol,
                          int n, int heads, int stride, bool swapBias) {
#if LF_PAIRFUSE80_I8 && LF_PAIRFUSE80_I8_GOUT_GIN && !LF_REG_STAGES
  if (!enabled() || ccOf() >= 89 || !fitsSmem(SMEM_GOUT_GIN_I8)) return false;
  static LF_TLS int ptx = 0;
  if (!ptx && !capturingNow()) ptx = ptxReady(goutGin80I8K) ? 80 : -1;
  if (ptx < 80 || !admitOptionalLever("pf80.goutGinI8", CACHE.woutGGin, WoutRow, WOUT_PACKED_BYTES,
                                      CACHE.wginGGin, std::make_tuple(WqCol, WbCol, heads), WGIN_PACKED_BYTES)) return false;
  const uint8_t* wOutP = getWoutOpt(CACHE.woutGGin, WoutRow);
  const uint8_t* wGinP = wOutP ? getWGin(CACHE.wginGGin, WqCol, WbCol, heads) : nullptr;
  if (!wOutP || !wGinP) return false;
  const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((n + 7) / 8), 1u);
  goutGin80I8K<<<grid, 128, SMEM_GOUT_GIN_I8, STREAM>>>(
      gatheredRow, wOutP, obRow, pair, gLnScale, gLnOffset, wGinP, WqCol, WbCol, qbCol,
      qkvgCol, biasCol, n, heads, stride, swapBias);
  return true;
#else
  (void)gatheredRow; (void)WoutRow; (void)obRow; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)WqCol; (void)WbCol; (void)qbCol;
  (void)qkvgCol; (void)biasCol; (void)n; (void)heads; (void)stride; (void)swapBias;
  return false;
#endif
}

inline bool tryRunGoutTrans(const half* gathered, const half* Wout, const float* ob, float* pair,
                            const float* lnScale, const float* lnOffset, const half* W1, const half* W2,
                            int n, size_t r0Chunk, size_t rowsChunk, int I) {
#if (LF_PAIRFUSE80_I8 || LF_PAIRFUSE80_I8_SM89) && LF_PAIRFUSE80_I8_TRANS && !LF_REG_STAGES
  if (!enabled() || (I & 63) != 0 || !fitsSmem(SMEM_GOUT_TRANS_I8)) return false;
  if (!admitGoutTrans()) return false;
  auto it = CACHE.trans.find(std::make_tuple(Wout, W1, W2, I));
  if (it == CACHE.trans.end()) return false;
  const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((rowsChunk + 7) / 8), 1u);
  goutTrans80I8K<<<grid, 128, SMEM_GOUT_TRANS_I8, STREAM>>>(
      gathered, it->second.wout, ob, pair, lnScale, lnOffset, it->second.wtr, W1, W2, n, r0Chunk, rowsChunk, I);
  return true;
#else
  (void)gathered; (void)Wout; (void)ob; (void)pair;
  (void)lnScale; (void)lnOffset; (void)W1; (void)W2;
  (void)n; (void)r0Chunk; (void)rowsChunk; (void)I;
  return false;
#endif
}

#endif  // LF_PAIRFUSE80_I8_STANDALONE
}  // namespace pairfuse80_i8
