// diff_ada_fp8_tu.cu - Ada Lovelace (sm_89) exact FP32-accum E4M3 diffusion token-transformer GEMM & fused SwiGLU engine.
//
// All kernels guarded cleanly by __CUDA_ARCH__ == 890 (0 warnings across sm_75..sm_120, CUDA 12.4 & 12.8).
// When LF_DIFF_ADA_FP8 == 0, emits an empty TU (100% SASS-invariant).
#include "diff_ada_fp8.h"
#if LF_DIFF_ADA_FP8
#include <cuda_fp8.h>
#include <cmath>
#if LF_DIFF_ADA_F16ACC && ((__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208)
#define DA8_F16ACC_HOST 1
#include <atomic>
#include <cstdlib>
#else
#define DA8_F16ACC_HOST 0
#endif

namespace diff_ada_fp8 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#define DA8_DEV 1
static __global__ void __launch_bounds__(32) probeF32K() {}
#else
#define DA8_DEV 0
static __global__ void probeF32K() {}
#endif

#if DA8_F16ACC_HOST
#if DA8_DEV
#define DA8_F16ACC_DEV 1
static __global__ void __launch_bounds__(32) probeF16AccK() {}
#else
#define DA8_F16ACC_DEV 0
static __global__ void probeF16AccK() {}
#endif
#else
#define DA8_F16ACC_DEV 0
#endif

__device__ __forceinline__ uint32_t su32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

// Zero-bank-conflict XOR swizzle for BK=64 byte E4M3 SMEM rows (4 chunks of 16B/row).
// Shifting row by +16 adds +1024 B exactly (row >> 1 changes by +8 == 0 mod 4).
__device__ __forceinline__ int sw64(int row, int c16) {
  return (row << 6) + ((c16 ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ bool halfNonFinite(half h) {
  return (__half_as_ushort(h) & 0x7C00u) == 0x7C00u;
}

__device__ __forceinline__ bool half2NonFinite(uint32_t u) {
  return ((u & 0x7C00u) == 0x7C00u) || (((u >> 16) & 0x7C00u) == 0x7C00u);
}

__device__ __forceinline__ uint32_t packH2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t cvtE4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint32_t cvtE4x4(float a, float b, float c, float d) {
  return cvtE4x2(a, b) | (cvtE4x2(c, d) << 16);
}

__device__ __forceinline__ float siluFast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
  return x * r;
}

#if DA8_DEV
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma8f(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#if DA8_F16ACC_DEV
// Non-volatile mma8hZ overlaps ldsm4(bf1) with k32=0 MMAs and uses RZ zero accumulators;
// volatile mma8hC pins the per-nj2 boundary so ptxas cannot hoard t16 across unrolled nj2 strips and spill.
__device__ __forceinline__ void mma8hZ(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
      : "=r"(c[0]), "=r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0u), "r"(0u));
}
__device__ __forceinline__ void mma8hC(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void promoteH2(float (&dst)[4], const uint32_t (&src)[2]) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&src[0]));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&src[1]));
  dst[0] += f0.x;
  dst[1] += f0.y;
  dst[2] += f1.x;
  dst[3] += f1.y;
}
#endif
#endif

// ============================================================================
// 1. WEIGHT PACKERS (pre-fmaxf bitwise !isfinite traps -> *ovf)
// ============================================================================
// mode: 0 = linear [K, N], 1 = slice [K, ldW] cols [colOff..colOff+N), 2 = up2 (arg=I), 3 = up3 (arg=I)
template <int MODE, int CAP_NUM>
__device__ __forceinline__ void packWeightE4Body(
    const half* W, uint8_t* w8, float* wSc, int K, int N, int ldW, int arg, unsigned* ovf) {
  const int n = (int)blockIdx.x;
  if (n >= N) return;
  int col = n;
  if constexpr (MODE == 1) {
    col = arg + n;
  } else if constexpr (MODE == 2) {
    const int tile = n >> 7;
    const int rem = n & 127;
    const int wn = rem >> 6;
    const int loc = rem & 63;
    const int h = tile * 64 + wn * 32 + (loc & 31);
    col = (loc < 32) ? h : (arg + h);
  } else if constexpr (MODE == 3) {
    const int tile = n / 96;
    const int rem = n - tile * 96;
    const int branch = rem / 32;
    const int h = tile * 32 + (rem & 31);
    col = branch * arg + h;
  }
  const int tid = (int)threadIdx.x;
  int bad = 0;
  float mx = 0.f;
  for (int k = tid; k < K; k += 256) {
    const half hv = W[(size_t)k * (size_t)ldW + (size_t)col];
    if (halfNonFinite(hv)) bad = 1;
    else mx = fmaxf(mx, fabsf(__half2float(hv)));
  }
  const int warpBad = __any_sync(0xffffffffu, bad);
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float smMx[8];
  __shared__ int smBad[8];
  if ((tid & 31) == 0) {
    smMx[tid >> 5] = mx;
    smBad[tid >> 5] = warpBad;
  }
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? smMx[tid] : 0.f;
    int b = (tid < 8) ? smBad[tid] : 0;
#pragma unroll
    for (int o = 4; o; o >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
      b |= __shfl_xor_sync(0xffffffffu, b, o);
    }
    if (tid == 0) {
      smMx[0] = v;
      smBad[0] = b;
    }
  }
  __syncthreads();
  uint8_t* dst = w8 + (size_t)n * (size_t)K;
  if (smBad[0]) {
    if (tid == 0) {
      if (ovf) atomicExch(ovf, 1u);
      wSc[n] = NAN;
    }
    for (int k = tid; k < K; k += 256) {
      const half hv = W[(size_t)k * (size_t)ldW + (size_t)col];
      dst[k] = halfNonFinite(hv) ? uint8_t(0x7Fu) : uint8_t(0);
    }
    return;
  }
  constexpr float kCap = (float)CAP_NUM;
  constexpr float kInvCap = 1.f / kCap;
  const float rmx = smMx[0];
  const bool ok = (rmx > 1e-30f);
  const float qSc = ok ? (kCap / rmx) : 0.f;
  if (tid == 0) wSc[n] = ok ? (rmx * kInvCap) : 0.f;
  for (int k = tid; k < K; k += 256) {
    const float fv = __half2float(W[(size_t)k * (size_t)ldW + (size_t)col]);
    dst[k] = ok ? (uint8_t)__nv_cvt_float_to_fp8(fv * qSc, __NV_SATFINITE, __NV_E4M3) : uint8_t(0);
  }
}

template <int MODE>
__global__ void __launch_bounds__(256)
packWeightE4K(const half* W, uint8_t* w8, float* wSc, int K, int N, int ldW, int arg, unsigned* ovf) {
  packWeightE4Body<MODE, 448>(W, w8, wSc, K, N, ldW, arg, ovf);
}

#if DA8_F16ACC_HOST
template <int MODE>
__global__ void __launch_bounds__(256)
packWeightE4F16AccK(const half* W, uint8_t* w8, float* wSc, int K, int N, int ldW, int arg, unsigned* ovf) {
  packWeightE4Body<MODE, 14>(W, w8, wSc, K, N, ldW, arg, ovf);
}
#endif

// ============================================================================
// 2. ACTIVATION QUANTIZER (1 warp/row, 0 SMEM, pre-fmaxf bitwise !isfinite trap)
// ============================================================================
template <int K, int CAP_NUM>
__device__ __forceinline__ void quantRowE4Body(
    const half* x, uint8_t* out8, float* outSc, int rows, unsigned* ovf) {
  static_assert(K % 256 == 0, "K multiple of 256");
  constexpr int VECS = K / 256;
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * (size_t)K);
  uint4 v[VECS];
  int bad = 0;
  __half2 mx2 = __float2half2_rn(0.f);
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    v[i] = xr[i * 32 + lane];
    bad |= half2NonFinite(v[i].x) | half2NonFinite(v[i].y) | half2NonFinite(v[i].z) | half2NonFinite(v[i].w);
    const __half2 h0 = __habs2(*reinterpret_cast<const __half2*>(&v[i].x));
    const __half2 h1 = __habs2(*reinterpret_cast<const __half2*>(&v[i].y));
    const __half2 h2 = __habs2(*reinterpret_cast<const __half2*>(&v[i].z));
    const __half2 h3 = __habs2(*reinterpret_cast<const __half2*>(&v[i].w));
    mx2 = __hmax2(mx2, __hmax2(__hmax2(h0, h1), __hmax2(h2, h3)));
  }
  const int anyBad = __any_sync(0xffffffffu, bad);
  uint2* or8 = reinterpret_cast<uint2*>(out8 + (size_t)row * (size_t)K);
  if (anyBad) {
    if (lane == 0) {
      if (ovf) atomicExch(ovf, 1u);
      outSc[row] = NAN;
    }
#pragma unroll
    for (int i = 0; i < VECS; ++i) or8[i * 32 + lane] = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
    return;
  }
  float mx = fmaxf(__low2float(mx2), __high2float(mx2));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  constexpr float kCap = (float)CAP_NUM;
  constexpr float kInvCap = 1.f / kCap;
  const bool ok = (mx > 1e-30f);
  const float qSc = ok ? (kCap / mx) : 0.f;
  if (lane == 0) outSc[row] = ok ? (mx * kInvCap) : 0.f;
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].w));
    uint2 q;
    q.x = ok ? cvtE4x4(f0.x * qSc, f0.y * qSc, f1.x * qSc, f1.y * qSc) : 0u;
    q.y = ok ? cvtE4x4(f2.x * qSc, f2.y * qSc, f3.x * qSc, f3.y * qSc) : 0u;
    or8[i * 32 + lane] = q;
  }
}

template <int K>
__global__ void __launch_bounds__(128)
quantRowE4K(const half* x, uint8_t* out8, float* outSc, int rows, unsigned* ovf) {
  quantRowE4Body<K, 448>(x, out8, outSc, rows, ovf);
}

template <int CAP_NUM>
__device__ __forceinline__ void quantRowE4GenBody(
    const half* x, uint8_t* out8, float* outSc, int rows, int K, unsigned* ovf) {
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= rows) return;
  const int n8 = K >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * (size_t)K);
  int bad = 0;
  __half2 mx2 = __float2half2_rn(0.f);
  for (int i = lane; i < n8; i += 32) {
    const uint4 v = xr[i];
    bad |= half2NonFinite(v.x) | half2NonFinite(v.y) | half2NonFinite(v.z) | half2NonFinite(v.w);
    const __half2 h0 = __habs2(*reinterpret_cast<const __half2*>(&v.x));
    const __half2 h1 = __habs2(*reinterpret_cast<const __half2*>(&v.y));
    const __half2 h2 = __habs2(*reinterpret_cast<const __half2*>(&v.z));
    const __half2 h3 = __habs2(*reinterpret_cast<const __half2*>(&v.w));
    mx2 = __hmax2(mx2, __hmax2(__hmax2(h0, h1), __hmax2(h2, h3)));
  }
  const int anyBad = __any_sync(0xffffffffu, bad);
  uint2* or8 = reinterpret_cast<uint2*>(out8 + (size_t)row * (size_t)K);
  if (anyBad) {
    if (lane == 0) {
      if (ovf) atomicExch(ovf, 1u);
      outSc[row] = NAN;
    }
    for (int i = lane; i < n8; i += 32) or8[i] = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
    return;
  }
  float mx = fmaxf(__low2float(mx2), __high2float(mx2));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  constexpr float kCap = (float)CAP_NUM;
  constexpr float kInvCap = 1.f / kCap;
  const bool ok = (mx > 1e-30f);
  const float qSc = ok ? (kCap / mx) : 0.f;
  if (lane == 0) outSc[row] = ok ? (mx * kInvCap) : 0.f;
  for (int i = lane; i < n8; i += 32) {
    const uint4 v = xr[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    uint2 q;
    q.x = ok ? cvtE4x4(f0.x * qSc, f0.y * qSc, f1.x * qSc, f1.y * qSc) : 0u;
    q.y = ok ? cvtE4x4(f2.x * qSc, f2.y * qSc, f3.x * qSc, f3.y * qSc) : 0u;
    or8[i] = q;
  }
}

__global__ void __launch_bounds__(128)
quantRowE4GenK(const half* x, uint8_t* out8, float* outSc, int rows, int K, unsigned* ovf) {
  quantRowE4GenBody<448>(x, out8, outSc, rows, K, ovf);
}

#if DA8_F16ACC_HOST
template <int K>
__global__ void __launch_bounds__(128)
quantRowE4F16AccK(const half* x, uint8_t* out8, float* outSc, int rows, unsigned* ovf) {
  quantRowE4Body<K, 56>(x, out8, outSc, rows, ovf);
}

__global__ void __launch_bounds__(128)
quantRowE4GenF16AccK(const half* x, uint8_t* out8, float* outSc, int rows, int K, unsigned* ovf) {
  quantRowE4GenBody<56>(x, out8, outSc, rows, K, ovf);
}
#endif

// ============================================================================
// 3. SHARED 2D SWIZZLE + BK=64 PIPELINED E4M3 MAINLOOP
// ============================================================================
template <int BM, int BN>
__device__ __forceinline__ void ctaCoords2D(int rows, int N, int& nt, int& m0) {
  const int nT = N / BN;
  const int mT = (rows + BM - 1) / BM;
  const int bid = (int)blockIdx.x;
  constexpr int GM = 8;
  const int gSize = GM * nT;
  const int gid = bid / gSize;
  const int mBase = gid * GM;
  const int gm = (mBase + GM <= mT) ? GM : (mT - mBase);
  const int rem = bid - gid * gSize;
  nt = rem / gm;
  m0 = (mBase + (rem - nt * gm)) * BM;
}

// Unified BK=64 cp.async ring mainloop for per-row (BLOCK32_A=false) and block-32 (BLOCK32_A=true) activations.
// When F16ACC==true (strictly row-scaled BLOCK32_A==false, CUDA >= 12.8, sm_89), uses triProd8hK-style per-nj2
// K_acc=64 FP8->FP16->FP32 two-level accumulation (mma8hZ -> mma8hC -> promoteH2).
template <int BM, int BN, int WM, int WN, int ST, bool BLOCK32_A, bool F16ACC = false>
__device__ __forceinline__ void mainloopE4(
    const uint8_t* A, const float* aSc, const uint8_t* B,
    int m0, int n0, int rows, int K, uint8_t* smem,
    float (&acc)[BM / (WM * 16)][BN / (WN * 8)][4]) {
  static_assert(!(F16ACC && BLOCK32_A), "F16ACC is strictly row-scaled (BLOCK32_A == false)");
#if DA8_DEV
  constexpr int BK = 64;
  constexpr int NTHR = WM * WN * 32;
  constexpr int MI = BM / (WM * 16);
  constexpr int NJ2 = BN / (WN * 16);        // number of 16-col pairs per warp
  constexpr int ROWS_PER_IT = NTHR / 4;      // 4 threads load one 64B row (4 x 16B)
  constexpr int PA = BM / ROWS_PER_IT;
  constexpr int PB = BN / ROWS_PER_IT;
  static_assert(BM % ROWS_PER_IT == 0 && BN % ROWS_PER_IT == 0, "tile rows multiple of NTHR/4");
  constexpr uint32_t STAGE_B = (uint32_t)((BM + BN) * BK);
  constexpr uint32_t RING_B  = (uint32_t)(ST * STAGE_B);
  constexpr uint32_t SB_OFF  = (uint32_t)(BM * BK);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp / WN, wn = warp - wm * WN;
  const int g = lane >> 2;
  const int kc = K >> 6;

  const uint32_t smBase = su32(smem);
  const int c16 = tid & 3, r0cp = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)sw64(r0cp, c16);
  const uint32_t dB0 = smBase + SB_OFF + (uint32_t)sw64(r0cp, c16);
  constexpr uint32_t CP_STRIDE_B = (uint32_t)(ROWS_PER_IT * BK);

  const uint8_t* gA[PA];
  bool okA[PA];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = m0 + r0cp + p * ROWS_PER_IT;
    okA[p] = (r < rows);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)K + (c16 << 4);
  }
  const uint8_t* gB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int c = n0 + r0cp + p * ROWS_PER_IT;
    gB[p] = B + (size_t)c * (size_t)K + (c16 << 4);
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15);
  const int aC16  = lane >> 4;
  const int bRow0 = wn * (NJ2 * 16) + ((lane >> 4) << 3) + (lane & 7);
  const int bC16  = (lane >> 3) & 1;

  const uint32_t aOff0 = smBase + (uint32_t)sw64(aRow0, aC16);
  const uint32_t aOff1 = smBase + (uint32_t)sw64(aRow0, aC16 + 2);
  const uint32_t bOff0 = smBase + SB_OFF + (uint32_t)sw64(bRow0, bC16);
  const uint32_t bOff1 = smBase + SB_OFF + (uint32_t)sw64(bRow0, bC16 + 2);

  auto nextOff = [&](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };

  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 64u;
    const uint32_t dstA = dA0 + stByte;
#pragma unroll
    for (int p = 0; p < PA; ++p) cp16(dstA + (uint32_t)p * CP_STRIDE_B, gA[p] + kOff, okA[p]);
    const uint32_t dstB = dB0 + stByte;
#pragma unroll
    for (int p = 0; p < PB; ++p) cp16(dstB + (uint32_t)p * CP_STRIDE_B, gB[p] + kOff, true);
  };

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step32 = [&](int k32, uint32_t aBase, uint32_t bBase) {
    if constexpr (!BLOCK32_A) {
      (void)k32;
      uint32_t af[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
      for (int nj2 = 0; nj2 < NJ2; ++nj2) {
        uint32_t bf[4];
        ldsm4(bf, bBase + (uint32_t)(nj2 * 1024));
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          mma8f(acc[mi][2 * nj2],     af[mi], bf[0], bf[1]);
          mma8f(acc[mi][2 * nj2 + 1], af[mi], bf[2], bf[3]);
        }
      }
    } else {
      float scLo[MI], scHi[MI];
      const float* scRow = aSc + (size_t)k32 * (size_t)rows;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r0 = m0 + wm * (MI * 16) + mi * 16 + g;
        scLo[mi] = (r0 < rows) ? __ldg(scRow + r0) : 0.f;
        scHi[mi] = (r0 + 8 < rows) ? __ldg(scRow + r0 + 8) : 0.f;
      }
      uint32_t af[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
      for (int nj2 = 0; nj2 < NJ2; ++nj2) {
        uint32_t bf[4];
        ldsm4(bf, bBase + (uint32_t)(nj2 * 1024));
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          float d0[4] = {0.f, 0.f, 0.f, 0.f};
          float d1[4] = {0.f, 0.f, 0.f, 0.f};
          mma8f(d0, af[mi], bf[0], bf[1]);
          mma8f(d1, af[mi], bf[2], bf[3]);
          acc[mi][2 * nj2][0]     = fmaf(d0[0], scLo[mi], acc[mi][2 * nj2][0]);
          acc[mi][2 * nj2][1]     = fmaf(d0[1], scLo[mi], acc[mi][2 * nj2][1]);
          acc[mi][2 * nj2][2]     = fmaf(d0[2], scHi[mi], acc[mi][2 * nj2][2]);
          acc[mi][2 * nj2][3]     = fmaf(d0[3], scHi[mi], acc[mi][2 * nj2][3]);
          acc[mi][2 * nj2 + 1][0] = fmaf(d1[0], scLo[mi], acc[mi][2 * nj2 + 1][0]);
          acc[mi][2 * nj2 + 1][1] = fmaf(d1[1], scLo[mi], acc[mi][2 * nj2 + 1][1]);
          acc[mi][2 * nj2 + 1][2] = fmaf(d1[2], scHi[mi], acc[mi][2 * nj2 + 1][2]);
          acc[mi][2 * nj2 + 1][3] = fmaf(d1[3], scHi[mi], acc[mi][2 * nj2 + 1][3]);
        }
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    if constexpr (F16ACC && !BLOCK32_A) {
#if DA8_F16ACC_DEV
      const uint32_t aB0 = aOff0 + rdOff;
      const uint32_t aB1 = aOff1 + rdOff;
      const uint32_t bB0 = bOff0 + rdOff;
      const uint32_t bB1 = bOff1 + rdOff;
      uint32_t af0[MI][4], af1[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        ldsm4(af0[mi], aB0 + (uint32_t)(mi * 1024));
        ldsm4(af1[mi], aB1 + (uint32_t)(mi * 1024));
      }
#pragma unroll
      for (int nj2 = 0; nj2 < NJ2; ++nj2) {
        uint32_t bf0[4], bf1[4];
        ldsm4(bf0, bB0 + (uint32_t)(nj2 * 1024));
        ldsm4(bf1, bB1 + (uint32_t)(nj2 * 1024));
        uint32_t t16[MI][2][2];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          mma8hZ(t16[mi][0], af0[mi], bf0[0], bf0[1]);
          mma8hZ(t16[mi][1], af0[mi], bf0[2], bf0[3]);
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          mma8hC(t16[mi][0], af1[mi], bf1[0], bf1[1]);
          mma8hC(t16[mi][1], af1[mi], bf1[2], bf1[3]);
          promoteH2(acc[mi][2 * nj2],     t16[mi][0]);
          promoteH2(acc[mi][2 * nj2 + 1], t16[mi][1]);
        }
      }
#else
      __trap();
#endif
    } else {
      step32(k * 2,     aOff0 + rdOff, bOff0 + rdOff);
      step32(k * 2 + 1, aOff1 + rdOff, bOff1 + rdOff);
    }
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
#else
  (void)A; (void)aSc; (void)B; (void)m0; (void)n0; (void)rows; (void)K; (void)smem; (void)acc;
  __trap();
#endif
}

// ============================================================================
// 4. UNIFIED GEMM KERNEL (V+G slice, Out, and Block-32 Down)
// ============================================================================
template <int BM, int BN, int WM, int WN, int ST, bool BLOCK32_A, bool F16ACC>
__device__ __forceinline__ void diffAdaGemmE4Body(
    const uint8_t* A, const float* aSc, const uint8_t* B, const float* bSc,
    half* out, int rows, int K, int N, int ldy, float alpha, unsigned* pvOvf) {
#if DA8_DEV
  constexpr int MI = BM / (WM * 16);
  constexpr int NJ = BN / (WN * 8);
  constexpr int W_COLS = BN / WN;      // 32 or 64 halves per warp
  constexpr int LDO = W_COLS + 8;      // +8 halves = +16B bank-conflict-free padding
  static_assert((size_t)(WM * WN) * 16u * LDO * 2u <= (size_t)ST * (BM + BN) * 64u, "epilogue fits in SMEM");

  extern __shared__ __align__(16) uint8_t smem[];
  float acc[MI][NJ][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      acc[mi][nj][0] = 0.f; acc[mi][nj][1] = 0.f; acc[mi][nj][2] = 0.f; acc[mi][nj][3] = 0.f;
    }

  int nt, m0;
  ctaCoords2D<BM, BN>(rows, N, nt, m0);
  const int n0 = nt * BN;
  mainloopE4<BM, BN, WM, WN, ST, BLOCK32_A, F16ACC>(A, aSc, B, m0, n0, rows, K, smem, acc);
  __syncthreads();

  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
  const int wm = warp / WN, wn = warp - wm * WN;
  const int g = lane >> 2, t = lane & 3;
  const int c0 = n0 + wn * W_COLS;
  half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16u * (size_t)LDO;

  const float2* bSc2 = reinterpret_cast<const float2*>(bSc + c0);
  bool ovfFlag = false;
  const int c8 = (lane & 3) * 8;
  const int rL = lane >> 2;

#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    asm volatile("" ::: "memory");
    const int rBase = m0 + wm * (MI * 16) + mi * 16;
    const float rScLo = BLOCK32_A ? 1.f : ((rBase + g < rows) ? __ldg(aSc + rBase + g) : 0.f);
    const float rScHi = BLOCK32_A ? 1.f : ((rBase + g + 8 < rows) ? __ldg(aSc + rBase + g + 8) : 0.f);
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      const float2 s = __ldg(bSc2 + ((nj * 8 + t * 2) >> 1));
      const float wx = s.x * alpha, wy = s.y * alpha;
      const float v0 = acc[mi][nj][0] * rScLo * wx;
      const float v1 = acc[mi][nj][1] * rScLo * wy;
      const float v2 = acc[mi][nj][2] * rScHi * wx;
      const float v3 = acc[mi][nj][3] * rScHi * wy;
      const uint32_t pLo = packH2(v0, v1);
      const uint32_t pHi = packH2(v2, v3);
      if (rBase + g < rows)     ovfFlag |= half2NonFinite(pLo);
      if (rBase + g + 8 < rows) ovfFlag |= half2NonFinite(pHi);
      const int col = nj * 8 + t * 2;
      *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = pLo;
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = pHi;
    }
    __syncwarp();
    // Coalesced 16B uint4 global stores (W_COLS == 32 -> 1 iter, W_COLS == 64 -> 2 iters)
    constexpr int ITERS = W_COLS / 32;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      const int colOff = it * 32 + c8;
      if (rBase + rL < rows)
        *reinterpret_cast<uint4*>(out + (size_t)(rBase + rL) * (size_t)ldy + c0 + colOff) =
            *reinterpret_cast<const uint4*>(Os + rL * LDO + colOff);
      if (rBase + rL + 8 < rows)
        *reinterpret_cast<uint4*>(out + (size_t)(rBase + rL + 8) * (size_t)ldy + c0 + colOff) =
            *reinterpret_cast<const uint4*>(Os + (rL + 8) * LDO + colOff);
    }
    if (mi + 1 < MI) __syncwarp();
  }

  if (__any_sync(0xffffffffu, ovfFlag) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)A; (void)aSc; (void)B; (void)bSc; (void)out; (void)rows; (void)K; (void)N; (void)ldy; (void)alpha; (void)pvOvf;
  __trap();
#endif
}

template <int BM, int BN, int WM, int WN, int ST, int MINB, bool BLOCK32_A>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
diffAdaGemmE4K(const uint8_t* A, const float* aSc, const uint8_t* B, const float* bSc,
               half* out, int rows, int K, int N, int ldy, float alpha, unsigned* pvOvf) {
  diffAdaGemmE4Body<BM, BN, WM, WN, ST, BLOCK32_A, false>(A, aSc, B, bSc, out, rows, K, N, ldy, alpha, pvOvf);
}

#if DA8_F16ACC_HOST
template <int BM, int BN, int WM, int WN, int ST, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
diffAdaGemmE4F16AccK(const uint8_t* A, const float* aSc, const uint8_t* B, const float* bSc,
                     half* out, int rows, int K, int N, int ldy, float alpha, unsigned* pvOvf) {
  diffAdaGemmE4Body<BM, BN, WM, WN, ST, false, true>(A, aSc, B, bSc, out, rows, K, N, ldy, alpha, pvOvf);
}
#endif

// ============================================================================
// 5. FUSED 2-BRANCH SWIGLU UP -> BLOCK-32 DYNAMIC E4M3 (g8 [M, I], gSc [I/32, M])
// ============================================================================
template <int BM, int WM, int ST, bool F16ACC>
__device__ __forceinline__ void diffAdaUpSwiglu2E4Body(
    const uint8_t* X, const float* xSc, const uint8_t* W1, const float* w1Sc,
    uint8_t* g8, float* gSc, int rows, int C, int I, unsigned* pvOvf) {
#if DA8_DEV
  constexpr int BN = 128;
  constexpr int WN = 2;
  constexpr int MI = BM / (WM * 16);
  constexpr int LDO = 32;  // 16 rows x 32 bytes = 512 B/warp
  static_assert((size_t)(WM * WN) * 16u * LDO <= (size_t)ST * (BM + BN) * 64u, "epilogue fits in SMEM");

  extern __shared__ __align__(16) uint8_t smem[];
  float acc[MI][8][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
      acc[mi][nj][0] = 0.f; acc[mi][nj][1] = 0.f; acc[mi][nj][2] = 0.f; acc[mi][nj][3] = 0.f;
    }

  int nt, m0;
  ctaCoords2D<BM, BN>(rows, 2 * I, nt, m0);
  const int n0 = nt * BN;
  mainloopE4<BM, BN, WM, WN, ST, false, F16ACC>(X, xSc, W1, m0, n0, rows, C, smem, acc);
  __syncthreads();

  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int g = lane >> 2, t = lane & 3;
  const int h0 = nt * 64 + wn * 32;
  const int kb = nt * 2 + wn;
  uint8_t* Os = smem + (size_t)warp * 16u * LDO;

  // Per-channel weight scales for this warp's 32 W1a cols (0..31) and 32 W1b cols (32..63).
  float2 wa[4], wb[4];
  const float2* wSc2 = reinterpret_cast<const float2*>(w1Sc + n0 + wn * 64);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wa[j] = __ldg(wSc2 + ((j * 8 + t * 2) >> 1));
    wb[j] = __ldg(wSc2 + ((32 + j * 8 + t * 2) >> 1));
  }

  bool ovfFlag = false;
  const int rL = lane >> 1;    // 0..15 (2 lanes/row, each writes 16B uint4 = 32B/row)
  const int c16 = (lane & 1) * 16;

#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rBase = m0 + wm * (MI * 16) + mi * 16;
    const bool okLo = (rBase + g < rows);
    const bool okHi = (rBase + g + 8 < rows);
    const float rScLo = okLo ? __ldg(xSc + rBase + g) : 0.f;
    const float rScHi = okHi ? __ldg(xSc + rBase + g + 8) : 0.f;

    float hLo[8], hHi[8];
    float mLo = 0.f, mHi = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a0 = acc[mi][j][0] * rScLo * wa[j].x;
      const float a1 = acc[mi][j][1] * rScLo * wa[j].y;
      const float b0 = acc[mi][j + 4][0] * rScLo * wb[j].x;
      const float b1 = acc[mi][j + 4][1] * rScLo * wb[j].y;
      const float u0 = siluFast(a0) * b0;
      const float u1 = siluFast(a1) * b1;
      hLo[2 * j] = u0; hLo[2 * j + 1] = u1;
      if (okLo) {
        ovfFlag |= !isfinite(u0) | !isfinite(u1);
        mLo = fmaxf(mLo, fmaxf(fabsf(u0), fabsf(u1)));
      }

      const float a2 = acc[mi][j][2] * rScHi * wa[j].x;
      const float a3 = acc[mi][j][3] * rScHi * wa[j].y;
      const float b2 = acc[mi][j + 4][2] * rScHi * wb[j].x;
      const float b3 = acc[mi][j + 4][3] * rScHi * wb[j].y;
      const float u2 = siluFast(a2) * b2;
      const float u3 = siluFast(a3) * b3;
      hHi[2 * j] = u2; hHi[2 * j + 1] = u3;
      if (okHi) {
        ovfFlag |= !isfinite(u2) | !isfinite(u3);
        mHi = fmaxf(mHi, fmaxf(fabsf(u2), fabsf(u3)));
      }
    }

    // Exact FP32 block-32 absmax across the 4 lanes t = 0..3 (32 contiguous hidden channels).
    mLo = fmaxf(mLo, __shfl_xor_sync(0xffffffffu, mLo, 1));
    mLo = fmaxf(mLo, __shfl_xor_sync(0xffffffffu, mLo, 2));
    mHi = fmaxf(mHi, __shfl_xor_sync(0xffffffffu, mHi, 1));
    mHi = fmaxf(mHi, __shfl_xor_sync(0xffffffffu, mHi, 2));

    const bool nzLo = okLo && (mLo > 1e-30f);
    const bool nzHi = okHi && (mHi > 1e-30f);
    const float qLo = nzLo ? (448.f / mLo) : 0.f;
    const float qHi = nzHi ? (448.f / mHi) : 0.f;
    if (t == 0) {
      if (okLo) gSc[(size_t)kb * (size_t)rows + (size_t)(rBase + g)]     = nzLo ? (mLo * (1.f / 448.f)) : 0.f;
      if (okHi) gSc[(size_t)kb * (size_t)rows + (size_t)(rBase + g + 8)] = nzHi ? (mHi * (1.f / 448.f)) : 0.f;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = j * 8 + t * 2;
      *reinterpret_cast<uint16_t*>(Os + g * LDO + col)       = (uint16_t)cvtE4x2(hLo[2 * j] * qLo, hLo[2 * j + 1] * qLo);
      *reinterpret_cast<uint16_t*>(Os + (g + 8) * LDO + col) = (uint16_t)cvtE4x2(hHi[2 * j] * qHi, hHi[2 * j + 1] * qHi);
    }
    __syncwarp();
    if (rBase + rL < rows) {
      *reinterpret_cast<uint4*>(g8 + (size_t)(rBase + rL) * (size_t)I + h0 + c16) =
          *reinterpret_cast<const uint4*>(Os + rL * LDO + c16);
    }
    if (mi + 1 < MI) __syncwarp();
  }

  if (__any_sync(0xffffffffu, ovfFlag) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)X; (void)xSc; (void)W1; (void)w1Sc; (void)g8; (void)gSc; (void)rows; (void)C; (void)I; (void)pvOvf;
  __trap();
#endif
}

template <int BM, int WM, int ST, int MINB>
__global__ void __launch_bounds__(WM * 64, MINB)
diffAdaUpSwiglu2E4K(const uint8_t* X, const float* xSc, const uint8_t* W1, const float* w1Sc,
                    uint8_t* g8, float* gSc, int rows, int C, int I, unsigned* pvOvf) {
  diffAdaUpSwiglu2E4Body<BM, WM, ST, false>(X, xSc, W1, w1Sc, g8, gSc, rows, C, I, pvOvf);
}

#if DA8_F16ACC_HOST
template <int BM, int WM, int ST, int MINB>
__global__ void __launch_bounds__(WM * 64, MINB)
diffAdaUpSwiglu2E4F16AccK(const uint8_t* X, const float* xSc, const uint8_t* W1, const float* w1Sc,
                          uint8_t* g8, float* gSc, int rows, int C, int I, unsigned* pvOvf) {
  diffAdaUpSwiglu2E4Body<BM, WM, ST, true>(X, xSc, W1, w1Sc, g8, gSc, rows, C, I, pvOvf);
}
#endif

// ============================================================================
// 6. FUSED 3-BRANCH SWIGLU UP (Boltz-2) -> BLOCK-32 DYNAMIC E4M3 (g8 [M, I], gSc [I/32, M])
// ============================================================================
template <int BM, int WM, int ST, bool F16ACC>
__device__ __forceinline__ void diffAdaUpSwiglu3E4Body(
    const uint8_t* X, const float* xSc, const uint8_t* W1, const float* w1Sc,
    uint8_t* g8, float* gSc, int rows, int C, int I, unsigned* pvOvf) {
#if DA8_DEV
  constexpr int BN = 96;
  constexpr int WN = 1;
  constexpr int MI = BM / (WM * 16);
  constexpr int LDO = 32;
  static_assert((size_t)WM * 16u * LDO <= (size_t)ST * (BM + BN) * 64u, "epilogue fits in SMEM");

  extern __shared__ __align__(16) uint8_t smem[];
  float acc[MI][12][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int nj = 0; nj < 12; ++nj) {
      acc[mi][nj][0] = 0.f; acc[mi][nj][1] = 0.f; acc[mi][nj][2] = 0.f; acc[mi][nj][3] = 0.f;
    }

  int nt, m0;
  ctaCoords2D<BM, BN>(rows, 3 * I, nt, m0);
  const int n0 = nt * BN;
  mainloopE4<BM, BN, WM, WN, ST, false, F16ACC>(X, xSc, W1, m0, n0, rows, C, smem, acc);
  __syncthreads();

  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int h0 = nt * 32;
  const int kb = nt;
  uint8_t* Os = smem + (size_t)warp * 16u * LDO;

  float2 wa[4], wb[4], wu[4];
  const float2* wSc2 = reinterpret_cast<const float2*>(w1Sc + n0);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wa[j] = __ldg(wSc2 + ((j * 8 + t * 2) >> 1));
    wb[j] = __ldg(wSc2 + ((32 + j * 8 + t * 2) >> 1));
    wu[j] = __ldg(wSc2 + ((64 + j * 8 + t * 2) >> 1));
  }

  bool ovfFlag = false;
  const int rL = lane >> 1;
  const int c16 = (lane & 1) * 16;

#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rBase = m0 + warp * (MI * 16) + mi * 16;
    const bool okLo = (rBase + g < rows);
    const bool okHi = (rBase + g + 8 < rows);
    const float rScLo = okLo ? __ldg(xSc + rBase + g) : 0.f;
    const float rScHi = okHi ? __ldg(xSc + rBase + g + 8) : 0.f;

    float hLo[8], hHi[8];
    float mLo = 0.f, mHi = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a0 = acc[mi][j][0] * rScLo * wa[j].x;
      const float a1 = acc[mi][j][1] * rScLo * wa[j].y;
      const float b0 = acc[mi][j + 4][0] * rScLo * wb[j].x;
      const float b1 = acc[mi][j + 4][1] * rScLo * wb[j].y;
      const float c0 = acc[mi][j + 8][0] * rScLo * wu[j].x;
      const float c1 = acc[mi][j + 8][1] * rScLo * wu[j].y;
      const float u0 = siluFast(a0) * b0 * c0;
      const float u1 = siluFast(a1) * b1 * c1;
      hLo[2 * j] = u0; hLo[2 * j + 1] = u1;
      if (okLo) {
        ovfFlag |= !isfinite(u0) | !isfinite(u1);
        mLo = fmaxf(mLo, fmaxf(fabsf(u0), fabsf(u1)));
      }

      const float a2 = acc[mi][j][2] * rScHi * wa[j].x;
      const float a3 = acc[mi][j][3] * rScHi * wa[j].y;
      const float b2 = acc[mi][j + 4][2] * rScHi * wb[j].x;
      const float b3 = acc[mi][j + 4][3] * rScHi * wb[j].y;
      const float c2 = acc[mi][j + 8][2] * rScHi * wu[j].x;
      const float c3 = acc[mi][j + 8][3] * rScHi * wu[j].y;
      const float u2 = siluFast(a2) * b2 * c2;
      const float u3 = siluFast(a3) * b3 * c3;
      hHi[2 * j] = u2; hHi[2 * j + 1] = u3;
      if (okHi) {
        ovfFlag |= !isfinite(u2) | !isfinite(u3);
        mHi = fmaxf(mHi, fmaxf(fabsf(u2), fabsf(u3)));
      }
    }

    mLo = fmaxf(mLo, __shfl_xor_sync(0xffffffffu, mLo, 1));
    mLo = fmaxf(mLo, __shfl_xor_sync(0xffffffffu, mLo, 2));
    mHi = fmaxf(mHi, __shfl_xor_sync(0xffffffffu, mHi, 1));
    mHi = fmaxf(mHi, __shfl_xor_sync(0xffffffffu, mHi, 2));

    const bool nzLo = okLo && (mLo > 1e-30f);
    const bool nzHi = okHi && (mHi > 1e-30f);
    const float qLo = nzLo ? (448.f / mLo) : 0.f;
    const float qHi = nzHi ? (448.f / mHi) : 0.f;
    if (t == 0) {
      if (okLo) gSc[(size_t)kb * (size_t)rows + (size_t)(rBase + g)]     = nzLo ? (mLo * (1.f / 448.f)) : 0.f;
      if (okHi) gSc[(size_t)kb * (size_t)rows + (size_t)(rBase + g + 8)] = nzHi ? (mHi * (1.f / 448.f)) : 0.f;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = j * 8 + t * 2;
      *reinterpret_cast<uint16_t*>(Os + g * LDO + col)       = (uint16_t)cvtE4x2(hLo[2 * j] * qLo, hLo[2 * j + 1] * qLo);
      *reinterpret_cast<uint16_t*>(Os + (g + 8) * LDO + col) = (uint16_t)cvtE4x2(hHi[2 * j] * qHi, hHi[2 * j + 1] * qHi);
    }
    __syncwarp();
    if (rBase + rL < rows) {
      *reinterpret_cast<uint4*>(g8 + (size_t)(rBase + rL) * (size_t)I + h0 + c16) =
          *reinterpret_cast<const uint4*>(Os + rL * LDO + c16);
    }
    if (mi + 1 < MI) __syncwarp();
  }

  if (__any_sync(0xffffffffu, ovfFlag) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)X; (void)xSc; (void)W1; (void)w1Sc; (void)g8; (void)gSc; (void)rows; (void)C; (void)I; (void)pvOvf;
  __trap();
#endif
}

template <int BM, int WM, int ST, int MINB>
__global__ void __launch_bounds__(WM * 32, MINB)
diffAdaUpSwiglu3E4K(const uint8_t* X, const float* xSc, const uint8_t* W1, const float* w1Sc,
                    uint8_t* g8, float* gSc, int rows, int C, int I, unsigned* pvOvf) {
  diffAdaUpSwiglu3E4Body<BM, WM, ST, false>(X, xSc, W1, w1Sc, g8, gSc, rows, C, I, pvOvf);
}

#if DA8_F16ACC_HOST
template <int BM, int WM, int ST, int MINB>
__global__ void __launch_bounds__(WM * 32, MINB)
diffAdaUpSwiglu3E4F16AccK(const uint8_t* X, const float* xSc, const uint8_t* W1, const float* w1Sc,
                          uint8_t* g8, float* gSc, int rows, int C, int I, unsigned* pvOvf) {
  diffAdaUpSwiglu3E4Body<BM, WM, ST, true>(X, xSc, W1, w1Sc, g8, gSc, rows, C, I, pvOvf);
}
#endif

// ============================================================================
// 7. HOST WRAPPERS & STRAGGLER-AWARE WAVE TILE SELECTOR
// ============================================================================
bool ready() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, probeF32K) != cudaSuccess) { cudaGetLastError(); return false; }
  return a.maxThreadsPerBlock == 32 && a.binaryVersion == 89 && a.ptxVersion >= 89;
}

void packLinear(const half* W, uint8_t* w8, float* wSc, int K, int N, unsigned* ovf, cudaStream_t stream) {
  packWeightE4K<0><<<(unsigned)N, 256, 0, stream>>>(W, w8, wSc, K, N, N, 0, ovf);
}

void packLinearSlice(const half* W, uint8_t* w8, float* wSc, int K, int ldW, int colOff, int N,
                     unsigned* ovf, cudaStream_t stream) {
  packWeightE4K<1><<<(unsigned)N, 256, 0, stream>>>(W, w8, wSc, K, N, ldW, colOff, ovf);
}

void packUp2(const half* W1, uint8_t* w8, float* wSc, int C, int I, unsigned* ovf, cudaStream_t stream) {
  packWeightE4K<2><<<(unsigned)(2 * I), 256, 0, stream>>>(W1, w8, wSc, C, 2 * I, 2 * I, I, ovf);
}

void packUp3(const half* W1, uint8_t* w8, float* wSc, int C, int I, unsigned* ovf, cudaStream_t stream) {
  packWeightE4K<3><<<(unsigned)(3 * I), 256, 0, stream>>>(W1, w8, wSc, C, 3 * I, 3 * I, I, ovf);
}

void quantRow(const half* x, uint8_t* x8, float* xSc, int rows, int K, unsigned* ovf, cudaStream_t stream) {
  if (rows <= 0) return;
  const unsigned grid = (unsigned)((rows + 3) / 4);
  if (K == 768)       quantRowE4K<768><<<grid, 128, 0, stream>>>(x, x8, xSc, rows, ovf);
  else if (K == 1536) quantRowE4K<1536><<<grid, 128, 0, stream>>>(x, x8, xSc, rows, ovf);
  else                quantRowE4GenK<<<grid, 128, 0, stream>>>(x, x8, xSc, rows, K, ovf);
}

template <int BM, int BN, int WM, int WN, int ST, int MINB, bool BLOCK32_A>
static void runGemmTile(const uint8_t* a8, const float* aSc, const uint8_t* w8, const float* wSc,
                        half* out, int rows, int K, int N, int ldy, float alpha, unsigned* ovf, cudaStream_t stream) {
  constexpr size_t sm = (size_t)ST * (size_t)(BM + BN) * 64u;
  static thread_local bool attr = false;
  if (!attr) {
    if (sm > 49152u)
      cudaFuncSetAttribute(diffAdaGemmE4K<BM, BN, WM, WN, ST, MINB, BLOCK32_A>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    attr = true;
  }
  const unsigned ctas = (unsigned)((N / BN) * ((rows + BM - 1) / BM));
  diffAdaGemmE4K<BM, BN, WM, WN, ST, MINB, BLOCK32_A><<<ctas, WM * WN * 32, sm, stream>>>(
      a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf);
}

static float waveCost(int rows, int N, int bm, int bn, int capPerSm, float perf, int sms) {
  const int ctas = (N / bn) * ((rows + bm - 1) / bm);
  const int cap = sms * capPerSm;
  const int full = ctas / cap;
  const int rem = ctas % cap;
  float effW = (float)full;
  if (rem > 0) {
    const int maxOnSm = (rem + sms - 1) / sms;
    effW += (float)maxOnSm / (float)capPerSm;
  }
  return effW * (float)(capPerSm * bm * bn) / perf;
}

bool launchGemm(const uint8_t* a8, const float* aSc, const uint8_t* w8, const float* wSc,
                half* out, int rows, int K, int N, int ldy, float alpha, bool block32A,
                int sms, unsigned* ovf, cudaStream_t stream) {
  if (rows <= 0 || K <= 0 || (K & 63) != 0 || N <= 0 || (N & 63) != 0) return false;
  if (sms <= 0) sms = 128;

  const bool can128 = ((N & 127) == 0);
  if (!block32A) {
    const float c128    = can128 ? waveCost(rows, N, 128, 128, 2, 1.00f, sms) : 1e30f;
    const float c128x64 = waveCost(rows, N, 128, 64, 2, 0.90f, sms);
    const float c64x64  = waveCost(rows, N, 64,  64, 4, 0.84f, sms);
    if (c128 <= c128x64 && c128 <= c64x64)
      runGemmTile<128, 128, 4, 2, 3, 2, false>(a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf, stream);
    else if (c128x64 <= c64x64)
      runGemmTile<128, 64, 2, 2, 3, 2, false>(a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf, stream);
    else
      runGemmTile<64, 64, 2, 2, 3, 4, false>(a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf, stream);
  } else {
    const float c64x128 = can128 ? waveCost(rows, N, 64, 128, 2, 0.95f, sms) : 1e30f;
    const float c128x64 = waveCost(rows, N, 128, 64, 2, 0.95f, sms);
    const float c64x64  = waveCost(rows, N, 64,  64, 4, 0.92f, sms);
    if (c64x128 <= c128x64 && c64x128 <= c64x64)
      runGemmTile<64, 128, 2, 2, 3, 2, true>(a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf, stream);
    else if (c128x64 <= c64x64)
      runGemmTile<128, 64, 2, 2, 3, 2, true>(a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf, stream);
    else
      runGemmTile<64, 64, 2, 2, 3, 4, true>(a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf, stream);
  }
  return true;
}

bool launchUpSwiglu2(const uint8_t* x8, const float* xSc, const uint8_t* w8, const float* wSc,
                     uint8_t* g8, float* gSc, int rows, int C, int I,
                     int sms, unsigned* ovf, cudaStream_t stream) {
  if (rows <= 0 || C <= 0 || (C & 63) != 0 || I <= 0 || (I & 63) != 0) return false;
  if (sms <= 0) sms = 128;
  const int N = 2 * I;
  const float c128 = waveCost(rows, N, 128, 128, 2, 1.00f, sms);
  const float c64  = waveCost(rows, N, 64,  128, 2, 0.86f, sms);
  if (c128 <= c64) {
    constexpr size_t sm = (size_t)3 * 256u * 64u;
    const unsigned ctas = (unsigned)((N / 128) * ((rows + 127) / 128));
    diffAdaUpSwiglu2E4K<128, 4, 3, 2><<<ctas, 256, sm, stream>>>(x8, xSc, w8, wSc, g8, gSc, rows, C, I, ovf);
  } else {
    constexpr size_t sm = (size_t)3 * 192u * 64u;
    const unsigned ctas = (unsigned)((N / 128) * ((rows + 63) / 64));
    diffAdaUpSwiglu2E4K<64, 2, 3, 2><<<ctas, 128, sm, stream>>>(x8, xSc, w8, wSc, g8, gSc, rows, C, I, ovf);
  }
  return true;
}

bool launchUpSwiglu3(const uint8_t* x8, const float* xSc, const uint8_t* w8, const float* wSc,
                     uint8_t* g8, float* gSc, int rows, int C, int I,
                     int sms, unsigned* ovf, cudaStream_t stream) {
  if (rows <= 0 || C <= 0 || (C & 63) != 0 || I <= 0 || (I & 31) != 0) return false;
  if (sms <= 0) sms = 128;
  const int N = 3 * I;
  const float c128 = waveCost(rows, N, 128, 96, 2, 1.00f, sms);
  const float c64  = waveCost(rows, N, 64,  96, 3, 0.88f, sms);
  if (c128 <= c64) {
    constexpr size_t sm = (size_t)3 * (128u + 96u) * 64u;
    const unsigned ctas = (unsigned)((N / 96) * ((rows + 127) / 128));
    diffAdaUpSwiglu3E4K<128, 4, 3, 2><<<ctas, 128, sm, stream>>>(x8, xSc, w8, wSc, g8, gSc, rows, C, I, ovf);
  } else {
    constexpr size_t sm = (size_t)3 * (64u + 96u) * 64u;
    const unsigned ctas = (unsigned)((N / 96) * ((rows + 63) / 64));
    diffAdaUpSwiglu3E4K<64, 2, 3, 3><<<ctas, 64, sm, stream>>>(x8, xSc, w8, wSc, g8, gSc, rows, C, I, ovf);
  }
  return true;
}

#if LF_DIFF_ADA_F16ACC
#if DA8_F16ACC_HOST
static std::atomic<int8_t> sGeForceAdaCache[64]{};

static bool isGeForceAda() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  int8_t cached = sGeForceAdaCache[dev].load(std::memory_order_acquire);
  if (cached == 0) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    const bool ok = (p.major == 8 && p.minor == 9 && isGeForceAdaName(p.name));
    cached = ok ? 1 : -1;
    sGeForceAdaCache[dev].store(cached, std::memory_order_release);
  }
  return cached > 0;
}
#endif

bool readyF16Acc() {
#if DA8_F16ACC_HOST
  if (!f16AccEnvEnabled(std::getenv("AF3_DIFF_ADA_F16ACC"))) return false;
  if (!isGeForceAda()) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, probeF16AccK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return a.maxThreadsPerBlock == 32 && a.binaryVersion == 89 && a.ptxVersion >= 89;
#else
  return false;
#endif
}

void packLinearF16Acc(const half* W, uint8_t* w8, float* wSc, int K, int N, unsigned* ovf, cudaStream_t stream) {
#if DA8_F16ACC_HOST
  packWeightE4F16AccK<0><<<(unsigned)N, 256, 0, stream>>>(W, w8, wSc, K, N, N, 0, ovf);
#else
  packLinear(W, w8, wSc, K, N, ovf, stream);
#endif
}

void packLinearSliceF16Acc(const half* W, uint8_t* w8, float* wSc, int K, int ldW, int colOff, int N,
                           unsigned* ovf, cudaStream_t stream) {
#if DA8_F16ACC_HOST
  packWeightE4F16AccK<1><<<(unsigned)N, 256, 0, stream>>>(W, w8, wSc, K, N, ldW, colOff, ovf);
#else
  packLinearSlice(W, w8, wSc, K, ldW, colOff, N, ovf, stream);
#endif
}

void packUp2F16Acc(const half* W1, uint8_t* w8, float* wSc, int C, int I, unsigned* ovf, cudaStream_t stream) {
#if DA8_F16ACC_HOST
  packWeightE4F16AccK<2><<<(unsigned)(2 * I), 256, 0, stream>>>(W1, w8, wSc, C, 2 * I, 2 * I, I, ovf);
#else
  packUp2(W1, w8, wSc, C, I, ovf, stream);
#endif
}

void packUp3F16Acc(const half* W1, uint8_t* w8, float* wSc, int C, int I, unsigned* ovf, cudaStream_t stream) {
#if DA8_F16ACC_HOST
  packWeightE4F16AccK<3><<<(unsigned)(3 * I), 256, 0, stream>>>(W1, w8, wSc, C, 3 * I, 3 * I, I, ovf);
#else
  packUp3(W1, w8, wSc, C, I, ovf, stream);
#endif
}

void quantRowF16Acc(const half* x, uint8_t* x8, float* xSc, int rows, int K, unsigned* ovf, cudaStream_t stream) {
#if DA8_F16ACC_HOST
  if (rows <= 0) return;
  const unsigned grid = (unsigned)((rows + 3) / 4);
  if (K == 768)       quantRowE4F16AccK<768><<<grid, 128, 0, stream>>>(x, x8, xSc, rows, ovf);
  else if (K == 1536) quantRowE4F16AccK<1536><<<grid, 128, 0, stream>>>(x, x8, xSc, rows, ovf);
  else                quantRowE4GenF16AccK<<<grid, 128, 0, stream>>>(x, x8, xSc, rows, K, ovf);
#else
  quantRow(x, x8, xSc, rows, K, ovf, stream);
#endif
}

#if DA8_F16ACC_HOST
template <int BM, int BN, int WM, int WN, int ST, int MINB>
static void runGemmTileF16Acc(const uint8_t* a8, const float* aSc, const uint8_t* w8, const float* wSc,
                              half* out, int rows, int K, int N, int ldy, float alpha, unsigned* ovf,
                              cudaStream_t stream) {
  constexpr size_t sm = (size_t)ST * (size_t)(BM + BN) * 64u;
  static thread_local bool attr = false;
  if (!attr) {
    if (sm > 49152u)
      cudaFuncSetAttribute(diffAdaGemmE4F16AccK<BM, BN, WM, WN, ST, MINB>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    attr = true;
  }
  const unsigned ctas = (unsigned)((N / BN) * ((rows + BM - 1) / BM));
  diffAdaGemmE4F16AccK<BM, BN, WM, WN, ST, MINB><<<ctas, WM * WN * 32, sm, stream>>>(
      a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf);
}
#endif

bool launchGemmRowF16Acc(const uint8_t* a8, const float* aSc, const uint8_t* w8, const float* wSc,
                         half* out, int rows, int K, int N, int ldy, float alpha,
                         int sms, unsigned* ovf, cudaStream_t stream) {
#if DA8_F16ACC_HOST
  if (rows <= 0 || K <= 0 || (K & 63) != 0 || N <= 0 || (N & 63) != 0) return false;
  if (sms <= 0) sms = 128;

  const bool can128 = ((N & 127) == 0);
  const float c128    = can128 ? waveCost(rows, N, 128, 128, 2, 1.00f, sms) : 1e30f;
  const float c128x64 = waveCost(rows, N, 128, 64, 2, 0.90f, sms);
  const float c64x64  = waveCost(rows, N, 64,  64, 4, 0.84f, sms);
  if (c128 <= c128x64 && c128 <= c64x64)
    runGemmTileF16Acc<128, 128, 4, 2, 3, 2>(a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf, stream);
  else if (c128x64 <= c64x64)
    runGemmTileF16Acc<128, 64, 2, 2, 3, 2>(a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf, stream);
  else
    runGemmTileF16Acc<64, 64, 2, 2, 3, 4>(a8, aSc, w8, wSc, out, rows, K, N, ldy, alpha, ovf, stream);
  return true;
#else
  (void)a8; (void)aSc; (void)w8; (void)wSc; (void)out; (void)rows; (void)K; (void)N; (void)ldy; (void)alpha;
  (void)sms; (void)ovf; (void)stream;
  return false;
#endif
}

bool launchUpSwiglu2F16Acc(const uint8_t* x8, const float* xSc, const uint8_t* w8, const float* wSc,
                           uint8_t* g8, float* gSc, int rows, int C, int I,
                           int sms, unsigned* ovf, cudaStream_t stream) {
#if DA8_F16ACC_HOST
  if (rows <= 0 || C <= 0 || (C & 63) != 0 || I <= 0 || (I & 63) != 0) return false;
  if (sms <= 0) sms = 128;
  const int N = 2 * I;
  const float c128 = waveCost(rows, N, 128, 128, 2, 1.00f, sms);
  const float c64  = waveCost(rows, N, 64,  128, 2, 0.86f, sms);
  if (c128 <= c64) {
    constexpr size_t sm = (size_t)3 * 256u * 64u;
    const unsigned ctas = (unsigned)((N / 128) * ((rows + 127) / 128));
    diffAdaUpSwiglu2E4F16AccK<128, 4, 3, 2><<<ctas, 256, sm, stream>>>(x8, xSc, w8, wSc, g8, gSc, rows, C, I, ovf);
  } else {
    constexpr size_t sm = (size_t)3 * 192u * 64u;
    const unsigned ctas = (unsigned)((N / 128) * ((rows + 63) / 64));
    diffAdaUpSwiglu2E4F16AccK<64, 2, 3, 2><<<ctas, 128, sm, stream>>>(x8, xSc, w8, wSc, g8, gSc, rows, C, I, ovf);
  }
  return true;
#else
  (void)x8; (void)xSc; (void)w8; (void)wSc; (void)g8; (void)gSc; (void)rows; (void)C; (void)I;
  (void)sms; (void)ovf; (void)stream;
  return false;
#endif
}

bool launchUpSwiglu3F16Acc(const uint8_t* x8, const float* xSc, const uint8_t* w8, const float* wSc,
                           uint8_t* g8, float* gSc, int rows, int C, int I,
                           int sms, unsigned* ovf, cudaStream_t stream) {
#if DA8_F16ACC_HOST
  if (rows <= 0 || C <= 0 || (C & 63) != 0 || I <= 0 || (I & 31) != 0) return false;
  if (sms <= 0) sms = 128;
  const int N = 3 * I;
  const float c128 = waveCost(rows, N, 128, 96, 2, 1.00f, sms);
  const float c64  = waveCost(rows, N, 64,  96, 3, 0.88f, sms);
  if (c128 <= c64) {
    constexpr size_t sm = (size_t)3 * (128u + 96u) * 64u;
    const unsigned ctas = (unsigned)((N / 96) * ((rows + 127) / 128));
    diffAdaUpSwiglu3E4F16AccK<128, 4, 3, 2><<<ctas, 128, sm, stream>>>(x8, xSc, w8, wSc, g8, gSc, rows, C, I, ovf);
  } else {
    constexpr size_t sm = (size_t)3 * (64u + 96u) * 64u;
    const unsigned ctas = (unsigned)((N / 96) * ((rows + 63) / 64));
    diffAdaUpSwiglu3E4F16AccK<64, 2, 3, 3><<<ctas, 64, sm, stream>>>(x8, xSc, w8, wSc, g8, gSc, rows, C, I, ovf);
  }
  return true;
#else
  (void)x8; (void)xSc; (void)w8; (void)wSc; (void)g8; (void)gSc; (void)rows; (void)C; (void)I;
  (void)sms; (void)ovf; (void)stream;
  return false;
#endif
}
#endif

}  // namespace diff_ada_fp8
#endif
