// ef2dn8_tu.cu - Separate TU for fused sm_80+ atom QKV-prep and attnOut/SwiGLU/FFN kernels (empty when LF_EF2_ATOMFUSE=0).
#include "ef2dn8.h"

#if LF_EF2_ATOMFUSE
#include <algorithm>
#include <cmath>
#include <cuda_bf16.h>
#include <type_traits>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
namespace {

__device__ __forceinline__ uint32_t dnSu(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ uint32_t dnAsU32(__half2 h) {
  uint32_t u;
  asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h));
  return u;
}
__device__ __forceinline__ uint32_t dnPack2H(float a, float b) {
  return dnAsU32(__floats2half2_rn(a, b));
}
__device__ __forceinline__ uint32_t dnPack2Bf(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void dnCpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void dnCpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void dnCpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void dnLdsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void dnMma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float dnSigmTanh(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

}  // namespace
#endif

namespace dnatom {

static_assert(QKV_SMEM == 32768 && 3 * (QKV_SMEM + 1024) <= 101376, "3 CTAs/SM fit in 100 KB SMEM");
static_assert(FFN_SMEM == 40960 && 2 * (FFN_SMEM + 1024) <= 101376, "2 CTAs/SM fit in 100 KB SMEM");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DNATOM_DEV 1
static __global__ void __launch_bounds__(32) dnAtomProbeK() {}
#else
#define DNATOM_DEV 0
static __global__ void __launch_bounds__(32) dnAtomProbeK() {}
#endif

#if DNATOM_DEV
constexpr float ATOM_RMS_EPS = 1.1920928955078125e-7f;
// Bank-conflict-free 128-col (256 B = 2 x 128 B slabs) half XOR swizzle.
template <int ROWS>
__device__ __forceinline__ uint32_t swz128(int row, int c8) {
  const int slab = c8 >> 3;
  const int c = c8 & 7;
  return (uint32_t)((slab * ROWS + row) * 128 + ((c ^ (row & 7)) << 4));
}
// Bank-conflict-free 32-col (64 B = 4 x 16 B chunks) half XOR swizzle for [128n][32k] W_dn.
__device__ __forceinline__ uint32_t swz32(int row, int c8) {
  return (uint32_t)(row * 64 + ((c8 ^ ((row >> 1) & 3)) << 4));
}
__device__ __forceinline__ float4 ld4h(const half* p, int idx) {
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(p) + idx);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void loadSliceNoCommit(uint32_t dst, const half* src, int tid, bool isDn) {
  if (!isDn) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int u = k * 128 + tid;
      const int r = u >> 4, c8 = u & 15;
      dnCpAsync16(dst + swz128<32>(r, c8), reinterpret_cast<const uint4*>(src) + u, true);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int u = k * 128 + tid;
      const int r = u >> 2, c8 = u & 3;
      dnCpAsync16(dst + swz32(r, c8), reinterpret_cast<const uint4*>(src) + u, true);
    }
  }
}
__device__ __forceinline__ void loadSliceAsync(uint32_t dst, const half* src, int tid, bool isDn) {
  loadSliceNoCommit(dst, src, tid, isDn);
  dnCpCommit();
}
// Compute [16_m][32_n] = sX[warp*16..][128] @ sW[32_n][128_k]^T into out[4][4].
__device__ __forceinline__ void mma16x32x128(float (&out)[4][4], uint32_t sX, uint32_t sW,
                                             int warp, int lane) {
  const int aRow = warp * 16 + (lane & 15);
  const int aColAdd = lane >> 4;
  const int bRowOff = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int bColAdd = (lane >> 3) & 1;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    out[nt][0] = out[nt][1] = out[nt][2] = out[nt][3] = 0.f;
  }
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    uint32_t a[4];
    dnLdsm4(a, sX + swz128<64>(aRow, ks * 2 + aColAdd));
    uint32_t b0[4], b1[4];
    dnLdsm4(b0, sW + swz128<32>(bRowOff, ks * 2 + bColAdd));
    dnLdsm4(b1, sW + swz128<32>(16 + bRowOff, ks * 2 + bColAdd));
    dnMma16816(out[0], a, b0[0], b0[1]);
    dnMma16816(out[1], a, b0[2], b0[3]);
    dnMma16816(out[2], a, b1[0], b1[1]);
    dnMma16816(out[3], a, b1[2], b1[3]);
  }
}
#endif

// Pack W_qkvg [128 k][512 n] -> [16 slices][32 n][128 k] (slice 0..3 Q, 4..7 K, 8..11 V, 12..15 G).
__global__ void packQkvWK(const half* __restrict__ wqkvg, half* __restrict__ out) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)16 * 32 * 128) return;
  const int k = (int)(t & 127);
  const size_t q = t >> 7;
  const int n = (int)(q & 31);
  const int sl = (int)(q >> 5);
  out[t] = wqkvg[(size_t)k * 512 + (size_t)sl * 32 + n];
}

// Pack W_ao [128 k][128 n] (slices 0..3) + per 32-col FFN chunk:
//   gate [32 n][128 k], val [32 n][128 k], dn [128 n][32 k].
__global__ void packFfnWK(const half* __restrict__ wao, const half* __restrict__ wup,
                          const half* __restrict__ wdn, half* __restrict__ out, int H) {
  const int nChunks = H >> 5;
  const size_t nSlices = (size_t)(4 + 3 * nChunks);
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nSlices * 4096) return;
  const int sl = (int)(t >> 12);
  const int rem = (int)(t & 4095);
  if (sl < 4) {
    const int n = rem >> 7, k = rem & 127;
    out[t] = wao[(size_t)k * 128 + (size_t)sl * 32 + n];
    return;
  }
  const int f = sl - 4;
  const int ch = f / 3;
  const int kind = f - ch * 3;
  if (kind == 0) {
    const int n = rem >> 7, k = rem & 127;
    out[t] = wup[(size_t)k * (2 * H) + (size_t)ch * 32 + n];
  } else if (kind == 1) {
    const int n = rem >> 7, k = rem & 127;
    out[t] = wup[(size_t)k * (2 * H) + (size_t)H + (size_t)ch * 32 + n];
  } else {
    const int n = rem >> 5, k = rem & 31;
    out[t] = wdn[(size_t)(ch * 32 + k) * 128 + n];
  }
}

// Fused rmsModulate(x, mod[shift=0, scale=1]) + qkvg(128->512) + per-head QK-RMSNorm + RoPE + bf16 qkv16 + f16 gate.
// 128 threads (4 warps), 64 atoms/CTA, 32,768 B SMEM (up to 3 CTAs/SM on 100 KB SMEM).
__global__ void __launch_bounds__(128, 2)
dnAtomQkvK(const float* x, const half* mod, const float* cosT, const float* sinT,
           const half* pw, uint16_t* qkv16, half* gate, int A) {
#if DNATOM_DEV
  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sX = dnSu(smem);
  const uint32_t sW0 = sX + 16384u;
  const uint32_t sW1 = sW0 + 8192u;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int a0 = (int)blockIdx.x * 64;
  const int samp = (int)blockIdx.y;

  // Prefetch first weight slice while normalizing x into sX.
  loadSliceAsync(sW0, pw, tid, false);

  const float* xs = x + (size_t)samp * (size_t)A * 128;
  uint16_t* qkv16s = qkv16 + (size_t)samp * (size_t)A * 3 * 128;
  half* gates = gate + (size_t)samp * (size_t)A * 128;

  // Stage 0: 4 warps process 64 rows (16 rows/warp, 1 row per iteration matches rmsModulateK warp reduction).
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int srow = warp * 16 + r;
    const int row = a0 + srow;
    if (row < A) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(xs + (size_t)row * 128) + lane);
      float s = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
      const float inv = rsqrtf(s * (1.f / 128.f) + ATOM_RMS_EPS);
      const half* mr = mod + (size_t)row * 6 * 128;
      const float4 sh = ld4h(mr, lane);           // shift = 0
      const float4 sc = ld4h(mr + 128, lane);     // scale = 1
      const __half2 h0 = __floats2half2_rn(v.x * inv * (1.f + sc.x) + sh.x, v.y * inv * (1.f + sc.y) + sh.y);
      const __half2 h1 = __floats2half2_rn(v.z * inv * (1.f + sc.z) + sh.z, v.w * inv * (1.f + sc.w) + sh.w);
      // 32 lanes * 4 halves = 128 halves -> lane/2 = c8 in 0..15, lane&1 selects lo/hi uint2.
      const int c8 = lane >> 1;
      const int halfOff = (lane & 1) << 3;
      *reinterpret_cast<uint2*>(smem + swz128<64>(srow, c8) + halfOff) =
          make_uint2(dnAsU32(h0), dnAsU32(h1));
    } else {
      const int c8 = lane >> 1;
      const int halfOff = (lane & 1) << 3;
      *reinterpret_cast<uint2*>(smem + swz128<64>(srow, c8) + halfOff) = make_uint2(0u, 0u);
    }
  }

  const int row0 = a0 + warp * 16 + g;
  const int row1 = row0 + 8;
  const bool v0 = row0 < A, v1 = row1 < A;
  // Preload RoPE cos/sin for rows (g, g+8), pairs (2t, 2t+1) and (8+2t, 8+2t+1).
  const float2 c0a = v0 ? __ldg(reinterpret_cast<const float2*>(cosT + (size_t)row0 * 16) + t) : make_float2(0.f, 0.f);
  const float2 s0a = v0 ? __ldg(reinterpret_cast<const float2*>(sinT + (size_t)row0 * 16) + t) : make_float2(0.f, 0.f);
  const float2 c0b = v0 ? __ldg(reinterpret_cast<const float2*>(cosT + (size_t)row0 * 16) + 4 + t) : make_float2(0.f, 0.f);
  const float2 s0b = v0 ? __ldg(reinterpret_cast<const float2*>(sinT + (size_t)row0 * 16) + 4 + t) : make_float2(0.f, 0.f);
  const float2 c1a = v1 ? __ldg(reinterpret_cast<const float2*>(cosT + (size_t)row1 * 16) + t) : make_float2(0.f, 0.f);
  const float2 s1a = v1 ? __ldg(reinterpret_cast<const float2*>(sinT + (size_t)row1 * 16) + t) : make_float2(0.f, 0.f);
  const float2 c1b = v1 ? __ldg(reinterpret_cast<const float2*>(cosT + (size_t)row1 * 16) + 4 + t) : make_float2(0.f, 0.f);
  const float2 s1b = v1 ? __ldg(reinterpret_cast<const float2*>(sinT + (size_t)row1 * 16) + 4 + t) : make_float2(0.f, 0.f);

#pragma unroll 1
  for (int sl = 0; sl < 16; ++sl) {
    dnCpWait<0>();
    __syncthreads();
    if (sl + 1 < 16) {
      loadSliceAsync((sl & 1) ? sW0 : sW1, pw + (size_t)(sl + 1) * 4096, tid, false);
    }
    const uint32_t sW = (sl & 1) ? sW1 : sW0;
    float acc[4][4];
    mma16x32x128(acc, sX, sW, warp, lane);

    const int part = sl >> 2;
    const int head = sl & 3;
    if (part < 2) {
      float sq0 = 0.f, sq1 = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        sq0 += (acc[nt][0] * acc[nt][0] + acc[nt][1] * acc[nt][1]);
        sq1 += (acc[nt][2] * acc[nt][2] + acc[nt][3] * acc[nt][3]);
      }
      sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 1);
      sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, 2);
      sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 1);
      sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, 2);
      const float inv0 = rsqrtf(sq0 * (1.f / 32.f) + ATOM_RMS_EPS);
      const float inv1 = rsqrtf(sq1 * (1.f / 32.f) + ATOM_RMS_EPS);
      // Pair nt=0 <-> nt=2 (cols 2t,2t+1 <-> 16+2t,16+2t+1) and nt=1 <-> nt=3 (8+2t,8+2t+1 <-> 24+2t,24+2t+1).
      if (v0) {
        uint32_t* d0 = reinterpret_cast<uint32_t*>(qkv16s + ((size_t)row0 * 3 + part) * 128 + head * 32);
        const float x0a = acc[0][0] * inv0, y0a = acc[0][1] * inv0;
        const float x1a = acc[2][0] * inv0, y1a = acc[2][1] * inv0;
        const float x0b = acc[1][0] * inv0, y0b = acc[1][1] * inv0;
        const float x1b = acc[3][0] * inv0, y1b = acc[3][1] * inv0;
        d0[t]      = dnPack2Bf(x0a * c0a.x - x1a * s0a.x, y0a * c0a.y - y1a * s0a.y);
        d0[4 + t]  = dnPack2Bf(x0b * c0b.x - x1b * s0b.x, y0b * c0b.y - y1b * s0b.y);
        d0[8 + t]  = dnPack2Bf(x1a * c0a.x + x0a * s0a.x, y1a * c0a.y + y0a * s0a.y);
        d0[12 + t] = dnPack2Bf(x1b * c0b.x + x0b * s0b.x, y1b * c0b.y + y0b * s0b.y);
      }
      if (v1) {
        uint32_t* d1 = reinterpret_cast<uint32_t*>(qkv16s + ((size_t)row1 * 3 + part) * 128 + head * 32);
        const float x0a = acc[0][2] * inv1, y0a = acc[0][3] * inv1;
        const float x1a = acc[2][2] * inv1, y1a = acc[2][3] * inv1;
        const float x0b = acc[1][2] * inv1, y0b = acc[1][3] * inv1;
        const float x1b = acc[3][2] * inv1, y1b = acc[3][3] * inv1;
        d1[t]      = dnPack2Bf(x0a * c1a.x - x1a * s1a.x, y0a * c1a.y - y1a * s1a.y);
        d1[4 + t]  = dnPack2Bf(x0b * c1b.x - x1b * s1b.x, y0b * c1b.y - y1b * s1b.y);
        d1[8 + t]  = dnPack2Bf(x1a * c1a.x + x0a * s1a.x, y1a * c1a.y + y0a * s1a.y);
        d1[12 + t] = dnPack2Bf(x1b * c1b.x + x0b * s1b.x, y1b * c1b.y + y0b * s1b.y);
      }
    } else if (part == 2) {
      if (v0) {
        uint32_t* d0 = reinterpret_cast<uint32_t*>(qkv16s + ((size_t)row0 * 3 + 2) * 128 + head * 32);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) d0[nt * 4 + t] = dnPack2Bf(acc[nt][0], acc[nt][1]);
      }
      if (v1) {
        uint32_t* d1 = reinterpret_cast<uint32_t*>(qkv16s + ((size_t)row1 * 3 + 2) * 128 + head * 32);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) d1[nt * 4 + t] = dnPack2Bf(acc[nt][2], acc[nt][3]);
      }
    } else {
      if (v0) {
        uint32_t* d0 = reinterpret_cast<uint32_t*>(gates + (size_t)row0 * 128 + head * 32);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) d0[nt * 4 + t] = dnPack2H(acc[nt][0], acc[nt][1]);
      }
      if (v1) {
        uint32_t* d1 = reinterpret_cast<uint32_t*>(gates + (size_t)row1 * 128 + head * 32);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) d1[nt * 4 + t] = dnPack2H(acc[nt][2], acc[nt][3]);
      }
    }
  }
#else
  (void)x; (void)mod; (void)cosT; (void)sinT; (void)pw; (void)qkv16; (void)gate; (void)A;
#endif
}

// Fused attnOut + x += mod[2]*att + rmsModulate(x, mod[shift=3, scale=4]) + ffnUp + SwiGLU + ffnDown + x += mod[5]*out.
// 128 threads (4 warps), 64 atoms/CTA, 40,960 B SMEM (2 CTAs/SM on 100 KB SMEM).
__global__ void __launch_bounds__(128, 2)
dnAtomFfnK(float* x, const half* ctxh, const half* mod, const half* pw, int A, int H) {
#if DNATOM_DEV
  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sX = dnSu(smem);
  const uint32_t sW = sX + 16384u;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int a0 = (int)blockIdx.x * 64;
  const int samp = (int)blockIdx.y;
  const int nChunks = H >> 5;
  const int totalSlices = 4 + 3 * nChunks;

  float* xs = x + (size_t)samp * (size_t)A * 128;
  const half* ctxs = ctxh + (size_t)samp * (size_t)A * 128;

  // Commit ctxh + W_ao slice 0 as group 0, then W_ao slice 1 as group 1, so cpWait<1>() guarantees both ctxh and sl=0.
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int u = k * 128 + tid;
    const int srow = u >> 4, c8 = u & 15;
    const int row = a0 + srow;
    const bool ok = row < A;
    dnCpAsync16(sX + swz128<64>(srow, c8),
                ok ? (ctxs + (size_t)row * 128 + c8 * 8) : ctxs, ok);
  }
  loadSliceNoCommit(sW, pw, tid, false);
  dnCpCommit();
  loadSliceAsync(sW + 8192u, pw + 4096, tid, false);

  const int row0 = a0 + warp * 16 + g;
  const int row1 = row0 + 8;
  const bool v0 = row0 < A, v1 = row1 < A;
  const half* mod0 = v0 ? (mod + (size_t)row0 * 6 * 128) : nullptr;
  const half* mod1 = v1 ? (mod + (size_t)row1 * 6 * 128) : nullptr;

  // Stage 1: attnOut (4 slices of 32 cols) + x += mod[2] * att + per-row sum-of-squares.
  float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
  for (int sl = 0; sl < 4; ++sl) {
    // Pipeline: wait until at most 1 pending group (sl=0..3 has 2 prefetches already in flight).
    dnCpWait<1>();
    __syncthreads();
    const uint32_t curW = sW + (uint32_t)((sl % 3) * 8192);
    float acc[4][4];
    mma16x32x128(acc, sX, curW, warp, lane);
    if (sl + 2 < totalSlices) {
      const int nsl = sl + 2;
      const bool isDn = (nsl >= 4) && (((nsl - 4) % 3) == 2);
      loadSliceAsync(sW + (uint32_t)((nsl % 3) * 8192), pw + (size_t)nsl * 4096, tid, isDn);
    }
    if (v0) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col = sl * 32 + nt * 8 + t * 2;
        float2 xv = *reinterpret_cast<const float2*>(xs + (size_t)row0 * 128 + col);
        const float2 m2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(mod0 + 2 * 128 + col)));
        xv.x += m2.x * acc[nt][0];
        xv.y += m2.y * acc[nt][1];
        *reinterpret_cast<float2*>(xs + (size_t)row0 * 128 + col) = xv;
        ss0 += xv.x * xv.x + xv.y * xv.y;
      }
    }
    if (v1) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col = sl * 32 + nt * 8 + t * 2;
        float2 xv = *reinterpret_cast<const float2*>(xs + (size_t)row1 * 128 + col);
        const float2 m2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(mod1 + 2 * 128 + col)));
        xv.x += m2.x * acc[nt][2];
        xv.y += m2.y * acc[nt][3];
        *reinterpret_cast<float2*>(xs + (size_t)row1 * 128 + col) = xv;
        ss1 += xv.x * xv.x + xv.y * xv.y;
      }
    }
  }

  // Wait for all warps to finish reading ctxh from sX before overwriting sX with modulated x.
  __syncthreads();
  ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 1);
  ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 2);
  ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 1);
  ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 2);
  const float inv0 = rsqrtf(ss0 * (1.f / 128.f) + ATOM_RMS_EPS);
  const float inv1 = rsqrtf(ss1 * (1.f / 128.f) + ATOM_RMS_EPS);

  // Rewrite sX with rmsModulate(x_new, mod[shift=3, scale=4]) (reload x_new from L1 cache).
#pragma unroll
  for (int sl = 0; sl < 4; ++sl) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col = sl * 32 + nt * 8 + t * 2;
      const int c8 = col >> 3;
      const int sub = t << 2;
      if (v0) {
        const float2 xv = *reinterpret_cast<const float2*>(xs + (size_t)row0 * 128 + col);
        const float2 sh = __half22float2(__ldg(reinterpret_cast<const __half2*>(mod0 + 3 * 128 + col)));
        const float2 sc = __half22float2(__ldg(reinterpret_cast<const __half2*>(mod0 + 4 * 128 + col)));
        const __half2 h = __floats2half2_rn(xv.x * inv0 * (1.f + sc.x) + sh.x, xv.y * inv0 * (1.f + sc.y) + sh.y);
        *reinterpret_cast<uint32_t*>(smem + swz128<64>(warp * 16 + g, c8) + sub) = dnAsU32(h);
      } else {
        *reinterpret_cast<uint32_t*>(smem + swz128<64>(warp * 16 + g, c8) + sub) = 0u;
      }
      if (v1) {
        const float2 xv = *reinterpret_cast<const float2*>(xs + (size_t)row1 * 128 + col);
        const float2 sh = __half22float2(__ldg(reinterpret_cast<const __half2*>(mod1 + 3 * 128 + col)));
        const float2 sc = __half22float2(__ldg(reinterpret_cast<const __half2*>(mod1 + 4 * 128 + col)));
        const __half2 h = __floats2half2_rn(xv.x * inv1 * (1.f + sc.x) + sh.x, xv.y * inv1 * (1.f + sc.y) + sh.y);
        *reinterpret_cast<uint32_t*>(smem + swz128<64>(warp * 16 + g + 8, c8) + sub) = dnAsU32(h);
      } else {
        *reinterpret_cast<uint32_t*>(smem + swz128<64>(warp * 16 + g + 8, c8) + sub) = 0u;
      }
    }
  }
  __syncthreads();

  // Stage 2+3: persistent output accumulator [16 N-tiles][4 FP32 regs] = 16 rows x 128 cols per warp.
  float outAcc[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    outAcc[nt][0] = outAcc[nt][1] = outAcc[nt][2] = outAcc[nt][3] = 0.f;
  }

  const int bRowOff = ((lane >> 4) & 1) * 8 + (lane & 7);
  const int bColAdd = (lane >> 3) & 1;

#pragma unroll 1
  for (int ch = 0; ch < nChunks; ++ch) {
    const int slG = 4 + ch * 3;
    const int slV = slG + 1;
    const int slD = slG + 2;

    // Wait for W_up_gate[ch] (at most 1 group still pending: W_up_val[ch]).
    dnCpWait<1>();
    __syncthreads();
    if (slD < totalSlices) {
      loadSliceAsync(sW + (uint32_t)((slD % 3) * 8192), pw + (size_t)slD * 4096, tid, true);
    }
    float gf[4][4];
    mma16x32x128(gf, sX, sW + (uint32_t)((slG % 3) * 8192), warp, lane);

    // Wait for W_up_val[ch] (at most 1 group still pending: W_dn[ch]).
    dnCpWait<1>();
    __syncthreads();
    if (slD + 1 < totalSlices) {
      loadSliceAsync(sW + (uint32_t)(((slD + 1) % 3) * 8192), pw + (size_t)(slD + 1) * 4096, tid, false);
    }
    float vf[4][4];
    mma16x32x128(vf, sX, sW + (uint32_t)((slV % 3) * 8192), warp, lane);

    // In-register SwiGLU -> m16n8k16 A-fragments (1:1 register identity, zero SMEM, zero shuffles).
    uint32_t a0[4], a1[4];
    a0[0] = dnPack2H(gf[0][0] * dnSigmTanh(gf[0][0]) * vf[0][0], gf[0][1] * dnSigmTanh(gf[0][1]) * vf[0][1]);
    a0[1] = dnPack2H(gf[0][2] * dnSigmTanh(gf[0][2]) * vf[0][2], gf[0][3] * dnSigmTanh(gf[0][3]) * vf[0][3]);
    a0[2] = dnPack2H(gf[1][0] * dnSigmTanh(gf[1][0]) * vf[1][0], gf[1][1] * dnSigmTanh(gf[1][1]) * vf[1][1]);
    a0[3] = dnPack2H(gf[1][2] * dnSigmTanh(gf[1][2]) * vf[1][2], gf[1][3] * dnSigmTanh(gf[1][3]) * vf[1][3]);
    a1[0] = dnPack2H(gf[2][0] * dnSigmTanh(gf[2][0]) * vf[2][0], gf[2][1] * dnSigmTanh(gf[2][1]) * vf[2][1]);
    a1[1] = dnPack2H(gf[2][2] * dnSigmTanh(gf[2][2]) * vf[2][2], gf[2][3] * dnSigmTanh(gf[2][3]) * vf[2][3]);
    a1[2] = dnPack2H(gf[3][0] * dnSigmTanh(gf[3][0]) * vf[3][0], gf[3][1] * dnSigmTanh(gf[3][1]) * vf[3][1]);
    a1[3] = dnPack2H(gf[3][2] * dnSigmTanh(gf[3][2]) * vf[3][2], gf[3][3] * dnSigmTanh(gf[3][3]) * vf[3][3]);

    // Wait for W_dn[ch] (at most 1 group pending when next chunk exists, else 0).
    if (ch + 1 < nChunks) { dnCpWait<1>(); }
    else { dnCpWait<0>(); }
    __syncthreads();
    if (slD + 2 < totalSlices) {
      loadSliceAsync(sW + (uint32_t)(((slD + 2) % 3) * 8192), pw + (size_t)(slD + 2) * 4096, tid, false);
    }
    const uint32_t curD = sW + (uint32_t)((slD % 3) * 8192);
#pragma unroll
    for (int nt = 0; nt < 16; nt += 2) {
      uint32_t b0[4], b1[4];
      dnLdsm4(b0, curD + swz32(nt * 8 + bRowOff, bColAdd));
      dnLdsm4(b1, curD + swz32(nt * 8 + bRowOff, 2 + bColAdd));
      dnMma16816(outAcc[nt],     a0, b0[0], b0[1]);
      dnMma16816(outAcc[nt],     a1, b1[0], b1[1]);
      dnMma16816(outAcc[nt + 1], a0, b0[2], b0[3]);
      dnMma16816(outAcc[nt + 1], a1, b1[2], b1[3]);
    }
  }

  // Stage 4: epilogue x += mod[5] * outAcc.
  if (v0) {
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int col = nt * 8 + t * 2;
      float2 xv = *reinterpret_cast<const float2*>(xs + (size_t)row0 * 128 + col);
      const float2 m5 = __half22float2(__ldg(reinterpret_cast<const __half2*>(mod0 + 5 * 128 + col)));
      xv.x += m5.x * outAcc[nt][0];
      xv.y += m5.y * outAcc[nt][1];
      *reinterpret_cast<float2*>(xs + (size_t)row0 * 128 + col) = xv;
    }
  }
  if (v1) {
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int col = nt * 8 + t * 2;
      float2 xv = *reinterpret_cast<const float2*>(xs + (size_t)row1 * 128 + col);
      const float2 m5 = __half22float2(__ldg(reinterpret_cast<const __half2*>(mod1 + 5 * 128 + col)));
      xv.x += m5.x * outAcc[nt][2];
      xv.y += m5.y * outAcc[nt][3];
      *reinterpret_cast<float2*>(xs + (size_t)row1 * 128 + col) = xv;
    }
  }
#else
  (void)x; (void)ctxh; (void)mod; (void)pw; (void)A; (void)H;
#endif
}

static bool probeSm80(int cc, const cudaFuncAttributes& a) {
  return cc >= 80 && a.numRegs > 4 && a.ptxVersion >= 80;
}

bool readyQkv(int cc) {
  if (cc < 80) return false;
  cudaFuncAttributes pa{}, a{};
  if (cudaFuncGetAttributes(&pa, dnAtomProbeK) != cudaSuccess || pa.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncGetAttributes(&a, dnAtomQkvK) != cudaSuccess || !probeSm80(cc, a) ||
      cudaFuncSetAttribute(dnAtomQkvK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QKV_SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool readyFfn(int cc) {
  if (cc < 80) return false;
  cudaFuncAttributes pa{}, a{};
  if (cudaFuncGetAttributes(&pa, dnAtomProbeK) != cudaSuccess || pa.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncGetAttributes(&a, dnAtomFfnK) != cudaSuccess || !probeSm80(cc, a) ||
      cudaFuncSetAttribute(dnAtomFfnK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)FFN_SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void packQkvW(const half* wqkvg, half* dst, cudaStream_t stream) {
  constexpr size_t N = (size_t)16 * 32 * 128;
  packQkvWK<<<(unsigned)((N + 255) / 256), 256, 0, stream>>>(wqkvg, dst);
}

void packFfnW(const half* wao, const half* wup, const half* wdn, half* dst, int H, cudaStream_t stream) {
  if (H < 64 || (H & 31) != 0) return;
  const int nChunks = H >> 5;
  const size_t N = (size_t)(4 + 3 * nChunks) * 4096;
  packFfnWK<<<(unsigned)((N + 255) / 256), 256, 0, stream>>>(wao, wup, wdn, dst, H);
}

void launchQkv(const float* x, const half* mod, const float* cosT, const float* sinT,
               const half* pw, uint16_t* qkv16, half* gate, int A, int S, cudaStream_t stream) {
  if (A <= 0 || S <= 0) return;
  dim3 grid((unsigned)((A + 63) / 64), (unsigned)S);
  dnAtomQkvK<<<grid, 128, QKV_SMEM, stream>>>(x, mod, cosT, sinT, pw, qkv16, gate, A);
}

void launchFfn(float* x, const half* ctxh, const half* mod, const half* pw,
               int A, int H, int S, cudaStream_t stream) {
  if (A <= 0 || S <= 0 || H < 64 || (H & 31) != 0) return;
  dim3 grid((unsigned)((A + 63) / 64), (unsigned)S);
  dnAtomFfnK<<<grid, 128, FFN_SMEM, stream>>>(x, ctxh, mod, pw, A, H);
}

}  // namespace dnatom
#endif
