// deadqk_tu.cu - Separate translation unit for Dead-QK Head Collapse kernels.
// Empty TU when LF_DEAD_QK_HEADS == 0.
// 16-bit kernels compile on sm_80+ (sm_80/86/89/90a/100a/120a/121a);
// 8-bit ada384 kernels compile on sm_89 and sm_120/sm_121 (the exact ada384 targets).
// Verified 0 bytes spill across all architectures.
#include "deadqk.h"
#if LF_DEAD_QK_HEADS
#include <algorithm>
#include <cmath>
#include <mutex>
#include <type_traits>

namespace deadqk {

constexpr int D = 32;
constexpr int BQ = 256;
constexpr int RR = 4;
constexpr int BQ_S = 64;
constexpr int RR_S = 2;

// 16-bit Big stage: P[256 x 32] (16 KB) + V[4 x 32 x 32] (8 KB) = 24 KB/stage; ST=2 -> 48 KB (2 CTAs/SM)
constexpr int BK16 = 32;
constexpr size_t P16_BYTES    = (size_t)BQ * BK16 * 2;       // 16,384 B
constexpr size_t V16_BYTES    = (size_t)RR * BK16 * D * 2;   //  8,192 B
constexpr size_t STAGE16      = P16_BYTES + V16_BYTES;       // 24,576 B
constexpr size_t SMEM16_ST2   = 2 * STAGE16;                 // 49,152 B
// 16-bit Small stage: P[64 x 32] (4 KB) + V[2 x 32 x 32] (4 KB) = 8 KB/stage; ST=2 -> 16 KB (6-10 CTAs/SM)
constexpr size_t P16_S_BYTES  = (size_t)BQ_S * BK16 * 2;     //  4,096 B
constexpr size_t V16_S_BYTES  = (size_t)RR_S * BK16 * D * 2; //  4,096 B
constexpr size_t STAGE16_S    = P16_S_BYTES + V16_S_BYTES;   //  8,192 B
constexpr size_t SMEM16_S_ST2 = 2 * STAGE16_S;               // 16,384 B

// 8-bit ada384 Big stage: P8[256 x 64] (16 KB) + Vt8[4 x 32 x 64] (8 KB) = 24 KB/stage; ST=2 -> 48 KB (2 CTAs/SM)
constexpr int BK8 = 64;
constexpr size_t P8_BYTES    = (size_t)BQ * BK8;             // 16,384 B
constexpr size_t V8_BYTES    = (size_t)RR * D * BK8;         //  8,192 B
constexpr size_t STAGE8      = P8_BYTES + V8_BYTES;          // 24,576 B
constexpr size_t SMEM8_ST2   = 2 * STAGE8;                   // 49,152 B
// 8-bit ada384 Small stage: P8[64 x 64] (4 KB) + Vt8[2 x 32 x 64] (4 KB) = 8 KB/stage; ST=2 -> 16 KB (6 CTAs/SM)
constexpr size_t P8_S_BYTES  = (size_t)BQ_S * BK8;           //  4,096 B
constexpr size_t V8_S_BYTES  = (size_t)RR_S * D * BK8;       //  4,096 B
constexpr size_t STAGE8_S    = P8_S_BYTES + V8_S_BYTES;      //  8,192 B
constexpr size_t SMEM8_S_ST2 = 2 * STAGE8_S;                 // 16,384 B

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DEADQK_DEV16 1
#else
#define DEADQK_DEV16 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define DEADQK_DEV8 1
#else
#define DEADQK_DEV8 0
#endif

#if DEADQK_DEV16
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t asU32(__nv_bfloat162 b) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&b)); return u; }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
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
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t notFiniteH2(uint32_t u) {
  return (((u & 0x7C00u) == 0x7C00u) | ((u & 0x7C000000u) == 0x7C000000u)) ? 1u : 0u;
}
__device__ __forceinline__ int sw32(int row, int c8) { return row * 32 + ((c8 ^ ((row >> 1) & 3)) << 3); }
#endif

#if DEADQK_DEV8
__device__ __forceinline__ float sigmTanh(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ void mma16832e8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned short f2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint4 ldcs16(const void* src) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
  return v;
}
__device__ __forceinline__ void stcs16(void* dst, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ int sw64b(int row, int c16) { return (row << 6) + ((c16 ^ ((row >> 1) & 3)) << 4); }
__device__ __forceinline__ int v8Off(int dim, int k16) { return (dim << 6) + ((k16 ^ ((dim >> 1) & 3)) << 4); }
#endif

// ============================================================================
// Weight-load dynamic scanner (exact FP16 zero test) & head-axis permuters
// ============================================================================
__global__ void scanHeadNonZeroK(const float* __restrict__ w, int H, int D, int C, int* __restrict__ nonZero) {
  const int h = (int)blockIdx.x;
  if (h >= H) return;
  const size_t elems = (size_t)D * (size_t)C;
  const float* p = w + (size_t)h * elems;
  int nz = 0;
  for (size_t i = threadIdx.x; i < elems; i += blockDim.x) {
    // Exact zero after --fast FP16 weight conversion (|w| < 2.98e-8 rounds to exact 0.0h in Wh()).
    // NaN has exponent 0x7C00 != 0 so NaN is conservatively treated as non-zero.
    if ((__half_as_ushort(__float2half(p[i])) & 0x7FFFu) != 0u) { nz = 1; break; }
  }
  if (__syncthreads_or(nz)) {
    if (threadIdx.x == 0) nonZero[h] = 1;
  }
}

__global__ void permuteHeadMajorK(const float* __restrict__ src, float* __restrict__ dst,
                                  const int* __restrict__ perm, int H, size_t blockElems) {
  const size_t total = (size_t)H * blockElems;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (size_t)gridDim.x * blockDim.x) {
    const int newH = (int)(t / blockElems);
    const size_t off = t - (size_t)newH * blockElems;
    dst[t] = src[(size_t)perm[newH] * blockElems + off];
  }
}

__global__ void permuteChannelHeadK(const float* __restrict__ src, float* __restrict__ dst,
                                    const int* __restrict__ perm, int C, int H, int D) {
  const size_t total = (size_t)C * (size_t)H * (size_t)D;
  const int Wd = H * D;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)(t / Wd);
    const int rem = (int)(t - (size_t)c * Wd);
    const int newH = rem / D;
    const int d = rem - newH * D;
    dst[t] = src[((size_t)c * H + perm[newH]) * D + d];
  }
}

// ============================================================================
// 16-bit Pass 1: O(N^2) exact FP32 softmax of bias[liveHeads..heads-1] -> P (half, tail zero-padded)
// ============================================================================
__global__ void __launch_bounds__(256)
softmaxDead16K(const half* __restrict__ bias, half* __restrict__ P,
               int liveHeads, int nDead, int n, int stride) {
#if DEADQK_DEV16
  const int warpId = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
  const int dh = warpId / n;
  const int q  = warpId - dh * n;
  if (dh >= nDead) return;
  const int h = liveHeads + dh;
  const half* bRow = bias + ((size_t)h * n + q) * stride;
  half* pRow = P + ((size_t)dh * n + q) * stride;
  float mx = -INFINITY;
  for (int j = lane; j < n; j += 32) mx = fmaxf(mx, __half2float(bRow[j]));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
  float s = 0.f;
  for (int j = lane; j < n; j += 32) s += exp2f(__half2float(bRow[j]) - mx);
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
  const float inv = 1.f / s;
  for (int j = lane; j < stride; j += 32) {
    pRow[j] = (j < n) ? __float2half(exp2f(__half2float(bRow[j]) - mx) * inv) : __float2half(0.f);
  }
#else
  (void)bias; (void)P; (void)liveHeads; (void)nDead; (void)n; (void)stride;
  __trap();
#endif
}

// ============================================================================
// 16-bit Pass 2: BQ=256, RR=4 (BM=256, BN=128), BK=32, ST=2 (48 KB SMEM, 2 CTAs/SM, 0 B spill!)
// ============================================================================
template <class OT>
__global__ void __launch_bounds__(256, 2)
deadQkPv16K(const half* __restrict__ qkvg, const half* __restrict__ P, int pStride,
            OT* __restrict__ out, int liveHeads, int nDead,
            int n, int heads, size_t rowsTotal, size_t rowStride, size_t posStride,
            size_t outRowStride, size_t outPosStride, unsigned* __restrict__ pvOvf) {
#if DEADQK_DEV16
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int warpM = warp >> 1;
  const int warpR = warp & 1;

  uint32_t accH[2][4][4][2] = {};
  {
    const int q0 = (int)blockIdx.x * BQ;
    const size_t rb = (size_t)blockIdx.y;
    const int dh = (int)blockIdx.z;
    const int h  = liveHeads + dh;
    const int Wd = heads * D;

    const int pr0 = tid >> 2, pc8 = tid & 3;
    const uint32_t pDst0 = sb + (uint32_t)(sw32(pr0, pc8) * 2);
    const size_t pOff0 = ((size_t)dh * n + (size_t)(q0 + pr0)) * (size_t)pStride + (size_t)(pc8 * 8);
    const int pRem = n - (q0 + pr0);

    const int vrg0 = pr0 >> 5, vkr = pr0 & 31;
    const size_t vrl0 = rb * (size_t)RR + (size_t)vrg0;
    const bool vL0 = vrl0 < rowsTotal, vL1 = (vrl0 + 2) < rowsTotal;
    const uint32_t vDst0 = sb + (uint32_t)(P16_BYTES + vrg0 * (BK16 * D * 2) + sw32(vkr, pc8) * 2);
    const size_t vColOff = (size_t)(2 * Wd + h * D + pc8 * 8);

    auto issueTile = [&](int tile, uint32_t soff, bool checkTail) {
      const int j0 = tile * BK16;
      const bool jOk = !checkTail || (j0 + pc8 * 8 < n);
      const size_t pStep64 = (size_t)64 * pStride;
      cpAsync16(pDst0 + soff,          (pRem > 0   && jOk) ? (P + (pOff0 + (size_t)j0))               : P, pRem > 0   && jOk);
      cpAsync16(pDst0 + 4096u + soff,  (pRem > 64  && jOk) ? (P + (pOff0 + pStep64 + (size_t)j0))     : P, pRem > 64  && jOk);
      cpAsync16(pDst0 + 8192u + soff,  (pRem > 128 && jOk) ? (P + (pOff0 + 2 * pStep64 + (size_t)j0)) : P, pRem > 128 && jOk);
      cpAsync16(pDst0 + 12288u + soff, (pRem > 192 && jOk) ? (P + (pOff0 + 3 * pStep64 + (size_t)j0)) : P, pRem > 192 && jOk);
      const bool kOk = !checkTail || (j0 + vkr < n);
      const size_t vOff = (size_t)(j0 + vkr) * posStride;
      cpAsync16(vDst0 + soff,         (vL0 && kOk) ? (qkvg + vrl0 * rowStride + vColOff + vOff)        : qkvg, vL0 && kOk);
      cpAsync16(vDst0 + 4096u + soff, (vL1 && kOk) ? (qkvg + (vrl0 + 2) * rowStride + vColOff + vOff)  : qkvg, vL1 && kOk);
      cpCommit();
    };

    const int tiles = (n + BK16 - 1) / BK16;
    if (tiles > 0) issueTile(0, 0u, tiles == 1);

    const int pRowL = warpM * 64 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const uint32_t pLd0 = sb + (uint32_t)(sw32(pRowL, lane >> 4) * 2);
    const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
    const uint32_t vLd0 = sb + (uint32_t)(P16_BYTES + (warpR * 2) * (BK16 * D * 2) + sw32(vRowL, lane >> 4) * 2);
    constexpr uint32_t V_ROW_BYTES = (uint32_t)(BK16 * D * 2);

    int st = 0;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
      if (tile + 1 < tiles) issueTile(tile + 1, (uint32_t)(st ^ 1) * (uint32_t)STAGE16, tile + 1 == tiles - 1);
      if (tile + 1 < tiles) cpWait<1>(); else cpWait<0>();
      __syncthreads();
      const uint32_t soff = (uint32_t)st * (uint32_t)STAGE16;
      uint32_t pa[4], vb[4];
#pragma unroll 1
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t pBaseLd = (pLd0 ^ (kh * 32u)) + soff;
        const uint32_t vOff = soff + (uint32_t)(kh * 16 * 32 * 2);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          ldsm4(pa, pBaseLd + (uint32_t)(mt * 16 * 32 * 2));
          ldsm4t(vb, vLd0 + vOff);
          mma16816h(accH[0][mt][0], pa, vb[0], vb[1]);
          mma16816h(accH[0][mt][1], pa, vb[2], vb[3]);
          ldsm4t(vb, (vLd0 ^ 32u) + vOff);
          mma16816h(accH[0][mt][2], pa, vb[0], vb[1]);
          mma16816h(accH[0][mt][3], pa, vb[2], vb[3]);
          ldsm4t(vb, vLd0 + V_ROW_BYTES + vOff);
          mma16816h(accH[1][mt][0], pa, vb[0], vb[1]);
          mma16816h(accH[1][mt][1], pa, vb[2], vb[3]);
          ldsm4t(vb, ((vLd0 + V_ROW_BYTES) ^ 32u) + vOff);
          mma16816h(accH[1][mt][2], pa, vb[0], vb[1]);
          mma16816h(accH[1][mt][3], pa, vb[2], vb[3]);
        }
      }
      __syncthreads();
      st ^= 1;
    }
  }

  const int q0 = (int)blockIdx.x * BQ;
  const size_t rb = (size_t)blockIdx.y;
  const int h = liveHeads + (int)blockIdx.z;
  const int Wd = heads * D;
  uint8_t* Os = smem + (size_t)warp * (16 * 64);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  uint32_t bad = 0u;
#pragma unroll
  for (int lr = 0; lr < 2; ++lr) {
    const size_t rl = rb * (size_t)RR + (size_t)(warpR * 2 + lr);
    if (rl >= rowsTotal) continue;
    const half* gBase = qkvg + rl * rowStride + (size_t)(3 * Wd + h * D);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int qm = q0 + warpM * 64 + mt * 16;
      const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
      for (int u = lane; u < 64; u += 32) {
        const int r = u >> 2, c8 = u & 3, qi = qm + r;
        uint4 v = (qi < n) ? *reinterpret_cast<const uint4*>(gBase + (size_t)qi * posStride + c8 * 8) : uint4{0, 0, 0, 0};
        *reinterpret_cast<uint4*>(Os + r * 64 + ((c8 ^ ((r >> 1) & 3)) << 4)) = v;
      }
      __syncwarp();
      const int i0 = qm + g, i1 = i0 + 8;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const uint32_t g0u = *reinterpret_cast<const uint32_t*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4);
        const uint32_t g1u = *reinterpret_cast<const uint32_t*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4);
        const uint32_t o0u = accH[lr][mt][et][0], o1u = accH[lr][mt][et][1];
        if (i0 < n) bad |= notFiniteH2(o0u) | notFiniteH2(g0u);
        if (i1 < n) bad |= notFiniteH2(o1u) | notFiniteH2(g1u);
        const float2 a0 = __half22float2(asH2(g0u)), a1 = __half22float2(asH2(g1u));
        const float2 f0 = __half22float2(asH2(o0u)), f1 = __half22float2(asH2(o1u));
        *reinterpret_cast<OT2*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4) = cv(f0.x * sigm(a0.x), f0.y * sigm(a0.y));
        *reinterpret_cast<OT2*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = cv(f1.x * sigm(a1.x), f1.y * sigm(a1.y));
      }
      __syncwarp();
#pragma unroll
      for (int u = lane; u < 64; u += 32) {
        const int r = u >> 2, c8 = u & 3, i = qm + r;
        if (i < n) {
          *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + (size_t)h * D + c8 * 8) =
              *reinterpret_cast<const uint4*>(Os + r * 64 + ((c8 ^ ((r >> 1) & 3)) << 4));
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)P; (void)pStride; (void)out; (void)liveHeads; (void)nDead;
  (void)n; (void)heads; (void)rowsTotal; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)pvOvf;
  __trap();
#endif
}

// ============================================================================
// 16-bit Pass 2 (Small/High-Occupancy): BQ=64, RR=2 (BM=64, BN=64), 2 warps, 16 KB SMEM (6-10 CTAs/SM)
// ============================================================================
template <class OT>
__global__ void __launch_bounds__(64, 6)
deadQkPv16SmallK(const half* __restrict__ qkvg, const half* __restrict__ P, int pStride,
                 OT* __restrict__ out, int liveHeads, int nDead,
                 int n, int heads, size_t rowsTotal, size_t rowStride, size_t posStride,
                 size_t outRowStride, size_t outPosStride, unsigned* __restrict__ pvOvf) {
#if DEADQK_DEV16
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  uint32_t accH[2][2][4][2] = {};
  {
    const int q0 = (int)blockIdx.x * BQ_S;
    const size_t rb = (size_t)blockIdx.y;
    const int dh = (int)blockIdx.z;
    const int h  = liveHeads + dh;
    const int Wd = heads * D;

    const int pr0 = tid >> 2, pc8 = tid & 3; // pr0 in 0..15, pc8 in 0..3
    const uint32_t pDst0 = sb + (uint32_t)(sw32(pr0, pc8) * 2);
    const size_t pOff0 = ((size_t)dh * n + (size_t)(q0 + pr0)) * (size_t)pStride + (size_t)(pc8 * 8);
    const int pRem = n - (q0 + pr0);

    const size_t vrl0 = rb * (size_t)RR_S;
    const bool vL0 = vrl0 < rowsTotal, vL1 = (vrl0 + 1) < rowsTotal;
    const uint32_t vDst0 = sb + (uint32_t)(P16_S_BYTES + sw32(pr0, pc8) * 2);
    const size_t vColOff = (size_t)(2 * Wd + h * D + pc8 * 8);

    auto issueTile = [&](int tile, uint32_t soff, bool checkTail) {
      const int j0 = tile * BK16;
      const bool jOk = !checkTail || (j0 + pc8 * 8 < n);
      const size_t pStep16 = (size_t)16 * pStride;
      cpAsync16(pDst0 + soff,         (pRem > 0  && jOk) ? (P + (pOff0 + (size_t)j0))               : P, pRem > 0  && jOk);
      cpAsync16(pDst0 + 1024u + soff, (pRem > 16 && jOk) ? (P + (pOff0 + pStep16 + (size_t)j0))     : P, pRem > 16 && jOk);
      cpAsync16(pDst0 + 2048u + soff, (pRem > 32 && jOk) ? (P + (pOff0 + 2 * pStep16 + (size_t)j0)) : P, pRem > 32 && jOk);
      cpAsync16(pDst0 + 3072u + soff, (pRem > 48 && jOk) ? (P + (pOff0 + 3 * pStep16 + (size_t)j0)) : P, pRem > 48 && jOk);
      const bool kOk0 = !checkTail || (j0 + pr0 < n);
      const bool kOk1 = !checkTail || (j0 + pr0 + 16 < n);
      const size_t vOff0 = (size_t)(j0 + pr0) * posStride;
      const size_t vOff1 = vOff0 + (size_t)16 * posStride;
      cpAsync16(vDst0 + soff,         (vL0 && kOk0) ? (qkvg + vrl0 * rowStride + vColOff + vOff0)        : qkvg, vL0 && kOk0);
      cpAsync16(vDst0 + 1024u + soff, (vL0 && kOk1) ? (qkvg + vrl0 * rowStride + vColOff + vOff1)        : qkvg, vL0 && kOk1);
      cpAsync16(vDst0 + 2048u + soff, (vL1 && kOk0) ? (qkvg + (vrl0 + 1) * rowStride + vColOff + vOff0)  : qkvg, vL1 && kOk0);
      cpAsync16(vDst0 + 3072u + soff, (vL1 && kOk1) ? (qkvg + (vrl0 + 1) * rowStride + vColOff + vOff1)  : qkvg, vL1 && kOk1);
      cpCommit();
    };

    const int tiles = (n + BK16 - 1) / BK16;
    if (tiles > 0) issueTile(0, 0u, tiles == 1);

    const int pRowL = warp * 32 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const uint32_t pLd0 = sb + (uint32_t)(sw32(pRowL, lane >> 4) * 2);
    const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
    const uint32_t vLd0 = sb + (uint32_t)(P16_S_BYTES + sw32(vRowL, lane >> 4) * 2);
    constexpr uint32_t V_ROW_BYTES = (uint32_t)(BK16 * D * 2);

    int st = 0;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
      if (tile + 1 < tiles) issueTile(tile + 1, (uint32_t)(st ^ 1) * (uint32_t)STAGE16_S, tile + 1 == tiles - 1);
      if (tile + 1 < tiles) cpWait<1>(); else cpWait<0>();
      __syncthreads();
      const uint32_t soff = (uint32_t)st * (uint32_t)STAGE16_S;
      uint32_t pa[4], vb[4];
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t pBaseLd = (pLd0 ^ (kh * 32u)) + soff;
        const uint32_t vOff = soff + (uint32_t)(kh * 16 * 32 * 2);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          ldsm4(pa, pBaseLd + (uint32_t)(mt * 16 * 32 * 2));
          ldsm4t(vb, vLd0 + vOff);
          mma16816h(accH[0][mt][0], pa, vb[0], vb[1]);
          mma16816h(accH[0][mt][1], pa, vb[2], vb[3]);
          ldsm4t(vb, (vLd0 ^ 32u) + vOff);
          mma16816h(accH[0][mt][2], pa, vb[0], vb[1]);
          mma16816h(accH[0][mt][3], pa, vb[2], vb[3]);
          ldsm4t(vb, vLd0 + V_ROW_BYTES + vOff);
          mma16816h(accH[1][mt][0], pa, vb[0], vb[1]);
          mma16816h(accH[1][mt][1], pa, vb[2], vb[3]);
          ldsm4t(vb, ((vLd0 + V_ROW_BYTES) ^ 32u) + vOff);
          mma16816h(accH[1][mt][2], pa, vb[0], vb[1]);
          mma16816h(accH[1][mt][3], pa, vb[2], vb[3]);
        }
      }
      __syncthreads();
      st ^= 1;
    }
  }

  const int q0 = (int)blockIdx.x * BQ_S;
  const size_t rb = (size_t)blockIdx.y;
  const int h = liveHeads + (int)blockIdx.z;
  const int Wd = heads * D;
  uint8_t* Os = smem + (size_t)warp * (16 * 64);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  uint32_t bad = 0u;
#pragma unroll
  for (int lr = 0; lr < 2; ++lr) {
    const size_t rl = rb * (size_t)RR_S + (size_t)lr;
    if (rl >= rowsTotal) continue;
    const half* gBase = qkvg + rl * rowStride + (size_t)(3 * Wd + h * D);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int qm = q0 + warp * 32 + mt * 16;
      const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
      for (int u = lane; u < 64; u += 32) {
        const int r = u >> 2, c8 = u & 3, qi = qm + r;
        uint4 v = (qi < n) ? *reinterpret_cast<const uint4*>(gBase + (size_t)qi * posStride + c8 * 8) : uint4{0, 0, 0, 0};
        *reinterpret_cast<uint4*>(Os + r * 64 + ((c8 ^ ((r >> 1) & 3)) << 4)) = v;
      }
      __syncwarp();
      const int i0 = qm + g, i1 = i0 + 8;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const uint32_t g0u = *reinterpret_cast<const uint32_t*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4);
        const uint32_t g1u = *reinterpret_cast<const uint32_t*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4);
        const uint32_t o0u = accH[lr][mt][et][0], o1u = accH[lr][mt][et][1];
        if (i0 < n) bad |= notFiniteH2(o0u) | notFiniteH2(g0u);
        if (i1 < n) bad |= notFiniteH2(o1u) | notFiniteH2(g1u);
        const float2 a0 = __half22float2(asH2(g0u)), a1 = __half22float2(asH2(g1u));
        const float2 f0 = __half22float2(asH2(o0u)), f1 = __half22float2(asH2(o1u));
        *reinterpret_cast<OT2*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4) = cv(f0.x * sigm(a0.x), f0.y * sigm(a0.y));
        *reinterpret_cast<OT2*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = cv(f1.x * sigm(a1.x), f1.y * sigm(a1.y));
      }
      __syncwarp();
#pragma unroll
      for (int u = lane; u < 64; u += 32) {
        const int r = u >> 2, c8 = u & 3, i = qm + r;
        if (i < n) {
          *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + (size_t)h * D + c8 * 8) =
              *reinterpret_cast<const uint4*>(Os + r * 64 + ((c8 ^ ((r >> 1) & 3)) << 4));
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)P; (void)pStride; (void)out; (void)liveHeads; (void)nDead;
  (void)n; (void)heads; (void)rowsTotal; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)pvOvf;
  __trap();
#endif
}

// ============================================================================
// 8-bit ada384 Pass 1: O(N^2) exact FP32 softmax of E5M2 bias8 -> E4M3 P8 * 128
// ============================================================================
__global__ void __launch_bounds__(256)
softmaxDead8K(const uint8_t* __restrict__ bias8, __nv_fp8_e4m3* __restrict__ P8,
              int liveHeads, int nDead, int n, int NQ, int NK) {
#if DEADQK_DEV8
  const int warpId = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
  const int dh = warpId / n;
  const int q  = warpId - dh * n;
  if (dh >= nDead) return;
  const int h = liveHeads + dh;
  const uint8_t* bRow = bias8 + ((size_t)h * NQ + q) * NK;
  __nv_fp8_e4m3* pRow = P8 + ((size_t)dh * NQ + q) * NK;
  auto b2f = [](uint8_t b) -> float {
    uint16_t h16 = (uint16_t)b << 8;
    __half hh = *reinterpret_cast<const __half*>(&h16);
    return __half2float(hh);
  };
  float mx = -INFINITY;
  for (int j = lane; j < n; j += 32) mx = fmaxf(mx, b2f(bRow[j]));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
  float s = 0.f;
  for (int j = lane; j < n; j += 32) s += exp2f(b2f(bRow[j]) - mx);
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
  const float inv128 = 128.f / s;
  for (int j = lane; j < NK; j += 32) {
    float p = (j < n) ? (exp2f(b2f(bRow[j]) - mx) * inv128) : 0.f;
    pRow[j] = __nv_fp8_e4m3(p);
  }
#else
  (void)bias8; (void)P8; (void)liveHeads; (void)nDead; (void)n; (void)NQ; (void)NK;
  __trap();
#endif
}

// ============================================================================
// 8-bit ada384 Pass 2: BQ=256, RR=4 (BM=256, BN=128), BK=64, ST=2 (48 KB SMEM, 2 CTAs/SM, 0 B spill!)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
deadQkPv8K(const __nv_fp8_e4m3* __restrict__ Vt8, const __nv_fp8_e4m3* __restrict__ G8,
           const __nv_fp8_e4m3* __restrict__ P8, __nv_fp8_e4m3* __restrict__ out8,
           int liveHeads, int n, int NQ, int NK, int heads, unsigned* __restrict__ ovf) {
#if DEADQK_DEV8
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int warpM = warp >> 1;
  const int warpR = warp & 1;

  uint32_t accH[2][4][4][2] = {};
  {
    const int q0 = (int)blockIdx.x * BQ;
    const size_t rb = (size_t)blockIdx.y;
    const int dh = (int)blockIdx.z;
    const int h  = liveHeads + dh;
    const int Wd = heads * D;

    const int pr0 = tid >> 2, c16 = tid & 3;
    const uint32_t pDst0 = sb + (uint32_t)sw64b(pr0, c16);
    const uint8_t* pPtr = reinterpret_cast<const uint8_t*>(P8);
    const size_t pOff0 = ((size_t)dh * (size_t)NQ + (size_t)(q0 + pr0)) * (size_t)NK + (size_t)(c16 << 4);
    const int pRem = n - (q0 + pr0);

    const int vrg0 = pr0 >> 5, vdim = pr0 & 31;
    const size_t vrl0 = rb * (size_t)RR + (size_t)vrg0;
    const bool vL0 = vrl0 < (size_t)n, vL1 = (vrl0 + 2) < (size_t)n;
    const uint32_t vDst0 = sb + (uint32_t)(P8_BYTES + vrg0 * (D * BK8) + v8Off(vdim, c16));
    const uint8_t* vPtr = reinterpret_cast<const uint8_t*>(Vt8);
    const size_t vOff0 = (vrl0 * (size_t)Wd + (size_t)(h * D + vdim)) * (size_t)NK + (size_t)(c16 << 4);
    const size_t vRowStep = (size_t)2 * (size_t)Wd * (size_t)NK;

    auto issueTile = [&](int tile, uint32_t soff) {
      const size_t j0 = (size_t)tile * BK8;
      const size_t pStep64 = (size_t)64 * NK;
      cpAsync16(pDst0 + soff,          pRem > 0   ? (pPtr + (pOff0 + j0))               : pPtr, pRem > 0);
      cpAsync16(pDst0 + 4096u + soff,  pRem > 64  ? (pPtr + (pOff0 + pStep64 + j0))     : pPtr, pRem > 64);
      cpAsync16(pDst0 + 8192u + soff,  pRem > 128 ? (pPtr + (pOff0 + 2 * pStep64 + j0)) : pPtr, pRem > 128);
      cpAsync16(pDst0 + 12288u + soff, pRem > 192 ? (pPtr + (pOff0 + 3 * pStep64 + j0)) : pPtr, pRem > 192);
      cpAsync16(vDst0 + soff,         vL0 ? (vPtr + (vOff0 + j0))             : vPtr, vL0);
      cpAsync16(vDst0 + 4096u + soff, vL1 ? (vPtr + (vOff0 + vRowStep + j0))  : vPtr, vL1);
      cpCommit();
    };

    const int tiles = NK >> 6;
    if (tiles > 0) issueTile(0, 0u);

    const int pRowL = warpM * 64 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const uint32_t pLd0 = sb + (uint32_t)sw64b(pRowL, lane >> 4);
    const int vDimL = ((lane >> 4) << 3) + (lane & 7), vK16 = (lane >> 3) & 1;
    const uint32_t vLd0 = sb + (uint32_t)(P8_BYTES + (warpR * 2) * (D * BK8) + v8Off(vDimL, vK16));
    constexpr uint32_t V8_ROW_BYTES = (uint32_t)(D * BK8);

    int st = 0;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
      if (tile + 1 < tiles) issueTile(tile + 1, (uint32_t)(st ^ 1) * (uint32_t)STAGE8);
      if (tile + 1 < tiles) cpWait<1>(); else cpWait<0>();
      __syncthreads();
      const uint32_t soff = (uint32_t)st * (uint32_t)STAGE8;
      uint32_t pa[4], vb[4];
#pragma unroll 1
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t pBaseLd = (pLd0 ^ (kh * 32u)) + soff;
        const uint32_t vXor = (kh == 0) ? 0u : 32u;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          ldsm4(pa, pBaseLd + (uint32_t)(mt * 16 * 64));
          ldsm4(vb, (vLd0 ^ vXor) + soff);
          mma16832e8h(accH[0][mt][0], pa, vb[0], vb[1]);
          mma16832e8h(accH[0][mt][1], pa, vb[2], vb[3]);
          ldsm4(vb, ((vLd0 + 1024u) ^ vXor) + soff);
          mma16832e8h(accH[0][mt][2], pa, vb[0], vb[1]);
          mma16832e8h(accH[0][mt][3], pa, vb[2], vb[3]);
          ldsm4(vb, ((vLd0 + V8_ROW_BYTES) ^ vXor) + soff);
          mma16832e8h(accH[1][mt][0], pa, vb[0], vb[1]);
          mma16832e8h(accH[1][mt][1], pa, vb[2], vb[3]);
          ldsm4(vb, ((vLd0 + V8_ROW_BYTES + 1024u) ^ vXor) + soff);
          mma16832e8h(accH[1][mt][2], pa, vb[0], vb[1]);
          mma16832e8h(accH[1][mt][3], pa, vb[2], vb[3]);
        }
      }
      __syncthreads();
      st ^= 1;
    }
  }

  const int q0E = (int)blockIdx.x * BQ;
  const size_t rbE = (size_t)blockIdx.y;
  const int hE = liveHeads + (int)blockIdx.z;
  uint8_t* Os = smem + (size_t)warp * (16 * 48);
  constexpr float inv128 = 1.f / 128.f;
  uint32_t bad = 0u;
#pragma unroll
  for (int lr = 0; lr < 2; ++lr) {
    const size_t rl = rbE * (size_t)RR + (size_t)(warpR * 2 + lr);
    if (rl >= (size_t)n) continue;
    const size_t hmOff = (rl * heads + hE) * (size_t)n * D;
    const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + hmOff;
    uint8_t* oBase = reinterpret_cast<uint8_t*>(out8) + hmOff;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int qm = q0E + warpM * 64 + mt * 16;
      const int r = lane >> 1, c16 = (lane & 1) << 4;
      const int qi = qm + r;
      if (qi < n) *reinterpret_cast<uint4*>(Os + r * 48 + c16) = ldcs16(gBase + (size_t)qi * D + c16);
      else        *reinterpret_cast<uint4*>(Os + r * 48 + c16) = make_uint4(0, 0, 0, 0);
      __syncwarp();
      const int i0 = qm + g, i1 = i0 + 8;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        if (i0 < n) bad |= notFiniteH2(accH[lr][mt][et][0]);
        if (i1 < n) bad |= notFiniteH2(accH[lr][mt][et][1]);
        const int e = et * 8 + tig * 2;
        __nv_fp8x2_e4m3 g0, g1;
        g0.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + g * 48 + e);
        g1.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + (g + 8) * 48 + e);
        float2 a = static_cast<float2>(g0), b = static_cast<float2>(g1);
        float2 o0 = __half22float2(asH2(accH[lr][mt][et][0]));
        float2 o1 = __half22float2(asH2(accH[lr][mt][et][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 48 + e)       = f2ToE4m3(o0.x * inv128 * sigmTanh(a.x), o0.y * inv128 * sigmTanh(a.y));
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 48 + e) = f2ToE4m3(o1.x * inv128 * sigmTanh(b.x), o1.y * inv128 * sigmTanh(b.y));
      }
      __syncwarp();
      if (qi < n) stcs16(oBase + (size_t)qi * D + c16, *reinterpret_cast<const uint4*>(Os + r * 48 + c16));
      __syncwarp();
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)Vt8; (void)G8; (void)P8; (void)out8; (void)liveHeads; (void)n; (void)NQ; (void)NK; (void)heads; (void)ovf;
  __trap();
#endif
}

// ============================================================================
// 8-bit ada384 Pass 2 (Small/High-Occupancy): BQ=64, RR=2 (BM=64, BN=64), 2 warps, 16 KB SMEM (6 CTAs/SM)
// ============================================================================
__global__ void __launch_bounds__(64, 6)
deadQkPv8SmallK(const __nv_fp8_e4m3* __restrict__ Vt8, const __nv_fp8_e4m3* __restrict__ G8,
                const __nv_fp8_e4m3* __restrict__ P8, __nv_fp8_e4m3* __restrict__ out8,
                int liveHeads, int n, int NQ, int NK, int heads, unsigned* __restrict__ ovf) {
#if DEADQK_DEV8
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  uint32_t accH[2][2][4][2] = {};
  {
    const int q0 = (int)blockIdx.x * BQ_S;
    const size_t rb = (size_t)blockIdx.y;
    const int dh = (int)blockIdx.z;
    const int h  = liveHeads + dh;
    const int Wd = heads * D;

    const int pr0 = tid >> 2, c16 = tid & 3; // pr0 in 0..15, c16 in 0..3
    const uint32_t pDst0 = sb + (uint32_t)sw64b(pr0, c16);
    const uint8_t* pPtr = reinterpret_cast<const uint8_t*>(P8);
    const size_t pOff0 = ((size_t)dh * (size_t)NQ + (size_t)(q0 + pr0)) * (size_t)NK + (size_t)(c16 << 4);
    const int pRem = n - (q0 + pr0);

    const size_t vrl0 = rb * (size_t)RR_S;
    const bool vL0 = vrl0 < (size_t)n, vL1 = (vrl0 + 1) < (size_t)n;
    const uint32_t vDst0 = sb + (uint32_t)(P8_S_BYTES + v8Off(pr0, c16));
    const uint8_t* vPtr = reinterpret_cast<const uint8_t*>(Vt8);
    const size_t vDim16Step = (size_t)16 * (size_t)NK;
    const size_t vRowStep = (size_t)Wd * (size_t)NK;
    const size_t vOff0 = (vrl0 * (size_t)Wd + (size_t)(h * D + pr0)) * (size_t)NK + (size_t)(c16 << 4);

    auto issueTile = [&](int tile, uint32_t soff) {
      const size_t j0 = (size_t)tile * BK8;
      const size_t pStep16 = (size_t)16 * NK;
      cpAsync16(pDst0 + soff,         pRem > 0  ? (pPtr + (pOff0 + j0))               : pPtr, pRem > 0);
      cpAsync16(pDst0 + 1024u + soff, pRem > 16 ? (pPtr + (pOff0 + pStep16 + j0))     : pPtr, pRem > 16);
      cpAsync16(pDst0 + 2048u + soff, pRem > 32 ? (pPtr + (pOff0 + 2 * pStep16 + j0)) : pPtr, pRem > 32);
      cpAsync16(pDst0 + 3072u + soff, pRem > 48 ? (pPtr + (pOff0 + 3 * pStep16 + j0)) : pPtr, pRem > 48);
      cpAsync16(vDst0 + soff,         vL0 ? (vPtr + (vOff0 + j0))                        : vPtr, vL0);
      cpAsync16(vDst0 + 1024u + soff, vL0 ? (vPtr + (vOff0 + vDim16Step + j0))           : vPtr, vL0);
      cpAsync16(vDst0 + 2048u + soff, vL1 ? (vPtr + (vOff0 + vRowStep + j0))             : vPtr, vL1);
      cpAsync16(vDst0 + 3072u + soff, vL1 ? (vPtr + (vOff0 + vRowStep + vDim16Step + j0)): vPtr, vL1);
      cpCommit();
    };

    const int tiles = NK >> 6;
    if (tiles > 0) issueTile(0, 0u);

    const int pRowL = warp * 32 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const uint32_t pLd0 = sb + (uint32_t)sw64b(pRowL, lane >> 4);
    const int vDimL = ((lane >> 4) << 3) + (lane & 7), vK16 = (lane >> 3) & 1;
    const uint32_t vLd0 = sb + (uint32_t)(P8_S_BYTES + v8Off(vDimL, vK16));
    constexpr uint32_t V8_ROW_BYTES = (uint32_t)(D * BK8);

    int st = 0;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
      if (tile + 1 < tiles) issueTile(tile + 1, (uint32_t)(st ^ 1) * (uint32_t)STAGE8_S);
      if (tile + 1 < tiles) cpWait<1>(); else cpWait<0>();
      __syncthreads();
      const uint32_t soff = (uint32_t)st * (uint32_t)STAGE8_S;
      uint32_t pa[4], vb[4];
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t pBaseLd = (pLd0 ^ (kh * 32u)) + soff;
        const uint32_t vXor = (kh == 0) ? 0u : 32u;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          ldsm4(pa, pBaseLd + (uint32_t)(mt * 16 * 64));
          ldsm4(vb, (vLd0 ^ vXor) + soff);
          mma16832e8h(accH[0][mt][0], pa, vb[0], vb[1]);
          mma16832e8h(accH[0][mt][1], pa, vb[2], vb[3]);
          ldsm4(vb, ((vLd0 + 1024u) ^ vXor) + soff);
          mma16832e8h(accH[0][mt][2], pa, vb[0], vb[1]);
          mma16832e8h(accH[0][mt][3], pa, vb[2], vb[3]);
          ldsm4(vb, ((vLd0 + V8_ROW_BYTES) ^ vXor) + soff);
          mma16832e8h(accH[1][mt][0], pa, vb[0], vb[1]);
          mma16832e8h(accH[1][mt][1], pa, vb[2], vb[3]);
          ldsm4(vb, ((vLd0 + V8_ROW_BYTES + 1024u) ^ vXor) + soff);
          mma16832e8h(accH[1][mt][2], pa, vb[0], vb[1]);
          mma16832e8h(accH[1][mt][3], pa, vb[2], vb[3]);
        }
      }
      __syncthreads();
      st ^= 1;
    }
  }

  const int q0E = (int)blockIdx.x * BQ_S;
  const size_t rbE = (size_t)blockIdx.y;
  const int hE = liveHeads + (int)blockIdx.z;
  uint8_t* Os = smem + (size_t)warp * (16 * 48);
  constexpr float inv128 = 1.f / 128.f;
  uint32_t bad = 0u;
#pragma unroll
  for (int lr = 0; lr < 2; ++lr) {
    const size_t rl = rbE * (size_t)RR_S + (size_t)lr;
    if (rl >= (size_t)n) continue;
    const size_t hmOff = (rl * heads + hE) * (size_t)n * D;
    const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + hmOff;
    uint8_t* oBase = reinterpret_cast<uint8_t*>(out8) + hmOff;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int qm = q0E + warp * 32 + mt * 16;
      const int r = lane >> 1, c16 = (lane & 1) << 4;
      const int qi = qm + r;
      if (qi < n) *reinterpret_cast<uint4*>(Os + r * 48 + c16) = ldcs16(gBase + (size_t)qi * D + c16);
      else        *reinterpret_cast<uint4*>(Os + r * 48 + c16) = make_uint4(0, 0, 0, 0);
      __syncwarp();
      const int i0 = qm + g, i1 = i0 + 8;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        if (i0 < n) bad |= notFiniteH2(accH[lr][mt][et][0]);
        if (i1 < n) bad |= notFiniteH2(accH[lr][mt][et][1]);
        const int e = et * 8 + tig * 2;
        __nv_fp8x2_e4m3 g0, g1;
        g0.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + g * 48 + e);
        g1.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + (g + 8) * 48 + e);
        float2 a = static_cast<float2>(g0), b = static_cast<float2>(g1);
        float2 o0 = __half22float2(asH2(accH[lr][mt][et][0]));
        float2 o1 = __half22float2(asH2(accH[lr][mt][et][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 48 + e)       = f2ToE4m3(o0.x * inv128 * sigmTanh(a.x), o0.y * inv128 * sigmTanh(a.y));
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 48 + e) = f2ToE4m3(o1.x * inv128 * sigmTanh(b.x), o1.y * inv128 * sigmTanh(b.y));
      }
      __syncwarp();
      if (qi < n) stcs16(oBase + (size_t)qi * D + c16, *reinterpret_cast<const uint4*>(Os + r * 48 + c16));
      __syncwarp();
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)Vt8; (void)G8; (void)P8; (void)out8; (void)liveHeads; (void)n; (void)NQ; (void)NK; (void)heads; (void)ovf;
  __trap();
#endif
}

// ============================================================================
// Readiness probes & host launchers
// ============================================================================
namespace {
struct DevState {
  int r16 = -1; // 0=no, 1=ok
  int r8  = -1; // 0=no, 1=ok
};
std::mutex gMu;
DevState gDev[64];

template <class K>
bool checkKernel(K k, int minVer, int smemBytes) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (a.binaryVersion < minVer) return false;
  if (smemBytes > 0) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

int init16(int cc) {
  if (cc < 80) return 0;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return 0; }
  std::lock_guard<std::mutex> lk(gMu);
  if (gDev[dev].r16 >= 0) return gDev[dev].r16;
  int maxSmem = 0;
  if (cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return gDev[dev].r16 = 0;
  }
  if (maxSmem >= (int)SMEM16_ST2 &&
      checkKernel(softmaxDead16K, 80, 0) &&
      checkKernel(deadQkPv16K<half>, 80, (int)SMEM16_ST2) &&
      checkKernel(deadQkPv16K<__nv_bfloat16>, 80, (int)SMEM16_ST2) &&
      checkKernel(deadQkPv16SmallK<half>, 80, (int)SMEM16_S_ST2) &&
      checkKernel(deadQkPv16SmallK<__nv_bfloat16>, 80, (int)SMEM16_S_ST2)) {
    return gDev[dev].r16 = 1;
  }
  return gDev[dev].r16 = 0;
}

int init8(int cc) {
  if (cc != 89 && cc != 120 && cc != 121) return 0;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return 0; }
  std::lock_guard<std::mutex> lk(gMu);
  if (gDev[dev].r8 >= 0) return gDev[dev].r8;
  int maxSmem = 0;
  if (cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return gDev[dev].r8 = 0;
  }
  if (maxSmem >= (int)SMEM8_ST2 &&
      checkKernel(softmaxDead8K, 89, 0) &&
      checkKernel(deadQkPv8K, 89, (int)SMEM8_ST2) &&
      checkKernel(deadQkPv8SmallK, 89, (int)SMEM8_S_ST2)) {
    return gDev[dev].r8 = 1;
  }
  return gDev[dev].r8 = 0;
}

template <class OT>
void launchPv16Impl(const half* qkvg, const half* P, int pStride, OT* out,
                    int liveHeads, int nDead, int n, int heads, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    unsigned* pvOvf, cudaStream_t stream) {
  if (nDead <= 0 || rows == 0 || n <= 0) return;
  const size_t qBig = (size_t)((n + BQ - 1) / BQ);
  const size_t rBig = (rows + RR - 1) / RR;
  const bool useSmall = (qBig * rBig * (size_t)nDead) < 160 ||
                        (n <= 768 && (n & 255) > 0 && (n & 255) <= 128);
  if (useSmall) {
    const unsigned qBlocks = (unsigned)((n + BQ_S - 1) / BQ_S);
    const size_t maxRowsPerLaunch = (size_t)65535 * RR_S;
    for (size_t at = 0; at < rows; at += maxRowsPerLaunch) {
      const size_t r = std::min(maxRowsPerLaunch, rows - at);
      dim3 grid(qBlocks, (unsigned)((r + RR_S - 1) / RR_S), (unsigned)nDead);
      deadQkPv16SmallK<OT><<<grid, 64, SMEM16_S_ST2, stream>>>(
          qkvg + at * rowStride, P, pStride, out + at * outRowStride,
          liveHeads, nDead, n, heads, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    }
  } else {
    const unsigned qBlocks = (unsigned)qBig;
    const size_t maxRowsPerLaunch = (size_t)65535 * RR;
    for (size_t at = 0; at < rows; at += maxRowsPerLaunch) {
      const size_t r = std::min(maxRowsPerLaunch, rows - at);
      dim3 grid(qBlocks, (unsigned)((r + RR - 1) / RR), (unsigned)nDead);
      deadQkPv16K<OT><<<grid, 256, SMEM16_ST2, stream>>>(
          qkvg + at * rowStride, P, pStride, out + at * outRowStride,
          liveHeads, nDead, n, heads, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    }
  }
}
}  // namespace

void launchScanHeads(const float* w, int H, int D, int C, int* nonZero, cudaStream_t stream) {
  if (H <= 0 || D <= 0 || C <= 0) return;
  scanHeadNonZeroK<<<(unsigned)H, 256, 0, stream>>>(w, H, D, C, nonZero);
}

void launchPermuteHeadMajor(const float* src, float* dst, const int* perm, int H, size_t blockElems, cudaStream_t stream) {
  const size_t total = (size_t)H * blockElems;
  if (total == 0) return;
  permuteHeadMajorK<<<(unsigned)std::min<size_t>((total + 255) / 256, 4096), 256, 0, stream>>>(src, dst, perm, H, blockElems);
}

void launchPermuteChannelHead(const float* src, float* dst, const int* perm, int C, int H, int D, cudaStream_t stream) {
  const size_t total = (size_t)C * (size_t)H * (size_t)D;
  if (total == 0) return;
  permuteChannelHeadK<<<(unsigned)std::min<size_t>((total + 255) / 256, 4096), 256, 0, stream>>>(src, dst, perm, C, H, D);
}

bool ready16(int cc) { return init16(cc) > 0; }
bool ready8(int cc)  { return init8(cc) > 0; }

void launchSoftmax16(const half* bias, half* P, int liveHeads, int nDead,
                     int n, int biasStride, cudaStream_t stream) {
  if (nDead <= 0 || n <= 0) return;
  const size_t warps = (size_t)nDead * (size_t)n;
  softmaxDead16K<<<(unsigned)((warps + 7) / 8), 256, 0, stream>>>(bias, P, liveHeads, nDead, n, biasStride);
}

void launchPv16Half(const half* qkvg, const half* P, int pStride, half* out,
                    int liveHeads, int nDead, int n, int heads, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    unsigned* pvOvf, cudaStream_t stream) {
  launchPv16Impl<half>(qkvg, P, pStride, out, liveHeads, nDead, n, heads, rows,
                       rowStride, posStride, outRowStride, outPosStride, pvOvf, stream);
}

void launchPv16Bf16(const half* qkvg, const half* P, int pStride, __nv_bfloat16* out,
                    int liveHeads, int nDead, int n, int heads, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    unsigned* pvOvf, cudaStream_t stream) {
  launchPv16Impl<__nv_bfloat16>(qkvg, P, pStride, out, liveHeads, nDead, n, heads, rows,
                                rowStride, posStride, outRowStride, outPosStride, pvOvf, stream);
}

void launchPv8Ada384(const __nv_fp8_e4m3* Vt8, const __nv_fp8_e4m3* G8,
                     const __nv_fp8_e4m3* bias8, __nv_fp8_e4m3* P8, __nv_fp8_e4m3* out8,
                     int liveHeads, int nDead, int n, int NQ, int NK, int heads,
                     unsigned* pvOvf, cudaStream_t stream) {
  if (nDead <= 0 || n <= 0) return;
  const size_t warps = (size_t)nDead * (size_t)n;
  softmaxDead8K<<<(unsigned)((warps + 7) / 8), 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(bias8), P8, liveHeads, nDead, n, NQ, NK);
  const size_t qBig = (size_t)((n + BQ - 1) / BQ);
  const size_t rBig = (size_t)((n + RR - 1) / RR);
  const bool useSmall = (qBig * rBig * (size_t)nDead < 160) ||
                        (n <= 768 && (n & 255) > 0 && (n & 255) <= 128);
  if (useSmall) {
    dim3 grid((unsigned)((n + BQ_S - 1) / BQ_S), (unsigned)((n + RR_S - 1) / RR_S), (unsigned)nDead);
    deadQkPv8SmallK<<<grid, 64, SMEM8_S_ST2, stream>>>(Vt8, G8, P8, out8, liveHeads, n, NQ, NK, heads, pvOvf);
  } else {
    dim3 grid((unsigned)qBig, (unsigned)rBig, (unsigned)nDead);
    deadQkPv8K<<<grid, 256, SMEM8_ST2, stream>>>(Vt8, G8, P8, out8, liveHeads, n, NQ, NK, heads, pvOvf);
  }
}

}  // namespace deadqk
#endif
