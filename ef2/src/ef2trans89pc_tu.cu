// ef2trans89pc_tu.cu - Ada Lovelace (sm_89) per-row/per-channel single-pass zero-scratch C=256 FP8 SwiGLU transition.
//
// Exact FP32-accum mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (CUDA >= 12.4, sm_89):
//   - WM=2, WN=4, MT=2, BM=64, NC=32, SMEM=49,152 B -> 2 CTAs/SM, 0 spills.
//   - Fused W1a+W1b K-loop (1 ldmatrix.x4 loads both halves; 2x A/B reuse across MT=2).
//   - Direct FP32 W2 accumulation (0 inner-loop rescaling fmaf, 3 CTA barriers/chunk).
//   - Per-row dynamic E4M3 LN(x) + per-channel FP32-packed W1 + per-column FP32-packed W2.
//   - Zero [rows, I] intermediate HBM traffic, zero scratch VRAM.
#include "ef2trans89pc.h"
#if LF_EF2_TRANS89_PC
#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>

namespace ef2tr89pc {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204)
#define EF2TR89PC_DEV 1
static __global__ void __launch_bounds__(32) probe89PcK() {}
#else
#define EF2TR89PC_DEV 0
static __global__ void probe89PcK() {}
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

__device__ __forceinline__ int swz64_1b(int row, int c16) {
  return row * 64 + ((c16 ^ ((row >> 1) & 3)) << 4);
}
__device__ __forceinline__ int swz32_1b(int row, int c16) {
  return row * 32 + ((c16 ^ ((row >> 2) & 1)) << 4);
}

__device__ __forceinline__ float siluFast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
  return x * r;
}

__device__ __forceinline__ uint32_t cvtE4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float finiteOrNan(float x, bool& ovfFlag) {
  const bool ok = isfinite(x);
  ovfFlag |= !ok;
  return ok ? x : __int_as_float(0x7FC00000);
}

__device__ __forceinline__ bool bf16x2NonFinite(uint32_t u) {
  return ((u & 0x7F80u) == 0x7F80u) || (((u >> 16) & 0x7F80u) == 0x7F80u);
}

#if EF2TR89PC_DEV
constexpr float QMAX_E4M3 = 448.0f;
// For 0 < am <= 448 * 2^-126 (0x1.cp-118f, strictly covering <= 0x1.cp-120f),
// am / 448 would be subnormal or flush to 0 and 448 / am can overflow to +Inf.
// Use exact normal power-of-2 scale 2^126 / inv 2^-126 so |v * sc| <= 448
// and both inv and sc remain normal finite FP32 values.
__device__ __forceinline__ void makeE4Scale(float am, float& inv, float& sc) {
  constexpr float TINY_AM = 0x1.cp-118f;
  if (!(am > 0.f)) {
    inv = 0.f;
    sc  = 0.f;
  } else if (am <= TINY_AM) {
    inv = 0x1.0p-126f;
    sc  = 0x1.0p+126f;
  } else {
    inv = am * (1.f / QMAX_E4M3);
    sc  = 1.f / inv;
  }
}

__device__ __forceinline__ void cpAsync16(void* dst, const void* src) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(a), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma8f(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

static __global__ void __launch_bounds__(256)
packW1PcK(const float* __restrict__ W1, uint8_t* __restrict__ w1_8, float* __restrict__ w1Inv,
          int I, unsigned* __restrict__ ovf) {
#if EF2TR89PC_DEV
  constexpr int C = C_WIDTH, KC = C / 64;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 2 * I) return;
  const int ab = idx / I;
  const int h = idx - ab * I;
  const int ch = h >> 5;
  const int n32 = h & 31;
  const int wn = n32 >> 3;
  const int n8 = n32 & 7;
  const int r64 = wn * 16 + ab * 8 + n8;
  const int srcCol = ab * I + h;

  bool nf = false;
  float am = 0.f;
  for (int k = 0; k < C; ++k) {
    const float v = W1[(size_t)k * (size_t)(2 * I) + srcCol];
    nf |= !isfinite(v);
    am = fmaxf(am, fabsf(v));
  }
  if (nf || !isfinite(am)) {
    if (ovf) atomicExch(ovf, 1u);
    w1Inv[idx] = __int_as_float(0x7FC00000);
    for (int kc = 0; kc < KC; ++kc) {
      uint8_t* dst = w1_8 + ((size_t)ch * 4u + (size_t)kc) * 4096u + (size_t)r64 * 64u;
      for (int k64 = 0; k64 < 64; ++k64) dst[k64] = uint8_t(0x7Fu);
    }
    return;
  }

  float inv = 0.f, sc = 0.f;
  makeE4Scale(am, inv, sc);
  w1Inv[idx] = inv;
  for (int kc = 0; kc < KC; ++kc) {
    uint8_t* dst = w1_8 + ((size_t)ch * 4u + (size_t)kc) * 4096u + (size_t)r64 * 64u;
    for (int k64 = 0; k64 < 64; ++k64) {
      const float v = W1[(size_t)(kc * 64 + k64) * (size_t)(2 * I) + srcCol];
      dst[k64] = (uint8_t)__nv_cvt_float_to_fp8(v * sc, __NV_SATFINITE, __NV_E4M3);
    }
  }
#else
  (void)W1; (void)w1_8; (void)w1Inv; (void)I; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256)
packW2PcK(const float* __restrict__ W2, uint8_t* __restrict__ w2_8, float* __restrict__ w2Inv,
          int I, unsigned* __restrict__ ovf) {
#if EF2TR89PC_DEV
  constexpr int C = C_WIDTH;
  const int col = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;

  bool bad = false;
  float am = 0.f;
  for (int r = tid; r < I; r += 256) {
    const float v = W2[(size_t)r * (size_t)C + col];
    bad |= !isfinite(v);
    am = fmaxf(am, fabsf(v));
  }

  __shared__ float sAm[8];
  __shared__ unsigned sBad;
  if (tid == 0) sBad = 0u;
  __syncthreads();

  if (__any_sync(~0u, bad) && (tid & 31) == 0) atomicOr(&sBad, 1u);
#pragma unroll
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));
  if ((tid & 31) == 0) sAm[tid >> 5] = am;
  __syncthreads();

  if (tid < 8) {
    float maxAll = sAm[tid];
#pragma unroll
    for (int o = 4; o; o >>= 1) maxAll = fmaxf(maxAll, __shfl_xor_sync(0xFFu, maxAll, o));
    if (tid == 0) sAm[0] = maxAll;
  }
  __syncthreads();

  const float mx = sAm[0];
  const bool colBad = (sBad != 0u) || !isfinite(mx);
  if (colBad && tid == 0 && ovf) atomicExch(ovf, 1u);
  float inv = 0.f, sc = 0.f;
  if (!colBad) makeE4Scale(mx, inv, sc);
  if (tid == 0) w2Inv[col] = colBad ? __int_as_float(0x7FC00000) : inv;

  for (int r = tid; r < I; r += 256) {
    const int ch = r >> 5, b = r & 31;
    const float v = W2[(size_t)r * (size_t)C + col];
    w2_8[((size_t)ch * (size_t)C + (size_t)col) * 32u + (size_t)b] =
        (colBad || !isfinite(v)) ? (uint8_t)0x7Fu
                                 : (uint8_t)__nv_cvt_float_to_fp8(v * sc, __NV_SATFINITE, __NV_E4M3);
  }
#else
  (void)W2; (void)w2_8; (void)w2Inv; (void)I; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256, 2)
trans89PcK(B16* pair,
           const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
           const uint8_t* __restrict__ w1_8, const float* __restrict__ w1Inv,
           const uint8_t* __restrict__ w2_8, const float* __restrict__ w2Inv,
           size_t rows, int I, unsigned* __restrict__ ovf) {
#if EF2TR89PC_DEV
  constexpr int C = 256, NTH = 256, KC = 4, MT = 2, WN_COLS = 64, NTO = WN_COLS / 8;
  constexpr size_t W1_BYTES = 16384u;
  constexpr size_t W2_BYTES = 8192u;

  extern __shared__ __align__(16) unsigned char smem[];
  uint8_t* Y_sm = smem;                   // [4][64][64] = 16,384 B
  uint8_t* s0   = Y_sm + 16384u;          // W1 stage    = 16,384 B
  uint8_t* s1   = s0 + 16384u;            // W2 (0..8191) + H_sm (8192..10239) = 16,384 B
  uint8_t* H_sm = s1 + W2_BYTES;          // [64][32]    = 2,048 B
  float* rowInv = reinterpret_cast<float*>(s0);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int g = lane >> 2, t = lane & 3;
  const size_t m0 = (size_t)blockIdx.x * (size_t)BM;
  if (m0 >= rows) return;

  bool ovfFlag = false;

  // 1. Exact 2-pass FP32 LayerNorm + per-row dynamic E4M3 quantization into Y_sm[4][64][64].
  {
    float sc0[8], of0[8];
    bool nfLn = false;
    const int cBase = lane * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      sc0[e] = __ldg(lnScale + cBase + e);
      of0[e] = __ldg(lnOffset + cBase + e);
      nfLn |= !isfinite(sc0[e]) | !isfinite(of0[e]);
    }
    const bool badLn = __any_sync(0xffffffffu, nfLn);

#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
      const int r = warp * 8 + i;
      const size_t row = m0 + (size_t)r;
      const bool live = row < rows;
      bool nfIn = badLn;
      float v0[8];
      float s = 0.f;
      if (live) {
        const uint4 u = reinterpret_cast<const uint4*>(pair + row * (size_t)C)[lane];
        const uint32_t ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const B162*>(&ws[e]));
          nfIn |= !isfinite(f.x) | !isfinite(f.y);
          v0[2 * e] = f.x; v0[2 * e + 1] = f.y;
          s += f.x + f.y;
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      const float mean = s * (1.f / (float)C);
      float qv = 0.f;
      if (live) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v0[e] - mean; v0[e] = d; qv += d * d; }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(0xffffffffu, qv, o);
      const float rstd = (qv == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qv * (1.f / (float)C) + 1e-5f);
      bool nfRow = nfIn || !isfinite(mean) || !isfinite(qv);
      float rm = 0.f;
      if (live) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float yv = fmaf(v0[e] * rstd, sc0[e], of0[e]);
          nfRow |= !isfinite(yv);
          v0[e] = yv;
          rm = fmaxf(rm, fabsf(yv));
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, o));
      const bool badRow = live && __any_sync(0xffffffffu, nfRow);
      ovfFlag |= badRow;
      float yInv = 0.f, ySc = 0.f;
      if (badRow) {
        yInv = __int_as_float(0x7FC00000);
      } else if (live) {
        makeE4Scale(rm, yInv, ySc);
      }
      if (lane == 0) rowInv[r] = yInv;
      const int kc = lane >> 3;
      const int c16 = (lane >> 1) & 3;
      const int sub8 = (lane & 1) * 8;
      uint2 q = make_uint2(0u, 0u);
      if (badRow) {
        q = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
      } else if (live) {
        q.x = cvtE4x2(v0[0] * ySc, v0[1] * ySc) | (cvtE4x2(v0[2] * ySc, v0[3] * ySc) << 16);
        q.y = cvtE4x2(v0[4] * ySc, v0[5] * ySc) | (cvtE4x2(v0[6] * ySc, v0[7] * ySc) << 16);
      }
      *reinterpret_cast<uint2*>(Y_sm + (size_t)kc * 4096u + swz64_1b(r, c16) + sub8) = q;
    }
  }

  __syncthreads();
  const int myRow0 = wm * 32;
  const float yInv00 = rowInv[myRow0 + g];
  const float yInv01 = rowInv[myRow0 + g + 8];
  const float yInv10 = rowInv[myRow0 + 16 + g];
  const float yInv11 = rowInv[myRow0 + 16 + g + 8];
  __syncthreads();

  auto loadW1 = [&](uint8_t* dstSm, const uint8_t* srcG) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int u = it * NTH + tid;
      const int kc = u >> 8;
      const int rem = u & 255;
      const int r = rem >> 2;
      const int c16 = rem & 3;
      cpAsync16(dstSm + (size_t)kc * 4096u + swz64_1b(r, c16), srcG + (size_t)u * 16u);
    }
    cpCommit();
  };
  auto loadW2 = [&](uint8_t* dstSm, const uint8_t* srcG) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int u = it * NTH + tid;
      const int r = u >> 1;
      const int c16 = u & 1;
      cpAsync16(dstSm + swz32_1b(r, c16), srcG + (size_t)u * 16u);
    }
    cpCommit();
  };

  float acc[MT][NTO][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int j = 0; j < NTO; ++j)
      acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.f;
  }

  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7, qm = lane >> 3;
  const int nch = I >> 5;
  const float2* w1aInv2 = reinterpret_cast<const float2*>(w1Inv);
  const float2* w1bInv2 = reinterpret_cast<const float2*>(w1Inv + I);
  const int hC16 = wn >> 1, hOff = (wn & 1) * 8 + t * 2;

  loadW1(s0, w1_8);

  for (int ch = 0; ch < nch; ++ch) {
    loadW2(s1, w2_8 + (size_t)ch * W2_BYTES);
    cpWait<1>();
    __syncthreads();

    float fa[MT][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float fb[MT][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const uint8_t* ys = Y_sm + (size_t)kc * 4096u;
      const uint8_t* ws = s0 + (size_t)kc * 4096u;
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        uint32_t a0[4], a1[4], b[4];
        ldsm4(a0, ys + swz64_1b(myRow0 + ld_r, k2 * 2 + ld_k));
        ldsm4(a1, ys + swz64_1b(myRow0 + 16 + ld_r, k2 * 2 + ld_k));
        ldsm4(b, ws + swz64_1b(wn * 16 + (qm >> 1) * 8 + wb_r, k2 * 2 + (qm & 1)));
        mma8f(fa[0], a0, b[0], b[1]);
        mma8f(fb[0], a0, b[2], b[3]);
        mma8f(fa[1], a1, b[0], b[1]);
        mma8f(fb[1], a1, b[2], b[3]);
      }
    }

    const int col0 = ch * 32 + wn * 8 + t * 2;
    const float2 wa = __ldg(w1aInv2 + (col0 >> 1));
    const float2 wb = __ldg(w1bInv2 + (col0 >> 1));

    *reinterpret_cast<uint16_t*>(H_sm + swz32_1b(myRow0 + g,      hC16) + hOff) =
        (uint16_t)cvtE4x2(
            finiteOrNan(siluFast(fa[0][0] * yInv00 * wa.x) * (fb[0][0] * yInv00 * wb.x), ovfFlag),
            finiteOrNan(siluFast(fa[0][1] * yInv00 * wa.y) * (fb[0][1] * yInv00 * wb.y), ovfFlag));
    *reinterpret_cast<uint16_t*>(H_sm + swz32_1b(myRow0 + g + 8,  hC16) + hOff) =
        (uint16_t)cvtE4x2(
            finiteOrNan(siluFast(fa[0][2] * yInv01 * wa.x) * (fb[0][2] * yInv01 * wb.x), ovfFlag),
            finiteOrNan(siluFast(fa[0][3] * yInv01 * wa.y) * (fb[0][3] * yInv01 * wb.y), ovfFlag));
    *reinterpret_cast<uint16_t*>(H_sm + swz32_1b(myRow0 + 16 + g, hC16) + hOff) =
        (uint16_t)cvtE4x2(
            finiteOrNan(siluFast(fa[1][0] * yInv10 * wa.x) * (fb[1][0] * yInv10 * wb.x), ovfFlag),
            finiteOrNan(siluFast(fa[1][1] * yInv10 * wa.y) * (fb[1][1] * yInv10 * wb.y), ovfFlag));
    *reinterpret_cast<uint16_t*>(H_sm + swz32_1b(myRow0 + 24 + g, hC16) + hOff) =
        (uint16_t)cvtE4x2(
            finiteOrNan(siluFast(fa[1][2] * yInv11 * wa.x) * (fb[1][2] * yInv11 * wb.x), ovfFlag),
            finiteOrNan(siluFast(fa[1][3] * yInv11 * wa.y) * (fb[1][3] * yInv11 * wb.y), ovfFlag));

    cpWait<0>();
    __syncthreads();
    if (ch + 1 < nch) loadW1(s0, w1_8 + (size_t)(ch + 1) * W1_BYTES);

    uint32_t ha0[4], ha1[4];
    ldsm4(ha0, H_sm + swz32_1b(myRow0 + ld_r, ld_k));
    ldsm4(ha1, H_sm + swz32_1b(myRow0 + 16 + ld_r, ld_k));
#pragma unroll
    for (int j = 0; j < NTO; j += 2) {
      uint32_t b[4];
      const int rowW = wn * WN_COLS + j * 8 + (qm >> 1) * 8 + wb_r;
      ldsm4(b, s1 + swz32_1b(rowW, qm & 1));
      mma8f(acc[0][j],     ha0, b[0], b[1]);
      mma8f(acc[0][j + 1], ha0, b[2], b[3]);
      mma8f(acc[1][j],     ha1, b[0], b[1]);
      mma8f(acc[1][j + 1], ha1, b[2], b[3]);
    }

    __syncthreads();
  }

  constexpr int CW = 32, LDY = 36;
  float* Ys = reinterpret_cast<float*>(smem) + (size_t)warp * 16u * (size_t)LDY;
  const float2* w2Inv2 = reinterpret_cast<const float2*>(w2Inv + wn * WN_COLS);
  float2 ws[NTO];
#pragma unroll
  for (int j = 0; j < NTO; ++j) ws[j] = __ldg(w2Inv2 + ((j * 8 + t * 2) >> 1));

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int q = 0; q < WN_COLS / CW; ++q) {
#pragma unroll
      for (int e8 = 0; e8 < CW / 8; ++e8) {
        const int j = q * (CW / 8) + e8;
        const int c = e8 * 8 + t * 2;
        const float r0 = acc[mt][j][0] * ws[j].x;
        const float r1 = acc[mt][j][1] * ws[j].y;
        const float r2 = acc[mt][j][2] * ws[j].x;
        const float r3 = acc[mt][j][3] * ws[j].y;
        ovfFlag |= !isfinite(r0) | !isfinite(r1) | !isfinite(r2) | !isfinite(r3);
        *reinterpret_cast<float2*>(Ys + g * LDY + c)       = make_float2(r0, r1);
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(r2, r3);
      }
      __syncwarp();
      const int c8 = (lane & 3) * 8;
      const int rBase = lane >> 2;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int rl = it * 8 + rBase;
        const size_t row = m0 + (size_t)(myRow0 + mt * 16 + rl);
        if (row < rows) {
          const int col = wn * WN_COLS + q * CW + c8;
          B16* dp = pair + row * (size_t)C + col;
          uint4 dv = *reinterpret_cast<const uint4*>(dp);
          B162* dp2 = reinterpret_cast<B162*>(&dv);
          const float4 a0 = *reinterpret_cast<const float4*>(Ys + rl * LDY + c8);
          const float4 a1 = *reinterpret_cast<const float4*>(Ys + rl * LDY + c8 + 4);
          const float2 v0 = __bfloat1622float2(dp2[0]); dp2[0] = __floats2bfloat162_rn(v0.x + a0.x, v0.y + a0.y);
          const float2 v1 = __bfloat1622float2(dp2[1]); dp2[1] = __floats2bfloat162_rn(v1.x + a0.z, v1.y + a0.w);
          const float2 v2 = __bfloat1622float2(dp2[2]); dp2[2] = __floats2bfloat162_rn(v2.x + a1.x, v2.y + a1.y);
          const float2 v3 = __bfloat1622float2(dp2[3]); dp2[3] = __floats2bfloat162_rn(v3.x + a1.z, v3.y + a1.w);
          ovfFlag |= bf16x2NonFinite(dv.x) | bf16x2NonFinite(dv.y) |
                     bf16x2NonFinite(dv.z) | bf16x2NonFinite(dv.w);
          *reinterpret_cast<uint4*>(dp) = dv;
        }
      }
      __syncwarp();
    }
  }

  if (__any_sync(0xffffffffu, ovfFlag) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair; (void)lnScale; (void)lnOffset; (void)w1_8; (void)w1Inv; (void)w2_8; (void)w2Inv;
  (void)rows; (void)I; (void)ovf;
#endif
}

bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, probe89PcK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (p.maxThreadsPerBlock != 32) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, trans89PcK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (a.binaryVersion != 89 || a.ptxVersion < 89 || a.numRegs <= 4 || a.localSizeBytes != 0) return false;
  if (cudaFuncSetAttribute(trans89PcK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void packWeights(const float* W1, const float* W2,
                 uint8_t* w1_8, float* w1Inv, uint8_t* w2_8, float* w2Inv,
                 int I, unsigned* ovf, cudaStream_t stream) {
  packW1PcK<<<(unsigned)((2 * I + 255) / 256), 256, 0, stream>>>(W1, w1_8, w1Inv, I, ovf);
  if (cudaPeekAtLastError() != cudaSuccess) return;
  packW2PcK<<<(unsigned)C_WIDTH, 256, 0, stream>>>(W2, w2_8, w2Inv, I, ovf);
}

bool launch(B16* pair,
            const float* lnScale, const float* lnOffset,
            const uint8_t* w1_8, const float* w1Inv,
            const uint8_t* w2_8, const float* w2Inv,
            size_t rows, int I, unsigned* ovf, cudaStream_t stream) {
  const size_t nb = (rows + (size_t)BM - 1u) / (size_t)BM;
  if (nb == 0 || nb > 0x7FFFFFFFu) return false;
  trans89PcK<<<(unsigned)nb, 256, SMEM, stream>>>(
      pair, lnScale, lnOffset, w1_8, w1Inv, w2_8, w2Inv, rows, I, ovf);
  return true;
}

}  // namespace ef2tr89pc
#endif
