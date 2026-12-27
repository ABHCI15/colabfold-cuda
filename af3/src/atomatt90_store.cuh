// C298 (e8adce41), adapted for the half-weight and FP8-weight projections in this tree.
// Keep the two half allocations. The byte form uses a 256-byte row in the first half of each allocation.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

#ifndef LF_ATOM_ATT_E8
#define LF_ATOM_ATT_E8 0
#endif
#ifndef LF_ATOM_ATT_E8_KV_SHIFT
#define LF_ATOM_ATT_E8_KV_SHIFT 0
#endif

namespace atomatt90 {
struct ByteOut {
  const float* qBias;
  unsigned* ovf;        // non-null selects the byte producer AND consumer for this block
  int qRows, kvRows;    // per sample, excluding the respective trailing padding
  float qScale;         // log2(e) / sqrt(32), with the inverse of the K multiplier
};

#if LF_ATOM_ATT_E8
static_assert(LF_ATOM_ATT_E8_KV_SHIFT >= 0 && LF_ATOM_ATT_E8_KV_SHIFT < 32, "invalid atom K/V shift");
constexpr float KV_INV = (float)(1u << LF_ATOM_ATT_E8_KV_SHIFT);
constexpr float KV_MUL = 1.f / KV_INV;

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
namespace bytes {
// Compare the input bits before satfinite can replace an infinity with 448. This also catches NaN.
// Exactly 448 and finite values rounding to 448 from below are representable.
__device__ __forceinline__ uint16_t pair8(float lo, float hi, unsigned& bad) {
  bad |= ((__float_as_uint(lo) & 0x7fffffffu) > __float_as_uint(448.f)) |
         ((__float_as_uint(hi) & 0x7fffffffu) > __float_as_uint(448.f));
  uint16_t v;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(v) : "f"(hi), "f"(lo));
  return v;
}

// u8 sigmoid. At 1024 the half ulp is 1. The low bytes after the FMA are the rounded gates.
__device__ __forceinline__ uint16_t gate8(float lo, float hi, unsigned& bad) {
  const __half2 a = __floats2half2_rn(lo * 0.5f, hi * 0.5f);
  uint32_t h; memcpy(&h, &a, 4);
  bad |= ((h & 0x7c007c00u) + 0x04000400u) & 0x80008000u;
  constexpr uint32_t kHalf = 0x38003800u, k255 = 0x5bf85bf8u, k1024 = 0x64006400u;
  uint32_t th, sv, u, p;
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h));
  asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sv) : "r"(th), "r"(kHalf));
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u) : "r"(sv), "r"(k255), "r"(k1024));
  asm("prmt.b32 %0, %1, %1, 0x0020;\n" : "=r"(p) : "r"(u));
  return (uint16_t)p;
}

template <bool S5>
__device__ __forceinline__ int position(int i, int q1) {
  if constexpr (S5) return i / 5;
  // Five contiguous samples. Avoid a variable division in the output loop.
  if (i >= 4 * q1) i -= 4 * q1;
  if (i >= 2 * q1) i -= 2 * q1;
  return i >= q1 ? i - q1 : i;
}

// The warp owns 16 rows of a 64 x 128 float accumulator tile. Each lane's A and B rows can
// straddle the last live row. Keep their error bits separate until the validity checks.
template <bool S5, class P>
__device__ __forceinline__ void storeAcc(const P& p, int slice, int a0, int warp4, int lane,
                                         uint8_t* stage, const float* acc) {
  const int q = lane & 3, ra = warp4 * 16 + (lane >> 2), rb = ra + 8;
  const int live = slice < 2 ? p.out8.qRows : p.out8.kvRows;
  const bool a = a0 + ra < p.A && position<S5>(a0 + ra, p.q1) < live;
  const bool b = a0 + rb < p.A && position<S5>(a0 + rb, p.q1) < live;
  uint16_t* dst = reinterpret_cast<uint16_t*>(stage);
  unsigned badA = 0, badB = 0;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    const float* v = acc + 4 * c;
    uint16_t va, vb;
    if (slice == 0) {
      const float2 bias = __ldg(reinterpret_cast<const float2*>(p.out8.qBias + 8 * c + 2 * q));
      va = pair8((v[0] + bias.x) * p.out8.qScale, (v[1] + bias.y) * p.out8.qScale, badA);
      vb = pair8((v[2] + bias.x) * p.out8.qScale, (v[3] + bias.y) * p.out8.qScale, badB);
    } else if (slice == 1) {
      va = gate8(v[0], v[1], badA);
      vb = gate8(v[2], v[3], badB);
    } else {
      va = pair8(v[0] * KV_MUL, v[1] * KV_MUL, badA);
      vb = pair8(v[2] * KV_MUL, v[3] * KV_MUL, badB);
    }
    const int chunk = c >> 1, sub = (c & 1) * 4 + q;
    dst[ra * 64 + (chunk ^ (ra & 7)) * 8 + sub] = a ? va : 0;
    dst[rb * 64 + (chunk ^ (rb & 7)) * 8 + sub] = b ? vb : 0;
  }
  if ((a && badA) || (b && badB)) atomicExch(p.out8.ovf, 1u);
  __syncwarp();
  uint8_t* out = reinterpret_cast<uint8_t*>(slice < 2 ? p.qg : p.kv) + (slice & 1) * 128;
  const int chunk = lane & 7;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int s = warp4 * 16 + 4 * j + (lane >> 3);
    const int i = a0 + s;
    if (i < p.A) {
      const int row = S5 ? (i % 5) * p.q1 + i / 5 : i;
      *reinterpret_cast<uint4*>(out + (size_t)row * 256 + chunk * 16) =
          reinterpret_cast<const uint4*>(stage)[s * 8 + (chunk ^ (s & 7))];
    }
  }
}

// The transposed and scaled projections already have eight contiguous half values per lane.
// Apply the projection's original dequantization before reaching this routine.
template <bool S5, class P>
__device__ __forceinline__ void storeHalf(const P& p, int slice, int i, int col, uint4 v) {
  const int pos = position<S5>(i, p.q1);
  const int row = S5 ? (i - pos * 5) * p.q1 + pos : i;
  uint8_t* out = reinterpret_cast<uint8_t*>(slice < 2 ? p.qg : p.kv);
  uint2* dst = reinterpret_cast<uint2*>(out + (size_t)row * 256 + (slice & 1) * 128 + col);
  if (pos >= (slice < 2 ? p.out8.qRows : p.out8.kvRows)) {
    *dst = make_uint2(0u, 0u);
    return;
  }
  unsigned bad = 0;
  auto pack = [&](uint32_t u, int j) {
    __half2 h; memcpy(&h, &u, 4);
    const float2 f = __half22float2(h);
    if (slice == 0) {
      const float2 bias = __ldg(reinterpret_cast<const float2*>(p.out8.qBias + col + j));
      return pair8((f.x + bias.x) * p.out8.qScale, (f.y + bias.y) * p.out8.qScale, bad);
    }
    if (slice == 1) return gate8(f.x, f.y, bad);
    return pair8(f.x * KV_MUL, f.y * KV_MUL, bad);
  };
  const unsigned a = pack(v.x, 0), b = pack(v.y, 2), c = pack(v.z, 4), d = pack(v.w, 6);
  if (bad) atomicExch(p.out8.ovf, 1u);
  *dst = make_uint2(a | (b << 16), c | (d << 16));
}
}  // namespace bytes
#endif
#endif
}  // namespace atomatt90
