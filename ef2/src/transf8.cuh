// The pair transition's widening on the FP8 tensor cores (mma.sync m16n8k32 e4m3, sm_89+): gated[r] = SwiGLU(LN(x[r]) W1),
// written e4m3 for the FP8 second GEMM. transitionUpK's mid form, the operands e4m3: the LN'd rows (unscaled - LayerNorm
// keeps them well inside e4m3's range, as the triangle's FP8 operands are) as A fragments, 32 registers a thread where
// f16's were 64; W1 at a per-tensor scale (448 / max|W1|, undone in the epilogue), its chunks [NC columns][C] with k
// contiguous so one ldmatrix.x4 supplies both halves' B fragments per 8-column tile and 32-byte K step.
// The 16-byte padding staggers the banks across eight rows. Eight warps handle 16 rows each. The norm
// uses the second weight stage for four rounds of 32 rows. Two 17 KiB stages plus 6 KiB of output
// staging use 40 KiB per block, enough room for two blocks per SM on a GB10.
#pragma once
#include "../../af3/src/kshard.h"
#include <cuda_fp8.h>
#include "fp8peak.cuh"

namespace tf8 {
constexpr int C = 256, WARPS = 8, R = 16 * WARPS, XR = 32, ROUNDS = R / XR, LDX = C + 8, NC = 32, LDW = C + 16;
constexpr float XN_SCALE_H = 0.5f;                  // halves x_norm under f16-accum (2x headroom below fp16 max 65504)
constexpr size_t XS = (size_t)XR * LDX * 2, STAGE = (size_t)2 * NC * LDW;
constexpr int LDO = NC + 16;                        // a warp's output tile [16][NC] e4m3, staged for 16-byte stores
constexpr size_t smem() { return 2 * STAGE + (size_t)WARPS * 16 * LDO; }      // (the rows reuse stage 1, issued only once they are fragments)
static_assert(XS <= STAGE, "the normed rows fit in a stage");

// (an sm_89 instruction, and PTX ISA 8.4's - CUDA 12.4 on: a build for an older card, or by an older toolkit, compiles a
// trap in its place, since ptxas refuses the mma there; trunk.cuh launches this kernel only where the card has FP8
// tensor instructions, fp8Tensor(), and this toolkit built them, BUILT)
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
constexpr bool BUILT = true;
#else
constexpr bool BUILT = false;
#endif
#ifndef LF_SM12_MX8_UNIT_MMA
#define LF_SM12_MX8_UNIT_MMA 0
#endif
__device__ __forceinline__ void mma8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_SM12_MX8_UNIT_MMA && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
  asm volatile("{\n .reg .b32 s;\n mov.b32 s, 0x7F7F;\n "
               "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, s, {0,0}, s, {0,0};\n}"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1;
  __trap();
#endif
}
__device__ __forceinline__ void mma8h(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1;
  __trap();
#endif
}
// four consecutive halves -> four e4m3 in one register (element 0 in the low byte)
template <bool HACC = false>
__device__ __forceinline__ uint32_t f8x4(const half* p) {
  uint2 v = *reinterpret_cast<const uint2*>(p);
  float2 f0 = __half22float2(*reinterpret_cast<half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<half2*>(&v.y));
  if constexpr (HACC) { f0.x *= XN_SCALE_H; f0.y *= XN_SCALE_H; f1.x *= XN_SCALE_H; f1.y *= XN_SCALE_H; }
  __nv_fp8x2_e4m3 lo(f0), hi(f1);
  return (uint32_t)lo.__x | ((uint32_t)hi.__x << 16);
}

// W1f8: [I / NC chunks][a, b][NC][C] e4m3 (scaled); invS = 1 / that scale. PT: the pair's type (bf16 under PAIR16)
template <class PT, bool HACC>
__device__ __forceinline__ void transitionUpF8Body(const float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const __nv_fp8_e4m3* __restrict__ W1f8, float invS,
    __nv_fp8_e4m3* __restrict__ gated, size_t rows, int I, unsigned* ovf) {
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* stages = smem;
  half* Xs = (half*)(smem + STAGE);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int chunks = I / NC;
  auto issue = [&](int j, int st) {
    // a chunk is 2 * NC rows of C bytes: C / 16 pieces a row, 2 * NC * C / 16 = 1,024 pieces, four a thread
    const unsigned char* src = reinterpret_cast<const unsigned char*>(W1f8) + (size_t)j * 2 * NC * C;
    unsigned char* dst = stages + st * STAGE;
#pragma unroll
    for (int it = 0; it < (2 * NC * C / 16) / (WARPS * 32); ++it) {
      int piece = it * WARPS * 32 + threadIdx.x, row = piece / (C / 16), col = (piece % (C / 16)) * 16;
      cpAsync16(dst + row * LDW + col, src + (size_t)row * C + col, true);
    }
    cpCommit();
  };
  issue(0, 0);
  uint32_t xa[C / 32][4];
#pragma unroll 1
  for (int rd = 0; rd < ROUNDS; ++rd) {
    lnRowsToShared<C, XR, WARPS, PT>(x, [&](int r) { size_t row = row0 + rd * XR + r; return row < rows ? row : SIZE_MAX; },
                                    lnScale, lnOffset, Xs, LDX, warp, lane);
    __syncthreads();
    if (warp * 16 / XR == rd) {
      const half* ra = Xs + (warp * 16 - rd * XR + g) * LDX;
      const half* rb = ra + 8 * LDX;
#pragma unroll
      for (int ks = 0; ks < C / 32; ++ks) {
        int k = ks * 32 + tig * 4;
        xa[ks][0] = f8x4<HACC>(ra + k); xa[ks][1] = f8x4<HACC>(rb + k); xa[ks][2] = f8x4<HACC>(ra + k + 16); xa[ks][3] = f8x4<HACC>(rb + k + 16);
      }
    }
    __syncthreads();
  }
  float peak0 = 0.f, peak1 = 0.f;
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const unsigned char* Wa = stages + st * STAGE;
    const unsigned char* Wb = Wa + NC * LDW;
    unsigned char* Os = smem + 2 * STAGE + (size_t)warp * 16 * LDO;
    if constexpr (HACC) {
      uint32_t ha[NC / 8][2] = {}, hb[NC / 8][2] = {};
#pragma unroll
      for (int ks = 0; ks < C / 32; ++ks) {
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const int m = lane >> 3;
          const unsigned char* src = (m < 2 ? Wa : Wb) + (nt * 8 + (lane & 7)) * LDW + ks * 32 + (m & 1) * 16;
          uint32_t f[4];
          ldsm4(f, reinterpret_cast<const half*>(src));
          mma8h(ha[nt], xa[ks], f[0], f[1]);
          mma8h(hb[nt], xa[ks], f[2], f[3]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&ha[nt][0]));
        float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&ha[nt][1]));
        float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&hb[nt][0]));
        float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&hb[nt][1]));
        auto gf = [&](float a, float b) { float va = a * invS, vb = b * invS; return va * sigmH(va) * vb; };
        int c = nt * 8 + tig * 2;
        const float2 v0 = make_float2(gf(a0.x, b0.x), gf(a0.y, b0.y));
        const float2 v1 = make_float2(gf(a1.x, b1.x), gf(a1.y, b1.y));
        ef2peak::add(peak0, v0.x, v0.y);
        ef2peak::add(peak1, v1.x, v1.y);
        *reinterpret_cast<__nv_fp8x2_e4m3*>(Os + g * LDO + c) = __nv_fp8x2_e4m3(v0);
        *reinterpret_cast<__nv_fp8x2_e4m3*>(Os + (g + 8) * LDO + c) = __nv_fp8x2_e4m3(v1);
      }
    } else {
      float ha[NC / 8][4] = {}, hb[NC / 8][4] = {};
#pragma unroll
      for (int ks = 0; ks < C / 32; ++ks) {
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          // one ldmatrix.x4 for both halves fragments: matrix m (lanes 8m..8m+7 address its rows) is the a (m < 2) or b
          // half, k bytes [0, 16) or [16, 32) of the step - a lane then holds row g, bytes tig*4.. of each: B fragments
          const int m = lane >> 3;
          const unsigned char* src = (m < 2 ? Wa : Wb) + (nt * 8 + (lane & 7)) * LDW + ks * 32 + (m & 1) * 16;
          uint32_t f[4];
          ldsm4(f, reinterpret_cast<const half*>(src));
          mma8(ha[nt], xa[ks], f[0], f[1]);
          mma8(hb[nt], xa[ks], f[2], f[3]);
        }
      }
      // the chunk's gated 16 x NC tile through the warp's staging, then one 16-byte store a lane (rows of NC bytes)
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        auto gate = [&](int e) { float va = ha[nt][e] * invS, vb = hb[nt][e] * invS; return va * sigmH(va) * vb; };
        int c = nt * 8 + tig * 2;
        *reinterpret_cast<__nv_fp8x2_e4m3*>(Os + g * LDO + c) = __nv_fp8x2_e4m3(make_float2(gate(0), gate(1)));
        *reinterpret_cast<__nv_fp8x2_e4m3*>(Os + (g + 8) * LDO + c) = __nv_fp8x2_e4m3(make_float2(gate(2), gate(3)));
      }
    }
    __syncwarp();
    {
      static_assert(NC == 32, "a lane stores 16 of a row's 32 bytes");
      const int orow = lane >> 1, ocol = (lane & 1) * 16;
      const size_t row = row0 + warp * 16 + orow;
      if (row < rows) *reinterpret_cast<uint4*>(gated + row * I + j * NC + ocol) = *reinterpret_cast<const uint4*>(Os + orow * LDO + ocol);
    }
    __syncwarp();
  }
  if constexpr (HACC) {
    // The MMA lane owns g and g+8. The coalesced store has a different lane mapping.
    const size_t r = row0 + warp * 16 + g;
    if ((ef2peak::bad(peak0) && r < rows) || (ef2peak::bad(peak1) && r + 8 < rows)) atomicExch(ovf, 1u);
  }
}

// Keep the original float-accumulator entry and parameter list.
template <class PT, bool HACC = false>
__global__ void __launch_bounds__(WARPS * 32, 2)
transitionUpF8K(const float* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const __nv_fp8_e4m3* __restrict__ W1f8, float invS, __nv_fp8_e4m3* __restrict__ gated, size_t rows, int I)
#if LF_OWN(0)
{
  static_assert(!HACC, "half sums need an overflow flag");
  transitionUpF8Body<PT, false>(x, lnScale, lnOffset, W1f8, invS, gated, rows, I, nullptr);
}
#else
;
#endif

template <class PT>
__global__ void __launch_bounds__(WARPS * 32, 2)
transitionUpF8HalfK(const float* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const __nv_fp8_e4m3* __restrict__ W1f8, float invS, __nv_fp8_e4m3* __restrict__ gated, size_t rows, int I, unsigned* ovf)
#if LF_OWN(0)
{
  transitionUpF8Body<PT, true>(x, lnScale, lnOffset, W1f8, invS, gated, rows, I, ovf);
}
#else
;
#endif
}  // namespace tf8
