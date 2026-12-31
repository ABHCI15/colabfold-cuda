// diff16_80.cuh - Ampere (sm_80..sm_87) diffusion token-transformer GEMM, Hybrid Q/K, and AdaLN engine.
//
// All paths default OFF (0) for independent FoldBench scoring/enablement:
//   FP16-in / FP32-acc track (-DLF_DIFF16_SOL_SM80=1; enables GA + QKV + Hybrid Q/K):
//     - LF_DIFF16_GA_SM80: linearGatedAdd80K (4-warp 2x2 HMMA.16816.F32 GEMM with SM-aware wave-fill
//       tiling: 64x64 / 128x64 / 128x128 / 160x128 + FP32-accumulated residual add with no intermediate
//       half rounding: higher precision, differing bytes, default OFF for FoldBench) + full-GPU adaLnOnly80K.
//     - LF_DIFF16_QKV_SM80: wave-matched 4-warp linearQkv80K (BM in {128, 160, 192}, BN in {64, 128}).
//     - LF_DIFF16_HYBQK_SM80: replaces cuBLAS FP16 Hybrid Q/K (768 -> 1536, ldOut=3072) in --fp8 hybrid
//       models using 16-bit HMMA.F32 Q/K math.
//     - LF_DIFF16_GA_64X64_SM80 (default 1 when GA is on): SM-aware tile selector picking 64x64 at
//       M<=1280 on 108-SM cards AND 64x64 for W8A16 at M=2000 (384 CTAs = 3.56 c/SM in one 4-CTA wave),
//       while keeping 128x64 for FP16-weight GA at M=2000 (192 CTAs = 1.78 c/SM).
//   Approx W8A16 track (-DLF_DIFF16_W8A16_SM80=1, strictly runtime-gated on lfmath::allowApprox()):
//     - Per-channel symmetric uint8-biased int8 packed weights (50% HBM/L2/VRAM) + HMMA-interleaved
//       register dequant (2 PRMT + 2 HADD2 overlapped with mi=0 HMMA) feeding 100% 16-bit HMMA.16816.F32
//       for QKV, O/W2+GatedAdd, 2-branch SwiGLU Up, and Hybrid Q/K.
//
// PR Hygiene:
//   1. Non-finite propagation: packW8SliceK separates uMax >= 0x7f800000u (NaN/Inf -> quiet NaN scale
//      0x7fc00000u, non-zero biased weight) from uMax <= 0x0d800000u (zero/tiny -> 0.0f).
//   2. Free-memory-independent dispatch: decided solely by (model, shape, card) -- zero lever()/roomFor()/
//      SCRATCH_DIRECT gating so cold and warm --serve runs execute identical arithmetic.
//   3. Job-level OOM: allocation failures call scratchReportOOM() + lfFailJob() (never lfExit(1)).
//   4. Peak-VRAM slab & capture safety: single contiguous heldPool() slab with FORGET_HOOKS cleanup,
//      CACHE.evict() BEFORE allocating any replacement slab, primed once before stream capture.
//   5. Loaded-code portability: cudaFuncGetAttributes ptxVersion in [80, 89) + __CUDA_ARCH__ in [800, 890).
#pragma once
#include "kshard.h"

// Default 0 until timed and scored alone. 1: sm_80 (A100/A30), OpenBind-0 and Boltz-2 --fp8. 2 (or _ALL=1) opts in sm_86/sm_87 & all models.
#ifndef LF_DIFF16_SOL_SM80
#define LF_DIFF16_SOL_SM80 0
#endif
#ifndef LF_DIFF16_SOL_SM80_ALL
#define LF_DIFF16_SOL_SM80_ALL 0
#endif
#ifndef LF_DIFF16_GA_SM80
#define LF_DIFF16_GA_SM80 LF_DIFF16_SOL_SM80
#endif
#ifndef LF_DIFF16_QKV_SM80
#define LF_DIFF16_QKV_SM80 LF_DIFF16_SOL_SM80
#endif
#ifndef LF_DIFF16_HYBQK_SM80
#define LF_DIFF16_HYBQK_SM80 LF_DIFF16_SOL_SM80
#endif
#ifndef LF_DIFF16_W8A16_SM80
#define LF_DIFF16_W8A16_SM80 0
#endif
#ifndef LF_DIFF16_GA_W8_SM80
#define LF_DIFF16_GA_W8_SM80 LF_DIFF16_W8A16_SM80
#endif
#ifndef LF_DIFF16_HYBQK_W8_SM80
#define LF_DIFF16_HYBQK_W8_SM80 LF_DIFF16_W8A16_SM80
#endif
#ifndef LF_DIFF16_GA_64X64_SM80
#define LF_DIFF16_GA_64X64_SM80 1
#endif

#include "tc5_flags.h"
#if LF_TC5_DIFF16 && defined(LF_AF3_MAIN_TU)
#include "tc5diff16.h"
#define LF_DIFF16_TC5 1
#else
#define LF_DIFF16_TC5 0
#endif

#define LF_DIFF16_ANY_SM80 (LF_DIFF16_GA_SM80 || LF_DIFF16_QKV_SM80 || LF_DIFF16_HYBQK_SM80 || \
                            LF_DIFF16_W8A16_SM80 || LF_DIFF16_GA_W8_SM80 || LF_DIFF16_HYBQK_W8_SM80 || LF_DIFF16_TC5)

namespace diff16 {

#if LF_DIFF16_ANY_SM80

constexpr int BK = 32;
constexpr int NTHR = 128;

#define D16_DEV __device__ __forceinline__

D16_DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
D16_DEV int swA32(int row, int c8) { return row * 32 + (c8 ^ (((row >> 1) & 3) << 3)); }
D16_DEV int swB32(int row, int c16) { return row * 32 + ((c16 ^ ((row >> 2) & 1)) << 4); }
D16_DEV uint32_t packH2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
D16_DEV float4 bf2f4(uint2 u) {
  float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
D16_DEV uint2 f42bf2(float4 v) {
  __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
  __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
D16_DEV void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
D16_DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> D16_DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
D16_DEV void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
D16_DEV void mmaH(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
D16_DEV void dequantU8x4(uint32_t u, uint32_t& b0, uint32_t& b1) {
  constexpr uint32_t kExp = 0x64006400u;  // {1024.0h, 1024.0h}
  constexpr uint32_t kSub = 0xE480E480u;  // {-1152.0h, -1152.0h} -> q - 128
  const uint32_t t0 = __byte_perm(u, kExp, 0x7150);
  const uint32_t t1 = __byte_perm(u, kExp, 0x7352);
  const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&t0), *reinterpret_cast<const __half2*>(&kSub));
  const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&t1), *reinterpret_cast<const __half2*>(&kSub));
  b0 = *reinterpret_cast<const uint32_t*>(&h0);
  b1 = *reinterpret_cast<const uint32_t*>(&h1);
}
#else
D16_DEV float4 bf2f4(uint2) { __trap(); return make_float4(0.f, 0.f, 0.f, 0.f); }
D16_DEV uint2 f42bf2(float4) { __trap(); return make_uint2(0u, 0u); }
D16_DEV void cp16(uint32_t, const void*, bool) { __trap(); }
D16_DEV void cp_commit() {}
template <int N> D16_DEV void cp_wait() {}
D16_DEV void ldsm4(uint32_t (&r)[4], uint32_t) { r[0] = r[1] = r[2] = r[3] = 0u; __trap(); }
D16_DEV void mmaH(float (&c)[4], const uint32_t (&)[4], uint32_t, uint32_t) { c[0] = 0.f; __trap(); }
D16_DEV void dequantU8x4(uint32_t, uint32_t& b0, uint32_t& b1) { b0 = b1 = 0u; __trap(); }
#endif

// =================================================================================================
// Shared FP16-in / FP32-acc 4-warp (2x2) Mainloop (BM in {64, 128, 160, 192}, BN_T in {64, 128})
// =================================================================================================
template <int BM, int BN_T, int ST>
D16_DEV void mainloop4wF16(const half* __restrict__ X, const half* __restrict__ Wt,
                           int m0, int rows, int K, uint8_t* smem,
                           float (&acc)[BM / 32][BN_T / 16][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int MI = BM / 32;
  constexpr int NJ = BN_T / 32;
  constexpr int PA = BM / 32;
  constexpr int PB = BN_T / 32;
  constexpr uint32_t STAGE_B = (uint32_t)((BM + BN_T) * BK * 2);
  constexpr uint32_t RING_B  = (uint32_t)(ST * STAGE_B);
  constexpr uint32_t SB_OFF  = (uint32_t)(BM * BK * 2);
  constexpr size_t B_KSTRIDE = (size_t)BN_T * BK;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int kc = K >> 5;

  const uint32_t smBase = su32(smem);
  const int c8 = (tid & 3) << 3, r0cp = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(swA32(r0cp, c8) * 2);
  const uint32_t dB0 = smBase + SB_OFF + (uint32_t)(swA32(r0cp, c8) * 2);

  const int rBaseA = m0 + r0cp;
  const half* gB = Wt + (size_t)r0cp * 32 + c8;
  const half* gA[BM <= 160 ? PA : 1];
  bool okA[BM <= 160 ? PA : 1];
  const half* gA0_192 = nullptr;
  const size_t rowStride32 = (size_t)32 * (size_t)K;
  uint32_t okMask192 = 0u;
  if constexpr (BM <= 160) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const int r = rBaseA + p * 32;
      okA[p] = (r < rows);
      gA[p] = X + (size_t)(okA[p] ? r : 0) * (size_t)K + c8;
    }
  } else {
    gA0_192 = X + (size_t)(rBaseA < rows ? rBaseA : 0) * (size_t)K + c8;
#pragma unroll
    for (int p = 0; p < PA; ++p) if (rBaseA + p * 32 < rows) okMask192 |= (1u << p);
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(swA32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(swA32(aRow0, aCol + 16) * 2);
  const uint32_t bOff0 = smBase + SB_OFF + (uint32_t)(swA32(bRow0, bCol) * 2);
  const uint32_t bOff1 = smBase + SB_OFF + (uint32_t)(swA32(bRow0, bCol + 16) * 2);

  auto nextOff = [&](uint32_t o) -> uint32_t {
    if constexpr ((STAGE_B & (STAGE_B - 1u)) == 0u && (ST & (ST - 1)) == 0)
      return (o + STAGE_B) & (RING_B - 1u);
    else { o += STAGE_B; return (o == RING_B) ? 0u : o; }
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOffA = (size_t)k * 32;
    const uint32_t dstA = dA0 + stByte;
    if constexpr (BM <= 160) {
#pragma unroll
      for (int p = 0; p < PA; ++p) cp16(dstA + (uint32_t)(p * 2048), gA[p] + kOffA, okA[p]);
    } else {
      const half* aPtr = gA0_192 + kOffA;
#pragma unroll
      for (int p = 0; p < PA; ++p) {
        const bool ok = ((okMask192 & (1u << p)) != 0u);
        cp16(dstA + (uint32_t)(p * 2048), ok ? (aPtr + (size_t)p * rowStride32) : gA0_192, ok);
      }
    }
    const half* bPtr = gB + (size_t)k * B_KSTRIDE;
    const uint32_t dstB = dB0 + stByte;
#pragma unroll
    for (int p = 0; p < PB; ++p) cp16(dstB + (uint32_t)(p * 2048), bPtr + p * 1024, true);
  };

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }
  uint32_t af[2][4], bf[NJ][4];
  auto step16 = [&](uint32_t aBase, uint32_t bBase) {
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) ldsm4(bf[nj], bBase + (uint32_t)(nj * 1024));
    ldsm4(af[0], aBase);
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      if (mi + 1 < MI) ldsm4(af[(mi + 1) & 1], aBase + (uint32_t)((mi + 1) * 1024));
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        mmaH(acc[mi][2 * nj],     af[mi & 1], bf[nj][0], bf[nj][1]);
        mmaH(acc[mi][2 * nj + 1], af[mi & 1], bf[nj][2], bf[nj][3]);
      }
    }
  };
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
#else
  (void)X; (void)Wt; (void)m0; (void)rows; (void)K; (void)smem; (void)acc; __trap();
#endif
}

// =================================================================================================
// Shared W8A16 (--approx) 4-warp (2x2) Mainloop: FP16 X x uint8 biased int8 W -> FP32 acc
// Interleaves dequantU8x4(j+1) directly with mi=0 HMMA(0, j) to eliminate dequant stall bubbles.
// =================================================================================================
template <int BM, int BN_T, int ST>
D16_DEV void mainloop4wW8(const half* __restrict__ X, const uint8_t* __restrict__ Wt,
                          int m0, int rows, int K, uint8_t* smem,
                          float (&acc)[BM / 32][BN_T / 16][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int MI = BM / 32;
  constexpr int NB_LDSM = BN_T / 64;   // 1 for BN=64, 2 for BN=128
  constexpr int NJ2 = BN_T / 16;       // 4 for BN=64, 8 for BN=128
  constexpr int PA = BM / 32;
  constexpr int PB = BN_T / 64;        // 1 for BN=64, 2 for BN=128
  constexpr uint32_t SB_OFF  = (uint32_t)(BM * BK * 2);
  constexpr uint32_t STAGE_B = (uint32_t)(BM * BK * 2 + BN_T * BK);
  constexpr uint32_t RING_B  = (uint32_t)(ST * STAGE_B);
  constexpr size_t B_KSTRIDE = (size_t)BN_T * BK;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int kc = K >> 5;

  const uint32_t smBase = su32(smem);
  const int c8 = (tid & 3) << 3, r0cpA = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(swA32(r0cpA, c8) * 2);
  const int c16B = tid & 1, r0cpB = tid >> 1;
  const uint32_t dB0 = smBase + SB_OFF + (uint32_t)swB32(r0cpB, c16B);

  const int rBaseA = m0 + r0cpA;
  const uint8_t* gB = Wt + (size_t)r0cpB * 32 + (c16B << 4);
  const half* gA[BM <= 160 ? PA : 1];
  bool okA[BM <= 160 ? PA : 1];
  const half* gA0_192 = nullptr;
  const size_t rowStride32 = (size_t)32 * (size_t)K;
  uint32_t okMask192 = 0u;
  if constexpr (BM <= 160) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const int r = rBaseA + p * 32;
      okA[p] = (r < rows);
      gA[p] = X + (size_t)(okA[p] ? r : 0) * (size_t)K + c8;
    }
  } else {
    gA0_192 = X + (size_t)(rBaseA < rows ? rBaseA : 0) * (size_t)K + c8;
#pragma unroll
    for (int p = 0; p < PA; ++p) if (rBaseA + p * 32 < rows) okMask192 |= (1u << p);
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(swA32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(swA32(aRow0, aCol + 16) * 2);
  const int bRow0 = wn * (BN_T / 2) + lane;
  const uint32_t bOff0 = smBase + SB_OFF + (uint32_t)swB32(bRow0, 0);
  const uint32_t bOff1 = smBase + SB_OFF + (uint32_t)swB32(bRow0, 1);

  auto nextOff = [&](uint32_t o) -> uint32_t {
    if constexpr ((STAGE_B & (STAGE_B - 1u)) == 0u && (ST & (ST - 1)) == 0)
      return (o + STAGE_B) & (RING_B - 1u);
    else { o += STAGE_B; return (o == RING_B) ? 0u : o; }
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOffA = (size_t)k * 32;
    const uint32_t dstA = dA0 + stByte;
    if constexpr (BM <= 160) {
#pragma unroll
      for (int p = 0; p < PA; ++p) cp16(dstA + (uint32_t)(p * 2048), gA[p] + kOffA, okA[p]);
    } else {
      const half* aPtr = gA0_192 + kOffA;
#pragma unroll
      for (int p = 0; p < PA; ++p) {
        const bool ok = ((okMask192 & (1u << p)) != 0u);
        cp16(dstA + (uint32_t)(p * 2048), ok ? (aPtr + (size_t)p * rowStride32) : gA0_192, ok);
      }
    }
    const uint8_t* bPtr = gB + (size_t)k * B_KSTRIDE;
    const uint32_t dstB = dB0 + stByte;
#pragma unroll
    for (int p = 0; p < PB; ++p) cp16(dstB + (uint32_t)(p * 2048), bPtr + p * 2048, true);
  };

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }
  uint32_t af[2][4];
  uint32_t br[NB_LDSM][4];
  uint32_t bf[NJ2][2];
  auto step16 = [&](uint32_t aBase, uint32_t bBase) {
    ldsm4(br[0], bBase);
    ldsm4(af[0], aBase);
    if constexpr (NB_LDSM > 1) ldsm4(br[1], bBase + 1024u);
    dequantU8x4(br[0][0], bf[0][0], bf[0][1]);
    if constexpr (MI > 1) ldsm4(af[1], aBase + 1024u);
#pragma unroll
    for (int j = 0; j < NJ2; ++j) {
      if (j + 1 < NJ2) {
        const int nq = j + 1;
        dequantU8x4(br[nq >> 2][nq & 3], bf[nq][0], bf[nq][1]);
      }
      mmaH(acc[0][j], af[0], bf[j][0], bf[j][1]);
    }
#pragma unroll
    for (int mi = 1; mi < MI; ++mi) {
      if (mi + 1 < MI) ldsm4(af[(mi + 1) & 1], aBase + (uint32_t)((mi + 1) * 1024));
#pragma unroll
      for (int j = 0; j < NJ2; ++j) mmaH(acc[mi][j], af[mi & 1], bf[j][0], bf[j][1]);
    }
  };
#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
#else
  (void)X; (void)Wt; (void)m0; (void)rows; (void)K; (void)smem; (void)acc; __trap();
#endif
}

// =================================================================================================
// Weight Packing Kernels (FP16 tiled + W8A16 per-channel uint8 biased +128 with ldsm4 k-permutation)
// =================================================================================================
template <int BN_T>
__global__ void __launch_bounds__(256)
packF16SliceK(const half* __restrict__ W, int K, int ldW, int colOff, int N, half* __restrict__ out)
#if LF_OWN_DIFF
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)K * (size_t)N;
  if (e >= tot) return;
  const int k_in = (int)(e & 31);
  const size_t r1 = e >> 5;
  const int row = (int)(r1 & (BN_T - 1));
  const size_t r2 = r1 / (size_t)BN_T;
  const int kc = K >> 5;
  const int kt = (int)(r2 % (size_t)kc);
  const int nt = (int)(r2 / (size_t)kc);
  out[e] = W[(size_t)(kt * 32 + k_in) * (size_t)ldW + (size_t)(colOff + nt * BN_T + row)];
}
#else
;
#endif

// Pack column slice [colOff .. colOff + N) of row-major W [K][ldW] into [N/BN_T][K/32][BN_T][32] uint8
// (biased +128, ldsm4 k-permuted) + wSc [N] float. SWIGLU2=true interleaves 32a + 32b per 64-col slice.
// Rule 1: uMax >= 0x7f800000u (NaN/Inf) stores quiet NaN scale (0x7fc00000u) and non-zero weights (129);
// uMax <= 0x0d800000u (zero/tiny) stores 0.0f scale and 128 (zero).
template <int BN_T, bool SWIGLU2>
__global__ void __launch_bounds__(256)
packW8SliceK(const half* __restrict__ W, uint8_t* __restrict__ out, float* __restrict__ wSc,
             int K, int ldW, int colOff, int N, int I)
#if LF_OWN_DIFF
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  const int n = blockIdx.x;
  if (n >= N) return;
  int srcCol = colOff + n;
  if constexpr (SWIGLU2) {
    const int tile = n >> 7, wn = (n >> 6) & 1, loc = n & 63;
    const int h = tile * 64 + wn * 32 + (loc & 31);
    srcCol = colOff + ((loc < 32) ? h : (I + h));
  }
  const int tid = threadIdx.x;
  uint32_t uMax = 0u;
  for (int k = tid; k < K; k += 256) {
    const uint32_t ua = __float_as_uint(__half2float(W[(size_t)k * ldW + srcCol])) & 0x7fffffffu;
    if (ua > uMax) uMax = ua;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const uint32_t other = __shfl_xor_sync(~0u, uMax, o);
    if (other > uMax) uMax = other;
  }
  __shared__ uint32_t sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = uMax;
  __syncthreads();
  if (tid < 32) {
    uint32_t v = (tid < 8) ? sm[tid] : 0u;
#pragma unroll
    for (int o = 4; o; o >>= 1) {
      const uint32_t other = __shfl_xor_sync(~0u, v, o);
      if (other > v) v = other;
    }
    if (tid == 0) sm[0] = v;
  }
  __syncthreads();
  const uint32_t gMax = sm[0];
  const bool bad  = (gMax >= 0x7f800000u);
  const bool tiny = (!bad && gMax <= 0x0d800000u);
  const bool ok   = (!bad && !tiny);
  const float rmx = __uint_as_float(gMax);
  const float qSc = ok ? (127.f / rmx) : 0.f;
  if (tid == 0) wSc[n] = bad ? __uint_as_float(0x7fc00000u) : (ok ? (rmx * (1.f / 127.f)) : 0.f);

  const int nt = n / BN_T, row = n & (BN_T - 1);
  const int kc = K >> 5;
  for (int e = tid; e < K; e += 256) {
    const int kt = e >> 5, rem32 = e & 31, k16 = rem32 >> 4, rem16 = rem32 & 15;
    const int tig = rem16 >> 2, b = rem16 & 3;
    const int k_in = k16 * 16 + ((b >> 1) * 8) + tig * 2 + (b & 1);
    const int k = kt * 32 + k_in;
    const int q = bad ? 129 : (ok ? (__float2int_rn(__half2float(W[(size_t)k * ldW + srcCol]) * qSc) + 128) : 128);
    const size_t dstIdx = ((size_t)nt * kc + kt) * ((size_t)BN_T * 32) + (size_t)row * 32 + rem32;
    out[dstIdx] = (uint8_t)q;
  }
#else
  (void)W; (void)out; (void)wSc; (void)K; (void)ldW; (void)colOff; (void)N; (void)I; __trap();
#endif
}
#else
;
#endif

// =================================================================================================
// Shared Pipelined Gated Residual Epilogue (FP32 act or BF16 ACT16 act, FP16-weight or W8A16 scaled;
// FP32-accumulated residual add without intermediate half rounding: higher precision, differing bytes)
// =================================================================================================
template <int BM, int BN_T, bool ACT16, bool L2KEEP, bool HAS_WSC>
D16_DEV void epilogueGatedAdd(float (&acc)[BM / 32][BN_T / 16][4], uint8_t* smem,
                              void* __restrict__ actPtr, const half* __restrict__ gate, int ldg,
                              const float* __restrict__ wSc, int m0, int nt, int rows, int period, float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int MI = BM / 32;
  constexpr int NJ2 = BN_T / 16;
  constexpr int WN_COLS = BN_T / 2;
  constexpr int LDO = WN_COLS + 8;
  constexpr int LANES_PER_ROW = WN_COLS / 4;
  constexpr int ROWS_PER_ITER = 32 / LANES_PER_ROW;
  constexpr int ITERS = 16 / ROWS_PER_ITER;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, tig = lane & 3;
  float* Os = reinterpret_cast<float*>(smem) + (size_t)warp * 16 * LDO;
  const int c0 = nt * BN_T + wn * WN_COLS;
  const int col4 = (lane & (LANES_PER_ROW - 1)) * 4;
  const int rSub = lane / LANES_PER_ROW;

  float2 sc[HAS_WSC ? NJ2 : 1];
  if constexpr (HAS_WSC) {
#pragma unroll
    for (int j = 0; j < NJ2; ++j) {
      const float2 v = *reinterpret_cast<const float2*>(wSc + c0 + j * 8 + tig * 2);
      sc[j] = make_float2(v.x * alpha, v.y * alpha);
    }
  }

  uint64_t keep = 0;
  if constexpr (L2KEEP) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(keep));

#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    asm volatile("" ::: "memory");
#pragma unroll
    for (int j = 0; j < NJ2; ++j) {
      const float* p = acc[mi][j];
      const int col = j * 8 + tig * 2;
      if constexpr (HAS_WSC) {
        *reinterpret_cast<float2*>(Os + g * LDO + col)       = make_float2(p[0] * sc[j].x, p[1] * sc[j].y);
        *reinterpret_cast<float2*>(Os + (g + 8) * LDO + col) = make_float2(p[2] * sc[j].x, p[3] * sc[j].y);
      } else {
        *reinterpret_cast<float2*>(Os + g * LDO + col)       = make_float2(p[0] * alpha, p[1] * alpha);
        *reinterpret_cast<float2*>(Os + (g + 8) * LDO + col) = make_float2(p[2] * alpha, p[3] * alpha);
      }
    }
    __syncwarp();

    const int rBase = m0 + wm * (MI * 16) + mi * 16 + rSub;
    int pr = (rBase < rows) ? (rBase % period) : 0;
    float4 av[ITERS];
    uint2 g2[ITERS];
    int rArr[ITERS];
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      const int r = rBase + it * ROWS_PER_ITER;
      rArr[it] = r;
      if (r < rows) {
        g2[it] = __ldg(reinterpret_cast<const uint2*>(gate + (size_t)pr * ldg + c0 + col4));
        if constexpr (ACT16) {
          const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(actPtr) + (size_t)r * 768 + c0 + col4;
          uint2 u;
          if constexpr (L2KEEP) {
            asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(u.x), "=r"(u.y) : "l"(p), "l"(keep) : "memory");
          } else {
            u = *reinterpret_cast<const uint2*>(p);
          }
          av[it] = bf2f4(u);
        } else {
          const float* p = reinterpret_cast<const float*>(actPtr) + (size_t)r * 768 + c0 + col4;
          if constexpr (L2KEEP) {
            asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=f"(av[it].x), "=f"(av[it].y), "=f"(av[it].z), "=f"(av[it].w) : "l"(p), "l"(keep) : "memory");
          } else {
            av[it] = *reinterpret_cast<const float4*>(p);
          }
        }
        if (period >= ROWS_PER_ITER) { pr += ROWS_PER_ITER; if (pr >= period) pr -= period; }
        else pr = (r + ROWS_PER_ITER) % period;
      }
    }
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      const int r = rArr[it];
      if (r < rows) {
        const float4 yv = *reinterpret_cast<const float4*>(Os + (it * ROWS_PER_ITER + rSub) * LDO + col4);
        const half* gh = reinterpret_cast<const half*>(&g2[it]);
        if constexpr (ACT16) {
          av[it].x += yv.x * sigmH(__half2float(gh[0]));
          av[it].y += yv.y * sigmH(__half2float(gh[1]));
          av[it].z += yv.z * sigmH(__half2float(gh[2]));
          av[it].w += yv.w * sigmH(__half2float(gh[3]));
          const uint2 u = f42bf2(av[it]);
          __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(actPtr) + (size_t)r * 768 + c0 + col4;
          if constexpr (L2KEEP) {
            asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;" :: "l"(p), "r"(u.x), "r"(u.y), "l"(keep) : "memory");
          } else {
            *reinterpret_cast<uint2*>(p) = u;
          }
        } else {
          av[it].x += yv.x * sigm(__half2float(gh[0]));
          av[it].y += yv.y * sigm(__half2float(gh[1]));
          av[it].z += yv.z * sigm(__half2float(gh[2]));
          av[it].w += yv.w * sigm(__half2float(gh[3]));
          float* p = reinterpret_cast<float*>(actPtr) + (size_t)r * 768 + c0 + col4;
          if constexpr (L2KEEP) {
            asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(p), "f"(av[it].x), "f"(av[it].y), "f"(av[it].z), "f"(av[it].w), "l"(keep) : "memory");
          } else {
            *reinterpret_cast<float4*>(p) = av[it];
          }
        }
      }
    }
    if (mi + 1 < MI) __syncwarp();
  }
#else
  (void)acc; (void)smem; (void)actPtr; (void)gate; (void)ldg; (void)wSc; (void)m0; (void)nt; (void)rows; (void)period; (void)alpha;
  __trap();
#endif
}

// =================================================================================================
// FP16-in / FP32-acc Fused O/W2 + FP32-Accumulated Residual Add (no intermediate half rounding; higher
// precision, differing bytes, default OFF for FoldBench) + Full-GPU AdaLN-Only Kernel
// =================================================================================================
template <int BM, int BN_T, int ST, int MINB, bool ACT16, bool L2KEEP>
__global__ void __launch_bounds__(NTHR, MINB)
linearGatedAdd80K(const half* __restrict__ X, const half* __restrict__ Wp,
                  void* __restrict__ actPtr, const half* __restrict__ gate, int ldg,
                  int rows, int K, int period, float alpha)
#if LF_OWN_DIFF
{
  static_assert(4 * 16 * (BN_T / 2 + 8) * 4 <= ST * (BM + BN_T) * BK * 2, "linearGatedAdd80K epilogue fits in SMEM");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  gate += LF_DT_OFF[1];
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int NT = 768 / BN_T;
  constexpr int GM = 8;
  constexpr int MI = BM / 32;
  float acc[MI][BN_T / 16][4] = {};

  const int mT = (rows + BM - 1) / BM;
  const int bid = (int)blockIdx.x;
  const int gSize = GM * NT, gid = bid / gSize, mBase = gid * GM;
  const int gm = (mBase + GM <= mT) ? GM : (mT - mBase);
  const int rem = bid - gid * gSize;
  const int nt = rem / gm;
  const int m0 = (mBase + (rem - nt * gm)) * BM;

  mainloop4wF16<BM, BN_T, ST>(X, Wp + (size_t)nt * (size_t)K * BN_T, m0, rows, K, smem, acc);
  __syncthreads();
  epilogueGatedAdd<BM, BN_T, ACT16, L2KEEP, false>(acc, smem, actPtr, gate, ldg, nullptr, m0, nt, rows, period, alpha);
#else
  (void)X; (void)Wp; (void)actPtr; (void)gate; (void)ldg; (void)rows; (void)K; (void)period; (void)alpha; __trap();
#endif
}
#else
;
#endif

// Keep a per-thread vote over live half stores. Exponent 31 carries into
// the sign bit of its lane. The low half cannot carry into the high one.
D16_DEV uint32_t w8ExponentCarry(uint32_t h) {
  return (h & 0x7c007c00u) + 0x04000400u;
}
D16_DEV uint4 w8Watch(uint4 v, uint32_t& bad) {
  bad |= w8ExponentCarry(v.x) | w8ExponentCarry(v.y) | w8ExponentCarry(v.z) | w8ExponentCarry(v.w);
  return v;
}

template <bool RAW, bool ACT16, bool L2KEEP>
__global__ void __launch_bounds__(96)
adaLnOnly80K(const void* __restrict__ actPtr, const half* __restrict__ scale, const half* __restrict__ shift,
             int lds, half* __restrict__ out, int period, unsigned* ovf)
#if LF_OWN_DIFF
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  {
    const unsigned long long oN = LF_DT_OFF[0];
    scale += oN; shift += oN;
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = warp * 256 + lane * 4;
  const size_t token = blockIdx.y;
  const size_t base = ((size_t)blockIdx.x * (size_t)period + token) * 768 + c;
  float4 v[2];
  uint2 sc2[2], sh2[2];
  uint64_t keep = 0;
  if constexpr (L2KEEP) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(keep));
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if constexpr (ACT16) {
      const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(actPtr) + base + h * 128;
      uint2 u;
      if constexpr (L2KEEP) {
        asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;" : "=r"(u.x), "=r"(u.y) : "l"(p), "l"(keep) : "memory");
      } else {
        u = *reinterpret_cast<const uint2*>(p);
      }
      v[h] = bf2f4(u);
    } else {
      const float* p = reinterpret_cast<const float*>(actPtr) + base + h * 128;
      if constexpr (L2KEEP) {
        asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=f"(v[h].x), "=f"(v[h].y), "=f"(v[h].z), "=f"(v[h].w) : "l"(p), "l"(keep) : "memory");
      } else {
        v[h] = *reinterpret_cast<const float4*>(p);
      }
    }
    const int col = c + h * 128;
    sc2[h] = __ldg(reinterpret_cast<const uint2*>(scale + token * lds + col));
    sh2[h] = __ldg(reinterpret_cast<const uint2*>(shift + token * lds + col));
  }
  auto sum4 = [](float4 x) { return (x.x + x.y) + (x.z + x.w); };
  float s = sum4(v[0]) + sum4(v[1]);
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float redMean[3], redMean2[3], redVar[3], redVar2[3];
  if (!lane) redMean[warp] = s;
  __syncthreads();
  const float mean = __fdiv_rn(redMean[0] + redMean[1] + redMean[2], 768.f);
  auto sqD4 = [mean](float4 x) {
    const float d0 = x.x - mean, d1 = x.y - mean, d2 = x.z - mean, d3 = x.w - mean;
    return (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
  };
  float ss = sqD4(v[0]) + sqD4(v[1]);
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (!lane) redVar[warp] = ss;
  __syncthreads();
  const float varSum = redVar[0] + redVar[1] + redVar[2];
  float mu = mean, inv;
  if (__builtin_expect(isfinite(mean) && isfinite(varSum), 1)) {
    inv = rsqrtf(__fdiv_rn(varSum, 768.f) + ADA_EPS);
  } else {
    constexpr float S = 0x1p-72f;
    v[0] = make_float4(v[0].x * S, v[0].y * S, v[0].z * S, v[0].w * S);
    v[1] = make_float4(v[1].x * S, v[1].y * S, v[1].z * S, v[1].w * S);
    float s2 = sum4(v[0]) + sum4(v[1]);
#pragma unroll
    for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if (!lane) redMean2[warp] = s2;
    __syncthreads();
    const float m2a = redMean2[0], m2b = redMean2[1], m2c = redMean2[2];
    mu = (m2a == m2b && m2b == m2c) ? (m2a * 0x1p-8f) : __fdiv_rn(m2a + m2b + m2c, 768.f);
    auto sqS4 = [mu](float4 x) {
      const float d0 = x.x - mu, d1 = x.y - mu, d2 = x.z - mu, d3 = x.w - mu;
      return (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
    };
    float ss2 = sqS4(v[0]) + sqS4(v[1]);
#pragma unroll
    for (int o = 16; o; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
    if (!lane) redVar2[warp] = ss2;
    __syncthreads();
    const float vS = __fdiv_rn(redVar2[0] + redVar2[1] + redVar2[2], 768.f);
    inv = (vS == 0.f && isfinite(mu)) ? 0.f : rsqrtf(vS);
  }
  uint32_t bad = 0;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const half* sch = reinterpret_cast<const half*>(&sc2[h]);
    const half* shh = reinterpret_cast<const half*>(&sh2[h]);
    auto fsc = [&](int idx) { const float sv = __half2float(sch[idx]); return RAW ? sv : sigmH(sv); };
    uint2 packed;
    packed.x = packH2(fsc(0) * ((v[h].x - mu) * inv) + __half2float(shh[0]),
                      fsc(1) * ((v[h].y - mu) * inv) + __half2float(shh[1]));
    packed.y = packH2(fsc(2) * ((v[h].z - mu) * inv) + __half2float(shh[2]),
                      fsc(3) * ((v[h].w - mu) * inv) + __half2float(shh[3]));
    if constexpr (LF_DIFF16_GA_W8_SM80 != 0) bad |= w8ExponentCarry(packed.x) | w8ExponentCarry(packed.y);
    *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
  }
  if constexpr (LF_DIFF16_GA_W8_SM80 != 0) {
    if (ovf && __any_sync(0xffffffffu, (bad & 0x80008000u) != 0u) && lane == 0) atomicOr(ovf, 1u);
  } else {
    (void)bad;
    (void)ovf;
  }
#else
  (void)actPtr; (void)scale; (void)shift; (void)lds; (void)out; (void)period; (void)ovf; __trap();
#endif
}
#else
;
#endif

// =================================================================================================
// FP16-in / FP32-acc Linear GEMM (QKV 768->3072 OR Hybrid Q/K 768->1536 ldOut=3072)
// =================================================================================================
template <int BM, int BN_T, int ST, int MINB>
__global__ void __launch_bounds__(NTHR, MINB)
linearQkv80K(const half* __restrict__ X, const half* __restrict__ Wp, half* __restrict__ out,
             int rows, int K, int N, int ldOut)
#if LF_OWN_DIFF
{
  constexpr int WN_COLS = BN_T / 2;
  constexpr int LDO = WN_COLS + 8;
  static_assert(4 * 16 * LDO * 2 <= ST * (BM + BN_T) * BK * 2, "linearQkv80K epilogue fits in SMEM");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int MI = BM / 32;
  constexpr int NJ2 = BN_T / 16;
  float acc[MI][NJ2][4] = {};
  const int nT = N / BN_T, mT = (rows + BM - 1) / BM;
  const int bid = (int)blockIdx.x;
  constexpr int GM = 8;
  const int gSize = GM * nT, gid = bid / gSize, mBase = gid * GM;
  const int gm = (mBase + GM <= mT) ? GM : (mT - mBase);
  const int rem = bid - gid * gSize;
  const int nt = rem / gm;
  const int m0 = (mBase + (rem - nt * gm)) * BM;

  mainloop4wF16<BM, BN_T, ST>(X, Wp + (size_t)nt * (size_t)K * BN_T, m0, rows, K, smem, acc);
  __syncthreads();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, tig = lane & 3;
  half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
  const int c0 = nt * BN_T + wn * WN_COLS;
  constexpr int CHUNKS_PER_ROW = WN_COLS / 8;
  constexpr int ROWS_PER_STEP = 32 / CHUNKS_PER_ROW;
  const int c8 = (lane & (CHUNKS_PER_ROW - 1)) * 8, rL = lane / CHUNKS_PER_ROW;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    asm volatile("" ::: "memory");
#pragma unroll
    for (int j = 0; j < NJ2; ++j) {
      const float* p = acc[mi][j];
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = packH2(p[0], p[1]);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = packH2(p[2], p[3]);
    }
    __syncwarp();
    const int rB = m0 + wm * (MI * 16) + mi * 16 + rL;
#pragma unroll
    for (int rr = 0; rr < 16; rr += ROWS_PER_STEP) {
      if (rB + rr < rows)
        *reinterpret_cast<uint4*>(out + (size_t)(rB + rr) * (size_t)ldOut + c0 + c8) =
            *reinterpret_cast<const uint4*>(Os + (rr + rL) * LDO + c8);
    }
    if (mi + 1 < MI) __syncwarp();
  }
#else
  (void)X; (void)Wp; (void)out; (void)rows; (void)K; (void)N; (void)ldOut; __trap();
#endif
}
#else
;
#endif

// =================================================================================================
// --approx W8A16 Kernels (O/W2+GatedAdd, QKV/Hybrid-QK Linear, 2-branch SwiGLU)
// =================================================================================================
template <int BM, int BN_T, int ST, int MINB, bool ACT16, bool L2KEEP>
__global__ void __launch_bounds__(NTHR, MINB)
linearGatedAddW8_80K(const half* __restrict__ X, const uint8_t* __restrict__ Wp, const float* __restrict__ wSc,
                     void* __restrict__ actPtr, const half* __restrict__ gate, int ldg,
                     int rows, int K, int period, float alpha)
#if LF_OWN_DIFF
{
  static_assert(4 * 16 * (BN_T / 2 + 8) * 4 <= ST * (BM * BK * 2 + BN_T * BK), "linearGatedAddW8_80K epilogue fits in SMEM");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  gate += LF_DT_OFF[1];
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int NT = 768 / BN_T;
  constexpr int GM = 8;
  constexpr int MI = BM / 32;
  float acc[MI][BN_T / 16][4] = {};

  const int mT = (rows + BM - 1) / BM;
  const int bid = (int)blockIdx.x;
  const int gSize = GM * NT, gid = bid / gSize, mBase = gid * GM;
  const int gm = (mBase + GM <= mT) ? GM : (mT - mBase);
  const int rem = bid - gid * gSize;
  const int nt = rem / gm;
  const int m0 = (mBase + (rem - nt * gm)) * BM;

  mainloop4wW8<BM, BN_T, ST>(X, Wp + (size_t)nt * (size_t)K * BN_T, m0, rows, K, smem, acc);
  __syncthreads();
  epilogueGatedAdd<BM, BN_T, ACT16, L2KEEP, true>(acc, smem, actPtr, gate, ldg, wSc, m0, nt, rows, period, alpha);
#else
  (void)X; (void)Wp; (void)wSc; (void)actPtr; (void)gate; (void)ldg; (void)rows; (void)K; (void)period; (void)alpha; __trap();
#endif
}
#else
;
#endif

template <int BM, int BN_T, int ST, int MINB>
__global__ void __launch_bounds__(NTHR, MINB)
linearQkvW8_80K(const half* __restrict__ X, const uint8_t* __restrict__ Wp, const float* __restrict__ wSc,
                half* __restrict__ out, int rows, int K, int N, int ldOut, unsigned* ovf)
#if LF_OWN_DIFF
{
  constexpr int WN_COLS = BN_T / 2;
  constexpr int LDO = WN_COLS + 8;
  static_assert(4 * 16 * LDO * 2 <= ST * (BM * BK * 2 + BN_T * BK), "linearQkvW8_80K epilogue fits in SMEM");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int MI = BM / 32;
  constexpr int NJ2 = BN_T / 16;
  float acc[MI][NJ2][4] = {};
  const int nT = N / BN_T, mT = (rows + BM - 1) / BM;
  const int bid = (int)blockIdx.x;
  constexpr int GM = 8;
  const int gSize = GM * nT, gid = bid / gSize, mBase = gid * GM;
  const int gm = (mBase + GM <= mT) ? GM : (mT - mBase);
  const int rem = bid - gid * gSize;
  const int nt = rem / gm;
  const int m0 = (mBase + (rem - nt * gm)) * BM;

  mainloop4wW8<BM, BN_T, ST>(X, Wp + (size_t)nt * (size_t)K * BN_T, m0, rows, K, smem, acc);
  __syncthreads();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, tig = lane & 3;
  half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
  const int c0 = nt * BN_T + wn * WN_COLS;
  constexpr int CHUNKS_PER_ROW = WN_COLS / 8;
  constexpr int ROWS_PER_STEP = 32 / CHUNKS_PER_ROW;
  const int c8 = (lane & (CHUNKS_PER_ROW - 1)) * 8, rL = lane / CHUNKS_PER_ROW;
  uint32_t bad = 0;
  float2 sc[NJ2];
#pragma unroll
  for (int j = 0; j < NJ2; ++j) sc[j] = *reinterpret_cast<const float2*>(wSc + c0 + j * 8 + tig * 2);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    asm volatile("" ::: "memory");
#pragma unroll
    for (int j = 0; j < NJ2; ++j) {
      const float* p = acc[mi][j];
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = packH2(p[0] * sc[j].x, p[1] * sc[j].y);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = packH2(p[2] * sc[j].x, p[3] * sc[j].y);
    }
    __syncwarp();
    const int rB = m0 + wm * (MI * 16) + mi * 16 + rL;
#pragma unroll
    for (int rr = 0; rr < 16; rr += ROWS_PER_STEP) {
      if (rB + rr < rows)
        *reinterpret_cast<uint4*>(out + (size_t)(rB + rr) * (size_t)ldOut + c0 + c8) =
            w8Watch(*reinterpret_cast<const uint4*>(Os + (rr + rL) * LDO + c8), bad);
    }
    if (mi + 1 < MI) __syncwarp();
  }
  if (ovf && __any_sync(0xffffffffu, (bad & 0x80008000u) != 0u) && lane == 0) atomicOr(ovf, 1u);
#else
  (void)X; (void)Wp; (void)wSc; (void)out; (void)rows; (void)K; (void)N; (void)ldOut; (void)ovf; __trap();
#endif
}
#else
;
#endif

template <int BM, int ST, int MINB>
__global__ void __launch_bounds__(NTHR, MINB)
upSwigluW8_80K(const half* __restrict__ X, const uint8_t* __restrict__ Wp, const float* __restrict__ wSc,
               half* __restrict__ out, int rows, int C, int I, unsigned* ovf)
#if LF_OWN_DIFF
{
  constexpr int LDO = 40;
  static_assert(4 * 16 * LDO * 2 <= ST * (BM * BK * 2 + 128 * BK), "upSwigluW8_80K epilogue fits in SMEM");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int MI = BM / 32;
  float acc[MI][8][4] = {};
  const int nT = I >> 6, mT = (rows + BM - 1) / BM;
  const int bid = (int)blockIdx.x;
  constexpr int GM = 8;
  const int gSize = GM * nT, gid = bid / gSize, mBase = gid * GM;
  const int gm = (mBase + GM <= mT) ? GM : (mT - mBase);
  const int rem = bid - gid * gSize;
  const int nt = rem / gm;
  const int m0 = (mBase + (rem - nt * gm)) * BM;

  mainloop4wW8<BM, 128, ST>(X, Wp + (size_t)nt * (size_t)C * 128, m0, rows, C, smem, acc);
  __syncthreads();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, tig = lane & 3;
  half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
  const int c0 = nt * 64 + wn * 32, c8 = (lane & 3) * 8, rL = lane >> 2;
  uint32_t bad = 0;
  float2 sa[4], sb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int scBase = nt * 128 + wn * 64 + j * 8 + tig * 2;
    sa[j] = *reinterpret_cast<const float2*>(wSc + scBase);
    sb[j] = *reinterpret_cast<const float2*>(wSc + scBase + 32);
  }
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    asm volatile("" ::: "memory");
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float* pa = acc[mi][j];
      const float* pb = acc[mi][j + 4];
      const float a0 = pa[0] * sa[j].x, a1 = pa[1] * sa[j].y, a2 = pa[2] * sa[j].x, a3 = pa[3] * sa[j].y;
      const float b0 = pb[0] * sb[j].x, b1 = pb[1] * sb[j].y, b2 = pb[2] * sb[j].x, b3 = pb[3] * sb[j].y;
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = packH2(a0 * sigm(a0) * b0, a1 * sigm(a1) * b1);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = packH2(a2 * sigm(a2) * b2, a3 * sigm(a3) * b3);
    }
    __syncwarp();
    const int r0 = m0 + wm * (MI * 16) + mi * 16 + rL;
    if (r0 < rows)
      *reinterpret_cast<uint4*>(out + (size_t)r0 * (size_t)I + c0 + c8) = w8Watch(*reinterpret_cast<const uint4*>(Os + rL * LDO + c8), bad);
    if (r0 + 8 < rows)
      *reinterpret_cast<uint4*>(out + (size_t)(r0 + 8) * (size_t)I + c0 + c8) = w8Watch(*reinterpret_cast<const uint4*>(Os + (rL + 8) * LDO + c8), bad);
    if (mi + 1 < MI) __syncwarp();
  }
  if (ovf && __any_sync(0xffffffffu, (bad & 0x80008000u) != 0u) && lane == 0) atomicOr(ovf, 1u);
#else
  (void)X; (void)Wp; (void)wSc; (void)out; (void)rows; (void)C; (void)I; (void)ovf; __trap();
#endif
}
#else
;
#endif

// =================================================================================================
// Host Dispatch, Wave-Matched Tile Selectors, Rule-5 ptxVersion Probes, and Single heldPool() Slab
// =================================================================================================
inline bool sm80AmpereOk() {
  static const bool ok = [] {
    const int cc = ccOf();
    return bf16Kernels() && cc >= 80 && cc < 89 && smHolds(2, (size_t)3 * (128 + 128) * BK * 2);
  }();
  return ok;
}

inline bool has164kSmem() {
  static const bool big = smHolds(2, (size_t)4 * (192 + 128) * BK * 2);  // 80 KB x 2 <= 164 KB
  return big;
}

inline LF_TLS bool SOL_MODEL_ON = false;  // set at model load in af3.cu (default: sm_80 openbind0/boltz2 --fp8)

#if LF_DIFF16_TC5
// As with ccOf(), the loaded image is fixed per rank. Pass the address across the
// TU boundary, never a host snapshot of the step selected during graph capture.
inline LF_TLS const unsigned long long* tc5Offsets = nullptr;
inline bool tc5Ready() {
  static LF_TLS int state = 0;
  if (state) return state == 1;
  if (capturingNow()) return false;
  state = -1;
  if (!tc5diff16::configure()) return false;
  void* p = nullptr;
  CK(cudaGetSymbolAddress(&p, LF_DT_OFF));
  tc5Offsets = static_cast<const unsigned long long*>(p);
  (void)tc5a::encoder();
  state = 1;
  return true;
}

// W^T X^T: the short MMA dimension is the number of token rows. Increase it
// in groups of 16 to avoid a nearly empty second wave on a full B200.
inline int tc5Rows(int rows) {
  const int sm = gemm16Sms();
  return rows <= 16 * sm ? 16 : rows <= 32 * sm ? 32 : 48;
}
#endif

inline bool gaActive() {
#if LF_DIFF16_TC5
  if (ccOf() == 100) return tc5Ready();
#endif
#if LF_DIFF16_GA_SM80
  return SOL_MODEL_ON && sm80AmpereOk();
#else
  return false;
#endif
}

inline bool qkvActive() {
#if LF_DIFF16_QKV_SM80
  return SOL_MODEL_ON && sm80AmpereOk();
#else
  return false;
#endif
}

// HOLD and OFF can change between a normal call, a retry and the next job.
inline bool w8CanRetry() {
#if defined(LF_FL90)
  return sm80AmpereOk() && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
         (!capturingNow() || fl90::pvOvfSlot() != nullptr);
#else
  return false;
#endif
}
inline unsigned* w8OvfDev() {
#if defined(LF_FL90)
  if (!fl90::pvOvfSlot() && capturingNow()) return nullptr;
  return fl90::pvOvfDev();
#else
  return nullptr;
#endif
}
inline unsigned* w8LaunchFlag() {
#if defined(LF_FL90)
  if (!w8CanRetry()) return nullptr;
  unsigned* const ovf = w8OvfDev();
  if (!ovf) return nullptr;
  fl90::PV_HACC_USED = true;
  return ovf;
#else
  return nullptr;
#endif
}
inline bool w8Active() {
#if LF_DIFF16_W8A16_SM80
  return w8CanRetry();
#else
  return false;
#endif
}

inline bool gaW8Active() {
#if LF_DIFF16_GA_W8_SM80
  return w8CanRetry();
#else
  return false;
#endif
}

inline bool hybQkActive() {
#if LF_DIFF16_HYBQK_SM80
  return SOL_MODEL_ON && sm80AmpereOk();
#else
  return false;
#endif
}

inline bool hybQkW8Active() {
#if LF_DIFF16_HYBQK_W8_SM80
  return w8CanRetry();
#else
  return false;
#endif
}

// Rule 5 (loaded-code portability): probe cudaFuncGetAttributes ptxVersion in [80, 89) before raising SMEM.
template <class Fn>
inline bool probeSm80Attr(Fn fn, size_t smemBytes, const char* name, int& state) {
  if (state != 0) return state == 1;
  if (capturingNow()) lfFailJob("diff16: kernel attributes not prepared before stream capture");
  if (!smHolds(1, smemBytes)) { state = -1; return false; }
  cudaFuncAttributes a{};
  const cudaError_t err = cudaFuncGetAttributes(&a, fn);
  if (err != cudaSuccess || a.ptxVersion < 80 || a.ptxVersion >= 89) {
    cudaGetLastError();
    state = -1;
    return false;
  }
  smemAttrNamed(fn, smemBytes, name);
  state = 1;
  return true;
}

inline bool probeAdaLn(bool raw, bool act16, bool l2keep) {
  auto check = [&](auto fn, int& st) -> bool {
    if (st != 0) return st == 1;
    if (capturingNow()) lfFailJob("diff16: kernel attributes not prepared before stream capture");
    cudaFuncAttributes a{};
    const cudaError_t err = cudaFuncGetAttributes(&a, fn);
    if (err != cudaSuccess || a.ptxVersion < 80 || a.ptxVersion >= 89) {
      cudaGetLastError();
      st = -1;
      return false;
    }
    st = 1;
    return true;
  };
  static LF_TLS int st[8] = {};
  const int idx = (raw ? 4 : 0) | (act16 ? 2 : 0) | (l2keep ? 1 : 0);
  switch (idx) {
    case 0: return check((adaLnOnly80K<false, false, false>), st[0]);
    case 1: return check((adaLnOnly80K<false, false, true>),  st[1]);
    case 2: return check((adaLnOnly80K<false, true,  false>), st[2]);
    case 3: return check((adaLnOnly80K<false, true,  true>),  st[3]);
    case 4: return check((adaLnOnly80K<true,  false, false>), st[4]);
    case 5: return check((adaLnOnly80K<true,  false, true>),  st[5]);
    case 6: return check((adaLnOnly80K<true,  true,  false>), st[6]);
    case 7: return check((adaLnOnly80K<true,  true,  true>),  st[7]);
    default: return false;
  }
}

inline bool probePackW8(int bn, bool swiglu2) {
  auto check = [&](auto fn, int& st) -> bool {
    if (st != 0) return st == 1;
    if (capturingNow()) lfFailJob("diff16: kernel attributes not prepared before stream capture");
    cudaFuncAttributes a{};
    const cudaError_t err = cudaFuncGetAttributes(&a, fn);
    if (err != cudaSuccess || a.ptxVersion < 80 || a.ptxVersion >= 89) {
      cudaGetLastError();
      st = -1;
      return false;
    }
    st = 1;
    return true;
  };
  static LF_TLS int st64 = 0, st128 = 0, st128s = 0;
  if (swiglu2) return check((packW8SliceK<128, true>), st128s);
  return (bn == 64) ? check((packW8SliceK<64, false>), st64)
                    : check((packW8SliceK<128, false>), st128);
}

// SM-aware wave-fill tile selector for N=768 linearGatedAdd:
//   - Never launches < 1.0 CTA/SM.
//   - On 164 KB sm_80 (108-SM A100): M=1000 -> 64x64 (192 CTAs = 1.78 c/SM); M=2000 -> 64x64 for W8A16
//     (384 CTAs = 3.56 c/SM in one 4-CTA wave, hiding W8 dequant latency) and 128x64 for FP16 weights
//     (192 CTAs = 1.78 c/SM, halving FP16 weight traffic vs 64x64); M=5000 -> 160x128 (192 CTAs).
//   - On 56-SM A30: M=1000 -> 128x64 (96 CTAs = 1.71 c/SM), M=2000 -> 128x128 (96 CTAs = 1.71 c/SM).
inline std::pair<int, int> selectGaTile(int rows, bool bigSmem, bool useW8) {
#if LF_DIFF16_TC5
  if (ccOf() == 100 && !useW8) return {tc5Rows(rows), 768};
#endif
  const int sms = gemm16Sms();
#if LF_DIFF16_GA_64X64_SM80
  const int ctas128x64  = 12 * ((rows + 127) / 128);
  const int ctas128x128 =  6 * ((rows + 127) / 128);
  if (ctas128x64 < sms)  return { 64, 64 };
  if (ctas128x128 < sms) {
    const bool want64 = (LF_DIFF16_GA_64X64_SM80 >= 2) || useW8;
    if (want64 && bigSmem && 12 * ((rows + 63) / 64) <= 4 * sms) return { 64, 64 };
    return { 128, 64 };
  }
  struct Cand { int bm, bn, maxOcc; float perf; };
  const Cand cands[3] = {
    { 128,  64, bigSmem ? 3 : 2, 0.96f },
    { 128, 128, 2,               1.04f },
    { 160, 128, 2,               bigSmem ? 1.09f : 1.05f },
  };
  int bestBm = 128, bestBn = 128;
  float bestScore = 1e30f;
  for (const auto& c : cands) {
    const int mt = (rows + c.bm - 1) / c.bm;
    const int ctas = mt * (768 / c.bn);
    const int cap = sms * c.maxOcc;
    const int fullW = ctas / cap, rem = ctas % cap;
    float effW = (float)fullW;
    if (rem > 0) {
      const int remC = (rem + sms - 1) / sms;
      effW += (float)remC / (float)c.maxOcc * (remC == 1 ? 1.20f : 1.00f);
    }
    const float sc = effW * (float)(c.maxOcc * c.bm * c.bn) / c.perf;
    if (sc < bestScore) { bestScore = sc; bestBm = c.bm; bestBn = c.bn; }
  }
  return { bestBm, bestBn };
#else
  (void)useW8;
  const int ctas128x128 = 6 * ((rows + 127) / 128);
  if (ctas128x128 * 10 < sms * 7) return { 128, 64 };
  struct Cand { int bm; float perf; };
  const Cand cands[2] = {
    { 128, 1.04f },
    { 160, bigSmem ? 1.09f : 1.05f },
  };
  int bestBm = 128;
  float bestScore = 1e30f;
  for (const auto& c : cands) {
    const int mt = (rows + c.bm - 1) / c.bm;
    const int ctas = mt * 6;
    const int cap = sms * 2;
    const int fullW = ctas / cap, rem = ctas % cap;
    float effW = (float)fullW;
    if (rem > 0) effW += (((rem + sms - 1) / sms) == 1) ? 0.62f : 1.00f;
    const float sc = effW * (float)(2 * c.bm * 128) / c.perf;
    if (sc < bestScore) { bestScore = sc; bestBm = c.bm; }
  }
  return { bestBm, 128 };
#endif
}

inline std::pair<int, int> selectWideTile(int rows, int N, bool bigSmem, bool isW8) {
  const int sms = gemm16Sms();
  const int nT128 = N >> 7;
  const int ctas128x128 = nT128 * ((rows + 127) / 128);
  if (ctas128x128 < sms && (N & 63) == 0) return { 128, 64 };
  struct Cand { int bm; float perf; };
  const Cand cands[3] = {
    { 128, 1.03f },
    { 160, (bigSmem || isW8) ? 1.08f : 1.04f },
    { 192, bigSmem ? 1.09f : (isW8 ? 1.04f : 1.01f) },
  };
  int bestBm = 128;
  float bestScore = 1e30f;
  for (const auto& c : cands) {
    const int mt = (rows + c.bm - 1) / c.bm;
    const int ctas = mt * nT128;
    const int cap = sms * 2;
    const int fullW = ctas / cap, rem = ctas % cap;
    float effW = (float)fullW;
    if (rem > 0) effW += (((rem + sms - 1) / sms) == 1) ? 0.62f : 1.00f;
    const float sc = effW * (float)(2 * c.bm * 128) / c.perf;
    if (sc < bestScore) { bestScore = sc; bestBm = c.bm; }
  }
  return { bestBm, 128 };
}

// Static (shape, card) eligibility predicates (Rule 2: zero free-memory dependence; guards S=1 starvation
// and A100 FP16-weight shapes where cuBLAS 64x128_BK64 / 128x128_ST5 is faster).
inline bool gaShapeOk(int rows, int period, int kO, int kW2, bool useW8) {
#if LF_DIFF16_TC5
  if (ccOf() == 100)
    return !useW8 && rows >= 512 && rows <= INT_MAX - 64 && period > 0 && period <= 65535 &&
           kO == 768 && kW2 == 1536;
#endif
  if (rows < 512 || period <= 0 || (rows % period) != 0) return false;
  const int ns = rows / period;
  if (ns <= 0 || ns > 65535 || period > 65535) return false;
  if (kO <= 0 || (kO & 31) != 0 || kW2 <= 0 || (kW2 & 31) != 0) return false;
  const auto [bm, bn] = selectGaTile(rows, has164kSmem(), useW8);
  return (768 / bn) * ((rows + bm - 1) / bm) >= gemm16Sms();
}

inline bool qkvShapeOk(int rows, int K, int N, bool useW8) {
  if (rows < 512 || K <= 0 || N <= 0 || (K & 31) != 0 || (N & 127) != 0) return false;
  // On 108-SM cards, FP16-weight QKV beats cuBLAS in the mid-M regime (1536..3200), while cuBLAS
  // 64x128_BK64 (M<=1000) and 128x128_ST5 (M>=5000) remain faster; W8A16 wins across all M>=512.
  if (!useW8 && gemm16Sms() >= 80 && (rows < 1536 || rows > 3200)) return false;
  const auto [bm, bn] = selectWideTile(rows, N, has164kSmem(), useW8);
  return (N / bn) * ((rows + bm - 1) / bm) >= gemm16Sms();
}

inline bool hybQkShapeOk(int rows, int K, int N, bool useW8) {
  if (rows < 512 || K <= 0 || N <= 0 || (K & 31) != 0 || (N & 127) != 0) return false;
  if (gemm16Sms() >= 80) {
    if (rows < 1536) return false;
    if (!useW8 && rows > 3200) return false;
  }
  const auto [bm, bn] = selectWideTile(rows, N, has164kSmem(), useW8);
  return (N / bn) * ((rows + bm - 1) / bm) >= gemm16Sms();
}

inline bool upW8ShapeOk(int rows, int C, int I) {
  if (rows < 512 || C <= 0 || I <= 0 || (C & 31) != 0 || (I & 63) != 0) return false;
  const auto [bm, bn] = selectWideTile(rows, 2 * I, has164kSmem(), true);
  (void)bn;
  return (I >> 6) * ((rows + bm - 1) / bm) >= gemm16Sms();
}

// Disable L2 evict_last pinning of act when an unfused 3-branch SwiGLU (anyUp) streams a wide buffer
// larger than L2 capacity alongside act.
inline bool useGaL2Keep(int rows, int I, bool act16, bool anyUp) {
  if (!has164kSmem()) return false;
  if (!anyUp) return true;
  const size_t actBytes  = (size_t)rows * (act16 ? 1536u : 3072u);
  const size_t wideBytes = (size_t)rows * (size_t)(6 * I);
  const size_t l2Cap = (gemm16Sms() >= 80) ? (32u << 20) : (20u << 20);
  return (actBytes + wideBytes) <= l2Cap;
}

// =================================================================================================
// Single Contiguous heldPool() Weight Slab Cache (Rules 2, 3, 4, 5)
// =================================================================================================
constexpr size_t slabAlign(size_t v) { return (v + 255u) & ~size_t(255u); }

struct PackedW8 {
  const uint8_t* w8 = nullptr;
  const float*   sc = nullptr;
};

struct PackSpec {
  const half* W = nullptr;
  int K = 0;
  int ldW = 0;
  int colOff = 0;
  int N = 0;
  int bn = 0;
  bool isW8 = false;
  bool swiglu2 = false;
  int I = 0;
};

using F16Key = std::tuple<const half*, int, int, int, int, int>;       // (W, K, ldW, colOff, N, bn)
using W8Key  = std::tuple<const half*, int, int, int, int, int, int>;  // (W, K, ldW, colOff, N, bn, swiglu2)

inline bool allocHeldSlab(uint8_t*& p, size_t bytes, bool& fromPool) {
  p = nullptr;
  fromPool = false;
  ++MEM_GEN;
  cudaError_t e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  if (e == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    trimPool();
    e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  }
  if (e == cudaSuccess) { fromPool = true; return true; }
  if (e != cudaErrorMemoryAllocation) CK(e);
  cudaGetLastError();
  e = keptMalloc(&p, bytes);
  if (e == cudaSuccess) return true;
  if (e != cudaErrorMemoryAllocation) CK(e);
  cudaGetLastError();
  p = nullptr;
  return false;
}

struct SlabCache {
  uint8_t* slab = nullptr;
  size_t   slabBytes = 0;
  bool     fromPool = false;
  bool     hooked = false;
  std::map<F16Key, const half*> f16Entries;
  std::map<W8Key,  PackedW8>    w8Entries;
#if LF_DIFF16_TC5
  std::map<const half*, std::string> tc5Names;
#endif

  void evict() {
    if (slab) {
      if (fromPool) {
        CK(cudaFreeAsync(slab, STREAM));
        CK(cudaStreamSynchronize(STREAM));
      } else {
        CK(lfDeviceSynchronize());
        CK(lfFree(slab));
      }
      slab = nullptr;
      ++MEM_GEN;
    }
    slabBytes = 0;
    fromPool = false;
    f16Entries.clear();
    w8Entries.clear();
#if LF_DIFF16_TC5
    tc5Names.clear();
#endif
  }

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] { evict(); });
    hooked = true;
  }
};
inline LF_TLS SlabCache CACHE;

// Kernel-probe + launch wrappers (all verify ptxVersion in [80, 89) via probeSm80Attr before launch).
template <int BM, int BN_T, int ST, int MINB, bool ACT16, bool L2KEEP>
inline bool probeGaF16() {
  constexpr size_t smem = (size_t)ST * (size_t)(BM + BN_T) * BK * 2;
  static LF_TLS int st = 0;
  return probeSm80Attr((linearGatedAdd80K<BM, BN_T, ST, MINB, ACT16, L2KEEP>), smem, "diff16::linearGatedAdd80K", st);
}

template <int BM, int BN_T, int ST, int MINB, bool ACT16, bool L2KEEP>
inline bool launchGaF16(const half* X, const half* Wp, void* actPtr, const half* gate, int ldg,
                        int rows, int K, int period, float alpha) {
  constexpr size_t smem = (size_t)ST * (size_t)(BM + BN_T) * BK * 2;
  if (!probeGaF16<BM, BN_T, ST, MINB, ACT16, L2KEEP>()) return false;
  const unsigned ctas = (unsigned)((768 / BN_T) * ((rows + BM - 1) / BM));
  linearGatedAdd80K<BM, BN_T, ST, MINB, ACT16, L2KEEP><<<ctas, NTHR, smem, STREAM>>>(
      X, Wp, actPtr, gate, ldg, rows, K, period, alpha);
  return true;
}

template <int BM, int BN_T, int ST, int MINB, bool ACT16, bool L2KEEP>
inline bool probeGaW8() {
  constexpr size_t smem = (size_t)ST * (size_t)(BM * BK * 2 + BN_T * BK);
  static LF_TLS int st = 0;
  return probeSm80Attr((linearGatedAddW8_80K<BM, BN_T, ST, MINB, ACT16, L2KEEP>), smem, "diff16::linearGatedAddW8_80K", st);
}

template <int BM, int BN_T, int ST, int MINB, bool ACT16, bool L2KEEP>
inline bool launchGaW8(const half* X, const uint8_t* Wp, const float* wSc, void* actPtr, const half* gate, int ldg,
                       int rows, int K, int period, float alpha) {
  constexpr size_t smem = (size_t)ST * (size_t)(BM * BK * 2 + BN_T * BK);
  if (!probeGaW8<BM, BN_T, ST, MINB, ACT16, L2KEEP>()) return false;
  const unsigned ctas = (unsigned)((768 / BN_T) * ((rows + BM - 1) / BM));
  linearGatedAddW8_80K<BM, BN_T, ST, MINB, ACT16, L2KEEP><<<ctas, NTHR, smem, STREAM>>>(
      X, Wp, wSc, actPtr, gate, ldg, rows, K, period, alpha);
  return true;
}

template <int BM, int BN_T, int ST, int MINB>
inline bool probeQkvF16() {
  constexpr size_t smem = (size_t)ST * (size_t)(BM + BN_T) * BK * 2;
  static LF_TLS int st = 0;
  return probeSm80Attr((linearQkv80K<BM, BN_T, ST, MINB>), smem, "diff16::linearQkv80K", st);
}

template <int BM, int BN_T, int ST, int MINB>
inline bool launchQkvF16(const half* X, const half* Wp, half* out, int rows, int K, int N, int ldOut) {
  constexpr size_t smem = (size_t)ST * (size_t)(BM + BN_T) * BK * 2;
  if (!probeQkvF16<BM, BN_T, ST, MINB>()) return false;
  const unsigned ctas = (unsigned)((N / BN_T) * ((rows + BM - 1) / BM));
  linearQkv80K<BM, BN_T, ST, MINB><<<ctas, NTHR, smem, STREAM>>>(X, Wp, out, rows, K, N, ldOut);
  return true;
}

template <int BM, int BN_T, int ST, int MINB>
inline bool probeQkvW8() {
  constexpr size_t smem = (size_t)ST * (size_t)(BM * BK * 2 + BN_T * BK);
  static LF_TLS int st = 0;
  return probeSm80Attr((linearQkvW8_80K<BM, BN_T, ST, MINB>), smem, "diff16::linearQkvW8_80K", st);
}

template <int BM, int BN_T, int ST, int MINB>
inline bool launchQkvW8(const half* X, const uint8_t* Wp, const float* wSc, half* out, int rows, int K, int N, int ldOut) {
  constexpr size_t smem = (size_t)ST * (size_t)(BM * BK * 2 + BN_T * BK);
  if (!probeQkvW8<BM, BN_T, ST, MINB>()) return false;
  unsigned* const ovf = w8LaunchFlag();
  if (!ovf) return false;
  const unsigned ctas = (unsigned)((N / BN_T) * ((rows + BM - 1) / BM));
  linearQkvW8_80K<BM, BN_T, ST, MINB><<<ctas, NTHR, smem, STREAM>>>(X, Wp, wSc, out, rows, K, N, ldOut, ovf);
  return true;
}

template <int BM, int ST, int MINB>
inline bool probeUpW8() {
  constexpr size_t smem = (size_t)ST * (size_t)(BM * BK * 2 + 128 * BK);
  static LF_TLS int st = 0;
  return probeSm80Attr((upSwigluW8_80K<BM, ST, MINB>), smem, "diff16::upSwigluW8_80K", st);
}

template <int BM, int ST, int MINB>
inline bool launchUpW8(const half* X, const uint8_t* Wp, const float* wSc, half* out, int rows, int C, int I) {
  constexpr size_t smem = (size_t)ST * (size_t)(BM * BK * 2 + 128 * BK);
  if (!probeUpW8<BM, ST, MINB>()) return false;
  unsigned* const ovf = w8LaunchFlag();
  if (!ovf) return false;
  const unsigned ctas = (unsigned)((I >> 6) * ((rows + BM - 1) / BM));
  upSwigluW8_80K<BM, ST, MINB><<<ctas, NTHR, smem, STREAM>>>(X, Wp, wSc, out, rows, C, I, ovf);
  return true;
}

// Pre-warm ptxVersion + SMEM attributes for every kernel variant that will run in this transformer pass.
template <bool ACT16>
inline bool probeGaVariantT(int bm, int bn, bool big, bool l2keep, bool useW8, bool raw) {
  if (!probeAdaLn(raw, ACT16, l2keep)) return false;
  if (useW8) {
#if LF_DIFF16_GA_W8_SM80
    if (!probePackW8(bn, false)) return false;
    if (bn == 64) {
      if (bm == 64) return l2keep ? probeGaW8<64, 64, 4, 2, ACT16, true>()  : probeGaW8<64, 64, 4, 2, ACT16, false>();
      return               l2keep ? probeGaW8<128, 64, 4, 2, ACT16, true>() : probeGaW8<128, 64, 4, 2, ACT16, false>();
    }
    if (big) {
      if (bm == 160) return l2keep ? probeGaW8<160, 128, 4, 2, ACT16, true>() : probeGaW8<160, 128, 4, 2, ACT16, false>();
      return                l2keep ? probeGaW8<128, 128, 4, 2, ACT16, true>() : probeGaW8<128, 128, 4, 2, ACT16, false>();
    }
    return (bm == 160) ? probeGaW8<160, 128, 3, 2, ACT16, false>() : probeGaW8<128, 128, 4, 2, ACT16, false>();
#else
    (void)bm; (void)bn; (void)big; (void)l2keep;
    return false;
#endif
  }
#if LF_DIFF16_GA_SM80
  if (bn == 64) {
    if (bm == 64) return l2keep ? probeGaF16<64, 64, 4, 2, ACT16, true>()  : probeGaF16<64, 64, 4, 2, ACT16, false>();
    return               l2keep ? probeGaF16<128, 64, 4, 2, ACT16, true>() : probeGaF16<128, 64, 4, 2, ACT16, false>();
  }
  if (big) {
    if (bm == 160) return l2keep ? probeGaF16<160, 128, 4, 2, ACT16, true>() : probeGaF16<160, 128, 4, 2, ACT16, false>();
    return                l2keep ? probeGaF16<128, 128, 4, 2, ACT16, true>() : probeGaF16<128, 128, 4, 2, ACT16, false>();
  }
  return (bm == 160) ? probeGaF16<160, 128, 2, 2, ACT16, false>() : probeGaF16<128, 128, 3, 2, ACT16, false>();
#else
  (void)bm; (void)bn; (void)big; (void)l2keep;
  return false;
#endif
}

inline bool probeGaVariant(int rows, int I, bool raw, bool act16, bool anyUp, bool useW8) {
#if LF_DIFF16_TC5
  // anyUp changes the preceding SwiGLU and Ampere's cache policy, not this product.
  if (ccOf() == 100) return !useW8 && rows >= 512 && I == 1536 && tc5Ready();
#endif
  const bool big = has164kSmem();
  const bool l2keep = useGaL2Keep(rows, I, act16, anyUp);
  const auto [bm, bn] = selectGaTile(rows, big, useW8);
  return act16 ? probeGaVariantT<true>(bm, bn, big, l2keep, useW8, raw)
               : probeGaVariantT<false>(bm, bn, big, l2keep, useW8, raw);
}

inline bool probeWideVariant(int rows, int N, bool useW8) {
  const bool big = has164kSmem();
  const auto [bm, bn] = selectWideTile(rows, N, big, useW8);
  if (useW8) {
#if LF_DIFF16_W8A16_SM80 || LF_DIFF16_HYBQK_W8_SM80
    if (!probePackW8(bn, false)) return false;
    if (bn == 64) return probeQkvW8<128, 64, 4, 2>();
    if (big) {
      if (bm == 192) return probeQkvW8<192, 128, 4, 2>();
      if (bm == 160) return probeQkvW8<160, 128, 4, 2>();
      return probeQkvW8<128, 128, 4, 2>();
    }
    if (bm == 192) return probeQkvW8<192, 128, 3, 2>();
    if (bm == 160) return probeQkvW8<160, 128, 3, 2>();
    return probeQkvW8<128, 128, 4, 2>();
#else
    (void)bm; (void)bn;
    return false;
#endif
  }
#if LF_DIFF16_QKV_SM80 || LF_DIFF16_HYBQK_SM80
  if (bn == 64) return probeQkvF16<128, 64, 4, 2>();
  if (big) {
    if (bm == 192) return probeQkvF16<192, 128, 4, 2>();
    if (bm == 160) return probeQkvF16<160, 128, 4, 2>();
    return probeQkvF16<128, 128, 4, 2>();
  }
  if (bm == 192) return probeQkvF16<192, 128, 2, 2>();
  if (bm == 160) return probeQkvF16<160, 128, 2, 2>();
  return probeQkvF16<128, 128, 3, 2>();
#else
  (void)bm; (void)bn;
  return false;
#endif
}

inline bool probeUpW8Variant(int rows, int I) {
#if LF_DIFF16_W8A16_SM80
  if (!probePackW8(128, true)) return false;
  const bool big = has164kSmem();
  const auto [bm, bn] = selectWideTile(rows, 2 * I, big, true);
  (void)bn;
  if (big) {
    if (bm == 192) return probeUpW8<192, 4, 2>();
    if (bm == 160) return probeUpW8<160, 4, 2>();
    return probeUpW8<128, 4, 2>();
  }
  if (bm == 192) return probeUpW8<192, 3, 2>();
  if (bm == 160) return probeUpW8<160, 3, 2>();
  return probeUpW8<128, 4, 2>();
#else
  (void)rows; (void)I;
  return false;
#endif
}

// Prepare ONE contiguous heldPool() slab for all weights requested by the active diffusion pass.
// - Probe the resident maps before allocating any temporary storage for a replacement.
// - Calls CACHE.evict() BEFORE allocating any replacement slab (Rule 4 peak-VRAM bound).
// - Fails at the job level via scratchReportOOM + lfFailJob on OOM or missing pre-capture prep (Rules 3 & 4).
inline bool prepareSlab(const std::vector<PackSpec>& specs) {
#if LF_DIFF16_TC5
  decltype(CACHE.tc5Names) nextNames;
  if (ccOf() == 100) {
    if (!tc5Ready()) return false;
    bool resident = CACHE.slab != nullptr;
    for (const auto& s : specs) {
      if (!s.W || s.isW8 || s.swiglu2 || s.colOff || s.ldW != 768 || s.N != 768 || s.bn != 768 ||
          (s.K != 768 && s.K != 1536)) return false;
      resident = resident && CACHE.f16Entries.count(F16Key(s.W, s.K, s.ldW, s.colOff, s.N, s.bn));
    }
    // PackSpec carries only Wh(name). A segment can contain many tensors, so
    // recover the names once per slab and check linear()'s exact element count.
    if (!resident) {
      for (const auto& s : specs) nextNames.try_emplace(s.W);
      for (const auto& [name, p] : WH) {
        auto it = nextNames.find(p);
        if (it == nextNames.end()) continue;
        if (!it->second.empty()) return false;  // ambiguous owner
        it->second = name;
      }
    }
    const auto& names = resident ? CACHE.tc5Names : nextNames;
    for (const auto& s : specs) {
      auto it = names.find(s.W);
      if (it == names.end() || it->second.empty()) return false;
      auto w = WH.find(it->second);
      if (w == WH.end() || w->second != s.W || !hasW(w->first) || lenW(w->first) != (size_t)s.K * s.N)
        return false;
    }
    if (resident) return true;
  }
#endif
  CACHE.ensureHook();
  if (specs.empty()) return true;

  auto valid = [](const PackSpec& s) { return s.W && s.K > 0 && s.N > 0 && s.ldW >= s.colOff + s.N; };
  auto w8Key = [](const PackSpec& s) { return W8Key(s.W, s.K, s.ldW, s.colOff, s.N, s.bn, s.swiglu2 ? 1 : 0); };
  auto f16Key = [](const PackSpec& s) { return F16Key(s.W, s.K, s.ldW, s.colOff, s.N, s.bn); };
  if (CACHE.slab && std::all_of(specs.begin(), specs.end(), [&](const PackSpec& s) {
        return !valid(s) || (s.isW8 ? CACHE.w8Entries.count(w8Key(s)) : CACHE.f16Entries.count(f16Key(s)));
      })) return true;

  // Build both maps before evicting or allocating. Node addresses survive later inserts.
  // Pack in first-request order so offsets and launch order stay the same.
  decltype(CACHE.w8Entries) nextW8;
  decltype(CACHE.f16Entries) nextF16;
  struct Pending { const PackSpec* spec; PackedW8* w8; const half** f16; };
  std::vector<Pending> uniq;
  uniq.reserve(specs.size());
  size_t totalBytes = 0;
  for (const auto& s : specs) {
    if (!valid(s)) continue;
    if (s.isW8) {
      auto [it, inserted] = nextW8.try_emplace(w8Key(s));
      if (inserted) {
        uniq.push_back({&s, &it->second, nullptr});
        totalBytes += slabAlign((size_t)s.K * (size_t)s.N) + slabAlign((size_t)s.N * sizeof(float));
      }
    } else {
      auto [it, inserted] = nextF16.try_emplace(f16Key(s));
      if (inserted) {
        uniq.push_back({&s, nullptr, &it->second});
        totalBytes += slabAlign((size_t)s.K * (size_t)s.N * sizeof(half));
      }
    }
  }
  if (uniq.empty()) return true;

  if (capturingNow()) {
    lfFailJob("diff16: weight slab not prepared before stream capture");
  }

  // Rule 4: evict any prior slab BEFORE allocating the replacement so old and new slabs never coexist.
  CACHE.evict();
  uint8_t* slab = nullptr;
  bool fromPool = false;
  if (!allocHeldSlab(slab, totalBytes, fromPool)) {
    scratchReportOOM("diff16.slab", totalBytes);
    lfFailJob("diff16: out of device memory");
  }

  size_t off = 0;
  for (const auto& item : uniq) {
    const auto& s = *item.spec;
    if (s.isW8) {
      uint8_t* dstW = slab + off;
      off += slabAlign((size_t)s.K * (size_t)s.N);
      float* dstSc = reinterpret_cast<float*>(slab + off);
      off += slabAlign((size_t)s.N * sizeof(float));
      if (s.swiglu2) {
        packW8SliceK<128, true><<<(unsigned)s.N, 256, 0, STREAM>>>(s.W, dstW, dstSc, s.K, s.ldW, s.colOff, s.N, s.I);
      } else if (s.bn == 64) {
        packW8SliceK<64, false><<<(unsigned)s.N, 256, 0, STREAM>>>(s.W, dstW, dstSc, s.K, s.ldW, s.colOff, s.N, 0);
      } else {
        packW8SliceK<128, false><<<(unsigned)s.N, 256, 0, STREAM>>>(s.W, dstW, dstSc, s.K, s.ldW, s.colOff, s.N, 0);
      }
      *item.w8 = { dstW, dstSc };
    } else {
      half* dstW = reinterpret_cast<half*>(slab + off);
      off += slabAlign((size_t)s.K * (size_t)s.N * sizeof(half));
      const size_t nel = (size_t)s.K * (size_t)s.N;
#if LF_DIFF16_TC5
      if (s.bn == 768 && ccOf() == 100) {
        tc5diff16::pack(s.W, dstW, s.K, STREAM);
      } else
#endif
      if (s.bn == 64) {
        packF16SliceK<64><<<blocks(nel), 256, 0, STREAM>>>(s.W, s.K, s.ldW, s.colOff, s.N, dstW);
      } else {
        packF16SliceK<128><<<blocks(nel), 256, 0, STREAM>>>(s.W, s.K, s.ldW, s.colOff, s.N, dstW);
      }
      *item.f16 = dstW;
    }
  }
  CK(cudaGetLastError());
  pdlMarkPack();
  CACHE.w8Entries.swap(nextW8);
  CACHE.f16Entries.swap(nextF16);
#if LF_DIFF16_TC5
  CACHE.tc5Names.swap(nextNames);
#endif
  CACHE.slab = slab;
  CACHE.slabBytes = totalBytes;
  CACHE.fromPool = fromPool;
  return true;
}

inline const half* lookupF16(const half* W, int K, int ldW, int colOff, int N, int bn) {
  auto it = CACHE.f16Entries.find(F16Key(W, K, ldW, colOff, N, bn));
  return (it != CACHE.f16Entries.end()) ? it->second : nullptr;
}

inline const PackedW8* lookupW8(const half* W, int K, int ldW, int colOff, int N, int bn, bool swiglu2) {
  auto it = CACHE.w8Entries.find(W8Key(W, K, ldW, colOff, N, bn, swiglu2 ? 1 : 0));
  return (it != CACHE.w8Entries.end()) ? &it->second : nullptr;
}

template <bool RAW, bool ACT16>
inline bool runLinearGatedAddAdaLnT(const half* X, const half* W, void* actPtr, const half* gate, int ldg,
                                    const half* scale, const half* shift, int lds, half* out,
                                    int rows, int K, int period, int I, float alpha, bool anyUp, bool useW8) {
  if (rows < 512 || period <= 0 || K <= 0 || (K & 31) != 0 || ((ldg | lds) & 3) != 0) return false;
  if ((rows % period) != 0) return false;
  const int ns = rows / period;
  if (ns <= 0 || ns > 65535 || period > 65535) return false;
  const uintptr_t aBits = reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(out);
  if ((aBits & 15u) != 0u) return false;
  if ((reinterpret_cast<uintptr_t>(actPtr) & (ACT16 ? 7u : 15u)) != 0u) return false;
  if (((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(scale) |
        reinterpret_cast<uintptr_t>(shift)) & 7u) != 0u) return false;

  const bool big = has164kSmem();
  const bool l2keep = useGaL2Keep(rows, I, ACT16, anyUp);
  const auto [bm, bn] = selectGaTile(rows, big, useW8);
  if ((768 / bn) * ((rows + bm - 1) / bm) < gemm16Sms()) return false;
  if (!probeAdaLn(RAW, ACT16, l2keep)) return false;
  if (useW8 && (!w8CanRetry() || !w8OvfDev())) return false;

  bool launched = false;
  if (useW8) {
#if LF_DIFF16_GA_W8_SM80
    const PackedW8* pw = lookupW8(W, K, 768, 0, 768, bn, false);
    if (!pw) return false;
    if (bn == 64) {
      if (bm == 64) {
        launched = l2keep ? launchGaW8<64, 64, 4, 2, ACT16, true>(X, pw->w8, pw->sc, actPtr, gate, ldg, rows, K, period, alpha)
                          : launchGaW8<64, 64, 4, 2, ACT16, false>(X, pw->w8, pw->sc, actPtr, gate, ldg, rows, K, period, alpha);
      } else {
        launched = l2keep ? launchGaW8<128, 64, 4, 2, ACT16, true>(X, pw->w8, pw->sc, actPtr, gate, ldg, rows, K, period, alpha)
                          : launchGaW8<128, 64, 4, 2, ACT16, false>(X, pw->w8, pw->sc, actPtr, gate, ldg, rows, K, period, alpha);
      }
    } else if (big) {
      if (bm == 160) {
        launched = l2keep ? launchGaW8<160, 128, 4, 2, ACT16, true>(X, pw->w8, pw->sc, actPtr, gate, ldg, rows, K, period, alpha)
                          : launchGaW8<160, 128, 4, 2, ACT16, false>(X, pw->w8, pw->sc, actPtr, gate, ldg, rows, K, period, alpha);
      } else {
        launched = l2keep ? launchGaW8<128, 128, 4, 2, ACT16, true>(X, pw->w8, pw->sc, actPtr, gate, ldg, rows, K, period, alpha)
                          : launchGaW8<128, 128, 4, 2, ACT16, false>(X, pw->w8, pw->sc, actPtr, gate, ldg, rows, K, period, alpha);
      }
    } else {
      launched = (bm == 160) ? launchGaW8<160, 128, 3, 2, ACT16, false>(X, pw->w8, pw->sc, actPtr, gate, ldg, rows, K, period, alpha)
                             : launchGaW8<128, 128, 4, 2, ACT16, false>(X, pw->w8, pw->sc, actPtr, gate, ldg, rows, K, period, alpha);
    }
#else
    return false;
#endif
  } else {
#if LF_DIFF16_GA_SM80
    const half* Wp = lookupF16(W, K, 768, 0, 768, bn);
    if (!Wp) return false;
    if (bn == 64) {
      if (bm == 64) {
        launched = l2keep ? launchGaF16<64, 64, 4, 2, ACT16, true>(X, Wp, actPtr, gate, ldg, rows, K, period, alpha)
                          : launchGaF16<64, 64, 4, 2, ACT16, false>(X, Wp, actPtr, gate, ldg, rows, K, period, alpha);
      } else {
        launched = l2keep ? launchGaF16<128, 64, 4, 2, ACT16, true>(X, Wp, actPtr, gate, ldg, rows, K, period, alpha)
                          : launchGaF16<128, 64, 4, 2, ACT16, false>(X, Wp, actPtr, gate, ldg, rows, K, period, alpha);
      }
    } else if (big) {
      if (bm == 160) {
        launched = l2keep ? launchGaF16<160, 128, 4, 2, ACT16, true>(X, Wp, actPtr, gate, ldg, rows, K, period, alpha)
                          : launchGaF16<160, 128, 4, 2, ACT16, false>(X, Wp, actPtr, gate, ldg, rows, K, period, alpha);
      } else {
        launched = l2keep ? launchGaF16<128, 128, 4, 2, ACT16, true>(X, Wp, actPtr, gate, ldg, rows, K, period, alpha)
                          : launchGaF16<128, 128, 4, 2, ACT16, false>(X, Wp, actPtr, gate, ldg, rows, K, period, alpha);
      }
    } else {
      launched = (bm == 160) ? launchGaF16<160, 128, 2, 2, ACT16, false>(X, Wp, actPtr, gate, ldg, rows, K, period, alpha)
                             : launchGaF16<128, 128, 3, 2, ACT16, false>(X, Wp, actPtr, gate, ldg, rows, K, period, alpha);
    }
#else
    return false;
#endif
  }
  if (!launched) return false;
  unsigned* const ovf = useW8 ? w8LaunchFlag() : nullptr;
  if (useW8 && !ovf) return false;
  if (l2keep) adaLnOnly80K<RAW, ACT16, true><<<dim3((unsigned)ns, (unsigned)period), 96u, 0, STREAM>>>(actPtr, scale, shift, lds, out, period, ovf);
  else        adaLnOnly80K<RAW, ACT16, false><<<dim3((unsigned)ns, (unsigned)period), 96u, 0, STREAM>>>(actPtr, scale, shift, lds, out, period, ovf);
  return true;
}

inline bool runLinearGatedAddAdaLn(const half* X, const half* W, void* actPtr, const half* gate, int ldg,
                                   const half* scale, const half* shift, int lds, half* out,
                                   int rows, int K, int period, int I, float alpha, bool raw, bool act16, bool anyUp, bool useW8) {
#if LF_DIFF16_TC5
  if (ccOf() == 100) {
    if (!gaShapeOk(rows, period, 768, I, useW8) || (K != 768 && K != I) || !tc5Offsets ||
        !X || !out || !actPtr || !gate || !scale || !shift || ldg < 768 || lds < 768 || ((ldg | lds) & 3) ||
        (((uintptr_t)X | (uintptr_t)out | (uintptr_t)actPtr) & 15) ||
        (((uintptr_t)gate | (uintptr_t)scale | (uintptr_t)shift) & 7)) return false;
    const half* wp = lookupF16(W, K, 768, 0, 768, 768);
    if (!wp) return false;
    // Match gatedAddAdaLn's Vec, five-sample and approximate token-grid arithmetic.
    const int sms = tri90::smCount();
    const bool five = rows == 5 * period;
    const bool sample = five && period >= 195 && adaTokGrid(act16) && sms >= 114;
    // The aligned BF16 W8 warp wins before TokW8K, even above 448 when
    // LF_ADALN_W8_MAX is raised. Its update and affine stay in FP32.
    // act/out are aligned above, and the stock projection is aligned scratch.
    const bool w8 = LF_ADALN_W8 && ccOf() >= LF_ADALN_W8_CC && act16 && !raw && five &&
                    (period <= 194 || (sample && period <= LF_ADALN_W8_MAX)) &&
                    !(ADALN_E8B > 0.f) && ((ldg | lds) & 7) == 0 &&
                    (((uintptr_t)gate | (uintptr_t)scale | (uintptr_t)shift) & 15) == 0;
    const bool token = sample && !w8 && period > 448 && rows <= 64 * sms;
    const bool a2 = token && act16 && !raw && lfmath::allowApprox() && gaaA2On();
    const bool drop = sample && (token ? act16 : (period >= 384 && period > 2 * sms)) &&
                      lfmath::allowApprox() && !fp8Denoiser() && !fp8Tensor() && !fl90::PV_HACC_HOLD && !fl90::PV_HACC_OFF;
    const int tile = tc5Rows(rows);
    const uint64_t stride = (uint64_t)K * sizeof(half);
    const auto mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, X, {(uint64_t)K, (uint64_t)rows, 1},
                               {stride, stride * rows}, {32, (uint32_t)tile, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    const auto mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wp, {32, 128, (uint64_t)(K / 32 * 6)},
                               {64, 8192}, {32, 128, 6}, CU_TENSOR_MAP_SWIZZLE_64B);
    tc5diff16::launch(mx, mw, tile, {actPtr, gate, scale, shift, out, tc5Offsets, rows, K, period, ldg, lds,
                                     alpha, raw, act16, sample && !raw, a2, drop}, STREAM);
    CK(cudaGetLastError());
    return true;
  }
#endif
  if (raw) {
    if (act16) return runLinearGatedAddAdaLnT<true, true>(X, W, actPtr, gate, ldg, scale, shift, lds, out, rows, K, period, I, alpha, anyUp, useW8);
    return runLinearGatedAddAdaLnT<true, false>(X, W, actPtr, gate, ldg, scale, shift, lds, out, rows, K, period, I, alpha, anyUp, useW8);
  }
  if (act16) return runLinearGatedAddAdaLnT<false, true>(X, W, actPtr, gate, ldg, scale, shift, lds, out, rows, K, period, I, alpha, anyUp, useW8);
  return runLinearGatedAddAdaLnT<false, false>(X, W, actPtr, gate, ldg, scale, shift, lds, out, rows, K, period, I, alpha, anyUp, useW8);
}

inline bool runLinearSlice(const half* X, const half* W, int ldW, int colOff, half* out, int ldOut,
                           int rows, int K, int N, bool useW8) {
  if (rows < 512 || K <= 0 || N <= 0 || (K & 31) != 0 || (N & 127) != 0 || (ldOut & 7) != 0) return false;
  if (colOff < 0 || colOff + N > ldW || (ldW & 7) != 0) return false;
  if ((((uintptr_t)X | (uintptr_t)out) & 15u) != 0u) return false;
  const bool big = has164kSmem();
  const auto [bm, bn] = selectWideTile(rows, N, big, useW8);
  if ((N / bn) * ((rows + bm - 1) / bm) < gemm16Sms()) return false;
  if (useW8) {
#if LF_DIFF16_W8A16_SM80 || LF_DIFF16_HYBQK_W8_SM80
    const PackedW8* pw = lookupW8(W, K, ldW, colOff, N, bn, false);
    if (!pw) return false;
    if (bn == 64) return launchQkvW8<128, 64, 4, 2>(X, pw->w8, pw->sc, out, rows, K, N, ldOut);
    if (big) {
      if      (bm == 192) return launchQkvW8<192, 128, 4, 2>(X, pw->w8, pw->sc, out, rows, K, N, ldOut);
      else if (bm == 160) return launchQkvW8<160, 128, 4, 2>(X, pw->w8, pw->sc, out, rows, K, N, ldOut);
      else                return launchQkvW8<128, 128, 4, 2>(X, pw->w8, pw->sc, out, rows, K, N, ldOut);
    }
    if      (bm == 192) return launchQkvW8<192, 128, 3, 2>(X, pw->w8, pw->sc, out, rows, K, N, ldOut);
    else if (bm == 160) return launchQkvW8<160, 128, 3, 2>(X, pw->w8, pw->sc, out, rows, K, N, ldOut);
    else                return launchQkvW8<128, 128, 4, 2>(X, pw->w8, pw->sc, out, rows, K, N, ldOut);
#else
    return false;
#endif
  }
#if LF_DIFF16_QKV_SM80 || LF_DIFF16_HYBQK_SM80
  const half* Wp = lookupF16(W, K, ldW, colOff, N, bn);
  if (!Wp) return false;
  if (bn == 64) return launchQkvF16<128, 64, 4, 2>(X, Wp, out, rows, K, N, ldOut);
  if (big) {
    if      (bm == 192) return launchQkvF16<192, 128, 4, 2>(X, Wp, out, rows, K, N, ldOut);
    else if (bm == 160) return launchQkvF16<160, 128, 4, 2>(X, Wp, out, rows, K, N, ldOut);
    else                return launchQkvF16<128, 128, 4, 2>(X, Wp, out, rows, K, N, ldOut);
  }
  if      (bm == 192) return launchQkvF16<192, 128, 2, 2>(X, Wp, out, rows, K, N, ldOut);
  else if (bm == 160) return launchQkvF16<160, 128, 2, 2>(X, Wp, out, rows, K, N, ldOut);
  else                return launchQkvF16<128, 128, 3, 2>(X, Wp, out, rows, K, N, ldOut);
#else
  return false;
#endif
}

inline bool runQkv(const half* X, const half* W, half* out, int rows, int K, int N, bool useW8) {
  return runLinearSlice(X, W, N, 0, out, N, rows, K, N, useW8);
}

inline bool runHybridQk(const half* X, const half* W, int ldW, half* out, int ldOut,
                        int rows, int K, int N, bool useW8) {
  return runLinearSlice(X, W, ldW, 0, out, ldOut, rows, K, N, useW8);
}

inline bool runUpSwigluW8(const half* X, const half* W1, half* out, int rows, int C, int I) {
#if LF_DIFF16_W8A16_SM80
  if (rows < 512 || C <= 0 || I <= 0 || (C & 31) != 0 || (I & 63) != 0) return false;
  if ((((uintptr_t)X | (uintptr_t)out) & 15u) != 0u) return false;
  const bool big = has164kSmem();
  const auto [bm, bn] = selectWideTile(rows, 2 * I, big, true);
  (void)bn;
  if ((I >> 6) * ((rows + bm - 1) / bm) < gemm16Sms()) return false;
  const PackedW8* pw = lookupW8(W1, C, 2 * I, 0, 2 * I, 128, true);
  if (!pw) return false;
  if (big) {
    if      (bm == 192) return launchUpW8<192, 4, 2>(X, pw->w8, pw->sc, out, rows, C, I);
    else if (bm == 160) return launchUpW8<160, 4, 2>(X, pw->w8, pw->sc, out, rows, C, I);
    else                return launchUpW8<128, 4, 2>(X, pw->w8, pw->sc, out, rows, C, I);
  }
  if      (bm == 192) return launchUpW8<192, 3, 2>(X, pw->w8, pw->sc, out, rows, C, I);
  else if (bm == 160) return launchUpW8<160, 3, 2>(X, pw->w8, pw->sc, out, rows, C, I);
  else                return launchUpW8<128, 4, 2>(X, pw->w8, pw->sc, out, rows, C, I);
#else
  (void)X; (void)W1; (void)out; (void)rows; (void)C; (void)I;
  return false;
#endif
}

#undef D16_DEV
#endif  // LF_DIFF16_ANY_SM80

}  // namespace diff16
