// mx8touttin12_tu.cu - standalone TU for Blackwell (sm_120a) 0-ULP bit-exact fused MXFP8 wide
// Triangle Outgoing Output + Incoming Input (C in {320, 448}, T2=half, P16 pair).
// Strictly arch-guarded by __CUDA_ARCH_FEAT_SM120_ALL / __CUDA_ARCH_FEAT_SM121_ALL so multi-arch builds
// (sm_75..sm_121a, -DLF_PAIR_FP16=0/1, -O1/-O3) compile with 0 warnings and 0 B spills.
#include "mx8touttin12.h"
#if LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12
#include <cmath>
#include <cstring>
#include <mutex>
#include "pair16.h"

namespace mx8tt12 {
namespace {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8TT12_DEV 1
#else
#define MX8TT12_DEV 0
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;
using F8   = __nv_fp8_e4m3;

#if MX8TT12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ float sigmT(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float2 bf2f(uint32_t w) {
  return __bfloat1622float2(*reinterpret_cast<const B162*>(&w));
}

__device__ __forceinline__ uint32_t packP162(float a, float b) {
  const P162 v = f2p(a, b);
  uint32_t r;
  memcpy(&r, &v, 4);
  return r;
}

__device__ __forceinline__ float2 unpackP162(uint32_t w) {
  return p2f(*reinterpret_cast<const P162*>(&w));
}

__device__ __forceinline__ bool packedP162NonFinite(uint32_t w) {
#if LF_PAIR_FP16
  return ((w & 0x7C00u) == 0x7C00u) || ((w & 0x7C000000u) == 0x7C000000u);
#else
  return ((w & 0x7F80u) == 0x7F80u) || ((w & 0x7F800000u) == 0x7F800000u);
#endif
}

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}

__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__device__ __forceinline__ int sw64_bf16(int c, int p8) { return c * 64 + ((p8 ^ (c & 7)) << 3); }

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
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

__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}

__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}

__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L_mb_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_mb_%=;\n bra L_mb_%=;\n D_mb_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}

__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}

__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}

__device__ __forceinline__ void stCsU4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void storeAbTurn8(F8* dst, size_t cs, int chBase, size_t q,
                                             uint32_t v00, uint32_t v01, uint32_t v10, uint32_t v11,
                                             int g, int tig) {
  const uint32_t p0 = v00 | (v01 << 8), p1 = v10 | (v11 << 8);
  const bool hiHalf = (g >= 4);
  const uint32_t peer = __shfl_xor_sync(~0u, hiHalf ? p0 : p1, 16);
  const uint32_t lo4 = hiHalf ? peer : p0, hi4 = hiHalf ? p1 : peer;
  const uint32_t pack = (lo4 & 0xFFu) | ((hi4 & 0xFFu) << 8) | ((lo4 & 0xFF00u) << 8) | ((hi4 & 0xFF00u) << 16);
  const int base = (hiHalf ? 16 : 0) | tig;
  const uint32_t r0 = __shfl_sync(~0u, pack, base + 0), r1 = __shfl_sync(~0u, pack, base + 4);
  const uint32_t r2 = __shfl_sync(~0u, pack, base + 8), r3 = __shfl_sync(~0u, pack, base + 12);
  if ((g & 3) == 0 && q < cs) {
    const uint32_t t01_lo = __byte_perm(r0, r1, 0x5140u), t23_lo = __byte_perm(r2, r3, 0x5140u);
    const uint32_t t01_hi = __byte_perm(r0, r1, 0x7362u), t23_hi = __byte_perm(r2, r3, 0x7362u);
    const int ch = (hiHalf ? 4 : 0) + tig;
    stCsU4(dst + (size_t)(chBase + ch) * cs + q,
           make_uint4(__byte_perm(t01_lo, t23_lo, 0x5410u), __byte_perm(t01_lo, t23_lo, 0x7632u),
                      __byte_perm(t01_hi, t23_hi, 0x5410u), __byte_perm(t01_hi, t23_hi, 0x7632u)));
  }
}
#endif

// 0-ULP bit-exact fused Outgoing-triOut + Incoming-triIn kernel:
//   - C=320: NW=16 (8x2 Phase 1 -> 4x4 Phase 2), BM=128, BN2=128, ST1=3, ST2=3 (66,144 B SMEM)
//   - C=448: NW=8  (8x1 Phase 1 -> 4x2 Phase 2), BM=128, BN2=128, ST1=3, ST2=3 (82,528 B SMEM, WN=64)
// Exact mx8to12 + mx8ti12 arithmetic & 16->8->4->2->1 butterfly reduction order (0/0/0/0 bit diffs).
template <int C, int NW, int WM_W, int WN_W>
__global__ void __launch_bounds__(NW * 32, 1)
mx8ToutTinK(const __grid_constant__ CUtensorMap tmWout,
            const __grid_constant__ CUtensorMap tmWin,
            const uint4* __restrict__ sfWout,
            const B16* __restrict__ prodT,
            const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
            P16* __restrict__ pair,
            const float* __restrict__ mask,
            const float* __restrict__ lnScaleIn, const float* __restrict__ lnOffsetIn,
            const uint16_t* __restrict__ sfWin,
            F8* __restrict__ a8, F8* __restrict__ b8, half* __restrict__ t2,
            int L, int Lp, size_t cs, int Kout, int liveAbIn, unsigned* __restrict__ ovf) {
#if MX8TT12_DEV
  static_assert(C == 320 || C == 448, "supported Mol-1 widths");
  constexpr int NTH = NW * 32, BM = 128, BN2 = 128, ST1 = 3, ST2 = 3;
  constexpr int K32_TOT = C / 32, NK64 = C / 64, NC_TILES = C / 64;
  constexpr int NAB_T = (4 * C) / BN2, NT2_T = (C + BN2 - 1) / BN2;
  constexpr bool SPLIT_CG = (NW == 16);
  constexpr bool PACK448 = (C == 448);
  constexpr uint32_t W1_STG = 64u * 64u;
  constexpr uint32_t B2_STG = (uint32_t)BN2 * 64u;
  constexpr uint32_t X_BYTES = (uint32_t)(NK64 * BM * 64);
  constexpr uint32_t OFF_X = ST2 * B2_STG;
  constexpr uint32_t PS_BYTES = (uint32_t)C * 64u * 2u;
  constexpr uint32_t OFF_BAR = (OFF_X + X_BYTES > PS_BYTES) ? (OFF_X + X_BYTES) : PS_BYTES;
  static_assert((W1_STG & 511u) == 0 && (B2_STG & 511u) == 0 && (X_BYTES & 511u) == 0, "SWIZZLE_64B 512B align");
  static_assert(2u * B2_STG >= (uint32_t)(BM * 32 * 4), "one-shot exact butterfly sRed fits in stages 0..1");
  static_assert(B2_STG >= (uint32_t)(NK64 * BM * 2), "sSfX fits in stage ST2-1");
  static_assert((size_t)512u + OFF_BAR + 12u * 8u <= 101376u, "sm_120 opt-in SMEM budget");

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sm = smraw + pad;
  B16* Ps = reinterpret_cast<B16*>(sm);
  uint8_t* sX = sm + OFF_X;
  const uint32_t sXbase = sbase + OFF_X;
  uint8_t* sSfX8 = sm + (ST2 - 1) * B2_STG;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sSfX8);
  const uint32_t bars1 = sbase + OFF_BAR;
  const uint32_t bars2 = bars1 + 6u * 8u;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rg = SPLIT_CG ? (warp >> 1) : warp;
  const int cg = SPLIT_CG ? (warp & 1) : 0;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const size_t pp = (size_t)Lp * (size_t)Lp;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST1; ++s) {
      mb_init(bars1 + 8u * s, 1);
      mb_init(bars1 + 8u * (ST1 + s), NW);
    }
#pragma unroll
    for (int s = 0; s < ST2; ++s) {
      mb_init(bars2 + 8u * s, 1);
      mb_init(bars2 + 8u * (ST2 + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }

  auto packIJ = [&](size_t q) -> uint32_t {
    if (q >= pp) return 0xFFFFFFFFu;
    const unsigned u = (unsigned)q, iq = u / (unsigned)Lp, jq = u - iq * (unsigned)Lp;
    if (jq < (unsigned)L && iq < (unsigned)L) return (iq << 16) | jq;
    return 0xFFFFFFFFu;
  };

  // ==================== PHASE 1A: prodT -> Ps -> centerNorm -> reg MXFP8 xa ====================
  uint32_t xa[K32_TOT][4];
  uint32_t sfa[(NK64 + 1) / 2];
#pragma unroll
  for (int i = 0; i < (NK64 + 1) / 2; ++i) sfa[i] = 0u;

  const int kLim = Kout, kbLim = Kout >> 6, k32Lim = Kout >> 5;
  const int pLoad = tid & 7, cLoad0 = tid >> 3, cStep = NTH >> 3;
  const int cLdSub = (lane >> 3) * 8 + (lane & 7);

#pragma unroll 1
  for (int rnd = 0; rnd < 2; ++rnd) {
    const size_t rChunk0 = row0 + (size_t)rnd * 64u;
    const size_t rowL = rChunk0 + (size_t)pLoad * 8u;
    const bool validL = (rowL < pp);
    const size_t srcOff = validL ? rowL : 0;
    for (int c = cLoad0; c < kLim; c += cStep)
      cp16(Ps + sw64_bf16(c, pLoad), prodT + (size_t)c * cs + srcOff, validL);
    cpCommit();
    cpWait<0>();
    __syncthreads();

    if ((rg >> 2) == rnd) {
      const size_t qA = row0 + (size_t)rg * 16u + (size_t)g;
      const bool liveA = (packIJ(qA) != 0xFFFFFFFFu);
      const bool liveB = (packIJ(qA + 8u) != 0xFFFFFFFFu);
      const int wLoc = rg & 3;
      const int pA = wLoc * 2, pB = pA + 1;
      float sumA = 0.f, sumB = 0.f;
      bool badRaw = false;
      for (int k32 = 0; k32 < k32Lim; ++k32) {
        uint32_t ra4[4], rb4[4];
        ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
        ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
          sumA += fa.x + fa.y;
          sumB += fb.x + fb.y;
          badRaw |= (liveA && !(isfinite(fa.x) && isfinite(fa.y))) ||
                    (liveB && !(isfinite(fb.x) && isfinite(fb.y)));
        }
      }
      sumA += __shfl_xor_sync(~0u, sumA, 1);
      sumA += __shfl_xor_sync(~0u, sumA, 2);
      sumB += __shfl_xor_sync(~0u, sumB, 1);
      sumB += __shfl_xor_sync(~0u, sumB, 2);
      const float meanA = sumA * (1.f / (float)C), meanB = sumB * (1.f / (float)C);

      float varA = 0.f, varB = 0.f;
      for (int k32 = 0; k32 < k32Lim; ++k32) {
        uint32_t ra4[4], rb4[4];
        ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
        ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
          const float da0 = fa.x - meanA, da1 = fa.y - meanA;
          const float db0 = fb.x - meanB, db1 = fb.y - meanB;
          varA = fmaf(da0, da0, fmaf(da1, da1, varA));
          varB = fmaf(db0, db0, fmaf(db1, db1, varB));
        }
      }
      if (kLim < C) {
        const float deadPerLane = (float)((C - kLim) >> 2);
        varA = fmaf(deadPerLane, meanA * meanA, varA);
        varB = fmaf(deadPerLane, meanB * meanB, varB);
      }
      varA += __shfl_xor_sync(~0u, varA, 1);
      varA += __shfl_xor_sync(~0u, varA, 2);
      varB += __shfl_xor_sync(~0u, varB, 1);
      varB += __shfl_xor_sync(~0u, varB, 2);
      badRaw |= (liveA && !isfinite(varA)) || (liveB && !isfinite(varB));
      const float invA = rsqrtf(varA * (1.f / (float)C) + 1e-5f);
      const float invB = rsqrtf(varB * (1.f / (float)C) + 1e-5f);

      bool badQuant = badRaw;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        if (kb >= kbLim) break;
        uint32_t sfWord = 0u;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const int k32 = kb * 2 + kk;
          uint32_t ra4[4], rb4[4];
          ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
          ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
          float yA[8], yB[8];
          bool nfA = false, nfB = false;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int ch = k32 * 32 + j * 8 + 2 * t;
            const float2 sc2 = __ldg(reinterpret_cast<const float2*>(cnScale + ch));
            const float2 of2 = __ldg(reinterpret_cast<const float2*>(cnOffset + ch));
            const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
            const float a0 = fmaf((fa.x - meanA) * invA, sc2.x, of2.x);
            const float a1 = fmaf((fa.y - meanA) * invA, sc2.y, of2.y);
            const float b0 = fmaf((fb.x - meanB) * invB, sc2.x, of2.x);
            const float b1 = fmaf((fb.y - meanB) * invB, sc2.y, of2.y);
            yA[2 * j] = a0; yA[2 * j + 1] = a1;
            yB[2 * j] = b0; yB[2 * j + 1] = b1;
            nfA |= !(isfinite(a0) && isfinite(a1));
            nfB |= !(isfinite(b0) && isfinite(b1));
          }
          badQuant |= (liveA && nfA) || (liveB && nfB);
          float mA = 0.f, mB = 0.f;
          if (liveA) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mA = fmaxf(mA, fabsf(yA[i]));
          }
          if (liveB) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mB = fmaxf(mB, fabsf(yB[i]));
          }
          mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 1));
          mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 2));
          mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 1));
          mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 2));
          const uint32_t cA = liveA ? ue8m0Of(mA) : 127u;
          const uint32_t cB = liveB ? ue8m0Of(mB) : 127u;
          const float iA = ue8m0Inv(cA), iB = ue8m0Inv(cB);
          xa[k32][0] = liveA ? e4x4(yA[0] * iA, yA[1] * iA, yA[2] * iA, yA[3] * iA) : 0u;
          xa[k32][1] = liveB ? e4x4(yB[0] * iB, yB[1] * iB, yB[2] * iB, yB[3] * iB) : 0u;
          xa[k32][2] = liveA ? e4x4(yA[4] * iA, yA[5] * iA, yA[6] * iA, yA[7] * iA) : 0u;
          xa[k32][3] = liveB ? e4x4(yB[4] * iB, yB[5] * iB, yB[6] * iB, yB[7] * iB) : 0u;
          const uint32_t sCode = (lane & 1) ? cB : cA;
          sfWord |= (sCode << (8 * kk));
        }
        if ((kb & 1) == 0) sfa[kb >> 1] = sfWord;
        else               sfa[kb >> 1] |= (sfWord << 16);
      }
      if (__any_sync(~0u, badQuant) && lane == 0 && cg == 0 && ovf) atomicExch(ovf, 1u);
    }
    if (rnd == 1) fence_async_smem();
    __syncthreads();
  }

  // ==================== PHASE 1B: Wout TMA GEMM -> pair' write + keep oA/oB in regs ====================
  // C=320 (SPLIT_CG) packs (iq, jq, live) into 2 uint32 regs for 0 B spills at 128 regs/thread.
  // C=448 (PACK448) decodes (pe32, t2r32) once and stashes 5 early tiles (oA[0..2], oB[0..1])
  // bank-conflict-free (sO[k * NTH + tid]) into sX[2..6] for 0 B spills at 255 regs/thread.
  const size_t qA1 = row0 + (size_t)rg * 16u + (size_t)g;
  struct RowLoc {
    uint32_t ijA = 0xFFFFFFFFu, ijB = 0xFFFFFFFFu;
    uint32_t peA = 0u, t2A = 0u, peB = 0u, t2B = 0u;
    bool liveA = false, liveB = false;
  } rl{};
  if constexpr (SPLIT_CG) {
    rl.ijA = packIJ(qA1);
    rl.ijB = packIJ(qA1 + 8u);
  } else {
    auto decodeQ32 = [&](size_t q, uint32_t& pe, uint32_t& t2r) -> bool {
      if (q >= pp) { pe = 0u; t2r = 0u; return false; }
      const unsigned u = (unsigned)q, iq = u / (unsigned)Lp, jq = u - iq * (unsigned)Lp;
      t2r = jq * (unsigned)Lp + iq;
      if (jq < (unsigned)L && iq < (unsigned)L) {
        pe = jq * (unsigned)L + iq;
        return true;
      }
      pe = 0u;
      return false;
    };
    rl.liveA = decodeQ32(qA1, rl.peA, rl.t2A);
    rl.liveB = decodeQ32(qA1 + 8u, rl.peB, rl.t2B);
  }

  const int totalTiles1 = NC_TILES * kbLim;
  auto issueWout = [&](int tIdx, int s) {
    const int nb = tIdx / kbLim, kb = tIdx - nb * kbLim;
    const uint32_t d = sbase + (uint32_t)(s * W1_STG);
    const uint32_t fb = bars1 + (uint32_t)(8 * s);
    mb_expect(fb, W1_STG);
    tma2(d, &tmWout, fb, kb * 64, nb * 64);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST1; ++s) if (s < totalTiles1) issueWout(s, s);
  }
  auto offB1 = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  constexpr int OW = SPLIT_CG ? 4 : 8;
  // For C=448 (NW=8), stash oA[0..2] -> sX[6,4,2] and oB[0..1] -> sX[5,3] (40 regs/thread saved,
  // zero bank conflicts via sO[k * NTH + tid]; all read in nb=0..2 with a2[8] copied before
  // __syncthreads() and before quantHalf(nb=2..6) writes sX[2..6]) -> 0 B stack / 0 B spills.
  constexpr int OA_REG = PACK448 ? (NC_TILES - 3) : NC_TILES;
  constexpr int OB_REG = PACK448 ? (NC_TILES - 2) : NC_TILES;
  uint32_t oA[OA_REG][OW], oB[OB_REG][OW];
  int tileIdx = 0;
  bool badOut = false;
#pragma unroll
  for (int nb = 0; nb < NC_TILES; ++nb) {
    float acc[OW][4];
#pragma unroll
    for (int nt = 0; nt < OW; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      if (kb >= kbLim) break;
      if (tid == 0 && tileIdx >= 1 && tileIdx - 1 + ST1 < totalTiles1) {
        const int ps = (tileIdx - 1) % ST1;
        mb_wait(bars1 + 8u * (uint32_t)(ST1 + ps), (uint32_t)(((tileIdx - 1) / ST1) & 1));
        issueWout(tileIdx - 1 + ST1, ps);
      }
      __syncwarp();
      const int s = tileIdx % ST1;
      mb_wait(bars1 + 8u * (uint32_t)s, (uint32_t)((tileIdx / ST1) & 1));
      const uint32_t wT = sbase + (uint32_t)(s * W1_STG);
      const uint4 sw = __ldg(sfWout + (nb * NK64 + kb) * 8 + g);
      const uint32_t sA = (kb & 1) ? (sfa[kb >> 1] >> 16) : sfa[kb >> 1];
      const uint32_t* a0 = xa[kb * 2 + 0];
      const uint32_t* a1 = xa[kb * 2 + 1];
      if constexpr (SPLIT_CG) {
        const uint32_t sb[4] = {
          cg ? sw.z : sw.x, cg ? (sw.z >> 16) : (sw.x >> 16),
          cg ? sw.w : sw.y, cg ? (sw.w >> 16) : (sw.y >> 16)
        };
        const int pOff = cg * 2;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          uint32_t b0[4], b1[4];
          ldsm4(b0, wT + offB1((pOff + p) * 16, 0));
          ldsm4(b1, wT + offB1((pOff + p) * 16, 1));
          mx8<0>(acc[2 * p],     a0, b0[0], b0[1], sA, sb[2 * p]);
          mx8<0>(acc[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
          mx8<1>(acc[2 * p],     a1, b1[0], b1[1], sA, sb[2 * p]);
          mx8<1>(acc[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
        }
      } else {
        const uint32_t sb[8] = {
          sw.x, sw.x >> 16, sw.y, sw.y >> 16,
          sw.z, sw.z >> 16, sw.w, sw.w >> 16
        };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          uint32_t b0[4], b1[4];
          ldsm4(b0, wT + offB1(p * 16, 0));
          ldsm4(b1, wT + offB1(p * 16, 1));
          mx8<0>(acc[2 * p],     a0, b0[0], b0[1], sA, sb[2 * p]);
          mx8<0>(acc[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
          mx8<1>(acc[2 * p],     a1, b1[0], b1[1], sA, sb[2 * p]);
          mx8<1>(acc[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars1 + 8u * (uint32_t)(ST1 + s));
      ++tileIdx;
    }

    const int cOff = nb * 64 + (SPLIT_CG ? cg * 32 : 0) + t * 8;
    auto epil4 = [&](P16* dst, const half* gSrc, uint32_t* oDst, int oStride, int qOff, int sub, bool live) {
      if (live) {
        const uint4 gw = *reinterpret_cast<const uint4*>(gSrc);
        const uint4 pw = *reinterpret_cast<const uint4*>(dst);
        const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
        const uint32_t gs[4] = {gw.x, gw.y, gw.z, gw.w};
        uint32_t out4[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[k]));
          const float2 v  = unpackP162(ps[k]);
          const uint32_t u = packP162(v.x + acc[qOff + k][sub] * sigmT(g2.x),
                                      v.y + acc[qOff + k][sub + 1] * sigmT(g2.y));
          out4[k] = u;
          oDst[k * oStride] = u;
          badOut |= packedP162NonFinite(u);
        }
        stCsU4(dst, make_uint4(out4[0], out4[1], out4[2], out4[3]));
      } else {
        oDst[0 * oStride] = 0u;
        oDst[1 * oStride] = 0u;
        oDst[2 * oStride] = 0u;
        oDst[3 * oStride] = 0u;
      }
    };
    if constexpr (SPLIT_CG) {
      auto epil320 = [&](uint32_t ij, uint32_t* oDst, int sub) {
        if (ij != 0xFFFFFFFFu) {
          const size_t iq = (size_t)(ij >> 16), jq = (size_t)(ij & 0xFFFFu);
          P16* const pBase = pair + (jq * (size_t)L + iq) * (size_t)C + cOff;
          const half* const gBase = t2 + (jq * (size_t)Lp + iq) * (size_t)C + cOff;
          epil4(pBase, gBase, oDst, 1, 0, sub, true);
        } else {
          oDst[0] = oDst[1] = oDst[2] = oDst[3] = 0u;
        }
      };
      epil320(rl.ijA, oA[nb], 0);
      epil320(rl.ijB, oB[nb], 2);
    } else {
      P16* const pA = pair + (size_t)rl.peA * (size_t)C + cOff;
      P16* const pB = pair + (size_t)rl.peB * (size_t)C + cOff;
      const half* const gA = t2 + (size_t)rl.t2A * (size_t)C + cOff;
      const half* const gB = t2 + (size_t)rl.t2B * (size_t)C + cOff;
      if (nb < 3) {
        const int tA = (NC_TILES - 1) - nb * 2;  // nb=0 -> sX[6], nb=1 -> sX[4], nb=2 -> sX[2]
        uint32_t* const sA_ = reinterpret_cast<uint32_t*>(sX + (size_t)tA * (BM * 64)) + tid;
        epil4(pA,      gA,      sA_,           NTH, 0, 0, rl.liveA);
        epil4(pA + 32, gA + 32, sA_ + 4 * NTH, NTH, 4, 0, rl.liveA);
      } else {
        epil4(pA,      gA,      oA[nb - 3],     1, 0, 0, rl.liveA);
        epil4(pA + 32, gA + 32, oA[nb - 3] + 4, 1, 4, 0, rl.liveA);
      }
      if (nb < 2) {
        const int tB = (NC_TILES - 2) - nb * 2;  // nb=0 -> sX[5], nb=1 -> sX[3]
        uint32_t* const sB_ = reinterpret_cast<uint32_t*>(sX + (size_t)tB * (BM * 64)) + tid;
        epil4(pB,      gB,      sB_,           NTH, 0, 2, rl.liveB);
        epil4(pB + 32, gB + 32, sB_ + 4 * NTH, NTH, 4, 2, rl.liveB);
      } else {
        epil4(pB,      gB,      oB[nb - 2],     1, 0, 2, rl.liveB);
        epil4(pB + 32, gB + 32, oB[nb - 2] + 4, 1, 4, 2, rl.liveB);
      }
    }
  }
  if (__any_sync(~0u, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

  // ==================== BRIDGE: Zero-spill exact mx8triin12 16->8->4->2->1 butterfly LN + UE8M0 ====================
  {
    const bool liveA = SPLIT_CG ? (rl.ijA != 0xFFFFFFFFu) : rl.liveA;
    const bool liveB = SPLIT_CG ? (rl.ijB != 0xFFFFFFFFu) : rl.liveB;
    const int rA = rg * 16 + g, rB = rA + 8;
    float meanA, meanB, totVarA, totVarB;

    if constexpr (SPLIT_CG) {
      float* const sRed = reinterpret_cast<float*>(sm);
      auto exactReduce16W = [&](auto valA, auto valB, float& outA, float& outB) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          sRed[rA * 32 + cg * 16 + t * 4 + k] = valA(k);
          sRed[rB * 32 + cg * 16 + t * 4 + k] = valB(k);
        }
        __syncthreads();
        float pA[4], pB[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          pA[k] = sRed[rA * 32 + t * 4 + k] + sRed[rA * 32 + 16 + t * 4 + k];
          pB[k] = sRed[rB * 32 + t * 4 + k] + sRed[rB * 32 + 16 + t * 4 + k];
          pA[k] += __shfl_xor_sync(~0u, pA[k], 2);
          pA[k] += __shfl_xor_sync(~0u, pA[k], 1);
          pB[k] += __shfl_xor_sync(~0u, pB[k], 2);
          pB[k] += __shfl_xor_sync(~0u, pB[k], 1);
        }
        outA = (pA[0] + pA[2]) + (pA[1] + pA[3]);
        outB = (pB[0] + pB[2]) + (pB[1] + pB[3]);
      };
      float totSumA = 0.f, totSumB = 0.f;
      exactReduce16W(
        [&](int k) { float s = 0.f; for (int nb = 0; nb < NC_TILES; ++nb) { float2 f = unpackP162(oA[nb][k]); s += f.x + f.y; } return s; },
        [&](int k) { float s = 0.f; for (int nb = 0; nb < NC_TILES; ++nb) { float2 f = unpackP162(oB[nb][k]); s += f.x + f.y; } return s; },
        totSumA, totSumB);
      meanA = totSumA * (1.f / (float)C);
      meanB = totSumB * (1.f / (float)C);
      __syncthreads();
      exactReduce16W(
        [&](int k) { float v = 0.f; for (int nb = 0; nb < NC_TILES; ++nb) { float2 f = unpackP162(oA[nb][k]); float d0 = f.x - meanA, d1 = f.y - meanA; v = fmaf(d0, d0, v); v = fmaf(d1, d1, v); } return v; },
        [&](int k) { float v = 0.f; for (int nb = 0; nb < NC_TILES; ++nb) { float2 f = unpackP162(oB[nb][k]); float d0 = f.x - meanB, d1 = f.y - meanB; v = fmaf(d0, d0, v); v = fmaf(d1, d1, v); } return v; },
        totVarA, totVarB);
    } else {
      auto rdA = [&](int nb, int k) -> uint32_t {
        if (nb < 3) return reinterpret_cast<const uint32_t*>(sX + (size_t)((NC_TILES - 1) - nb * 2) * (BM * 64))[k * NTH + tid];
        return oA[nb - 3][k];
      };
      auto rdB = [&](int nb, int k) -> uint32_t {
        if (nb < 2) return reinterpret_cast<const uint32_t*>(sX + (size_t)((NC_TILES - 2) - nb * 2) * (BM * 64))[k * NTH + tid];
        return oB[nb - 2][k];
      };
      auto exactReduce8W = [&](auto valOf) -> float {
        float p[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          p[k] = valOf(k) + valOf(k + 4);
          p[k] += __shfl_xor_sync(~0u, p[k], 2);
          p[k] += __shfl_xor_sync(~0u, p[k], 1);
        }
        return (p[0] + p[2]) + (p[1] + p[3]);
      };
      meanA = exactReduce8W([&](int k) { float s = 0.f;
#pragma unroll
        for (int nb = 0; nb < NC_TILES; ++nb) { float2 f = unpackP162(rdA(nb, k)); s += f.x + f.y; } return s; }) * (1.f / (float)C);
      meanB = exactReduce8W([&](int k) { float s = 0.f;
#pragma unroll
        for (int nb = 0; nb < NC_TILES; ++nb) { float2 f = unpackP162(rdB(nb, k)); s += f.x + f.y; } return s; }) * (1.f / (float)C);
      totVarA = exactReduce8W([&](int k) { float v = 0.f;
#pragma unroll
        for (int nb = 0; nb < NC_TILES; ++nb) { float2 f = unpackP162(rdA(nb, k)); float d0 = f.x - meanA, d1 = f.y - meanA; v = fmaf(d0, d0, v); v = fmaf(d1, d1, v); } return v; });
      totVarB = exactReduce8W([&](int k) { float v = 0.f;
#pragma unroll
        for (int nb = 0; nb < NC_TILES; ++nb) { float2 f = unpackP162(rdB(nb, k)); float d0 = f.x - meanB, d1 = f.y - meanB; v = fmaf(d0, d0, v); v = fmaf(d1, d1, v); } return v; });
    }

    const float invA = (totVarA == 0.f && isfinite(meanA)) ? 0.f : rsqrtf(totVarA * (1.f / (float)C) + 1e-5f);
    const float invB = (totVarB == 0.f && isfinite(meanB)) ? 0.f : rsqrtf(totVarB * (1.f / (float)C) + 1e-5f);
    const int swRowA = (rA >> 1) & 3, swRowB = (rB >> 1) & 3;
    bool badProl = false;

    auto quantHalf = [&](int nb, int kk, const uint32_t* oSrcA, int stA, const uint32_t* oSrcB, int stB) {
      float yA[8], yB[8];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int ch = nb * 64 + kk * 32 + t * 8 + k * 2;
        const float2 sc2 = __ldg(reinterpret_cast<const float2*>(lnScaleIn + ch));
        const float2 of2 = __ldg(reinterpret_cast<const float2*>(lnOffsetIn + ch));
        const float2 fa = unpackP162(oSrcA[k * stA]), fb = unpackP162(oSrcB[k * stB]);
        const float a0 = fmaf((fa.x - meanA) * invA, sc2.x, of2.x);
        const float a1 = fmaf((fa.y - meanA) * invA, sc2.y, of2.y);
        const float b0 = fmaf((fb.x - meanB) * invB, sc2.x, of2.x);
        const float b1 = fmaf((fb.y - meanB) * invB, sc2.y, of2.y);
        yA[2 * k] = a0; yA[2 * k + 1] = a1;
        yB[2 * k] = b0; yB[2 * k + 1] = b1;
        // KITE law: elementwise !isfinite strictly BEFORE fmaxf reduction
        badProl |= (liveA && !(isfinite(totVarA) && isfinite(a0) && isfinite(a1))) ||
                   (liveB && !(isfinite(totVarB) && isfinite(b0) && isfinite(b1)));
      }
      float mA = 0.f, mB = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { mA = fmaxf(mA, fabsf(yA[i])); mB = fmaxf(mB, fabsf(yB[i])); }
      mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 1));
      mA = fmaxf(mA, __shfl_xor_sync(~0u, mA, 2));
      mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 1));
      mB = fmaxf(mB, __shfl_xor_sync(~0u, mB, 2));
      const uint32_t cA = ue8m0Of(mA), cB = ue8m0Of(mB);
      const float iA = ue8m0Inv(cA), iB = ue8m0Inv(cB);
      const uint32_t qA0 = e4x4(yA[0] * iA, yA[1] * iA, yA[2] * iA, yA[3] * iA);
      const uint32_t qA1 = e4x4(yA[4] * iA, yA[5] * iA, yA[6] * iA, yA[7] * iA);
      const uint32_t qB0 = e4x4(yB[0] * iB, yB[1] * iB, yB[2] * iB, yB[3] * iB);
      const uint32_t qB1 = e4x4(yB[4] * iB, yB[5] * iB, yB[6] * iB, yB[7] * iB);
      const int ch16 = kk * 2 + (t >> 1), in16 = (t & 1) * 8;
      *reinterpret_cast<uint2*>(sX + nb * (BM * 64) + rA * 64 + ((ch16 ^ swRowA) << 4) + in16) = make_uint2(qA0, qA1);
      *reinterpret_cast<uint2*>(sX + nb * (BM * 64) + rB * 64 + ((ch16 ^ swRowB) << 4) + in16) = make_uint2(qB0, qB1);
      if (t == 0) {
        sSfX8[(nb * BM + rA) * 2 + kk] = (uint8_t)cA;
        sSfX8[(nb * BM + rB) * 2 + kk] = (uint8_t)cB;
      }
    };

#pragma unroll
    for (int nb = 0; nb < NC_TILES; ++nb) {
      if constexpr (SPLIT_CG) {
        quantHalf(nb, cg, oA[nb], 1, oB[nb], 1);
      } else {
        if (nb < 2) {
          const uint32_t* sA_ = reinterpret_cast<const uint32_t*>(sX + (size_t)((NC_TILES - 1) - nb * 2) * (BM * 64)) + tid;
          const uint32_t* sB_ = reinterpret_cast<const uint32_t*>(sX + (size_t)((NC_TILES - 2) - nb * 2) * (BM * 64)) + tid;
          quantHalf(nb, 0, sA_,           NTH, sB_,           NTH);
          quantHalf(nb, 1, sA_ + 4 * NTH, NTH, sB_ + 4 * NTH, NTH);
        } else if (nb == 2) {
          const uint32_t* sA_ = reinterpret_cast<const uint32_t*>(sX + (size_t)2 * (BM * 64)) + tid;
          uint32_t a2[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) a2[k] = sA_[k * NTH];
          __syncthreads();  // All warps finished reading sX[2..6] before quantHalf(nb=2..6) writes sX[2..6]
          quantHalf(2, 0, a2,     1, oB[0],     1);
          quantHalf(2, 1, a2 + 4, 1, oB[0] + 4, 1);
        } else {
          quantHalf(nb, 0, oA[nb - 3],     1, oB[nb - 2],     1);
          quantHalf(nb, 1, oA[nb - 3] + 4, 1, oB[nb - 2] + 4, 1);
        }
      }
    }
    if (__any_sync(~0u, badProl) && lane == 0 && ovf) atomicExch(ovf, 1u);
  }
  if constexpr (SPLIT_CG) {
    fence_async_smem();  // Order generic-proxy sRed accesses in sm[0..16KB) before issueWin(0/1) TMA writes
  }
  __syncthreads();

  // ==================== PHASE 2: Incoming mx8triin12 (exact stock tile/pack layout, in-place t2) ====================
  constexpr int WM = BM / WM_W, WN = BN2 / WN_W, MT = WM / 16, NT = WN / 8;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int ntLive = liveAbIn + NT2_T;
  const int gSteps = ntLive * NK64;

  auto tileOf = [&](int ti) -> int { return (ti < liveAbIn) ? ti : (NAB_T + (ti - liveAbIn)); };
  auto issueWin = [&](int s, int ti, int kb) {
    const uint32_t st = sbase + (uint32_t)(s * B2_STG), fb = bars2 + (uint32_t)(8 * s);
    mb_expect(fb, B2_STG);
    tma2(st, &tmWin, fb, kb * 64, tileOf(ti) * BN2);
  };
  if (tid == 0) {
#pragma unroll
    for (int gs = 0; gs < ST2 - 1; ++gs) if (gs < gSteps) issueWin(gs, 0, gs);
  }

  uint32_t sA2[NK64][MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sA2[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
  fence_async_smem();
  __syncthreads();
  if (tid == 0 && (ST2 - 1) < gSteps) issueWin(ST2 - 1, 0, ST2 - 1);

  float msk[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float mv = 0.f;
      if (liveAbIn > 0) {
        const size_t q = row0 + (size_t)(wm * WM + mt * 16 + g + h * 8);
        if (q < pp) {
          const unsigned u = (unsigned)q, iq = u / (unsigned)Lp, jq = u - iq * (unsigned)Lp;
          if (jq < (unsigned)L && iq < (unsigned)L) mv = mask ? __ldg(mask + (size_t)jq * L + iq) : 1.f;
        }
      }
      msk[mt][h] = mv;
    }

  auto offA2 = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB2 = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sB[NT];
  bool badEpi = false;
  int curS = 0, prvS = 0, nxtTi = 0, nxtKb = ST2, gs = 0;
  uint32_t curPar = 0, prvPar = 0;

  for (int ti = 0; ti < ntLive; ++ti) {
    const int tv = tileOf(ti);
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      if (tid == 0 && gs >= 1 && nxtTi < ntLive) {
        mb_wait(bars2 + 8u * (ST2 + prvS), prvPar);
        issueWin(prvS, nxtTi, nxtKb);
        if (++nxtKb == NK64) { nxtKb = 0; ++nxtTi; }
      }
      const uint16_t* pB = sfWin + ((size_t)tv * NK64 + kb) * BN2 + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars2 + 8u * curS, curPar);
      const uint32_t bT = sbase + (uint32_t)(curS * B2_STG);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB2(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA2(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA2(kb, mt + 1, kk));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA2[kb][mt], sB[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA2[kb][mt], sB[nt]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars2 + 8u * (ST2 + curS));
      prvS = curS; prvPar = curPar;
      if (++curS == ST2) { curS = 0; curPar ^= 1u; }
      ++gs;
    }

    if (ti < liveAbIn) {
      if constexpr (PACK448) {
        const int chBase = tv * 32 + wn * 16;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
          const size_t q0 = qBaseMt + (size_t)g;
          const bool live0 = (q0 < pp), live1 = (q0 + 8 < pp);
          const float m0 = msk[mt][0], m1 = msk[mt][1];
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
#if LF_MX8TI12_448_4W
            const float *p0 = af[mt][sub * 4 + 0], *g0 = af[mt][sub * 4 + 2];
            const float *p1 = af[mt][sub * 4 + 1], *g1 = af[mt][sub * 4 + 3];
#else
            const float *p0 = af[mt][sub * 2 + 0], *g0 = af[mt][4 + sub * 2 + 0];
            const float *p1 = af[mt][sub * 2 + 1], *g1 = af[mt][4 + sub * 2 + 1];
#endif
            const float va00 = p0[0] * sigmT(g0[0]) * m0, vb00 = p0[1] * sigmT(g0[1]) * m0;
            const float va01 = p0[2] * sigmT(g0[2]) * m1, vb01 = p0[3] * sigmT(g0[3]) * m1;
            const float va10 = p1[0] * sigmT(g1[0]) * m0, vb10 = p1[1] * sigmT(g1[1]) * m0;
            const float va11 = p1[2] * sigmT(g1[2]) * m1, vb11 = p1[3] * sigmT(g1[3]) * m1;
            if (live0) badEpi |= !(isfinite(va00) && isfinite(vb00) && isfinite(va10) && isfinite(vb10));
            if (live1) badEpi |= !(isfinite(va01) && isfinite(vb01) && isfinite(va11) && isfinite(vb11));
            storeAbTurn8(a8, cs, chBase + sub * 8, qBaseMt,
                         (uint8_t)__nv_cvt_float_to_fp8(va00, __NV_SATFINITE, __NV_E4M3),
                         (uint8_t)__nv_cvt_float_to_fp8(va01, __NV_SATFINITE, __NV_E4M3),
                         (uint8_t)__nv_cvt_float_to_fp8(va10, __NV_SATFINITE, __NV_E4M3),
                         (uint8_t)__nv_cvt_float_to_fp8(va11, __NV_SATFINITE, __NV_E4M3), g, t);
            storeAbTurn8(b8, cs, chBase + sub * 8, qBaseMt,
                         (uint8_t)__nv_cvt_float_to_fp8(vb00, __NV_SATFINITE, __NV_E4M3),
                         (uint8_t)__nv_cvt_float_to_fp8(vb01, __NV_SATFINITE, __NV_E4M3),
                         (uint8_t)__nv_cvt_float_to_fp8(vb10, __NV_SATFINITE, __NV_E4M3),
                         (uint8_t)__nv_cvt_float_to_fp8(vb11, __NV_SATFINITE, __NV_E4M3), g, t);
          }
        }
      } else {
        const int chBase = tv * 32 + wn * 8;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
          const size_t q0 = qBaseMt + (size_t)g;
          const bool live0 = (q0 < pp), live1 = (q0 + 8 < pp);
          const float m0 = msk[mt][0], m1 = msk[mt][1];
          const float *p0 = af[mt][0], *g0 = af[mt][2], *p1 = af[mt][1], *g1 = af[mt][3];
          const float va00 = p0[0] * sigmT(g0[0]) * m0, vb00 = p0[1] * sigmT(g0[1]) * m0;
          const float va01 = p0[2] * sigmT(g0[2]) * m1, vb01 = p0[3] * sigmT(g0[3]) * m1;
          const float va10 = p1[0] * sigmT(g1[0]) * m0, vb10 = p1[1] * sigmT(g1[1]) * m0;
          const float va11 = p1[2] * sigmT(g1[2]) * m1, vb11 = p1[3] * sigmT(g1[3]) * m1;
          if (live0) badEpi |= !(isfinite(va00) && isfinite(vb00) && isfinite(va10) && isfinite(vb10));
          if (live1) badEpi |= !(isfinite(va01) && isfinite(vb01) && isfinite(va11) && isfinite(vb11));
          storeAbTurn8(a8, cs, chBase, qBaseMt,
                       (uint8_t)__nv_cvt_float_to_fp8(va00, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(va01, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(va10, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(va11, __NV_SATFINITE, __NV_E4M3), g, t);
          storeAbTurn8(b8, cs, chBase, qBaseMt,
                       (uint8_t)__nv_cvt_float_to_fp8(vb00, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(vb01, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(vb10, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(vb11, __NV_SATFINITE, __NV_E4M3), g, t);
        }
      }
    } else {
      const int cBase = (tv - NAB_T) * BN2 + wn * WN;
      if (cBase < C) {
        auto t2Row = [&](size_t q) -> size_t {
          const unsigned u = (unsigned)q, iq = u / (unsigned)Lp;
          return (size_t)(u - iq * (unsigned)Lp) * (unsigned)Lp + iq;
        };
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
            const bool liveRow = (qRow < pp);
#pragma unroll
            for (int sub = 0; sub < (NT / 4); ++sub) {
              const int cDst = cBase + sub * 32 + t * 8;
              uint32_t hw[4];
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const float* fv = af[mt][sub * 4 + j];
                const __half2 h = hr == 0 ? __floats2half2_rn(fv[0], fv[1]) : __floats2half2_rn(fv[2], fv[3]);
                uint32_t u;
                memcpy(&u, &h, 4);
                if (liveRow) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
                hw[j] = u;
              }
              turn(hw);
              if (liveRow && cDst < C)
                stCsU4(t2 + t2Row(qRow) * (size_t)C + cDst, make_uint4(hw[0], hw[1], hw[2], hw[3]));
            }
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmWout; (void)tmWin; (void)sfWout; (void)prodT; (void)cnScale; (void)cnOffset;
  (void)pair; (void)mask; (void)lnScaleIn; (void)lnOffsetIn; (void)sfWin;
  (void)a8; (void)b8; (void)t2; (void)L; (void)Lp; (void)cs; (void)Kout; (void)liveAbIn; (void)ovf;
#endif
}

template <int C, int NW, int WM_W, int WN_W>
bool prepWidth(int targetBin, size_t maxSmem) {
  constexpr size_t SM = smemBytes(C);
  if (SM > maxSmem) return false;
  auto k = mx8ToutTinK<C, NW, WM_W, WN_W>;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess ||
      a.binaryVersion != targetBin || a.ptxVersion < 120 || a.numRegs <= 4 ||
      (size_t)a.sharedSizeBytes + SM > maxSmem) {
    (void)cudaGetLastError();
    return false;
  }
  {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  int blocks = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, NW * 32, SM) != cudaSuccess || blocks < 1) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

}  // namespace

int readyMask() {
  int dev = 0, maj = 0, min = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (maj != 12 || (min != 0 && min != 1) || maxSmem <= 0) return 0;
  const int targetBin = maj * 10 + min;
  int m = 0;
  if (prepWidth<320, 16, 4, 4>(targetBin, (size_t)maxSmem)) m |= widthBit(320);
  if (prepWidth<448,  8, 4, 2>(targetBin, (size_t)maxSmem)) m |= widthBit(448);
  return m;
}

bool launch(int C,
            const CUtensorMap* tmWout, const CUtensorMap* tmWin,
            const uint4* sfWout, const __nv_bfloat16* prodT,
            const float* cnScale, const float* cnOffset,
            void* pair, const float* mask,
            const float* lnScaleIn, const float* lnOffsetIn,
            const uint16_t* sfWin,
            __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8, half* t2,
            int L, int Lp, size_t cs, int Kout, int liveAbIn,
            unsigned* ovf, cudaStream_t stream) {
  if ((C != 320 && C != 448) || !tmWout || !tmWin || !sfWout || !prodT ||
      !cnScale || !cnOffset || !pair || !lnScaleIn || !lnOffsetIn || !sfWin || !a8 || !b8 || !t2)
    return false;
  if (L <= 0 || Lp < L || Lp > 65535 || (Lp & 15) != 0 || cs != (size_t)Lp * (size_t)Lp || cs > (size_t)UINT32_MAX)
    return false;
  if (Kout <= 0 || Kout > C || (Kout & 63) != 0 || liveAbIn <= 0 || liveAbIn > (C >> 5))
    return false;
  const unsigned grid = (unsigned)((cs + 127u) / 128u);
  if (grid == 0u) return false;
  P16* const p16 = reinterpret_cast<P16*>(pair);
  if (C == 320) {
    mx8ToutTinK<320, 16, 4, 4><<<grid, 512, smemBytes(320), stream>>>(
        *tmWout, *tmWin, sfWout, prodT, cnScale, cnOffset, p16, mask,
        lnScaleIn, lnOffsetIn, sfWin, a8, b8, t2, L, Lp, cs, Kout, liveAbIn, ovf);
    return true;
  }
  mx8ToutTinK<448, 8, 4, 2><<<grid, 256, smemBytes(448), stream>>>(
      *tmWout, *tmWin, sfWout, prodT, cnScale, cnOffset, p16, mask,
      lnScaleIn, lnOffsetIn, sfWin, a8, b8, t2, L, Lp, cs, Kout, liveAbIn, ovf);
  return true;
}

}  // namespace mx8tt12
#endif
