// mx8triout12_tu.cu - GeForce/Workstation/Spark Blackwell (sm_120a / sm_121a) zero-scratch single-pass MXFP8
// wide Triangle Output (C in {256, 320, 384, 448, 512}, 0 < K <= C with K % 64 == 0, T2=half, P16 pair).
// Strictly arch-guarded by __CUDA_ARCH_FEAT_SM120_ALL / __CUDA_ARCH_FEAT_SM121_ALL so multi-arch builds
// (sm_75..sm_121a, -DLF_PAIR_FP16=0/1, -O2/--use_fast_math and -O1) compile with 0 warnings and 0 spills.
#include "mx8triout12.h"
#if LF_MXFP8_TRIOUT_SM12
#include <array>
#include <atomic>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "pair16.h"

namespace mx8to12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8TO12_DEV 1
static __global__ void __launch_bounds__(32) mx8to12ProbeK() {}
#else
#define MX8TO12_DEV 0
static __global__ void mx8to12ProbeK() {}
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

using TmaEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
    void* sym = nullptr;
#if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult st{};
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &st);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return (st == cudaDriverEntryPointSuccess && sym) ? reinterpret_cast<TmaEncodeFn>(sym) : nullptr;
#elif CUDART_VERSION >= 12000
    cudaDriverEntryPointQueryResult st{};
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &sym, cudaEnableDefault, &st);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return (st == cudaDriverEntryPointSuccess && sym) ? reinterpret_cast<TmaEncodeFn>(sym) : nullptr;
#else
    return nullptr;
#endif
  }();
  return fn;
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

__device__ __forceinline__ int kperm(int k) {
  const int b = k & ~15, p = k & 15, t = p >> 2, e = p & 3;
  return b + ((e >> 1) << 3) + (t << 1) + (e & 1);
}

__device__ __forceinline__ int nperm32(int c) {
  const int b = c & ~31, p = c & 31, nt = p >> 3, t = (p >> 1) & 3, e = p & 1;
  return b + (t << 3) + (nt << 1) + e;
}

__device__ __forceinline__ bool packedP162NonFinite(uint32_t w) {
#if LF_PAIR_FP16
  constexpr uint32_t LO_EXP = 0x7C00u;
  constexpr uint32_t HI_EXP = 0x7C000000u;
#else
  constexpr uint32_t LO_EXP = 0x7F80u;
  constexpr uint32_t HI_EXP = 0x7F800000u;
#endif
  return ((w & LO_EXP) == LO_EXP) || ((w & HI_EXP) == HI_EXP);
}

#if MX8TO12_DEV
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

__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__device__ __forceinline__ int sw64_bf16(int c, int p8) {
  return c * 64 + ((p8 ^ (c & 7)) << 3);
}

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
#endif

// One-time weight packer: Wout [C][C] half -> W8 [C][C] e4m3 (kperm on K, nperm32 on N) + sfW [(C/64)*(C/64)*8] uint4.
// KITE law: elementwise !isfinite checked strictly before fmaxf reduction.
static __global__ void __launch_bounds__(256)
packWout1PK(const half* Wout, uint8_t* W8, uint4* sfW, int C, unsigned* ovf) {
#if MX8TO12_DEV
  const int n64 = C / 64;
  const int total = n64 * n64 * 8;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total) return;
  const int g = idx & 7;
  const int rem = idx >> 3;
  const int kb = rem % n64;
  const int nb = rem / n64;
  uint32_t words[4] = {0u, 0u, 0u, 0u};
  for (int pair = 0; pair < 4; ++pair) {
    uint32_t out32 = 0u;
    for (int sub = 0; sub < 2; ++sub) {
      const int nt = 2 * pair + sub;
      const int n_mma = nb * 64 + nt * 8 + g;
      const int n_canon = nperm32(n_mma);
      uint32_t s16 = 0u;
      for (int kk = 0; kk < 2; ++kk) {
        const int k0 = kb * 64 + kk * 32;
        bool nf = false;
#pragma unroll 1
        for (int i = 0; i < 32; ++i)
          nf |= !isfinite(__half2float(Wout[(size_t)kperm(k0 + i) * C + n_canon]));
        if (nf && ovf) atomicExch(ovf, 1u);
        float am = 0.f;
#pragma unroll 1
        for (int i = 0; i < 32; ++i)
          am = fmaxf(am, fabsf(__half2float(Wout[(size_t)kperm(k0 + i) * C + n_canon])));
        const uint32_t code = nf ? 0xFFu : ue8m0Of(am);
        const float inv = ue8m0Inv(nf ? 127u : code);
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
          const float v = __half2float(Wout[(size_t)kperm(k0 + i) * C + n_canon]);
          W8[(size_t)n_mma * C + k0 + i] = !isfinite(v)
              ? (uint8_t)0x7Fu
              : (uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
        }
        s16 |= code << (8 * kk);
      }
      if (sub) out32 |= (s16 << 16);
      else     out32 |= s16;
    }
    words[pair] = out32;
  }
  sfW[idx] = make_uint4(words[0], words[1], words[2], words[3]);
#else
  (void)Wout; (void)W8; (void)sfW; (void)C; (void)ovf;
#endif
}

// Single-pass zero-scratch fused MXFP8 triangleOut:
//   NW=4 (R=64):  C in {256, 320, 384} on sm_120a, and all C in {256..512} on sm_121a.
//   NW=8 (R=128): C in {448, 512} on sm_120a (2 sequential 64-row Ps rounds, <= 66.1 KB SMEM, 8w/SM & 2x Wout reuse).
// Unified LIVE-capable loop handles both K == C and 0 < K < C (K % 64 == 0) with 0 B stack / 0 spills.
template <int C, int NW, int MINB>
static __global__ void __launch_bounds__(NW * 32, MINB)
mx8TriOut1PK(const __grid_constant__ CUtensorMap tmW, const uint4* sfW,
             const B16* prod, const float* cnScale, const float* cnOffset,
             const half* t2, P16* pair,
             int L, int Lp, RectDesc rm, int K,
#if LF_MX8TRI_LIVE_SM12
             int prodLim,
#endif
             unsigned* ovf) {
#if MX8TO12_DEV
  static_assert((C % 64) == 0 && C >= 256 && C <= 512, "wide C multiple of 64");
  static_assert(NW == 4 || NW == 8, "4 or 8 warps");
  constexpr int NTH = NW * 32, R = NW * 16, NST = 3, W_STG = 64 * 64;
  constexpr int K32_TOT = C / 32, KB_TOT = C / 64, NC_TILES = C / 64;
  constexpr size_t OFF_W = 0, OFF_BAR = (size_t)C * 64u * 2u;
  static_assert((OFF_W & 511u) == 0 && (W_STG & 511u) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)NST * W_STG <= OFF_BAR, "TMA ring fits in Ps overlay");

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  B16* Ps = reinterpret_cast<B16*>(smraw + pad);
  const uint32_t bars = sbase + (uint32_t)OFF_BAR;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int kLim = K;
  const int kbLim = K >> 6;
  const int k32Lim = K >> 5;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)Lp;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R;

  auto pairAt = [&](size_t row) -> size_t {
    if (row >= plane) return SIZE_MAX;
    const unsigned u = (unsigned)row, iq = u / Jr;
    const unsigned i = (unsigned)rm.i0 + iq, j = (unsigned)rm.j0 + (u - iq * Jr);
    return (i < (unsigned)L && j < (unsigned)L) ? (size_t)i * (size_t)L + (size_t)j : SIZE_MAX;
  };

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8u * (uint32_t)s, 1);
      mb_init(bars + 8u * (uint32_t)(NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }

  const size_t rowA = row0 + (size_t)warp * 16u + (size_t)g;
  const size_t rowB = rowA + 8u;
  const size_t peA = pairAt(rowA), peB = pairAt(rowB);
  const bool liveA = (peA != SIZE_MAX), liveB = (peB != SIZE_MAX);

  // ---- Phase 1: Load channel-major prod -> swizzled Ps[K][64] -> ldsm4t -> FP32 centerNorm -> reg MXFP8 A ----
  uint32_t xa[K32_TOT][4];
  uint32_t sfa[(KB_TOT + 1) / 2];
#pragma unroll
  for (int i = 0; i < (KB_TOT + 1) / 2; ++i) sfa[i] = 0u;
  const int pLoad = tid & 7;
  const int cLoad0 = tid >> 3;
  const int cStep = NTH >> 3;
  const int cLdSub = (lane >> 3) * 8 + (lane & 7);

  constexpr int ROUNDS = NW / 4;
#pragma unroll 1
  for (int rnd = 0; rnd < ROUNDS; ++rnd) {
    const size_t rChunk0 = row0 + (size_t)rnd * 64u;
    const size_t rowL = rChunk0 + (size_t)pLoad * 8u;
    const bool validL = (rowL < plane);
    const size_t srcOff = validL ? rowL : 0;
    for (int c = cLoad0; c < kLim; c += cStep)
#if LF_MX8TRI_LIVE_SM12
      cp16(Ps + sw64_bf16(c, pLoad), (validL && c < prodLim) ? (prod + (size_t)c * stride + srcOff) : prod, validL && c < prodLim);
#else
      cp16(Ps + sw64_bf16(c, pLoad), prod + (size_t)c * stride + srcOff, validL);
#endif
    cpCommit();
    cpWait<0>();
    __syncthreads();

    const bool myRound = (ROUNDS == 1) || ((warp >> 2) == rnd);
    if (myRound) {
      const int wLoc = warp & 3;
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
      for (int kb = 0; kb < KB_TOT; ++kb) {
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
      if (__any_sync(~0u, badQuant) && lane == 0 && ovf) atomicExch(ovf, 1u);
    }
    if (rnd + 1 == ROUNDS) fence_async_smem();
    __syncthreads();
  }

  // ---- Phase 2: TMA SWIZZLE_64B Wout (BN=64, BK=64) + Reg-Resident MXFP8 GEMM + Direct 16B Gate+Residual ----
  const int totalTiles = NC_TILES * kbLim;
  auto issueTile = [&](int tIdx, int s) {
    const int nb = tIdx / kbLim, kb = tIdx - nb * kbLim;
    const uint32_t d = sbase + (uint32_t)(s * W_STG);
    const uint32_t fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    tma2(d, &tmW, fb, kb * 64, nb * 64);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) if (s < totalTiles) issueTile(s, s);
  }

  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  P16* prA = pair + (liveA ? peA * (size_t)C : 0) + t * 8;
  P16* prB = pair + (liveB ? peB * (size_t)C : 0) + t * 8;
  const half* grA = t2 + (liveA ? rowA * (size_t)C : 0) + t * 8;
  const half* grB = t2 + (liveB ? rowB * (size_t)C : 0) + t * 8;

  int tileIdx = 0;
  bool badOut = false;
  for (int nb = 0; nb < NC_TILES; ++nb) {
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < KB_TOT; ++kb) {
      if (kb >= kbLim) break;
      if (tid == 0 && tileIdx >= 1 && tileIdx - 1 + NST < totalTiles) {
        const int ps = (tileIdx - 1) % NST;
        mb_wait(bars + 8u * (uint32_t)(NST + ps), (uint32_t)(((tileIdx - 1) / NST) & 1));
        issueTile(tileIdx - 1 + NST, ps);
      }
      __syncwarp();
      const int s = tileIdx % NST;
      mb_wait(bars + 8u * (uint32_t)s, (uint32_t)((tileIdx / NST) & 1));
      const uint32_t wT = sbase + (uint32_t)(s * W_STG);
      const uint4 sw = __ldg(sfW + (nb * KB_TOT + kb) * 8 + g);
      const uint32_t sb[8] = {
        sw.x, sw.x >> 16, sw.y, sw.y >> 16,
        sw.z, sw.z >> 16, sw.w, sw.w >> 16
      };
      const uint32_t sA = (kb & 1) ? (sfa[kb >> 1] >> 16) : sfa[kb >> 1];
      const uint32_t* a0 = xa[kb * 2 + 0];
      const uint32_t* a1 = xa[kb * 2 + 1];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(p * 16, 0));
        ldsm4(b1, wT + offB(p * 16, 1));
        mx8<0>(acc[2 * p],     a0, b0[0], b0[1], sA, sb[2 * p]);
        mx8<0>(acc[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
        mx8<1>(acc[2 * p],     a1, b1[0], b1[1], sA, sb[2 * p]);
        mx8<1>(acc[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8u * (uint32_t)(NST + s));
      ++tileIdx;
    }

    uint4 gwA0, gwA1, pwA0, pwA1, gwB0, gwB1, pwB0, pwB1;
    if (liveA) {
      gwA0 = *reinterpret_cast<const uint4*>(grA + nb * 64 + 0);
      gwA1 = *reinterpret_cast<const uint4*>(grA + nb * 64 + 32);
      pwA0 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 0);
      pwA1 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 32);
    }
    if (liveB) {
      gwB0 = *reinterpret_cast<const uint4*>(grB + nb * 64 + 0);
      gwB1 = *reinterpret_cast<const uint4*>(grB + nb * 64 + 32);
      pwB0 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 0);
      pwB1 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 32);
    }

    auto epil8 = [&](P16* dst8, uint4 pw, uint4 gw, int qBase, int sub) {
      const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
      const uint32_t gs[4] = {gw.x, gw.y, gw.z, gw.w};
      uint32_t o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[k]));
        const float2 v  = unpackP162(ps[k]);
        const float r0 = v.x + acc[qBase + k][sub]     * sigmT(g2.x);
        const float r1 = v.y + acc[qBase + k][sub + 1] * sigmT(g2.y);
        o[k] = packP162(r0, r1);
        badOut |= packedP162NonFinite(o[k]);
      }
      *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
    };
    if (liveA) {
      epil8(prA + nb * 64 + 0,  pwA0, gwA0, 0, 0);
      epil8(prA + nb * 64 + 32, pwA1, gwA1, 4, 0);
    }
    if (liveB) {
      epil8(prB + nb * 64 + 0,  pwB0, gwB0, 0, 2);
      epil8(prB + nb * 64 + 32, pwB1, gwB1, 4, 2);
    }
  }
  if (__any_sync(~0u, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)sfW; (void)prod; (void)cnScale; (void)cnOffset; (void)t2; (void)pair;
  (void)L; (void)Lp; (void)rm; (void)K; (void)ovf;
#if LF_MX8TRI_LIVE_SM12
  (void)prodLim;
#endif
#endif
}

#if LF_TRIOUT_ROWIN_SM12
namespace {
struct TriOutFd32 {
  uint32_t d, m, s;
#if MX8TO12_DEV
  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    q = (d == 1u) ? n : ((__umulhi(n, m) + n) >> s);
    r = n - q * d;
  }
#endif
};
inline TriOutFd32 makeTriOutFd(uint32_t d) {
  TriOutFd32 fd{d, 0u, 0u};
  if (d <= 1u) return fd;
  uint32_t l = 0u;
  while ((1ULL << l) < (uint64_t)d) ++l;
  fd.s = l;
  fd.m = (uint32_t)((((1ULL << (32u + l)) - ((uint64_t)d << 32u)) / d) + 1ULL);
  return fd;
}
}  // namespace
static std::array<std::atomic<int>, 64> g_rowInReady{};
#if MX8TO12_DEV
__device__ __forceinline__ void toStCsU1(uint32_t* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t to_nv4_ue4m3_code(float amax) {
  if (!(amax > 0.f) || !isfinite(amax)) return 0x38u;
  const float tgt = fmaxf(amax / 6.0f, 1.0f / 512.0f);
  const __half2 h = __float2half2_rn(tgt);
  uint32_t hu; memcpy(&hu, &h, 4);
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(hu));
  uint32_t c = (uint32_t)r & 0xFFu;
  if (c == 0x7Fu) c = 0x7Eu;
  if (c == 0x00u) c = 0x01u;
  return c;
}
__device__ __forceinline__ float to_nv4_ue4m3_f(uint32_t c) {
  uint32_t b; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(b) : "h"((uint16_t)c));
  __half2 h; memcpy(&h, &b, 4); return __low2float(h);
}
__device__ __forceinline__ uint32_t to_nv4_pack_e2m1x8(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7) {
  uint32_t out;
  asm("{\n.reg .b8 b0,b1,b2,b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0,b1,b2,b3};\n}\n"
      : "=r"(out) : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return out;
}
__device__ __forceinline__ void toStCsU2(uint2* p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}
#endif
template <int C, int NW, int MINB>
static __global__ void __launch_bounds__(NW * 32, MINB)
mx8TriOut1PRowInK(const __grid_constant__ CUtensorMap tmW, const uint4* sfW,
                  const B16* prod, const float* cnScale, const float* cnOffset,
                  const half* t2, P16* pair,
                  int L, int Lp, RectDesc rm, int K, RowInDesc ri, TriOutFd32 fdN, TriOutFd32 fdCh,
                  unsigned* ovf) {
#if MX8TO12_DEV
  static_assert((C % 64) == 0 && C >= 256 && C <= 512, "wide C multiple of 64");
  static_assert(NW == 4 || NW == 8, "4 or 8 warps");
  constexpr int NTH = NW * 32, R = NW * 16, NST = 3, W_STG = 64 * 64;
  constexpr int K32_TOT = C / 32, KB_TOT = C / 64, NC_TILES = C / 64;
  constexpr size_t OFF_W = 0, OFF_BAR = (size_t)C * 64u * 2u;
  static_assert((OFF_W & 511u) == 0 && (W_STG & 511u) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)NST * W_STG <= OFF_BAR, "TMA ring fits in Ps overlay");

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  B16* Ps = reinterpret_cast<B16*>(smraw + pad);
  const uint32_t bars = sbase + (uint32_t)OFF_BAR;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int kLim = K;
  const int kbLim = K >> 6;
  const int k32Lim = K >> 5;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)Lp;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R;

  auto pairAt = [&](size_t row) -> size_t {
    if (row >= plane) return SIZE_MAX;
    const unsigned u = (unsigned)row, iq = u / Jr;
    const unsigned i = (unsigned)rm.i0 + iq, j = (unsigned)rm.j0 + (u - iq * Jr);
    return (i < (unsigned)L && j < (unsigned)L) ? (size_t)i * (size_t)L + (size_t)j : SIZE_MAX;
  };

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8u * (uint32_t)s, 1);
      mb_init(bars + 8u * (uint32_t)(NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }

  const size_t rowA = row0 + (size_t)warp * 16u + (size_t)g;
  const size_t rowB = rowA + 8u;
  const size_t peA = pairAt(rowA), peB = pairAt(rowB);
  const bool liveA = (peA != SIZE_MAX), liveB = (peB != SIZE_MAX);

  // ---- Phase 1: Load channel-major prod -> swizzled Ps[K][64] -> ldsm4t -> FP32 centerNorm -> reg MXFP8 A ----
  uint32_t xa[K32_TOT][4];
  uint32_t sfa[(KB_TOT + 1) / 2];
#pragma unroll
  for (int i = 0; i < (KB_TOT + 1) / 2; ++i) sfa[i] = 0u;
  const int pLoad = tid & 7;
  const int cLoad0 = tid >> 3;
  const int cStep = NTH >> 3;
  const int cLdSub = (lane >> 3) * 8 + (lane & 7);

  constexpr int ROUNDS = NW / 4;
#pragma unroll 1
  for (int rnd = 0; rnd < ROUNDS; ++rnd) {
    const size_t rChunk0 = row0 + (size_t)rnd * 64u;
    const size_t rowL = rChunk0 + (size_t)pLoad * 8u;
    const bool validL = (rowL < plane);
    const size_t srcOff = validL ? rowL : 0;
    for (int c = cLoad0; c < kLim; c += cStep)
      cp16(Ps + sw64_bf16(c, pLoad), prod + (size_t)c * stride + srcOff, validL);
    cpCommit();
    cpWait<0>();
    __syncthreads();

    const bool myRound = (ROUNDS == 1) || ((warp >> 2) == rnd);
    if (myRound) {
      const int wLoc = warp & 3;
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
      for (int kb = 0; kb < KB_TOT; ++kb) {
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
      if (__any_sync(~0u, badQuant) && lane == 0 && ovf) atomicExch(ovf, 1u);
    }
    if (rnd + 1 == ROUNDS) fence_async_smem();
    __syncthreads();
  }

  // ---- Phase 2: TMA SWIZZLE_64B Wout (BN=64, BK=64) + Reg-Resident MXFP8 GEMM + Direct 16B Gate+Residual ----
  const int totalTiles = NC_TILES * kbLim;
  auto issueTile = [&](int tIdx, int s) {
    const int nb = tIdx / kbLim, kb = tIdx - nb * kbLim;
    const uint32_t d = sbase + (uint32_t)(s * W_STG);
    const uint32_t fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    tma2(d, &tmW, fb, kb * 64, nb * 64);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) if (s < totalTiles) issueTile(s, s);
  }

  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  P16* prA = pair + (liveA ? peA * (size_t)C : 0) + t * 8;
  P16* prB = pair + (liveB ? peB * (size_t)C : 0) + t * 8;
  const half* grA = t2 + (liveA ? rowA * (size_t)C : 0) + t * 8;
  const half* grB = t2 + (liveB ? rowB * (size_t)C : 0) + t * 8;

  int tileIdx = 0;
  bool badOut = false;
  float sumRA = 0.f, sqRA = 0.f, sumRB = 0.f, sqRB = 0.f;
  for (int nb = 0; nb < NC_TILES; ++nb) {
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < KB_TOT; ++kb) {
      if (kb >= kbLim) break;
      if (tid == 0 && tileIdx >= 1 && tileIdx - 1 + NST < totalTiles) {
        const int ps = (tileIdx - 1) % NST;
        mb_wait(bars + 8u * (uint32_t)(NST + ps), (uint32_t)(((tileIdx - 1) / NST) & 1));
        issueTile(tileIdx - 1 + NST, ps);
      }
      __syncwarp();
      const int s = tileIdx % NST;
      mb_wait(bars + 8u * (uint32_t)s, (uint32_t)((tileIdx / NST) & 1));
      const uint32_t wT = sbase + (uint32_t)(s * W_STG);
      const uint4 sw = __ldg(sfW + (nb * KB_TOT + kb) * 8 + g);
      const uint32_t sb[8] = {
        sw.x, sw.x >> 16, sw.y, sw.y >> 16,
        sw.z, sw.z >> 16, sw.w, sw.w >> 16
      };
      const uint32_t sA = (kb & 1) ? (sfa[kb >> 1] >> 16) : sfa[kb >> 1];
      const uint32_t* a0 = xa[kb * 2 + 0];
      const uint32_t* a1 = xa[kb * 2 + 1];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(p * 16, 0));
        ldsm4(b1, wT + offB(p * 16, 1));
        mx8<0>(acc[2 * p],     a0, b0[0], b0[1], sA, sb[2 * p]);
        mx8<0>(acc[2 * p + 1], a0, b0[2], b0[3], sA, sb[2 * p + 1]);
        mx8<1>(acc[2 * p],     a1, b1[0], b1[1], sA, sb[2 * p]);
        mx8<1>(acc[2 * p + 1], a1, b1[2], b1[3], sA, sb[2 * p + 1]);
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8u * (uint32_t)(NST + s));
      ++tileIdx;
    }

    {
      uint4 gwA0, gwA1, pwA0, pwA1, gwB0, gwB1, pwB0, pwB1;
      if (liveA) {
        gwA0 = *reinterpret_cast<const uint4*>(grA + nb * 64 + 0);
        gwA1 = *reinterpret_cast<const uint4*>(grA + nb * 64 + 32);
        pwA0 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 0);
        pwA1 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 32);
      }
      if (liveB) {
        gwB0 = *reinterpret_cast<const uint4*>(grB + nb * 64 + 0);
        gwB1 = *reinterpret_cast<const uint4*>(grB + nb * 64 + 32);
        pwB0 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 0);
        pwB1 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 32);
      }
      auto epil8 = [&](P16* dst8, uint4 pw, uint4 gw, int qBase, int sub, float& sSum, float& sSq) {
        const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
        const uint32_t gs[4] = {gw.x, gw.y, gw.z, gw.w};
        uint32_t o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[k]));
          const float2 v  = unpackP162(ps[k]);
          const float r0 = v.x + acc[qBase + k][sub]     * sigmT(g2.x);
          const float r1 = v.y + acc[qBase + k][sub + 1] * sigmT(g2.y);
          o[k] = packP162(r0, r1);
          badOut |= packedP162NonFinite(o[k]);
          const float2 q = unpackP162(o[k]);
          sSum += q.x + q.y; sSq = fmaf(q.x, q.x, fmaf(q.y, q.y, sSq));
        }
        *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
      };
      if (liveA) {
        epil8(prA + nb * 64 + 0,  pwA0, gwA0, 0, 0, sumRA, sqRA);
        epil8(prA + nb * 64 + 32, pwA1, gwA1, 4, 0, sumRA, sqRA);
      }
      if (liveB) {
        epil8(prB + nb * 64 + 0,  pwB0, gwB0, 0, 2, sumRB, sqRB);
        epil8(prB + nb * 64 + 32, pwB1, gwB1, 4, 2, sumRB, sqRB);
      }

    }
  }
  sumRA += __shfl_xor_sync(~0u, sumRA, 1); sumRA += __shfl_xor_sync(~0u, sumRA, 2);
  sqRA  += __shfl_xor_sync(~0u, sqRA,  1); sqRA  += __shfl_xor_sync(~0u, sqRA,  2);
  sumRB += __shfl_xor_sync(~0u, sumRB, 1); sumRB += __shfl_xor_sync(~0u, sumRB, 2);
  sqRB  += __shfl_xor_sync(~0u, sqRB,  1); sqRB  += __shfl_xor_sync(~0u, sqRB,  2);
  const size_t prsPadRI = (size_t)ri.n * (size_t)ri.nPad;
  auto emitRowIn = [&](bool live, size_t pe, float sum, float sq) {
    if (!live) return;
    uint32_t ii, jj; fdN.divmod((uint32_t)pe, ii, jj);
    const uint32_t qG = ii * (uint32_t)ri.nPad + jj;
    uint32_t ch, loc; fdCh.divmod(qG, ch, loc);
    const size_t chBase = (size_t)ch * (size_t)ri.rChunk;
    const int cnt = (int)min((size_t)ri.rChunk, prsPadRI - chBase);
    const int cntPad = (cnt + 127) & ~127;
    const float mean = sum * (1.f / 512.f);
    const float rawVar = sq * (1.f / 512.f) - mean * mean;
    const bool varOk = isfinite(sum) && isfinite(sq) && isfinite(mean) && isfinite(rawVar);
    const float var = varOk ? fmaxf(0.f, rawVar) : rawVar;
    badOut |= !varOk;
    const float inv = varOk ? rsqrtf(var + 1e-5f) : NAN;
    const P16* pr = pair + pe * (size_t)C + t * 8;
    __half2 bAcc2[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) bAcc2[h] = __float2half2_rn(0.f);
    if (ri.preSfX4 && ri.preInvAX) {
      const int baseLane = lane & ~3;
      float rmax = 0.f;
#pragma unroll 1
      for (int kb = 0; kb < 8; ++kb) {
        const int c0 = kb * 64 + t * 8, c1 = c0 + 32;
        const uint4 w0 = *reinterpret_cast<const uint4*>(pr + kb * 64);
        const uint4 w1 = *reinterpret_cast<const uint4*>(pr + kb * 64 + 32);
        const uint32_t u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
        float y0[8], y1[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f0 = unpackP162(u0[k]), f1 = unpackP162(u1[k]);
          const float2 s0_ = __ldg(reinterpret_cast<const float2*>(ri.lnScale + c0 + k * 2));
          const float2 o0_ = __ldg(reinterpret_cast<const float2*>(ri.lnOffset + c0 + k * 2));
          const float2 s1_ = __ldg(reinterpret_cast<const float2*>(ri.lnScale + c1 + k * 2));
          const float2 o1_ = __ldg(reinterpret_cast<const float2*>(ri.lnOffset + c1 + k * 2));
          y0[2*k]   = fmaf((f0.x - mean) * inv, s0_.x, o0_.x);
          y0[2*k+1] = fmaf((f0.y - mean) * inv, s0_.y, o0_.y);
          y1[2*k]   = fmaf((f1.x - mean) * inv, s1_.x, o1_.x);
          y1[2*k+1] = fmaf((f1.y - mean) * inv, s1_.y, o1_.y);
          badOut |= !(isfinite(y0[2*k]) && isfinite(y0[2*k+1]) && isfinite(y1[2*k]) && isfinite(y1[2*k+1]));
          rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(y0[2*k]), fabsf(y0[2*k+1])), fmaxf(fabsf(y1[2*k]), fabsf(y1[2*k+1]))));
        }
        const __half2 yh0[4] = {
            __floats2half2_rn(y0[0], y0[1]), __floats2half2_rn(y0[2], y0[3]),
            __floats2half2_rn(y0[4], y0[5]), __floats2half2_rn(y0[6], y0[7])};
        const __half2 yh1[4] = {
            __floats2half2_rn(y1[0], y1[1]), __floats2half2_rn(y1[2], y1[3]),
            __floats2half2_rn(y1[4], y1[5]), __floats2half2_rn(y1[6], y1[7])};
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          const uint4 wb0 = __ldg(reinterpret_cast<const uint4*>(ri.wbT + h * C + c0));
          const uint4 wb1 = __ldg(reinterpret_cast<const uint4*>(ri.wbT + h * C + c1));
          const uint32_t wv0[4] = {wb0.x, wb0.y, wb0.z, wb0.w}, wv1[4] = {wb1.x, wb1.y, wb1.z, wb1.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            bAcc2[h] = __hfma2(yh0[k], *reinterpret_cast<const __half2*>(&wv0[k]), bAcc2[h]);
            bAcc2[h] = __hfma2(yh1[k], *reinterpret_cast<const __half2*>(&wv1[k]), bAcc2[h]);
          }
        }
      }
      rmax = fmaxf(rmax, __shfl_xor_sync((0xFu << (lane & ~3)), rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync((0xFu << (lane & ~3)), rmax, 2));
      const float aX = (rmax > 0.f && isfinite(rmax)) ? fmaxf(1e-6f, fminf(1536.f, 2688.f / rmax)) : 1.0f;
      if (t == 0) ri.preInvAX[qG] = 1.0f / aX;
      uint8_t* x4r = ri.preX8 + (size_t)qG * 256u;
      uint32_t* sf4Base = ri.preSfX4 + (size_t)ch * 8u * (size_t)ri.allocPad;
#pragma unroll 1
      for (int kb = 0; kb < 8; ++kb) {
        const int c0 = kb * 64 + t * 8, c1 = c0 + 32;
        const uint4 w0 = *reinterpret_cast<const uint4*>(pr + kb * 64);
        const uint4 w1 = *reinterpret_cast<const uint4*>(pr + kb * 64 + 32);
        const uint32_t u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
        float y0[8], y1[8]; float m0 = 0.f, m1 = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f0 = unpackP162(u0[k]), f1 = unpackP162(u1[k]);
          const float2 s0_ = __ldg(reinterpret_cast<const float2*>(ri.lnScale + c0 + k * 2));
          const float2 o0_ = __ldg(reinterpret_cast<const float2*>(ri.lnOffset + c0 + k * 2));
          const float2 s1_ = __ldg(reinterpret_cast<const float2*>(ri.lnScale + c1 + k * 2));
          const float2 o1_ = __ldg(reinterpret_cast<const float2*>(ri.lnOffset + c1 + k * 2));
          y0[2*k]   = fmaf((f0.x - mean) * inv, s0_.x, o0_.x) * aX;
          y0[2*k+1] = fmaf((f0.y - mean) * inv, s0_.y, o0_.y) * aX;
          y1[2*k]   = fmaf((f1.x - mean) * inv, s1_.x, o1_.x) * aX;
          y1[2*k+1] = fmaf((f1.y - mean) * inv, s1_.y, o1_.y) * aX;
          m0 = fmaxf(m0, fmaxf(fabsf(y0[2*k]), fabsf(y0[2*k+1])));
          m1 = fmaxf(m1, fmaxf(fabsf(y1[2*k]), fabsf(y1[2*k+1])));
        }
        m0 = fmaxf(m0, __shfl_xor_sync((0xFu << (lane & ~3)), m0, 1));
        m1 = fmaxf(m1, __shfl_xor_sync((0xFu << (lane & ~3)), m1, 1));
        const uint32_t cLo = to_nv4_ue4m3_code(m0), cHi = to_nv4_ue4m3_code(m1);
        const float iLo = 1.0f / to_nv4_ue4m3_f(cLo), iHi = 1.0f / to_nv4_ue4m3_f(cHi);
        toStCsU1(reinterpret_cast<uint32_t*>(x4r + kb * 32 + t * 4), to_nv4_pack_e2m1x8(
            y0[0]*iLo, y0[1]*iLo, y0[2]*iLo, y0[3]*iLo, y0[4]*iLo, y0[5]*iLo, y0[6]*iLo, y0[7]*iLo));
        toStCsU1(reinterpret_cast<uint32_t*>(x4r + kb * 32 + 16 + t * 4), to_nv4_pack_e2m1x8(
            y1[0]*iHi, y1[1]*iHi, y1[2]*iHi, y1[3]*iHi, y1[4]*iHi, y1[5]*iHi, y1[6]*iHi, y1[7]*iHi));
        const uint32_t b0 = __shfl_sync((0xFu << (lane & ~3)), cLo, baseLane), b1 = __shfl_sync((0xFu << (lane & ~3)), cLo, baseLane + 2);
        const uint32_t b2 = __shfl_sync((0xFu << (lane & ~3)), cHi, baseLane), b3 = __shfl_sync((0xFu << (lane & ~3)), cHi, baseLane + 2);
        if (t == 0) sf4Base[(size_t)kb * (size_t)cntPad + loc] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }
    } else {
    uint8_t* x8r = ri.preX8 + (size_t)qG * (size_t)C;
    uint16_t* sfBase = ri.preSfX8 + (size_t)ch * 8u * (size_t)ri.allocPad;
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      const int c0 = kb * 64 + t * 8, c1 = c0 + 32;
      const uint4 w0 = *reinterpret_cast<const uint4*>(pr + kb * 64);
      const uint4 w1 = *reinterpret_cast<const uint4*>(pr + kb * 64 + 32);
      const uint32_t u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
      float y0[8], y1[8]; float m0 = 0.f, m1 = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f0 = unpackP162(u0[k]), f1 = unpackP162(u1[k]);
        const float2 s0_ = __ldg(reinterpret_cast<const float2*>(ri.lnScale + c0 + k * 2));
        const float2 o0_ = __ldg(reinterpret_cast<const float2*>(ri.lnOffset + c0 + k * 2));
        const float2 s1_ = __ldg(reinterpret_cast<const float2*>(ri.lnScale + c1 + k * 2));
        const float2 o1_ = __ldg(reinterpret_cast<const float2*>(ri.lnOffset + c1 + k * 2));
        y0[2*k]   = fmaf((f0.x - mean) * inv, s0_.x, o0_.x);
        y0[2*k+1] = fmaf((f0.y - mean) * inv, s0_.y, o0_.y);
        y1[2*k]   = fmaf((f1.x - mean) * inv, s1_.x, o1_.x);
        y1[2*k+1] = fmaf((f1.y - mean) * inv, s1_.y, o1_.y);
        badOut |= !(isfinite(y0[2*k]) && isfinite(y0[2*k+1]) && isfinite(y1[2*k]) && isfinite(y1[2*k+1]));
        m0 = fmaxf(m0, fmaxf(fabsf(y0[2*k]), fabsf(y0[2*k+1])));
        m1 = fmaxf(m1, fmaxf(fabsf(y1[2*k]), fabsf(y1[2*k+1])));
      }
      const __half2 yh0[4] = {
          __floats2half2_rn(y0[0], y0[1]), __floats2half2_rn(y0[2], y0[3]),
          __floats2half2_rn(y0[4], y0[5]), __floats2half2_rn(y0[6], y0[7])};
      const __half2 yh1[4] = {
          __floats2half2_rn(y1[0], y1[1]), __floats2half2_rn(y1[2], y1[3]),
          __floats2half2_rn(y1[4], y1[5]), __floats2half2_rn(y1[6], y1[7])};
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        const uint4 wb0 = __ldg(reinterpret_cast<const uint4*>(ri.wbT + h * C + c0));
        const uint4 wb1 = __ldg(reinterpret_cast<const uint4*>(ri.wbT + h * C + c1));
        const uint32_t wv0[4] = {wb0.x, wb0.y, wb0.z, wb0.w}, wv1[4] = {wb1.x, wb1.y, wb1.z, wb1.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          bAcc2[h] = __hfma2(yh0[k], *reinterpret_cast<const __half2*>(&wv0[k]), bAcc2[h]);
          bAcc2[h] = __hfma2(yh1[k], *reinterpret_cast<const __half2*>(&wv1[k]), bAcc2[h]);
        }
      }
      m0 = fmaxf(m0, __shfl_xor_sync((0xFu << (lane & ~3)), m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync((0xFu << (lane & ~3)), m0, 2));
      m1 = fmaxf(m1, __shfl_xor_sync((0xFu << (lane & ~3)), m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync((0xFu << (lane & ~3)), m1, 2));
      const uint32_t cLo = ue8m0Of(m0), cHi = ue8m0Of(m1);
      const float iLo = ue8m0Inv(cLo), iHi = ue8m0Inv(cHi);
      toStCsU2(reinterpret_cast<uint2*>(x8r + kb * 64 + t * 8), make_uint2(
          e4x4(y0[0]*iLo, y0[1]*iLo, y0[2]*iLo, y0[3]*iLo),
          e4x4(y0[4]*iLo, y0[5]*iLo, y0[6]*iLo, y0[7]*iLo)));
      toStCsU2(reinterpret_cast<uint2*>(x8r + kb * 64 + 32 + t * 8), make_uint2(
          e4x4(y1[0]*iHi, y1[1]*iHi, y1[2]*iHi, y1[3]*iHi),
          e4x4(y1[4]*iHi, y1[5]*iHi, y1[6]*iHi, y1[7]*iHi)));
      if (t == 0) sfBase[(size_t)kb * (size_t)cntPad + loc] = (uint16_t)(cLo | (cHi << 8));
    }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const float2 bf = __half22float2(bAcc2[h]);
      float bv = bf.x + bf.y;
      bv += __shfl_xor_sync((0xFu << (lane & ~3)), bv, 1); bv += __shfl_xor_sync((0xFu << (lane & ~3)), bv, 2);
      if (t == 0) {
        half* dstB = ri.preBias + ((size_t)h * (size_t)ri.n + (size_t)ii) * (size_t)ri.biasStride;
        dstB[jj] = __float2half(bv * ri.biasScale);
        if (ri.biasStride > ri.n && jj + 1u == (unsigned)ri.n) {
          for (int pk = ri.n; pk < ri.biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
    if ((int)jj == ri.n - 1 && ri.n < ri.nPad && t == 0) {
      for (int pcol = ri.n; pcol < ri.nPad; ++pcol) {
        const uint32_t pq = ii * (uint32_t)ri.nPad + (uint32_t)pcol;
        uint32_t pch, ploc; fdCh.divmod(pq, pch, ploc);
        const int pcnt = (int)min((size_t)ri.rChunk, prsPadRI - (size_t)pch * (size_t)ri.rChunk);
        const int pcntPad = (pcnt + 127) & ~127;
        if (ri.preSfX4 && ri.preInvAX) {
          uint8_t* px = ri.preX8 + (size_t)pq * 256u;
          for (int vi = 0; vi < 16; ++vi) reinterpret_cast<uint4*>(px)[vi] = make_uint4(0u, 0u, 0u, 0u);
          uint32_t* psf = ri.preSfX4 + (size_t)pch * 8u * (size_t)ri.allocPad;
          for (int kb = 0; kb < 8; ++kb) psf[(size_t)kb * (size_t)pcntPad + ploc] = 0x38383838u;
          ri.preInvAX[pq] = 1.0f;
        } else {
          uint8_t* px = ri.preX8 + (size_t)pq * (size_t)C;
          for (int vi = 0; vi < C / 16; ++vi) reinterpret_cast<uint4*>(px)[vi] = make_uint4(0u, 0u, 0u, 0u);
          uint16_t* psf = ri.preSfX8 + (size_t)pch * 8u * (size_t)ri.allocPad;
          for (int kb = 0; kb < 8; ++kb) psf[(size_t)kb * (size_t)pcntPad + ploc] = 0x7F7Fu;
        }
      }
    }
  };
  emitRowIn(liveA, peA, sumRA, sqRA);
  emitRowIn(liveB, peB, sumRB, sqRB);
  if (__any_sync(~0u, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)sfW; (void)prod; (void)cnScale; (void)cnOffset; (void)t2; (void)pair;
  (void)L; (void)Lp; (void)rm; (void)K; (void)ri; (void)fdN; (void)fdCh; (void)ovf;
#endif
}


#endif  // LF_TRIOUT_ROWIN_SM12

template <int C, int NW, int MINB>
static bool prepKernel() {
  cudaFuncAttributes a{};
  auto k = mx8TriOut1PK<C, NW, MINB>;
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes(C)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8to12ProbeK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (p.maxThreadsPerBlock != 32 || p.binaryVersion < 120) return false;
  if (!resolveTmaEncoder()) return false;
  const bool baseOk = prepKernel<256, 4, 3>() &&
                      prepKernel<320, 4, 2>() &&
                      prepKernel<384, 4, 2>() &&
                      prepKernel<448, 4, 1>() &&
                      prepKernel<448, 8, 1>() &&
                      prepKernel<512, 4, 1>() &&
                      prepKernel<512, 8, 1>();
#if LF_TRIOUT_ROWIN_SM12
  int dev = 0;
  bool devOk = false;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
  } else if (dev >= 0 && dev < 64) {
    devOk = true;
  }
  bool rowOk = false;
  if (baseOk && devOk) {
    cudaFuncAttributes a{};
    auto k = mx8TriOut1PRowInK<512, 8, 1>;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
      (void)cudaGetLastError();
    } else if (a.binaryVersion >= 120 && a.maxThreadsPerBlock >= 256) {
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes(512)) == cudaSuccess) {
        rowOk = true;
      } else {
        (void)cudaGetLastError();
      }
    }
  }
  if (devOk) g_rowInReady[dev].store(rowOk ? 2 : 1, std::memory_order_release);
#endif
  return baseOk;
}

bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int C) {
  auto fn = resolveTmaEncoder();
  if (!fn || !out || !w8 || (((uintptr_t)w8) & 15u) != 0) return false;
  if (C < 256 || C > 512 || (C & 63) != 0) return false;
  const cuuint64_t dims[2] = {(cuuint64_t)C, (cuuint64_t)C};
  const cuuint64_t strides[1] = {(cuuint64_t)C};
  const cuuint32_t box[2] = {64u, 64u};
  const cuuint32_t elem[2] = {1u, 1u};
  return fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(w8), dims, strides, box, elem,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

void packWeights(const half* Wout, uint8_t* w8, uint4* sfW, int C, unsigned* ovf, cudaStream_t stream) {
  const int n64 = C / 64;
  const int total = n64 * n64 * 8;
  if (total <= 0) return;
  packWout1PK<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wout, w8, sfW, C, ovf);
}

void launch(int C, bool use8W,
            const CUtensorMap* tmW, const uint4* sfW,
            const B16* prod, const float* cnScale, const float* cnOffset,
            const half* t2, void* pair,
            int L, int Lp, RectDesc rm, int K, int prodLim, unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return;
#if !LF_MX8TRI_LIVE_SM12
  (void)prodLim;
#endif
  size_t rows = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  if (!rm.J && L > 0 && L < Lp) rows = (size_t)(L - 1) * Lp + L;
  P16* p16 = reinterpret_cast<P16*>(pair);
  const size_t sm = smemBytes(C);
  auto go4 = [&](auto cTag, auto mbTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int MB = decltype(mbTag)::value;
    const unsigned grid = (unsigned)((rows + 63u) / 64u);
#if LF_MX8TRI_LIVE_SM12
    mx8TriOut1PK<CC, 4, MB><<<grid, 128, sm, stream>>>(*tmW, sfW, prod, cnScale, cnOffset, t2, p16, L, Lp, rm, K, prodLim, ovf);
#else
    mx8TriOut1PK<CC, 4, MB><<<grid, 128, sm, stream>>>(*tmW, sfW, prod, cnScale, cnOffset, t2, p16, L, Lp, rm, K, ovf);
#endif
  };
  auto go8 = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    const unsigned grid = (unsigned)((rows + 127u) / 128u);
#if LF_MX8TRI_LIVE_SM12
    mx8TriOut1PK<CC, 8, 1><<<grid, 256, sm, stream>>>(*tmW, sfW, prod, cnScale, cnOffset, t2, p16, L, Lp, rm, K, prodLim, ovf);
#else
    mx8TriOut1PK<CC, 8, 1><<<grid, 256, sm, stream>>>(*tmW, sfW, prod, cnScale, cnOffset, t2, p16, L, Lp, rm, K, ovf);
#endif
  };
  switch (C) {
    case 256: go4(std::integral_constant<int, 256>{}, std::integral_constant<int, 3>{}); break;
    case 320: go4(std::integral_constant<int, 320>{}, std::integral_constant<int, 2>{}); break;
    case 384: go4(std::integral_constant<int, 384>{}, std::integral_constant<int, 2>{}); break;
    case 448:
      if (use8W) go8(std::integral_constant<int, 448>{});
      else       go4(std::integral_constant<int, 448>{}, std::integral_constant<int, 1>{});
      break;
    case 512:
      if (use8W) go8(std::integral_constant<int, 512>{});
      else       go4(std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{});
      break;
    default: break;
  }
}

#if LF_TRIOUT_ROWIN_SM12
bool launchRowIn(const CUtensorMap* tmW, const uint4* sfW,
                 const B16* prod, const float* cnScale, const float* cnOffset,
                 const half* t2, void* pair,
                 int L, int Lp, RectDesc rm, int K, const RowInDesc& ri,
                 unsigned* ovf, cudaStream_t stream, cudaError_t* launchErr) {
  if (launchErr) *launchErr = cudaSuccess;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return false;
  if (g_rowInReady[dev].load(std::memory_order_acquire) != 2 || !tmW || !sfW || !prod || !t2 || !pair ||
      K != 512 || rm.J || L <= 0 || Lp < L ||
      !ri.lnScale || !ri.lnOffset || ri.n != L || ri.nPad < ri.n ||
      ri.rChunk <= 0 || ri.allocPad <= 0 || ri.biasStride < ri.n ||
      ((ri.preSfX4 != nullptr) != (ri.preInvAX != nullptr)) ||
      !ri.preX8 || !ri.preSfX8 || !ri.preBias || !ri.wbT) return false;
  const size_t rows = (size_t)(L - 1) * (size_t)Lp + (size_t)L;
  const unsigned grid = (unsigned)((rows + 127u) / 128u);
  mx8TriOut1PRowInK<512, 8, 1><<<grid, 256, smemBytes(512), stream>>>(
      *tmW, sfW, prod, cnScale, cnOffset, t2, reinterpret_cast<P16*>(pair),
      L, Lp, rm, K, ri, makeTriOutFd((uint32_t)L), makeTriOutFd((uint32_t)ri.rChunk), ovf);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    if (launchErr) *launchErr = err;
    return false;
  }
  return true;
}
#endif

}  // namespace mx8to12
#endif
