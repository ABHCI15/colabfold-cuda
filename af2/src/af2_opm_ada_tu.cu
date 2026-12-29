// af2_opm_ada_tu.cu - Separate TU for Ada Lovelace (sm_89) single-kernel fused FP8 deep OPM (O=32, C=128) in cf-af2.
//   - BI=8, BJ=4 (32 pairs/CTA), 4 warps (128 threads), 2 CTAs/SM, 39,680 B SMEM (2 CTAs/SM = 77.5 KB <= 100 KB).
//     Phase-1 3-stage cp.async sLR (36 KB) overlaid by Phase-2 sP (8 KB) + 3-stage sW (24 KB) overlaid by epilogue Ys (16 KB).
//     2 CTAs/SM overlaps BAR.SYNC & cp.async latency completely on sm_89!
//   - Exact FP32-accum E4M3 Tensor Core MMA (mma.sync.m16n8k32.f32.e4m3.e4m3.f32) on BOTH contraction and output projection.
//   - Native on sm_89 and optionally sm_120a/sm_121a. Other images carry EXIT stubs.
//   - Per-(i,c) L & per-(j,e) R dynamic E4M3 scaling (1-pass SMEM packer for S<=512, 2-pass coalesced packer for S>512),
//     plus per-(pair, cb) block-256 P & per-(col, cb) block-256 W_out dynamic E4M3 scaling (zero unscaled satfinite!).
//   - Overflow/NaN invariants: pre-fmaxf !isfinite traps, subnormal inv guard (>1e-30f), zero-sync NaN poisoning in W_out
//     packer, post-add/post-cast BF16/FP32 finiteness trap feeding fl90::pvOvfDev(), zero __restrict__ aliasing qualifiers.
#include "af2_opm_ada.h"
#if LF_AF2_OPM_ADA
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace af2opm89 {

// Plain compute_120 has the same numeric CC as compute_120a. Keep the
// portable PTX fallback empty, even if JIT would report matching versions.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || \
    (LF_AF2_OPM_ADA_SM12 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210) && \
     (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))))
#define AF2OPM89_DEV 1
static __global__ void __launch_bounds__(32) af2Opm89ProbeK() {}
#else
#define AF2OPM89_DEV 0
static __global__ void af2Opm89ProbeK() {}
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

#if AF2OPM89_DEV
__device__ __forceinline__ float qnanF() {
  const uint32_t u = 0x7FC00000u;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

__device__ __forceinline__ int permE(int kp) {
  return ((kp & 6) << 2) + ((kp >> 3) << 1) + (kp & 1);
}

__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// ============================================================================
// 1. One-time zero-sync W_out [1024][128] FP16 -> slab-major E4M3 w8[16][128][64]
//    + per-(cb, col) FP32 scW[4][128].
//    Pre-fmaxf !isfinite sets *ovf=1 and poisons w8=0x7F + scW=NaN.
// ============================================================================
static __global__ void __launch_bounds__(256)
quantOpmOutWAdaK(const half* wOut, uint8_t* w8, float* scW, unsigned* ovf) {
#if AF2OPM89_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 4 * 128) return;
  const int cb = idx >> 7;
  const int col = idx & 127;

  bool nf = false;
  float am = 0.f;
#pragma unroll 1
  for (int cl = 0; cl < 8; ++cl) {
    const int c = cb * 8 + cl;
#pragma unroll 1
    for (int e = 0; e < 32; ++e) {
      const float fv = __half2float(wOut[(size_t)(c * 32 + e) * 128 + col]);
      if (!isfinite(fv)) nf = true;
      else am = fmaxf(am, fabsf(fv));
    }
  }
  if (nf) {
    if (ovf) atomicExch(ovf, 1u);
    scW[cb * 128 + col] = qnanF();
#pragma unroll 1
    for (int sl = 0; sl < 4; ++sl) {
      const int slab = cb * 4 + sl;
      uint8_t* dst = w8 + ((size_t)slab * 128 + col) * 64;
#pragma unroll 1
      for (int k64 = 0; k64 < 64; ++k64) dst[k64] = 0x7Fu;
    }
    return;
  }
  const float sc = am * (1.f / 448.f);
  const float inv = (am > 1e-30f) ? (448.f / am) : 0.f;
  scW[cb * 128 + col] = sc;
#pragma unroll 1
  for (int sl = 0; sl < 4; ++sl) {
    const int slab = cb * 4 + sl;
    uint8_t* dst = w8 + ((size_t)slab * 128 + col) * 64;
#pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const int c = cb * 8 + sl * 2 + sub;
#pragma unroll 1
      for (int kp = 0; kp < 32; ++kp) {
        const int e = permE(kp);
        const float fv = __half2float(wOut[(size_t)(c * 32 + e) * 128 + col]);
        dst[sub * 32 + kp] = (uint8_t)__nv_cvt_float_to_fp8(fv * inv, __NV_SATFINITE, __NV_E4M3);
      }
    }
  }
#else
  (void)wOut; (void)w8; (void)scW; (void)ovf;
#endif
}

// ============================================================================
// 2A. Single-pass SMEM packer for S <= 512 (Sp in {128, 256, 384, 512}).
//     L layout (BI=8): rL = (ib * 4 + cb) * 64 + il * 8 + cl  (ib = tok>>3, il = tok&7)
//     R layout (BJ=4): rR = jb * 128 + jl * 32 + e            (jb = tok>>2, jl = tok&3)
// ============================================================================
static __global__ void __launch_bounds__(256)
opmPackLRSingleAdaK(const half* L, const half* R,
                    uint8_t* Lt8, float* scL,
                    uint8_t* Rt8, float* scR,
                    int n, int S, int Sp, int nI, int nJ, unsigned* ovf) {
#if AF2OPM89_DEV
  __shared__ __align__(16) half sm[512][40];
  const int tok = (int)blockIdx.x;
  const int side = (int)blockIdx.y;  // 0 = L, 1 = R
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int nk128 = Sp >> 7;  // 1..4

  if (side == 1 && tok >= nJ * 4) return;
  if (side == 0 && tok >= nI * 8) return;

  uint8_t* dst8 = (side == 0) ? Lt8 : Rt8;
  float* dstSc = (side == 0) ? scL : scR;
  const int ib = tok >> 3, il = tok & 7;
  const int jb = tok >> 2, jl = tok & 3;

  if (tok >= n) {
#pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
      const int ch = warp * 4 + ci;
      const size_t dstRow = (side == 0)
          ? (size_t)(ib * 4 + (ch >> 3)) * 64 + il * 8 + (ch & 7)
          : (size_t)jb * 128 + jl * 32 + ch;
      if (lane == 0) dstSc[dstRow] = 0.f;
      for (int kb = 0; kb < nk128; ++kb) {
        *reinterpret_cast<uint32_t*>(dst8 + dstRow * Sp + kb * 128 + lane * 4) = 0u;
      }
    }
    return;
  }

  const half* srcBase = (side == 0 ? L : R) + (size_t)tok * 32;
  const size_t sStride = (size_t)n * 32;
  const int totalU4 = Sp * 4;
  for (int idx = tid; idx < totalU4; idx += 256) {
    const int sr = idx >> 2, c8 = (idx & 3) * 8;
    const uint4 v = (sr < S) ? *reinterpret_cast<const uint4*>(srcBase + (size_t)sr * sStride + c8)
                             : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sm[sr][c8]) = v;
  }
  __syncthreads();

#pragma unroll
  for (int ci = 0; ci < 4; ++ci) {
    const int ch = warp * 4 + ci;
    bool nf = false;
    float am = 0.f;
    for (int kb = 0; kb < nk128; ++kb) {
      const int s = kb * 128 + lane * 4;
      const float f0 = __half2float(sm[s + 0][ch]);
      const float f1 = __half2float(sm[s + 1][ch]);
      const float f2 = __half2float(sm[s + 2][ch]);
      const float f3 = __half2float(sm[s + 3][ch]);
      nf |= !(isfinite(f0) && isfinite(f1) && isfinite(f2) && isfinite(f3));
      am = fmaxf(am, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    }
    const bool anyNf = __any_sync(~0u, nf);
    if (anyNf && lane == 0 && ovf) atomicExch(ovf, 1u);
    am = fmaxf(am, __shfl_xor_sync(~0u, am, 16));
    am = fmaxf(am, __shfl_xor_sync(~0u, am, 8));
    am = fmaxf(am, __shfl_xor_sync(~0u, am, 4));
    am = fmaxf(am, __shfl_xor_sync(~0u, am, 2));
    am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
    const float sc = anyNf ? qnanF() : (am * (1.f / 448.f));
    const float inv = (!anyNf && sc > 1e-30f) ? (1.f / sc) : 0.f;     // (as opmQuantTransLRAdaK's: 448 / am can round the other way)
    const size_t dstRow = (side == 0)
        ? (size_t)(ib * 4 + (ch >> 3)) * 64 + il * 8 + (ch & 7)
        : (size_t)jb * 128 + jl * 32 + ch;
    if (lane == 0) dstSc[dstRow] = sc;
    for (int kb = 0; kb < nk128; ++kb) {
      const int s = kb * 128 + lane * 4;
      const uint32_t q = anyNf ? 0x7F7F7F7Fu
                               : e4x4(__half2float(sm[s + 0][ch]) * inv,
                                      __half2float(sm[s + 1][ch]) * inv,
                                      __half2float(sm[s + 2][ch]) * inv,
                                      __half2float(sm[s + 3][ch]) * inv);
      *reinterpret_cast<uint32_t*>(dst8 + dstRow * Sp + kb * 128 + lane * 4) = q;
    }
  }
#else
  (void)L; (void)R; (void)Lt8; (void)scL; (void)Rt8; (void)scR;
  (void)n; (void)S; (void)Sp; (void)nI; (void)nJ; (void)ovf;
#endif
}

// ============================================================================
// 2B. Two-pass coalesced packer for S > 512 (e.g., Extra-MSA S = 5,120).
// ============================================================================
static __global__ void __launch_bounds__(256)
opmAmaxLRAdaK(const half* L, const half* R,
              float* scL, float* scR,
              int n, int S, int nI, int nJ, unsigned* ovf) {
#if AF2OPM89_DEV
  __shared__ float smAm[8][32];
  __shared__ uint32_t smNf[8][32];
  const int tok = (int)blockIdx.x;
  const int side = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, ch = tid & 31;

  if (side == 1 && tok >= nJ * 4) return;
  if (side == 0 && tok >= nI * 8) return;

  float* dstSc = (side == 0) ? scL : scR;
  const int ib = tok >> 3, il = tok & 7;
  const int jb = tok >> 2, jl = tok & 3;
  const size_t dstRow = (side == 0)
      ? (size_t)(ib * 4 + (ch >> 3)) * 64 + il * 8 + (ch & 7)
      : (size_t)jb * 128 + jl * 32 + ch;

  if (tok >= n) {
    if (warp == 0) dstSc[dstRow] = 0.f;
    return;
  }

  const half* base = (side == 0 ? L : R) + (size_t)tok * 32 + ch;
  const size_t stride = (size_t)n * 32;
  float am = 0.f;
  uint32_t nf = 0u;
  for (int s = warp; s < S; s += 8) {
    const float fv = __half2float(base[(size_t)s * stride]);
    if (!isfinite(fv)) nf = 1u;
    else am = fmaxf(am, fabsf(fv));
  }
  smAm[warp][ch] = am;
  smNf[warp][ch] = nf;
  __syncthreads();

  if (warp == 0) {
    float gAm = smAm[0][ch];
    uint32_t gNf = smNf[0][ch];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      gAm = fmaxf(gAm, smAm[w][ch]);
      gNf |= smNf[w][ch];
    }
    if (__any_sync(~0u, gNf != 0u) && ch == 0 && ovf) atomicExch(ovf, 1u);
    dstSc[dstRow] = gNf ? qnanF() : (gAm * (1.f / 448.f));
  }
#else
  (void)L; (void)R; (void)scL; (void)scR; (void)n; (void)S; (void)nI; (void)nJ; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256)
opmQuantTransLRAdaK(const half* L, const half* R,
                    const float* scL, const float* scR,
                    uint8_t* Lt8, uint8_t* Rt8,
                    int n, int S, int Sp, int nI, int nJ) {
#if AF2OPM89_DEV
  __shared__ __align__(16) half sm[2][128][40];
  const int tok = (int)blockIdx.x, kb = (int)blockIdx.y;
  const int s0 = kb * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int side = warp >> 2, wloc = warp & 3;
  const int ib = tok >> 3, il = tok & 7;
  const int jb = tok >> 2, jl = tok & 3;

  if (tok >= n) {
    if (side == 0 && ib < nI) {
#pragma unroll
      for (int c = wloc; c < 32; c += 4) {
        const size_t rL = (size_t)(ib * 4 + (c >> 3)) * 64 + il * 8 + (c & 7);
        *reinterpret_cast<uint32_t*>(Lt8 + rL * Sp + s0 + lane * 4) = 0u;
      }
    } else if (side == 1 && jb < nJ) {
#pragma unroll
      for (int e = wloc; e < 32; e += 4) {
        const size_t rR = (size_t)jb * 128 + jl * 32 + e;
        *reinterpret_cast<uint32_t*>(Rt8 + rR * Sp + s0 + lane * 4) = 0u;
      }
    }
    return;
  }

  const int ltid = tid & 127;
  const half* srcBase = (side == 0 ? L : R) + (size_t)tok * 32;
  const size_t sStride = (size_t)n * 32;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = ltid + i * 128;
    const int sr = idx >> 2, c8 = (idx & 3) * 8;
    const int s = s0 + sr;
    const uint4 v = (s < S) ? *reinterpret_cast<const uint4*>(srcBase + (size_t)s * sStride + c8)
                            : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sm[side][sr][c8]) = v;
  }
  __syncthreads();

#pragma unroll
  for (int ch = wloc; ch < 32; ch += 4) {
    const size_t dstRow = (side == 0)
        ? (size_t)(ib * 4 + (ch >> 3)) * 64 + il * 8 + (ch & 7)
        : (size_t)jb * 128 + jl * 32 + ch;
    const float sc = (side == 0) ? __ldg(scL + dstRow) : __ldg(scR + dstRow);
    const bool nf = !isfinite(sc);
    const float inv = (!nf && sc > 1e-30f) ? (1.f / sc) : 0.f;
    const uint32_t q = nf ? 0x7F7F7F7Fu
                          : e4x4(__half2float(sm[side][lane * 4 + 0][ch]) * inv,
                                 __half2float(sm[side][lane * 4 + 1][ch]) * inv,
                                 __half2float(sm[side][lane * 4 + 2][ch]) * inv,
                                 __half2float(sm[side][lane * 4 + 3][ch]) * inv);
    uint8_t* dst8 = (side == 0) ? Lt8 : Rt8;
    *reinterpret_cast<uint32_t*>(dst8 + dstRow * Sp + s0 + lane * 4) = q;
  }
#else
  (void)L; (void)R; (void)scL; (void)scR; (void)Lt8; (void)Rt8;
  (void)n; (void)S; (void)Sp; (void)nI; (void)nJ;
#endif
}

// ============================================================================
// 3. Single-Kernel Fused Ada FP8 OPM (BI=8, BJ=4, 32 pairs/CTA, 4 warps, 2 CTAs/SM, 39,680 B SMEM)
// ============================================================================
constexpr int ADA_ST_LR = 3, ADA_ST_W = 3;
constexpr int ADA_LR_A = 64 * 64, ADA_LR_B = 128 * 64, ADA_LR_STG = ADA_LR_A + ADA_LR_B;
constexpr int ADA_SLAB_P = 32 * 64;
constexpr int ADA_W_STG = 128 * 64;

[[maybe_unused]] constexpr size_t ADA_OFF_BIAS = 0;
[[maybe_unused]] constexpr size_t ADA_OFF_SCW  = 512;
[[maybe_unused]] constexpr size_t ADA_OFF_SCP  = 2560;
constexpr size_t ADA_OFF_BODY = 2816;
constexpr size_t ADA_OFF_W    = ADA_OFF_BODY + 4 * ADA_SLAB_P;
constexpr size_t ADA_END_P1   = ADA_OFF_BODY + ADA_ST_LR * ADA_LR_STG;
constexpr size_t ADA_END_P2   = ADA_OFF_W + ADA_ST_W * ADA_W_STG;
constexpr size_t ADA_END_EP   = ADA_OFF_BODY + 4 * 32 * 32 * sizeof(float);

static_assert(ADA_END_P1 == ADA_SMEM && ADA_END_P2 <= ADA_SMEM && ADA_END_EP <= ADA_SMEM &&
              ADA_SMEM * 2 <= 101376 && (ADA_OFF_BODY & 255) == 0 && (ADA_OFF_W & 255) == 0,
              "af2OpmFusedAdaK 2-CTA/SM smem layout");

template <class PT>
static __global__ void __launch_bounds__(128, 2)
af2OpmFusedAdaK(const uint8_t* Lt8, const uint8_t* Rt8,
                const float* scL, const float* scR,
                const uint8_t* w8, const float* scW,
                const float* bias, const float* norm, float invNorm,
                float* pair, int n, int Sp, int nI, int nJ, unsigned* ovf) {
#if AF2OPM89_DEV
  extern __shared__ __align__(256) uint8_t sg[];
  const uint32_t sb = su(sg);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  // L2 tile swizzle: grp * BI = 64 i-rows for S>2048 (10.5 MB L), 128 i-rows for S<=2048 (2.1 MB L)
  const int grp = (Sp > 2048) ? 8 : 16;
  const int lin = (int)blockIdx.x;
  const int grpTiles = grp * nJ;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int iStart = grpId * grp, iSpan = min(grp, nI - iStart);
  const int ib = iStart + (grpRem % iSpan), jb = grpRem / iSpan;
  const int i0 = ib * 8, j0 = jb * 4;
  const int nk = Sp >> 6;  // Sp / 64 (always >= 2)

  float* sBias = reinterpret_cast<float*>(sg + ADA_OFF_BIAS);
  float* sScW  = reinterpret_cast<float*>(sg + ADA_OFF_SCW);
  float* sScP  = reinterpret_cast<float*>(sg + ADA_OFF_SCP);
  sBias[tid] = __ldg(bias + tid);
#pragma unroll
  for (int cb = 0; cb < 4; ++cb) sScW[cb * 128 + tid] = __ldg(scW + cb * 128 + tid);
  __syncthreads();

  const int wmC = warp >> 1, wnC = warp & 1;  // Phase 1: 2 x 2 warps (64 x 128)
  const int wnY = warp;                       // Phase 2: 1 x 4 warps (32 x 128)

  float accY[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      accY[i][j][0] = accY[i][j][1] = accY[i][j][2] = accY[i][j][3] = 0.f;

  // Precompute constant 64B-swizzled ldmatrix base offsets ONCE (row += 16 preserves ((row >> 1) & 3)).
  auto off64A0 = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto off64B0 = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  const uint32_t p1OffA0 = off64A0(wmC * 32, 0), p1OffA1 = off64A0(wmC * 32, 1);
  const uint32_t p1OffB0 = off64B0(wnC * 64, 0), p1OffB1 = off64B0(wnC * 64, 1);
  const uint32_t p2OffA0 = off64A0(0, 0),        p2OffA1 = off64A0(0, 1);
  const uint32_t p2OffB0 = off64B0(wnY * 32, 0), p2OffB1 = off64B0(wnY * 32, 1);

  // Precomputed thread indices for 128-thread cp.async loads:
  //   A (64x64 = 4096 B): 2 uint4/thread (rows r0, r0+32)
  //   B/W (128x64 = 8192 B): 4 uint4/thread (rows r0, r0+32, r0+64, r0+96)
  // Note: +32 rows shifts ((row >> 1) & 3) by +16 == 0 (mod 4), so all 4 rows share the EXACT same swizzled col!
  const int ldR0 = tid >> 2;  // 0..31
  const int ldCh = tid & 3;   // 0..3
  const uint32_t dstOff0 = (uint32_t)(ldR0 * 64 + ((ldCh ^ ((ldR0 >> 1) & 3)) << 4));
  const int ldColBytes = ldCh * 16;

  const uint8_t* rBase0 = Rt8 + (size_t)(jb * 128 + ldR0 + 0)  * Sp + ldColBytes;
  const uint8_t* rBase1 = Rt8 + (size_t)(jb * 128 + ldR0 + 32) * Sp + ldColBytes;
  const uint8_t* rBase2 = Rt8 + (size_t)(jb * 128 + ldR0 + 64) * Sp + ldColBytes;
  const uint8_t* rBase3 = Rt8 + (size_t)(jb * 128 + ldR0 + 96) * Sp + ldColBytes;
  const uint32_t lrBase = sb + (uint32_t)ADA_OFF_BODY;
  const uint32_t lrEnd  = sb + (uint32_t)ADA_END_P1;

  auto issueLRPtr = [&](uint32_t stA, const uint8_t* l0, const uint8_t* l1,
                        const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3) {
    const uint32_t stB = stA + ADA_LR_A;
    cp16(stA + dstOff0,         l0);
    cp16(stA + dstOff0 + 2048u, l1);
    cp16(stB + dstOff0,         r0);
    cp16(stB + dstOff0 + 2048u, r1);
    cp16(stB + dstOff0 + 4096u, r2);
    cp16(stB + dstOff0 + 6144u, r3);
    cp_commit();
  };

  auto issueW = [&](int slot, int slabIdx) {
    const uint32_t stW = sb + (uint32_t)(ADA_OFF_W + slot * ADA_W_STG);
    const uint8_t* wSlab = w8 + (size_t)slabIdx * ADA_W_STG + (size_t)ldR0 * 64 + ldColBytes;
    cp16(stW + dstOff0,         wSlab + 0u);
    cp16(stW + dstOff0 + 2048u, wSlab + 2048u);
    cp16(stW + dstOff0 + 4096u, wSlab + 4096u);
    cp16(stW + dstOff0 + 6144u, wSlab + 6144u);
    cp_commit();
  };

  uint8_t* sP = sg + ADA_OFF_BODY;
  const int slP = g >> 1, k64P = (g & 1) * 32 + t * 8, chP = k64P >> 4, sub8P = k64P & 15;

  for (int cb = 0; cb < 4; ++cb) {
    // ------------------------------------------------------------------------
    // Phase 1: Contraction P_cb[64, 128] = Lt8[cb] @ Rt8^T (3-stage cp.async, 2 CTAs/SM)
    // ------------------------------------------------------------------------
    const int lRow0 = (ib * 4 + cb) * 64;
    const uint8_t* lCur0 = Lt8 + (size_t)(lRow0 + ldR0 + 0)  * Sp + ldColBytes;
    const uint8_t* lCur1 = Lt8 + (size_t)(lRow0 + ldR0 + 32) * Sp + ldColBytes;
    const uint8_t* rCur0 = rBase0;
    const uint8_t* rCur1 = rBase1;
    const uint8_t* rCur2 = rBase2;
    const uint8_t* rCur3 = rBase3;

    float accP[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        accP[i][j][0] = accP[i][j][1] = accP[i][j][2] = accP[i][j][3] = 0.f;

    issueLRPtr(lrBase, lCur0, lCur1, rCur0, rCur1, rCur2, rCur3);
    lCur0 += 64; lCur1 += 64; rCur0 += 64; rCur1 += 64; rCur2 += 64; rCur3 += 64;
    if (nk > 1) {
      issueLRPtr(lrBase + ADA_LR_STG, lCur0, lCur1, rCur0, rCur1, rCur2, rCur3);
      lCur0 += 64; lCur1 += 64; rCur0 += 64; rCur1 += 64; rCur2 += 64; rCur3 += 64;
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    uint32_t aCur = lrBase;
    uint32_t aNxt = lrBase + 2u * ADA_LR_STG;
    for (int ks = 0; ks < nk; ++ks) {
      if (ks + 2 < nk) {
        issueLRPtr(aNxt, lCur0, lCur1, rCur0, rCur1, rCur2, rCur3);
        lCur0 += 64; lCur1 += 64; rCur0 += 64; rCur1 += 64; rCur2 += 64; rCur3 += 64;
        aNxt += ADA_LR_STG;
        if (aNxt == lrEnd) aNxt = lrBase;
      }
      const uint32_t aT = aCur;
      const uint32_t bT = aCur + ADA_LR_A;
      aCur += ADA_LR_STG;
      if (aCur == lrEnd) aCur = lrBase;

      uint32_t aReg[2][2][4], bReg[2][8][2];
      const uint32_t bT0 = bT + p1OffB0, bT1 = bT + p1OffB1;
      const uint32_t aT0 = aT + p1OffA0, aT1 = aT + p1OffA1;
#pragma unroll
      for (int np = 0; np < 8; np += 2) {
        uint32_t r[4];
        ldsm4(r, bT0 + (uint32_t)(np * 512));
        bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1];
        bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
      }
      ldsm4(aReg[0][0], aT0);
      ldsm4(aReg[0][1], aT0 + 1024u);
#pragma unroll
      for (int np = 0; np < 8; np += 2) {
        uint32_t r[4];
        ldsm4(r, bT1 + (uint32_t)(np * 512));
        bReg[1][np][0] = r[0]; bReg[1][np][1] = r[1];
        bReg[1][np + 1][0] = r[2]; bReg[1][np + 1][1] = r[3];
      }
      ldsm4(aReg[1][0], aT1);
      ldsm4(aReg[1][1], aT1 + 1024u);

#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          mma8f(accP[mt][nt], aReg[0][mt], bReg[0][nt][0], bReg[0][nt][1]);
          mma8f(accP[mt][nt], aReg[1][mt], bReg[1][nt][0], bReg[1][nt][1]);
        }
      }

      if (ks + 1 < nk) {
        if (ks + 2 < nk) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();
      }
    }
    // Barrier before overlaying sP on top of sLR!
    __syncthreads();

    // ------------------------------------------------------------------------
    // Rescale accP by scL * scR, check pre-fmaxf !isfinite, quantize per-(pairId, cb) -> sP + sScP
    // ------------------------------------------------------------------------
    float sR[2][4][2];
#pragma unroll
    for (int jh = 0; jh < 2; ++jh) {
#pragma unroll
      for (int eh = 0; eh < 4; ++eh) {
        const int rIdx = jb * 128 + wnC * 64 + jh * 32 + eh * 8 + 2 * t;
        sR[jh][eh][0] = __ldg(scR + rIdx + 0);
        sR[jh][eh][1] = __ldg(scR + rIdx + 1);
      }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int iLoc = wmC * 4 + mt * 2 + sub;
        const bool iOk = (i0 + iLoc) < n;
        const float sL = __ldg(scL + lRow0 + wmC * 32 + mt * 16 + sub * 8 + g);
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
          const int jLoc = wnC * 2 + jh;
          const int pairId = iLoc * 4 + jLoc;  // 0..31
          const bool livePair = iOk && ((j0 + jLoc) < n);

          const float v0 = accP[mt][jh * 4 + 0][sub * 2 + 0] * (sL * sR[jh][0][0]);
          const float v1 = accP[mt][jh * 4 + 0][sub * 2 + 1] * (sL * sR[jh][0][1]);
          const float v2 = accP[mt][jh * 4 + 1][sub * 2 + 0] * (sL * sR[jh][1][0]);
          const float v3 = accP[mt][jh * 4 + 1][sub * 2 + 1] * (sL * sR[jh][1][1]);
          const float v4 = accP[mt][jh * 4 + 2][sub * 2 + 0] * (sL * sR[jh][2][0]);
          const float v5 = accP[mt][jh * 4 + 2][sub * 2 + 1] * (sL * sR[jh][2][1]);
          const float v6 = accP[mt][jh * 4 + 3][sub * 2 + 0] * (sL * sR[jh][3][0]);
          const float v7 = accP[mt][jh * 4 + 3][sub * 2 + 1] * (sL * sR[jh][3][1]);

          const bool nfP = livePair && !(isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3) &&
                                         isfinite(v4) && isfinite(v5) && isfinite(v6) && isfinite(v7));
          const bool anyNf = __any_sync(~0u, nfP);
          if (anyNf && lane == 0 && ovf) atomicExch(ovf, 1u);

          float m = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                          fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 16));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));

          const float scP = !livePair ? 0.f : (anyNf ? qnanF() : (m * (1.f / 448.f)));
          const float invP = (livePair && !anyNf && m > 1e-30f) ? (448.f / m) : 0.f;
          const uint2 q2 = !livePair ? make_uint2(0u, 0u)
                           : (anyNf ? make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu)
                                    : make_uint2(e4x4(v0 * invP, v1 * invP, v2 * invP, v3 * invP),
                                                 e4x4(v4 * invP, v5 * invP, v6 * invP, v7 * invP)));
          const int swOff = slP * ADA_SLAB_P + pairId * 64 + ((chP ^ ((pairId >> 1) & 3)) << 4) + sub8P;
          *reinterpret_cast<uint2*>(sP + swOff) = q2;
          if (lane == 0) sScP[pairId] = scP;
        }
      }
    }

    // Prefetch first 2 W_out slabs while syncing sP (sW does not overlap sP!)
    issueW(0, cb * 4 + 0);
    issueW(1, cb * 4 + 1);
    cp_wait<1>();
    __syncthreads();

    // ------------------------------------------------------------------------
    // Phase 2: Output Projection tmpY[32, 128] = sP[cb] @ W8[cb]^T (4 slabs, 3-stage cp.async)
    // ------------------------------------------------------------------------
    float tmpY[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        tmpY[i][j][0] = tmpY[i][j][1] = tmpY[i][j][2] = tmpY[i][j][3] = 0.f;

#pragma unroll
    for (int sl = 0; sl < 4; ++sl) {
      if (sl + 2 < 4) issueW((sl + 2) % ADA_ST_W, cb * 4 + sl + 2);
      const uint32_t pT = sb + (uint32_t)(ADA_OFF_BODY + sl * ADA_SLAB_P);
      const uint32_t wT = sb + (uint32_t)(ADA_OFF_W + (sl % ADA_ST_W) * ADA_W_STG);

      uint32_t pReg[2][2][4], wReg[2][4][2];
      const uint32_t wT0 = wT + p2OffB0, wT1 = wT + p2OffB1;
      const uint32_t pT0 = pT + p2OffA0, pT1 = pT + p2OffA1;
#pragma unroll
      for (int np = 0; np < 4; np += 2) {
        uint32_t r[4];
        ldsm4(r, wT0 + (uint32_t)(np * 512));
        wReg[0][np][0] = r[0]; wReg[0][np][1] = r[1];
        wReg[0][np + 1][0] = r[2]; wReg[0][np + 1][1] = r[3];
      }
      ldsm4(pReg[0][0], pT0);
      ldsm4(pReg[0][1], pT0 + 1024u);
#pragma unroll
      for (int np = 0; np < 4; np += 2) {
        uint32_t r[4];
        ldsm4(r, wT1 + (uint32_t)(np * 512));
        wReg[1][np][0] = r[0]; wReg[1][np][1] = r[1];
        wReg[1][np + 1][0] = r[2]; wReg[1][np + 1][1] = r[3];
      }
      ldsm4(pReg[1][0], pT1);
      ldsm4(pReg[1][1], pT1 + 1024u);

#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        mma8f(tmpY[0][nt], pReg[0][0], wReg[0][nt][0], wReg[0][nt][1]);
        mma8f(tmpY[0][nt], pReg[1][0], wReg[1][nt][0], wReg[1][nt][1]);
        mma8f(tmpY[1][nt], pReg[0][1], wReg[0][nt][0], wReg[0][nt][1]);
        mma8f(tmpY[1][nt], pReg[1][1], wReg[1][nt][0], wReg[1][nt][1]);
      }

      if (sl + 1 < 4) {
        if (sl + 2 < 4) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();
      }
    }

    // Accumulate rescaled tmpY into accY with per-(pair, cb) sScP and per-(col, cb) sScW
    const float sp0 = sScP[0 + g];
    const float sp1 = sScP[8 + g];
    const float sp2 = sScP[16 + g];
    const float sp3 = sScP[24 + g];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = wnY * 32 + nt * 8 + 2 * t;
      const float w0 = sScW[cb * 128 + c0 + 0];
      const float w1 = sScW[cb * 128 + c0 + 1];
      accY[0][nt][0] = fmaf(tmpY[0][nt][0], sp0 * w0, accY[0][nt][0]);
      accY[0][nt][1] = fmaf(tmpY[0][nt][1], sp0 * w1, accY[0][nt][1]);
      accY[0][nt][2] = fmaf(tmpY[0][nt][2], sp1 * w0, accY[0][nt][2]);
      accY[0][nt][3] = fmaf(tmpY[0][nt][3], sp1 * w1, accY[0][nt][3]);
      accY[1][nt][0] = fmaf(tmpY[1][nt][0], sp2 * w0, accY[1][nt][0]);
      accY[1][nt][1] = fmaf(tmpY[1][nt][1], sp2 * w1, accY[1][nt][1]);
      accY[1][nt][2] = fmaf(tmpY[1][nt][2], sp3 * w0, accY[1][nt][2]);
      accY[1][nt][3] = fmaf(tmpY[1][nt][3], sp3 * w1, accY[1][nt][3]);
    }

    if (cb < 3) __syncthreads();
  }

  // --------------------------------------------------------------------------
  // 4. Epilogue: XOR-swizzled SMEM staging + AF2 exact (b + a) / (1e-3f + norm) + pair RMW
  // --------------------------------------------------------------------------
  __syncthreads();
  constexpr int YLD = 32;
  float* Ys = reinterpret_cast<float*>(sg + ADA_OFF_BODY) + warp * 32 * YLD;
  const int c4 = (lane & 7) * 4;
  const int colBase = wnY * 32 + c4;
  const float4 b4 = *reinterpret_cast<const float4*>(sBias + colBase);
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int e8 = 0; e8 < 4; ++e8) {
      const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
      *reinterpret_cast<float2*>(Ys + (mt * 16 + g) * YLD + c)     = make_float2(accY[mt][e8][0], accY[mt][e8][1]);
      *reinterpret_cast<float2*>(Ys + (mt * 16 + g + 8) * YLD + c) = make_float2(accY[mt][e8][2], accY[mt][e8][3]);
    }
  }
  __syncwarp();

  bool bad = false;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rl = i * 4 + (lane >> 3);  // pairId in 0..31
    const int pi = i0 + (rl >> 2), pj = j0 + (rl & 3);
    if (pi < n && pj < n) {
      const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
      const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * YLD + clSw);
      const size_t ij = (size_t)pi * n + pj;
      float4 v;
      if (norm) {
        const float d = 1e-3f + __ldg(norm + ij);
        v = make_float4((b4.x + a4.x) / d, (b4.y + a4.y) / d, (b4.z + a4.z) / d, (b4.w + a4.w) / d);
      } else {
        v = make_float4((b4.x + a4.x) * invNorm, (b4.y + a4.y) * invNorm,
                        (b4.z + a4.z) * invNorm, (b4.w + a4.w) * invNorm);
      }
      bad |= !(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w));
      const size_t at = ij * 128 + colBase;
      if constexpr (std::is_same_v<PT, float>) {
        float4 p4 = *reinterpret_cast<const float4*>(pair + at);
        p4.x += v.x; p4.y += v.y; p4.z += v.z; p4.w += v.w;
        bad |= !(isfinite(p4.x) && isfinite(p4.y) && isfinite(p4.z) && isfinite(p4.w));
        *reinterpret_cast<float4*>(pair + at) = p4;
      } else {
        uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const B16*>(pair) + at);
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.y));
        const B162 nlo = __floats2bfloat162_rn(lo.x + v.x, lo.y + v.y);
        const B162 nhi = __floats2bfloat162_rn(hi.x + v.z, hi.y + v.w);
        memcpy(&w.x, &nlo, 4);
        memcpy(&w.y, &nhi, 4);
        *reinterpret_cast<uint2*>(reinterpret_cast<B16*>(pair) + at) = w;
        // Post-cast BF16 exponent check catches both NaN/Inf AND rounding-to-Inf ties.
        bad |= (((((w.x & 0x7f807f80u) + 0x00800080u) | ((w.y & 0x7f807f80u) + 0x00800080u)) & 0x80008000u) != 0);
      }
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)Lt8; (void)Rt8; (void)scL; (void)scR; (void)w8; (void)scW;
  (void)bias; (void)norm; (void)invNorm; (void)pair; (void)n; (void)Sp; (void)nI; (void)nJ; (void)ovf;
#endif
}

// ============================================================================
// Host TU Entry Points
// ============================================================================
#if LF_AF2_OPM_ADA_SM12
bool readySm12(int cc, int dev) {
  if ((cc != 120 && cc != 121) || cudaPeekAtLastError() != cudaSuccess) return false;
  int major, minor;
  if (!probeOk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev)) ||
      !probeOk(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev)) ||
      10 * major + minor != cc) return false;
  cudaFuncAttributes a{};
  if (!probeOk(cudaFuncGetAttributes(&a, af2Opm89ProbeK)) || a.maxThreadsPerBlock != 32) return false;
  auto native = [&](auto kernel, int threads) {
    return probeOk(cudaFuncGetAttributes(&a, kernel)) && a.binaryVersion == cc && a.ptxVersion == cc &&
           a.numRegs > 4 && a.maxThreadsPerBlock >= threads;
  };
  if (!native(quantOpmOutWAdaK, 256) || !native(opmPackLRSingleAdaK, 256) ||
      !native(opmAmaxLRAdaK, 256) || !native(opmQuantTransLRAdaK, 256) ||
      !native(af2OpmFusedAdaK<B16>, 128) || !native(af2OpmFusedAdaK<float>, 128)) return false;
  const auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
  return probeOk(cudaFuncSetAttribute(af2OpmFusedAdaK<B16>, attr, (int)ADA_SMEM)) &&
         probeOk(cudaFuncSetAttribute(af2OpmFusedAdaK<float>, attr, (int)ADA_SMEM));
}
#endif

bool ready() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, af2Opm89ProbeK) != cudaSuccess) { cudaGetLastError(); return false; }
  if (a.maxThreadsPerBlock != 32) return false;
  if (cudaFuncSetAttribute(af2OpmFusedAdaK<B16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ADA_SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(af2OpmFusedAdaK<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ADA_SMEM) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool packWOut(const half* wOut, uint8_t* w8, float* scW, PackedW& out, unsigned* ovf, cudaStream_t stream) {
  if (!wOut || !w8 || !scW) return false;
  if ((((uintptr_t)w8 | (uintptr_t)scW) & 15) != 0) return false;
  PackedW pw{};
  pw.w8 = w8;
  pw.scW = scW;
  pw.srcW = wOut;
  quantOpmOutWAdaK<<<(4 * 128 + 255) / 256, 256, 0, stream>>>(wOut, w8, scW, ovf);
  out = pw;
  return true;
}

bool run(bool pair16, const half* L, const half* R,
         uint8_t* Lt8, uint8_t* Rt8, float* scL, float* scR,
         const PackedW& pw, const float* bias, const float* norm, float* pair,
         int n, int S, unsigned* ovf, cudaStream_t stream) {
  if (!L || !R || !Lt8 || !Rt8 || !scL || !scR || !pw.w8 || !pw.scW || !bias || !pair || n < 1 || S < 1) return false;
  if ((((uintptr_t)L | (uintptr_t)R | (uintptr_t)Lt8 | (uintptr_t)Rt8 |
        (uintptr_t)scL | (uintptr_t)scR | (uintptr_t)bias) & 15) != 0) return false;
  if (((uintptr_t)pair & (pair16 ? 7 : 15)) != 0) return false;

  const int nI = (n + 7) / 8, nJ = (n + 3) / 4;
  const int Sp = (S + 127) & ~127;

  if (Sp <= 512) {
    opmPackLRSingleAdaK<<<dim3((unsigned)(nI * 8), 2u), 256, 0, stream>>>(
        L, R, Lt8, scL, Rt8, scR, n, S, Sp, nI, nJ, ovf);
  } else {
    opmAmaxLRAdaK<<<dim3((unsigned)(nI * 8), 2u), 256, 0, stream>>>(
        L, R, scL, scR, n, S, nI, nJ, ovf);
#if LF_AF2_OPM_ADA_SM12
    if (cudaPeekAtLastError() != cudaSuccess) return false;
#endif
    opmQuantTransLRAdaK<<<dim3((unsigned)(nI * 8), (unsigned)(Sp >> 7)), 256, 0, stream>>>(
        L, R, scL, scR, Lt8, Rt8, n, S, Sp, nI, nJ);
  }
#if LF_AF2_OPM_ADA_SM12
  if (cudaPeekAtLastError() != cudaSuccess) return false;
#endif

  const float invNorm = 1.f / (1e-3f + (float)S);
  const unsigned grid = (unsigned)(nI * nJ);
  if (pair16) {
    af2OpmFusedAdaK<B16><<<grid, 128, ADA_SMEM, stream>>>(
        Lt8, Rt8, scL, scR, pw.w8, pw.scW, bias, norm, invNorm, pair, n, Sp, nI, nJ, ovf);
  } else {
    af2OpmFusedAdaK<float><<<grid, 128, ADA_SMEM, stream>>>(
        Lt8, Rt8, scL, scR, pw.w8, pw.scW, bias, norm, invNorm, pair, n, Sp, nI, nJ, ovf);
  }
  return true;
}

}  // namespace af2opm89
#endif
