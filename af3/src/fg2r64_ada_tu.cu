// fg2r64_ada_tu.cu - 64-wide pair grid attention on Ada and selected Ampere targets.
// Disabled device targets emit stubs. Check the image before enabling a tier.
#include "fg2r64_ada.h"
#if LF_FG2R64_ADA
#include <algorithm>
#include <atomic>
#include <cmath>
#include <type_traits>

#ifndef LF_SPEC_RISE16
#define LF_SPEC_RISE16 4.f
#endif

namespace fg2r64_ada {
constexpr int F32W_WARPS = 4;
constexpr int F32W_MT = 2;
constexpr int F32W_BQ = 16 * F32W_MT * F32W_WARPS;                                   // 128
constexpr size_t F32W_STAGE = 2 * KV_BYTES + (size_t)F32W_BQ * BK * 2;               // 16,384 B
constexpr size_t F32W_SMEM = 2 * F32W_STAGE;                                         // 32,768 B (32 KB)
constexpr int F32W_MIN_N = 768;
static_assert(F32_SMEM == 40960 && (size_t)2 * (F32_SMEM + 1024) <= 102400, "F32 fits 2 CTAs/SM in 100 KB");
static_assert(F32W_SMEM == 32768 && (size_t)3 * (F32W_SMEM + 1024) <= 102400, "F32W fits 3 CTAs/SM in 100 KB");
static_assert(E8_SMEM == 49152 && (size_t)2 * (E8_SMEM + 1024) <= 102400, "E8 fits 2 CTAs/SM in 100 KB");
static_assert(A16_SMEM == 40960 && (size_t)2 * (A16_SMEM + 1024) <= 102400, "A16 fits 2 CTAs/SM in 100 KB");
static_assert((size_t)RR * F32_BQ * D * 2 <= F32_STAGE, "F32 Q and Gate fit in idle stage");
static_assert((size_t)F32_WARPS * RR * 16 * D * 2 <= F32_STAGE, "F32 epilogue fits idle stage");
static_assert((size_t)F32W_BQ * D * 2 <= F32W_STAGE, "F32W Q and Gate fit in idle stage");
static_assert((size_t)F32W_WARPS * 16 * D * 2 <= F32W_STAGE, "F32W epilogue fits idle stage");
static_assert((size_t)E8_WARPS * RR * 16 * D * 2 <= E8_SMEM, "E8 epilogue fits SMEM");
static_assert((size_t)RR * A16_BQ * D * 2 <= A16_STAGE, "A16 Q and Gate fit in idle stage");
static_assert((size_t)A16_WARPS * RR * 16 * D * 2 <= A16_STAGE, "A16 epilogue fits idle stage");

#define FG2R64_ADA_F32_ARCH(arch) \
  ((arch) == 890 || ((LF_FG2R64_ADA_SM8X & 1) && ((arch) == 860 || (arch) == 870)) || \
   ((LF_FG2R64_ADA_SM8X & 2) && (arch) == 800))

#if defined(__CUDA_ARCH__) && FG2R64_ADA_F32_ARCH(__CUDA_ARCH__)
#define FG2R64_ADA_DEV 1
#define FG2R64_ADA_MINB 2
#define FG2R64_ADA_MINB3 3
#else
#define FG2R64_ADA_DEV 0
#define FG2R64_ADA_MINB 1
#define FG2R64_ADA_MINB3 1
#endif

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define FG2R64_ADA_E8_CUDA_OK 1
#else
#define FG2R64_ADA_E8_CUDA_OK 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && LF_FG2R64_ADA_E8 && FG2R64_ADA_E8_CUDA_OK
#define FG2R64_ADA_E8_DEV 1
#else
#define FG2R64_ADA_E8_DEV 0
#endif

#if FG2R64_ADA_DEV
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) {
  __half2 h;
  asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u));
  return h;
}
__device__ __forceinline__ uint32_t asU32(__half2 h) {
  uint32_t u;
  asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h));
  return u;
}
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigmH(float x) { return __frcp_rn(1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ void cp16u(uint32_t d, const void* s, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4tu(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Bank-conflict-free 8-chunk XOR swizzle for D=64 K/V tiles (128 B/row, 0 padding)
__device__ __forceinline__ uint32_t kv64Off(int row, int c8) {
  return (uint32_t)((row << 7) | ((c8 ^ (row & 7)) << 4));
}
// Bank-conflict-free 4-chunk XOR swizzle for BK=32 Bias tiles (64 B/row, 0 padding)
__device__ __forceinline__ uint32_t b32Off(int row, int c8) {
  return (uint32_t)((row << 6) | ((c8 ^ ((row >> 1) & 3)) << 4));
}
#if FG2R64_ADA_E8_DEV
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return (uint32_t)r;
}
__device__ __forceinline__ void mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d[2];
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};"
               : "+f"(d0), "=f"(d[0]), "+f"(d2), "=f"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(d[0]), "f"(d[1]));
}
// Returns true iff either half in u is NaN, Inf, or has |x| > 448.0h (0x5F00 = max finite E4M3).
__device__ __forceinline__ bool e4m3ExceedsH2(uint32_t u) {
  return ((u & 0x7FFFu) > 0x5F00u) || (((u >> 16) & 0x7FFFu) > 0x5F00u);
}
#endif
#endif

// =========================================================================
// 1) Pure 16-bit D=64 Kernel (Exact FP32-PV or Optional A16-PV)
//    - Exact F32-PV: WARPS=4, MT=1, RR=2, BQ=64, 40 KB, 2 CTAs/SM = 16 w/SM, <= 128 regs, 0 spills
//    - Optional A16: WARPS=2, MT=2, RR=2, BQ=64, 40 KB, 2 CTAs/SM =  8 w/SM, <= 192 regs, 0 spills
// =========================================================================
template <class OT, bool HAS_QBIAS, int WARPS, int MT, bool A16>
__global__ void __launch_bounds__(WARPS * RR * 32, FG2R64_ADA_MINB)
fg2r64Ada16K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
             OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
             size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
             int sw, unsigned* __restrict__ pvOvf) {
#if FG2R64_ADA_DEV
  constexpr int BQ = 16 * MT * WARPS;
  constexpr int NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr size_t STAGE = (size_t)RR * 2 * KV_BYTES + (size_t)BQ * BK * 2;
  constexpr int KV_PER = 256 / NTR;
  constexpr int B_PER = (BQ * 4) / NT;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warpAll = tid >> 5;
  const int rg = warpAll / WARPS, warp = warpAll % WARPS;
  const int lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int tr = (warp << 5) | lane;

  const size_t perHead = (rowsTotal + RR - 1) / RR;
  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * perHead + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / perHead);
  size_t rl = (b % perHead) * RR + (size_t)rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const uint32_t kRgOff = (uint32_t)(rg * 2 * KV_BYTES);
  const uint32_t bStOff = (uint32_t)(RR * 2 * KV_BYTES);
  // Padded lanes and the last advance can run past the allocation. Keep element offsets until the copy.
  size_t kvCur[KV_PER];
  uint32_t kvSm[KV_PER];
  int kvJ[KV_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    const int u = k * NTR + tr, jj = u >> 3, c8 = u & 7;
    kvJ[k] = jj;
    kvSm[k] = kRgOff + kv64Off(jj, c8);
    kvCur[k] = (size_t)jj * posStride + Wd + c8 * 8;
  }
  size_t bCur[B_PER];
  uint32_t bSm[B_PER];
  int bC[B_PER];
  bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    const int u = k * NT + tid, qi = u >> 2, c8 = u & 3, i = q0 + qi;
    bRow[k] = (i < n);
    bC[k] = c8 * 8;
    bSm[k] = bStOff + b32Off(qi, c8);
    bCur[k] = (size_t)i * biasStride + c8 * 8;
  }
  const size_t kvStep = (size_t)BK * posStride;

  auto issueFast = [&](int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const uint32_t dst = stBase + kvSm[k];
      const half* src = base + kvCur[k];
      cp16u(dst, src, true);
      cp16u(dst + (uint32_t)KV_BYTES, src + Wd, true);
      kvCur[k] += kvStep;
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      cp16u(stBase + bSm[k], biasHead + (bRow[k] ? bCur[k] : 0), bRow[k]);
      bCur[k] += BK;
    }
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const bool ok = (j0 + kvJ[k] < n);
      const half* src = base + (ok ? kvCur[k] : 0);
      const uint32_t dst = stBase + kvSm[k];
      cp16u(dst, src, ok);
      cp16u(dst + (uint32_t)KV_BYTES, src + Wd, ok);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = bRow[k] && (j0 + bC[k] < n);
      cp16u(stBase + bSm[k], biasHead + (ok ? bCur[k] : 0), ok);
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = sb + (st ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
    constexpr int G_PER = (BQ * 8) / NTR;
#pragma unroll
    for (int k = 0; k < G_PER; ++k) {
      const int u = k * NTR + tr, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * D + c8 * 8) * 2),
            (i < n) ? (base + (size_t)i * posStride + 3 * Wd + c8 * 8) : base, i < n);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) issueFast(0);
  else issueLast(0, 0);

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][4][4];
  if constexpr (!HAS_QBIAS) {
    uint8_t* Qs = smem + STAGE + (size_t)rg * BQ * D * 2;
    const uint32_t qsBase = sb + (uint32_t)STAGE + (uint32_t)(rg * BQ * D * 2);
    constexpr int Q_PER = (BQ * 8) / NTR;
#pragma unroll
    for (int k = 0; k < Q_PER; ++k) {
      const int u = k * NTR + tr, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      *reinterpret_cast<uint4*>(Qs + kv64Off(qr, c8)) =
          (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + c8 * 8)
                  : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + (lane & 15);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        ldsm4u(qa[mt][ks], qsBase + kv64Off(qr, ks * 2 + (lane >> 4)));
#pragma unroll
        for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
      }
    }
  } else {
    const float qs = scale * LOG2E;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * qs, f.y * qs);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  using OA = std::conditional_t<A16, uint32_t, float>;
  OA o[MT][8][A16 ? 2 : 4] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
  uint32_t hm0[MT], hm1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    mxh[mt] = asH2(0xFC00FC00u);  // -Inf initial floor (replaced on tile == 0)
    hm0[mt] = hm1[mt] = 0xFC00FC00u;
  }
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16), h8 = __float2half2_rn(8.f);
  const int bRowL = (lane & 7) + ((lane >> 3) & 1) * 8, bCAdd = lane >> 4;
  const int kLane7 = lane & 7, kLaneC = lane >> 3;
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7), vCAdd = lane >> 4;

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + kRgOff, V = K + (uint32_t)KV_BYTES, B = stBase + bStOff;
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 16 * MT + mt * 16 + bRowL;
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + b32Off(brow, nt + bCAdd));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + kv64Off(kLane7, kLaneC));
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int cur = s & 1, nt = s >> 1, k2 = s & 1;
      if (s + 1 < 8) ldsm4u(kb[cur ^ 1], K + kv64Off(((s + 1) >> 1) * 8 + kLane7, ((s + 1) & 1) * 4 + kLaneC));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][2 * k2],     kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][2 * k2 + 1], kb[cur][2], kb[cur][3]);
      }
    }
    // Mask tail keys j >= n to exact -Inf AFTER QK^T so masked keys stay -Inf even if Q holds Inf.
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = 0xFC00FC00u;
            sh[mt][nt][1] = 0xFC00FC00u;
          } else if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + kv64Off(vRowL, vCAdd));

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = __hmax2_nan(__hmax2_nan(asH2(sh[mt][0][0]), asH2(sh[mt][1][0])),
                               __hmax2_nan(asH2(sh[mt][2][0]), asH2(sh[mt][3][0])));
      __half2 x1 = __hmax2_nan(__hmax2_nan(asH2(sh[mt][0][1]), asH2(sh[mt][1][1])),
                               __hmax2_nan(asH2(sh[mt][2][1]), asH2(sh[mt][3][1])));
      bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                 asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgtu2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
    }
    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2_nan(mxh[mt], asH2(m));
        if (!isFirst) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const float2 cf = __half22float2(asH2(sc2));
          if constexpr (A16) {
            const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u));
            const __half2 hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
            for (int et = 0; et < 8; ++et) {
              o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0));
              o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1));
            }
          } else {
#pragma unroll
            for (int et = 0; et < 8; ++et) {
              o[mt][et][0] *= cf.x; o[mt][et][1] *= cf.x;
              o[mt][et][2] *= cf.y; o[mt][et][3] *= cf.y;
            }
          }
          lsum0[mt] *= cf.x;
          lsum2[mt] *= cf.y;
        }
        mxh[mt] = nm;
        const uint32_t nmu = asU32(nm);
        hm0[mt] = __byte_perm(nmu, nmu, 0x1010u);
        hm1[mt] = __byte_perm(nmu, nmu, 0x3232u);
      }
    }

    uint32_t lshTile[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        if constexpr (A16) {
          pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     asH2(hm0[mt])), h8)));
          pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     asH2(hm1[mt])), h8)));
          pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), asH2(hm0[mt])), h8)));
          pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), asH2(hm1[mt])), h8)));
        } else {
          pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]),     asH2(hm0[mt]))));
          pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]),     asH2(hm1[mt]))));
          pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), asH2(hm0[mt]))));
          pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), asH2(hm1[mt]))));
        }
      }
#pragma unroll
      for (int et = 0; et < 8; et += 2) {
        const int cur = (t * 4 + (et >> 1)) & 1;
        if (et + 2 < 8) ldsm4tu(vb[cur ^ 1], V + kv64Off(t * 16 + vRowL, et + 2 + vCAdd));
        else if (t + 1 < 2) ldsm4tu(vb[cur ^ 1], V + kv64Off((t + 1) * 16 + vRowL, vCAdd));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          if constexpr (A16) {
            mma16816h(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
            mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
          } else {
            mma16816f(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
            mma16816f(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        lshTile[mt][0] = asU32(__hadd2(asH2(lshTile[mt][0]), __hadd2(asH2(pa[mt][0]), asH2(pa[mt][2]))));
        lshTile[mt][1] = asU32(__hadd2(asH2(lshTile[mt][1]), __hadd2(asH2(pa[mt][1]), asH2(pa[mt][3]))));
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 f0 = __half22float2(asH2(lshTile[mt][0]));
      const float2 f1 = __half22float2(asH2(lshTile[mt][1]));
      lsum0[mt] += f0.x + f0.y;
      lsum2[mt] += f1.x + f1.y;
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) issueFast(st ^ 1);
    else issueLast((tile + 1) * BK, st ^ 1);
    if (warpLive) computeTile(st, tile == 0, false, 0);
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>();
    __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) computeTile(st, last == 0, (tiles * BK > n), last * BK);
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive || !live) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE) + (size_t)rg * BQ * D;
  uint8_t* Os = smem + (size_t)((tiles - 1) & 1) * STAGE + (size_t)warpAll * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  bool bad = false;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float s0 = lsum0[mt], s1 = lsum2[mt];
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    const float inv0 = 1.f / s0, inv1 = 1.f / s1;
    const int r0 = warp * 16 * MT + mt * 16 + g, r1 = r0 + 8;
    const int i0 = q0 + r0, i1 = q0 + r1;
    if constexpr (A16) {
      if (i0 < n) bad |= !isfinite(s0) || !(s0 > 0.f);
      if (i1 < n) bad |= !isfinite(s1) || !(s1 > 0.f);
    }
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int e = et * 8 + tig * 2;
      float f0x, f0y, f1x, f1y;
      if constexpr (A16) {
        const float2 f0 = __half22float2(asH2(o[mt][et][0]));
        const float2 f1 = __half22float2(asH2(o[mt][et][1]));
        f0x = f0.x; f0y = f0.y; f1x = f1.x; f1y = f1.y;
      } else {
        f0x = o[mt][et][0]; f0y = o[mt][et][1];
        f1x = o[mt][et][2]; f1y = o[mt][et][3];
      }
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      const float y00 = f0x * inv0 * sigmH(a.x), y01 = f0y * inv0 * sigmH(a.y);
      const float y10 = f1x * inv1 * sigmH(b2.x), y11 = f1y * inv1 * sigmH(b2.y);
      if constexpr (A16) {
        if (i0 < n) bad |= !(fabsf(y00) < 65520.f) || !(fabsf(y01) < 65520.f);
        if (i1 < n) bad |= !(fabsf(y10) < 65520.f) || !(fabsf(y11) < 65520.f);
      }
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) = cv(y00, y01);
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) = cv(y10, y11);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 128; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
    }
    __syncwarp();
  }
  if constexpr (A16) {
    if (__any_sync(~0u, bad) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw; (void)pvOvf;
#endif
}

// =========================================================================
// 1b) Wide Exact FP32-PV D=64 Kernel (n >= 768: WARPS=4, MT=2, RR=1, BQ=128, BK=32)
//     32 KB SMEM -> 3 CTAs/SM (12 warps/SM = 1.5x stock <4,32,2,1> occupancy),
//     <= 168 regs, 0 B spills, 2x K/V reuse vs BQ=64, zero-pad XOR swizzle, HADD2 lsum.
// =========================================================================
template <class OT, bool HAS_QBIAS>
__global__ void __launch_bounds__(F32W_WARPS * 32, FG2R64_ADA_MINB3)
fg2r64AdaF32WideK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                  OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                  size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                  int sw) {
#if FG2R64_ADA_DEV
  constexpr int WARPS = F32W_WARPS, MT = F32W_MT, BQ = F32W_BQ;
  constexpr int NT = WARPS * 32;            // 128
  constexpr size_t STAGE = F32W_STAGE;      // 16,384 B -> 2 stages = 32 KB (3 CTAs/SM)
  constexpr int KV_PER = 256 / NT;          // 2
  constexpr int B_PER = (BQ * 4) / NT;      // 4
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = rowsTotal * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = rowsTotal - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * rowsTotal + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * rowsTotal + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / rowsTotal);
  const size_t rl = b % rowsTotal;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const uint32_t bStOff = (uint32_t)(2 * KV_BYTES);
  const uint32_t kvSm0 = kv64Off(tid >> 3, tid & 7);
  // Advance element offsets, including for the lanes masked out on the last tile.
  size_t kvCur0 = (size_t)(tid >> 3) * posStride + Wd + (tid & 7) * 8;
  const size_t kvHalfStep = (size_t)16 * posStride;
  const uint32_t bSm0 = bStOff + b32Off(tid >> 2, tid & 3);
  size_t bCur0 = (size_t)(q0 + (tid >> 2)) * biasStride + (tid & 3) * 8;
  const size_t bSliceStep = (size_t)32 * biasStride;
  uint32_t bRowMask = 0u;
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    if (q0 + (tid >> 2) + k * 32 < n) bRowMask |= (1u << k);
  }
  const size_t kvStep = (size_t)BK * posStride;

  auto issueFast = [&](int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const half* src = base + (kvCur0 + (size_t)k * kvHalfStep);
      const uint32_t dst = stBase + kvSm0 + (uint32_t)(k * 2048);
      cp16u(dst, src, true);
      cp16u(dst + (uint32_t)KV_BYTES, src + Wd, true);
    }
    kvCur0 += kvStep;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = (bRowMask >> k) & 1u;
      cp16u(stBase + bSm0 + (uint32_t)(k * 2048), biasHead + (ok ? bCur0 + (size_t)k * bSliceStep : 0), ok);
    }
    bCur0 += BK;
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const int jj0 = tid >> 3;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const bool ok = (j0 + jj0 + k * 16 < n);
      const half* src = base + (ok ? kvCur0 + (size_t)k * kvHalfStep : 0);
      const uint32_t dst = stBase + kvSm0 + (uint32_t)(k * 2048);
      cp16u(dst, src, ok);
      cp16u(dst + (uint32_t)KV_BYTES, src + Wd, ok);
    }
    const int bc = (tid & 3) * 8;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = (((bRowMask >> k) & 1u) != 0u) && (j0 + bc < n);
      cp16u(stBase + bSm0 + (uint32_t)(k * 2048), biasHead + (ok ? bCur0 + (size_t)k * bSliceStep : 0), ok);
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int u = k * NT + tid, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * D + c8 * 8) * 2),
            (i < n) ? (base + (size_t)i * posStride + 3 * Wd + c8 * 8) : base, i < n);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) issueFast(0);
  else issueLast(0, 0);

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][4][4];
  if constexpr (!HAS_QBIAS) {
    uint8_t* Qs = smem + STAGE;
    const uint32_t qsBase = sb + (uint32_t)STAGE;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int u = k * NT + tid, qr = u >> 3, c8 = u & 7, i = q0 + qr;
      *reinterpret_cast<uint4*>(Qs + kv64Off(qr, c8)) =
          (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + c8 * 8)
                  : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + (lane & 15);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        ldsm4u(qa[mt][ks], qsBase + kv64Off(qr, ks * 2 + (lane >> 4)));
#pragma unroll
        for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
      }
    }
  } else {
    const float qs = scale * LOG2E;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * qs, f.y * qs);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  float o[MT][8][4] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xFC00FC00u);
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16);
  const uint32_t bOff0 = b32Off(warp * 16 * MT + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);
  const uint32_t kOff0 = kv64Off(lane & 7, lane >> 3);
  const uint32_t vOff0 = kv64Off(((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase, V = K + (uint32_t)KV_BYTES, B = stBase + bStOff;
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + ((bOff0 ^ (uint32_t)(nt << 4)) + (uint32_t)(mt * 1024)));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + kOff0);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int cur = s & 1, nt = s >> 1, k2 = s & 1;
      if (s + 1 < 8) ldsm4u(kb[cur ^ 1], K + ((kOff0 ^ (uint32_t)(((s + 1) & 1) << 6)) + (uint32_t)(((s + 1) >> 1) * 1024)));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][2 * k2],     kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][2 * k2 + 1], kb[cur][2], kb[cur][3]);
      }
    }
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = 0xFC00FC00u;
            sh[mt][nt][1] = 0xFC00FC00u;
          } else if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + vOff0);
    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = __hmax2_nan(__hmax2_nan(asH2(sh[mt][0][0]), asH2(sh[mt][1][0])),
                               __hmax2_nan(asH2(sh[mt][2][0]), asH2(sh[mt][3][0])));
      __half2 x1 = __hmax2_nan(__hmax2_nan(asH2(sh[mt][0][1]), asH2(sh[mt][1][1])),
                               __hmax2_nan(asH2(sh[mt][2][1]), asH2(sh[mt][3][1])));
      bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                 asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgtu2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
    }
    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2_nan(mxh[mt], asH2(m));
        if (!isFirst) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const float2 cf = __half22float2(asH2(sc2));
#pragma unroll
          for (int et = 0; et < 8; ++et) {
            o[mt][et][0] *= cf.x; o[mt][et][1] *= cf.x;
            o[mt][et][2] *= cf.y; o[mt][et][3] *= cf.y;
          }
          lsum0[mt] *= cf.x;
          lsum2[mt] *= cf.y;
        }
        mxh[mt] = nm;
      }
    }
    uint32_t lsh[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t nmu = asU32(mxh[mt]);
        const __half2 hm0 = asH2(__byte_perm(nmu, nmu, 0x1010u));
        const __half2 hm1 = asH2(__byte_perm(nmu, nmu, 0x3232u));
        pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]),     hm0)));
        pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]),     hm1)));
        pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hm0)));
        pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hm1)));
      }
#pragma unroll
      for (int et = 0; et < 8; et += 2) {
        const int cur = (t * 4 + (et >> 1)) & 1;
        if (et + 2 < 8) ldsm4tu(vb[cur ^ 1], V + ((vOff0 ^ (uint32_t)((et + 2) << 4)) + (uint32_t)(t * 2048)));
        else if (t + 1 < 2) ldsm4tu(vb[cur ^ 1], V + (vOff0 + 2048u));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816f(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
          mma16816f(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        lsh[mt][0] = asU32(__hadd2(asH2(lsh[mt][0]), __hadd2(asH2(pa[mt][0]), asH2(pa[mt][2]))));
        lsh[mt][1] = asU32(__hadd2(asH2(lsh[mt][1]), __hadd2(asH2(pa[mt][1]), asH2(pa[mt][3]))));
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 f0 = __half22float2(asH2(lsh[mt][0]));
      const float2 f1 = __half22float2(asH2(lsh[mt][1]));
      lsum0[mt] += f0.x + f0.y;
      lsum2[mt] += f1.x + f1.y;
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) issueFast(st ^ 1);
    else issueLast((tile + 1) * BK, st ^ 1);
    if (warpLive) computeTile(st, tile == 0, false, 0);
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>();
    __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) computeTile(st, last == 0, (tiles * BK > n), last * BK);
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE);
  uint8_t* Os = smem + (size_t)((tiles - 1) & 1) * STAGE + (size_t)warp * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float s0 = lsum0[mt], s1 = lsum2[mt];
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    const float inv0 = 1.f / s0, inv1 = 1.f / s1;
    const int r0 = warp * 16 * MT + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][0] * inv0 * sigmH(a.x), o[mt][et][1] * inv0 * sigmH(a.y));
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) =
          cv(o[mt][et][2] * inv1 * sigmH(b2.x), o[mt][et][3] * inv1 * sigmH(b2.y));
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 128; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}

// =========================================================================
// 2) On-the-fly E4M3 + FP16-PV D=64 Kernel (--fp8 --approx, non-confidence, n >= 577)
//    WARPS=4, MT=2, RR=2, BQ=128, BK=32, 48 KB SMEM -> 2 CTAs/SM (16 warps/SM), <= 128 regs, 0 spills.
//    - Running pointers + peeled last tile (issueFast/issueLast)
//    - Pure half2 max (__hmax2_nan + __hgtu2) + 2-step (sh - hm) + 2.0h KITE-safe shift
//    - Pre-saturation E4M3 range/nonfinite guard on Q, K, and V (|x| <= 448.0) -> pvOvf
//    - Active |o| > 8192 post-tile rescale guard + epilogue finite/range guard -> pvOvf
// =========================================================================
template <class OT, bool HAS_QBIAS>
__global__ void __launch_bounds__(E8_WARPS * RR * 32, FG2R64_ADA_MINB)
fg2r64AdaE8hK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
              OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
              size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
              int sw, unsigned* __restrict__ pvOvf) {
#if FG2R64_ADA_E8_DEV
  constexpr int WARPS = E8_WARPS, MT = E8_MT, BQ = E8_BQ;
  constexpr int NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr size_t STAGE = E8_STAGE;
  constexpr int KV_PER = 256 / NTR;  // 2
  constexpr int B_PER = (BQ * 4) / NT;  // 2
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warpAll = tid >> 5;
  const int rg = warpAll >> 2, warp = warpAll & 3;
  const int lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int tr = (warp << 5) | lane;

  const size_t perHead = (rowsTotal + RR - 1) / RR;
  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * perHead + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / perHead);
  size_t rl = (b % perHead) * RR + (size_t)rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const uint32_t kRgOff = (uint32_t)(rg * 2 * KV_BYTES);
  const uint32_t bStOff = (uint32_t)(RR * 2 * KV_BYTES);
  const uint32_t kvSm0 = kRgOff + kv64Off(tr >> 3, tr & 7);
  const half* kvCur[KV_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    const int u = k * NTR + tr, jj = u >> 3, c8 = u & 7;
    kvCur[k] = base + (size_t)jj * posStride + Wd + c8 * 8;
  }
  const uint32_t bSm0 = bStOff + b32Off(tid >> 2, tid & 3);
  const half* bCur[B_PER];
  uint32_t bRowMask = 0u;
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    const int u = k * NT + tid, qi = u >> 2, c8 = u & 3, i = q0 + qi;
    const bool ok = (i < n);
    if (ok) bRowMask |= (1u << k);
    bCur[k] = biasHead + (size_t)(ok ? i : 0) * biasStride + c8 * 8;
  }
  const size_t kvStep = (size_t)BK * posStride;

  auto issueFast = [&](int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const uint32_t dst = stBase + kvSm0 + (uint32_t)(k * 2048);
      cp16u(dst, kvCur[k], true);
      cp16u(dst + (uint32_t)KV_BYTES, kvCur[k] + Wd, true);
      kvCur[k] += kvStep;
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = (bRowMask >> k) & 1u;
      cp16u(stBase + bSm0 + (uint32_t)(k * 4096), ok ? bCur[k] : biasHead, ok);
      bCur[k] += BK;
    }
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const int jj0 = tr >> 3;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const bool ok = (j0 + jj0 + k * 16 < n);
      const half* src = ok ? kvCur[k] : base;
      const uint32_t dst = stBase + kvSm0 + (uint32_t)(k * 2048);
      cp16u(dst, src, ok);
      cp16u(dst + (uint32_t)KV_BYTES, src + Wd, ok);
    }
    const int bc = (tid & 3) * 8;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = (((bRowMask >> k) & 1u) != 0u) && (j0 + bc < n);
      cp16u(stBase + bSm0 + (uint32_t)(k * 4096), ok ? bCur[k] : biasHead, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) issueFast(0);
  else issueLast(0, 0);

  const bool warpLive = q0 + warp * 16 * MT < n;
  const bool fullQ = (q0 + BQ <= n);
  uint32_t oob = 0u;  // sticky trap bit: Q/K/V > 448, nonfinite, checkHi ULP loss, or epilogue ovf
  uint32_t qa[MT][2][4];
  {
    const float qs = scale * LOG2E;
    auto q4p = [&](int i, int e0) -> uint32_t {
      if (i >= n) return 0u;
      float2 f0 = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e0));
      float2 f1 = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e0 + 8));
      if constexpr (HAS_QBIAS) {
        f0.x += qBias[h * D + e0];     f0.y += qBias[h * D + e0 + 1];
        f1.x += qBias[h * D + e0 + 8]; f1.y += qBias[h * D + e0 + 9];
      }
      const float a0 = f0.x * qs, a1 = f0.y * qs, b0 = f1.x * qs, b1 = f1.y * qs;
      // Pre-saturation E4M3 guard: !(fabsf(x) <= 448.f) catches |x| > 448, Inf, and NaN.
      if (!(fabsf(a0) <= 448.f) || !(fabsf(a1) <= 448.f) ||
          !(fabsf(b0) <= 448.f) || !(fabsf(b1) <= 448.f)) oob = 1u;
      return e4m3x2(pack2(a0, a1)) | (e4m3x2(pack2(b0, b1)) << 16);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        const int e = k2 * 32 + tig * 2;
        qa[mt][k2][0] = q4p(i0, e);      qa[mt][k2][1] = q4p(i1, e);
        qa[mt][k2][2] = q4p(i0, e + 16); qa[mt][k2][3] = q4p(i1, e + 16);
      }
    }
  }

  uint32_t o[MT][8][2] = {};
  __half2 mxh[MT];
  float lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xFC00FC00u);
  const __half2 hHalf = __float2half2_rn(0.5f), h2 = __float2half2_rn(2.f);
  const uint32_t bOff0 = b32Off(warp * 16 * MT + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);
  const uint32_t kOff0 = kv64Off(lane & 7, lane >> 3);
  const uint32_t vOff0 = kv64Off(((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0, bool checkHi) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + kRgOff, V = K + (uint32_t)KV_BYTES, B = stBase + bStOff;
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + ((bOff0 ^ (uint32_t)(nt << 4)) + (uint32_t)(mt * 1024)));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + kOff0);
    {
      uint32_t kMax = 0u;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int cur = s & 1, nt = s >> 1, k2 = s & 1;
        if (s + 1 < 8) ldsm4u(kb[cur ^ 1], K + ((kOff0 ^ (uint32_t)(((s + 1) & 1) << 6)) + (uint32_t)(((s + 1) >> 1) * 1024)));
        if (fullQ ? ((s & 3) == warp) : (warp == 0)) {
          kMax = asU32(__hmax2_nan(asH2(kMax), __hmax2_nan(__hmax2_nan(asH2(kb[cur][0] & 0x7FFF7FFFu), asH2(kb[cur][1] & 0x7FFF7FFFu)),
                                                           __hmax2_nan(asH2(kb[cur][2] & 0x7FFF7FFFu), asH2(kb[cur][3] & 0x7FFF7FFFu)))));
        }
        const uint32_t k80 = e4m3x2(kb[cur][0]) | (e4m3x2(kb[cur][1]) << 16);
        const uint32_t k81 = e4m3x2(kb[cur][2]) | (e4m3x2(kb[cur][3]) << 16);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma8h(sh[mt][nt], qa[mt][k2], k80, k81);
      }
      if (e4m3ExceedsH2(kMax)) oob = 1u;
    }
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = 0xFC00FC00u;
            sh[mt][nt][1] = 0xFC00FC00u;
          } else if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
    }
    uint32_t v0[4], v1[4];
    ldsm4tu(v0, V + vOff0);
    ldsm4tu(v1, V + (vOff0 + 2048u));

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = __hmax2_nan(__hmax2_nan(asH2(sh[mt][0][0]), asH2(sh[mt][1][0])),
                               __hmax2_nan(asH2(sh[mt][2][0]), asH2(sh[mt][3][0])));
      __half2 x1 = __hmax2_nan(__hmax2_nan(asH2(sh[mt][0][1]), asH2(sh[mt][1][1])),
                               __hmax2_nan(asH2(sh[mt][2][1]), asH2(sh[mt][3][1])));
      bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                 asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgtu2(__hsub2(asH2(bm[mt]), mxh[mt]), hHalf));
    }
    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2_nan(mxh[mt], asH2(m));
        if (!isFirst) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 8; ++et) {
            o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0));
            o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1));
          }
          const float2 cf = __half22float2(asH2(sc2));
          lsum0[mt] *= cf.x;
          lsum2[mt] *= cf.y;
        }
        mxh[mt] = nm;
      }
    }

    uint32_t pa[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint32_t nmu = asU32(mxh[mt]);
      const __half2 hm0 = asH2(__byte_perm(nmu, nmu, 0x1010u));
      const __half2 hm1 = asH2(__byte_perm(nmu, nmu, 0x3232u));
      auto e = [&](int nt, int hr) {
        // 2-step (sh - hm) + 2.0h preserves exact shift even at large finite biases (+16384 / +65504).
        return e4m3x2(ex2h2(asU32(__hadd2(__hsub2(asH2(sh[mt][nt][hr]), hr ? hm1 : hm0), h2))));
      };
      pa[mt][0] = e(0, 0) | (e(1, 0) << 16);
      pa[mt][1] = e(0, 1) | (e(1, 1) << 16);
      pa[mt][2] = e(2, 0) | (e(3, 0) << 16);
      pa[mt][3] = e(2, 1) | (e(3, 1) << 16);
      mma8f_lsum(lsum0[mt], lsum2[mt], pa[mt], 0x38383838u, 0x38383838u);
    }

    {
      uint32_t vMax = 0u;
#pragma unroll
      for (int et = 0; et < 8; et += 2) {
        if (fullQ ? ((et >> 1) == warp) : (warp == 0)) {
          vMax = asU32(__hmax2_nan(asH2(vMax), __hmax2_nan(__hmax2_nan(asH2(v0[0] & 0x7FFF7FFFu), asH2(v0[1] & 0x7FFF7FFFu)),
                                                           __hmax2_nan(asH2(v0[2] & 0x7FFF7FFFu), asH2(v0[3] & 0x7FFF7FFFu)))));
          vMax = asU32(__hmax2_nan(asH2(vMax), __hmax2_nan(__hmax2_nan(asH2(v1[0] & 0x7FFF7FFFu), asH2(v1[1] & 0x7FFF7FFFu)),
                                                           __hmax2_nan(asH2(v1[2] & 0x7FFF7FFFu), asH2(v1[3] & 0x7FFF7FFFu)))));
        }
        const uint32_t b00 = e4m3x2(v0[0]) | (e4m3x2(v0[1]) << 16);
        const uint32_t b01 = e4m3x2(v1[0]) | (e4m3x2(v1[1]) << 16);
        const uint32_t b10 = e4m3x2(v0[2]) | (e4m3x2(v0[3]) << 16);
        const uint32_t b11 = e4m3x2(v1[2]) | (e4m3x2(v1[3]) << 16);
        if (et + 2 < 8) {
          const uint32_t vOffN = vOff0 ^ (uint32_t)((et + 2) << 4);
          ldsm4tu(v0, V + vOffN);
          ldsm4tu(v1, V + (vOffN + 2048u));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma8h(o[mt][et],     pa[mt], b00, b01);
          mma8h(o[mt][et + 1], pa[mt], b10, b11);
        }
      }
      if (e4m3ExceedsH2(vMax)) oob = 1u;
    }

    if (checkHi) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t om0 = o[mt][0][0] & 0x7FFF7FFFu, om1 = o[mt][0][1] & 0x7FFF7FFFu;
#pragma unroll
        for (int et = 1; et < 8; ++et) {
          om0 = asU32(__hmax2(asH2(om0), asH2(o[mt][et][0] & 0x7FFF7FFFu)));
          om1 = asU32(__hmax2(asH2(om1), asH2(o[mt][et][1] & 0x7FFF7FFFu)));
        }
        const bool hi0 = ((om0 & 0x7FFFu) > 0x7000u) | ((om0 >> 16) > 0x7000u);
        const bool hi1 = ((om1 & 0x7FFFu) > 0x7000u) | ((om1 >> 16) > 0x7000u);
        if (__any_sync(~0u, hi0 || hi1)) {
          uint32_t f0 = hi0 ? 1u : 0u, f1 = hi1 ? 1u : 0u;
          f0 |= __shfl_xor_sync(~0u, f0, 1); f0 |= __shfl_xor_sync(~0u, f0, 2);
          f1 |= __shfl_xor_sync(~0u, f1, 1); f1 |= __shfl_xor_sync(~0u, f1, 2);
          const float2 oldM = __half22float2(mxh[mt]);
          const __half2 nm = __floats2half2_rn(oldM.x + (f0 ? 2.f : 0.f), oldM.y + (f1 ? 2.f : 0.f));
          if (f0) {
            const float dx = __low2float(nm) - oldM.x;
            if (!(dx > 0.f && isfinite(dx))) oob = 1u;
            else {
              const float sc = exp2f(-dx);
              const __half2 q = __float2half2_rn(sc);
              lsum0[mt] *= sc;
#pragma unroll
              for (int et = 0; et < 8; ++et) o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), q));
            }
          }
          if (f1) {
            const float dy = __high2float(nm) - oldM.y;
            if (!(dy > 0.f && isfinite(dy))) oob = 1u;
            else {
              const float sc = exp2f(-dy);
              const __half2 q = __float2half2_rn(sc);
              lsum2[mt] *= sc;
#pragma unroll
              for (int et = 0; et < 8; ++et) o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), q));
            }
          }
          mxh[mt] = nm;
        }
      }
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) issueFast(st ^ 1);
    else issueLast((tile + 1) * BK, st ^ 1);
    if (warpLive) computeTile(st, tile == 0, false, 0, true);
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>();
    __syncthreads();
    if (warpLive) computeTile(st, last == 0, (tiles * BK > n), last * BK, false);
  }

  __syncthreads();
  if (!warpLive || !live) return;
  uint8_t* Os = smem + (size_t)warpAll * (16 * 128);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  bool bad = (oob != 0u);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    if (i0 < n) bad |= !isfinite(lsum0[mt]) || !(lsum0[mt] > 0.f);
    if (i1 < n) bad |= !isfinite(lsum2[mt]) || !(lsum2[mt] > 0.f);
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0]));
      const float2 f1 = __half22float2(asH2(o[mt][et][1]));
      const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
      const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
      const float2 a = __half22float2(ga), b2 = __half22float2(gb);
      const float y00 = f0.x * inv0 * sigmH(a.x), y01 = f0.y * inv0 * sigmH(a.y);
      const float y10 = f1.x * inv1 * sigmH(b2.x), y11 = f1.y * inv1 * sigmH(b2.y);
      if (i0 < n) bad |= !(fabsf(y00) < 65520.f) || !(fabsf(y01) < 65520.f);
      if (i1 < n) bad |= !(fabsf(y10) < 65520.f) || !(fabsf(y11) < 65520.f);
      *reinterpret_cast<OT2*>(Os + g * 128 + ((et ^ g) << 4) + tig * 4) = cv(y00, y01);
      *reinterpret_cast<OT2*>(Os + (g + 8) * 128 + ((et ^ g) << 4) + tig * 4) = cv(y10, y11);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 128; u += 32) {
      const int r = u >> 3, c8 = u & 7, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 128 + ((c8 ^ (r & 7)) << 4));
    }
    __syncwarp();
  }
  if (__any_sync(~0u, bad) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw; (void)pvOvf;
#endif
}

static constexpr int MAX_DEVS = 32;
static std::atomic<int> s_mask[MAX_DEVS] = {
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
};

template <class Fn>
static bool cfgKernel(Fn fn, size_t smem, int cc, int minPtx) {
  cudaFuncAttributes a{};
  // A compatible binary can still come from a disabled virtual target.
  if (!FG2R64_ADA_F32_ARCH(cc * 10) || cudaFuncGetAttributes(&a, fn) != cudaSuccess ||
      a.numRegs <= 4 || a.ptxVersion < minPtx || a.ptxVersion > a.binaryVersion ||
      a.binaryVersion > cc || !FG2R64_ADA_F32_ARCH(a.ptxVersion * 10)) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

static int probeAndConfigure(int dev) {
  int maj = 0, min = 0, perSm = 0, maxOpt = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  const int cc = maj * 10 + min;
  if (!FG2R64_ADA_F32_ARCH(cc * 10) ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxOpt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  const int minPtx = (cc == 89) ? 89 : 80;
  int mask = 0;
  if ((size_t)perSm >= (size_t)2 * (F32_SMEM + 1024) && (size_t)maxOpt >= F32_SMEM &&
      (size_t)perSm >= (size_t)3 * (F32W_SMEM + 1024) &&
      cfgKernel(fg2r64Ada16K<half, false, F32_WARPS, F32_MT, false>, F32_SMEM, cc, minPtx) &&
      cfgKernel(fg2r64Ada16K<half, true,  F32_WARPS, F32_MT, false>, F32_SMEM, cc, minPtx) &&
      cfgKernel(fg2r64Ada16K<__nv_bfloat16, false, F32_WARPS, F32_MT, false>, F32_SMEM, cc, minPtx) &&
      cfgKernel(fg2r64Ada16K<__nv_bfloat16, true,  F32_WARPS, F32_MT, false>, F32_SMEM, cc, minPtx) &&
      cfgKernel(fg2r64AdaF32WideK<half, false>, F32W_SMEM, cc, minPtx) &&
      cfgKernel(fg2r64AdaF32WideK<half, true>,  F32W_SMEM, cc, minPtx) &&
      cfgKernel(fg2r64AdaF32WideK<__nv_bfloat16, false>, F32W_SMEM, cc, minPtx) &&
      cfgKernel(fg2r64AdaF32WideK<__nv_bfloat16, true>,  F32W_SMEM, cc, minPtx)) {
    mask |= 1;
  }
#if LF_FG2R64_ADA_A16
  if ((size_t)perSm >= (size_t)2 * (A16_SMEM + 1024) && (size_t)maxOpt >= A16_SMEM &&
      cfgKernel(fg2r64Ada16K<half, false, A16_WARPS, A16_MT, true>, A16_SMEM, cc, minPtx) &&
      cfgKernel(fg2r64Ada16K<half, true,  A16_WARPS, A16_MT, true>, A16_SMEM, cc, minPtx) &&
      cfgKernel(fg2r64Ada16K<__nv_bfloat16, false, A16_WARPS, A16_MT, true>, A16_SMEM, cc, minPtx) &&
      cfgKernel(fg2r64Ada16K<__nv_bfloat16, true,  A16_WARPS, A16_MT, true>, A16_SMEM, cc, minPtx)) {
    mask |= 2;
  }
#endif
#if LF_FG2R64_ADA_E8 && FG2R64_ADA_E8_CUDA_OK
  if (cc == 89 && (size_t)perSm >= (size_t)2 * (E8_SMEM + 1024) && (size_t)maxOpt >= E8_SMEM &&
      cfgKernel(fg2r64AdaE8hK<half, false>, E8_SMEM, cc, 89) &&
      cfgKernel(fg2r64AdaE8hK<half, true>,  E8_SMEM, cc, 89) &&
      cfgKernel(fg2r64AdaE8hK<__nv_bfloat16, false>, E8_SMEM, cc, 89) &&
      cfgKernel(fg2r64AdaE8hK<__nv_bfloat16, true>,  E8_SMEM, cc, 89)) {
    mask |= 4;
  }
#endif
  return mask;
}

int readyMask(bool capturing) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return 0;
  }
  const int cur = s_mask[dev].load(std::memory_order_acquire);
  if (cur >= 0) return cur;
  if (capturing) return 0;
  const int res = probeAndConfigure(dev);
  s_mask[dev].store(res, std::memory_order_release);
  return res;
}

void warm() { (void)readyMask(false); }

template <class OT>
static void launchImpl(Mode mode, const half* qkvg, const half* bias, int biasStride, OT* out,
                       int n, int heads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, unsigned* pvOvf, cudaStream_t stream) {
  const size_t per = (size_t)(65535 / heads) * RR;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
#if LF_FG2R64_ADA_E8 && FG2R64_ADA_E8_CUDA_OK
    if (mode == MODE_E8) {
      dim3 grid((unsigned)((n + E8_BQ - 1) / E8_BQ), (unsigned)((r + RR - 1) / RR * heads));
      if (qBias) {
        fg2r64AdaE8hK<OT, true><<<grid, 32 * E8_WARPS * RR, E8_SMEM, stream>>>(
            qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
            rowStride, posStride, outRowStride, outPosStride, sw, pvOvf);
      } else {
        fg2r64AdaE8hK<OT, false><<<grid, 32 * E8_WARPS * RR, E8_SMEM, stream>>>(
            qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, nullptr, r,
            rowStride, posStride, outRowStride, outPosStride, sw, pvOvf);
      }
      continue;
    }
#endif
#if LF_FG2R64_ADA_A16
    if (mode == MODE_A16) {
      dim3 grid((unsigned)((n + A16_BQ - 1) / A16_BQ), (unsigned)((r + RR - 1) / RR * heads));
      if (qBias) {
        fg2r64Ada16K<OT, true, A16_WARPS, A16_MT, true><<<grid, 32 * A16_WARPS * RR, A16_SMEM, stream>>>(
            qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
            rowStride, posStride, outRowStride, outPosStride, sw, pvOvf);
      } else {
        fg2r64Ada16K<OT, false, A16_WARPS, A16_MT, true><<<grid, 32 * A16_WARPS * RR, A16_SMEM, stream>>>(
            qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, nullptr, r,
            rowStride, posStride, outRowStride, outPosStride, sw, pvOvf);
      }
      continue;
    }
#endif
    if (n >= F32W_MIN_N) {
      const size_t perW = (size_t)(65535 / heads);
      for (size_t atW = 0; atW < r; atW += perW) {
        const size_t rw = std::min(perW, r - atW);
        dim3 grid((unsigned)((n + F32W_BQ - 1) / F32W_BQ), (unsigned)(rw * heads));
        if (qBias) {
          fg2r64AdaF32WideK<OT, true><<<grid, 32 * F32W_WARPS, F32W_SMEM, stream>>>(
              qkvg + (at + atW) * rowStride, bias, biasStride, out + (at + atW) * outRowStride, n, heads, scale, qBias, rw,
              rowStride, posStride, outRowStride, outPosStride, sw);
        } else {
          fg2r64AdaF32WideK<OT, false><<<grid, 32 * F32W_WARPS, F32W_SMEM, stream>>>(
              qkvg + (at + atW) * rowStride, bias, biasStride, out + (at + atW) * outRowStride, n, heads, scale, nullptr, rw,
              rowStride, posStride, outRowStride, outPosStride, sw);
        }
      }
      continue;
    }
    dim3 grid((unsigned)((n + F32_BQ - 1) / F32_BQ), (unsigned)((r + RR - 1) / RR * heads));
    if (qBias) {
      fg2r64Ada16K<OT, true, F32_WARPS, F32_MT, false><<<grid, 32 * F32_WARPS * RR, F32_SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
          rowStride, posStride, outRowStride, outPosStride, sw, nullptr);
    } else {
      fg2r64Ada16K<OT, false, F32_WARPS, F32_MT, false><<<grid, 32 * F32_WARPS * RR, F32_SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, nullptr, r,
          rowStride, posStride, outRowStride, outPosStride, sw, nullptr);
    }
  }
}

void launchHalf(Mode mode, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream) {
  launchImpl<half>(mode, qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                   rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}

void launchBf16(Mode mode, const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream) {
  launchImpl<__nv_bfloat16>(mode, qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                            rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}
}  // namespace fg2r64_ada
#endif
