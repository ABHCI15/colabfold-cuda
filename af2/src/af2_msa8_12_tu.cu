// af2_msa8_12_tu.cu - Standalone Blackwell (sm_120a / sm_121a) End-to-End FP8 Main MSA Row + Col Attention TU.
#include "af2_msa8_12.h"
#if LF_AF2_MSA8_12_SM12
#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace af2msa8_12 {
namespace {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define LF_MSA8_12_DEV 1
static __global__ void __launch_bounds__(32) af2Msa8_12ProbeK() {}
#else
#define LF_MSA8_12_DEV 0
static __global__ void af2Msa8_12ProbeK() {}
#endif

constexpr int OL_C = 256, OL_R = 64, OL_LDV = 256 + 8, OL_NTH = 256;
constexpr int OL8_KC = 64;
constexpr size_t OL8_STG = (size_t)OL_R * OL8_KC + (size_t)OL_C * OL8_KC;
constexpr size_t OL8_SMEM = 2 * OL8_STG;
constexpr size_t MQ8_SMEM = 49152;
#if LF_MSA8_12_DEV
__device__ __forceinline__ int swA8(int r, int c) { return r * OL8_KC + ((((c >> 4) ^ (r >> 1)) & 3) << 4) + (c & 15); }
__device__ __forceinline__ int swW8(int n, int k) { return n * OL8_KC + ((((k >> 4) ^ (n >> 1)) & 3) << 4) + (k & 15); }
__device__ __forceinline__ int swX256(int r, int c) { return r * 256 + ((((c >> 4) ^ r) & 15) << 4) + (c & 15); }
__device__ __forceinline__ int vtPerm16(int lk) {
  return lk < 8 ? ((lk >> 1) * 4 + (lk & 1)) : (((lk & 7) >> 1) * 4 + 2 + (lk & 1));
}
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cpAsync16Addr(uint32_t d, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4Addr(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ bool badH2(uint32_t u) {
  return (u & 0x7C00u) == 0x7C00u || (u & 0x7C000000u) == 0x7C000000u;
}
__device__ __forceinline__ uint8_t sigmU8(float x) {
  return (uint8_t)__float2uint_rn(255.f / (1.f + __expf(-x)));
}
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8h_lsum(uint32_t& lhPacked, const uint32_t* a) {
  uint32_t c0 = __byte_perm(lhPacked, lhPacked, 0x1010u);
  uint32_t c1 = __byte_perm(lhPacked, lhPacked, 0x3232u);
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c0), "+r"(c1) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(0x38383838u), "r"(0x38383838u));
  lhPacked = __byte_perm(c0, c1, 0x5410u);
}
// Full-rate on both 170-SM GeForce and 188-SM Workstation Blackwell via unity-scale block_scale mxf8f6f4.
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  const uint32_t unit = 0x7fu;
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) {
  __half2_raw r; r.x = (unsigned short)(h & 0xFFFFu); r.y = (unsigned short)(h >> 16);
  return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
}
#endif

}  // namespace

// 1. af2Flash8hMsa12K<NB>:
//    2 warps/row x 2 MT x 4 rows/CTA = 256 threads, BQ=64, BK=64, D=32.
//    SMEM: 48 KB (NB=false) or 32 KB (NB=true) -> 2 blk/SM = 16 warps/SM on sm_120!
//    - Swizzled ldsm4 bias loads (8 ldsm4 vs 32 scalar LDS.32 per tile!)
//    - 4-tile active rescale guard + epilogue pvOvf sticky fallback
//    - Reads compact uint8_t G8 = round(sigmoid(g)*255) (-50% gate HBM read, 0 epilogue expf!)
// =================================================================================================
template <bool NB>
__global__ void __launch_bounds__(256, 2)
af2Flash8hMsa12K(const uint8_t* __restrict__ Q8,
            const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
            const uint8_t* __restrict__ G8, const half* __restrict__ bias, int biasStride,
            uint8_t* __restrict__ out8,
            int n, int NK, int heads, size_t rows, int sw,
            unsigned* __restrict__ pvOvf) {
#if LF_MSA8_12_DEV
  constexpr int WARPS = 2, MT = 2, RR = 4, D = 32, BK = 64, T = 256, BQ = 64, NT = 8, C8 = 8, C16 = 4;
  constexpr int BSZ = NB ? 0 : (BQ * BK * 2);
  constexpr int SB  = BSZ + 2 * RR * BK * 32;
  static_assert(2 * SB <= 49152 && (size_t)WARPS * RR * MT * 16 * 64 <= 2 * SB, "fits 48 KB for 2 blk/SM");
  extern __shared__ __align__(16) uint8_t f8hSm[];

  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3, mi = lane >> 3, l7 = lane & 7;
  const int rr = warp / WARPS, wq = warp % WARPS, W = heads * D;
  const size_t perHead = (rows + RR - 1) / RR;
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
    const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * sw + within % gsz; qt = within / gsz;
  }
  const int h = (int)(b / (unsigned)perHead), q0 = (int)qt * BQ;
  const size_t row0 = (size_t)(b % (unsigned)perHead) * RR;
  const bool warpLive = q0 + wq * MT * 16 < n;

  auto asH2 = [](uint32_t u) -> __half2 { return *reinterpret_cast<const __half2*>(&u); };
  auto asU32 = [](__half2 x) -> uint32_t { return *reinterpret_cast<const uint32_t*>(&x); };
  auto mulU = [&](uint32_t a, uint32_t b2) -> uint32_t { return asU32(__hmul2(asH2(a), asH2(b2))); };
  auto maxU = [&](uint32_t a, uint32_t b2) -> uint32_t { return asU32(__hmax2(asH2(a), asH2(b2))); };

  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(f8hSm);
  auto load = [&](int j0, uint32_t sAddr) {
    const half* biasH = NB ? nullptr : (bias + (size_t)h * n * biasStride);
    const uint8_t* K8H = K8 + h * 32;
    const uint8_t* Vt8H = Vt8 + (size_t)(h * 32) * NK;
    if constexpr (!NB) {
#pragma unroll
      for (int i = tid; i < BQ * C8; i += T) {
        const int r = i >> 3, c = i & 7, q = q0 + r;
        const bool ok = q < n && j0 + c * 8 < n;
        cpAsync16Addr(sAddr + (uint32_t)(r * BK * 2 + ((c ^ (r & 7)) << 4)),
                      ok ? (biasH + (size_t)q * biasStride + j0 + c * 8) : biasH, ok);
      }
    }
    const uint32_t kAddr = sAddr + (uint32_t)BSZ;
#pragma unroll
    for (int i = tid; i < RR * BK * 2; i += T) {
      const int c = i & 1, r = (i >> 1) & 63, x = i >> 7;
      const size_t rx = row0 + x < rows ? row0 + x : rows - 1;
      const bool ok = j0 + r < n;
      cpAsync16Addr(kAddr + (uint32_t)(x * BK * 32 + r * 32 + ((c ^ ((r >> 2) & 1)) << 4)),
                    ok ? (K8H + (rx * n + j0 + r) * (size_t)W + c * 16) : K8H, ok);
    }
    const uint32_t vAddr = kAddr + (uint32_t)(RR * BK * 32);
#pragma unroll
    for (int i = tid; i < RR * 32 * C16; i += T) {
      const int c = i & 3, r = (i >> 2) & 31, x = i >> 7;
      const size_t rx = row0 + x < rows ? row0 + x : rows - 1;
      const uint32_t d = vAddr + (uint32_t)(x * 32 * BK + r * BK + ((c ^ ((r >> 1) & (C16 - 1))) << 4));
      const bool ok = j0 + c * 16 < NK;
      cpAsync16Addr(d, ok ? (Vt8H + (rx * W + r) * (size_t)NK + j0 + c * 16) : Vt8H, ok);
    }
    cpCommit();
  };
  load(0, smBase);

  uint32_t qa[MT][4], o[MT][4][2], lh[MT];
  __half2 mx[MT];
  {
    const size_t row = (row0 + rr < rows) ? (row0 + rr) : (rows - 1);
    auto q4 = [&](int qi, int e) -> uint32_t {
      if (qi >= n) return 0u;
      return *reinterpret_cast<const uint32_t*>(Q8 + ((row * n + qi) * (size_t)W) + h * 32 + e);
    };
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int qb = q0 + (wq * MT + m) * 16 + g;
      qa[m][0] = q4(qb, 4 * t);       qa[m][1] = q4(qb + 8, 4 * t);
      qa[m][2] = q4(qb, 16 + 4 * t);  qa[m][3] = q4(qb + 8, 16 + 4 * t);
      lh[m] = 0u;
      mx[m] = asH2(0xFC00FC00u);
#pragma unroll
      for (int d = 0; d < 4; ++d) { o[m][d][0] = o[m][d][1] = 0u; }
    }
  }

  for (int jb = 0, j0 = 0; j0 < n; ++jb, j0 += BK) {
    const uint32_t sAddr = smBase + (uint32_t)((jb & 1) * SB);
    cpWait<0>();
    __syncthreads();
    if (j0 + BK < n) load(j0 + BK, smBase + (uint32_t)(((jb + 1) & 1) * SB));
    if (!warpLive) continue;

    uint32_t s[MT][NT][2];
    const uint32_t kBase = sAddr + (uint32_t)(BSZ + rr * BK * 32 + (((mi >> 1) * 8 + l7) << 5) + (((mi & 1) ^ (l7 >> 2)) << 4));
#pragma unroll
    for (int np = 0; np < NT / 2; ++np) {
      uint32_t kb[4];
      ldsm4Addr(kb, kBase + (uint32_t)(np * 512));
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if constexpr (NB) {
          s[m][np * 2][0] = 0u;     s[m][np * 2][1] = 0u;
          s[m][np * 2 + 1][0] = 0u; s[m][np * 2 + 1][1] = 0u;
        } else {
          const int rb = (wq * MT + m) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
          uint32_t r4[4];
          ldsm4Addr(r4, sAddr + (uint32_t)(rb * BK * 2 + (((np * 2 + (lane >> 4)) ^ (rb & 7)) << 4)));
          s[m][np * 2][0]     = r4[0]; s[m][np * 2][1]     = r4[1];
          s[m][np * 2 + 1][0] = r4[2]; s[m][np * 2 + 1][1] = r4[3];
        }
        mma8h(s[m][np * 2],     qa[m], kb[0], kb[1]);
        mma8h(s[m][np * 2 + 1], qa[m], kb[2], kb[3]);
      }
    }
    if (j0 + BK > n) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int kk = j0 + nt * 8 + 2 * t;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            if (kk >= n) s[m][nt][r] = 0xFC00FC00u;
            else if (kk + 1 >= n) s[m][nt][r] = (s[m][nt][r] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      uint32_t a = s[m][0][0], b2 = s[m][0][1];
#pragma unroll
      for (int nt = 1; nt < NT; ++nt) { a = maxU(a, s[m][nt][0]); b2 = maxU(b2, s[m][nt][1]); }
      uint32_t bm = maxU(__byte_perm(a, b2, 0x5410u), __byte_perm(a, b2, 0x7632u));
      const bool need = (jb == 0) || (asU32(__hgt2(asH2(bm), __hadd2(mx[m], asH2(0x38003800u)))) != 0u);
      if (__any_sync(0xFFFFFFFFu, need)) {
        bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
        bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
        const __half2 nm = (jb == 0) ? asH2(bm) : __hmax2(mx[m], asH2(bm));
        const uint32_t sc = (jb == 0) ? 0u : ex2h2(asU32(__hsub2(mx[m], nm)));
        mx[m] = nm;
        lh[m] = mulU(lh[m], sc);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
#pragma unroll
          for (int d = 0; d < 4; ++d) { o[m][d][r] = mulU(o[m][d][r], sr); }
        }
      }
    }
    auto exp2E4 = [&](uint32_t s0, uint32_t s1, uint32_t hnp) -> uint32_t {
      const uint32_t lo = e4m3x2(ex2h2(asU32(__hsub2(asH2(s0), asH2(hnp)))));
      const uint32_t hi = e4m3x2(ex2h2(asU32(__hsub2(asH2(s1), asH2(hnp)))));
      return lo | (hi << 16);
    };
    const uint32_t vBase = sAddr + (uint32_t)(BSZ + RR * BK * 32 + rr * 32 * BK);
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint32_t bq = asU32(__hsub2(mx[m], asH2(0x40004000u)));
        const uint32_t hn0 = __byte_perm(bq, bq, 0x1010u), hn1 = __byte_perm(bq, bq, 0x3232u);
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          pa[m][x] = exp2E4(s[m][kt * 4 + (x & 2)][x & 1], s[m][kt * 4 + (x & 2) + 1][x & 1], (x & 1) ? hn1 : hn0);
        }
        mma8h_lsum(lh[m], pa[m]);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        const int r = et * 8 + (mi >> 1) * 8 + l7, c = kt * 2 + (mi & 1);
        uint32_t vb[4];
        ldsm4Addr(vb, vBase + (uint32_t)(r * BK + ((c ^ ((r >> 1) & (C16 - 1))) << 4)));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma8h(o[m][et], pa[m], vb[0], vb[1]);
          mma8h(o[m][et + 1], pa[m], vb[2], vb[3]);
        }
      }
    }
    if (((jb & 3) == 3) && (j0 + BK < n)) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint32_t om0 = o[m][0][0] & 0x7FFF7FFFu, om1 = o[m][0][1] & 0x7FFF7FFFu;
#pragma unroll
        for (int d = 1; d < 4; ++d) {
          om0 = maxU(om0, o[m][d][0] & 0x7FFF7FFFu);
          om1 = maxU(om1, o[m][d][1] & 0x7FFF7FFFu);
        }
        const uint32_t om = maxU(__byte_perm(om0, om1, 0x5410u), __byte_perm(om0, om1, 0x7632u));
        const uint32_t kf = asU32(__hmax2(__hgt2(asH2(lh[m]), asH2(0x60006000u)),
                                          __hgt2(asH2(om), asH2(0x70007000u))));
        if (__any_sync(0xFFFFFFFFu, kf != 0u)) {
          uint32_t kr = maxU(kf, __shfl_xor_sync(0xFFFFFFFFu, kf, 1));
          kr = maxU(kr, __shfl_xor_sync(0xFFFFFFFFu, kr, 2));
          mx[m] = __hfma2(asH2(kr), asH2(0x40004000u), mx[m]);
          const uint32_t sc = asU32(__hfma2(asH2(kr), asH2(0xBA00BA00u), asH2(0x3C003C00u)));
          lh[m] = mulU(lh[m], sc);
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
#pragma unroll
            for (int d = 0; d < 4; ++d) { o[m][d][r] = mulU(o[m][d][r], sr); }
          }
        }
      }
    }
  }
  __syncthreads();
  const size_t row = row0 + rr;
  if (row >= rows || !warpLive) return;
  uint8_t* Os = f8hSm + (size_t)warp * (MT * 16 * 64);
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t lu = r ? (lh[m] >> 16) : (lh[m] & 0xFFFFu);
      const float inv = ((lu & 0x7C00u) == 0x7C00u) ? __int_as_float(0x7FC00000) : (1.f / __low2float(asH2(lu)));
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float2 ov = __half22float2(asH2(o[m][d][r]));
        *reinterpret_cast<uint32_t*>(Os + (m * 16 + g + r * 8) * 64 + d * 16 + t * 4) =
            asU32(__floats2half2_rn(ov.x * inv, ov.y * inv));
      }
    }
  }
  __syncwarp();

  auto gate8FromU8 = [&](uint32_t v, uint32_t g2) -> uint32_t {
    const float2 a = __half22float2(asH2(v));
    constexpr float k = af2msa8_12::O8_SCALE / 255.f;
    const float x = a.x * ((float)(g2 & 0xFFu) * k);
    const float y = a.y * ((float)((g2 >> 8) & 0xFFu) * k);
    return __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
  };

  uint32_t bad = 0u;
#pragma unroll
  for (int i = 0; i < 2 * MT; ++i) {
    const int idx = lane + 32 * i, rw = idx >> 2, c = idx & 3, q = q0 + wq * MT * 16 + rw;
    if (q < n) {
      const uint4 v = *reinterpret_cast<const uint4*>(Os + rw * 64 + c * 16);
      bad |= badH2(v.x) | badH2(v.y) | badH2(v.z) | badH2(v.w);
      const uint2 g8 = *reinterpret_cast<const uint2*>(G8 + ((row * n + q) * (size_t)W) + h * 32 + c * 8);
      uint2 o2;
      o2.x = gate8FromU8(v.x, g8.x) | (gate8FromU8(v.y, g8.x >> 16) << 16);
      o2.y = gate8FromU8(v.z, g8.y) | (gate8FromU8(v.w, g8.y >> 16) << 16);
      *reinterpret_cast<uint2*>(out8 + ((row * n + q) * (size_t)W) + h * 32 + c * 8) = o2;
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================

// 2. outLn8_12K<TRANS_MODE>: exact FP32-accum mma8f outLn + [N,L]<->[L,N] transpose (sm_89 --approx).
// =================================================================================================
template <int TRANS_MODE>
__global__ void __launch_bounds__(OL_NTH, 2)
outLn8_12K(const uint8_t* __restrict__ O8, const __nv_fp8_e4m3* __restrict__ W8, float alpha,
        const float* __restrict__ bias, __nv_bfloat16* __restrict__ msa,
        const float* __restrict__ lnS, const float* __restrict__ lnO,
        __nv_fp8_e4m3* __restrict__ xn8, float xnScale, int N, int L, size_t live) {
#if LF_MSA8_12_DEV
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3, rg = warp & 3, chh = warp >> 2;
  const size_t rows = (size_t)N * L;
  const size_t row0 = (size_t)blockIdx.x * OL_R;
  auto As = [&](int s) { return smem + s * OL8_STG; };
  auto Ws = [&](int s) { return smem + s * OL8_STG + OL_R * OL8_KC; };
  __nv_bfloat16* V = reinterpret_cast<__nv_bfloat16*>(smem);

  auto msaRowOf = [&](size_t row) -> size_t {
    if constexpr (TRANS_MODE == 2) {
      const size_t i = row / (size_t)N, s = row - i * (size_t)N;
      return s * (size_t)L + i;
    } else {
      return row;
    }
  };

  auto issue = [&](int kc, int s) {
    {
      const int r = tid >> 2, c = (tid & 3) * 16;
      const size_t row = row0 + r;
      const bool rowOk = row < rows;
      cpAsync16(As(s) + swA8(r, c), rowOk ? (O8 + row * OL_C + kc * OL8_KC + c) : O8, rowOk);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int u = i * OL_NTH + tid, nn = u >> 2, k = (u & 3) * 16;
      cpAsync16(Ws(s) + swW8(nn, k), W8 + (size_t)nn * OL_C + kc * OL8_KC + k, true);
    }
    cpCommit();
  };
  issue(0, 0);
  float acc[16][4] = {};
#pragma unroll 1
  for (int kc = 0; kc < 4; ++kc) {
    const int st = kc & 1;
    if (kc + 1 < 4) { issue(kc + 1, st ^ 1); cpWait<1>(); }
    else {
      cpWait<0>();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int u = i * OL_NTH + tid, r = u / 32, c = (u % 32) * 8;
        const size_t row = row0 + r;
        const size_t mr = row < rows ? msaRowOf(row) : 0;
        const bool ok = row < rows && mr < live;
        cpAsync16(V + r * OL_LDV + c, ok ? (msa + mr * OL_C + c) : msa, ok);
      }
      cpCommit();
    }
    __syncthreads();
    const uint8_t* A = As(st); const uint8_t* Wt = Ws(st);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      ldsm4(a, A + swA8(rg * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
      const int kk = ks * 32 + ((lane >> 3) & 1) * 16;
#pragma unroll
      for (int n2 = 0; n2 < 8; ++n2) {
        uint32_t fb[4];
        const int nn = chh * 128 + n2 * 16 + (lane & 7) + ((lane >> 4) << 3);
        ldsm4(fb, Wt + swW8(nn, kk));
        mma8f(acc[2 * n2],     a, fb[0], fb[1]);
        mma8f(acc[2 * n2 + 1], a, fb[2], fb[3]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 4; i < 8; ++i) {
    const int u = i * OL_NTH + tid, r = u / 32, c = (u % 32) * 8;
    const size_t row = row0 + r;
    const size_t mr = row < rows ? msaRowOf(row) : 0;
    const bool ok = row < rows && mr < live;
    cpAsync16(V + r * OL_LDV + c, ok ? (msa + mr * OL_C + c) : msa, ok);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int col = chh * 128 + nt * 8 + tig * 2;
    const float2 bf = __ldg(reinterpret_cast<const float2*>(bias + col));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(V + (rg * 16 + g + 8 * h) * OL_LDV + col);
      const float2 rf = __bfloat1622float2(*p);
      *p = __floats2bfloat162_rn(acc[nt][2 * h] * alpha + bf.x + rf.x,
                                 acc[nt][2 * h + 1] * alpha + bf.y + rf.y);
    }
  }
  __syncthreads();

  const int c0 = lane * 8;
  float sc[8], of[8];
  *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(lnS + c0));
  *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(lnS + c0 + 4));
  *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(lnO + c0));
  *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(lnO + c0 + 4));

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = warp + i * 8;
    const size_t row = row0 + r;
    if (row >= rows) break;
    const size_t mr = msaRowOf(row);
    if (mr >= live) continue;
    const uint4 ob = *reinterpret_cast<const uint4*>(V + r * OL_LDV + c0);
    *reinterpret_cast<uint4*>(msa + mr * OL_C + c0) = ob;
    float v[8];
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&ob);
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(bp[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
    float s = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { s += v[e]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mean = s * (1.f / 256.f);
    float q = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    // NAEV95: do not swallow NaN variance via fmaxf.
    const float inv = rsqrtf(q * (1.f / 256.f) + 1e-5f);
    uint2 xo;
    uint16_t* xp = reinterpret_cast<uint16_t*>(&xo);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float a = ((v[2 * e] - mean) * inv * sc[2 * e] + of[2 * e]) * xnScale;
      const float b = ((v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1]) * xnScale;
      xp[e] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    }
    size_t dstRow = mr;
    if constexpr (TRANS_MODE == 1) {
      const size_t sr = row / (size_t)L, ir = row - sr * (size_t)L;
      dstRow = ir * (size_t)N + sr;
    }
    *reinterpret_cast<uint2*>(xn8 + dstRow * OL_C + c0) = xo;
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// 3. msaQkvg8_12K<FUSE_LN>: exact FP32-accum mma8f fused LN + QKVG -> Q8, K8, coalesced Vt8, compact G8!
// =================================================================================================
template <bool FUSE_LN>
__global__ void __launch_bounds__(256, 2)
msaQkvg8_12K(const __nv_bfloat16* __restrict__ msa, const __nv_fp8_e4m3* __restrict__ xn8,
          const float* __restrict__ lnS, const float* __restrict__ lnO, float xnScale,
          const __nv_fp8_e4m3* __restrict__ W8, const float* __restrict__ qb,
          float alphaQ, float alphaK, float alphaV, float alphaG,
          uint8_t* __restrict__ Q8, uint8_t* __restrict__ K8,
          uint8_t* __restrict__ Vt8, uint8_t* __restrict__ G8,
          int batch, int n, int NK) {
#if LF_MSA8_12_DEV
  constexpr int WARPS = 8, R = 128, NC = 32, C = 256, NTH = 256, KS = 8;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* Xs  = smem;
  uint8_t* Wst = smem + 32768;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int pos0 = (int)blockIdx.x * R;
  const size_t rb = (size_t)blockIdx.y;

  auto issueW = [&](int j, int st) {
    uint8_t* w = Wst + st * (NC * C);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int u = it * NTH + tid, nn = u >> 4, c = (u & 15) * 16;
      cpAsync16(w + swX256(nn, c), W8 + ((size_t)j * NC + nn) * C + c, true);
    }
    cpCommit();
  };
  issueW(0, 0);

  if constexpr (FUSE_LN) {
    const int c0 = lane * 8;
    float sc[8], of[8];
    *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(lnS + c0));
    *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(lnS + c0 + 4));
    *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(lnO + c0));
    *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(lnO + c0 + 4));
    for (int r = warp; r < R; r += WARPS) {
      const int pos = pos0 + r;
      float v[8];
      if (pos < n) {
        const uint4 u = *reinterpret_cast<const uint4*>(msa + (rb * n + pos) * C + c0);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(bp[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) { v[e] = 0.f; }
      }
      float s = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { s += v[e]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s * (1.f / 256.f);
      float q = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      // NAEV95: do not swallow NaN variance via fmaxf.
      const float inv = rsqrtf(q * (1.f / 256.f) + 1e-5f);
      uint2 o2;
      uint16_t* op = reinterpret_cast<uint16_t*>(&o2);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float a = ((v[2 * e] - mean) * inv * sc[2 * e] + of[2 * e]) * xnScale;
        const float b = ((v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1]) * xnScale;
        op[e] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
      }
      *reinterpret_cast<uint2*>(Xs + swX256(r, c0)) = o2;
    }
  } else {
    const int c0 = lane * 8;
    for (int r = warp; r < R; r += WARPS) {
      const int pos = pos0 + r;
      const uint2 v = pos < n ? *reinterpret_cast<const uint2*>(xn8 + (rb * n + pos) * C + c0) : make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(Xs + swX256(r, c0)) = v;
    }
  }
  cpWait<0>();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    ldsm4(xa[ks], Xs + swX256(warp * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
  }
  __syncthreads();

  const int posW = pos0 + warp * 16;
  uint8_t* Yb = smem + warp * 1024;

  issueW(1, 1);
  for (int j = 0; j < 32; ++j) {
    const int st = j & 1;
    if (j > 0) {
      cpWait<0>();
      __syncthreads();
      if (j + 1 < 32) issueW(j + 1, st ^ 1);
    }
    const uint8_t* w = Wst + st * (NC * C);
    float acc[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) {
        uint32_t fb[4];
        const int nn = n2 * 16 + (lane & 7) + ((lane >> 4) << 3);
        ldsm4(fb, w + swX256(nn, ks * 32 + ((lane >> 3) & 1) * 16));
        mma8f(acc[2 * n2],     xa[ks], fb[0], fb[1]);
        mma8f(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
      }
    }

    const int role = j >> 3;
    const int cBase = (j & 7) * 32;
    if (role < 2) {
      const float sc = (role == 0) ? alphaQ : alphaK;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col = nt * 8 + tig * 2;
        *reinterpret_cast<uint16_t*>(Yb + g * 32 + col)       = __nv_cvt_float2_to_fp8x2(make_float2(acc[nt][0] * sc, acc[nt][1] * sc), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint16_t*>(Yb + (g + 8) * 32 + col) = __nv_cvt_float2_to_fp8x2(make_float2(acc[nt][2] * sc, acc[nt][3] * sc), __NV_SATFINITE, __NV_E4M3);
      }
      __syncwarp();
      const int r = lane >> 1, c16 = (lane & 1) * 16;
      const int pos = posW + r;
      if (pos < n) {
        uint8_t* dst = (role == 0) ? Q8 : K8;
        *reinterpret_cast<uint4*>(dst + (rb * n + pos) * C + cBase + c16) =
            *reinterpret_cast<const uint4*>(Yb + r * 32 + c16);
      }
      __syncwarp();
    } else if (role == 2) {
      if (posW < NK) {
        const int p0 = vtPerm16(g), p1 = vtPerm16(g + 8);
        const bool ok0 = (posW + g) < n, ok1 = (posW + g + 8) < n;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col = nt * 8 + tig * 2;
          const uint16_t v0 = ok0 ? __nv_cvt_float2_to_fp8x2(make_float2(acc[nt][0] * alphaV, acc[nt][1] * alphaV), __NV_SATFINITE, __NV_E4M3) : 0u;
          const uint16_t v1 = ok1 ? __nv_cvt_float2_to_fp8x2(make_float2(acc[nt][2] * alphaV, acc[nt][3] * alphaV), __NV_SATFINITE, __NV_E4M3) : 0u;
          Yb[col * 16 + p0]       = (uint8_t)(v0 & 0xFFu);
          Yb[(col + 1) * 16 + p0] = (uint8_t)(v0 >> 8);
          Yb[col * 16 + p1]       = (uint8_t)(v1 & 0xFFu);
          Yb[(col + 1) * 16 + p1] = (uint8_t)(v1 >> 8);
        }
        __syncwarp();
        *reinterpret_cast<uint4*>(Vt8 + ((rb * C + cBase + lane) * (size_t)NK) + posW) =
            *reinterpret_cast<const uint4*>(Yb + lane * 16);
        __syncwarp();
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col = nt * 8 + tig * 2;
        const float2 b2 = qb ? __ldg(reinterpret_cast<const float2*>(qb + 3 * C + cBase + col)) : make_float2(0.f, 0.f);
        Yb[g * 32 + col]           = sigmU8(acc[nt][0] * alphaG + b2.x);
        Yb[g * 32 + col + 1]       = sigmU8(acc[nt][1] * alphaG + b2.y);
        Yb[(g + 8) * 32 + col]     = sigmU8(acc[nt][2] * alphaG + b2.x);
        Yb[(g + 8) * 32 + col + 1] = sigmU8(acc[nt][3] * alphaG + b2.y);
      }
      __syncwarp();
      const int r = lane >> 1, c16 = (lane & 1) * 16;
      const int pos = posW + r;
      if (pos < n) {
        *reinterpret_cast<uint4*>(G8 + (rb * n + pos) * C + cBase + c16) =
            *reinterpret_cast<const uint4*>(Yb + r * 32 + c16);
      }
      __syncwarp();
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}



bool ready() {
  int dev = 0, major = 0, minor = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int cc = major * 10 + minor;
  if (cc != 120 && cc != 121) return false;
  if (maxSmem < 49152) return false;
  cudaFuncAttributes pa{};
  if (cudaFuncGetAttributes(&pa, af2Msa8_12ProbeK) != cudaSuccess || pa.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(af2Flash8hMsa12K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess ||
      cudaFuncSetAttribute(af2Flash8hMsa12K<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 32768) != cudaSuccess ||
      cudaFuncSetAttribute(msaQkvg8_12K<true>,      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)MQ8_SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(msaQkvg8_12K<false>,     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)MQ8_SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(outLn8_12K<1>,           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)OL8_SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(outLn8_12K<2>,           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)OL8_SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void launchMsaQkvg8(bool fuseLn,
                    const __nv_bfloat16* m16, const __nv_fp8_e4m3* xn8,
                    const float* lnScale, const float* lnOffset, float xnScale,
                    const __nv_fp8_e4m3* W8, const float* qb,
                    float aQ, float aK, float aV, float aG,
                    uint8_t* Q8, uint8_t* K8, uint8_t* Vt8, uint8_t* G8,
                    int rows, int n, int NK, cudaStream_t stream) {
  if (rows <= 0 || n <= 0 || NK <= 0) return;
  constexpr int C = 256;
  constexpr int MAX_GY = 65535;
  const unsigned gx = (unsigned)((NK + 127) / 128);
  const size_t rowStride = (size_t)n * C;
  const size_t vtStride  = (size_t)C * NK;
  for (int b0 = 0; b0 < rows; b0 += MAX_GY) {
    const int bc = (rows - b0 < MAX_GY) ? (rows - b0) : MAX_GY;
    const dim3 grid(gx, (unsigned)bc);
    const size_t off = (size_t)b0 * rowStride;
    const size_t vtOff = (size_t)b0 * vtStride;
    if (fuseLn) {
      msaQkvg8_12K<true><<<grid, 256, MQ8_SMEM, stream>>>(
          m16 + off, nullptr, lnScale, lnOffset, xnScale, W8, qb, aQ, aK, aV, aG,
          Q8 + off, K8 + off, Vt8 + vtOff, G8 + off, bc, n, NK);
    } else {
      msaQkvg8_12K<false><<<grid, 256, MQ8_SMEM, stream>>>(
          nullptr, xn8 + off, nullptr, nullptr, xnScale, W8, qb, aQ, aK, aV, aG,
          Q8 + off, K8 + off, Vt8 + vtOff, G8 + off, bc, n, NK);
    }
  }
}

bool launchFlash8hMsa(bool noBias,
                      const uint8_t* Q8, const uint8_t* K8, const uint8_t* Vt8, const uint8_t* G8,
                      const half* bias, int biasStride,
                      uint8_t* out8,
                      int n, int NK, int heads, size_t rows,
                      unsigned* pvOvf, cudaStream_t stream) {
  if (n <= 0 || rows == 0 || heads <= 0 || heads > 65535) return false;
  constexpr int BQ = 64, RR = 4, D = 32;
  const int sw = (!noBias && n >= 3500) ? 4 : 0;
  const size_t W = (size_t)heads * D;
  const size_t rowStride = (size_t)n * W;
  const size_t vtRowStride = W * (size_t)NK;
  const size_t per = (size_t)(65535 / heads) * RR;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = (rows - at < per) ? (rows - at) : per;
    const dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((r + RR - 1) / RR) * (size_t)heads));
    const size_t off = at * rowStride;
    const size_t vtOff = at * vtRowStride;
    if (noBias) {
      af2Flash8hMsa12K<true><<<grid, 256, 32768, stream>>>(
          Q8 + off, K8 + off, Vt8 + vtOff, G8 + off, nullptr, 0, out8 + off, n, NK, heads, r, 0, pvOvf);
    } else {
      af2Flash8hMsa12K<false><<<grid, 256, 49152, stream>>>(
          Q8 + off, K8 + off, Vt8 + vtOff, G8 + off, bias, biasStride, out8 + off, n, NK, heads, r, sw, pvOvf);
    }
  }
  return true;
}

void launchOutLn8(int transMode,
                  const uint8_t* O8, const __nv_fp8_e4m3* W8, float alpha, const float* ob,
                  __nv_bfloat16* m16, const float* lnScale, const float* lnOffset,
                  __nv_fp8_e4m3* xn8, float xnScale,
                  int N, int L, size_t live, cudaStream_t stream) {
  const size_t tot = (size_t)N * (size_t)L;
  const unsigned blocks = (unsigned)((tot + OL_R - 1) / OL_R);
  if (transMode == 1) {
    outLn8_12K<1><<<blocks, OL_NTH, OL8_SMEM, stream>>>(O8, W8, alpha, ob, m16, lnScale, lnOffset, xn8, xnScale, N, L, live);
  } else {
    outLn8_12K<2><<<blocks, OL_NTH, OL8_SMEM, stream>>>(O8, W8, alpha, ob, m16, lnScale, lnOffset, xn8, xnScale, N, L, live);
  }
}

}  // namespace af2msa8_12
#endif
