// The Hopper kernel of msa_rowqkvg90.h, in a unit of its own (built for every card, empty below sm_90a).
#define LF_TLS thread_local
#include "../../af3/src/tu_common.cuh"
#include "msa_rowqkvg90.h"
#include <algorithm>
#include <cstdio>

namespace rowqkvg90 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define M90_DEVI static __device__ __forceinline__
namespace {
M90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
M90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
M90_DEVI void barInitFence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
M90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
M90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
M90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
M90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2 = 0) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
M90_DEVI void prefetchMap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int N> M90_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
template <int N> M90_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
M90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
M90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
M90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
M90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N> M90_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
M90_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
M90_DEVI uint32_t e8x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi));
  return (uint32_t)r;
}
M90_DEVI uint32_t packH(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
M90_DEVI uint32_t habsMax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.NaN.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b & 0x7fff7fffu));
  return r;
}
M90_DEVI uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
M90_DEVI bool hOvfBad(uint32_t h) {
  return ((h & 0x7c00u) == 0x7c00u) || ((h & 0x7c000000u) == 0x7c000000u);
}
M90_DEVI void outTile(const CUtensorMap* m, uint32_t src, int c0, int row0) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(src), "r"(c0), "r"(row0), "r"(0) : "memory");
}
template <int OFFA, int OFFB, int SD>
M90_DEVI void mmaE8_128SS_h(uint32_t (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

}  // namespace
#endif

struct Lay {
  static constexpr int NCWG = 4, NTHR = (NCWG + 1) * 128, BM = 64 * NCWG, NSLOT = 2, NY = 3;
  static constexpr int X_O   = 0;                       // 65,536: two slabs [256 rows][128] e4m3
  static constexpr int W_O   = 65536;                   // 65,536: two weight slabs [128 n][256 k]
  static constexpr int Y_O   = W_O + NSLOT * 32768;     // 98,304: a ring of three [64][128 B] pieces for each group
  static constexpr int GB_O  = Y_O + NCWG * NY * 8192;  // 1,024
  static constexpr int BAR_O = GB_O + 1024;             // 128
  static constexpr int SMEM  = BAR_O + 128;
};
static_assert(Lay::SMEM <= 232448, "rowqkvg90K shared memory");

__global__ void __launch_bounds__(Lay::NTHR, 1) rowqkvg90K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = Lay;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem + L::X_O;
  uint8_t* sW = smem + L::W_O;
  float* sGb  = reinterpret_cast<float*>(smem + L::GB_O);
  uint64_t* bars   = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wFull  = bars;
  uint64_t* wEmpty = wFull + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  // Whole rounds: the block's own tiles, all eight weight slabs. The last round: `parts` blocks a tile, 8 / parts slabs each.
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nFull = p.full / stride;
  const bool tail = first < (p.tiles - p.full) * p.parts;
  const int nIter = nFull + (tail ? 1 : 0);
  const int tailTile = p.full + first / p.parts, tailN = 8 / p.parts, tailJ = (first % p.parts) * tailN;

  if (tid < 256) sGb[tid] = p.gb ? (p.gb[tid] * p.gbScale) : 0.f;
  if (tid == 0) {
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInitFence();
    prefetchMap(&p.tm_w);
    prefetchMap(&p.tm_o);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<24>();
    if (warp == 0 && lane == 0) {
      const int nW = nFull * 8 + (tail ? tailN : 0);
#pragma unroll 1
      for (int u = 0; u < nW; ++u) {
        const int j = u < nFull * 8 ? (u & 7) : tailJ + (u - nFull * 8);
        const int s = u & 1, ph = u >> 1;
        if (ph > 0) barWait(wEmpty + s, (uint32_t)(ph - 1) & 1u);
        const uint32_t dst = su(sW) + (uint32_t)s * 32768u;
        barExpect(wFull + s, 32768);
        tma3(dst,         &p.tm_w, wFull + s, 0,   j * 128);
        tma3(dst + 16384, &p.tm_w, wFull + s, 128, j * 128);
      }
    }
    __syncwarp();
    return;
  }

  regsInc<112>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  const bool elect = wiw == 0 && lane == 0;
  uint8_t* myY = smem + L::Y_O + cw * L::NY * 8192;
  const uint64_t dx0 = desc128(su(sX) + (uint32_t)(cw * 8192));
  const uint32_t xlo = (uint32_t)dx0, xhi = (uint32_t)(dx0 >> 32);
  const uint32_t uW0 = su(sW);
  uint32_t uW = 0, ovfH = 0u, yPos = 0u;

  for (int it = 0; it < nIter; ++it) {
    const bool isTail = it >= nFull;
    const int tile = isTail ? tailTile : first + it * stride;
    const int jLo = isTail ? tailJ : 0, jHi = isTail ? tailJ + tailN : 8;
    const long long tileRow0 = (long long)tile * L::BM + 64 * cw;
    {
      // LayerNorm: the warp's sixteen rows, one after another as before but read eight at a time.
      const int c0 = lane * 8;
      const float4 s0 = *reinterpret_cast<const float4*>(p.lnS + c0), s1 = *reinterpret_cast<const float4*>(p.lnS + c0 + 4);
      const float4 o0 = *reinterpret_cast<const float4*>(p.lnO + c0), o1 = *reinterpret_cast<const float4*>(p.lnO + c0 + 4);
      const float sc[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
      const float of[8] = { o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w };
      const int slab = c0 >> 7, in128 = c0 & 127, c16 = in128 >> 4, in16 = in128 & 8;
#pragma unroll 1
      for (int rb = 0; rb < 16; rb += 8) {
        uint4 u[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const long long gr = tileRow0 + wiw * 16 + rb + r;
          u[r] = gr < p.rows ? *reinterpret_cast<const uint4*>(p.msa + (size_t)gr * 256 + c0) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int lr = wiw * 16 + rb + r;
          float v[8];
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u[r]);
#pragma unroll
          for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(bp[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
          float sm = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) sm += v[e];
#pragma unroll
          for (int o = 16; o; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
          const float mean = sm * (1.f / 256.f);
          float q2 = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q2 += d * d; }
#pragma unroll
          for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
          if (!isfinite(q2)) ovfH |= 0x7c00u;
          const float inv = rsqrtf(q2 * (1.f / 256.f) + 1e-5f);
          const uint32_t p0 = e8x2(((v[0] - mean) * inv * sc[0] + of[0]) * 16.f, ((v[1] - mean) * inv * sc[1] + of[1]) * 16.f) |
                             (e8x2(((v[2] - mean) * inv * sc[2] + of[2]) * 16.f, ((v[3] - mean) * inv * sc[3] + of[3]) * 16.f) << 16);
          const uint32_t p1 = e8x2(((v[4] - mean) * inv * sc[4] + of[4]) * 16.f, ((v[5] - mean) * inv * sc[5] + of[5]) * 16.f) |
                             (e8x2(((v[6] - mean) * inv * sc[6] + of[6]) * 16.f, ((v[7] - mean) * inv * sc[7] + of[7]) * 16.f) << 16);
          const int sw = (c16 ^ (lr & 7)) << 4;
          *reinterpret_cast<uint2*>(sX + slab * 32768 + cw * 8192 + lr * 128 + sw + in16) = make_uint2(p0, p1);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    }

    auto issueJ = [&](uint32_t (&dst)[32], uint32_t u) __attribute__((always_inline)) {
      const uint32_t s = u & 1u;
      barWait(wFull + s, (u >> 1) & 1u);
      const uint64_t dw = desc128(uW0 + s * 32768u);
      const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
      wgFence();
      mmaE8_128SS_h<0,          0,          0>(dst, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<32,         32,         1>(dst, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<64,         64,         1>(dst, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<96,         96,         1>(dst, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<32768,      16384,      1>(dst, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<32768 + 32, 16384 + 32, 1>(dst, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<32768 + 64, 16384 + 64, 1>(dst, xlo, xhi, wlo, whi);
      mmaE8_128SS_h<32768 + 96, 16384 + 96, 1>(dst, xlo, xhi, wlo, whi);
      wgCommit();
    };

    auto storeJ = [&](const uint32_t (&a)[32], int j) __attribute__((always_inline)) {
      uint32_t peak0 = 0u, peak1 = 0u;
      const int kind = j >> 1, halfJ = j & 1;
      const float sc = (kind == 0) ? p.sQ : (kind == 1) ? p.sK : (kind == 2) ? p.sV : p.sG;
      // The ring holds three pieces; V takes two. Leave in flight only as many as do not lie where this one goes
      // (V's first half follows single pieces, its second half and the two after it follow a double one).
      if (elect) {
        if (j == 5)                         asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        else if (j == 4 || j == 6 || j == 7) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        else                                asm volatile("cp.async.bulk.wait_group.read 2;\n" ::: "memory");
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      uint8_t* y0 = myY + yPos * 8192u;
      yPos = yPos == 2u ? 0u : yPos + 1u;
      const int lr = wiw * 16 + g;
      const long long row0 = tileRow0;
      if (kind == 2) {
        uint8_t* y1 = myY + yPos * 8192u;
        yPos = yPos == 2u ? 0u : yPos + 1u;
        const uint32_t scH = packH(sc, sc);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint8_t* y = nb < 8 ? y0 : y1;
          const uint32_t off = ((((uint32_t)nb ^ (uint32_t)g) & 7u) << 4) + 4u * tig;
          const uint32_t v0 = hmul2(a[2 * nb], scH);
          const uint32_t v1 = hmul2(a[2 * nb + 1], scH);
          peak0 = habsMax2(peak0, v0);
          peak1 = habsMax2(peak1, v1);
          *reinterpret_cast<uint32_t*>(y + lr * 128 + off)       = v0;
          *reinterpret_cast<uint32_t*>(y + (lr + 8) * 128 + off) = v1;
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect && row0 < p.rows) {
          outTile(&p.tm_o, su(y0), 1024 + halfJ * 256, (int)row0);
          outTile(&p.tm_o, su(y1), 1024 + halfJ * 256 + 128, (int)row0);
        }
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int col = 8 * nb + 2 * tig;
          float b0 = 0.f, b1 = 0.f;
          if (kind == 3) { const float2 bv = *reinterpret_cast<const float2*>(sGb + halfJ * 128 + col); b0 = bv.x; b1 = bv.y; }
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&a[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&a[2 * nb + 1]));
          peak0 = habsMax2(peak0, a[2 * nb]);
          peak1 = habsMax2(peak1, a[2 * nb + 1]);
          const uint32_t off = ((((uint32_t)(nb >> 1) ^ (uint32_t)g) & 7u) << 4) + 8u * (nb & 1) + 2u * tig;
          *reinterpret_cast<uint16_t*>(y0 + lr * 128 + off)       = (uint16_t)e8x2(fmaf(f0.x, sc, b0), fmaf(f0.y, sc, b1));
          *reinterpret_cast<uint16_t*>(y0 + (lr + 8) * 128 + off) = (uint16_t)e8x2(fmaf(f1.x, sc, b0), fmaf(f1.y, sc, b1));
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect && row0 < p.rows)
          outTile(&p.tm_o, su(y0), (kind == 0 ? 0 : kind == 1 ? 512 : 1536) + halfJ * 128, (int)row0);
      }
      if (row0 + lr < p.rows) ovfH = habsMax2(ovfH, peak0);
      if (row0 + lr + 8 < p.rows) ovfH = habsMax2(ovfH, peak1);
      if (elect) asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    };

    uint32_t acc0[32], acc1[32];
#pragma unroll 1
    for (int j = jLo; j < jHi; j += 2) {
      const bool two = j + 1 < jHi;
      if (two) {
        issueJ(acc0, uW);
        issueJ(acc1, uW + 1u);
        wgWait1();
        fenceR(acc0);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + (uW & 1u));
        storeJ(acc0, j);
        wgWait0();
        fenceR(acc1);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + ((uW + 1u) & 1u));
        storeJ(acc1, j + 1);
        uW += 2u;
      } else {
        issueJ(acc0, uW);
        wgWait0();
        fenceR(acc0);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + (uW & 1u));
        storeJ(acc0, j);
        uW += 1u;
      }
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  if (hOvfBad(ovfH) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

bool ready() {
  static const bool ok = [] {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, rowqkvg90K) != cudaSuccess) { cudaGetLastError(); return false; }
    return a.ptxVersion == 90 && a.numRegs > 40;   // (an empty body has a handful of registers)
  }();
  return ok;
}

void launch(Params* p, int sms, cudaStream_t stream) {
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce(rowqkvg90K, a, (size_t)Lay::SMEM, "rowqkvg90::rowqkvg90K");
  const int grid = std::min(p->tiles, sms), rem = p->tiles % grid;
  p->full = p->tiles - rem;
  p->parts = 1;
  while (rem && p->parts < 8 && rem * p->parts * 2 <= grid) p->parts *= 2;
  rowqkvg90K<<<(unsigned)grid, Lay::NTHR, Lay::SMEM, stream>>>(*p);
}

}  // namespace rowqkvg90
