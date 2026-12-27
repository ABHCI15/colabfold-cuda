// Hopper (sm_90a) WGMMA + TMA triangle input and output kernels for RFD4-Proteina (C=384, H=256).
// Adapted from af3/src/tinw90.cuh (tinw90F16PPK) and af3/src/toutw90.cuh (toutW90F16R3K) for
// RFD4P's half-precision pair/plane layout, RAW folded LayerNorm fixup, optional zBias/pairMask,
// padded odd-length grid (gn/gnp), and fused next-stage LayerNorm (statsOut or half/F8 nextNorm).
#ifndef RFD4P_HOPPER_TRI
#define RFD4P_HOPPER_TRI 1
#endif

#include <algorithm>
#include <atomic>
#include <utility>
#include "../../af3/src/tu_common.cuh"
#include "../../af3/src/tr90_ptx.cuh"

namespace rfd4p {

namespace tri90 {

struct GridRow0 { unsigned i0, j0; };

__device__ __forceinline__ GridRow0 gridRow0(size_t row0, unsigned np) {
  const size_t i = row0 / np;
  return {(unsigned)i, (unsigned)(row0 - i * np)};
}

__device__ __forceinline__ bool gridPair(GridRow0 g, unsigned off, unsigned n, unsigned np, size_t& r) {
  unsigned i = g.i0, j = g.j0 + off;
  if (np >= 128) {
    if (j >= np) { j -= np; ++i; }
  } else {
    const unsigned w = j / np;
    i += w;
    j -= w * np;
  }
  r = (size_t)i * n + j;
  return i < n && j < n;
}

__device__ __forceinline__ bool pairAt(size_t q, size_t row0, size_t limit, GridRow0 g0,
                                       unsigned gn, unsigned gnp, size_t& r) {
  if (q >= limit) return false;
  if (!gnp) { r = q; return true; }
  return gridPair(g0, (unsigned)(q - row0), gn, gnp, r);
}

#if LF_TR90 && RFD4P_HOPPER_TRI

__device__ __forceinline__ float sigmH(float v) {
  float th;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v));
  return fmaf(0.5f, th, 0.5f);
}

__device__ __forceinline__ void tmaLoad2D(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(tr90::su(bar)), "r"(c0), "r"(c1) : "memory");
}

__device__ __forceinline__ void tma3Mcast(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(tr90::su(bar)), "r"(c0), "r"(c1), "r"(0), "h"(mask) : "memory");
}

__device__ __forceinline__ void barArriveRemote(uint64_t* bar, uint32_t peer) {
  uint32_t raddr;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(raddr) : "r"(tr90::su(bar)), "r"(peer));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(raddr) : "memory");
}

__device__ __forceinline__ void ldsmX4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldsmX4T(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void stsmX4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ uint4 transpose4x4(uint4 v, int q) {
  const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (q & 1) ? v.x : v.y, 1);
  const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (q & 1) ? v.z : v.w, 1);
  const uint32_t p0 = (q & 1) ? s01 : v.x, p1 = (q & 1) ? v.y : s01;
  const uint32_t q0 = (q & 1) ? s23 : v.z, q1 = (q & 1) ? v.w : s23;
  const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (q & 2) ? p0 : q0, 2);
  const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (q & 2) ? p1 : q1, 2);
  return (q & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
}

__device__ __forceinline__ float2 f2FromH2(uint32_t u) {
  return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

template <int SD>
__device__ __forceinline__ void wgmmaF16N192(float (&d)[96], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 0, 1, 1, 0, 0;\n"
        : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
          "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
          "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
          "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
          "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
          "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
          "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
          "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
          "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
          "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
          "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
          "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95])
        : "l"(da), "l"(db));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n192k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
          "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
          "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
          "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
          "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95])
        : "l"(da), "l"(db));
  }
}

template <int SD>
__device__ __forceinline__ void stepF16N192(float (&acc)[96], uint32_t a0, uint32_t b0) {
  tr90::wgFence();
  wgmmaF16N192<SD>(acc, tr90::desc(a0), tr90::desc(b0));
  wgmmaF16N192<1>(acc, tr90::desc(a0 + 32), tr90::desc(b0 + 32));
  wgmmaF16N192<1>(acc, tr90::desc(a0 + 64), tr90::desc(b0 + 64));
  wgmmaF16N192<1>(acc, tr90::desc(a0 + 96), tr90::desc(b0 + 96));
  tr90::wgCommit();
}

template <int N>
__device__ __forceinline__ void wgWait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

template <int... I>
__device__ __forceinline__ void product16C384(float (&acc)[64], const uint32_t (&a)[24][4], uint64_t d,
                                              std::integer_sequence<int, I...>) {
  ([&] {
    if constexpr (I == 0) tr90::mmaRS0<0>(acc, a[0], (uint32_t)d, (uint32_t)(d >> 32));
    else tr90::mmaRS<(I / 4) * 16384 + (I % 4) * 32>(acc, a[I], (uint32_t)d, (uint32_t)(d >> 32));
  }(), ...);
}

__device__ __forceinline__ float4 quad4H(const half* p) {
  const __half2* h = reinterpret_cast<const __half2*>(p);
  const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void store4T(half* p, float4 v) {
  __half2* h = reinterpret_cast<__half2*>(p);
  h[0] = __floats2half2_rn(v.x, v.y);
  h[1] = __floats2half2_rn(v.z, v.w);
}

__device__ __forceinline__ void store4T(__nv_fp8_e4m3* p, float4 v) {
  const __nv_fp8x2_e4m3 lo(make_float2(v.x, v.y)), hi(make_float2(v.z, v.w));
  *reinterpret_cast<uint32_t*>(p) = (uint32_t)lo.__x | ((uint32_t)hi.__x << 16);
}

#endif  // LF_TR90

// =========================================================================
// triIn90: 3-WG persistent RS-WGMMA (A in registers, B via TMA 128B swizzle)
// C = 384 (KS = 6, K16 = 24), H = 256 (NAB = 8, NT = 11), NSLOT = 2
// SMEM = 2 * 98304 + 32768 + 128 = 229504 B (224.1 KiB <= 227 KiB)
// =========================================================================
struct TriIn90Params {
  CUtensorMap mw;     // [NT*128 (n)][384 (k)] f16, box {64, 128, 1}, 128B swizzle
  CUtensorMap ma, mb; // [256 (ch)][cs (pair)] f16, box {64, 32, 1}, 128B swizzle
  const half* X;
  const float* mask;
  half* t2;
  const float2* stats;
  const float2* uv;
  size_t pp, cs;
  int rowTiles;
  unsigned gn, gnp;
};

constexpr int TI_C = 384;
constexpr int TI_H = 256;
[[maybe_unused]] constexpr int TI_KS = TI_C / 64;
[[maybe_unused]] constexpr int TI_K16 = TI_C / 16;
constexpr int TI_NAB = TI_H / 32;
constexpr int TI_NT = TI_NAB + TI_C / 128;
constexpr int TI_SLOT = 128 * TI_C * 2;
constexpr int TI_SMEM = 2 * TI_SLOT + 32768 + 128;
static_assert(TI_SMEM <= 232448, "triIn90 shared memory exceeds Hopper 227 KiB");

template <bool RAW, bool CL2>
__global__ void __launch_bounds__(384, 1)
triIn90K(const __grid_constant__ TriIn90Params p) {
#if LF_TR90 && RFD4P_HOPPER_TRI
  using namespace tr90;
  constexpr int SLOTS_PER_IT = TI_NT + 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full  = reinterpret_cast<uint64_t*>(smem + 2 * TI_SLOT + 32768);
  uint64_t* empty = full + 2;
  uint64_t* order = empty + 2;

  const int tid = threadIdx.x;
  const int group = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const uint32_t rank = CL2 ? (blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  const int clId = CL2 ? ((int)blockIdx.x >> 1) : (int)blockIdx.x;
  const int clStride = CL2 ? ((int)gridDim.x >> 1) : (int)gridDim.x;
  const int clTiles = CL2 ? ((p.rowTiles + 1) / 2) : p.rowTiles;
  const int count = (clTiles - clId + clStride - 1) / clStride;

  if (tid == 0) {
    for (int s = 0; s < 2; ++s) {
      barInit(full + s, 1);
      barInit(empty + s, CL2 ? 4 : 2);
    }
    barInit(order + 0, 1);
    barInit(order + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }

  if (group == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      barArrive(order + 0);
      for (int i = 0; i < count * SLOTS_PER_IT; ++i) {
        const int s = i & 1, cyc = i >> 1;
        const int rem = i % SLOTS_PER_IT;
        if (cyc > 0) barWait(empty + s, (cyc - 1) & 1);
        if (rem == 0) {
          barArrive(full + s);
          continue;
        }
        const int t = rem - 1;
        barExpect(full + s, (uint32_t)(TI_KS * 16384));
#pragma unroll
        for (int k = 0; k < TI_KS; ++k) {
          const uint32_t dst = su(smem) + (uint32_t)(s * TI_SLOT + k * 16384);
          if constexpr (CL2) {
            if (rank == 0u) tma3Mcast(dst, &p.mw, full + s, k * 64, t * 128, 3u);
          } else {
            tma3(dst, &p.mw, full + s, k * 64, t * 128);
          }
        }
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = group - 1, wt = tid & 127, warp = wt >> 5, lane = wt & 31;
  const int g = lane >> 2, q = lane & 3;
  const uint32_t outBase = su(smem) + (uint32_t)(2 * TI_SLOT);

  auto arriveEmpty = [&](int s) {
    if (wt == 0) {
      barArrive(empty + s);
      if constexpr (CL2) barArriveRemote(empty + s, peer);
    }
  };

  int ordStep = 0;
  for (int it = 0; it < count; ++it) {
    const int seq = it * SLOTS_PER_IT;
    const int rt = CL2 ? ((clId + it * clStride) * 2 + (int)rank) : (clId + it * clStride);
    const size_t row0 = (size_t)rt * 128 + (size_t)wg * 64;
    const GridRow0 g0 = p.gnp ? gridRow0(row0, p.gnp) : GridRow0{0, 0};

    const size_t qa = row0 + (size_t)(16 * warp + g), qb = qa + 8;
    size_t pa = 0, pb = 0;
    const bool oka = pairAt(qa, row0, p.pp, g0, p.gn, p.gnp, pa);
    const bool okb = pairAt(qb, row0, p.pp, g0, p.gn, p.gnp, pb);
    const float m0 = oka ? (p.mask ? __ldg(p.mask + pa) : 1.f) : 0.f;
    const float m1 = okb ? (p.mask ? __ldg(p.mask + pb) : 1.f) : 0.f;
    float2 s0 = make_float2(0.f, 0.f), s1 = make_float2(0.f, 0.f);
    if constexpr (RAW) {
      if (oka) s0 = __ldg(p.stats + pa);
      if (okb) s1 = __ldg(p.stats + pb);
    }

    // Load 64 half rows of X directly into SMEM slot s0 via 32 concurrent LDG.128 streams,
    // then ldmatrix.x4 into a[24][4] held in registers across all 11 weight tiles.
    const int s0Slot = seq & 1;
    barWait(full + s0Slot, (seq >> 1) & 1);
    {
      const uint32_t base0 = su(smem) + (uint32_t)(s0Slot * TI_SLOT);
      const int rowInW = lane >> 3, sub = lane & 7;
#pragma unroll 1
      for (int r4 = 0; r4 < 16; r4 += 4) {
        const int rr = 16 * warp + r4 + rowInW;
        const int srow = wg * 64 + rr;
        size_t src = 0;
        const bool ok = pairAt(row0 + (size_t)rr, row0, p.pp, g0, p.gn, p.gnp, src);
        const half* rp = ok ? (p.X + src * TI_C) : nullptr;
        const uint32_t rowOff = (uint32_t)srow * 128u + (((uint32_t)sub ^ ((uint32_t)srow & 7u)) << 4);
#pragma unroll
        for (int sl = 0; sl < TI_KS; ++sl) {
          const uint4 v = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (sub << 3)))
                             : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t dst = base0 + (uint32_t)(sl * 16384) + rowOff;
          asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
    }
    barSync(1 + wg);

    uint32_t a[TI_K16][4];
    const int srowLd = wg * 64 + 16 * warp + (lane & 15);
#pragma unroll
    for (int k = 0; k < TI_K16; ++k) {
      const uint32_t chunk = (uint32_t)(2 * (k & 3) + (lane >> 4));
      const uint32_t addr = su(smem) + (uint32_t)(s0Slot * TI_SLOT + (k >> 2) * 16384)
                          + (uint32_t)srowLd * 128u + ((chunk ^ ((uint32_t)srowLd & 7u)) << 4);
      ldsmX4(a[k][0], a[k][1], a[k][2], a[k][3], addr);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    arriveEmpty(s0Slot);

#pragma unroll 1
    for (int t = 0; t < TI_NT; ++t) {
      const int idx = seq + 1 + t, s = idx & 1;
      barWait(order + wg, ordStep & 1);
      barWait(full + s, (idx >> 1) & 1);
      float acc[64];
#pragma unroll
      for (int k = 0; k < TI_K16; ++k) { fenceR4(a[k]); }
      wgFence();
      product16C384(acc, a, desc(su(smem) + (uint32_t)(s * TI_SLOT)), std::make_integer_sequence<int, TI_K16>{});
      wgCommit();
      wgWait0();
      fenceF(acc);
#pragma unroll
      for (int k = 0; k < TI_K16; ++k) { fenceR4(a[k]); }
      arriveEmpty(s);
      if (wt == 0) barArrive(order + (1 - wg));
      ++ordStep;

      if (row0 >= p.cs) continue;

      if constexpr (RAW) {
        const float2* uvt = p.uv + (size_t)t * 128 + 2 * q;
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) {
          const float2 c0 = __ldg(uvt + 8 * jj);
          const float2 c1 = __ldg(uvt + 8 * jj + 1);
          acc[4 * jj + 0] = (acc[4 * jj + 0] - s0.x * c0.x) * s0.y + c0.y;
          acc[4 * jj + 1] = (acc[4 * jj + 1] - s0.x * c1.x) * s0.y + c1.y;
          acc[4 * jj + 2] = (acc[4 * jj + 2] - s1.x * c0.x) * s1.y + c0.y;
          acc[4 * jj + 3] = (acc[4 * jj + 3] - s1.x * c1.x) * s1.y + c1.y;
        }
      }

      if (t < TI_NAB) {
        const uint32_t base = outBase + (uint32_t)((2 * wg + (t & 1)) * 8192);
        if (wt == 0) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        barSync(1 + wg);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          uint32_t r[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int j = (h / 2) * 8 + (h % 2) * 2 + i / 2;
            const int u = 4 * j + (i & 1) * 2;
            const float m = (i & 1) ? m1 : m0;
            r[i] = packH(acc[u] * sigmH(acc[u + 16]) * m, acc[u + 1] * sigmH(acc[u + 17]) * m);
          }
          const int ch = 8 * h + (lane >> 4) * 4 + ((lane & 7) >> 1);
          const uint32_t dst = base + (uint32_t)((lane & 1) * 4096) + swz(ch, 32 * warp + (lane & 8) * 2);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(dst), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (wt == 0) {
          auto tmaStore = [&](const CUtensorMap* map, uint32_t src) {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, 0}], [%1];\n"
                         :: "l"(map), "r"(src), "r"((int)row0), "r"(t * 32) : "memory");
          };
          tmaStore(&p.ma, base);
          tmaStore(&p.mb, base + 4096);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      } else {
        // Gate tiles use the vectorGate 4x4 column permutation in W90/uv90 so each lane writes 4 coalesced uint4s.
        const int c0 = (t - TI_NAB) * 128 + 8 * q;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint4 va, vb;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int u = 16 * j + 4 * i;
            reinterpret_cast<half2*>(&va)[i] = __floats2half2_rn(acc[u], acc[u + 1]);
            reinterpret_cast<half2*>(&vb)[i] = __floats2half2_rn(acc[u + 2], acc[u + 3]);
          }
          if (qa < p.pp) *reinterpret_cast<uint4*>(p.t2 + qa * TI_C + c0 + j * 32) = va;
          if (qb < p.pp) *reinterpret_cast<uint4*>(p.t2 + qb * TI_C + c0 + j * 32) = vb;
        }
      }
    }
  }
  if (wt == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#endif
}

// =========================================================================
// triOut90: 1-WG (128 thr, 2 CTAs/SM) TMA 2D + WGMMA m64n192k16.f32.f16.f16
// cH = 256 (NSL = 4), cZ = 384 (BN = 192, 2 blocks), W_RING = 3
// SMEM = 32768 + 73728 + 128 = 106624 B (104.1 KiB -> 2 CTAs/SM on Hopper)
// =========================================================================
struct TriOut90Params {
  CUtensorMap mprod;  // [256 (ch)][ps (pair)] f16, box {64, 64}, 128B swizzle
  CUtensorMap mw;     // [384 (n)][256 (k)] f16, box {64, 192}, 128B swizzle
  const float* cnScale;
  const float* cnOffset;
  const float* zBias;
  const half* gate;
  const float* pairMask;
  half* z;
  void* nextNorm;
  const float* nextW;
  const float* nextB;
  float2* statsOut;
  size_t rows;
  int tiles;
  unsigned gn, gnp;
};

constexpr int TO_CH = 256;
constexpr int TO_CZ = 384;
constexpr int TO_NSL = TO_CH / 64;
constexpr int TO_BN = TO_CZ / 2;
constexpr int TO_WRING = 3;
constexpr int TO_ABYTES = TO_NSL * 8192;
constexpr int TO_WSTG = TO_BN * 64 * 2;
constexpr int TO_PHASEC = TO_WRING * TO_WSTG;
constexpr int TO_BARO = TO_ABYTES + TO_PHASEC;
constexpr int TO_SMEM = TO_BARO + 128;
static_assert(TO_WSTG + 2 * TO_CH * 4 <= TO_PHASEC, "triOut90 sG/sB fits behind sW[0]");
static_assert(TO_SMEM <= 116224, "triOut90 shared memory exceeds 2 CTAs/SM budget");

template <class TN, bool OUT_NORM>
__global__ void __launch_bounds__(128, 2)
triOut90K(const __grid_constant__ TriOut90Params p) {
#if LF_TR90 && RFD4P_HOPPER_TRI
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sTail = sm + TO_ABYTES;
  uint8_t* sProd = sTail;
  float* sG = reinterpret_cast<float*>(sTail + TO_WSTG);
  float* sB = sG + TO_CH;
  uint8_t* sW = sTail;

  uint64_t* bP = reinterpret_cast<uint64_t*>(sm + TO_BARO);
  uint64_t* bW = bP + 2;

  constexpr int WRING = OUT_NORM ? 2 : TO_WRING;
  half* sZ0H = reinterpret_cast<half*>(sTail + 2 * TO_WSTG);
  half* sZ1H = reinterpret_cast<half*>(sA);

  const int tid = threadIdx.x;
  const int wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int tile = (int)blockIdx.x;
  if (tile >= p.tiles) return;
  const size_t row0 = (size_t)tile * 64;

  for (int i = tid; i < TO_CH; i += 128) {
    sG[i] = p.cnScale ? p.cnScale[i] : 1.f;
    sB[i] = p.cnOffset ? p.cnOffset[i] : 0.f;
  }
  if (tid == 0) {
    barInit(bP + 0, 1);
    barInit(bP + 1, 1);
#pragma unroll
    for (int s = 0; s < WRING; ++s) barInit(bW + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(bP + 0, 8192);
    tmaLoad2D(su(sProd), &p.mprod, bP + 0, (int)row0, 0);
    barExpect(bP + 1, 8192);
    tmaLoad2D(su(sProd + 8192), &p.mprod, bP + 1, (int)row0, 64);
  }
  __syncthreads();

  // Phase A: TMA stream prod [256][ps] -> transpose into sA [4][64][64] + exact 2-pass center-norm.
  const uint32_t sP_u = su(sProd), sA_u = su(sA);
  const int srow = 16 * wiw + r8 + 8 * (m & 1);
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int sl = 0; sl < TO_NSL; ++sl) {
    const int cur = sl & 1, ph = (sl >> 1) & 1;
    barWait(bP + cur, ph);
    const uint32_t slabP = sP_u + (uint32_t)(cur * 8192);
    const uint32_t slabA = sA_u + (uint32_t)(sl * 8192);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t ch = (uint32_t)(16 * ks + 8 * (m >> 1) + r8);
      const uint32_t chunk = (uint32_t)(2 * wiw + (m & 1));
      uint32_t r0, r1, r2, r3;
      ldsmX4T(r0, r1, r2, r3, slabP + ch * 128u + ((chunk ^ (ch & 7u)) << 4));
      const float2 a0 = f2FromH2(r0), b0 = f2FromH2(r1), a1 = f2FromH2(r2), b1 = f2FromH2(r3);
      sa += (a0.x + a0.y) + (a1.x + a1.y);
      sb += (b0.x + b0.y) + (b1.x + b1.y);
      const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
      stsmX4(slabA + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4), r0, r1, r2, r3);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      if (sl + 2 < TO_NSL) {
        barExpect(bP + cur, 8192);
        tmaLoad2D(su(sProd + cur * 8192), &p.mprod, bP + cur, (int)row0, (sl + 2) * 64);
      } else if (sl == TO_NSL - 1) {
        // Overlap first weight slab TMA with center-norm variance + normalization.
        barExpect(bW + 0, TO_WSTG);
        tmaLoad2D(su(sW), &p.mw, bW + 0, 0, 0);
      }
    }
  }
  sa += __shfl_xor_sync(0xffffffffu, sa, 1);
  sa += __shfl_xor_sync(0xffffffffu, sa, 2);
  sb += __shfl_xor_sync(0xffffffffu, sb, 1);
  sb += __shfl_xor_sync(0xffffffffu, sb, 2);
  const float invCH = 1.f / (float)TO_CH;
  const float mA = sa * invCH, mB = sb * invCH;

  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int sl = 0; sl < TO_NSL; ++sl) {
    const uint32_t slabA = sA_u + (uint32_t)(sl * 8192);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
      const uint32_t addr = slabA + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4);
      uint32_t r0, r1, r2, r3;
      ldsmX4(r0, r1, r2, r3, addr);
      const float2 a0 = f2FromH2(r0), b0 = f2FromH2(r1), a1 = f2FromH2(r2), b1 = f2FromH2(r3);
      const float da0 = a0.x - mA, da1 = a0.y - mA, da2 = a1.x - mA, da3 = a1.y - mA;
      const float db0 = b0.x - mB, db1 = b0.y - mB, db2 = b1.x - mB, db3 = b1.y - mB;
      va = fmaf(da0, da0, fmaf(da1, da1, fmaf(da2, da2, fmaf(da3, da3, va))));
      vb = fmaf(db0, db0, fmaf(db1, db1, fmaf(db2, db2, fmaf(db3, db3, vb))));
    }
  }
  va += __shfl_xor_sync(0xffffffffu, va, 1);
  va += __shfl_xor_sync(0xffffffffu, va, 2);
  vb += __shfl_xor_sync(0xffffffffu, vb, 1);
  vb += __shfl_xor_sync(0xffffffffu, vb, 2);
  const float rA = rsqrtf(va * invCH + 1e-5f);
  const float rB = rsqrtf(vb * invCH + 1e-5f);

#pragma unroll
  for (int sl = 0; sl < TO_NSL; ++sl) {
    const uint32_t slabA = sA_u + (uint32_t)(sl * 8192);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
      const uint32_t addr = slabA + (uint32_t)srow * 128u + ((gran ^ ((uint32_t)srow & 7u)) << 4);
      uint32_t r0, r1, r2, r3;
      ldsmX4(r0, r1, r2, r3, addr);
      const int k0 = sl * 64 + ks * 16 + 2 * q;
      const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
      const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
      const float2 a0 = f2FromH2(r0), b0 = f2FromH2(r1), a1 = f2FromH2(r2), b1 = f2FromH2(r3);
      const uint32_t h0 = packH(fmaf((a0.x - mA) * rA, g0.x, c0.x), fmaf((a0.y - mA) * rA, g0.y, c0.y));
      const uint32_t h1 = packH(fmaf((b0.x - mB) * rB, g0.x, c0.x), fmaf((b0.y - mB) * rB, g0.y, c0.y));
      const uint32_t h2 = packH(fmaf((a1.x - mA) * rA, g1.x, c1.x), fmaf((a1.y - mA) * rA, g1.y, c1.y));
      const uint32_t h3 = packH(fmaf((b1.x - mB) * rB, g1.x, c1.x), fmaf((b1.y - mB) * rB, g1.y, c1.y));
      stsmX4(addr, h0, h1, h2, h3);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  // Phase B/C: stream Wout [384][256] directly via 2D TMA through 3-stage ring into WGMMA m64n192k16.
  const uint32_t sW_u = su(sW);
  const GridRow0 g0 = p.gnp ? gridRow0(row0, p.gnp) : GridRow0{0, 0};
  const size_t place0 = row0 + (size_t)(16 * wiw + g), place1 = place0 + 8;
  size_t pair0 = 0, pair1 = 0;
  const bool v0 = pairAt(place0, row0, p.rows, g0, p.gn, p.gnp, pair0);
  const bool v1 = pairAt(place1, row0, p.rows, g0, p.gn, p.gnp, pair1);
  const bool live0 = v0 && (!p.pairMask || __ldg(p.pairMask + pair0) != 0.f);
  const bool live1 = v1 && (!p.pairMask || __ldg(p.pairMask + pair1) != 0.f);

  float sum0 = 0.f, sq0 = 0.f, sum1 = 0.f, sq1 = 0.f;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  int wTick = 0;
  if (tid == 0) {
#pragma unroll
    for (int s = 1; s < WRING; ++s) {
      barExpect(bW + s, TO_WSTG);
      tmaLoad2D(su(sW + s * TO_WSTG), &p.mw, bW + s, (s % TO_NSL) * 64, (s / TO_NSL) * TO_BN);
    }
  }

  auto gateAdd2H = [](uint32_t zx, uint32_t gx, float a0, float a1) -> uint32_t {
    const float2 zf = f2FromH2(zx), gf = f2FromH2(gx);
    return packH(zf.x + a0 * sigmH(gf.x), zf.y + a1 * sigmH(gf.y));
  };
  auto accumStats = [](uint4 v, float& sm_, float& sq_) {
    const float2 a = f2FromH2(v.x), b = f2FromH2(v.y), c = f2FromH2(v.z), d = f2FromH2(v.w);
    sm_ += (a.x + a.y) + (b.x + b.y) + (c.x + c.y) + (d.x + d.y);
    sq_ = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y,
          fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(d.x, d.x, fmaf(d.y, d.y, sq_))))))));
  };

#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    constexpr int NG = TO_BN / 32;
    const int colBase = nb * TO_BN;
    uint4 g0v[NG], z0v[NG];
    float acc[TO_BN / 2];

    {
      const int cur = wTick % WRING, ph = (wTick / WRING) & 1;
      barWait(bW + cur, ph);
      stepF16N192<0>(acc, sA_u, sW_u + (uint32_t)(cur * TO_WSTG));
      ++wTick;
    }
#pragma unroll
    for (int ks = 1; ks < TO_NSL; ++ks) {
      const int cur = wTick % WRING, ph = (wTick / WRING) & 1;
      barWait(bW + cur, ph);
      stepF16N192<1>(acc, sA_u + (uint32_t)(ks * 8192), sW_u + (uint32_t)(cur * TO_WSTG));
      const int oldT = wTick - (WRING - 1), nxtT = oldT + WRING;
      if (ks >= (WRING - 1) && (nxtT / TO_NSL) < 2) {
        wgWait<WRING - 1>();
        if (tid == 0) {
          const int rslot = oldT % WRING;
          barExpect(bW + rslot, TO_WSTG);
          tmaLoad2D(su(sW + rslot * TO_WSTG), &p.mw, bW + rslot, (nxtT % TO_NSL) * 64, (nxtT / TO_NSL) * TO_BN);
        }
      }
      ++wTick;
    }
    {
      const half* gp0 = live0 ? (p.gate + place0 * TO_CZ + colBase + q * 8) : nullptr;
      const half* zp0 = v0 ? (p.z + pair0 * TO_CZ + colBase + q * 8) : nullptr;
#pragma unroll
      for (int gg = 0; gg < NG; ++gg) {
        const size_t off = (size_t)gg * 32;
        g0v[gg] = gp0 ? __ldg(reinterpret_cast<const uint4*>(gp0 + off)) : z4;
        z0v[gg] = zp0 ? *reinterpret_cast<const uint4*>(zp0 + off) : z4;
      }
    }
    wgWait<0>();
    tr90::fenceF(acc);
    if constexpr (OUT_NORM) {
      if (nb == 1) __syncthreads();  // sA finished WGMMA across all warps; safe to reuse as sZ1H
    }
    if (nb == 0 && tid == 0) {
#pragma unroll
      for (int e = WRING - 1; e >= 1; --e) {
        const int oldT = wTick - e, nxtT = oldT + WRING;
        if ((nxtT / TO_NSL) < 2) {
          const int rslot = oldT % WRING;
          barExpect(bW + rslot, TO_WSTG);
          tmaLoad2D(su(sW + rslot * TO_WSTG), &p.mw, bW + rslot, (nxtT % TO_NSL) * 64, (nxtT / TO_NSL) * TO_BN);
        }
      }
    }

    // Pre-issue row1 loads while computing row0 epilogue.
    uint4 g1v[NG], z1v[NG];
    const half* gp1 = live1 ? (p.gate + place1 * TO_CZ + colBase + q * 8) : nullptr;
    half* zp0w = live0 ? (p.z + pair0 * TO_CZ + colBase + q * 8) : nullptr;
    half* zp1r = v1 ? (p.z + pair1 * TO_CZ + colBase + q * 8) : nullptr;
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const size_t off = (size_t)gg * 32;
      g1v[gg] = gp1 ? __ldg(reinterpret_cast<const uint4*>(gp1 + off)) : z4;
      z1v[gg] = zp1r ? *reinterpret_cast<const uint4*>(zp1r + off) : z4;
    }

    const int rl0 = 16 * wiw + g, rl1 = rl0 + 8;
    half* sZH = (nb == 0) ? sZ0H : sZ1H;
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const int b = gg * 16;
      const int cb = colBase + gg * 32;
      float2 zb0 = make_float2(0.f, 0.f), zb1 = zb0, zb2 = zb0, zb3 = zb0;
      if (p.zBias) {
        zb0 = __ldg(reinterpret_cast<const float2*>(p.zBias + cb + 2 * q));
        zb1 = __ldg(reinterpret_cast<const float2*>(p.zBias + cb + 8 + 2 * q));
        zb2 = __ldg(reinterpret_cast<const float2*>(p.zBias + cb + 16 + 2 * q));
        zb3 = __ldg(reinterpret_cast<const float2*>(p.zBias + cb + 24 + 2 * q));
      }
      const uint4 tg0 = transpose4x4(g0v[gg], q);
      const uint4 zg0 = transpose4x4(z0v[gg], q);
      uint4 o0;
      o0.x = gateAdd2H(zg0.x, tg0.x, acc[b + 0] + zb0.x, acc[b + 1] + zb0.y);
      o0.y = gateAdd2H(zg0.y, tg0.y, acc[b + 4] + zb1.x, acc[b + 5] + zb1.y);
      o0.z = gateAdd2H(zg0.z, tg0.z, acc[b + 8] + zb2.x, acc[b + 9] + zb2.y);
      o0.w = gateAdd2H(zg0.w, tg0.w, acc[b + 12] + zb3.x, acc[b + 13] + zb3.y);
      const uint4 out0 = transpose4x4(o0, q);
      const uint4 res0 = live0 ? out0 : z0v[gg];
      if (live0) *reinterpret_cast<uint4*>(zp0w + (size_t)gg * 32) = out0;
      if constexpr (!OUT_NORM) {
        if (v0) accumStats(res0, sum0, sq0);
      } else {
        if (v0) *reinterpret_cast<uint4*>(sZH + rl0 * TO_BN + gg * 32 + q * 8) = res0;
      }

      const uint4 tg1 = transpose4x4(g1v[gg], q);
      const uint4 zg1 = transpose4x4(z1v[gg], q);
      uint4 o1;
      o1.x = gateAdd2H(zg1.x, tg1.x, acc[b + 2] + zb0.x, acc[b + 3] + zb0.y);
      o1.y = gateAdd2H(zg1.y, tg1.y, acc[b + 6] + zb1.x, acc[b + 7] + zb1.y);
      o1.z = gateAdd2H(zg1.z, tg1.z, acc[b + 10] + zb2.x, acc[b + 11] + zb2.y);
      o1.w = gateAdd2H(zg1.w, tg1.w, acc[b + 14] + zb3.x, acc[b + 15] + zb3.y);
      const uint4 out1 = transpose4x4(o1, q);
      const uint4 res1 = live1 ? out1 : z1v[gg];
      if (live1) *reinterpret_cast<uint4*>(zp1r + (size_t)gg * 32) = out1;
      if constexpr (!OUT_NORM) {
        if (v1) accumStats(res1, sum1, sq1);
      } else {
        if (v1) *reinterpret_cast<uint4*>(sZH + rl1 * TO_BN + gg * 32 + q * 8) = res1;
      }
    }
  }

  // Phase 3: emit 1-pass LayerNorm stats or 2-pass nextNorm directly from SMEM (zero global z re-read).
  if constexpr (!OUT_NORM) {
    if (p.statsOut) {
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sq0  += __shfl_xor_sync(0xffffffffu, sq0, 1);  sq0  += __shfl_xor_sync(0xffffffffu, sq0, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
      sq1  += __shfl_xor_sync(0xffffffffu, sq1, 1);  sq1  += __shfl_xor_sync(0xffffffffu, sq1, 2);
      if (q == 0) {
        const float invCZ = 1.f / (float)TO_CZ;
        if (v0) {
          const float m0 = sum0 * invCZ;
          p.statsOut[pair0] = make_float2(m0, rsqrtf(fmaxf(sq0 * invCZ - m0 * m0, 0.f) + 1e-5f));
        }
        if (v1) {
          const float m1 = sum1 * invCZ;
          p.statsOut[pair1] = make_float2(m1, rsqrtf(fmaxf(sq1 * invCZ - m1 * m1, 0.f) + 1e-5f));
        }
      }
    }
  } else {
    __syncwarp();
    constexpr int Q = TO_CZ / 128;
    TN* nextNorm = reinterpret_cast<TN*>(p.nextNorm);
    float4 nw[Q], nbv[Q];
#pragma unroll
    for (int qi = 0; qi < Q; ++qi) {
      const int c0 = qi * 128 + lane * 4;
      nw[qi]  = p.nextW ? __ldg(reinterpret_cast<const float4*>(p.nextW + c0)) : make_float4(1.f, 1.f, 1.f, 1.f);
      nbv[qi] = p.nextB ? __ldg(reinterpret_cast<const float4*>(p.nextB + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    for (int mi = 0; mi < 16; ++mi) {
      const int rl = wiw * 16 + mi;
      size_t row = 0;
      if (!pairAt(row0 + (size_t)rl, row0, p.rows, g0, p.gn, p.gnp, row)) continue;
      float4 v[Q];
      float sum = 0.f;
#pragma unroll
      for (int qi = 0; qi < Q; ++qi) {
        const int c0 = qi * 128 + lane * 4;
        const half* srcH = (c0 < TO_BN) ? (sZ0H + rl * TO_BN + c0) : (sZ1H + rl * TO_BN + (c0 - TO_BN));
        v[qi] = quad4H(srcH);
        sum += v[qi].x + v[qi].y + v[qi].z + v[qi].w;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      const float mean = sum / (float)TO_CZ;
      float var = 0.f;
#pragma unroll
      for (int qi = 0; qi < Q; ++qi) {
        const float d0 = v[qi].x - mean, d1 = v[qi].y - mean, d2 = v[qi].z - mean, d3 = v[qi].w - mean;
        var += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
      const float inv = rsqrtf(var / (float)TO_CZ + 1e-5f);
      if (p.statsOut && lane == 0) p.statsOut[row] = make_float2(mean, inv);
#pragma unroll
      for (int qi = 0; qi < Q; ++qi) {
        const int c0 = qi * 128 + lane * 4;
        float4 r;
        r.x = (v[qi].x - mean) * inv * nw[qi].x + nbv[qi].x;
        r.y = (v[qi].y - mean) * inv * nw[qi].y + nbv[qi].y;
        r.z = (v[qi].z - mean) * inv * nw[qi].z + nbv[qi].z;
        r.w = (v[qi].w - mean) * inv * nw[qi].w + nbv[qi].w;
        store4T(nextNorm + row * TO_CZ + c0, r);
      }
    }
  }
#endif
}

}  // namespace tri90

void triIn90Launch(const half* X, const float* mask, const half* W90, half* a, half* b, half* t2,
                   size_t pairs, size_t cs, const float2* stats, const float2* uv90,
                   unsigned gn, unsigned gnp, cudaStream_t stream) {
  using namespace tri90;
  TriIn90Params d{};
  d.mw = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, W90,
                         {(uint64_t)TI_C, (uint64_t)(TI_NT * 128), 1},
                         {(uint64_t)TI_C * 2, (uint64_t)(TI_NT * 128) * TI_C * 2},
                         {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  d.ma = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, a,
                         {(uint64_t)cs, (uint64_t)TI_H, 1},
                         {(uint64_t)cs * 2, (uint64_t)cs * TI_H * 2},
                         {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  d.mb = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, b,
                         {(uint64_t)cs, (uint64_t)TI_H, 1},
                         {(uint64_t)cs * 2, (uint64_t)cs * TI_H * 2},
                         {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  d.X = X; d.mask = mask; d.t2 = t2; d.stats = stats; d.uv = uv90;
  d.pp = pairs; d.cs = cs; d.rowTiles = (int)((cs + 127) / 128);
  d.gn = gn; d.gnp = gnp;

  auto devAttrs = [](int dev) -> std::pair<int, bool> {
    static std::atomic<int> smsCache[64]{};
    static std::atomic<int> cl2Cache[64]{};
    if (dev >= 0 && dev < 64) {
      int s = smsCache[dev].load(std::memory_order_acquire);
      if (s > 0) return {s, cl2Cache[dev].load(std::memory_order_acquire) != 0};
      int cl = 0;
      cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev);
      cudaDeviceGetAttribute(&cl, cudaDevAttrClusterLaunch, dev);
      cl2Cache[dev].store(cl != 0 ? 1 : 0, std::memory_order_release);
      smsCache[dev].store(s, std::memory_order_release);
      return {s, cl != 0};
    }
    int s = 0, cl = 0;
    cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&cl, cudaDevAttrClusterLaunch, dev);
    return {s, cl != 0};
  };
  auto setSmemDev = [](auto fn, int dev, std::atomic<uint64_t>& mask, int smem, const char* name) {
    if (dev >= 0 && dev < 64) {
      const uint64_t bit = 1ULL << dev;
      if (mask.load(std::memory_order_acquire) & bit) return;
      bool ready = false;
      lf_tu::setSmemOnce(fn, ready, smem, name);
      mask.fetch_or(bit, std::memory_order_release);
    } else {
      bool ready = false;
      lf_tu::setSmemOnce(fn, ready, smem, name);
    }
  };
  int dev = 0;
  cudaGetDevice(&dev);
  const auto [sms, cl2Ok] = devAttrs(dev);

  const bool useCl2 = cl2Ok && sms >= 2 && d.rowTiles >= 2;
  if (useCl2) {
    const int clTiles = (d.rowTiles + 1) / 2;
    const unsigned grid = (unsigned)std::min(clTiles * 2, sms & ~1);
    if (stats) {
      static std::atomic<uint64_t> mask{0};
      setSmemDev((triIn90K<true, true>), dev, mask, TI_SMEM, "triIn90K<true,true>");
      lf_tu::launchClusterPdl((triIn90K<true, true>), dim3(grid), dim3(384), TI_SMEM, 2, false, stream, d);
    } else {
      static std::atomic<uint64_t> mask{0};
      setSmemDev((triIn90K<false, true>), dev, mask, TI_SMEM, "triIn90K<false,true>");
      lf_tu::launchClusterPdl((triIn90K<false, true>), dim3(grid), dim3(384), TI_SMEM, 2, false, stream, d);
    }
  } else {
    const unsigned grid = (unsigned)std::min(d.rowTiles, std::max(1, sms));
    if (stats) {
      static std::atomic<uint64_t> mask{0};
      setSmemDev((triIn90K<true, false>), dev, mask, TI_SMEM, "triIn90K<true,false>");
      triIn90K<true, false><<<grid, 384, TI_SMEM, stream>>>(d);
    } else {
      static std::atomic<uint64_t> mask{0};
      setSmemDev((triIn90K<false, false>), dev, mask, TI_SMEM, "triIn90K<false,false>");
      triIn90K<false, false><<<grid, 384, TI_SMEM, stream>>>(d);
    }
  }
}

void triOut90Launch(const half* xT, const float* cnScale, const float* cnOffset,
                    const half* wout, const float* zBias, const half* gate,
                    const float* pairMask, half* z, void* nextNorm, bool nextIsF8,
                    const float* nextW, const float* nextB, float2* statsOut,
                    size_t rows, size_t ps, unsigned gn, unsigned gnp, cudaStream_t stream) {
  using namespace tri90;
  TriOut90Params d{};
  lf_tu::makeMap2D(&d.mprod, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, xT, (int)ps, TO_CH, ps * 2, 64, 64);
  lf_tu::makeMap2D(&d.mw, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wout, TO_CH, TO_CZ, (size_t)TO_CH * 2, 64, TO_BN);
  d.cnScale = cnScale; d.cnOffset = cnOffset; d.zBias = zBias;
  d.gate = gate; d.pairMask = pairMask; d.z = z;
  d.nextNorm = nextNorm; d.nextW = nextW; d.nextB = nextB; d.statsOut = statsOut;
  d.rows = rows; d.tiles = (int)((rows + 63) / 64);
  d.gn = gn; d.gnp = gnp;

  auto setSmemDev = [](auto fn, int dev, std::atomic<uint64_t>& mask, int smem, const char* name) {
    if (dev >= 0 && dev < 64) {
      const uint64_t bit = 1ULL << dev;
      if (mask.load(std::memory_order_acquire) & bit) return;
      bool ready = false;
      lf_tu::setSmemOnce(fn, ready, smem, name);
      mask.fetch_or(bit, std::memory_order_release);
    } else {
      bool ready = false;
      lf_tu::setSmemOnce(fn, ready, smem, name);
    }
  };
  int dev = 0;
  cudaGetDevice(&dev);

  if (nextNorm == nullptr) {
    static std::atomic<uint64_t> mask{0};
    setSmemDev((triOut90K<half, false>), dev, mask, TO_SMEM, "triOut90K<half,false>");
    triOut90K<half, false><<<(unsigned)d.tiles, 128, TO_SMEM, stream>>>(d);
  } else if (nextIsF8) {
    static std::atomic<uint64_t> mask{0};
    setSmemDev((triOut90K<__nv_fp8_e4m3, true>), dev, mask, TO_SMEM, "triOut90K<F8,true>");
    triOut90K<__nv_fp8_e4m3, true><<<(unsigned)d.tiles, 128, TO_SMEM, stream>>>(d);
  } else {
    static std::atomic<uint64_t> mask{0};
    setSmemDev((triOut90K<half, true>), dev, mask, TO_SMEM, "triOut90K<half,true>");
    triOut90K<half, true><<<(unsigned)d.tiles, 128, TO_SMEM, stream>>>(d);
  }
}

}  // namespace rfd4p
