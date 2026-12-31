// touttin16_90.cuh - Hopper (sm_90a) 16-bit wide-pair TriOut -> TriIn fusion (C = 320, 384, 448).
// Fuses outgoing toutW90F16 (center-norm + W_out + sigmoid(t2_out) + pair residual) directly into
// incoming tinw90F16PPK (LN_in + RS-WGMMA W_in with CL2 multicast -> a/b BF16 planes + t2_in E4M3).
// Zero-SMEM pair/t2 epilogue (coalesced LDG.128/LDG.64/STG.128 + in-register fused LN_in) with
// disjoint 5/6-slot 16 KB W_out ring preloaded during Phase 1A and overlapped W_in[0] preload
// during Phase 1C. Eliminates the full L*L*C BF16 pair HBM read of incoming tri.in + 1 launch/block.
// Requires LF_TOUTW16_TIN16=1 (default 0).
#pragma once
#include "toutw16_384.h"
#include "kshard.h"

#if LF_TOUTW16_TIN16

namespace tinw90 {

struct ToutTin16Params {
  PlaneParams in;          // incoming tinw90F16PPK params (mw, ma/mb 3D {np,np,C}, mask, t2, lnSc, lnOf, pvOvf, n, np, pp, idle, t2b=true)
  CUtensorMap mprod;       // bf16 [products][Lp][Lp], box {64, 1, 64}, SW128
  CUtensorMap mwOut;       // f16  [C (N)][C (K)],     box {64, 128, 1}, SW128
  const float* gammaOut;   // centerNormScale [C]
  const float* betaOut;    // centerNormOffset [C]
  __nv_bfloat16* pairOut;  // [L][L][C] BF16 pair residual (read + write)
  __nv_bfloat16* aIn;      // incoming a/b planes for in-kernel tail zeroing of rows myI = n..np-1
  __nv_bfloat16* bIn;
  int slabsOut;            // K_out / 64 (1..KS)
  int tilesRow;            // (np + 63) / 64
  int totalTiles;          // n * tilesRow
};

#if !defined(LF_TINW90_TU)
struct FuseTout16 {
  bool want = false;
  bool done = false;
  int C = 0;
  int n = 0;
  int np = 0;
  int liveIn = 0;
  const float* lnScIn = nullptr;
  const float* lnOfIn = nullptr;
  const float* mask = nullptr;
  const half* wIn = nullptr;
  __nv_bfloat16* aIn = nullptr;
  __nv_bfloat16* bIn = nullptr;
  half* t2 = nullptr;
  unsigned* pvOvf = nullptr;
  bool privT2 = false;
};
inline LF_TLS FuseTout16 FUSE_TOUT16{};
#endif

#if defined(LF_TINW90_TU)

template <int C> struct LayTT16 {
  static constexpr int KS = C / 64, K16 = C / 16, NAB = C / 32;
  static constexpr int NBLK = (C + 127) / 128, NT = NAB + NBLK;
  static constexpr bool SPLIT_K = (C > 384);
  static constexpr int NSLOT = SPLIT_K ? 3 : 2;
  static constexpr int SLOT_KS = SPLIT_K ? 4 : KS;
  static constexpr int SLOT = 128 * (SLOT_KS * 64) * 2;
  static constexpr int ARENA = NSLOT * SLOT + 32768;
  // Mutually disjoint Phase 1 regions:
  //   O_A    : [0 .. KS*16384)          (80/96/112 KB) sAout -> stmatrix(accOut) -> sAin
  //   O_WOUT : [KS*16384 .. ARENA-32KB) (80/96/80 KB = 5/6/5 slots of 16 KB W_out ring!)
  //   O_PROD : [ARENA-32KB .. ARENA)    (32 KB) 2-slot mprod ring (= Phase 2 sOa!)
  static constexpr int O_A    = 0;
  static constexpr int O_WOUT = KS * 16384;
  static constexpr int O_PROD = ARENA - 32768;
  static constexpr int NWOUT  = (O_PROD - O_WOUT) / 16384;
  // Barriers at tail [ARENA .. ARENA + 512)
  static constexpr int O_BARS = ARENA;
  static constexpr int SMEM   = ARENA + 512;
  static_assert(NWOUT >= 5 && NWOUT <= 6, "toutTinW90F16K NWOUT ring size");
  static_assert(O_WOUT + NWOUT * 16384 <= O_PROD, "toutTinW90F16K O_WOUT/O_PROD overlap");
  // Preload slot for W_in step 0 (slot 1 for C<=384, slot 2 for C=448) must be disjoint from O_A!
  static constexpr int PRE_SLOT = SPLIT_K ? 2 : 1;
  static_assert(PRE_SLOT * SLOT >= KS * 16384, "toutTinW90F16K PRE_SLOT overlaps O_A");
  static_assert(SMEM <= 232448, "toutTinW90F16K shared memory");
};

#if LF_GIN90
template <int... I, typename Fn>
__device__ __forceinline__ void ttForSlabs_(Fn&& fn, std::integer_sequence<int, I...>) {
  (fn(std::integral_constant<int, I>{}), ...);
}
template <int N, typename Fn>
__device__ __forceinline__ void ttForSlabs(Fn&& fn) {
  ttForSlabs_(fn, std::make_integer_sequence<int, N>{});
}
__device__ __forceinline__ void ttLdsmX4T(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ttLdsmX4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ttStsmX4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void ttTmaLoad3d(uint32_t dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(tm), "r"(tr90::su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void ttTmaStore3d(const CUtensorMap* tm, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(tm), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ uint32_t ttPackH2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float ttBfLo(uint32_t u) { return __uint_as_float((u & 0xffffu) << 16); }
__device__ __forceinline__ float ttBfHi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ uint32_t ttGateAdd2H(uint32_t oldP, uint16_t t2Raw, uint32_t acc2) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(t2Raw));
  const float2 t2f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 af  = __half22float2(*reinterpret_cast<const __half2*>(&acc2));
  return packB2(fmaf(af.x, sigmH(t2f.x), ttBfLo(oldP)),
                fmaf(af.y, sigmH(t2f.y), ttBfHi(oldP)));
}

template <int C>
__device__ __forceinline__ void store16H_3d(const PlaneParams& p, const uint32_t (&acc)[32], float m0, float m1,
                                            int myI, int myJ0, int t, int wg, uint32_t out, uint32_t (&pk)[2]) {
  using namespace tr90;
  constexpr int NAB = C / 32;
  const int wt = threadIdx.x & 127, warp = wt >> 5, lane = wt & 31;
  if (C % 128 == 64 && t == NAB + C / 128) wideHaccPeak<16>(acc, pk);
  else wideHaccPeak(acc, pk);
  if (t < NAB) {
    const uint32_t base = out + (uint32_t)(2 * wg + (t & 1)) * 8192u;
    if (wt == 0) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    barSync(1 + wg);
    auto gatedH2 = [](uint32_t x2, uint32_t g2) -> uint32_t {
      uint32_t hg, th, sg, r2;
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hg) : "r"(g2), "r"(0x38003800u));
      asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hg));
      asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sg) : "r"(th), "r"(0x38003800u));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(x2), "r"(sg));
      return r2;
    };
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint32_t r[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = (h / 2) * 8 + (h % 2) * 2 + i / 2;
        const int uh = 2 * j + (i & 1);
        const float m = i & 1 ? m1 : m0;
        const uint32_t g = gatedH2(acc[uh], acc[uh + 8]);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&g));
        r[i] = packB2(f.x * m, f.y * m);
      }
      const int ch = 8 * h + (lane >> 4) * 4 + ((lane & 7) >> 1);
      const uint32_t dst = base + (uint32_t)(lane & 1) * 4096u + swz(ch, 32 * warp + (lane & 8) * 2);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(dst), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (wt == 0) {
      ttTmaStore3d(&p.ma, base, myJ0, myI, t * 32);
      ttTmaStore3d(&p.mb, base + 4096u, myJ0, myI, t * 32);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  } else {
    const int c0 = (t - NAB) * 128 + 8 * (lane & 3);
    const int jA = myJ0 + 16 * warp + (lane >> 2), jB = jA + 8;
    const size_t ra = (size_t)myI * (size_t)p.np + (size_t)jA;
    const size_t rb = (size_t)myI * (size_t)p.np + (size_t)jB;
    const bool okA = (jA < p.n), okB = (jB < p.n);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (c0 + j * 32 < C) {
        const int bh = 8 * j;
        const uint4 va = make_uint4(acc[bh + 0], acc[bh + 2], acc[bh + 4], acc[bh + 6]);
        const uint4 vb = make_uint4(acc[bh + 1], acc[bh + 3], acc[bh + 5], acc[bh + 7]);
        auto e4 = [](uint32_t lo, uint32_t hi) -> uint32_t {
          uint16_t u, v;
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(u) : "r"(lo));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(v) : "r"(hi));
          return (uint32_t)u | ((uint32_t)v << 16);
        };
        uint8_t* t8 = reinterpret_cast<uint8_t*>(p.t2) + c0 + j * 32;
        if (okA) { *reinterpret_cast<uint2*>(t8 + ra * C) = make_uint2(e4(va.x, va.y), e4(va.z, va.w)); }
        if (okB) { *reinterpret_cast<uint2*>(t8 + rb * C) = make_uint2(e4(vb.x, vb.y), e4(vb.z, vb.w)); }
      }
    }
  }
}
#endif

template <int C, bool CL2>
__global__ void __launch_bounds__(384, 1) toutTinW90F16K(const __grid_constant__ ToutTin16Params p)
#if LF_OWN(0)
{
#if LF_GIN90
  using namespace tr90;
  using L = LayTT16<C>;
  constexpr int KS = L::KS, K16 = L::K16, NBLK = L::NBLK, NT = L::NT, SLOT = L::SLOT, NSLOT = L::NSLOT;
  constexpr int NWOUT = L::NWOUT, PRE_SLOT = L::PRE_SLOT;
  constexpr bool SPLIT_K = L::SPLIT_K;
  const int NTL = NT - p.in.idle, LIVE = C / 32 - p.in.idle;
  const int tid = threadIdx.x, group = __shfl_sync(0xffffffffu, tid >> 7, 0);

  // In-kernel tail zeroing of incoming aIn/bIn rows myI = n..np-1 (0 work when n == np).
  if (p.in.np > p.in.n) {
    const int liveCh = C - p.in.idle * 32;
    const size_t tailVecsPerCh = ((size_t)(p.in.np - p.in.n) * (size_t)p.in.np) >> 3;
    const size_t totalVecs = (size_t)liveCh * tailVecsPerCh;
    const size_t offE = (size_t)p.in.n * (size_t)p.in.np;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (size_t idx = (size_t)blockIdx.x * 384u + (size_t)tid; idx < totalVecs; idx += (size_t)gridDim.x * 384u) {
      const size_t ch = idx / tailVecsPerCh;
      const size_t v  = idx - ch * tailVecsPerCh;
      const size_t at = ch * p.in.pp + offE + (v << 3);
      *reinterpret_cast<uint4*>(p.aIn + at) = z4;
      *reinterpret_cast<uint4*>(p.bIn + at) = z4;
    }
  }

  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* const bars = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  // Barrier layout (28 barriers max = 224 B <= 512 B):
  //   0..3   : prodFull[2][2]    (wg*2 + slot)
  //   4..7   : prodEmpty[2][2]   (wg*2 + slot)
  //   8..13  : wOutFull[NWOUT]   (up to 6 slots)
  //   14..19 : wOutEmpty[NWOUT]  (count = CL2 ? 4 : 2)
  //   20     : p1Done            (count = CL2 ? 4 : 2)
  //   21..23 : wInFull[NSLOT]
  //   24..26 : wInEmpty[NSLOT]   (count = CL2 ? 4 : 2)
  //   27     : p2Done            (count = 2)
  uint64_t* const prodFull  = bars + 0;
  uint64_t* const prodEmpty = bars + 4;
  uint64_t* const wOutFull  = bars + 8;
  uint64_t* const wOutEmpty = bars + 14;
  uint64_t* const p1Done    = bars + 20;
  uint64_t* const wInFull   = bars + 21;
  uint64_t* const wInEmpty  = bars + 24;
  uint64_t* const p2Done    = bars + 27;

  const uint32_t rank = CL2 ? (blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  const int clId = CL2 ? ((int)blockIdx.x >> 1) : (int)blockIdx.x;
  const int clStride = CL2 ? ((int)gridDim.x >> 1) : (int)gridDim.x;
  const int pairTiles = (p.totalTiles + 1) / 2;
  const int clTiles = CL2 ? ((pairTiles + 1) / 2) : pairTiles;
  const int count = (clTiles - clId + clStride - 1) / clStride;

  if (tid == 0) {
    for (int i = 0; i < 4; ++i) { barInit(prodFull + i, 1); barInit(prodEmpty + i, 1); }
    for (int s = 0; s < NWOUT; ++s) { barInit(wOutFull + s, 1); barInit(wOutEmpty + s, CL2 ? 4 : 2); }
    barInit(p1Done, CL2 ? 4 : 2);
    for (int s = 0; s < NSLOT; ++s) { barInit(wInFull + s, 1); barInit(wInEmpty + s, CL2 ? 4 : 2); }
    barInit(p2Done, 2);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }

  const uint32_t smU = su(smem);

  // ============================== PRODUCER WG (group == 0) ==============================
  if (group == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      int prodSeq = 0;
      uint32_t wOutPhMask = 0u, wOutUseMask = 0u;
      uint32_t wInPhMask  = 0u, wInUseMask  = 0u;
      auto drainWout = [&](int s) {
        if ((wOutUseMask >> s) & 1u) { barWait(wOutEmpty + s, (int)(((wOutPhMask >> s) ^ 1u) & 1u)); wOutUseMask &= ~(1u << s); }
      };
      auto drainWin = [&](int s) {
        if ((wInUseMask >> s) & 1u) { barWait(wInEmpty + s, (int)(((wInPhMask >> s) ^ 1u) & 1u)); wInUseMask &= ~(1u << s); }
      };
      auto issueWinStep = [&](int step, int s) {
        const int tt = SPLIT_K ? (step >> 1) : step;
        const int h  = SPLIT_K ? (step & 1) : 0;
        const int k0 = h * 4;
        const int nsl = SPLIT_K ? (h ? (KS - 4) : 4) : KS;
        drainWin(s);
        barExpect(wInFull + s, (uint32_t)(nsl * 16384));
        const int row = tt < LIVE ? tt : tt + p.in.idle;
#pragma unroll
        for (int k = 0; k < L::SLOT_KS; ++k) {
          if (k < nsl) {
            if constexpr (CL2) {
              if (rank == 0u) tma3Mcast16(smU + (uint32_t)(s * SLOT + k * 16384), &p.in.mw, wInFull + s, (k0 + k) * 64, row * 128, 3u);
            } else {
              tma3(smU + (uint32_t)(s * SLOT + k * 16384), &p.in.mw, wInFull + s, (k0 + k) * 64, row * 128);
            }
          }
        }
        wInPhMask ^= (1u << s);
        wInUseMask |= (1u << s);
      };

      const int nInSteps = (SPLIT_K ? 2 : 1) * NTL;
      for (int it = 0; it < count; ++it) {
        if (it > 0) barWait(p2Done, (it - 1) & 1);
        const int rt = CL2 ? ((clId + it * clStride) * 2 + (int)rank) : (clId + it * clStride);
        int myI[2], myJ0[2];
        for (int w = 0; w < 2; ++w) {
          const int tw = rt * 2 + w;
          myI[w]  = (tw < p.totalTiles) ? (tw / p.tilesRow) : p.in.n;
          myJ0[w] = (tw < p.totalTiles) ? ((tw % p.tilesRow) * 64) : 0;
        }
        // Phase 1A: stream prod slabs [0 .. slabsOut-1] into 2-slot O_PROD ring per WG (CTA-local).
        for (int sl = 0; sl < p.slabsOut; ++sl) {
          const int s = prodSeq & 1, cyc = prodSeq >> 1;
          for (int w = 0; w < 2; ++w) {
            if (cyc > 0) barWait(prodEmpty + w * 2 + s, (cyc - 1) & 1);
            barExpect(prodFull + w * 2 + s, 8192u);
            ttTmaLoad3d(smU + (uint32_t)(L::O_PROD + w * 16384 + s * 8192), &p.mprod, prodFull + w * 2 + s, myJ0[w], myI[w], sl * 64);
          }
          ++prodSeq;
        }
        // Drain W_in slots overlapping O_WOUT (slots 1..NSLOT-1 from previous iteration), then stream W_out
        // into disjoint O_WOUT IN PARALLEL with Phase 1A center-LN (no aoutEmpty cluster wait!).
        for (int s = 1; s < NSLOT; ++s) drainWin(s);
        int wi = 0;
        for (int nb = 0; nb < NBLK; ++nb) {
          for (int sl = 0; sl < p.slabsOut; ++sl, ++wi) {
            const int s = wi % NWOUT;
            drainWout(s);
            barExpect(wOutFull + s, 16384u);
            if constexpr (CL2) {
              if (rank == 0u) tma3Mcast16(smU + (uint32_t)(L::O_WOUT + s * 16384), &p.mwOut, wOutFull + s, sl * 64, nb * 128, 3u);
            } else {
              tma3(smU + (uint32_t)(L::O_WOUT + s * 16384), &p.mwOut, wOutFull + s, sl * 64, nb * 128);
            }
            wOutPhMask ^= (1u << s);
            wOutUseMask |= (1u << s);
          }
        }
        // Wait for all W_out slots to be consumed across the cluster, then IMMEDIATELY preload W_in step 0
        // into PRE_SLOT (disjoint from O_A!) while consumers run Phase 1C LDG/STG/LN_in in O_A!
        for (int s = 0; s < NWOUT; ++s) drainWout(s);
        issueWinStep(0, PRE_SLOT);
        // Wait for entire cluster to finish Phase 1C (a_in in regs) before writing W_in into O_A (slot 0)!
        barWait(p1Done, it & 1);
        for (int step = 1; step < nInSteps; ++step) {
          const int s = (PRE_SLOT + step) % NSLOT;
          issueWinStep(step, s);
        }
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    return;
  }

  // ============================== CONSUMER WGs (group == 1, 2) ==============================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int wg = group - 1, wt = tid & 127, warp = wt >> 5, lane = wt & 31;
  const int m = lane >> 3, r8 = lane & 7, g = lane >> 2, q = lane & 3;
  const int srow = wg * 64 + 16 * warp + r8 + 8 * (m & 1);
  const int rowLocal = wg * 64 + 16 * warp + (lane & 15);
  const int sg = lane >> 3, slane = lane & 7;

  auto arriveCluster = [&](uint64_t* bar) {
    if (wt == 0) {
      barArrive(bar);
      if constexpr (CL2) barArriveRemote16(bar, peer);
    }
  };

  int prodSeq = 0;
  uint32_t wOutPhMask = 0u, wInPhMask = 0u;

  for (int it = 0; it < count; ++it) {
    const int rt = CL2 ? ((clId + it * clStride) * 2 + (int)rank) : (clId + it * clStride);
    const int tw = rt * 2 + wg;
    const bool validTile = (tw < p.totalTiles);
    const int myI  = validTile ? (tw / p.tilesRow) : p.in.n;
    const int myJ0 = validTile ? ((tw % p.tilesRow) * 64) : 0;

    // ---- Phase 1A: transpose sProd -> O_A (interleaved wg*64+r) + center-LN -> a_out in registers ----
    float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
    for (int sl = 0; sl < p.slabsOut; ++sl) {
      const int s = prodSeq & 1, cyc = prodSeq >> 1;
      barWait(prodFull + wg * 2 + s, cyc & 1);
      const uint32_t slabP = smU + (uint32_t)(L::O_PROD + wg * 16384 + s * 8192);
      const uint32_t slabA = smU + (uint32_t)(sl * 16384);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t ch = 16u * (uint32_t)ks + 8u * (uint32_t)(m >> 1) + (uint32_t)r8;
        const uint32_t chunk = (uint32_t)(2 * warp + (m & 1));
        uint32_t r0, r1, r2, r3;
        ttLdsmX4T(r0, r1, r2, r3, slabP + ch * 128u + ((chunk ^ (ch & 7u)) << 4));
        const float a0 = ttBfLo(r0), a1 = ttBfHi(r0), a2 = ttBfLo(r2), a3 = ttBfHi(r2);
        const float b0 = ttBfLo(r1), b1 = ttBfHi(r1), b2 = ttBfLo(r3), b3 = ttBfHi(r3);
        sa += (a0 + a1) + (a2 + a3);
        sb += (b0 + b1) + (b2 + b3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
        ttStsmX4(slabA + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4), r0, r1, r2, r3);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (wt == 0) barArrive(prodEmpty + wg * 2 + s);
      ++prodSeq;
    }
    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float invC = 1.f / (float)C;
    const float mA = sa * invC, mB = sb * invC;
    const float rA = rsqrtf(fmaxf(va * invC - mA * mA, 0.f) + 1e-5f);
    const float rB = rsqrtf(fmaxf(vb * invC - mB * mB, 0.f) + 1e-5f);
    for (int sl = 0; sl < p.slabsOut; ++sl) {
      const uint32_t slabA = smU + (uint32_t)(sl * 16384);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t gran = (uint32_t)(2 * ks + (m >> 1));
        const uint32_t addr = slabA + (uint32_t)srow * 128u + ((gran ^ (uint32_t)(srow & 7)) << 4);
        uint32_t r0, r1, r2, r3;
        ttLdsmX4(r0, r1, r2, r3, addr);
        const int k0 = sl * 64 + ks * 16 + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gammaOut + k0));
        const float2 c0 = __ldg(reinterpret_cast<const float2*>(p.betaOut  + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gammaOut + k0 + 8));
        const float2 c1 = __ldg(reinterpret_cast<const float2*>(p.betaOut  + k0 + 8));
        const uint32_t h0 = ttPackH2(fmaf((ttBfLo(r0) - mA) * rA, g0.x, c0.x), fmaf((ttBfHi(r0) - mA) * rA, g0.y, c0.y));
        const uint32_t h1 = ttPackH2(fmaf((ttBfLo(r1) - mB) * rB, g0.x, c0.x), fmaf((ttBfHi(r1) - mB) * rB, g0.y, c0.y));
        const uint32_t h2 = ttPackH2(fmaf((ttBfLo(r2) - mA) * rA, g1.x, c1.x), fmaf((ttBfHi(r2) - mA) * rA, g1.y, c1.y));
        const uint32_t h3 = ttPackH2(fmaf((ttBfLo(r3) - mB) * rB, g1.x, c1.x), fmaf((ttBfHi(r3) - mB) * rB, g1.y, c1.y));
        ttStsmX4(addr, h0, h1, h2, h3);
      }
    }
    barSync(1 + wg);

    // Load normalized a_out into a[K16][4] registers (compile-time slab unroll -> 0 spills!), freeing O_A!
    uint32_t a[K16][4];
    ttForSlabs<KS>([&](auto slTag) {
      constexpr int SL = decltype(slTag)::value;
      if (SL < p.slabsOut) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t chunk = (uint32_t)(2 * k + (lane >> 4));
          const uint32_t addr = smU + (uint32_t)(SL * 16384) + (uint32_t)rowLocal * 128u + ((chunk ^ ((uint32_t)rowLocal & 7u)) << 4);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(a[SL * 4 + k][0]), "=r"(a[SL * 4 + k][1]),
                         "=r"(a[SL * 4 + k][2]), "=r"(a[SL * 4 + k][3]) : "r"(addr) : "memory");
        }
      }
    });
    barSync(1 + wg);

    // ---- Phase 1B: Pipelined 5/6-slot 16 KB W_out RS-WGMMA -> stmatrix directly into O_A ----
    const int rA_out = 16 * warp + g, rB_out = rA_out + 8;
    const bool okOutA = validTile && (myJ0 + rA_out < p.in.n);
    const bool okOutB = validTile && (myJ0 + rB_out < p.in.n);
    uint32_t pkOut[2] = {0u, 0u};
    const uint32_t swRow = (uint32_t)(srow & 7);
    int wi = 0;
#pragma unroll
    for (int nb = 0; nb < NBLK; ++nb) {
      uint32_t accH[32];
      int prevS = -1;
      ttForSlabs<KS>([&](auto slTag) {
        constexpr int SL = decltype(slTag)::value;
        if (SL < p.slabsOut) {
          const int s = wi % NWOUT;
          barWait(wOutFull + s, (int)((wOutPhMask >> s) & 1u));
          wOutPhMask ^= (1u << s);
          ++wi;
#pragma unroll
          for (int k = 0; k < 4; ++k) fenceR4(a[SL * 4 + k]);
          wgFence();
          product16H<(SL == 0 ? 0 : 1), SL * 4, K16>(accH, a, desc(smU + (uint32_t)(L::O_WOUT + s * 16384)),
                                                     std::make_integer_sequence<int, 4>{});
          wgCommit();
          if (prevS >= 0) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            arriveCluster(wOutEmpty + prevS);
          }
          prevS = s;
        }
      });
      wgWait0();
      fenceH32(accH);
#pragma unroll
      for (int k = 0; k < K16; ++k) fenceR4(a[k]);
      if (prevS >= 0) arriveCluster(wOutEmpty + prevS);

      if (C % 128 == 64 && nb == NBLK - 1) wideHaccPeak<16>(accH, pkOut);
      else wideHaccPeak(accH, pkOut);

      // stmatrix accH directly into O_A [sl * 16384 + srow * 128 + swizzle] (zero bank conflicts!).
      constexpr int nH = ((C % 128 == 64) ? 2 : 2);
      (void)nH;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (nb * 2 + h < KS) {
          const uint32_t slabD = smU + (uint32_t)((nb * 2 + h) * 16384) + (uint32_t)srow * 128u;
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            const int j = 4 * h + c2;
            const uint32_t gran = (uint32_t)(2 * c2 + (m >> 1));
            ttStsmX4(slabD + ((gran ^ swRow) << 4),
                     accH[4 * j + 0], accH[4 * j + 1], accH[4 * j + 2], accH[4 * j + 3]);
          }
        }
      }
    }
    if (validTile) tr90::reportWidePeak(pkOut, okOutA, okOutB, p.in.pvOvf);
    barSync(1 + wg);

    // ---- Phase 1C: Coalesced LDG.128(old_pair) + LDG.64(t2_out) -> STG.128(new_pair) + fused LN_in in O_A ----
    // Runs 100% in parallel with producer preloading W_in step 0 into PRE_SLOT!
    {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      const uint2 z2 = make_uint2(0u, 0u);
      const uint8_t* const t2Base = reinterpret_cast<const uint8_t*>(p.in.t2);
#pragma unroll
      for (int r2 = 0; r2 < 2; ++r2) {
        uint4* dp2[2];
        uint4 oldP[2][KS];
        uint2 t2Raw[2][KS];
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
          const int r = 2 * r2 + ri;
          const int rr = 16 * warp + 4 * r + sg;
          const bool ok = validTile && (myJ0 + rr < p.in.n);
          dp2[ri] = ok ? (reinterpret_cast<uint4*>(p.pairOut + ((size_t)myI * (size_t)p.in.n + (size_t)(myJ0 + rr)) * C) + slane) : nullptr;
          const uint2* tp = ok ? (reinterpret_cast<const uint2*>(t2Base + ((size_t)myI * (size_t)p.in.np + (size_t)(myJ0 + rr)) * C) + slane) : nullptr;
#pragma unroll
          for (int sl = 0; sl < KS; ++sl) {
            oldP[ri][sl]  = ok ? dp2[ri][sl * 8] : z4;
            t2Raw[ri][sl] = ok ? tp[sl * 8]      : z2;
          }
        }
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
          const int r = 2 * r2 + ri;
          const int rr = 16 * warp + 4 * r + sg;
          const int trow = wg * 64 + rr;
          const uint32_t off = (uint32_t)trow * 128u + (((uint32_t)slane ^ ((uint32_t)trow & 7u)) << 4);
          uint4* dp = dp2[ri];
          float sum = 0.f, sq = 0.f;
#pragma unroll
          for (int sl = 0; sl < KS; ++sl) {
            uint4 ac;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(ac.x), "=r"(ac.y), "=r"(ac.z), "=r"(ac.w)
                         : "r"(smU + (uint32_t)sl * 16384u + off));
            const uint4 v = oldP[ri][sl];
            const uint2 t8 = t2Raw[ri][sl];
            const uint4 nm = make_uint4(
                ttGateAdd2H(v.x, (uint16_t)(t8.x & 0xffffu), ac.x),
                ttGateAdd2H(v.y, (uint16_t)(t8.x >> 16),     ac.y),
                ttGateAdd2H(v.z, (uint16_t)(t8.y & 0xffffu), ac.z),
                ttGateAdd2H(v.w, (uint16_t)(t8.y >> 16),     ac.w));
            if (dp) dp[sl * 8] = nm;
            oldP[ri][sl] = dp ? nm : z4;
            if (dp) {
              const uint32_t w[4] = {nm.x, nm.y, nm.z, nm.w};
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const float v0 = ttBfLo(w[k]), v1 = ttBfHi(w[k]);
                sum += v0 + v1;
                sq = fmaf(v0, v0, fmaf(v1, v1, sq));
              }
            }
          }
#pragma unroll
          for (int o = 4; o; o >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
            sq  += __shfl_xor_sync(0xffffffffu, sq,  o);
          }
          const float mean = sum * invC;
          const float invLn = dp ? rsqrtf(fmaxf(sq * invC - mean * mean, 0.f) + 1e-5f) : 0.f;
          const float nmr = -mean * invLn;
#pragma unroll
          for (int sl = 0; sl < KS; ++sl) {
            uint32_t h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
            if (dp) {
              const int col = sl * 64 + (slane << 3);
              const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.in.lnSc + col));
              const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.in.lnSc + col + 4));
              const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.in.lnOf + col));
              const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.in.lnOf + col + 4));
              const uint4 m = oldP[ri][sl];
              h0 = ttPackH2(fmaf(fmaf(ttBfLo(m.x), invLn, nmr), g0.x, b0.x), fmaf(fmaf(ttBfHi(m.x), invLn, nmr), g0.y, b0.y));
              h1 = ttPackH2(fmaf(fmaf(ttBfLo(m.y), invLn, nmr), g0.z, b0.z), fmaf(fmaf(ttBfHi(m.y), invLn, nmr), g0.w, b0.w));
              h2 = ttPackH2(fmaf(fmaf(ttBfLo(m.z), invLn, nmr), g1.x, b1.x), fmaf(fmaf(ttBfHi(m.z), invLn, nmr), g1.y, b1.y));
              h3 = ttPackH2(fmaf(fmaf(ttBfLo(m.w), invLn, nmr), g1.z, b1.z), fmaf(fmaf(ttBfHi(m.w), invLn, nmr), g1.w, b1.w));
            }
            asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(smU + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
          }
        }
      }
    }
    barSync(1 + wg);
#pragma unroll
    for (int k = 0; k < K16; ++k) {
      const uint32_t chunk = (uint32_t)(2 * (k & 3) + (lane >> 4));
      const uint32_t addr = smU + (uint32_t)((k >> 2) * 16384) + (uint32_t)rowLocal * 128u + ((chunk ^ ((uint32_t)rowLocal & 7u)) << 4);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(a[k][0]), "=r"(a[k][1]), "=r"(a[k][2]), "=r"(a[k][3]) : "r"(addr) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    arriveCluster(p1Done);

    // ---- Phase 2: incoming tinw90F16PPK W_in loop (step 0 already preloaded in PRE_SLOT!) ----
    const int jA_in = myJ0 + 16 * warp + g, jB_in = jA_in + 8;
    const float m0 = (validTile && jA_in < p.in.n) ? (p.in.mask ? __ldg(p.in.mask + (size_t)myI * p.in.n + jA_in) : 1.f) : 0.f;
    const float m1 = (validTile && jB_in < p.in.n) ? (p.in.mask ? __ldg(p.in.mask + (size_t)myI * p.in.n + jB_in) : 1.f) : 0.f;
    uint32_t peak[2] = {0u, 0u};

    if constexpr (!SPLIT_K) {
#pragma unroll 1
      for (int tt = 0; tt < NTL; ++tt) {
        const int t = tt < LIVE ? tt : tt + p.in.idle;
        const int s = (PRE_SLOT + tt) % NSLOT;
        barWait(wInFull + s, (int)((wInPhMask >> s) & 1u));
        wInPhMask ^= (1u << s);
        uint32_t accH[32];
#pragma unroll
        for (int k = 0; k < K16; ++k) fenceR4(a[k]);
        wgFence();
        product16H<0, 0, K16>(accH, a, desc(smU + (uint32_t)(s * SLOT)), std::make_integer_sequence<int, K16>{});
        wgCommit();
        wgWait0();
        fenceH32(accH);
#pragma unroll
        for (int k = 0; k < K16; ++k) fenceR4(a[k]);
        arriveCluster(wInEmpty + s);
        if (validTile) store16H_3d<C>(p.in, accH, m0, m1, myI, myJ0, t, wg, smU + (uint32_t)(NSLOT * SLOT), peak);
      }
    } else {
      constexpr int K0 = 16, K1 = K16 - 16;
#pragma unroll 1
      for (int tt = 0; tt < NTL; ++tt) {
        const int t = tt < LIVE ? tt : tt + p.in.idle;
        const int s0 = (PRE_SLOT + 2 * tt) % NSLOT;
        const int s1 = (PRE_SLOT + 2 * tt + 1) % NSLOT;
        uint32_t accH[32];
        barWait(wInFull + s0, (int)((wInPhMask >> s0) & 1u));
        wInPhMask ^= (1u << s0);
#pragma unroll
        for (int k = 0; k < K0; ++k) fenceR4(a[k]);
        wgFence();
        product16H<0, 0, K16>(accH, a, desc(smU + (uint32_t)(s0 * SLOT)), std::make_integer_sequence<int, K0>{});
        wgCommit();
        barWait(wInFull + s1, (int)((wInPhMask >> s1) & 1u));
        wInPhMask ^= (1u << s1);
#pragma unroll
        for (int k = 0; k < K1; ++k) fenceR4(a[K0 + k]);
        wgFence();
        product16H<1, K0, K16>(accH, a, desc(smU + (uint32_t)(s1 * SLOT)), std::make_integer_sequence<int, K1>{});
        wgCommit();
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        arriveCluster(wInEmpty + s0);
        wgWait0();
        fenceH32(accH);
#pragma unroll
        for (int k = 0; k < K16; ++k) fenceR4(a[k]);
        arriveCluster(wInEmpty + s1);
        if (validTile) store16H_3d<C>(p.in, accH, m0, m1, myI, myJ0, t, wg, smU + (uint32_t)(NSLOT * SLOT), peak);
      }
    }
    if (validTile) tr90::reportWidePeak(peak, jA_in < p.in.n, jB_in < p.in.n, p.in.pvOvf);

    // Drain sOa TMA stores before producer overwrites sOa (= O_PROD) on next iteration!
    if (wt == 0 && validTile) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    barSync(1 + wg);
    if (wt == 0) barArrive(p2Done);
  }
  if (wt == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#endif
}
#else
;
#endif

template <int C>
inline void launchToutTin16(const __nv_bfloat16* prod, const float* gammaOut, const float* betaOut,
                            const half* wOutKMajor, __nv_bfloat16* pair,
                            const half* wIn, const float* lnScIn, const float* lnOfIn, const float* mask,
                            __nv_bfloat16* aIn, __nv_bfloat16* bIn, half* t2,
                            int n, int np, int Kout, int productsOut, int liveIn, unsigned* pvOvf) {
#if (LF_TOUTW16_384 & 1)
  static_assert(C == 320 || C == 384 || C == 448, "launchToutTin16 supports C=320/384/448");
#else
  static_assert(C == 320 || C == 448, "launchToutTin16 supports C=320/448");
#endif
  using L = LayTT16<C>;
  const size_t pp = (size_t)np * (size_t)np;
  ToutTin16Params p{};
  p.in.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wIn, {(uint64_t)C, (uint64_t)L::NT * 128, 1},
                       {(uint64_t)C * 2, (uint64_t)L::NT * 128 * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  auto plane3d = [&](void* dst) {
    return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {(uint64_t)np, (uint64_t)np, (uint64_t)C},
                      {(uint64_t)np * 2, pp * 2}, {64, 1, 32}, CU_TENSOR_MAP_SWIZZLE_128B);
  };
  p.in.ma = plane3d(aIn);
  p.in.mb = plane3d(bIn);
  p.in.pvOvf = pvOvf;
  p.in.pair = pair; p.in.lnSc = lnScIn; p.in.lnOf = lnOfIn;
  p.in.idle = (C - liveIn) / 32;
  p.in.mask = mask; p.in.t2 = t2; p.in.n = n; p.in.np = np; p.in.pp = pp; p.in.T = false; p.in.t2b = true;

  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {(uint64_t)n, (uint64_t)n, (uint64_t)productsOut},
                       {(uint64_t)np * 2, pp * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwOut = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wOutKMajor, {(uint64_t)C, (uint64_t)C, 1},
                       {(uint64_t)C * 2, (uint64_t)C * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gammaOut = gammaOut; p.betaOut = betaOut;
  p.pairOut = pair; p.aIn = aIn; p.bIn = bIn;
  p.slabsOut = Kout / 64;
  p.tilesRow = (np + 63) / 64;
  p.totalTiles = n * p.tilesRow;

  static const int sms = [] { int dev = 0, s = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS int cl2Ok = -1;
  if (cl2Ok < 0) {
    int dev = 0, cl = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&cl, cudaDevAttrClusterLaunch, dev));
    cl2Ok = cl ? 1 : 0;
  }
  const int pairTiles = (p.totalTiles + 1) / 2;
  if (cl2Ok == 1 && pairTiles >= 2) {
    const int clTiles = (pairTiles + 1) / 2;
    const unsigned grid = (unsigned)std::min(clTiles * 2, sms & ~1);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = L::SMEM; cfg.stream = STREAM;
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    static LF_TLS bool ready = false;
    if (!ready) { smemAttrNamed((toutTinW90F16K<C, true>), L::SMEM, "tinw90::toutTinW90F16K_CL2"); ready = true; }
    CK(cudaLaunchKernelEx(&cfg, (toutTinW90F16K<C, true>), p));
  } else {
    static LF_TLS bool ready = false;
    if (!ready) { smemAttrNamed((toutTinW90F16K<C, false>), L::SMEM, "tinw90::toutTinW90F16K"); ready = true; }
    toutTinW90F16K<C, false><<<(unsigned)std::min(pairTiles, sms), 384, L::SMEM, STREAM>>>(p);
  }
}

#endif  // LF_TINW90_TU

}  // namespace tinw90

#endif  // LF_TOUTW16_TIN16
