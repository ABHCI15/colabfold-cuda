// 16-bit Hopper bias-stationary 4x2 PV_HACC triangle attention kernels.
// Adapted from WARP opus-55-opt-h100 AF3_BS16 / #623a / #1122:
// NST=3 KV+bias ring + QSLOTS=2 double-buffered Q TMA + register-resident Q (RS-WGMMA) + 3-warp producer.
// Reuses softmaxPV_4x4_vd<P_SH> and writeOut4x4 from flash90_4x4_common.cuh for bit-exact parity with streamRows16_4x4K.
#ifndef LF_FL16_4X2_BS
#define LF_FL16_4X2_BS 1
#endif
#if LF_FL16_4X2_BS
#define LF_FL16_4X4_TU 1
#include "flash90_4x4_common.cuh"
#include "trim16_mode.h"

namespace fl90 {

#ifndef LF_FL16_4X2_MIN_N
#define LF_FL16_4X2_MIN_N 449
#endif
#ifndef LF_FL16_4X2_MAX_N
#define LF_FL16_4X2_MAX_N 640
#endif

struct Div4x2 {
  int items = 0, qtp = 0, rotMode = 0;
  FastDiv fdG{}, fdQ{}, fdH{};
};

#if LF_FL90
FL90_DEVI void unpackQ8Reg4x2(const uint32_t (&q8)[4], uint32_t (&qReg)[2][4], int g, int tig) {
  const int srcLo = (g << 2) | (tig >> 1), srcHi = srcLo | 2;
  const bool hi16 = (tig & 1) != 0;
#pragma unroll
  for (int kq = 0; kq < 2; ++kq) {
    const uint32_t w0 = __shfl_sync(~0u, q8[2 * kq],     srcLo);
    const uint32_t w1 = __shfl_sync(~0u, q8[2 * kq + 1], srcLo);
    const uint32_t w2 = __shfl_sync(~0u, q8[2 * kq],     srcHi);
    const uint32_t w3 = __shfl_sync(~0u, q8[2 * kq + 1], srcHi);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][0]) : "h"((uint16_t)(hi16 ? (w0 >> 16) : (w0 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][1]) : "h"((uint16_t)(hi16 ? (w1 >> 16) : (w1 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][2]) : "h"((uint16_t)(hi16 ? (w2 >> 16) : (w2 & 0xffffu))));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(qReg[kq][3]) : "h"((uint16_t)(hi16 ? (w3 >> 16) : (w3 & 0xffffu))));
  }
}

template <int N, int STG>
FL90_DEVI void issueQK16_4x2RS(int s, uint32_t kdRowLo, const uint32_t (&qReg)[2][4], uint32_t (&S)[16]) {
  fenceR(S); wgFence();
  constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  const uint32_t kdLo = kdRowLo + (uint32_t)s * (STG >> 4);
  const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = kd0 + 2ull;
  if constexpr (N == 16)      { mmaSTail(*reinterpret_cast<uint32_t(*)[4]>(S), qReg[0], kd0); mmaSTail(*reinterpret_cast<uint32_t(*)[4]>(S), qReg[1], kd1); }
  else if constexpr (N == 32) { mmaSHalf(*reinterpret_cast<uint32_t(*)[8]>(S), qReg[0], kd0); mmaSHalf(*reinterpret_cast<uint32_t(*)[8]>(S), qReg[1], kd1); }
  else if constexpr (N == 48) { mmaS48(*reinterpret_cast<uint32_t(*)[12]>(S), qReg[0], kd0);  mmaS48(*reinterpret_cast<uint32_t(*)[12]>(S), qReg[1], kd1); }
  else                        { mmaS(S, qReg[0], kd0);                                         mmaS(S, qReg[1], kd1); }
  wgCommit();
}
#endif

template <int LAST, bool APPROX, bool BIAS_T, bool RF3_TRIM = false>
__global__ void __launch_bounds__(640, 1) streamRows16_4x2BsK(const __grid_constant__ Params p, const __grid_constant__ Div4x2 div) {
#if LF_FL90
#if LF_FL8_ONLY
  if constexpr (true) { __trap(); } else {
#endif
  constexpr int D = 32, NST = 3, QSLOTS = 2;
  constexpr int KV_ROW = BK * D * 4;              // 8192 B (4096 K + 4096 V)
  constexpr int KV0_OFF = 2 * BIAS_B;             // 16384 B
  constexpr int STG = 2 * BIAS_B + 4 * KV_ROW;    // 49152 B/stage
  constexpr int Q_TILE = 4 * BQ * D * 2;          // 16384 B (4 rows x 64x32 half)
  constexpr int Q_PAIR = 2 * Q_TILE;              // 32768 B (2 query tiles x 4 rows)
  constexpr int O_ONES = NST * STG;               // 147456 B
  constexpr int O_Q = O_ONES + 2048;              // 149504 B
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;   // 215040 B
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 215120 B <= 232448 B
  static_assert(TOTAL_B <= 232448, "streamRows16_4x2BsK smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 2); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const uint32_t onesH2 = asU32(__float2half2_rn(1.f / p.outSc));
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = onesH2;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int b = (div.rotMode == 0) ? (int)blockIdx.x : div.fdG.rem((int)blockIdx.x + k * div.rotMode, G);
    const int item = b + k * G;
    if (item >= div.items) return false;
    const int grp = div.fdQ.div(item);
    const int qi = item - grp * div.qtp;
    if (heads == 4) { row0 = (grp >> 2) * 4; h = grp & 3; }
    else { const int rg = div.fdH.div(grp); h = grp - rg * heads; row0 = rg * 4; }
    q0 = qi * (2 * BQ);
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int pTid = tid & 127;
    if (pTid == 0) {
      const bool hintB = p.bHint != 0;
      uint64_t polB = 0;
      if (hintB) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polB));
      int s = 0; uint32_t ph = 0u, u = 0u;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        const bool solo = (q0 + BQ >= n);
        const uint32_t bBytes = solo ? (uint32_t)BIAS_B : (uint32_t)(2 * BIAS_B);
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          if (u >= NST) {
            barWait(empty + s, ph ^ 1u);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          }
          const uint32_t stgAddr = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, bBytes);
          if constexpr (BIAS_T) {
            tma3H(hintB, polB, stgAddr, &p.mb, full + s, q0, t * BK, h);
            if (!solo) tma3H(hintB, polB, stgAddr + BIAS_B, &p.mb, full + s, q0 + BQ, t * BK, h);
          } else {
            tma3H(hintB, polB, stgAddr, &p.mb, full + s, t * BK, q0, h);
            if (!solo) tma3H(hintB, polB, stgAddr + BIAS_B, &p.mb, full + s, t * BK, q0 + BQ, h);
          }
          if (++s == NST) { s = 0; ph ^= 1u; }
        }
      }
    } else if (pTid == 32) {
      int s = 0; uint32_t ph = 0u, u = 0u;
      int q0, row0, h;
      constexpr uint32_t kvBytes = (uint32_t)(4 * KV_ROW);
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          if (u >= NST) {
            barWait(empty + s, ph ^ 1u);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          }
          const uint32_t dst = su(smem) + (uint32_t)s * STG + KV0_OFF;
          barExpect(full + s, kvBytes);
          if (p.pv8tPack) {
            tma3(dst, &p.mk8, full + s, 0, (t * 4 + h) * 256, row0 >> 2);
          } else {
            asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                         :: "r"(dst), "l"(&p.mk8), "r"(su(full + s)),
                            "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
          }
          if (++s == NST) { s = 0; ph ^= 1u; }
        }
      }
    } else if (pTid == 64) {
      int q0, row0, h;
      const bool qb = (LF_Q16_BYTES != 0) && APPROX && p.qBytes;
      const uint32_t qB = qb ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        const int qs = k & 1;
        if (k >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(k >> 1) - 1u) & 1u);
        const bool solo = (q0 + BQ >= n);
        const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
        barExpect(qFull + qs, solo ? qB : (2u * qB));
        tma3(qDst, &p.mq8, qFull + qs, qC0, q0, qR0);
        if (!solo) tma3(qDst + Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int bsTq = wg >> 1, rA = (wg & 1) * 2, rB = rA + 1;
  const float qs = p.scale * LOG2E;
  const uint32_t smBase = su(smem);
  uint32_t bBase0;
  if constexpr (BIAS_T) {
    const int trow = ((lane & 16) >> 1) + (lane & 7);
    const int tcol = warp * 2 + ((lane >> 3) & 1);
    bBase0 = smBase + ((uint32_t)trow * 128u + (((uint32_t)tcol ^ ((uint32_t)lane & 7u)) << 4));
  } else {
    const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
    bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  }
  const uint32_t kBase0 = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
  const uint32_t kdBase0 = (uint32_t)desc64(kBase0);
  constexpr uint32_t KD_RSTEP = KV_ROW >> 4;
  const uint32_t kdALo = kdBase0 + (uint32_t)rA * KD_RSTEP;
  const uint32_t kdBLo = kdBase0 + (uint32_t)rB * KD_RSTEP;
  const uint32_t vBase3 = kBase0 + 4096u + 3u * KV_ROW;
  const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t V_RPOS = 0x01fffe00ull;
  constexpr int P_SH = !APPROX ? 4 : RF3_TRIM ? 6 : (LF_FL16_P6 == 9) ? 9 : (LF_FL16_P6 == 8) ? 8 : (LF_FL16_P6 == 6 || LF_FL16_P6 == 1) ? 6 : 4;
  int curS = 0; uint32_t curPh = 0u;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const bool solo = (q0 + BQ >= n);
    if (__shfl_sync(~0u, solo && bsTq == 1, 0)) {
      __syncwarp(); if (lane == 0) barArrive(qEmpty + qSlot);
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        barWait(full + curS, curPh);
        __syncwarp(); if (lane == 0) barArrive(empty + curS);
        if (++curS == NST) { curS = 0; curPh ^= 1u; }
      }
      continue;
    }
    uint32_t qRegA[2][4], qRegB[2][4];
    auto loadFp16Q = [&]() __attribute__((always_inline)) {
      const uint32_t qAOff = O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)bsTq * Q_TILE + (uint32_t)rA * 4096u;
      const uint32_t qBOff = qAOff + 4096u;
      if (!p.qPre) {
        auto scaleQTile = [&](uint32_t byteOff) __attribute__((always_inline)) {
          half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 16 + g + rr * 8;
            const int col = (tig ^ ((r >> 1) & 3)) * 8;
            uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
            uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 f = __half22float2(asH2(u4[j]));
              if (p.qBias) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
              u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
            }
            *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
          }
        };
        scaleQTile(qAOff); scaleQTile(qBOff);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
      }
      const int rr = warp * 16 + (lane & 15), sw = (rr >> 1) & 3;
      const uint32_t qAAddr = smBase + qAOff, qBAddr = smBase + qBOff;
      ldsm4x(qRegA[0], qAAddr + (uint32_t)(rr * 64 + 16 * ((0 + (lane >> 4)) ^ sw)));
      ldsm4x(qRegA[1], qAAddr + (uint32_t)(rr * 64 + 16 * ((2 + (lane >> 4)) ^ sw)));
      ldsm4x(qRegB[0], qBAddr + (uint32_t)(rr * 64 + 16 * ((0 + (lane >> 4)) ^ sw)));
      ldsm4x(qRegB[1], qBAddr + (uint32_t)(rr * 64 + 16 * ((2 + (lane >> 4)) ^ sw)));
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp(); if (lane == 0) barArrive(qEmpty + qSlot);
    };
    if constexpr (LF_Q16_BYTES != 0 && APPROX) {
      if (p.qBytes) {
        const uint32_t qAAddr8 = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)bsTq * Q_TILE + (uint32_t)rA * 2048u, 0);
        const uint32_t qBAddr8 = qAAddr8 + 2048u;
        const int rr = warp * 16 + (lane & 15), sw = (rr >> 2) & 1;
        const uint32_t off8 = (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw));
        uint32_t qa8[4], qb8[4];
        ldsm4x(qa8, qAAddr8 + off8);
        ldsm4x(qb8, qBAddr8 + off8);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp(); if (lane == 0) barArrive(qEmpty + qSlot);
        unpackQ8Reg4x2(qa8, qRegA, g, tig);
        unpackQ8Reg4x2(qb8, qRegB, g, tig);
      } else {
        loadFp16Q();
      }
    } else {
      loadFp16Q();
    }
    fenceR(qRegA[0]); fenceR(qRegA[1]); fenceR(qRegB[0]); fenceR(qRegB[1]);
    PVAcc4x4 a0{}, a1{};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, bFold1 = 0u, ovfMask = 0u;
    uint32_t carry[16], next[16];
#define STEP_4X2_BS(T_IDX, FIRST, CW, CLAST) do { \
      barWait(full + curS, curPh); \
      loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bsTq, curS, n, tig, bBase0, carry); \
      copyBias4x4<CW>(carry, next); \
      issueQK16_4x2RS<CW, STG>(curS, kdALo, qRegA, carry); \
      issueQK16_4x2RS<CW, STG>(curS, kdBLo, qRegB, next); \
      const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
      fenceR(carry); \
      softmaxPV_4x4_vd<CW, FIRST, APPROX, 2, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + (uint64_t)(3 - rA) * V_RPOS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next); \
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
      fenceR(next); \
      softmaxPV_4x4_vd<CW, FIRST, APPROX, 2, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + (uint64_t)(3 - rB) * V_RPOS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
      wgWait0(); \
      fenceR(carry); fenceR(next); a0.fence(); a1.fence(); \
      __syncwarp(); if (lane == 0) barArrive(empty + curS); \
      if (++curS == NST) { curS = 0; curPh ^= 1u; } \
    } while (0)
    STEP_4X2_BS(0, true, 64, false);
#pragma unroll 1
    for (int t = 1; t < tiles - 1; ++t) {
      STEP_4X2_BS(t, false, 64, false);
    }
    STEP_4X2_BS(tiles - 1, false, LAST, true);
#undef STEP_4X2_BS
    fenceR(qRegA[0]); fenceR(qRegA[1]); fenceR(qRegB[0]); fenceR(qRegB[1]);
    writeOut4x4<APPROX, APPROX, false, 0, false, false>(p, row0, rA, h, q0 + bsTq * BQ, warp, g, tig, a0, ovfMask, 1u, nullptr, nullptr);
    writeOut4x4<APPROX, APPROX, false, 0, false, false>(p, row0, rB, h, q0 + bsTq * BQ, warp, g, tig, a1, ovfMask, 4u, nullptr, nullptr);
  }
#if LF_FL8_ONLY
  }
#endif
#endif
}

template <class K>
static void launchPdl4x2(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, Div4x2 div, cudaStream_t stream, bool usePdl) {
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p, div);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x2: cudaLaunchKernelEx failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p, div);
  }
}

template <int LAST>
static bool run16_4x2Bs(const Params& p, int sms, bool useRh, cudaStream_t stream, bool usePdl) {
  if (p.gate8 || !useRh || sms < 114 || p.rows <= 0 || p.heads <= 0) return false;
  if (p.pv8tPack && p.heads != 4) return false;
  if (p.n < LF_FL16_4X2_MIN_N || p.n > LF_FL16_4X2_MAX_N || (p.n + BK - 1) / BK < 3) return false;
  const bool useApprox = p.approx && p.outSc >= 16.f;
  if (p.qBytes && (!LF_Q16_BYTES || !useApprox)) return false;
  if (p.out8 && (!LF_O16_BYTES || !useApprox)) return false;
  const int qt1 = (p.n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp2 = (qt1 + 1) / 2;
  const int64_t items64 = (int64_t)rg4 * p.heads * qtp2;
  if (items64 <= 0 || items64 > (1LL << 26)) return false;
  const int items2 = (int)items64;
  const int grid2 = std::min(items2, sms);
  if (grid2 <= 0) return false;
  auto gcdI = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int rot2 = ((qt1 & 1) == 0 || gcdI(grid2, qtp2) == 1) ? 0
                 : (gcdI(grid2 + 1, qtp2) == 1) ? 1
                 : (gcdI(grid2 + 3, qtp2) == 1) ? 3 : 5;
  Div4x2 div{};
  div.items = items2;
  div.qtp = qtp2;
  div.rotMode = rot2;
  div.fdG = FastDiv::make(grid2);
  div.fdQ = FastDiv::make(qtp2);
  div.fdH = FastDiv::make(p.heads);
  const bool pdlUse = usePdl && (p.n < 385);
  constexpr size_t SMEM_4X2 = 215120;
  auto go4x2 = [&](auto apTag, auto trimTag, auto btTag) {
    constexpr bool AP = decltype(apTag)::value;
    constexpr bool RF3 = decltype(trimTag)::value;
    constexpr bool BT = decltype(btTag)::value;
    auto k = streamRows16_4x2BsK<LAST, AP, BT, RF3>;
    static thread_local bool ready = false;
    setSmemOnce4(k, ready, SMEM_4X2);
    launchPdl4x2(k, dim3((unsigned)grid2), dim3(640), SMEM_4X2, p, div, stream, pdlUse);
  };
  if (useApprox) {
    trim16::dispatch([&](auto trimTag) {
      if (p.biasT) go4x2(std::true_type{}, trimTag, std::true_type{});
      else         go4x2(std::true_type{}, trimTag, std::false_type{});
    });
  } else {
    if (p.biasT) go4x2(std::false_type{}, std::false_type{}, std::true_type{});
    else         go4x2(std::false_type{}, std::false_type{}, std::false_type{});
  }
  return true;
}

bool launchStreamRows16_4x2BsTU(const Params& p, int sms, int last, bool rowHeads,
                                cudaStream_t stream, bool usePdl) {
  if (last <= 16)      return run16_4x2Bs<16>(p, sms, rowHeads, stream, usePdl);
  else if (last <= 32) return run16_4x2Bs<32>(p, sms, rowHeads, stream, usePdl);
  else if (last <= 48) return run16_4x2Bs<48>(p, sms, rowHeads, stream, usePdl);
  else                 return run16_4x2Bs<BK>(p, sms, rowHeads, stream, usePdl);
}

}  // namespace fl90
#endif  // LF_FL16_4X2_BS
