#pragma once
// Shared Hopper sm_90a ungated D=32 resident-bias attention kernel template
// (used by flash90_short_nogate_tu.cu for QT=3 [129..192] and flash90_med_nogate_tu.cu for QT=5 [257..320]).
// 640 threads = 4 consumer WGs (setmaxnreg 112) + 1 producer WG (setmaxnreg 32), 0 spills:
//  - QT=3 (129..192): mixed 2Q x 2R (qt 0..1) + 1Q x 4R (qt 2), NST_P=NST_S=3, QSLOTS=2 on E8 & F16
//  - QT=5 (257..320): mixed 2Q x 2R (qt 0..3) + 1Q x 4R (qt 4), NST_P=5, NST_S=5(E8)/4(F16), QSLOTS=2 on E8 & F16
//  - Compile-time unrolled FIX{3,5} stepPipe overlapping PV(t) WGMMA with bias ldmatrix + QK(t+1) WGMMA + EARLY_REL
//  - Compact LAST=16/32/48/64 bias tail (SW32/64/128) + one-time PRE_MASK + Q_LDSM + 4D K+V TMA (F16)
//  - Exact FP32-accum path (100% SHA-256 bit-exact with flash90K) and --approx HACC32 path (mmaOLH + folded exp2 + pvOvf)
//  - ZERO_Y register-direct coalesced uint2 output stores (0 SMEM staging) + PDL
#include "tu_common.cuh"
#include "flash90_long.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <type_traits>

namespace fl90 {
namespace ng32 {

constexpr int NG_BQ = 64, NG_BK = 64, NG_D = 32;
constexpr int NG_BIAS_B = NG_BQ * NG_BK * 2;  // 8,192 B
constexpr float NG_LOG2E = 1.44269504088896340736f;

struct NgSched {
  int groups;
  int ctas;
  int sets;
  int mainB;
  int spare;
  int chunk;
  int left;
};

struct NogateP {
  // 2-row TMA descriptors (2Q x 2R pair CTAs)
  CUtensorMap mqk8;    // E8: {32,64,2} SW32 u8 (Q & K); F16: 4D {32,64,2,2} SW64 f16 (K+V)
  CUtensorMap mv16;    // E8: {32,64,2} SW64 f16 (V);     F16: {32,64,2} SW64 f16 (Q)
  // 4-row TMA descriptors (1Q x 4R solo CTAs; unused when QT is even)
  CUtensorMap mqk8_4;  // E8: {32,64,4} SW32 u8 (Q & K); F16: 4D {32,64,2,4} SW64 f16 (K+V)
  CUtensorMap mv16_4;  // E8: {32,64,4} SW64 f16 (V);     F16: {32,64,4} SW64 f16 (Q)
  // Bias TMA descriptors
  CUtensorMap mb;
  CUtensorMap mbTail;
  half* out;
  unsigned* pvOvf;
  size_t outRowStride;
  size_t outPosStride;
  int n;
  int heads;
  int rows;
  int rg2;
  int rg4;
  float qs;
  int pairCtas;
  NgSched pairS;
  NgSched soloS;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define NG_FL90 1
#else
#define NG_FL90 0
#endif

#if NG_FL90
constexpr float NG_HACC_LO = -2032.f, NG_HACC_HI = 4000.f, NG_HACC_NONE = -2033.f;
#define NG_DEVI static __device__ __forceinline__

NG_DEVI uint32_t ngSu(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
NG_DEVI __half2 ngAsH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
NG_DEVI uint32_t ngAsU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
NG_DEVI uint32_t ngPack2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
NG_DEVI uint32_t ngEx2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x));
  return r;
}
NG_DEVI uint32_t ngFoldBHacc(uint32_t x) {
  uint32_t b;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80208020u), "r"(0x017f017fu));
  return b;
}
NG_DEVI uint32_t ngEx2Fold192s(uint32_t s, uint32_t b) {
  uint32_t r, q;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00200020u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(q) : "r"(r));
  return q;
}
NG_DEVI uint32_t ngExpCarry2(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }
NG_DEVI void ngBarInit(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(ngSu(b)), "r"(n) : "memory");
}
NG_DEVI void ngBarArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(ngSu(b)) : "memory");
}
NG_DEVI void ngBarExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(ngSu(b)), "r"(bytes) : "memory");
}
NG_DEVI void ngBarWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(ngSu(b)), "r"(phase) : "memory");
}
NG_DEVI void ngTma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(ngSu(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
NG_DEVI void ngTma4(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(ngSu(bar)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
NG_DEVI void ngLdsm4x(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
NG_DEVI void ngWgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
NG_DEVI void ngWgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
NG_DEVI void ngWgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int N> NG_DEVI void ngFenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> NG_DEVI void ngFenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
NG_DEVI uint64_t ngDesc32(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
}
NG_DEVI uint64_t ngDesc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}

NG_DEVI void ngMmaS8_64(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
NG_DEVI void ngMmaS8_48(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]),
                 "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
NG_DEVI void ngMmaS8_32(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
NG_DEVI void ngMmaS8_16(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
NG_DEVI void ngMmaS16_64(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
NG_DEVI void ngMmaS16_48(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]),
                 "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
NG_DEVI void ngMmaS16_32(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
NG_DEVI void ngMmaS16_16(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
NG_DEVI void ngMmaOL(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
NG_DEVI void ngMmaOLH(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#endif

template <int QT, int LAST, bool E8>
struct NogateLay {
  static_assert(QT == 3 || QT == 5);
  static_assert(LAST == 16 || LAST == 32 || LAST == 48 || LAST == 64);
  static constexpr bool HAS_SOLO = true;
  static constexpr int NPAIRS = QT / 2;
  static constexpr int THREADS = 640;
  static constexpr int NST_P = QT;
  static constexpr int NST_S = (QT == 5 && !E8) ? 4 : QT;
  static constexpr int MAX_NST = QT;
  static constexpr int QSLOTS = 2;
  static constexpr int Q_WG = E8 ? 2048 : 4096;
  static constexpr int QGB = 4 * Q_WG;  // no gates
  static constexpr int BIAS_TAIL_B = (LAST == 16) ? 2048 : (LAST == 32) ? 4096 : NG_BIAS_B;
  static constexpr int BIAS_PLANE = (QT - 1) * NG_BIAS_B + BIAS_TAIL_B;

  static constexpr int STG_P = E8 ? (2 * 2048 + 2 * 4096) : (2 * 8192);
  static constexpr int RING_P = NST_P * STG_P;
  static constexpr int O_BIAS_P = RING_P;
  static constexpr int RB_P = RING_P + 2 * BIAS_PLANE;

  static constexpr int STG_S = E8 ? (4 * 2048 + 4 * 4096) : (4 * 8192);
  static constexpr int RING_S = NST_S * STG_S;
  static constexpr int O_BIAS_S = RING_S;
  static constexpr int RB_S = HAS_SOLO ? (RING_S + BIAS_PLANE) : 0;

  static constexpr int O_ONES = (RB_P > RB_S) ? RB_P : RB_S;
  static constexpr int O_QGS = O_ONES + 2048;
  static constexpr int O_BARS = O_QGS + QSLOTS * QGB;
  static constexpr int BYTES = O_BARS + 256;

  static_assert(O_ONES < (1 << 18), "nogate32K O_ONES must fit 14-bit WGMMA LDO");
  static_assert((O_BIAS_P & 1023) == 0 && (O_BIAS_S & 1023) == 0 && (BIAS_PLANE & 1023) == 0, "bias alignment");
  static_assert((2 * MAX_NST + 2 * QSLOTS + 2) * 8 <= 256, "mbarrier space");
  static_assert(BYTES <= 232448, "nogate32K SMEM overflow");
};

static inline NgSched buildNgSched(int groups, int ctas, int rg, int& maxIters) {
  NgSched s{};
  s.groups = groups;
  s.ctas = ctas;
  if (ctas <= 0 || groups <= 0 || rg <= 0) { maxIters = 0; return s; }
  s.sets = ctas / groups;
  s.mainB = s.sets * groups;
  s.spare = ctas - s.mainB;
  if (s.sets == 0) {
    const uint64_t tot = (uint64_t)groups * (uint64_t)rg;
    maxIters = (int)((tot + (uint64_t)ctas - 1) / (uint64_t)ctas);
    return s;
  }
  if (s.spare == 0) {
    maxIters = (rg + s.sets - 1) / s.sets;
    return s;
  }
  const int c0 = rg / s.sets;
  const int c1 = (int)(((uint64_t)rg * (uint64_t)groups + (uint64_t)(2 * s.spare + ctas - 1)) / (uint64_t)ctas);
  const int d0 = c0 < c1 ? c0 : c1;
  const int c2 = (int)(((uint64_t)rg * (uint64_t)groups + (uint64_t)(ctas - 1)) / (uint64_t)ctas);
  const int d1 = c0 < c2 ? c0 : c2;
  auto evalCh = [&](int ch, int& spM) {
    const int lf = rg - s.sets * ch;
    spM = (lf > 0) ? (int)(((uint64_t)lf * (uint64_t)groups + (uint64_t)(s.spare - 1)) / (uint64_t)s.spare) : 0;
    return ch > spM ? ch : spM;
  };
  int sp0 = 0, sp1 = 0;
  const int m0 = evalCh(d0, sp0), m1 = evalCh(d1, sp1);
  s.chunk = (m1 < m0 || (m1 == m0 && sp1 < sp0)) ? d1 : d0;
  s.left = rg - s.sets * s.chunk;
  const int spareMax = (s.chunk == d1) ? sp1 : sp0;
  const int noSpareMax = (rg + s.sets - 1) / s.sets;
  if (s.left == 0 || spareMax >= noSpareMax) {
    s.ctas = s.mainB;
    s.spare = 0;
    s.chunk = 0;
    s.left = 0;
    maxIters = noSpareMax;
  } else {
    maxIters = s.chunk > spareMax ? s.chunk : spareMax;
  }
  return s;
}

template <int QT, int LAST, bool E8, bool HACC>
__global__ void __launch_bounds__(640, 1)
nogate32K(const __grid_constant__ NogateP p) {
#if NG_FL90
  using L = NogateLay<QT, LAST, E8>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty  = full + L::MAX_NST;
  uint64_t* qFull  = empty + L::MAX_NST;
  uint64_t* qEmpty = qFull + L::QSLOTS;
  uint64_t* bFull  = qEmpty + L::QSLOTS;
  uint64_t* bEmpty = bFull + 1;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, W = heads * NG_D;
  const bool isPairCta = L::HAS_SOLO ? ((int)blockIdx.x < p.pairCtas) : true;
  const NgSched sc = isPairCta ? p.pairS : p.soloS;
  const int lbid = isPairCta ? (int)blockIdx.x : ((int)blockIdx.x - p.pairCtas);
  const int rg = isPairCta ? p.rg2 : p.rg4;

  if (tid == 0) {
    for (int s = 0; s < L::MAX_NST; ++s) {
      ngBarInit(full + s, 1);
      ngBarInit(empty + s, 16);
    }
    for (int qs = 0; qs < L::QSLOTS; ++qs) {
      ngBarInit(qFull + qs, 1);
      ngBarInit(qEmpty + qs, 16);
    }
    ngBarInit(bFull, 1);
    ngBarInit(bEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + L::O_ONES)[tid] = 0x3C003C00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  if (lbid >= sc.ctas) return;

  int mR0 = 0, mR1 = 0, sLo = 0, sHi = 0;
  uint64_t allLo = 0, allHi = 0;
  const uint64_t totAll = (uint64_t)sc.groups * (uint64_t)rg;
  if (sc.sets == 0) {
    allLo = ((uint64_t)lbid * totAll) / (uint64_t)sc.ctas;
    allHi = ((uint64_t)(lbid + 1) * totAll) / (uint64_t)sc.ctas;
  } else if (sc.spare == 0) {
    const int sIdx = lbid / sc.groups;
    mR0 = (int)(((uint64_t)rg * (uint64_t)sIdx) / (uint64_t)sc.sets);
    mR1 = (int)(((uint64_t)rg * (uint64_t)(sIdx + 1)) / (uint64_t)sc.sets);
  } else if (lbid < sc.mainB) {
    mR0 = (lbid / sc.groups) * sc.chunk;
    mR1 = mR0 + sc.chunk;
  } else if (sc.left > 0) {
    const int j = lbid - sc.mainB;
    const uint64_t totS = (uint64_t)sc.left * (uint64_t)sc.groups;
    sLo = (int)(((uint64_t)j * totS) / (uint64_t)sc.spare);
    sHi = (int)(((uint64_t)(j + 1) * totS) / (uint64_t)sc.spare);
  }

  auto runMode = [&](auto pairTag) {
    constexpr bool IS_PAIR = decltype(pairTag)::value;
    constexpr int NST = IS_PAIR ? L::NST_P : L::NST_S;
    constexpr int STG = IS_PAIR ? L::STG_P : L::STG_S;
    constexpr int O_BIAS = IS_PAIR ? L::O_BIAS_P : L::O_BIAS_S;
    constexpr int BIAS_BYTES = IS_PAIR ? (2 * L::BIAS_PLANE) : L::BIAS_PLANE;
    constexpr int RR = IS_PAIR ? 2 : 4;

    auto itemAt = [&](int k, int& qt0, int& row0, int& h, int& cmb) -> bool {
      int gIdx = 0, rIdx = 0;
      if (sc.sets == 0) {
        const uint64_t it = allLo + (uint64_t)k;
        if (it >= allHi) return false;
        gIdx = (int)(it / (uint64_t)rg);
        rIdx = (int)(it - (uint64_t)gIdx * (uint64_t)rg);
      } else if (sc.spare == 0 || lbid < sc.mainB) {
        rIdx = mR0 + k;
        if (rIdx >= mR1) return false;
        gIdx = lbid % sc.groups;
      } else {
        const int it = sLo + k;
        if (it >= sHi) return false;
        gIdx = it / sc.left;
        rIdx = sc.sets * sc.chunk + (it - gIdx * sc.left);
      }
      if constexpr (IS_PAIR) {
        if constexpr (L::NPAIRS == 1) {
          h = gIdx;
          qt0 = 0;
        } else {
          static_assert(L::NPAIRS == 2);
          h = gIdx >> 1;
          qt0 = (gIdx & 1) << 1;
        }
      } else {
        qt0 = QT - 1;
        h = gIdx;
      }
      row0 = rIdx * RR;
      cmb = gIdx;
      return true;
    };

    if (wg == 4) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
      if ((tid & 127) == 0) {
        const CUtensorMap* mqk = IS_PAIR ? &p.mqk8 : &p.mqk8_4;
        const CUtensorMap* mv  = IS_PAIR ? &p.mv16 : &p.mv16_4;
        auto issueQ = [&](int kk) {
          int qt0, row0, h, cmb;
          if (!itemAt(kk, qt0, row0, h, cmb)) return;
          const int qs = (L::QSLOTS == 1) ? 0 : (kk & 1);
          if (kk >= L::QSLOTS) ngBarWait(qEmpty + qs, ((uint32_t)(kk / L::QSLOTS) - 1u) & 1u);
          const uint32_t dst = ngSu(smem) + (uint32_t)(L::O_QGS + qs * L::QGB);
          ngBarExpect(qFull + qs, (uint32_t)L::QGB);
          if constexpr (IS_PAIR) {
            if constexpr (E8) {
              ngTma3(dst,               mqk, qFull + qs, h * NG_D, qt0 * NG_BQ,       row0);
              ngTma3(dst + 2 * L::Q_WG, mqk, qFull + qs, h * NG_D, (qt0 + 1) * NG_BQ, row0);
            } else {
              ngTma3(dst,               mv,  qFull + qs, h * NG_D, qt0 * NG_BQ,       row0);
              ngTma3(dst + 2 * L::Q_WG, mv,  qFull + qs, h * NG_D, (qt0 + 1) * NG_BQ, row0);
            }
          } else {
            if constexpr (E8) {
              ngTma3(dst, mqk, qFull + qs, h * NG_D, qt0 * NG_BQ, row0);
            } else {
              ngTma3(dst, mv,  qFull + qs, h * NG_D, qt0 * NG_BQ, row0);
            }
          }
        };

        int curCmb = -1, st = 0; (void)st;
        uint32_t bPh = 0, ph = 0, wrapped = 0; (void)ph; (void)wrapped;
        issueQ(0);
        int qt0, row0, h, cmb;
        for (int k = 0; itemAt(k, qt0, row0, h, cmb); ++k) {
          if (cmb != curCmb) {
            if (curCmb != -1) ngBarWait(bEmpty, (bPh - 1u) & 1u);
            ngBarExpect(bFull, (uint32_t)BIAS_BYTES);
            const uint32_t bp = ngSu(smem) + (uint32_t)O_BIAS;
            const CUtensorMap* mt = (LAST == 16 || LAST == 32) ? &p.mbTail : &p.mb;
            constexpr int NQ = IS_PAIR ? 2 : 1;
#pragma unroll
            for (int wq = 0; wq < NQ; ++wq) {
              const uint32_t plane = bp + (uint32_t)(wq * L::BIAS_PLANE);
#pragma unroll
              for (int t = 0; t < QT - 1; ++t)
                ngTma3(plane + (uint32_t)(t * NG_BIAS_B), &p.mb, bFull, t * NG_BK, (qt0 + wq) * NG_BQ, h);
              ngTma3(plane + (uint32_t)((QT - 1) * NG_BIAS_B), mt, bFull, (QT - 1) * NG_BK, (qt0 + wq) * NG_BQ, h);
            }
            curCmb = cmb;
            ++bPh;
          }
          issueQ(k + 1);
#pragma unroll
          for (int t = 0; t < QT; ++t) {
            const int s = (NST == QT) ? t : st;
            if constexpr (NST == QT) {
              if (k > 0) ngBarWait(empty + s, ((uint32_t)k - 1u) & 1u);
            } else {
              if (wrapped) ngBarWait(empty + s, ph ^ 1u);
            }
            const uint32_t sAddr = ngSu(smem) + (uint32_t)(s * STG);
            ngBarExpect(full + s, (uint32_t)STG);
            if constexpr (E8) {
              constexpr int K_STG = RR * 2048;
              ngTma3(sAddr,         mqk, full + s, 2 * W + h * NG_D, t * NG_BK, row0);
              ngTma3(sAddr + K_STG, mv,  full + s, 2 * W + h * NG_D, t * NG_BK, row0);
            } else {
              ngTma4(sAddr, mqk, full + s, h * NG_D, t * NG_BK, 1, row0);
            }
            if constexpr (NST != QT) {
              if (++st == NST) { st = 0; ph ^= 1u; wrapped = 1u; }
            }
          }
        }
      }
      return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
    const int wq = IS_PAIR ? (wg >> 1) : 0;
    const int wr = IS_PAIR ? (wg & 1) : wg;
    const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int bkb = lane >> 4;
    const int valid = n - (QT - 1) * NG_BK;
    const uint32_t biasBase = ngSu(smem) + (uint32_t)(O_BIAS + wq * L::BIAS_PLANE);
    const uint32_t onesAddr = ngSu(smem + L::O_ONES);
    constexpr int K_STG = RR * 2048;
    const uint32_t k0Stage = ngSu(smem) + (uint32_t)(E8 ? (wr * 2048) : (wr * 8192));
    const uint32_t v0Stage = ngSu(smem) + (uint32_t)(E8 ? (K_STG + wr * 4096) : (wr * 8192 + 4096));
    const uint32_t startBaseS = (v0Stage >> 4) + ((onesAddr - v0Stage) << 12);
    constexpr uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);

    auto maskBias = [&]() {
      if (valid < LAST) {
        const int r = tid >> 4;
        const int c = (LAST - 16) + (tid & 15);
        if (c >= valid) {
          constexpr int NQ = IS_PAIR ? 2 : 1;
#pragma unroll
          for (int q = 0; q < NQ; ++q) {
            const int tailBase = O_BIAS + q * L::BIAS_PLANE + (QT - 1) * NG_BIAS_B;
            if constexpr (LAST == 16) {
              *reinterpret_cast<uint16_t*>(smem + tailBase + r * 32 + ((c * 2) ^ (((r >> 2) & 1) << 4))) = 0xfc00u;
              *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 32 + ((c * 2) ^ ((((r + 32) >> 2) & 1) << 4))) = 0xfc00u;
            } else if constexpr (LAST == 32) {
              *reinterpret_cast<uint16_t*>(smem + tailBase + r * 64 + ((c * 2) ^ (((r >> 1) & 3) << 4))) = 0xfc00u;
              *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 64 + ((c * 2) ^ ((((r + 32) >> 1) & 3) << 4))) = 0xfc00u;
            } else {
              *reinterpret_cast<uint16_t*>(smem + tailBase + r * 128 + ((c * 2) ^ ((r & 7) << 4))) = 0xfc00u;
              *reinterpret_cast<uint16_t*>(smem + tailBase + (r + 32) * 128 + ((c * 2) ^ (((r + 32) & 7) << 4))) = 0xfc00u;
            }
          }
        }
      }
      asm volatile("barrier.cta.sync 1, 512;\n" ::: "memory");
    };

    int curCmb = -1, curS = 0; (void)curS;
    uint32_t bPh = 0, curPh = 0u; (void)curPh;
    int qt0, row0, h, cmb;
    for (int k = 0; itemAt(k, qt0, row0, h, cmb); ++k) {
      if (cmb != curCmb) {
        ngBarWait(bFull, bPh & 1u);
        maskBias();
        curCmb = cmb;
        ++bPh;
      }
      const int qt = qt0 + wq;
      const int q0 = qt * NG_BQ;
      const bool live = (row0 + wr) < p.rows;

      const int qsl = (L::QSLOTS == 1) ? 0 : (k & 1);
      ngBarWait(qFull + qsl, ((uint32_t)(k / L::QSLOTS)) & 1u);
      const uint32_t qSlot = ngSu(smem) + (uint32_t)(L::O_QGS + qsl * L::QGB);
      uint32_t qa[E8 ? 1 : 2][4];
      {
        const int rr = warp * 16 + (lane & 15);
        if constexpr (E8) {
          const uint32_t qS = qSlot + (uint32_t)(wg * 2048);
          const int sw = (rr >> 2) & 1;
          ngLdsm4x(qa[0], qS + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
        } else {
          const uint32_t qS = qSlot + (uint32_t)(wg * 4096);
          const int sw = (rr >> 1) & 3;
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t v[4];
            ngLdsm4x(v, qS + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 f = __half22float2(ngAsH2(v[j]));
              qa[ks][j] = ngPack2(f.x * p.qs, f.y * p.qs);
            }
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) ngBarArrive(qEmpty + qsl);

      float o[HACC ? 1 : 16], l[HACC ? 1 : 4]; (void)o; (void)l;
      uint32_t oh[HACC ? 8 : 1], lh[HACC ? 2 : 1]; (void)oh; (void)lh;
      if constexpr (HACC) {
#pragma unroll
        for (int i = 0; i < 8; ++i) oh[i] = 0u;
        lh[0] = 0u; lh[1] = 0u;
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) l[i] = 0.f;
      }
      auto fenceAcc = [&]() {
        if constexpr (HACC) {
          ngFenceR(oh);
          ngFenceR(lh);
        } else {
          ngFenceF(o);
          ngFenceF(l);
        }
      };
      uint32_t bFold = 0u, ovfBad = 0u; (void)bFold; (void)ovfBad;
      __half2 peaks = __float2half2_rn(-INFINITY);
      __half2 threshold = peaks;
      const uint32_t fullPh = (uint32_t)k & 1u;

      auto loadQK = [&](auto tTag, int sIn, uint32_t phIn, auto& S, auto widthTag) {
        constexpr int t = decltype(tTag)::value;
        constexpr int N = decltype(widthTag)::value;
        const int s = (NST == QT) ? t : sIn;
        const uint32_t sPh = (NST == QT) ? fullPh : phIn;
        const uint32_t bt = biasBase + (uint32_t)(t * NG_BIAS_B);
        if constexpr (N == 16) {
          uint32_t r4[4];
          ngLdsm4x(r4, bt + (uint32_t)(brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4)));
          S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        } else if constexpr (N == 32) {
#pragma unroll
          for (int nb = 0; nb < 4; nb += 2) {
            uint32_t r4[4];
            ngLdsm4x(r4, bt + (uint32_t)(brow * 64 + ((((nb + bkb) ^ ((brow >> 1) & 3))) << 4)));
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            uint32_t r4[4];
            ngLdsm4x(r4, bt + (uint32_t)(brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4)));
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
        }
        ngBarWait(full + s, sPh);
        const uint32_t kS = k0Stage + (uint32_t)(s * STG);
        ngFenceR(S);
        ngWgFence();
        if constexpr (E8) {
          const uint64_t kd = ngDesc32(kS);
          if constexpr (N == 64) ngMmaS8_64(S, qa[0], kd);
          else if constexpr (N == 48) ngMmaS8_48(S, qa[0], kd);
          else if constexpr (N == 32) ngMmaS8_32(S, qa[0], kd);
          else ngMmaS8_16(S, qa[0], kd);
        } else {
          const uint64_t kd0 = ngDesc64(kS);
          const uint64_t kd1 = ngDesc64(kS + 32u);
          if constexpr (N == 64) { ngMmaS16_64(S, qa[0], kd0); ngMmaS16_64(S, qa[1], kd1); }
          else if constexpr (N == 48) { ngMmaS16_48(S, qa[0], kd0); ngMmaS16_48(S, qa[1], kd1); }
          else if constexpr (N == 32) { ngMmaS16_32(S, qa[0], kd0); ngMmaS16_32(S, qa[1], kd1); }
          else { ngMmaS16_16(S, qa[0], kd0); ngMmaS16_16(S, qa[1], kd1); }
        }
        ngWgCommit();
      };

      uint32_t carry[16];
      auto step = [&](auto tTag, auto curWTag, auto nxtWTag, auto firstTag) {
        constexpr int t = decltype(tTag)::value;
        constexpr int N = decltype(curWTag)::value;
        constexpr int N2 = decltype(nxtWTag)::value;
        constexpr bool FIRST = decltype(firstTag)::value;
        uint32_t S[N / 4];
#pragma unroll
        for (int i = 0; i < N / 4; ++i) S[i] = carry[i];

        __half2 x0 = ngAsH2(S[0]), x1 = ngAsH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          if constexpr (HACC) {
            x0 = __hmax2_nan(x0, ngAsH2(S[2 * nb]));
            x1 = __hmax2_nan(x1, ngAsH2(S[2 * nb + 1]));
          } else {
            x0 = __hmax2(x0, ngAsH2(S[2 * nb]));
            x1 = __hmax2(x1, ngAsH2(S[2 * nb + 1]));
          }
        }
        if constexpr (HACC) {
          if (FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            const __half2 kOff = __float2half2_rn(4.0f), kLow = __float2half2_rn(NG_HACC_NONE);
            __half2 cOld = kLow;
            if constexpr (!FIRST) { cOld = peaks; both = __hmax2_nan(both, cOld); }
            const float2 nf = __half22float2(both);
            if ((nf.x != -INFINITY) && !(nf.x >= NG_HACC_LO && nf.x <= NG_HACC_HI)) ovfBad |= 0x00008000u;
            if ((nf.y != -INFINITY) && !(nf.y >= NG_HACC_LO && nf.y <= NG_HACC_HI)) ovfBad |= 0x80000000u;
            const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
            if constexpr (!FIRST) {
              uint32_t sc;
              asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                  : "r"(ngAsU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
              asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
              const __half2 sch = __hmul2(ngAsH2(sc), ngAsH2(0x14001400u));
              const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                oh[2 * et]     = ngAsU32(__hmul2(ngAsH2(oh[2 * et]), c0h));
                oh[2 * et + 1] = ngAsU32(__hmul2(ngAsH2(oh[2 * et + 1]), c1h));
              }
              lh[0] = ngAsU32(__hmul2(ngAsH2(lh[0]), c0h));
              lh[1] = ngAsU32(__hmul2(ngAsH2(lh[1]), c1h));
            }
            threshold = __hadd2(cNew, kOff);
            bFold = ngFoldBHacc(ngAsU32(__hmax2(cNew, kLow)));
            peaks = cNew;
          }
        } else {
          if (FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            both = __hmax2(both, peaks);
            const float2 nf = __half22float2(both);
            if constexpr (!FIRST) {
              const float2 of = __half22float2(peaks);
              const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o[4 * et]     *= c0; o[4 * et + 1] *= c0;
                o[4 * et + 2] *= c1; o[4 * et + 3] *= c1;
              }
              l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
            }
            threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
            peaks = both;
          }
        }

        const int s = (NST == QT) ? t : curS;
        const uint32_t start = startBaseS + (uint32_t)s * startStepS;
        fenceAcc();
        if constexpr (HACC) {
          const uint32_t b0 = ngAsU32(__low2half2(ngAsH2(bFold))), b1 = ngAsU32(__high2half2(ngAsH2(bFold)));
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ngEx2Fold192s(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ngEx2Fold192s(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ngEx2Fold192s(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ngEx2Fold192s(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            ngWgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            ngMmaOLH(lh, oh, S + 4 * kk, vd);
          }
        } else {
          const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ngEx2h2(ngAsU32(__hsub2(ngAsH2(S[4 * kk + 0]), p0)));
            S[4 * kk + 2] = ngEx2h2(ngAsU32(__hsub2(ngAsH2(S[4 * kk + 2]), p0)));
            S[4 * kk + 1] = ngEx2h2(ngAsU32(__hsub2(ngAsH2(S[4 * kk + 1]), p1)));
            S[4 * kk + 3] = ngEx2h2(ngAsU32(__hsub2(ngAsH2(S[4 * kk + 3]), p1)));
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            ngWgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            ngMmaOL(l, o, S + 4 * kk, vd);
          }
        }
        ngWgCommit();
        if constexpr (N2 > 0) {
          int nxtS = 0; uint32_t nxtPh = 0u;
          if constexpr (NST != QT) {
            nxtS = curS + 1; nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          }
          uint32_t next[N2 / 4];
          loadQK(std::integral_constant<int, t + 1>{}, nxtS, nxtPh, next, nxtWTag);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          ngFenceR(S);
          fenceAcc();
          if (lane == 0) ngBarArrive(empty + s);
          ngWgWait0();
          ngFenceR(next);
#pragma unroll
          for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
          if constexpr (NST != QT) { curS = nxtS; curPh = nxtPh; }
        } else {
          ngWgWait0();
          ngFenceR(S);
          fenceAcc();
          if (lane == 0) ngBarArrive(empty + s);
          if constexpr (NST != QT) {
            if (++curS == NST) { curS = 0; curPh ^= 1u; }
          }
        }
      };

      loadQK(std::integral_constant<int, 0>{}, curS, curPh, carry, std::integral_constant<int, 64>{});
      ngWgWait0();
      ngFenceR(carry);
      if constexpr (QT == 3) {
        step(std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{},   std::integral_constant<int, 64>{},   std::true_type{});
        step(std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{},   std::integral_constant<int, LAST>{}, std::false_type{});
        step(std::integral_constant<int, 2>{}, std::integral_constant<int, LAST>{}, std::integral_constant<int, 0>{},    std::false_type{});
      } else {
        static_assert(QT == 5);
        step(std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{},   std::integral_constant<int, 64>{},   std::true_type{});
        step(std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{},   std::integral_constant<int, 64>{},   std::false_type{});
        step(std::integral_constant<int, 2>{}, std::integral_constant<int, 64>{},   std::integral_constant<int, 64>{},   std::false_type{});
        step(std::integral_constant<int, 3>{}, std::integral_constant<int, 64>{},   std::integral_constant<int, LAST>{}, std::false_type{});
        step(std::integral_constant<int, 4>{}, std::integral_constant<int, LAST>{}, std::integral_constant<int, 0>{},    std::false_type{});
      }

      int nQt0, nRow0, nH, nCmb;
      if (!itemAt(k + 1, nQt0, nRow0, nH, nCmb) || nCmb != curCmb) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) ngBarArrive(bEmpty);
      }

      float inv0, inv1;
      if constexpr (HACC) {
        inv0 = 1.f / __low2float(ngAsH2(lh[0]));
        inv1 = 1.f / __low2float(ngAsH2(lh[1]));
      } else {
        inv0 = 1.f / l[0];
        inv1 = 1.f / l[2];
      }
      if constexpr (HACC) {
        const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
        if (live && p.pvOvf && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
          atomicExch(p.pvOvf, 1u);
        uint32_t m0 = ngExpCarry2(lh[0]), m1 = ngExpCarry2(lh[1]);
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          m0 |= ngExpCarry2(oh[2 * et]);
          m1 |= ngExpCarry2(oh[2 * et + 1]);
        }
        const bool bad0 = live && i0 < n && ((m0 & 0x80008000u) || !isfinite(inv0));
        const bool bad1 = live && i1 < n && ((m1 & 0x80008000u) || !isfinite(inv1));
        if ((bad0 || bad1) && p.pvOvf) atomicExch(p.pvOvf, 1u);
      }

      auto writeSide = [&](int side, float inv) {
        const int i = q0 + warp * 16 + side * 8 + g;
        const size_t dst = (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + (size_t)h * NG_D;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 ov = HACC ? __half22float2(ngAsH2(oh[2 * et + side]))
                                 : make_float2(o[4 * et + 2 * side], o[4 * et + 2 * side + 1]);
          const __half2 h2 = __floats2half2_rn(ov.x * inv, ov.y * inv);
          r[et] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        const uint32_t e0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t e1 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t a0 = (tig & 1) ? e0 : r[0], a1 = (tig & 1) ? r[1] : e0;
        const uint32_t a2 = (tig & 1) ? e1 : r[2], a3 = (tig & 1) ? r[3] : e1;
        const uint32_t f0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? a0 : a2, 2);
        const uint32_t f1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? a1 : a3, 2);
        if (live && i < n) {
          const uint2 lo = (tig & 2) ? make_uint2(f0, f1) : make_uint2(a0, a1);
          const uint2 hi = (tig & 2) ? make_uint2(a2, a3) : make_uint2(f0, f1);
          const int c0 = 8 * tig;
          *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(p.out) + dst + c0)     = lo;
          *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(p.out) + dst + c0 + 4) = hi;
        }
      };

      writeSide(0, inv0);
      writeSide(1, inv1);
    }
  };

  if constexpr (L::HAS_SOLO) {
    if (isPairCta) runMode(std::true_type{});
    else runMode(std::false_type{});
  } else {
    runMode(std::true_type{});
  }
#else
  (void)p;
#endif
}

template <int QT, int LAST, bool E8, bool HACC>
static void dispatchNgOne(NogateP p, int sms, cudaStream_t stream, bool usePdl) {
  using L = NogateLay<QT, LAST, E8>;
  auto kernel = nogate32K<QT, LAST, E8, HACC>;
  static LF_TLS bool ready = false;
  if (!ready) {
    const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES);
    if (e != cudaSuccess) {
      fprintf(stderr, "flash90_nogate(qt=%d): cudaFuncSetAttribute(%d) failed: %s\n", QT, L::BYTES, cudaGetErrorString(e));
      exit(1);
    }
    ready = true;
  }

  struct SchedCache { int heads = -1, rows = -1, sms = -1; NgSched ps{}, ss{}; int pairCtas = 0; unsigned grid = 0; };
  static LF_TLS SchedCache cache{};
  unsigned grid = 0;
  if (cache.heads == p.heads && cache.rows == p.rows && cache.sms == sms) {
    p.pairS = cache.ps;
    p.soloS = cache.ss;
    p.pairCtas = cache.pairCtas;
    grid = cache.grid;
  } else {
    const int pGroups = L::NPAIRS * p.heads;
    const int maxP = (int)std::min<uint64_t>((uint64_t)pGroups * (uint64_t)p.rg2, (uint64_t)sms);
    if constexpr (!L::HAS_SOLO) {
      int dummy = 0;
      p.pairS = buildNgSched(pGroups, maxP, p.rg2, dummy);
      p.soloS = NgSched{};
      p.pairCtas = p.pairS.ctas;
      grid = (unsigned)p.pairS.ctas;
    } else {
      const int sGroups = p.heads;
      const int maxS = (int)std::min<uint64_t>((uint64_t)sGroups * (uint64_t)p.rg4, (uint64_t)sms);
      if (maxP + maxS <= sms) {
        int dummy = 0;
        p.pairS = buildNgSched(pGroups, maxP, p.rg2, dummy);
        p.soloS = buildNgSched(sGroups, maxS, p.rg4, dummy);
        p.pairCtas = p.pairS.ctas;
        grid = (unsigned)(p.pairS.ctas + p.soloS.ctas);
      } else {
        constexpr int64_t SOLO_W = 100;
        int64_t bestCost = (1LL << 62);
        int bestWhole = -1, bestPc = 0, bestSc = 0;
        NgSched bestPs{}, bestSs{};
        const int hiP = std::min(maxP, sms - 1);
        for (int pC = 1; pC <= hiP; ++pC) {
          const int sC = std::min(maxS, sms - pC);
          if (sC <= 0) continue;
          int pm = 0, sm = 0;
          NgSched ps = buildNgSched(pGroups, pC, p.rg2, pm);
          NgSched ss = buildNgSched(sGroups, sC, p.rg4, sm);
          const int64_t cost = std::max((int64_t)pm * 100, (int64_t)sm * SOLO_W);
          const int whole = (ps.spare == 0 && ss.spare == 0) ? 2 : ((ps.spare == 0 || ss.spare == 0) ? 1 : 0);
          if (cost < bestCost || (cost == bestCost && (whole > bestWhole || (whole == bestWhole && ps.ctas + ss.ctas > bestPc + bestSc)))) {
            bestCost = cost;
            bestWhole = whole;
            bestPc = ps.ctas;
            bestSc = ss.ctas;
            bestPs = ps;
            bestSs = ss;
          }
        }
        p.pairS = bestPs;
        p.soloS = bestSs;
        p.pairCtas = bestPc;
        grid = (unsigned)(bestPc + bestSc);
      }
    }
    cache = { p.heads, p.rows, sms, p.pairS, p.soloS, p.pairCtas, grid };
  }

  lf_tu::launchPdl(kernel, dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, stream, usePdl, p);
}

template <int QT, bool E8, bool HACC>
static void dispatchNgLast(const NogateP& p, int last, int sms, cudaStream_t stream, bool usePdl) {
  if (last <= 16) dispatchNgOne<QT, 16, E8, HACC>(p, sms, stream, usePdl);
  else if (last <= 32) dispatchNgOne<QT, 32, E8, HACC>(p, sms, stream, usePdl);
  else if (last <= 48) dispatchNgOne<QT, 48, E8, HACC>(p, sms, stream, usePdl);
  else dispatchNgOne<QT, 64, E8, HACC>(p, sms, stream, usePdl);
}

template <int QT, bool ALLOW_E8_EXACT = true>
static bool launchNogateQt(bool e8, bool useHacc, const half* qkvg, const half* bias, int stride,
                           half* out, int n, int heads, size_t rows, float scale,
                           size_t ors, size_t ops, unsigned* pvOvf, int sms,
                           cudaStream_t stream, bool usePdl) {
  static_assert(QT == 3 || QT == 5);
  constexpr bool HAS_SOLO = true;
  if (n < (QT - 1) * NG_BK + 1 || n > QT * NG_BK || heads <= 0 || rows == 0 || sms < 114 || (stride % 8) != 0) return false;
  if constexpr (!ALLOW_E8_EXACT) {
    if (e8 && (!useHacc || pvOvf == nullptr)) return false;
  }
  if (rows > ((size_t)1 << 20)) return false;
  if (((uintptr_t)qkvg & 15u) != 0 || ((uintptr_t)out & 7u) != 0) return false;
  if ((ors % 4) != 0 || (ops % 4) != 0) return false;

  const size_t W = (size_t)heads * NG_D;
  const int last = (n - 1) % NG_BK + 1;

  NogateP p{};
  const auto l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  auto makeMap3L2 = [&](CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                        std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
    CUtensorMap m{};
    const cuuint64_t sh[3] = { dims[0], dims[1], dims[2] };
    const cuuint64_t st[2] = { strides[0], strides[1] };
    const cuuint32_t bx[3] = { box[0], box[1], box[2] };
    const cuuint32_t sp[3] = { 1u, 1u, 1u };
    const CUresult rc = lf_tu::tmaEncoder()(
        &m, t, 3, const_cast<void*>(ptr), sh, st, bx, sp,
        CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) {
      fprintf(stderr, "flash90_nogate(qt=%d): 3D tensor map failed (%d)\n", QT, (int)rc);
      exit(1);
    }
    return m;
  };
  auto makeKv4D = [&](uint32_t rr) {
    CUtensorMap m{};
    const cuuint64_t shape[] = { (cuuint64_t)W, (cuuint64_t)n, 4u, (cuuint64_t)rows };
    const cuuint64_t pitch[] = { (cuuint64_t)4 * W * 2, (cuuint64_t)W * 2, (cuuint64_t)n * 4 * W * 2 };
    const cuuint32_t box[]   = { 32u, 64u, 2u, rr };
    const cuuint32_t step[]  = { 1u, 1u, 1u, 1u };
    const CUresult rc = lf_tu::tmaEncoder()(
        &m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, const_cast<half*>(qkvg), shape, pitch, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) {
      fprintf(stderr, "flash90_nogate(qt=%d): 4D KV tensor map failed (%d)\n", QT, (int)rc);
      exit(1);
    }
    return m;
  };

  if (e8) {
    p.mqk8 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg,
                        { (uint64_t)8 * W, (uint64_t)n, (uint64_t)rows },
                        { (uint64_t)8 * W, (uint64_t)n * 8 * W },
                        { 32u, 64u, 2u }, CU_TENSOR_MAP_SWIZZLE_32B);
    p.mv16 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                        { (uint64_t)4 * W, (uint64_t)n, (uint64_t)rows },
                        { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                        { 32u, 64u, 2u }, CU_TENSOR_MAP_SWIZZLE_64B);
    if constexpr (HAS_SOLO) {
      p.mqk8_4 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg,
                            { (uint64_t)8 * W, (uint64_t)n, (uint64_t)rows },
                            { (uint64_t)8 * W, (uint64_t)n * 8 * W },
                            { 32u, 64u, 4u }, CU_TENSOR_MAP_SWIZZLE_32B);
      p.mv16_4 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                            { (uint64_t)4 * W, (uint64_t)n, (uint64_t)rows },
                            { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                            { 32u, 64u, 4u }, CU_TENSOR_MAP_SWIZZLE_64B);
    }
  } else {
    p.mqk8 = makeKv4D(2u);
    p.mv16 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                        { (uint64_t)4 * W, (uint64_t)n, (uint64_t)rows },
                        { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                        { 32u, 64u, 2u }, CU_TENSOR_MAP_SWIZZLE_64B);
    if constexpr (HAS_SOLO) {
      p.mqk8_4 = makeKv4D(4u);
      p.mv16_4 = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                            { (uint64_t)4 * W, (uint64_t)n, (uint64_t)rows },
                            { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                            { 32u, 64u, 4u }, CU_TENSOR_MAP_SWIZZLE_64B);
    }
  }

  p.mb = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                    { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                    { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  if (last <= 16) {
    p.mbTail = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                          { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                          { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                          { 16u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_32B);
  } else if (last <= 32) {
    p.mbTail = makeMap3L2(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                          { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                          { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                          { 32u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B);
  }

  p.out = out;
  p.pvOvf = pvOvf;
  p.outRowStride = ors;
  p.outPosStride = ops;
  p.n = n;
  p.heads = heads;
  p.rows = (int)rows;
  p.rg2 = (int)((rows + 1) / 2);
  p.rg4 = (int)((rows + 3) / 4);
  p.qs = scale * NG_LOG2E;

  const bool hacc = useHacc && (pvOvf != nullptr);
  if (e8) {
    if (hacc) dispatchNgLast<QT, true, true>(p, last, sms, stream, usePdl);
    else if constexpr (ALLOW_E8_EXACT) dispatchNgLast<QT, true, false>(p, last, sms, stream, usePdl);
  } else {
    if (hacc) dispatchNgLast<QT, false, true>(p, last, sms, stream, usePdl);
    else dispatchNgLast<QT, false, false>(p, last, sms, stream, usePdl);
  }
  return true;
}

}  // namespace ng32
}  // namespace fl90
