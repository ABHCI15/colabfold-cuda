// msatr90_3wg_tu.cu - Dedicated sm_90a TU for 3-consumer-WG (BM=192) Main MSA Transition kernels (Track A3).
//   - msaTrans3WgF16K: m64n64k16.f16 W1 + ReLU + m64n256k16.f16 W2 + BF16 msa RMW + HMNMX2.NAN pvOvf guard.
//   - msaTrans3WgE8K:  m64n64k32.f16.e4m3 W1 + ReLU + m64n256k32.f16.e4m3 W2 (1979 TFLOP/s!) + HMNMX2.NAN pvOvf guard.
// Opt-out: -DLF_AF2_MSATR3WG=0.
// Adapted from af2/src/{msatr90.cuh, msatr90_fp8.cuh} (Beer-Ware License Rev. 42).
#define LF_TLS thread_local
#define LF_MSATR3WG_TU 1
#include "msatr90_3wg.h"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <utility>

namespace msatr90_3wg {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MT3_DEVI __device__ __forceinline__

MT3_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
MT3_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
MT3_DEVI void barInitFence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
MT3_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
MT3_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
MT3_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
MT3_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
MT3_DEVI void prefetchMap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int N> MT3_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
template <int N> MT3_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
MT3_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
MT3_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
MT3_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
MT3_DEVI void wgWait2() { asm volatile("wgmma.wait_group.sync.aligned 2;\n" ::: "memory"); }
MT3_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N> MT3_DEVI void fenceU(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
MT3_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
MT3_DEVI uint32_t packB(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
MT3_DEVI uint32_t packH(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
MT3_DEVI uint32_t e8x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi));
  return (uint32_t)r;
}
MT3_DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
MT3_DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
MT3_DEVI uint32_t habsMax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.NaN.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b & 0x7fff7fffu));
  return r;
}

// F16 W1: m64n64k16.f16.f16.f16 SS (16 regs!)
template <int OFFA, int OFFB, int SD>
MT3_DEVI void mmaUpF16(uint32_t (&d)[16], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\n"
      "mov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\n"
      "mov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

template <int... Is>
MT3_DEVI void upChainF16_(uint32_t (&acc)[16], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mmaUpF16<(Is >> 2) * 24576 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32, Is == 0 ? 0 : 1>(acc, alo, ahi, blo, bhi), ...);
}

// F16 W2: m64n256k16.f16.f16.f16 RS (64 regs, 0 spills!)
template <int OFF>
MT3_DEVI void mmaDownF16_h(uint32_t (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 1, 1, 1, 0;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
      "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
      "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
      "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
      "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(lo), "r"(hi), "n"(OFF >> 4));
}

// E8 W1: m64n64k32.f16.e4m3.e4m3 SS (16 regs, 1979 TFLOP/s!)
template <int OFFA, int OFFB, int SD>
MT3_DEVI void mmaUpE8_f16(uint32_t (&d)[16], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\n"
      "mov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, da, db, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %16, %20;\nadd.u32 lb, %18, %21;\n"
      "mov.b64 da, {la, %17};\nmov.b64 db, {lb, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, da, db, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

// E8 W2: m64n256k32.f16.e4m3.e4m3 RS (64 regs, 1979 TFLOP/s!)
template <int OFF>
MT3_DEVI void mmaDownE8_f16(uint32_t (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 1, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
      "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
      "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
      "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
      "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
      "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
      "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
#endif

// =================================================================================================
// Kernel 1: msaTrans3WgF16K (NCWG=3, BM=192, NTHR=512, 229,504 B SMEM)
// =================================================================================================
struct LayF16 {
  static constexpr int C = 256, I = 1024, BM = 192, BH = 64, NHC = I / BH;
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128;
  static constexpr int X_BYTES = BM * C * 2;                 // 98,304 B
  static constexpr int SLOT = 32768, NSLOT = 3;              // 98,304 B
  static constexpr int STG_LD = 36, STG_WARP = 16 * STG_LD * 4;
  static constexpr int STG_BYTES = 12 * STG_WARP;            // 27,648 B
  static constexpr int B1_BYTES = I * 2, B2_BYTES = C * 4;   //  3,072 B (half b1 + float b2!)
  static constexpr int SMEM = X_BYTES + NSLOT * SLOT + STG_BYTES + B1_BYTES + B2_BYTES + 128;
};
static_assert(LayF16::SMEM <= 232448, "msaTrans3WgF16K shared memory");

__global__ void __launch_bounds__(LayF16::NTHR, 1) msaTrans3WgF16K(const __grid_constant__ ParamsF16 p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayF16;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX   = smem;
  uint8_t* sW   = sX + L::X_BYTES;
  float*   sStg = reinterpret_cast<float*>(sW + L::NSLOT * L::SLOT);
  half*    sB1h = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(sStg) + L::STG_BYTES);
  float*   sB2  = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sB1h) + L::B1_BYTES);
  uint64_t* bars   = reinterpret_cast<uint64_t*>(sB2 + L::C);
  uint64_t* xFull  = bars;
  uint64_t* xEmpty = bars + 1;
  uint64_t* wFull  = bars + 2;
  uint64_t* wEmpty = wFull + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  // Whole rounds of 192-row tiles, then what is left dealt out as 64-row units, one product group each (lastRound below).
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nFull = first < p.full ? (p.full - first + stride - 1) / stride : 0, nIter = nFull + (first < p.units - 3 * p.full ? 1 : 0);
  auto unitOf = [&](int t, int w) __attribute__((always_inline)) {
    return t < nFull ? (first + t * stride) * 3 + w : 3 * p.full + first + w * stride;
  };

  for (int i = tid; i < L::I; i += L::NTHR) sB1h[i] = __float2half(p.b1[i]);
  if (tid < L::C) sB2[tid] = p.b2[tid];
  if (tid == 0) {
    barInit(xFull, 1); barInit(xEmpty, L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, L::NCWG); }
    barInitFence();
    prefetchMap(&p.tm_x); prefetchMap(&p.tm_w1); prefetchMap(&p.tm_w2);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<32>();
    if (warp == 0 && lane == 0) {
      int uW = 0;
      const uint32_t sXu = su(sX), sWu = su(sW);
      auto loadW1 = [&](int hc) __attribute__((always_inline)) {
        const int s = uW % L::NSLOT, ph = uW / L::NSLOT;
        if (ph > 0) barWait(wEmpty + s, (ph - 1) & 1);
        const uint32_t dst = sWu + (uint32_t)s * L::SLOT;
        barExpect(wFull + s, L::SLOT);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) tma3(dst + kc * 8192u, &p.tm_w1, wFull + s, 64 * kc, hc * L::BH);
        ++uW;
      };
      auto loadW2 = [&](int hc) __attribute__((always_inline)) {
        const int s = uW % L::NSLOT, ph = uW / L::NSLOT;
        if (ph > 0) barWait(wEmpty + s, (ph - 1) & 1);
        const uint32_t dst = sWu + (uint32_t)s * L::SLOT;
        barExpect(wFull + s, L::SLOT);
        tma3(dst, &p.tm_w2, wFull + s, hc * L::BH, 0);
        ++uW;
      };
      for (int t = 0; t < nIter; ++t) {
        if (t > 0) barWait(xEmpty, (t - 1) & 1);
        barExpect(xFull, L::X_BYTES);
#pragma unroll
        for (int w = 0; w < 3; ++w)
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma3(sXu + kc * 24576u + w * 8192u, &p.tm_x, xFull, 64 * kc, min(unitOf(t, w), p.units) * 64);
        // Paired W1(hc), W1(hc+1), W2(hc), W2(hc+1) -> ZERO cross-backedge up0/up1, ZERO C7514!
#pragma unroll 1
        for (int hc = 0; hc < L::NHC; hc += 2) {
          loadW1(hc);
          loadW1(hc + 1);
          loadW2(hc);
          loadW2(hc + 1);
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<160>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint64_t dx = desc128(su(sX) + (uint32_t)(cw * 8192));
  const uint32_t xlo = (uint32_t)dx, xhi = (uint32_t)(dx >> 32);
  const uint32_t sWu = su(sW);
  float* stg = sStg + (cw * 4 + wiw) * 16 * L::STG_LD;
  int uW = 0;
  uint32_t ovfH = 0u;

  auto issueW1 = [&](uint32_t (&upDst)[16], int& slotOut) __attribute__((always_inline)) {
    const int s = uW % L::NSLOT, ph = (uW / L::NSLOT) & 1; ++uW;
    barWait(wFull + s, ph);
    const uint64_t dw1 = desc128(sWu + (uint32_t)s * L::SLOT);
    wgFence();
    upChainF16_(upDst, xlo, xhi, (uint32_t)dw1, (uint32_t)(dw1 >> 32), std::make_integer_sequence<int, 16>{});
    wgCommit();
    slotOut = s;
  };
  auto reluHalf = [&](uint32_t (&hfDst)[16], const uint32_t (&upSrc)[16], int hc) __attribute__((always_inline)) {
    const uint32_t z0 = 0u;
#pragma unroll
    for (int c8 = 0; c8 < 8; ++c8) {
      const int col = hc * L::BH + c8 * 8 + q * 2;
      const uint32_t bh = *reinterpret_cast<const uint32_t*>(sB1h + col);
      ovfH = habsMax2(ovfH, upSrc[2 * c8]);
      ovfH = habsMax2(ovfH, upSrc[2 * c8 + 1]);
      uint32_t r0, r1;
      asm("add.rn.f16x2 %0, %1, %2;\n max.f16x2 %0, %0, %3;\n" : "=r"(r0) : "r"(upSrc[2 * c8]),     "r"(bh), "r"(z0));
      asm("add.rn.f16x2 %0, %1, %2;\n max.f16x2 %0, %0, %3;\n" : "=r"(r1) : "r"(upSrc[2 * c8 + 1]), "r"(bh), "r"(z0));
      hfDst[2 * c8]     = r0;
      hfDst[2 * c8 + 1] = r1;
    }
  };
  auto issueW2 = [&](uint32_t (&outH)[64], uint32_t (&hfSrc)[16], int& slotOut) __attribute__((always_inline)) {
    const int s = uW % L::NSLOT, ph = (uW / L::NSLOT) & 1; ++uW;
    barWait(wFull + s, ph);
    const uint64_t dw2 = desc128(sWu + (uint32_t)s * L::SLOT);
    const uint32_t w2lo = (uint32_t)dw2, w2hi = (uint32_t)(dw2 >> 32);
    fenceU(hfSrc);
    fenceU(outH);
    wgFence();
    mmaDownF16_h<0> (outH, hfSrc[0],  hfSrc[1],  hfSrc[2],  hfSrc[3],  w2lo, w2hi);
    mmaDownF16_h<32>(outH, hfSrc[4],  hfSrc[5],  hfSrc[6],  hfSrc[7],  w2lo, w2hi);
    mmaDownF16_h<64>(outH, hfSrc[8],  hfSrc[9],  hfSrc[10], hfSrc[11], w2lo, w2hi);
    mmaDownF16_h<96>(outH, hfSrc[12], hfSrc[13], hfSrc[14], hfSrc[15], w2lo, w2hi);
    wgCommit();
    slotOut = s;
  };

  for (int t = 0; t < nIter; ++t) {
    // A group without rows in the last round only keeps the producer's count: it frees each weight slab as it arrives.
    if (t >= nFull && unitOf(t, cw) >= p.units) {
      if (wiw == 0 && lane == 0) {
        barWait(xFull, t & 1);
        for (int u = 0; u < 2 * L::NHC; ++u, ++uW) {
          barWait(wFull + (int)(uW % L::NSLOT), (int)(uW / L::NSLOT) & 1);
          barArrive(wEmpty + (int)(uW % L::NSLOT));
        }
        barArrive(xEmpty);
      }
      break;
    }
    uint32_t outH[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) outH[i] = 0u;
    fenceU(outH);
    barWait(xFull, t & 1);

    // Paired up0/up1 + single hf[16] pipeline: ONLY W2(outH) crosses backedge -> ZERO C7513/C7514/C7517, STACK=0!
    uint32_t up0[16], up1[16], hf[16];
    int s2Prev = -1;
    auto runPairF16 = [&](int hc, auto hasPrevTag) __attribute__((always_inline)) {
      constexpr bool HAS_PREV = decltype(hasPrevTag)::value;
      int s1a, s1b, s2a;
      issueW1(up0, s1a);
      if constexpr (HAS_PREV) {
        wgWait1();
        fenceU(hf);
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (wiw == 0 && lane == 0) barArrive(wEmpty + s2Prev);
      }
      issueW1(up1, s1b);
      wgWait1();
      fenceU(up0);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if (wiw == 0 && lane == 0) barArrive(wEmpty + s1a);
      reluHalf(hf, up0, hc);
      issueW2(outH, hf, s2a);
      wgWait1();
      fenceU(up1);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if (wiw == 0 && lane == 0) {
        barArrive(wEmpty + s1b);
        if (hc + 2 == L::NHC) barArrive(xEmpty);
      }
      wgWait0();
      fenceU(hf);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if (wiw == 0 && lane == 0) barArrive(wEmpty + s2a);
      reluHalf(hf, up1, hc + 1);
      issueW2(outH, hf, s2Prev);
    };
    // The msa's rows as they were: rows 8 (piece & 1) on, channels 128 (piece >> 1) on, 256 bytes a row at a time.
    const long long rowBase = 64ll * unitOf(t, cw) + 16 * wiw;
    __nv_bfloat16* sM = reinterpret_cast<__nv_bfloat16*>(stg);
    constexpr int MLD = 136;
    const int cpRow = lane >> 4, cpCol = (lane & 15) * 8;
    const int remRows = (int)min(16ll, max(0ll, p.rows - rowBase));
    auto oldRow = [&](int piece, int r2) __attribute__((always_inline)) {
      return p.msa + (size_t)(rowBase + (piece & 1) * 8 + r2 + cpRow) * L::C + (piece >> 1) * 128 + cpCol;
    };
    auto fetchPiece = [&](int piece) __attribute__((always_inline)) {
#pragma unroll
      for (int r2 = 0; r2 < 8; r2 += 2)
        if ((piece & 1) * 8 + r2 + cpRow < remRows)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(sM + (r2 + cpRow) * MLD + cpCol)), "l"(oldRow(piece, r2)) : "memory");
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    // (no room beside the first piece in shared memory: the next two wait in the registers W1's products have left)
    uint4 saved[2][4];
    auto savePiece = [&](int piece, uint4 (&d)[4]) __attribute__((always_inline)) {
#pragma unroll
      for (int r2 = 0; r2 < 8; r2 += 2) {
        const bool in = (piece & 1) * 8 + r2 + cpRow < remRows;
        d[r2 >> 1] = in ? *reinterpret_cast<const uint4*>(oldRow(piece, r2)) : make_uint4(0u, 0u, 0u, 0u);
      }
    };
    runPairF16(0, std::integral_constant<bool, false>{});
#pragma unroll 1
    for (int hc = 2; hc < L::NHC - 2 * LF_AF2_MSATR_AHEAD; hc += 2) {
      runPairF16(hc, std::integral_constant<bool, true>{});
    }
    fetchPiece(0);
#if LF_AF2_MSATR_AHEAD
    runPairF16(L::NHC - 2, std::integral_constant<bool, true>{});
    savePiece(1, saved[0]);
    savePiece(2, saved[1]);
#endif

    wgWait0();
    fenceU(outH);
    fenceU(hf);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (wiw == 0 && lane == 0) barArrive(wEmpty + s2Prev);

#pragma unroll
    for (int i = 0; i < 64; ++i) ovfH = habsMax2(ovfH, outH[i]);

    // Four pieces: add, round, write back; each piece's place in shared memory takes the next as soon as it is read out.
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int ch = pass >> 1, rh = pass & 1, cBase = ch * 128;
      if (!LF_AF2_MSATR_AHEAD || pass == 0) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      __syncwarp();
#pragma unroll
      for (int c8 = 0; c8 < 16; ++c8) {
        const int loc = 8 * c8 + 2 * q;
        const float2 bv = *reinterpret_cast<const float2*>(sB2 + cBase + loc);
        const float2 yv = __half22float2(*reinterpret_cast<const half2*>(&outH[(ch * 16 + c8) * 2 + rh]));
        __nv_bfloat162* mp = reinterpret_cast<__nv_bfloat162*>(sM + g * MLD + loc);
        const float2 ov = __bfloat1622float2(*mp);
        *mp = __floats2bfloat162_rn(ov.x + yv.x + bv.x, ov.y + yv.y + bv.y);
      }
      __syncwarp();
      __nv_bfloat16* dstCur = p.msa + (size_t)(rowBase + rh * 8) * L::C + cBase + cpCol;
#pragma unroll
      for (int r2 = 0; r2 < 8; r2 += 2) {
        const int rl = r2 + cpRow;
        uint4* at = reinterpret_cast<uint4*>(sM + rl * MLD + cpCol);
        const uint4 ob = *at;
#if LF_AF2_MSATR_AHEAD
        if (pass < 3) *at = saved[pass & 1][r2 >> 1];
#else
        if (pass < 3 && ((pass + 1) & 1) * 8 + rl < remRows)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(at)), "l"(oldRow(pass + 1, r2)) : "memory");
#endif
        if ((rh * 8 + rl) < remRows) *reinterpret_cast<uint4*>(dstCur + (size_t)rl * L::C) = ob;
      }
#if LF_AF2_MSATR_AHEAD
      if (pass == 0) savePiece(3, saved[0]);
#else
      if (pass < 3) asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    }
  }
  const uint32_t hBad = ((ovfH & 0x7c00u) == 0x7c00u || (ovfH & 0x7c000000u) == 0x7c000000u) ? 1u : 0u;
  if (hBad && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 2: msaTrans3WgE8K (NCWG=3, BM=192, NTHR=512, 228,992 B SMEM, 1979 TFLOP/s W1 & W2!)
// =================================================================================================
struct LayE8 {
  static constexpr int C = 256, I = 1024, BM = 192, BH = 128, NHC = I / BH;
  static constexpr int NCWG = 3, NTHR = (NCWG + 1) * 128;
  static constexpr int X_BYTES = BM * C;                     // 49,152 B
#if LF_AF2_MSATR_AHEAD
  // Three weight slots, and room for three of a unit's four pieces of the old msa: they are read while the last product runs.
  static constexpr int SLOT = 32768, NSLOT = 3, NAHEAD = 3;  // 98,304 B
#else
  static constexpr int SLOT = 32768, NSLOT = 4, NAHEAD = 1;  // 131,072 B
#endif
  static constexpr int MLD = 136, PIECE = 8 * MLD * 2;       // 8 rows x 128 channels, bf16
  static constexpr int STG_BYTES = 12 * NAHEAD * PIECE;      // 78,336 B (26,112)
  static constexpr int B1_BYTES = I * 2, B2_BYTES = C * 4;   //  3,072 B (half b1*midScale + float b2!)
  static constexpr int SMEM = X_BYTES + NSLOT * SLOT + STG_BYTES + B1_BYTES + B2_BYTES + 128;
};
static_assert(LayE8::SMEM <= 232448, "msaTrans3WgE8K shared memory");

__global__ void __launch_bounds__(LayE8::NTHR, 1) msaTrans3WgE8K(const __grid_constant__ ParamsE8 p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayE8;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX   = smem;
  uint8_t* sW   = sX + L::X_BYTES;
  float*   sStg = reinterpret_cast<float*>(sW + L::NSLOT * L::SLOT);
  half*    sB1h = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(sStg) + L::STG_BYTES);
  float*   sB2  = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sB1h) + L::B1_BYTES);
  uint64_t* bars   = reinterpret_cast<uint64_t*>(sB2 + L::C);
  uint64_t* xFull  = bars;
  uint64_t* xEmpty = bars + 1;
  uint64_t* wFull  = bars + 2;
  uint64_t* wEmpty = wFull + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  // Whole rounds of 192-row tiles, then what is left dealt out as 64-row units, one product group each (lastRound below).
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nFull = first < p.full ? (p.full - first + stride - 1) / stride : 0, nIter = nFull + (first < p.units - 3 * p.full ? 1 : 0);
  auto unitOf = [&](int t, int w) __attribute__((always_inline)) {
    return t < nFull ? (first + t * stride) * 3 + w : 3 * p.full + first + w * stride;
  };

  for (int i = tid; i < L::I; i += L::NTHR) sB1h[i] = __float2half(p.b1[i] * p.midScale);
  if (tid < L::C) sB2[tid] = p.b2[tid];
  if (tid == 0) {
    barInit(xFull, 1); barInit(xEmpty, L::NCWG);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, L::NCWG); }
    barInitFence();
    prefetchMap(&p.tm_x); prefetchMap(&p.tm_w1); prefetchMap(&p.tm_w2);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<32>();
    if (warp == 0 && lane == 0) {
      uint32_t uW = 0;
      const uint32_t sXu = su(sX), sWu = su(sW);
      for (int t = 0; t < nIter; ++t) {
        if (t > 0) barWait(xEmpty, (t - 1) & 1);
        barExpect(xFull, L::X_BYTES);
#pragma unroll
        for (int w = 0; w < 3; ++w) {
          const int row0 = min(unitOf(t, w), p.units) * 64;
          tma3(sXu + w * 8192u,         &p.tm_x, xFull, 0,   row0);
          tma3(sXu + 24576 + w * 8192u, &p.tm_x, xFull, 128, row0);
        }
#pragma unroll 1
        for (int hc = 0; hc < L::NHC; ++hc) {
          {
            const int s = (int)(uW % L::NSLOT);
            const uint32_t ph = uW / L::NSLOT;
            if (ph > 0) barWait(wEmpty + s, (ph - 1) & 1);
            const uint32_t dst = sWu + (uint32_t)s * L::SLOT;
            barExpect(wFull + s, L::SLOT);
            tma3(dst,         &p.tm_w1, wFull + s, 0,   hc * L::BH);
            tma3(dst + 16384, &p.tm_w1, wFull + s, 128, hc * L::BH);
            ++uW;
          }
          {
            const int s = (int)(uW % L::NSLOT);
            const uint32_t ph = uW / L::NSLOT;
            if (ph > 0) barWait(wEmpty + s, (ph - 1) & 1);
            const uint32_t dst = sWu + (uint32_t)s * L::SLOT;
            barExpect(wFull + s, L::SLOT);
            tma3(dst, &p.tm_w2, wFull + s, hc * L::BH, 0);
            ++uW;
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<160>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint64_t dx = desc128(su(sX) + (uint32_t)(cw * 8192));
  const uint32_t xlo = (uint32_t)dx, xhi = (uint32_t)(dx >> 32);
  const uint32_t sWu = su(sW);
  uint32_t uW = 0, ovfH = 0u;

  for (int t = 0; t < nIter; ++t) {
    // A group without rows in the last round only keeps the producer's count: it frees each weight slab as it arrives.
    if (t >= nFull && unitOf(t, cw) >= p.units) {
      if (wiw == 0 && lane == 0) {
        barWait(xFull, t & 1);
        for (int u = 0; u < 2 * L::NHC; ++u, ++uW) {
          barWait(wFull + (int)(uW % L::NSLOT), (int)(uW / L::NSLOT) & 1);
          barArrive(wEmpty + (int)(uW % L::NSLOT));
        }
        barArrive(xEmpty);
      }
      break;
    }
    uint32_t outH[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) outH[i] = 0u;
    fenceU(outH);
    barWait(xFull, t & 1);

    // Single up[16] + single aPack[2][4] (88 peak array regs -> STACK=0!):
    // 100% of W2(hh=0) hidden under W1(hh=1), 100% of W2(hh=1) hidden under next hc's W1(hh=0)!
    // ZERO C7513/C7514/C7517!
    uint32_t up[16], aPack[2][4];
    int prevS2 = 0;
    auto quantE8Half = [&](const uint32_t (&u)[16], int baseCol) __attribute__((always_inline)) {
      const uint32_t s1mH = packH(p.s1m, p.s1m);
      const uint32_t z0 = 0u;
#pragma unroll
      for (int k = 0; k < 16; ++k) ovfH = habsMax2(ovfH, u[k]);
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        const int bOff = baseCol + k2 * 32;
#pragma unroll
        for (int p2 = 0; p2 < 2; ++p2) {
          const int c8 = k2 * 4 + p2 * 2;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sB1h + bOff + (p2 * 2) * 8 + q * 2);
          uint32_t h0, h1;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n max.f16x2 %0, %0, %4;\n" : "=r"(h0) : "r"(u[2 * c8]),     "r"(s1mH), "r"(b0), "r"(z0));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n max.f16x2 %0, %0, %4;\n" : "=r"(h1) : "r"(u[2 * c8 + 1]), "r"(s1mH), "r"(b0), "r"(z0));
          uint16_t e0, e1, e2, e3;
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sB1h + bOff + (p2 * 2 + 1) * 8 + q * 2);
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n max.f16x2 %0, %0, %4;\n" : "=r"(h0) : "r"(u[2 * (c8 + 1)]),     "r"(s1mH), "r"(b1), "r"(z0));
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n max.f16x2 %0, %0, %4;\n" : "=r"(h1) : "r"(u[2 * (c8 + 1) + 1]), "r"(s1mH), "r"(b1), "r"(z0));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e2) : "r"(h0));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e3) : "r"(h1));
          aPack[k2][2 * p2]     = (uint32_t)e0 | ((uint32_t)e2 << 16);
          aPack[k2][2 * p2 + 1] = (uint32_t)e1 | ((uint32_t)e3 << 16);
        }
      }
    };
    auto issueW1Half = [&](uint32_t addr) __attribute__((always_inline)) {
      const uint64_t dw1 = desc128(addr);
      const uint32_t wlo = (uint32_t)dw1, whi = (uint32_t)(dw1 >> 32);
      wgFence();
      mmaUpE8_f16<0,          0,          0>(up, xlo, xhi, wlo, whi);
      mmaUpE8_f16<32,         32,         1>(up, xlo, xhi, wlo, whi);
      mmaUpE8_f16<64,         64,         1>(up, xlo, xhi, wlo, whi);
      mmaUpE8_f16<96,         96,         1>(up, xlo, xhi, wlo, whi);
      mmaUpE8_f16<24576,      16384,      1>(up, xlo, xhi, wlo, whi);
      mmaUpE8_f16<24576 + 32, 16384 + 32, 1>(up, xlo, xhi, wlo, whi);
      mmaUpE8_f16<24576 + 64, 16384 + 64, 1>(up, xlo, xhi, wlo, whi);
      mmaUpE8_f16<24576 + 96, 16384 + 96, 1>(up, xlo, xhi, wlo, whi);
      wgCommit();
    };
    auto stepHcE8 = [&](int hc, auto hasPrevTag) __attribute__((always_inline)) {
      constexpr bool HAS_PREV = decltype(hasPrevTag)::value;
      const int s1 = (int)(uW % L::NSLOT), ph1 = (int)((uW / L::NSLOT) & 1u); ++uW;
      barWait(wFull + s1, ph1);
      // Half 0: W1(0) overlaps prev W2(1) -> retire prev W2(1) -> retire W1(0) -> quant -> launch W2(0)!
      issueW1Half(sWu + (uint32_t)s1 * L::SLOT);
      if constexpr (HAS_PREV) {
        wgWait1();
        fenceU(aPack[0]); fenceU(aPack[1]);
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (wiw == 0 && lane == 0) barArrive(wEmpty + prevS2);
      }
      wgWait0();
      fenceU(up);
      quantE8Half(up, hc * L::BH);

      const int s2 = (int)(uW % L::NSLOT), ph2 = (int)((uW / L::NSLOT) & 1u); ++uW;
      barWait(wFull + s2, ph2);
      const uint64_t dw2 = desc128(sWu + (uint32_t)s2 * L::SLOT);
      const uint32_t w2lo = (uint32_t)dw2, w2hi = (uint32_t)(dw2 >> 32);
      fenceU(aPack[0]); fenceU(aPack[1]);
      fenceU(outH);
      wgFence();
      mmaDownE8_f16<0> (outH, aPack[0][0], aPack[0][1], aPack[0][2], aPack[0][3], w2lo, w2hi);
      mmaDownE8_f16<32>(outH, aPack[1][0], aPack[1][1], aPack[1][2], aPack[1][3], w2lo, w2hi);
      wgCommit();

      // Half 1: W1(1) overlaps W2(0) -> retire W2(0) -> retire W1(1) + release s1 -> quant -> launch W2(1)!
      issueW1Half(sWu + (uint32_t)s1 * L::SLOT + 8192u);
      wgWait1();
      fenceU(aPack[0]); fenceU(aPack[1]);
      wgWait0();
      fenceU(up);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if (wiw == 0 && lane == 0) {
        barArrive(wEmpty + s1);
        if (hc == L::NHC - 1) barArrive(xEmpty);
      }
      quantE8Half(up, hc * L::BH + 64);
      fenceU(aPack[0]); fenceU(aPack[1]);
      fenceU(outH);
      wgFence();
      mmaDownE8_f16<64>(outH, aPack[0][0], aPack[0][1], aPack[0][2], aPack[0][3], w2lo, w2hi);
      mmaDownE8_f16<96>(outH, aPack[1][0], aPack[1][1], aPack[1][2], aPack[1][3], w2lo, w2hi);
      wgCommit();
      prevS2 = s2;
    };
    // The msa's rows as they were, a piece at a time: rows 8 (piece & 1) on, channels 128 (piece >> 1) on.
    const long long rowBase = 64ll * unitOf(t, cw) + 16 * wiw;
    __nv_bfloat16* sMs = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(sStg) + (cw * 4 + wiw) * L::NAHEAD * L::PIECE);
    constexpr int MLD = L::MLD;
    const int cpRow = lane >> 4, cpCol = (lane & 15) * 8;
    auto fetchPiece = [&](int piece) __attribute__((always_inline)) {
      __nv_bfloat16* sM = sMs + (piece % L::NAHEAD) * (L::PIECE / 2);
      const long long r0 = rowBase + (piece & 1) * 8;
      const int c0 = (piece >> 1) * 128;
#pragma unroll
      for (int r2 = 0; r2 < 8; r2 += 2) {
        const int rl = r2 + cpRow;
        if (r0 + rl < p.rows)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(sM + rl * MLD + cpCol)), "l"(p.msa + (size_t)(r0 + rl) * L::C + c0 + cpCol) : "memory");
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    stepHcE8(0, std::integral_constant<bool, false>{});
#pragma unroll 1
    for (int hc = 1; hc < L::NHC - (L::NAHEAD > 1); ++hc) {
      stepHcE8(hc, std::integral_constant<bool, true>{});
    }
#pragma unroll
    for (int piece = 0; piece < L::NAHEAD; ++piece) fetchPiece(piece);
    if constexpr (L::NAHEAD > 1) stepHcE8(L::NHC - 1, std::integral_constant<bool, true>{});

    wgWait0();
    fenceU(outH);
    fenceU(aPack[0]); fenceU(aPack[1]);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (wiw == 0 && lane == 0) barArrive(wEmpty + prevS2);

#pragma unroll
    for (int i = 0; i < 64; ++i) ovfH = habsMax2(ovfH, outH[i]);

    // Four pieces: add, round, write back; the room of the first takes the last, read while the two between are worked on.
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int ch = pass >> 1, rh = pass & 1, cBase = ch * 128;
      __nv_bfloat16* sM = sMs + (pass % L::NAHEAD) * (L::PIECE / 2);
      if (L::NAHEAD == 1 || pass == 3) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      else if (pass == 2)              asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      else                             asm volatile("cp.async.wait_group 2;\n" ::: "memory");
      __syncwarp();
#pragma unroll
      for (int c8 = 0; c8 < 16; ++c8) {
        const int loc = 8 * c8 + 2 * q;
        const float2 bv = *reinterpret_cast<const float2*>(sB2 + cBase + loc);
        const float2 yv = __half22float2(*reinterpret_cast<const half2*>(&outH[(ch * 16 + c8) * 2 + rh]));
        __nv_bfloat162* mp = reinterpret_cast<__nv_bfloat162*>(sM + g * MLD + loc);
        const float2 ov = __bfloat1622float2(*mp);
        *mp = __floats2bfloat162_rn(ov.x + yv.x * p.s2 + bv.x, ov.y + yv.y * p.s2 + bv.y);
      }
      __syncwarp();
#pragma unroll
      for (int r2 = 0; r2 < 8; r2 += 2) {
        const int rl = r2 + cpRow;
        const uint4 ob = *reinterpret_cast<const uint4*>(sM + rl * MLD + cpCol);
        const long long gr = rowBase + rh * 8 + rl;
        if (gr < p.rows) *reinterpret_cast<uint4*>(p.msa + (size_t)gr * L::C + cBase + cpCol) = ob;
      }
      if (pass + L::NAHEAD < 4) { __syncwarp(); fetchPiece(pass + L::NAHEAD); }
    }
  }
  const uint32_t hBad = ((ovfH & 0x7c00u) == 0x7c00u || (ovfH & 0x7c000000u) == 0x7c000000u) ? 1u : 0u;
  if (hBad && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

static void setSmem(const void* fn, int bytes, const char* name) {
  cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err != cudaSuccess) { fprintf(stderr, "msatr90_3wg cudaFuncSetAttribute(%s, %d) failed: %s\n", name, bytes, cudaGetErrorString(err)); exit(1); }
}

// 512 alignment rows by L residues are seldom a whole number of rounds: at 200 residues 534 tiles on 132 blocks is four rounds and six
// tiles, a fifth round for six blocks. Those tiles go out as 64-row units instead, one a block (two or three where more is left).
template <class P> static void lastRound(P& p, int grid) {
  p.units = (int)((p.rows + 63) / 64);
#if LF_AF2_LASTROUND
  p.full = p.tiles - p.tiles % grid;
  if (3 * p.full > p.units) p.full -= grid;    // (the last tile of the last whole round is short: every unit still has its place)
#else
  p.full = p.tiles;
#endif
}

void tu_launchF16(const ParamsF16* p, int sms, cudaStream_t stream) {
  static thread_local bool ready = false;
  if (!ready) { setSmem((const void*)msaTrans3WgF16K, LayF16::SMEM, "msaTrans3WgF16K"); ready = true; }
  const unsigned grid = (unsigned)std::min(p->tiles, sms);
  ParamsF16 q = *p; lastRound(q, (int)grid);
  msaTrans3WgF16K<<<grid, LayF16::NTHR, LayF16::SMEM, stream>>>(q);
}

void tu_launchE8(const ParamsE8* p, int sms, cudaStream_t stream) {
  static thread_local bool ready = false;
  if (!ready) { setSmem((const void*)msaTrans3WgE8K, LayE8::SMEM, "msaTrans3WgE8K"); ready = true; }
  const unsigned grid = (unsigned)std::min(p->tiles, sms);
  ParamsE8 q = *p; lastRound(q, (int)grid);
  msaTrans3WgE8K<<<grid, LayE8::NTHR, LayE8::SMEM, stream>>>(q);
}

}  // namespace msatr90_3wg
