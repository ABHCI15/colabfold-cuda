// Separate translation unit for Hopper (sm_90a) Main MSA Attention kernels (Track A2/A3 v2, af2/src/msa_attn90.h).
//   1. msaQkvgE8K:       Full-rate 1979 TFLOP/s (.f16 accum) + 4-slot TMA weight pipeline + pvOvf.
//   2. outLn90E8K:       Full-rate 1979 TFLOP/s (.f16 accum) double-buffered E4M3 O*W + residual + LN + optional transpose.
//   3. msaColFlash90F16K: 2-Q-tile/WG (512 rows/CTA) FA3 ping-pong F16 ColAttn (.f16 Q*K & P*V with V*2^-5 + pvOvf).
//   4. msaColFlash90E8K:  2-Q-tile/WG (512 rows/CTA) FA3 ping-pong FP8 ColAttn (1979 TFLOP/s + 3-warp V transpose + pvOvf).
// Adapted from af3/src/{flash90_kern.cuh, gout90.cuh} & af2/src/outln90.cuh (Beer-Ware License Rev. 42).
#define LF_TLS thread_local
#define LF_MSA90_TU 1
#include "../../af3/src/tu_common.cuh"
#include "msa_attn90.h"
#include <algorithm>
#include <cstdio>

namespace msa90 {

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
M90_DEVI void cpAsync16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(dst)), "l"(src) : "memory");
}
M90_DEVI void cpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
M90_DEVI void cpAsyncWait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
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
M90_DEVI uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
M90_DEVI uint64_t desc32(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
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
M90_DEVI uint32_t packB(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
M90_DEVI float ex2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
M90_DEVI float2 e4x2f(uint32_t u16) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}
M90_DEVI float sigf(float x) { return 1.f / (1.f + __expf(-x)); }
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
// A lane owns two rows eight apart. Reduce each independently so a dead
// fragment cannot suppress or trigger a retry for its live partner.
template <int K>
M90_DEVI void checkMmaRows(uint32_t& ovfH, const uint32_t (&a)[K], long long row0, long long rows) {
  uint32_t peak0 = 0u, peak1 = 0u;
#pragma unroll
  for (int i = 0; i < K; i += 2) {
    peak0 = habsMax2(peak0, a[i]);
    peak1 = habsMax2(peak1, a[i + 1]);
  }
  if (row0 < rows) ovfH = habsMax2(ovfH, peak0);
  if (row0 + 8 < rows) ovfH = habsMax2(ovfH, peak1);
}

#ifndef LF_AF2_QKVG_E8_SWZ
#define LF_AF2_QKVG_E8_SWZ 1
#endif
// Both 128 B and 256 B pitches put all eight rows of a warp store on the same banks.
// XOR the 16 B sector with the row on both sides of the warp-local staging buffer.
M90_DEVI int qkvgCol(int row, int byteCol) {
  return LF_AF2_QKVG_E8_SWZ ? byteCol ^ ((row & 7) << 4) : byteCol;
}

M90_DEVI void lanes4x4w(int tig, uint32_t (&a)[4]) {
  const uint32_t t0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a[0] : a[1], 1);
  const uint32_t t1 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a[2] : a[3], 1);
  uint32_t b0 = (tig & 1) ? t0 : a[0], b1 = (tig & 1) ? a[1] : t0;
  uint32_t b2 = (tig & 1) ? t1 : a[2], b3 = (tig & 1) ? a[3] : t1;
  const uint32_t s0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? b0 : b2, 2);
  const uint32_t s1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? b1 : b3, 2);
  a[0] = (tig & 2) ? s0 : b0; a[1] = (tig & 2) ? s1 : b1;
  a[2] = (tig & 2) ? b2 : s0; a[3] = (tig & 2) ? b3 : s1;
}

// ---- Full-rate 1979 TFLOP/s WGMMA primitives ----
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

template <int OFFA, int OFFB, int SD>
M90_DEVI void mmaE8_256SS_h(uint32_t (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
        "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
        "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
        "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
        "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

// ColAttn F16: Q*K^T (m64n64k16.f16) & P*V (m64n32k16.f16 RS)
template <int SD>
M90_DEVI void mmaS_F16_SS_h(uint32_t (&d)[16], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1, 0, 0;\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
      : "l"(da), "l"(db));
  }
}

M90_DEVI void mmaO_F16_RS_h(uint32_t (&d)[8], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(db));
}

// ColAttn E8: Q*K^T (m64n64k32.f16.e4m3.e4m3) & P*V (m64n32k32.f16.e4m3.e4m3 RS)
M90_DEVI void mmaS_E8_SS_h(uint32_t (&d)[16], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1;\n"
    : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
      "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
    : "l"(da), "l"(db));
}

M90_DEVI void mmaO_E8_RS_h(uint32_t (&d)[8], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(db));
}

}  // namespace
#endif

// =================================================================================================
// Kernel 1: msaQkvgE8K<DO_LN, ROW_LAYOUT> (v2: 1979 TFLOP/s .f16 accum + 4-slot TMA weight pipeline)
// =================================================================================================
struct LayQkvgE8Fit {
  static constexpr int BM = 192, NCWG = 3, NTHR = (NCWG + 1) * 128, NSLOT = 4;
  static constexpr int X_O    = 0;                    // 49,152 (2 slabs of [192][128] e4m3)
  static constexpr int W_O    = 49152;                // 131,072 (4 * 32 KB)
  static constexpr int STG_O  = W_O + NSLOT * 32768;  // 24,576 (12 warps * 2,048 B)
  static constexpr int F_O    = STG_O + 12 * 2048;    // 3,072 (lnS, lnO, gb)
  static constexpr int BAR_O  = F_O + 3072;           // 128
  static constexpr int SMEM   = BAR_O + 128;          // 208,000 <= 232,448
};
static_assert(LayQkvgE8Fit::SMEM <= 232448, "msaQkvgE8K shared memory");

template <bool DO_LN, bool ROW_LAYOUT>
__global__ void __launch_bounds__(LayQkvgE8Fit::NTHR, 1) msaQkvgE8K(const __grid_constant__ QkvgE8Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayQkvgE8Fit;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX   = smem + L::X_O;
  uint8_t* sW   = smem + L::W_O;
  uint8_t* sStg = smem + L::STG_O;
  float* sLnS = reinterpret_cast<float*>(smem + L::F_O);
  float* sLnO = sLnS + 256;
  float* sGb  = sLnO + 256;
  uint64_t* bars   = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wFull  = bars;
  uint64_t* wEmpty = wFull + L::NSLOT;
  uint64_t* xFull  = wEmpty + L::NSLOT;
  uint64_t* xEmpty = xFull + 1;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;

  if (tid < 256) {
    if constexpr (DO_LN) { sLnS[tid] = p.lnS[tid]; sLnO[tid] = p.lnO[tid]; }
    sGb[tid] = p.gb ? (p.gb[tid] * p.gbScale) : 0.f;
  }
  if (tid == 0) {
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(xFull, 1); barInit(xEmpty, 4 * L::NCWG);
    barInitFence();
    if constexpr (!DO_LN) prefetchMap(&p.tm_x);
    prefetchMap(&p.tm_w);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<32>();
    if (warp == 0 && lane == 0) {
      uint32_t uW = 0;
      for (int it = 0; it < nIter; ++it) {
        if constexpr (!DO_LN) {
          if (it > 0) barWait(xEmpty, (it - 1) & 1);
          const int row0 = (first + it * stride) * L::BM;
          barExpect(xFull, L::BM * 256);
          tma3(su(sX),         &p.tm_x, xFull, 0,   row0);
          tma3(su(sX) + 24576, &p.tm_x, xFull, 128, row0);
        }
#pragma unroll 1
        for (int j = 0; j < 8; ++j, ++uW) {
          const int s = (int)(uW & 3u);
          const uint32_t ph = uW >> 2;
          if (ph > 0) barWait(wEmpty + s, (ph - 1) & 1);
          const uint32_t dst = su(sW) + (uint32_t)s * 32768u;
          barExpect(wFull + s, 32768);
          tma3(dst,         &p.tm_w, wFull + s, 0,   j * 128);
          tma3(dst + 16384, &p.tm_w, wFull + s, 128, j * 128);
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<160>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  uint8_t* wStg = sStg + (cw * 4 + wiw) * 2048;
  const uint64_t dx0 = desc128(su(sX) + (uint32_t)(cw * 8192));
  const uint32_t xlo = (uint32_t)dx0, xhi = (uint32_t)(dx0 >> 32);
  const uint32_t uW0 = su(sW);
  uint32_t uW = 0, ovfH = 0u;

  auto issueJ = [&](uint32_t (&dst)[32], uint32_t uIdx) __attribute__((always_inline)) {
    const int s = (int)(uIdx & 3u);
    barWait(wFull + s, (uIdx >> 2) & 1);
    const uint64_t dw = desc128(uW0 + (uint32_t)s * 32768u);
    const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
    wgFence();
    mmaE8_128SS_h<0,          0,          0>(dst, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<32,         32,         1>(dst, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<64,         64,         1>(dst, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<96,         96,         1>(dst, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<24576,      16384,      1>(dst, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<24576 + 32, 16384 + 32, 1>(dst, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<24576 + 64, 16384 + 64, 1>(dst, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<24576 + 96, 16384 + 96, 1>(dst, xlo, xhi, wlo, whi);
    wgCommit();
  };

  for (int it = 0; it < nIter; ++it) {
    const long long tileRow0 = ((long long)first + (long long)it * stride) * L::BM + 64 * cw;
    const long long wRow0 = tileRow0 + 16 * wiw;
    if constexpr (DO_LN) {
      const int c0 = lane * 8;
      float sc[8], of[8];
      *reinterpret_cast<float4*>(sc)     = *reinterpret_cast<const float4*>(sLnS + c0);
      *reinterpret_cast<float4*>(sc + 4) = *reinterpret_cast<const float4*>(sLnS + c0 + 4);
      *reinterpret_cast<float4*>(of)     = *reinterpret_cast<const float4*>(sLnO + c0);
      *reinterpret_cast<float4*>(of + 4) = *reinterpret_cast<const float4*>(sLnO + c0 + 4);
      const int slab = c0 >> 7, in128 = c0 & 127, c16 = in128 >> 4, in16 = in128 & 8;
#pragma unroll 1
      for (int r = 0; r < 16; ++r) {
        const int lr = wiw * 16 + r;
        const long long gr = tileRow0 + lr;
        float v[8];
        if (gr < p.rows) {
          const uint4 u = *reinterpret_cast<const uint4*>(p.msa + (size_t)gr * 256 + c0);
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
          for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(bp[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) v[e] = 0.f;
        }
        float sm = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sm += v[e];
        for (int o = 16; o; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        const float mean = sm * (1.f / 256.f);
        float q2 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q2 += d * d; }
        for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
        if (!isfinite(q2)) ovfH |= 0x7c00u;
        const float inv = rsqrtf(q2 * (1.f / 256.f) + 1e-5f);
        const uint32_t p0 = e8x2(((v[0] - mean) * inv * sc[0] + of[0]) * 16.f, ((v[1] - mean) * inv * sc[1] + of[1]) * 16.f) |
                           (e8x2(((v[2] - mean) * inv * sc[2] + of[2]) * 16.f, ((v[3] - mean) * inv * sc[3] + of[3]) * 16.f) << 16);
        const uint32_t p1 = e8x2(((v[4] - mean) * inv * sc[4] + of[4]) * 16.f, ((v[5] - mean) * inv * sc[5] + of[5]) * 16.f) |
                           (e8x2(((v[6] - mean) * inv * sc[6] + of[6]) * 16.f, ((v[7] - mean) * inv * sc[7] + of[7]) * 16.f) << 16);
        const int sw = (c16 ^ (lr & 7)) << 4;
        *reinterpret_cast<uint2*>(sX + slab * 24576 + cw * 8192 + lr * 128 + sw + in16) = make_uint2(p0, p1);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    } else {
      barWait(xFull, it & 1);
    }

    // Sequential WGMMA + warp-staged epilogue per 128-col weight slab (single acc0[32], 0 stack frame):
    auto storeJ = [&](const uint32_t (&a)[32], int j) __attribute__((always_inline)) {
      const int kind = j >> 1, halfJ = j & 1;
      const float sc = (kind == 0) ? p.sQ : (kind == 1) ? p.sK : (kind == 2) ? p.sV : p.sG;
      if constexpr (ROW_LAYOUT) {
        if (kind == 2) {
          const uint32_t scH = packH(sc, sc);
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            uint32_t peak = 0u;
#if LF_AF2_QKVG_E8_SWZ
            // Four adjacent 8x8 V fragments. Each octet supplies the eight row addresses
            // of one matrix, while each quad still supplies a row of four half2 values.
#pragma unroll
            for (int nb = 0; nb < 16; nb += 4) {
              const int r = lane & 7;
              const int col = (nb + (lane >> 3)) * 16;
              const uint32_t dst = su(wStg + r * 256 + qkvgCol(r, col));
              const int k = 2 * nb + hh;
              uint32_t v[4];
#pragma unroll
              for (int d = 0; d < 4; ++d) {
                v[d] = hmul2(a[k + 2 * d], scH);
                peak = habsMax2(peak, v[d]);
              }
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                           :: "r"(dst), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
            }
#else
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const int col = 8 * nb + 2 * tig;
              const uint32_t v = hmul2(a[2 * nb + hh], scH);
              peak = habsMax2(peak, v);
              *reinterpret_cast<uint32_t*>(wStg + g * 256 + col * 2) = v;
            }
#endif
            if (wRow0 + g + 8 * hh < p.rows) ovfH = habsMax2(ovfH, peak);
            __syncwarp();
            const int sr = lane >> 4, sc16 = (lane & 15) * 16;
#pragma unroll
            for (int r2 = 0; r2 < 8; r2 += 2) {
              const long long gr = wRow0 + 8 * hh + r2 + sr;
              if (gr < p.rows)
                *reinterpret_cast<uint4*>(p.out + (size_t)gr * 2048 + 1024 + halfJ * 256 + sc16) =
                    *reinterpret_cast<const uint4*>(wStg + (r2 + sr) * 256 + qkvgCol(r2 + sr, sc16));
            }
            __syncwarp();
          }
        } else {
          checkMmaRows(ovfH, a, wRow0 + g, p.rows);
          const size_t baseOff = (kind == 0 ? 0u : kind == 1 ? 512u : 1536u) + (size_t)halfJ * 128u;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const int col = 8 * nb + 2 * tig;
            float b0 = 0.f, b1 = 0.f;
            if (kind == 3) { const float2 bv = *reinterpret_cast<const float2*>(sGb + halfJ * 128 + col); b0 = bv.x; b1 = bv.y; }
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&a[2 * nb]));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&a[2 * nb + 1]));
            *reinterpret_cast<uint16_t*>(wStg + g * 128 + qkvgCol(g, col))       = (uint16_t)e8x2(fmaf(f0.x, sc, b0), fmaf(f0.y, sc, b1));
            *reinterpret_cast<uint16_t*>(wStg + (g + 8) * 128 + qkvgCol(g, col)) = (uint16_t)e8x2(fmaf(f1.x, sc, b0), fmaf(f1.y, sc, b1));
          }
          __syncwarp();
          const int sr = lane >> 3, sc16 = (lane & 7) * 16;
#pragma unroll
          for (int r4 = 0; r4 < 16; r4 += 4) {
            const long long gr = wRow0 + r4 + sr;
            if (gr < p.rows)
              *reinterpret_cast<uint4*>(p.out + (size_t)gr * 2048 + baseOff + sc16) =
                  *reinterpret_cast<const uint4*>(wStg + (r4 + sr) * 128 + qkvgCol(r4 + sr, sc16));
          }
          __syncwarp();
        }
      } else {
        checkMmaRows(ovfH, a, wRow0 + g, p.rows);
        const size_t baseOff = (size_t)j * 128u;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int col = 8 * nb + 2 * tig;
          float b0 = 0.f, b1 = 0.f;
          if (kind == 3) { const float2 bv = *reinterpret_cast<const float2*>(sGb + halfJ * 128 + col); b0 = bv.x; b1 = bv.y; }
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&a[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&a[2 * nb + 1]));
          *reinterpret_cast<uint16_t*>(wStg + g * 128 + qkvgCol(g, col))       = (uint16_t)e8x2(fmaf(f0.x, sc, b0), fmaf(f0.y, sc, b1));
          *reinterpret_cast<uint16_t*>(wStg + (g + 8) * 128 + qkvgCol(g, col)) = (uint16_t)e8x2(fmaf(f1.x, sc, b0), fmaf(f1.y, sc, b1));
        }
        __syncwarp();
        const int sr = lane >> 3, sc16 = (lane & 7) * 16;
#pragma unroll
        for (int r4 = 0; r4 < 16; r4 += 4) {
          const long long gr = wRow0 + r4 + sr;
          if (gr < p.rows)
            *reinterpret_cast<uint4*>(p.out + (size_t)gr * 1024 + baseOff + sc16) =
                *reinterpret_cast<const uint4*>(wStg + (r4 + sr) * 128 + qkvgCol(r4 + sr, sc16));
        }
        __syncwarp();
      }
    };

#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
      uint32_t acc0[32];
      issueJ(acc0, uW + (uint32_t)j);
      wgWait0();
      fenceR(acc0);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + ((uW + (uint32_t)j) & 3u));
      storeJ(acc0, j);
    }
    uW += 8u;
    if constexpr (!DO_LN) {
      __syncwarp();
      if (lane == 0) barArrive(xEmpty);
    } else {
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    }
  }
  if (hOvfBad(ovfH) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 2: outLn90E8K<TRANS_MODE> (v2: Full-rate 1979 TFLOP/s .f16 accum + double-buffered O!)
// =================================================================================================
struct LayOutLnE8 {
  static constexpr int C = 256, BM = 192, NCWG = 3, NTHR = (NCWG + 1) * 128, NSLOT = 2;
  static constexpr int W_BYTES = C * C;             // 65,536 B resident E4M3 W
  static constexpr int O_BYTES = BM * C;            // 49,152 B per E4M3 O stage (2 x 24,576 B)
  static constexpr int LDV = C + 8;                 // 264 bf16/row
  static constexpr int V_WG = 32 * LDV * 2;         // 16,896 B/WG
  static constexpr int B_BYTES = C * 4;             // 1,024 B
  static constexpr int SMEM = W_BYTES + NSLOT * O_BYTES + NCWG * V_WG + B_BYTES + 128;
};
static_assert(LayOutLnE8::SMEM <= 232448, "outLn90E8K shared memory");

template <int TRANS_MODE>
__global__ void __launch_bounds__(LayOutLnE8::NTHR, 1) outLn90E8K(const __grid_constant__ OutLnE8Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayOutLnE8;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sO = sW + L::W_BYTES;
  __nv_bfloat16* sV = reinterpret_cast<__nv_bfloat16*>(sO + L::NSLOT * L::O_BYTES);
  float* sB = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sV) + L::NCWG * L::V_WG);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + L::C);
  uint64_t *wRes = bars, *oFull = bars + 1, *oEmpty = bars + 3;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  // Whole rounds of 192-row tiles, then what is left dealt out as 64-row units, one product group each (as msatr90_3wg_tu.cu).
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nFull = first < p.full ? (p.full - first + stride - 1) / stride : 0, nIter = nFull + (first < p.units - 3 * p.full ? 1 : 0);
  auto unitOf = [&](int t, int w) __attribute__((always_inline)) {
    return t < nFull ? (first + t * stride) * 3 + w : 3 * p.full + first + w * stride;
  };

  if (tid < L::C) sB[tid] = p.bias[tid];
  if (tid == 0) {
    barInit(wRes, 1);
    for (int s = 0; s < L::NSLOT; ++s) { barInit(oFull + s, 1); barInit(oEmpty + s, L::NCWG); }
    barInitFence();
    prefetchMap(&p.tm_o); prefetchMap(&p.tm_w);
    barExpect(wRes, L::W_BYTES);
    tma3(su(sW),         &p.tm_w, wRes, 0,   0);
    tma3(su(sW) + 32768, &p.tm_w, wRes, 128, 0);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<32>();
    if (warp == 0 && lane == 0) {
      const uint32_t sOu = su(sO);
      for (int t = 0; t < nIter; ++t) {
        const int s = t & 1;
        if (t >= 2) barWait(oEmpty + s, ((t >> 1) - 1) & 1);
        const uint32_t dst = sOu + (uint32_t)s * L::O_BYTES;
        barExpect(oFull + s, L::O_BYTES);
#pragma unroll
        for (int w = 0; w < 3; ++w) {
          const int row0 = min(unitOf(t, w), p.units) * 64;
          tma3(dst + w * 8192u,         &p.tm_o, oFull + s, 0,   row0);
          tma3(dst + 24576 + w * 8192u, &p.tm_o, oFull + s, 128, row0);
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<160>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sOu = su(sO) + (uint32_t)(cw * 8192);
  const uint64_t dwb = desc128(su(sW));
  const uint32_t wlo = (uint32_t)dwb, whi = (uint32_t)(dwb >> 32);
  __nv_bfloat16* Vw = sV + (cw * 4 + wiw) * 8 * L::LDV;
  const int c0 = lane * 8;
  uint32_t ovfH = 0u;

  barWait(wRes, 0);
  for (int t = 0; t < nIter; ++t) {
    const int s = t & 1;
    if (t >= nFull && unitOf(t, cw) >= p.units) break;    // (the last round, and no rows for this group: nothing waits for it)
    const long long rowBase = 64ll * unitOf(t, cw) + 16 * wiw;
    barWait(oFull + s, (t >> 1) & 1);
    const uint64_t doa = desc128(sOu + (uint32_t)s * L::O_BYTES);
    const uint32_t olo = (uint32_t)doa, ohi = (uint32_t)(doa >> 32);
    uint32_t outH[64];
    wgFence();
    mmaE8_256SS_h<0,          0,          0>(outH, olo, ohi, wlo, whi);
    mmaE8_256SS_h<32,         32,         1>(outH, olo, ohi, wlo, whi);
    mmaE8_256SS_h<64,         64,         1>(outH, olo, ohi, wlo, whi);
    mmaE8_256SS_h<96,         96,         1>(outH, olo, ohi, wlo, whi);
    mmaE8_256SS_h<24576,      32768,      1>(outH, olo, ohi, wlo, whi);
    mmaE8_256SS_h<24576 + 32, 32768 + 32, 1>(outH, olo, ohi, wlo, whi);
    mmaE8_256SS_h<24576 + 64, 32768 + 64, 1>(outH, olo, ohi, wlo, whi);
    mmaE8_256SS_h<24576 + 96, 32768 + 96, 1>(outH, olo, ohi, wlo, whi);
    wgCommit();

    auto msaRowOf = [&](long long r) __attribute__((always_inline)) -> size_t {
      if constexpr (TRANS_MODE == 2) {
        const int r32 = (int)r;
        const int col = r32 / p.N;
        const int rn  = r32 - col * p.N;
        return (size_t)rn * (size_t)p.L + (size_t)col;
      } else {
        return (size_t)r;
      }
    };

#pragma unroll
    for (int r8 = 0; r8 < 8; ++r8) {
      const long long row = rowBase + r8;
      if (row < p.rows) cpAsync16(Vw + r8 * L::LDV + c0, p.msa + msaRowOf(row) * L::C + c0);
      else *reinterpret_cast<uint4*>(Vw + r8 * L::LDV + c0) = make_uint4(0, 0, 0, 0);
    }
    cpAsyncCommit();
    wgWait0();
    fenceR(outH);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (wiw == 0 && lane == 0) barArrive(oEmpty + s);

    checkMmaRows(ovfH, outH, rowBase + g, p.rows);

    float sc[8], of[8];
    *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(p.lnS + c0));
    *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(p.lnS + c0 + 4));
    *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(p.lnO + c0));
    *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(p.lnO + c0 + 4));

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      cpAsyncWait0();
      __syncwarp();
#pragma unroll
      for (int c8 = 0; c8 < 32; ++c8) {
        const int col = c8 * 8 + q * 2;
        const float2 bv = *reinterpret_cast<const float2*>(sB + col);
        const float2 ov = __half22float2(*reinterpret_cast<const half2*>(&outH[c8 * 2 + h]));
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(Vw + g * L::LDV + col);
        const float2 old = __bfloat1622float2(*dst);
        *dst = __floats2bfloat162_rn(old.x + fmaf(ov.x, p.outScale, bv.x),
                                     old.y + fmaf(ov.y, p.outScale, bv.y));
      }
      __syncwarp();
      uint4 mv[8];
#pragma unroll
      for (int r8 = 0; r8 < 8; ++r8)
        mv[r8] = *reinterpret_cast<const uint4*>(Vw + r8 * L::LDV + c0);
      if (h == 0) {
        __syncwarp();
#pragma unroll
        for (int r8 = 0; r8 < 8; ++r8) {
          const long long row = rowBase + 8 + r8;
          if (row < p.rows) cpAsync16(Vw + r8 * L::LDV + c0, p.msa + msaRowOf(row) * L::C + c0);
          else *reinterpret_cast<uint4*>(Vw + r8 * L::LDV + c0) = make_uint4(0, 0, 0, 0);
        }
        cpAsyncCommit();
      }
#pragma unroll
      for (int r8 = 0; r8 < 8; ++r8) {
        const long long row = rowBase + h * 8 + r8;
        if (row >= p.rows) continue;
        const size_t mRow = msaRowOf(row);
        *reinterpret_cast<uint4*>(p.msa + mRow * L::C + c0) = mv[r8];
        float rf[8];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&mv[r8]);
        float smv = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(bp[e]);
          rf[2 * e] = f.x; rf[2 * e + 1] = f.y;
          smv += f.x + f.y;
        }
        for (int o = 16; o; o >>= 1) smv += __shfl_xor_sync(0xffffffffu, smv, o);
        const float mean = smv * (1.f / L::C);
        float q2 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = rf[e] - mean; q2 += d * d; }
        for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
        if (!isfinite(q2)) ovfH |= 0x7c00u;
        const float inv = rsqrtf(q2 * (1.f / L::C) + 1e-5f);
        const uint32_t p0 = e8x2(((rf[0] - mean) * inv * sc[0] + of[0]) * 16.f, ((rf[1] - mean) * inv * sc[1] + of[1]) * 16.f) |
                           (e8x2(((rf[2] - mean) * inv * sc[2] + of[2]) * 16.f, ((rf[3] - mean) * inv * sc[3] + of[3]) * 16.f) << 16);
        const uint32_t p1 = e8x2(((rf[4] - mean) * inv * sc[4] + of[4]) * 16.f, ((rf[5] - mean) * inv * sc[5] + of[5]) * 16.f) |
                           (e8x2(((rf[6] - mean) * inv * sc[6] + of[6]) * 16.f, ((rf[7] - mean) * inv * sc[7] + of[7]) * 16.f) << 16);
        size_t dstRow = mRow;
        if constexpr (TRANS_MODE == 1) {
          const int r32 = (int)row;
          const int sr = r32 / p.L;
          const int lr = r32 - sr * p.L;
          dstRow = (size_t)lr * (size_t)p.N + (size_t)sr;
        }
        *reinterpret_cast<uint2*>(p.xn + dstRow * L::C + c0) = make_uint2(p0, p1);
      }
    }
  }
  if (hOvfBad(ovfH) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 3: msaColFlash90F16K (v2: 2 Q-tiles/WG = 512 Q-rows/CTA, FA3 Ping-Pong, .f16 Q*K & P*V!)
//   Q1*K^T overlaps Softmax(Q0); P0*V overlaps Softmax(Q1)! CTAPOOL-safe regsDec<32>/regsInc<112>.
// =================================================================================================
struct LayColF16 {
  static constexpr int NCWG = 4, NTHR = (NCWG + 1) * 128, NST = 4;
  static constexpr int QT_B = 64 * 32 * 2;               // 4,096 B
  static constexpr int Q_O  = 0;                         // 32,768 (8 Q tiles: 2 per WG = 512 rows!)
  static constexpr int K_O  = Q_O + 2 * NCWG * QT_B;     // 16,384 (4 K stages)
  static constexpr int V_O  = K_O + NST * QT_B;          // 16,384 (4 V stages)
  static constexpr int BAR_O = V_O + NST * QT_B;         // 128
  static constexpr int SMEM  = BAR_O + 128;              // 65,664 <= 232,448
};
static_assert(LayColF16::SMEM <= 232448, "msaColFlash90F16K shared memory");

__global__ void __launch_bounds__(LayColF16::NTHR, 1) msaColFlash90F16K(const __grid_constant__ ColFlashParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColF16;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sQ = smem + L::Q_O;
  uint8_t* sK = smem + L::K_O;
  uint8_t* sV = smem + L::V_O;
  uint64_t* bars    = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* qFull   = bars;
  uint64_t* qEmpty  = qFull + 1;
  uint64_t* kvFull  = qEmpty + 1;
  uint64_t* kvEmpty = kvFull + L::NST;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nItems = first < p.items ? (p.items - first + stride - 1) / stride : 0;

  if (tid == 0) {
    barInit(qFull, 1); barInit(qEmpty, L::NCWG);
    for (int s = 0; s < L::NST; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, L::NCWG); }
    barInitFence();
    prefetchMap(&p.mq);
  }
  __syncthreads();

  auto decode = [&](int item, int& col, int& h, int& qBase) {
    const int qg = item % p.qGroups;
    const int rem = item / p.qGroups;
    h = rem & 7;
    col = rem >> 3;
    qBase = qg * 512;
  };

  if (wg == L::NCWG) {
    regsDec<32>();
    if ((warp & 3) == 0 && lane == 0) {
      uint32_t u = 0;
      for (int it = 0; it < nItems; ++it) {
        int col, h, qBase;
        decode(first + it * stride, col, h, qBase);
        if (it > 0) barWait(qEmpty, (it - 1) & 1);
        barExpect(qFull, 2 * L::NCWG * L::QT_B);
#pragma unroll
        for (int c = 0; c < 2 * L::NCWG; ++c)
          tma3(su(sQ) + (uint32_t)c * L::QT_B, &p.mq, qFull, h * 32, qBase + c * 64, col);
#pragma unroll 1
        for (int kt = 0; kt < p.kTiles; ++kt, ++u) {
          const int s = (int)(u & 3u);
          const uint32_t ph = u >> 2;
          if (ph > 0) barWait(kvEmpty + s, (ph - 1) & 1);
          barExpect(kvFull + s, 2 * L::QT_B);
          tma3(su(sK) + (uint32_t)s * L::QT_B, &p.mk, kvFull + s, 256 + h * 32, kt * 64, col);
          tma3(su(sV) + (uint32_t)s * L::QT_B, &p.mv, kvFull + s, 512 + h * 32, kt * 64, col);
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<112>();
  const int cw = wg, wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  const uint64_t dq0 = desc64(su(sQ) + (uint32_t)(2 * cw) * L::QT_B);
  const uint64_t dq1 = desc64(su(sQ) + (uint32_t)(2 * cw + 1) * L::QT_B);
  uint32_t u = 0, ovfH = 0u;

  auto doSoftmax = [&](const uint32_t (&sc)[16], int qr, int kBase, bool hasTail, bool firstKt,
                       float& m0, float& m1, float& l0, float& l1,
                       uint32_t (&o)[8], uint32_t (&pf)[4][4]) __attribute__((always_inline)) {
    checkMmaRows(ovfH, sc, qr, p.N);
    float s0[16], s1[16];
    float r0 = -1e30f, r1 = -1e30f;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&sc[2 * nb]));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&sc[2 * nb + 1]));
      const int c0 = kBase + 8 * nb + 2 * tig;
      float a0 = f0.x * p.scoreScale, a1 = f0.y * p.scoreScale;
      float b0 = f1.x * p.scoreScale, b1 = f1.y * p.scoreScale;
      if (hasTail) {
        if (c0 >= p.N)     { a0 = -1e30f; b0 = -1e30f; }
        if (c0 + 1 >= p.N) { a1 = -1e30f; b1 = -1e30f; }
      }
      s0[2 * nb] = a0; s0[2 * nb + 1] = a1;
      s1[2 * nb] = b0; s1[2 * nb + 1] = b1;
      r0 = fmaxf(r0, fmaxf(a0, a1));
      r1 = fmaxf(r1, fmaxf(b0, b1));
    }
    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1)); r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1)); r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));
    const float nm0 = fmaxf(m0, r0), nm1 = fmaxf(m1, r1);
    const float c0s = firstKt ? 0.f : ex2f(m0 - nm0);
    const float c1s = firstKt ? 0.f : ex2f(m1 - nm1);
    m0 = nm0; m1 = nm1;
    l0 *= c0s; l1 *= c1s;
    const uint32_t c0h = packH(c0s, c0s), c1h = packH(c1s, c1s);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o[2 * i]     = hmul2(o[2 * i],     c0h);
      o[2 * i + 1] = hmul2(o[2 * i + 1], c1h);
    }
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      const int n0 = 4 * k4;
      const float e00 = ex2f(s0[n0]     - m0), e01 = ex2f(s0[n0 + 1] - m0);
      const float e10 = ex2f(s1[n0]     - m1), e11 = ex2f(s1[n0 + 1] - m1);
      const float e20 = ex2f(s0[n0 + 2] - m0), e21 = ex2f(s0[n0 + 3] - m0);
      const float e30 = ex2f(s1[n0 + 2] - m1), e31 = ex2f(s1[n0 + 3] - m1);
      l0 += (e00 + e01) + (e20 + e21);
      l1 += (e10 + e11) + (e30 + e31);
      pf[k4][0] = packH(e00, e01); pf[k4][1] = packH(e10, e11);
      pf[k4][2] = packH(e20, e21); pf[k4][3] = packH(e30, e31);
    }
  };

  for (int it = 0; it < nItems; ++it) {
    int col, h, qBase;
    decode(first + it * stride, col, h, qBase);
    barWait(qFull, it & 1);

    float m0a = -1e30f, m1a = -1e30f, l0a = 0.f, l1a = 0.f;
    float m0b = -1e30f, m1b = -1e30f, l0b = 0.f, l1b = 0.f;
    uint32_t o0[8] = {}, o1[8] = {};
    fenceR(o0); fenceR(o1);

#pragma unroll 1
    for (int kt = 0; kt < p.kTiles; ++kt, ++u) {
      const int s = (int)(u & 3u);
      barWait(kvFull + s, (u >> 2) & 1);
      const uint32_t kAddr = su(sK) + (uint32_t)s * L::QT_B;
      const uint32_t vAddr = su(sV) + (uint32_t)s * L::QT_B;
      const uint64_t dk0 = desc64(kAddr);
      uint32_t sc0[16], sc1[16];

      // Issue Q0*K^T, then Q1*K^T immediately; wait ONLY for Q0 while Q1 runs on TCs!
      wgFence();
      mmaS_F16_SS_h<0>(sc0, dq0,     dk0);
      mmaS_F16_SS_h<1>(sc0, dq0 + 2, dk0 + 2);
      wgCommit();
      wgFence();
      mmaS_F16_SS_h<0>(sc1, dq1,     dk0);
      mmaS_F16_SS_h<1>(sc1, dq1 + 2, dk0 + 2);
      wgCommit();
      wgWait1();
      fenceR(sc0);

      const int kBase = kt * 64;
      const bool hasTail = (kBase + 64 > p.N);
      uint32_t pf0[4][4], pf1[4][4];
      doSoftmax(sc0, qBase + 128 * cw + wiw * 16 + g, kBase, hasTail, kt == 0, m0a, m1a, l0a, l1a, o0, pf0);

      // Retire Q1*K^T, then launch P0*V overlapped with Softmax(Q1)!
      wgWait0();
      fenceR(sc1);
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) fenceR(pf0[k4]);
      fenceR(o0);
      wgFence();
      mmaO_F16_RS_h(o0, pf0[0], desc64(vAddr));
      mmaO_F16_RS_h(o0, pf0[1], desc64(vAddr + 1024));
      mmaO_F16_RS_h(o0, pf0[2], desc64(vAddr + 2048));
      mmaO_F16_RS_h(o0, pf0[3], desc64(vAddr + 3072));
      wgCommit();

      doSoftmax(sc1, qBase + 128 * cw + 64 + wiw * 16 + g, kBase, hasTail, kt == 0, m0b, m1b, l0b, l1b, o1, pf1);

#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) fenceR(pf1[k4]);
      fenceR(o1);
      wgFence();
      mmaO_F16_RS_h(o1, pf1[0], desc64(vAddr));
      mmaO_F16_RS_h(o1, pf1[1], desc64(vAddr + 1024));
      mmaO_F16_RS_h(o1, pf1[2], desc64(vAddr + 2048));
      mmaO_F16_RS_h(o1, pf1[3], desc64(vAddr + 3072));
      wgCommit();
      wgWait0();
      fenceR(o0); fenceR(o1);
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) { fenceR(pf0[k4]); fenceR(pf1[k4]); }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if (wiw == 0 && lane == 0) barArrive(kvEmpty + s);
    }
    if (wiw == 0 && lane == 0) barArrive(qEmpty);

    const half* qkvgH = reinterpret_cast<const half*>(p.qkvg);
    __nv_bfloat16* outB = reinterpret_cast<__nv_bfloat16*>(p.out);
    auto writeTile = [&](int qOff, float l0, float l1, const uint32_t (&o)[8]) __attribute__((always_inline)) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const float inv0 = p.outScale / l0, inv1 = p.outScale / l1;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int rn = qBase + qOff + wiw * 16 + side * 8 + g;
        const bool on = rn < p.N;
        if (on) {
#pragma unroll
          for (int et = 0; et < 4; ++et) ovfH = habsMax2(ovfH, o[2 * et + side]);
        }
        uint32_t gw[4] = {0u, 0u, 0u, 0u};
        if (on) {
          const uint4 gv = *reinterpret_cast<const uint4*>(qkvgH + ((size_t)col * p.N + rn) * 1024 + 768 + h * 32 + tig * 8);
          gw[0] = gv.x; gw[1] = gv.y; gw[2] = gv.z; gw[3] = gv.w;
        }
        lanes4x4w(tig, gw);
        const float inv = side ? inv1 : inv0;
        uint32_t r[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&gw[et]));
          const float2 o2 = __half22float2(*reinterpret_cast<const __half2*>(&o[2 * et + side]));
          r[et] = packB(o2.x * inv * sigf(g2.x), o2.y * inv * sigf(g2.y));
        }
        lanes4x4w(tig, r);
        if (on)
          *reinterpret_cast<uint4*>(outB + ((size_t)col * p.N + rn) * 256 + h * 32 + tig * 8) = make_uint4(r[0], r[1], r[2], r[3]);
      }
    };
    writeTile((2 * cw) * 64,     l0a, l1a, o0);
    writeTile((2 * cw + 1) * 64, l0b, l1b, o1);
  }
  if (hOvfBad(ovfH) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 4: msaColFlash90E8K (v2: 2 Q-tiles/WG = 512 Q-rows/CTA, FA3 Ping-Pong, 1979 TFLOP/s FP8,
//           3-warp parallel V_raw -> perm16 VT transpose! CTAPOOL-safe regsDec<32>/regsInc<112>.)
// =================================================================================================
struct LayColE8 {
  static constexpr int NCWG = 4, NTHR = (NCWG + 1) * 128, NST = 4;
  static constexpr int QT_B = 64 * 32;                   // 2,048 B
  static constexpr int Q_O  = 0;                         // 16,384 (8 Q tiles = 512 rows!)
  static constexpr int K_O  = Q_O + 2 * NCWG * QT_B;     // 8,192  (4 K stages)
  static constexpr int VR_O = K_O + NST * QT_B;          // 8,192  (4 V_raw stages)
  static constexpr int VT_O = VR_O + NST * QT_B;         // 8,192  (4 VT stages, 64B swizzle + perm16)
  static constexpr int BAR_O = VT_O + NST * QT_B;        // 256
  static constexpr int SMEM  = BAR_O + 256;              // 41,216 <= 232,448
};
static_assert(LayColE8::SMEM <= 232448, "msaColFlash90E8K shared memory");

__global__ void __launch_bounds__(LayColE8::NTHR, 1) msaColFlash90E8K(const __grid_constant__ ColFlashParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColE8;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sQ  = smem + L::Q_O;
  uint8_t* sK  = smem + L::K_O;
  uint8_t* sVr = smem + L::VR_O;
  uint8_t* sVt = smem + L::VT_O;
  uint64_t* bars     = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* qFull    = bars;
  uint64_t* qEmpty   = qFull + 1;
  uint64_t* vRawFull = qEmpty + 1;
  uint64_t* kvFull   = vRawFull + L::NST;
  uint64_t* kvEmpty  = kvFull + L::NST;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nItems = first < p.items ? (p.items - first + stride - 1) / stride : 0;

  if (tid == 0) {
    barInit(qFull, 1); barInit(qEmpty, L::NCWG);
    for (int s = 0; s < L::NST; ++s) {
      barInit(vRawFull + s, 1);
      barInit(kvFull + s, 1);
      barInit(kvEmpty + s, L::NCWG);
    }
    barInitFence();
    prefetchMap(&p.mq);
    prefetchMap(&p.mv);
  }
  __syncthreads();

  auto decode = [&](int item, int& col, int& h, int& qBase) {
    const int qg = item % p.qGroups;
    const int rem = item / p.qGroups;
    h = rem & 7;
    col = rem >> 3;
    qBase = qg * 512;
  };

  if (wg == L::NCWG) {
    regsDec<32>();
    const int pw = warp & 3;
    if (pw == 0 && lane == 0) {
      uint32_t u = 0;
      for (int it = 0; it < nItems; ++it) {
        int col, h, qBase;
        decode(first + it * stride, col, h, qBase);
        if (it > 0) barWait(qEmpty, (it - 1) & 1);
        barExpect(qFull, 2 * L::NCWG * L::QT_B);
#pragma unroll
        for (int c = 0; c < 2 * L::NCWG; ++c)
          tma3(su(sQ) + (uint32_t)c * L::QT_B, &p.mq, qFull, h * 32, qBase + c * 64, col);
#pragma unroll 1
        for (int kt = 0; kt < p.kTiles; ++kt, ++u) {
          const int s = (int)(u & 3u);
          const uint32_t ph = u >> 2;
          if (ph > 0) barWait(kvEmpty + s, (ph - 1) & 1);
          barExpect(vRawFull + s, 2 * L::QT_B);
          tma3(su(sK)  + (uint32_t)s * L::QT_B, &p.mk, vRawFull + s, 256 + h * 32, kt * 64, col);
          tma3(su(sVr) + (uint32_t)s * L::QT_B, &p.mv, vRawFull + s, 512 + h * 32, kt * 64, col);
        }
      }
    } else if (pw >= 1) {
      // 3-warp parallel V_raw[64][32] -> VT[32][64] (64B swizzled + perm16 K-order)!
      // pw=1 handles k16=0,1; pw=2 handles k16=2; pw=3 handles k16=3.
      const int g2 = lane >> 3, c4 = lane & 7;
      const uint32_t total = (uint32_t)nItems * (uint32_t)p.kTiles;
      auto doChunk = [&](const uint8_t* src, uint8_t* dst, int k16) __attribute__((always_inline)) {
        const int k0 = k16 * 16;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(src + (k0 + 2 * g2 + 0) * 32 + c4 * 4);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(src + (k0 + 2 * g2 + 1) * 32 + c4 * 4);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(src + (k0 + 2 * g2 + 8) * 32 + c4 * 4);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(src + (k0 + 2 * g2 + 9) * 32 + c4 * 4);
        const uint32_t t0 = __byte_perm(a0, a1, 0x5140u), t1 = __byte_perm(a2, a3, 0x5140u);
        const uint32_t t2 = __byte_perm(a0, a1, 0x7362u), t3 = __byte_perm(a2, a3, 0x7362u);
        const uint32_t o0 = __byte_perm(t0, t1, 0x5410u), o1 = __byte_perm(t0, t1, 0x7632u);
        const uint32_t o2 = __byte_perm(t2, t3, 0x5410u), o3 = __byte_perm(t2, t3, 0x7632u);
        const uint32_t d0 = (uint32_t)(c4 * 4), in16 = (uint32_t)(g2 * 4), c16 = (uint32_t)k16;
        *reinterpret_cast<uint32_t*>(dst + (d0 + 0) * 64 + ((c16 ^ (((d0 + 0) >> 1) & 3u)) << 4) + in16) = o0;
        *reinterpret_cast<uint32_t*>(dst + (d0 + 1) * 64 + ((c16 ^ (((d0 + 1) >> 1) & 3u)) << 4) + in16) = o1;
        *reinterpret_cast<uint32_t*>(dst + (d0 + 2) * 64 + ((c16 ^ (((d0 + 2) >> 1) & 3u)) << 4) + in16) = o2;
        *reinterpret_cast<uint32_t*>(dst + (d0 + 3) * 64 + ((c16 ^ (((d0 + 3) >> 1) & 3u)) << 4) + in16) = o3;
      };
      for (uint32_t u = 0; u < total; ++u) {
        const int s = (int)(u & 3u);
        barWait(vRawFull + s, (u >> 2) & 1);
        const uint8_t* src = sVr + s * L::QT_B;
        uint8_t* dst = sVt + s * L::QT_B;
        if (pw == 1) { doChunk(src, dst, 0); doChunk(src, dst, 1); }
        else if (pw == 2) { doChunk(src, dst, 2); }
        else { doChunk(src, dst, 3); }
        asm volatile("fence.proxy.async.shared::cta;\n barrier.cta.sync 5, 96;\n" ::: "memory");
        if (pw == 1 && lane == 0) barArrive(kvFull + s);
      }
    }
    __syncwarp();
    return;
  }

  regsInc<112>();
  const int cw = wg, wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  const uint64_t dq0 = desc32(su(sQ) + (uint32_t)(2 * cw) * L::QT_B);
  const uint64_t dq1 = desc32(su(sQ) + (uint32_t)(2 * cw + 1) * L::QT_B);
  uint32_t u = 0, ovfH = 0u;

  auto doSoftmaxE8 = [&](const uint32_t (&sc)[16], int qr, int kBase, bool hasTail, bool firstKt,
                         float& m0, float& m1, float& l0, float& l1,
                         uint32_t (&o)[8], uint32_t (&pf)[2][4]) __attribute__((always_inline)) {
    checkMmaRows(ovfH, sc, qr, p.N);
    float s0[16], s1[16];
    float r0 = -1e30f, r1 = -1e30f;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&sc[2 * nb]));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&sc[2 * nb + 1]));
      const int c0 = kBase + 8 * nb + 2 * tig;
      float a0 = f0.x * p.scoreScale, a1 = f0.y * p.scoreScale;
      float b0 = f1.x * p.scoreScale, b1 = f1.y * p.scoreScale;
      if (hasTail) {
        if (c0 >= p.N)     { a0 = -1e30f; b0 = -1e30f; }
        if (c0 + 1 >= p.N) { a1 = -1e30f; b1 = -1e30f; }
      }
      s0[2 * nb] = a0; s0[2 * nb + 1] = a1;
      s1[2 * nb] = b0; s1[2 * nb + 1] = b1;
      r0 = fmaxf(r0, fmaxf(a0, a1));
      r1 = fmaxf(r1, fmaxf(b0, b1));
    }
    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1)); r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1)); r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));
    const float nm0 = fmaxf(m0, r0), nm1 = fmaxf(m1, r1);
    const float c0s = firstKt ? 0.f : ex2f(m0 - nm0);
    const float c1s = firstKt ? 0.f : ex2f(m1 - nm1);
    m0 = nm0; m1 = nm1;
    l0 *= c0s; l1 *= c1s;
    const uint32_t c0h = packH(c0s, c0s), c1h = packH(c1s, c1s);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o[2 * i]     = hmul2(o[2 * i],     c0h);
      o[2 * i + 1] = hmul2(o[2 * i + 1], c1h);
    }
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int n0 = (4 * sl + 2 * hh) * 2;
        const float e00 = ex2f(s0[n0]     - m0), e01 = ex2f(s0[n0 + 1] - m0);
        const float e10 = ex2f(s0[n0 + 2] - m0), e11 = ex2f(s0[n0 + 3] - m0);
        const float e20 = ex2f(s1[n0]     - m1), e21 = ex2f(s1[n0 + 1] - m1);
        const float e30 = ex2f(s1[n0 + 2] - m1), e31 = ex2f(s1[n0 + 3] - m1);
        l0 += (e00 + e01) + (e10 + e11);
        l1 += (e20 + e21) + (e30 + e31);
        pf[sl][2 * hh]     = e8x2(e00 * 8.f, e01 * 8.f) | (e8x2(e10 * 8.f, e11 * 8.f) << 16);
        pf[sl][2 * hh + 1] = e8x2(e20 * 8.f, e21 * 8.f) | (e8x2(e30 * 8.f, e31 * 8.f) << 16);
      }
    }
  };

  for (int it = 0; it < nItems; ++it) {
    int col, h, qBase;
    decode(first + it * stride, col, h, qBase);
    barWait(qFull, it & 1);

    float m0a = -1e30f, m1a = -1e30f, l0a = 0.f, l1a = 0.f;
    float m0b = -1e30f, m1b = -1e30f, l0b = 0.f, l1b = 0.f;
    uint32_t o0[8] = {}, o1[8] = {};
    fenceR(o0); fenceR(o1);

#pragma unroll 1
    for (int kt = 0; kt < p.kTiles; ++kt, ++u) {
      const int s = (int)(u & 3u);
      barWait(kvFull + s, (u >> 2) & 1);
      const uint32_t kAddr  = su(sK)  + (uint32_t)s * L::QT_B;
      const uint32_t vtAddr = su(sVt) + (uint32_t)s * L::QT_B;
      const uint64_t dk0 = desc32(kAddr);
      uint32_t sc0[16], sc1[16];

      wgFence();
      mmaS_E8_SS_h(sc0, dq0, dk0);
      wgCommit();
      wgFence();
      mmaS_E8_SS_h(sc1, dq1, dk0);
      wgCommit();
      wgWait1();
      fenceR(sc0);

      const int kBase = kt * 64;
      const bool hasTail = (kBase + 64 > p.N);
      uint32_t pf0[2][4], pf1[2][4];
      doSoftmaxE8(sc0, qBase + 128 * cw + wiw * 16 + g, kBase, hasTail, kt == 0, m0a, m1a, l0a, l1a, o0, pf0);

      wgWait0();
      fenceR(sc1);
      fenceR(pf0[0]); fenceR(pf0[1]); fenceR(o0);
      wgFence();
      mmaO_E8_RS_h(o0, pf0[0], desc64(vtAddr));
      mmaO_E8_RS_h(o0, pf0[1], desc64(vtAddr + 32));
      wgCommit();

      doSoftmaxE8(sc1, qBase + 128 * cw + 64 + wiw * 16 + g, kBase, hasTail, kt == 0, m0b, m1b, l0b, l1b, o1, pf1);

      fenceR(pf1[0]); fenceR(pf1[1]); fenceR(o1);
      wgFence();
      mmaO_E8_RS_h(o1, pf1[0], desc64(vtAddr));
      mmaO_E8_RS_h(o1, pf1[1], desc64(vtAddr + 32));
      wgCommit();
      wgWait0();
      fenceR(o0); fenceR(o1);
      fenceR(pf0[0]); fenceR(pf0[1]); fenceR(pf1[0]); fenceR(pf1[1]);
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      if (wiw == 0 && lane == 0) barArrive(kvEmpty + s);
    }
    if (wiw == 0 && lane == 0) barArrive(qEmpty);

    const uint8_t* qkvg8 = reinterpret_cast<const uint8_t*>(p.qkvg);
    uint8_t* out8 = reinterpret_cast<uint8_t*>(p.out);
    auto writeTileE8 = [&](int qOff, float l0, float l1, const uint32_t (&o)[8]) __attribute__((always_inline)) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const float sc0 = p.outScale / l0, sc1 = p.outScale / l1;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int rn = qBase + qOff + wiw * 16 + side * 8 + g;
        const bool on = rn < p.N;
        if (on) {
#pragma unroll
          for (int et = 0; et < 4; ++et) ovfH = habsMax2(ovfH, o[2 * et + side]);
        }
        uint2 gw = make_uint2(0u, 0u);
        if (on) gw = *reinterpret_cast<const uint2*>(qkvg8 + ((size_t)col * p.N + rn) * 1024 + 768 + h * 32 + tig * 8);
        uint32_t g4[4] = { gw.x & 0xffffu, gw.x >> 16, gw.y & 0xffffu, gw.y >> 16 };
        lanes4x4w(tig, g4);
        const float sc = side ? sc1 : sc0;
        uint32_t e[4];
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 gf = e4x2f(g4[et]);
          const float2 o2 = __half22float2(*reinterpret_cast<const __half2*>(&o[2 * et + side]));
          e[et] = e8x2(o2.x * sc * sigf(gf.x * p.invSG), o2.y * sc * sigf(gf.y * p.invSG));
        }
        lanes4x4w(tig, e);
        if (on)
          *reinterpret_cast<uint2*>(out8 + ((size_t)col * p.N + rn) * 256 + h * 32 + tig * 8) =
              make_uint2(e[0] | (e[1] << 16), e[2] | (e[3] << 16));
      }
    };
    writeTileE8((2 * cw) * 64,     l0a, l1a, o0);
    writeTileE8((2 * cw + 1) * 64, l0b, l1b, o1);
  }
  if (hOvfBad(ovfH) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 1b: msaQkvgE8PackK (Track A5: 4-WG BM=256 = 4 MSA rows x 64 keys, fused LN + 1979 TFLOP/s
//            E4M3 QKVG -> qg8 [N, L, 512] + packed K8+V8^T [rg4, KT*8, 16384] for V8T=2 RowAttn!)
// =================================================================================================
struct LayQkvgE8Pack {
  static constexpr int NCWG = 4, NTHR = (NCWG + 1) * 128, NSLOT = 3;
  static constexpr int X_O   = 0;                       // 65,536 B: 2 K-slabs x 4 WGs x [64][128] e4m3
  static constexpr int W_O   = 65536;                   // 98,304 B: 3 slots x 32,768 B ([128 n][256 k] e4m3)
  static constexpr int YS_O  = W_O + NSLOT * 32768;     // 65,536 B: 4 WGs x 2 ping-pong x 8,192 B
  static constexpr int F_O   = YS_O + NCWG * 2 * 8192;  //  1,024 B: sGb[256] (lnS/lnO held in regs!)
  static constexpr int BAR_O = F_O + 1024;              //    128 B
  static constexpr int SMEM  = BAR_O + 128;             // 230,528 B <= 232,448 B
};
static_assert(LayQkvgE8Pack::SMEM <= 232448, "msaQkvgE8PackK shared memory");

__global__ void __launch_bounds__(LayQkvgE8Pack::NTHR, 1) msaQkvgE8PackK(const __grid_constant__ QkvgE8PackParams p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayQkvgE8Pack;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX  = smem + L::X_O;
  uint8_t* sW  = smem + L::W_O;
  uint8_t* sYs = smem + L::YS_O;
  float* sGb   = reinterpret_cast<float*>(smem + L::F_O);
  uint64_t* bars   = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wFull  = bars;
  uint64_t* wEmpty = wFull + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.totalTiles ? (p.totalTiles - first + stride - 1) / stride : 0;

  if (tid < 256) sGb[tid] = p.gb ? (p.gb[tid] * p.gbScale) : 0.f;
  if (tid == 0) {
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInitFence();
    prefetchMap(&p.tm_w);
    prefetchMap(&p.mv8t);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t uW = 0;
      for (int it = 0; it < nIter; ++it) {
#pragma unroll 1
        for (int j = 0; j < 8; ++j, ++uW) {
          const int s = (int)(uW % L::NSLOT);
          const uint32_t ph = uW / L::NSLOT;
          if (ph > 0) barWait(wEmpty + s, (ph - 1) & 1);
          const uint32_t dst = su(sW) + (uint32_t)s * 32768u;
          barExpect(wFull + s, 32768);
          tma3(dst,         &p.tm_w, wFull + s, 0,   j * 128);
          tma3(dst + 16384, &p.tm_w, wFull + s, 128, j * 128);
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<112>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  const int rl = wiw * 16 + g;
  const bool elect = (wiw == 0) && (lane == 0);
  uint8_t* myYs0 = sYs + cw * 16384;
  const uint64_t dx0 = desc128(su(sX) + (uint32_t)(cw * 8192));
  const uint32_t xlo = (uint32_t)dx0, xhi = (uint32_t)(dx0 >> 32);
  const uint32_t uW0 = su(sW);
  const uint32_t qScH = packH(p.sQ, p.sQ);
  const uint32_t kScH = packH(p.sK, p.sK);
  const uint32_t vScH = packH(p.sV, p.sV);
  const uint32_t gScH = packH(p.sG, p.sG);
  const uint32_t kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
  const uint32_t sel1 = (g & 1) ? 0x7351u : 0x6240u;
  uint32_t uW = 0, ovfH = 0u;
  int kvPending = 0;

  auto issueJ = [&](uint32_t (&a)[32], uint32_t uIdx) __attribute__((always_inline)) {
    const int s = (int)(uIdx % L::NSLOT);
    barWait(wFull + s, (uIdx / L::NSLOT) & 1);
    const uint64_t dw = desc128(uW0 + (uint32_t)s * 32768u);
    const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
    wgFence();
    mmaE8_128SS_h<0,          0,          0>(a, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<32,         32,         1>(a, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<64,         64,         1>(a, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<96,         96,         1>(a, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<32768,      16384,      1>(a, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<32768 + 32, 16384 + 32, 1>(a, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<32768 + 64, 16384 + 64, 1>(a, xlo, xhi, wlo, whi);
    mmaE8_128SS_h<32768 + 96, 16384 + 96, 1>(a, xlo, xhi, wlo, whi);
    wgCommit();
  };

  for (int it = 0; it < nIter; ++it) {
    const int tile = first + it * stride;
    const int rg = tile / p.KT, kt = tile - rg * p.KT;
    const int rMsa = rg * 4 + cw;
    const int k0 = kt * 64;
    const bool rValid = (rMsa < p.N);

    {
      const int c0 = lane * 8;
      const int slab = c0 >> 7, in128 = c0 & 127, c16 = in128 >> 4, in16 = in128 & 8;
      float sc[8], of[8];
      *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(p.lnS + c0));
      *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(p.lnS + c0 + 4));
      *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(p.lnO + c0));
      *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(p.lnO + c0 + 4));
#pragma unroll 1
      for (int r = 0; r < 16; ++r) {
        const int lr = wiw * 16 + r;
        const int gk = k0 + lr;
        uint2 pk = make_uint2(0u, 0u);
        if (rValid && gk < p.L) {
          const uint4 u = *reinterpret_cast<const uint4*>(p.msa + ((size_t)rMsa * p.L + gk) * 256 + c0);
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
          float v[8];
          float sm = 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(bp[e]);
            v[2 * e] = f.x; v[2 * e + 1] = f.y;
            sm += f.x + f.y;
          }
          for (int o = 16; o; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
          const float mean = sm * (1.f / 256.f);
          float q2 = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q2 += d * d; }
          for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
          if (!isfinite(q2)) ovfH |= 0x7c00u;
          const float inv = rsqrtf(q2 * (1.f / 256.f) + 1e-5f);
          const uint32_t p0 = e8x2(((v[0] - mean) * inv * sc[0] + of[0]) * 16.f, ((v[1] - mean) * inv * sc[1] + of[1]) * 16.f) |
                             (e8x2(((v[2] - mean) * inv * sc[2] + of[2]) * 16.f, ((v[3] - mean) * inv * sc[3] + of[3]) * 16.f) << 16);
          const uint32_t p1 = e8x2(((v[4] - mean) * inv * sc[4] + of[4]) * 16.f, ((v[5] - mean) * inv * sc[5] + of[5]) * 16.f) |
                             (e8x2(((v[6] - mean) * inv * sc[6] + of[6]) * 16.f, ((v[7] - mean) * inv * sc[7] + of[7]) * 16.f) << 16);
          pk = make_uint2(p0, p1);
        }
        const int sw = (c16 ^ (lr & 7)) << 4;
        *reinterpret_cast<uint2*>(sX + slab * 32768 + cw * 8192 + lr * 128 + sw + in16) = pk;
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    }

    const int slot0 = (rg * p.KT + kt) * 8;
    const uint64_t kGbase = (uint64_t)(p.kvPack + (size_t)slot0 * 16384u + (uint32_t)cw * 2048u);

    auto epilogueJ = [&](const uint32_t (&a)[32], int j) __attribute__((always_inline)) {
      uint32_t peak0 = 0u, peak1 = 0u;
      const int kind = j >> 1, halfJ = j & 1;
      uint8_t* Ys = myYs0 + ((kind == 1 || kind == 2) ? (halfJ * 8192) : 0);
      const uint32_t ysA = su(Ys);
      if (kind == 1 || kind == 2) {
        if (kvPending >= 2) {
          if (elect) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        }
      } else if (kvPending > 0) {
        if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        kvPending = 0;
      }
      if (kind == 0 || kind == 3) {
        uint8_t* wStg = Ys + wiw * 2048;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int col = 8 * nb + 2 * tig;
          uint32_t h0, h1;
          if (kind == 0) {
            h0 = hmul2(a[2 * nb],     qScH);
            h1 = hmul2(a[2 * nb + 1], qScH);
          } else {
            const float2 bv = *reinterpret_cast<const float2*>(sGb + halfJ * 128 + col);
            const uint32_t bh = packH(bv.x, bv.y);
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h0) : "r"(a[2 * nb]),     "r"(gScH), "r"(bh));
            asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h1) : "r"(a[2 * nb + 1]), "r"(gScH), "r"(bh));
          }
          peak0 = habsMax2(peak0, h0);
          peak1 = habsMax2(peak1, h1);
          uint16_t e0, e1;
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
          *reinterpret_cast<uint16_t*>(wStg + g * 128 + col)       = e0;
          *reinterpret_cast<uint16_t*>(wStg + (g + 8) * 128 + col) = e1;
        }
        __syncwarp();
        if (rValid) {
          const size_t baseOff = (kind == 0 ? 0u : 256u) + (size_t)halfJ * 128u;
          const int sr = lane >> 3, sc16 = (lane & 7) * 16;
#pragma unroll
          for (int r4 = 0; r4 < 16; r4 += 4) {
            const int gk = k0 + wiw * 16 + r4 + sr;
            if (gk < p.L)
              *reinterpret_cast<uint4*>(p.qg8 + ((size_t)rMsa * p.L + gk) * 512 + baseOff + sc16) =
                  *reinterpret_cast<const uint4*>(wStg + (r4 + sr) * 128 + sc16);
          }
        }
        __syncwarp();
      } else if (kind == 1) {
        const uint32_t swP = ((uint32_t)rl >> 2) & 1u;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int hh = nb >> 2;
          const uint32_t off = ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * tig;
          uint16_t e0, e1;
          const uint32_t v0 = hmul2(a[2 * nb],     kScH);
          const uint32_t v1 = hmul2(a[2 * nb + 1], kScH);
          peak0 = habsMax2(peak0, v0);
          peak1 = habsMax2(peak1, v1);
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(v0));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(v1));
          *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + rl * 32u + off)       = e0;
          *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + (rl + 8) * 32u + off) = e1;
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect) {
          const int h0 = halfJ * 4;
#pragma unroll
          for (int hh = 0; hh < 4; ++hh)
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2048;\n"
                         :: "l"(kGbase + (uint64_t)(h0 + hh) * 16384ull), "r"(ysA + (uint32_t)hh * 2048u) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        ++kvPending;
      } else {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint16_t eA, eB;
          const uint32_t v0 = hmul2(a[2 * nb],     vScH);
          const uint32_t v1 = hmul2(a[2 * nb + 1], vScH);
          peak0 = habsMax2(peak0, v0);
          peak1 = habsMax2(peak1, v1);
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eA) : "r"(v0));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eB) : "r"(v1));
          const uint32_t z = (uint32_t)eA | ((uint32_t)eB << 16);
          const uint32_t o1 = __shfl_xor_sync(0xffffffffu, z, 4);
          const uint32_t u = (g & 1) ? __byte_perm(o1, z, sel1) : __byte_perm(z, o1, sel1);
          const int c = 8 * nb + 2 * tig + (g & 1);
          const uint32_t addr = ysA + (uint32_t)c * 64u + (kOff ^ (((uint32_t)(c >> 1) & 3u) << 4));
          asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(addr), "r"(u) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect) {
          const int h0 = halfJ * 4;
          const int c0w = cw * 128;
#pragma unroll
          for (int hh = 0; hh < 4; ++hh)
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA + (uint32_t)hh * 2048u), "r"(c0w), "r"(0), "r"(slot0 + h0 + hh) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        ++kvPending;
      }
      if (rValid && k0 + rl < p.L) ovfH = habsMax2(ovfH, peak0);
      if (rValid && k0 + rl + 8 < p.L) ovfH = habsMax2(ovfH, peak1);
    };

    // Double-buffered acc0/acc1 overlap per pair jp=0..3: epilogueJ(acc0) 100% hidden under acc1, ZERO C751x!
    uint32_t acc0[32], acc1[32];
#pragma unroll 1
    for (int jp = 0; jp < 4; ++jp) {
      const int j0 = 2 * jp, j1 = 2 * jp + 1;
      const uint32_t u0 = uW + (uint32_t)j0, u1 = uW + (uint32_t)j1;
      issueJ(acc0, u0);
      issueJ(acc1, u1);
      wgWait1();
      fenceR(acc0);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (u0 % L::NSLOT));
      epilogueJ(acc0, j0);

      wgWait0();
      fenceR(acc1);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (u1 % L::NSLOT));
      epilogueJ(acc1, j1);
    }
    uW += 8u;
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  if (hOvfBad(ovfH) && p.pvOvf) atomicExch(p.pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// ---- Host launch wrappers ----
void tu_launchMsaQkvgE8(bool doLn, bool rowLayout, const QkvgE8Params* p, int sms, cudaStream_t stream) {
  auto go = [&](auto kern, bool& a, const char* nm) {
    const unsigned grid = (unsigned)std::min(p->tiles, sms);
    lf_tu::setSmemOnce(kern, a, (size_t)LayQkvgE8Fit::SMEM, nm);
    kern<<<grid, LayQkvgE8Fit::NTHR, LayQkvgE8Fit::SMEM, stream>>>(*p);
  };
  if (doLn && rowLayout) { static LF_TLS bool a = false; go(msaQkvgE8K<true,  true>,  a, "msa90::msaQkvgE8K<LN,ROW>"); }
  else                   { static LF_TLS bool a = false; go(msaQkvgE8K<false, false>, a, "msa90::msaQkvgE8K<COL>"); }
}

void tu_launchMsaQkvgE8Pack(const QkvgE8PackParams* p, int sms, cudaStream_t stream) {
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce(msaQkvgE8PackK, a, (size_t)LayQkvgE8Pack::SMEM, "msa90::msaQkvgE8PackK");
  const unsigned grid = (unsigned)std::min(p->totalTiles, sms);
  msaQkvgE8PackK<<<grid, LayQkvgE8Pack::NTHR, LayQkvgE8Pack::SMEM, stream>>>(*p);
}

void tu_launchOutLnE8(int transMode, const OutLnE8Params* p, int sms, cudaStream_t stream) {
  auto go = [&](auto kern, bool& a, const char* nm) {
    const unsigned grid = (unsigned)std::min(p->tiles, sms);
    lf_tu::setSmemOnce(kern, a, (size_t)LayOutLnE8::SMEM, nm);
    OutLnE8Params q = *p;
    q.units = (int)((q.rows + 63) / 64);
#if LF_AF2_LASTROUND
    q.full = q.tiles - q.tiles % (int)grid;
    if (3 * q.full > q.units) q.full -= (int)grid;
#else
    q.full = q.tiles;
#endif
    kern<<<grid, LayOutLnE8::NTHR, LayOutLnE8::SMEM, stream>>>(q);
  };
  if (transMode == 2)      { static LF_TLS bool a = false; go(outLn90E8K<2>, a, "msa90::outLn90E8K<TI>"); }
  else if (transMode == 1) { static LF_TLS bool a = false; go(outLn90E8K<1>, a, "msa90::outLn90E8K<T>"); }
  else                     { static LF_TLS bool a = false; go(outLn90E8K<0>, a, "msa90::outLn90E8K"); }
}

void tu_launchColFlashF16(const ColFlashParams* p, int sms, cudaStream_t stream) {
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce(msaColFlash90F16K, a, (size_t)LayColF16::SMEM, "msa90::msaColFlash90F16K");
  const unsigned grid = (unsigned)std::min(p->items, sms);
  msaColFlash90F16K<<<grid, LayColF16::NTHR, LayColF16::SMEM, stream>>>(*p);
}

void tu_launchColFlashE8(const ColFlashParams* p, int sms, cudaStream_t stream) {
  static LF_TLS bool a = false;
  lf_tu::setSmemOnce(msaColFlash90E8K, a, (size_t)LayColE8::SMEM, "msa90::msaColFlash90E8K");
  const unsigned grid = (unsigned)std::min(p->items, sms);
  msaColFlash90E8K<<<grid, LayColE8::NTHR, LayColE8::SMEM, stream>>>(*p);
}

}  // namespace msa90
