// colfp8_90_tu.cu - Standalone Hopper (sm_90a) TU for FP32-accum E4M3 packed contiguous AF2 MSA Column Attention (LF_AF2_COL_FP8).
#define LF_COLFP8_90_TU
#define LF_ROWFP8_90_TU
#include "colfp8_90.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <type_traits>
#include <utility>

namespace colfp8_90 {
#if LF_AF2_COL_FP8
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define C8_DEVI __device__ __forceinline__

C8_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
C8_DEVI __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
C8_DEVI uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
C8_DEVI void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
C8_DEVI void barInitFence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
C8_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}
C8_DEVI void barArrive(uint64_t* b) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }\n" :: "r"(su(b)) : "memory");
}
C8_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
C8_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2 = 0) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
C8_DEVI void tmaBulk1D(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(su(bar)) : "memory");
}
C8_DEVI void prefetchMap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int R> C8_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
template <int R> C8_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
C8_DEVI void wgFence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
C8_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
C8_DEVI void wgWait0()  { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
C8_DEVI void wgWait1()  { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N> C8_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> C8_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
C8_DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
C8_DEVI uint64_t desc32(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
}
C8_DEVI uint32_t packH(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
C8_DEVI uint32_t e8x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
C8_DEVI uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// E4M3 gate stored at 16.f -> sigmoid(g) via tanh.approx.f16x2 (half2(0.5/16) = 0x28002800 exact).
C8_DEVI float2 sigE8x2f(uint32_t u16) {
  uint32_t h2, th, sg;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(hmul2(h2, 0x28002800u)));
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(sg) : "r"(0x38003800u), "r"(th), "r"(0x38003800u));
  return __half22float2(asH2(sg));
}
C8_DEVI uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
// Pure-FP16x2 cubic exp2(x) (peak 0.846 ULP vs correctly-rounded exp2 across [-26, +8], 0 two-step misses).
// For x <= +2.0 (HACC path), magic=1052.f + single 2^-13 HMUL2 is bit-identical to split-exponent across all 48,130 halves.
C8_DEVI uint32_t ex2h2Hacc(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-26.0f));
  const __half2 magic = __float2half2_rn(1052.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.054168701171875f), __float2half2_rn(0.2418212890625f));
  p = __hfma2(f, p, __float2half2_rn(0.69314718f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  const uint32_t r1 = asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
  return asU32(__hmul2(asH2(r1), __float2half2_rn(0.0001220703125f)));
}
C8_DEVI uint32_t ex2h2Wide(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-26.0f));
  const __half2 magic = __float2half2_rn(1566.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  const uint32_t t = asU32(z) << 9;
  const uint32_t e = t & 0x7C007C00u;
  __half2 p = __hfma2(f, __float2half2_rn(0.054168701171875f), __float2half2_rn(0.2418212890625f));
  p = __hfma2(f, p, __float2half2_rn(0.69314718f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  const uint32_t r = asU32(p) + 2u * t - e - 0x3D983C00u;
  return asU32(__hmul2(asH2(r), asH2(e)));
}
C8_DEVI float ex2f(float x) {
  float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r;
}
C8_DEVI uint32_t habsMax2(uint32_t a, uint32_t b) {
  uint32_t r; asm("max.NaN.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b & 0x7fff7fffu)); return r;
}
C8_DEVI bool hOvfBad(uint32_t h) {
  return ((h & 0x7c00u) == 0x7c00u) || ((h & 0x7c000000u) == 0x7c000000u);
}
C8_DEVI void lanes4x4w(int tig, uint32_t (&a)[4]) {
  const uint32_t t0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a[0] : a[1], 1);
  const uint32_t t1 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a[2] : a[3], 1);
  uint32_t b0 = (tig & 1) ? t0 : a[0], b1 = (tig & 1) ? a[1] : t0;
  uint32_t b2 = (tig & 1) ? t1 : a[2], b3 = (tig & 1) ? a[3] : t1;
  const uint32_t s0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? b0 : b2, 2);
  const uint32_t s1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? b1 : b3, 2);
  a[0] = (tig & 2) ? s0 : b0; a[1] = (tig & 2) ? s1 : b1;
  a[2] = (tig & 2) ? b2 : s0; a[3] = (tig & 2) ? b3 : s1;
}

template <int OFFA, int OFFB, int SD>
C8_DEVI void mmaE8_128SS_f32(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

C8_DEVI void mmaS_E8_SS_h(uint32_t (&d)[16], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 0, 1, 1;\n"
    : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
      "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15])
    : "l"(da), "l"(db));
}

C8_DEVI void mmaOL_H16(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(l[0]),"+r"(l[1])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(b));
}

C8_DEVI void mmaOL_F32(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(l[0]),"+f"(l[1]),"+f"(l[2]),"+f"(l[3])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(b));
}
#endif

// =================================================================================================
// Kernel 1: colQkvgE8F32PackK
// =================================================================================================
struct LayColQkvgE8F32 {
  static constexpr int NCWG = 2, NTHR = (NCWG + 1) * 128, NSLOT = 2;
  static constexpr int X_SLOT = 32768;
  static constexpr int W_SLOT = 32768;
  static constexpr int YBUF_B = 16384;
  static constexpr int X_O    = 0;
  static constexpr int W_O    = NSLOT * X_SLOT;
  static constexpr int YS_O   = W_O + NSLOT * W_SLOT;
  static constexpr int GB_O   = YS_O + NCWG * 2 * YBUF_B;
  static constexpr int BAR_O  = GB_O + 1024;
  static constexpr int SMEM   = BAR_O + 128;
};
static_assert(LayColQkvgE8F32::SMEM <= 232448 && LayColQkvgE8F32::X_O == 0 &&
              LayColQkvgE8F32::X_SLOT == 32768 && LayColQkvgE8F32::W_SLOT == 32768,
              "colQkvgE8F32PackK layout");

__global__ void __launch_bounds__(LayColQkvgE8F32::NTHR, 1)
colQkvgE8F32PackK(const __grid_constant__ ColQkvgE8F32Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColQkvgE8F32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX  = smem + L::X_O;
  uint8_t* sW  = smem + L::W_O;
  uint8_t* sYs = smem + L::YS_O;
  float*   sGb = reinterpret_cast<float*>(smem + L::GB_O);
  uint64_t* bars   = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wFull  = bars;
  uint64_t* wEmpty = wFull + L::NSLOT;
  uint64_t* xFull  = wEmpty + L::NSLOT;
  uint64_t* xEmpty = xFull + L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.totalPairs ? (p.totalPairs - first + stride - 1) / stride : 0;

  if (tid < 256) sGb[tid] = p.gb ? (p.gb[tid] * p.gbScale) : 0.f;
  if (tid == 0) {
    for (int s = 0; s < L::NSLOT; ++s) {
      barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG);
      barInit(xFull + s, 1); barInit(xEmpty + s, 4 * L::NCWG);
    }
    barInitFence();
    prefetchMap(&p.tm_x);
    prefetchMap(&p.tm_w);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<40>();
    if (warp == 0 && lane == 0) {
      uint32_t uW = 0;
      const uint32_t uX0 = su(sX), uW0 = su(sW);
      for (int it = 0; it < nIter; ++it) {
        const int pair = first + it * stride;
        const int sx = it & 1;
        if (it >= 2) barWait(xEmpty + sx, ((it >> 1) - 1) & 1);
        const uint32_t xDst = uX0 + (uint32_t)sx * L::X_SLOT;
        barExpect(xFull + sx, L::X_SLOT);
#pragma unroll
        for (int cw = 0; cw < 2; ++cw) {
          int lin = pair * 2 + cw;
          if (lin >= p.totalKT) lin = p.totalKT - 1;
          const int col = lin / p.KT;
          const int kt  = lin - col * p.KT;
          tma3(xDst + (uint32_t)cw * 8192u,          &p.tm_x, xFull + sx, 0,   kt * 64, col);
          tma3(xDst + 16384u + (uint32_t)cw * 8192u, &p.tm_x, xFull + sx, 128, kt * 64, col);
        }
#pragma unroll 1
        for (int j = 0; j < 8; ++j, ++uW) {
          const int sw = (int)(uW & 1u);
          const uint32_t ph = uW >> 1;
          if (ph > 0) barWait(wEmpty + sw, (ph - 1) & 1);
          const uint32_t wDst = uW0 + (uint32_t)sw * L::W_SLOT;
          barExpect(wFull + sw, L::W_SLOT);
          tma3(wDst,         &p.tm_w, wFull + sw, 0,   j * 128);
          tma3(wDst + 16384, &p.tm_w, wFull + sw, 128, j * 128);
        }
      }
    }
    __syncwarp();
    return;
  }

  regsInc<232>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  const int rl = wiw * 16 + g;
  const bool elect = (wiw == 0) && (lane == 0);
  uint8_t* myYs0 = sYs + (cw * 2) * L::YBUF_B;
  const uint32_t uX0 = su(sX) + (uint32_t)(cw * 8192);
  const uint32_t uW0 = su(sW);
  const uint32_t swP = ((uint32_t)rl >> 2) & 1u;
  const uint32_t sw64 = ((uint32_t)rl >> 1) & 3u;
  uint32_t uW = 0;
  int pending = 0;

  for (int it = 0; it < nIter; ++it) {
    const int pair = first + it * stride;
    const int sx = it & 1;
    const int lin = pair * 2 + cw;
    const bool valid = (lin < p.totalKT);
    const int col = valid ? (lin / p.KT) : 0;
    const int kt  = valid ? (lin - col * p.KT) : 0;
    barWait(xFull + sx, (it >> 1) & 1);

    const uint64_t dx = desc128(uX0 + (uint32_t)sx * L::X_SLOT);
    const uint32_t xlo = (uint32_t)dx, xhi = (uint32_t)(dx >> 32);
    const uint64_t colBase = (uint64_t)(p.colPack + (size_t)col * 8u * (size_t)p.itemBytes);

    auto issueJ = [&](float (&a)[64], uint32_t uIdx) __attribute__((always_inline)) {
      const int sw = (int)(uIdx & 1u);
      barWait(wFull + sw, (uIdx >> 1) & 1u);
      const uint64_t dw = desc128(uW0 + (uint32_t)sw * L::W_SLOT);
      const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
      wgFence();
      mmaE8_128SS_f32<0,          0,          0>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_f32<32,         32,         1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_f32<64,         64,         1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_f32<96,         96,         1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_f32<16384,      16384,      1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_f32<16384 + 32, 16384 + 32, 1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_f32<16384 + 64, 16384 + 64, 1>(a, xlo, xhi, wlo, whi);
      mmaE8_128SS_f32<16384 + 96, 16384 + 96, 1>(a, xlo, xhi, wlo, whi);
      wgCommit();
    };

    auto epilogueJ = [&](const float (&a)[64], int j) __attribute__((always_inline)) {
      if (!valid) return;
      if (pending >= 2) {
        if (elect) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      }
      uint8_t* Ys = myYs0 + (pending & 1) * L::YBUF_B;
      const uint32_t ysA = su(Ys);
      const int kind = j >> 1, halfJ = j & 1, h0 = halfJ * 4;

      if (kind == 0 || kind == 1) {
        const float sc = (kind == 0) ? p.sQ : p.sK;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int hh = nb >> 2;
          const uint32_t off = ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * tig;
          const uint16_t e0 = (uint16_t)e8x2(a[4 * nb + 0] * sc, a[4 * nb + 1] * sc);
          const uint16_t e1 = (uint16_t)e8x2(a[4 * nb + 2] * sc, a[4 * nb + 3] * sc);
          *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + rl * 32u + off)       = e0;
          *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + (rl + 8) * 32u + off) = e1;
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect) {
          const uint64_t secOff = (uint64_t)kind * (uint64_t)p.secBytes + (uint64_t)kt * 2048ull;
#pragma unroll
          for (int hh = 0; hh < 4; ++hh)
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2048;\n"
                         :: "l"(colBase + (uint64_t)(h0 + hh) * (uint64_t)p.itemBytes + secOff),
                            "r"(ysA + (uint32_t)hh * 2048u) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      } else if (kind == 2) {
        const float sc = p.sV;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int hh = nb >> 2, nh = nb & 3;
          const uint32_t off = (((uint32_t)nh ^ sw64) << 4) + (uint32_t)tig * 4u;
          const uint32_t v0 = packH(a[4 * nb + 0] * sc, a[4 * nb + 1] * sc);
          const uint32_t v1 = packH(a[4 * nb + 2] * sc, a[4 * nb + 3] * sc);
          *reinterpret_cast<uint32_t*>(Ys + hh * 4096u + rl * 64u + off)       = v0;
          *reinterpret_cast<uint32_t*>(Ys + hh * 4096u + (rl + 8) * 64u + off) = v1;
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect) {
          const uint64_t secOff = 2ull * (uint64_t)p.secBytes + (uint64_t)kt * 4096ull;
#pragma unroll
          for (int hh = 0; hh < 4; ++hh)
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 4096;\n"
                         :: "l"(colBase + (uint64_t)(h0 + hh) * (uint64_t)p.itemBytes + secOff),
                            "r"(ysA + (uint32_t)hh * 4096u) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      } else {
        const float sc = p.sG;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int hh = nb >> 2, colC = 8 * nb + 2 * tig, lc = colC & 31;
          const float2 bv = *reinterpret_cast<const float2*>(sGb + halfJ * 128 + colC);
          const uint16_t e0 = (uint16_t)e8x2(fmaf(a[4 * nb + 0], sc, bv.x), fmaf(a[4 * nb + 1], sc, bv.y));
          const uint16_t e1 = (uint16_t)e8x2(fmaf(a[4 * nb + 2], sc, bv.x), fmaf(a[4 * nb + 3], sc, bv.y));
          *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + rl * 32u + lc)       = e0;
          *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + (rl + 8) * 32u + lc) = e1;
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (elect) {
          const uint64_t secOff = 2ull * (uint64_t)p.secBytes + (uint64_t)p.vSecBytes + (uint64_t)kt * 2048ull;
#pragma unroll
          for (int hh = 0; hh < 4; ++hh)
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2048;\n"
                         :: "l"(colBase + (uint64_t)(h0 + hh) * (uint64_t)p.itemBytes + secOff),
                            "r"(ysA + (uint32_t)hh * 2048u) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
      ++pending;
    };

    float acc0[64], acc1[64];
#pragma unroll 1
    for (int jp = 0; jp < 4; ++jp) {
      const int j0 = 2 * jp, j1 = 2 * jp + 1;
      const uint32_t u0 = uW + (uint32_t)j0, u1 = uW + (uint32_t)j1;
      issueJ(acc0, u0);
      issueJ(acc1, u1);
      wgWait1();
      fenceF(acc0);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + (u0 & 1u));
      epilogueJ(acc0, j0);

      wgWait0();
      fenceF(acc1);
      __syncwarp();
      if (lane == 0) {
        barArrive(wEmpty + (u1 & 1u));
        if (jp == 3) barArrive(xEmpty + sx);
      }
      epilogueJ(acc1, j1);
    }
    uW += 8u;
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// Kernel 2: colFlash90E8PackK<HACC, APPROX>
//   HACC=true (449 <= N <= 512): compile-time KT=8, peeled kt=0 and kt=7, zero-C7514 half-step
//   wgWait0() schedule (PV0(kt)+QK1(kt), PV1(kt)+QK0(kt+1)), 25% cubic HFMA2 ex2 (kk==3).
// =================================================================================================
struct LayColFlashE8 {
  static constexpr int NCWG = 4, NTHR = (NCWG + 1) * 128, NST = 2;
  static constexpr int SLOT_B   = 81920;                // 80 KB = 8*(2+2+4+2) KB (N <= 512)
  static constexpr int O_STG_WG = 4096;                 // 2 Q-tiles x 2048 B per WG
  static constexpr int SLOT_O   = 0;                    // 163,840 B (2 x 80 KB)
  static constexpr int ONES_O   = NST * SLOT_B;         //   2,048 B (< 262,144 -> fits 14-bit LBO!)
  static constexpr int OSTG_O   = ONES_O + 2048;        //  16,384 B (4 WGs x 4096 B)
  static constexpr int BAR_O    = OSTG_O + NCWG * O_STG_WG; // 128 B
  static constexpr int SMEM     = BAR_O + 128;          // 182,400 <= 232,448
};
static_assert(LayColFlashE8::SLOT_O == 0 && LayColFlashE8::ONES_O < (1 << 18) && LayColFlashE8::SMEM <= 232448,
              "colFlash90E8PackK layout");

template <bool HACC, bool APPROX>
__global__ void __launch_bounds__(LayColFlashE8::NTHR, 1)
colFlash90E8PackK(const __grid_constant__ ColFlashE8Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayColFlashE8;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sSlot = smem + L::SLOT_O;
  uint8_t* sOstg = smem + L::OSTG_O;
  uint64_t* bars      = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* slotFull  = bars;
  uint64_t* slotEmpty = slotFull + L::NST;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nItems = first < p.items ? (p.items - first + stride - 1) / stride : 0;

  const int activeWGs = HACC ? L::NCWG : ((p.KT < L::NCWG) ? p.KT : L::NCWG);
  const uint32_t onesH2 = packH(p.onesVal, p.onesVal);
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + L::ONES_O)[tid] = onesH2;
  if (tid == 0) {
    for (int s = 0; s < L::NST; ++s) { barInit(slotFull + s, 1); barInit(slotEmpty + s, (uint32_t)activeWGs); }
    barInitFence();
    prefetchMap(&p.mo);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  if (wg == L::NCWG) {
    regsDec<24>();
    if ((warp & 3) == 0 && lane == 0) {
      const uint32_t iBytes = HACC ? (uint32_t)L::SLOT_B : (uint32_t)p.itemBytes;
      for (int it = 0; it < nItems; ++it) {
        const int s = it & 1;
        if (it >= L::NST) barWait(slotEmpty + s, ((it >> 1) - 1) & 1);
        const int item = first + it * stride;
        const uint8_t* src = p.colPack + (size_t)item * (size_t)iBytes;
        barExpect(slotFull + s, iBytes);
        tmaBulk1D(su(sSlot + s * L::SLOT_B), src, iBytes, slotFull + s);
      }
    }
    __syncwarp();
    return;
  }

  const int cw = wg;
  const int qTile0 = cw, qTile1 = cw + 4;
  if (!HACC && qTile0 >= p.KT) return;

  regsInc<112>();
  const int wiw = warp & 3, g = lane >> 2, tig = lane & 3;
  const bool elect = (wiw == 0) && (lane == 0);
  uint8_t* myOstg = sOstg + cw * L::O_STG_WG;
  const uint32_t myOstgU = su(myOstg);
  const uint32_t onesU = su(smem + L::ONES_O);
  const bool hasQ1 = HACC ? true : (qTile1 < p.KT);
  uint32_t ovfH = 0u, ovfBad = 0u;
  int oPending = 0;

  auto maskTail = [&](uint32_t (&S)[16], int kt) __attribute__((always_inline)) {
    const int baseJ = kt * 64 + 2 * tig;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= p.N) {
        if (j >= p.N) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
        else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
  };

  for (int it = 0; it < nItems; ++it) {
    const int s = it & 1;
    const int item = first + it * stride;
    const int col = item >> 3, h = item & 7;
    barWait(slotFull + s, (it >> 1) & 1);

    const uint32_t slotA = su(sSlot + s * L::SLOT_B);
    const uint32_t secB  = HACC ? 16384u : (uint32_t)p.secBytes;
    const uint32_t vSecB = HACC ? 32768u : (uint32_t)p.vSecBytes;
    const uint32_t kBaseA = slotA + secB;
    const uint32_t vBaseA = slotA + 2u * secB;
    const uint8_t* gBase  = sSlot + s * L::SLOT_B + 2u * (size_t)secB + (size_t)vSecB;

    if constexpr (HACC) {
      const uint64_t dq0 = desc32(slotA + (uint32_t)qTile0 * 2048u);
      const uint64_t dq1 = desc32(slotA + (uint32_t)qTile1 * 2048u);
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      uint32_t o0[8] = {}, l0[2] = {}, o1[8] = {}, l1[2] = {};
      fenceR(o0); fenceR(l0); fenceR(o1); fenceR(l1);

      auto doSoftmaxH = [&](uint32_t (&S)[16], int qt, int kt, auto lastTag, auto firstTag,
                            __half2& peaks, __half2& thresh, uint32_t (&o)[8], uint32_t (&l)[2], uint32_t vAddr) __attribute__((always_inline)) {
        constexpr bool IS_LAST  = decltype(lastTag)::value;
        constexpr bool IS_FIRST = decltype(firstTag)::value;
        if constexpr (IS_LAST) {
          if (p.N < 512) maskTail(S, kt);
        }
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < 8; ++nb) {
          x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
          x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
        }
        const uint32_t over = __hgtu2_mask(x0, __low2half2(thresh)) | __hgtu2_mask(x1, __high2half2(thresh));
        if (IS_FIRST || !APPROX || __any_sync(~0u, over)) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const __half2 pOld = peaks;
          if constexpr (!IS_FIRST) both = __hmax2_nan(both, pOld);
          const float2 nf = __half22float2(both);
          const int r0 = qt * 64 + wiw * 16 + g;
          if ((r0 < p.N && !(nf.x <= 65472.f)) || (r0 + 8 < p.N && !(nf.y <= 65472.f))) ovfBad = 1u;
          if constexpr (!IS_FIRST) {
            const float2 of = __half22float2(pOld);
            const uint32_t c0h = packH(ex2f(of.x - nf.x), ex2f(of.x - nf.x));
            const uint32_t c1h = packH(ex2f(of.y - nf.y), ex2f(of.y - nf.y));
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[2 * et]     = hmul2(o[2 * et],     c0h);
              o[2 * et + 1] = hmul2(o[2 * et + 1], c1h);
            }
            l[0] = hmul2(l[0], c0h);
            l[1] = hmul2(l[1], c1h);
          }
          peaks = both;
          thresh = __halves2half2(__float2half_rd(nf.x + 2.f), __float2half_rd(nf.y + 2.f));
        }
        const uint32_t start = (vAddr >> 4) + ((onesU - vAddr) << 12);
        const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
        const float2 pf = APPROX ? make_float2(0.f, 0.f) : __half22float2(peaks);
        fenceR(o); fenceR(l);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          if constexpr (APPROX) {
            const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
            const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
            const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
            const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
            if (kk == 3) {
              S[4 * kk + 0] = ex2h2Hacc(d0);
              S[4 * kk + 2] = ex2h2Hacc(d2);
              S[4 * kk + 1] = ex2h2Hacc(d1);
              S[4 * kk + 3] = ex2h2Hacc(d3);
            } else {
              S[4 * kk + 0] = ex2h2(d0);
              S[4 * kk + 2] = ex2h2(d2);
              S[4 * kk + 1] = ex2h2(d1);
              S[4 * kk + 3] = ex2h2(d3);
            }
          } else {
            const float2 a0 = __half22float2(asH2(S[4 * kk + 0])), a1 = __half22float2(asH2(S[4 * kk + 1]));
            const float2 a2 = __half22float2(asH2(S[4 * kk + 2])), a3 = __half22float2(asH2(S[4 * kk + 3]));
            S[4 * kk + 0] = packH(ex2f(a0.x - pf.x), ex2f(a0.y - pf.x));
            S[4 * kk + 1] = packH(ex2f(a1.x - pf.y), ex2f(a1.y - pf.y));
            S[4 * kk + 2] = packH(ex2f(a2.x - pf.x), ex2f(a2.y - pf.x));
            S[4 * kk + 3] = packH(ex2f(a3.x - pf.y), ex2f(a3.y - pf.y));
          }
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          const uint64_t vd = (2ull << 62) | (32ull << 32) | (uint64_t)(start + (uint32_t)kk * (64u - (64u << 16)));
          mmaOL_H16(l, o, S + 4 * kk, vd);
        }
        wgCommit();
      };

      // Compile-time KT == 8, peeled kt=0 and kt=7, zero C7514 serialization:
      // Each step overlaps PV0(kt) with QK1(kt) and PV1(kt) with QK0(kt+1), plus ex2(kk) with HGMMA(kk-1).
      uint32_t sc0[16], sc1[16];
      {
        const uint64_t dk0 = desc32(kBaseA);
        wgFence(); mmaS_E8_SS_h(sc0, dq0, dk0); wgCommit();
        wgWait0();
        fenceR(sc0);
      }

      auto stepKt = [&](int kt, auto firstTag, auto lastTag) __attribute__((always_inline)) {
        constexpr bool IS_LAST = decltype(lastTag)::value;
        const uint32_t vAddr = vBaseA + (uint32_t)kt * 4096u;
        doSoftmaxH(sc0, qTile0, kt, lastTag, firstTag, peaks0, thresh0, o0, l0, vAddr);
        {
          const uint64_t dkCur = desc32(kBaseA + (uint32_t)kt * 2048u);
          wgFence(); mmaS_E8_SS_h(sc1, dq1, dkCur); wgCommit();
          wgWait0();
          fenceR(sc0); fenceR(o0); fenceR(l0); fenceR(sc1);
        }
        doSoftmaxH(sc1, qTile1, kt, lastTag, firstTag, peaks1, thresh1, o1, l1, vAddr);
        if constexpr (!IS_LAST) {
          const uint64_t dkN = desc32(kBaseA + (uint32_t)(kt + 1) * 2048u);
          wgFence(); mmaS_E8_SS_h(sc0, dq0, dkN); wgCommit();
          wgWait0();
          fenceR(sc1); fenceR(o1); fenceR(l1); fenceR(sc0);
        } else {
          wgWait0();
          fenceR(sc1); fenceR(o1); fenceR(l1);
        }
      };

      stepKt(0, std::true_type{}, std::false_type{});
#pragma unroll 1
      for (int kt = 1; kt < 7; ++kt) stepKt(kt, std::false_type{}, std::false_type{});
      stepKt(7, std::false_type{}, std::true_type{});

      const int r0_0 = qTile0 * 64 + wiw * 16 + g, r0_1 = qTile1 * 64 + wiw * 16 + g;
      const bool v0_1 = (r0_1 < p.N), v1_1 = (r0_1 + 8 < p.N);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ovfH = habsMax2(ovfH, o0[2 * i]);
        ovfH = habsMax2(ovfH, o0[2 * i + 1]);
        if (v0_1) ovfH = habsMax2(ovfH, o1[2 * i]);
        if (v1_1) ovfH = habsMax2(ovfH, o1[2 * i + 1]);
      }
      ovfH = habsMax2(ovfH, l0[0]);
      ovfH = habsMax2(ovfH, l0[1]);
      if (v0_1) ovfH = habsMax2(ovfH, l1[0]);
      if (v1_1) ovfH = habsMax2(ovfH, l1[1]);

      if (oPending > 0) {
        if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      }

      auto stageOutH = [&](int qt, uint8_t* dstTile, const uint32_t (&o)[8], const uint32_t (&l)[2]) __attribute__((always_inline)) {
        const uint8_t* gTile = gBase + (size_t)qt * 2048u;
        const float sc0f = p.outScale / __low2float(asH2(l[0]));
        const float sc1f = p.outScale / __low2float(asH2(l[1]));
        const int r0 = qt * 64 + wiw * 16 + g;
        if ((r0 < p.N && !isfinite(sc0f)) || (r0 + 8 < p.N && !isfinite(sc1f))) ovfBad = 1u;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int lr = wiw * 16 + side * 8 + g;
          const uint2 gw = *reinterpret_cast<const uint2*>(gTile + lr * 32 + tig * 8);
          uint32_t g4[4] = { gw.x & 0xffffu, gw.x >> 16, gw.y & 0xffffu, gw.y >> 16 };
          lanes4x4w(tig, g4);
          const float sc = side ? sc1f : sc0f;
          uint32_t e[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const float2 o2 = __half22float2(asH2(o[2 * et + side]));
            const float2 sg = sigE8x2f(g4[et]);
            e[et] = e8x2(o2.x * sc * sg.x, o2.y * sc * sg.y);
          }
          lanes4x4w(tig, e);
          *reinterpret_cast<uint2*>(dstTile + lr * 32 + tig * 8) = make_uint2(e[0] | (e[1] << 16), e[2] | (e[3] << 16));
        }
      };

      stageOutH(qTile0, myOstg, o0, l0);
      stageOutH(qTile1, myOstg + 2048, o1, l1);
      (void)r0_0;
    } else {
      // Exact FP32 PV accum (N < 449 or PV_HACC_OFF): 1 or 2 passes, 0 spills!
      if (oPending > 0) {
        if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
      }
      const int nPass = hasQ1 ? 2 : 1;
      for (int pass = 0; pass < nPass; ++pass) {
        const int qt = pass ? qTile1 : qTile0;
        const uint64_t dq = desc32(slotA + (uint32_t)qt * 2048u);
        __half2 peaks = __float2half2_rn(-65504.f), thresh = __float2half2_rn(-65504.f);
        float o[16], l[4];
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) l[i] = 0.f;

        uint32_t S[16], P[16];
        {
          const uint64_t dk0 = desc32(kBaseA);
          wgFence(); mmaS_E8_SS_h(S, dq, dk0); wgCommit();
          wgWait0();
          fenceR(S);
        }
#pragma unroll 1
        for (int kt = 0; kt < p.KT; ++kt) {
          const bool isFirst = (kt == 0);
          const bool isLast = (kt == p.KT - 1);
          if (isLast) maskTail(S, kt);
          __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
          for (int nb = 1; nb < 8; ++nb) {
            x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
            x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
          }
          const uint32_t over = __hgtu2_mask(x0, __low2half2(thresh)) | __hgtu2_mask(x1, __high2half2(thresh));
          if (isFirst || !APPROX || __any_sync(~0u, over)) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            const __half2 pOld = peaks;
            if (!isFirst) both = __hmax2_nan(both, pOld);
            const float2 nf = __half22float2(both);
            if (!isFirst) {
              const float2 of = __half22float2(pOld);
              const float c0 = ex2f(of.x - nf.x), c1 = ex2f(of.y - nf.y);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o[4 * et + 0] *= c0; o[4 * et + 1] *= c0;
                o[4 * et + 2] *= c1; o[4 * et + 3] *= c1;
              }
              l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
            }
            peaks = both;
            thresh = __halves2half2(__float2half_rd(nf.x + 7.f), __float2half_rd(nf.y + 7.f));
          }
          const uint32_t vAddr = vBaseA + (uint32_t)kt * 4096u;
          const uint32_t start = (vAddr >> 4) + ((onesU - vAddr) << 12);
          const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
          const float2 pf = APPROX ? make_float2(0.f, 0.f) : __half22float2(peaks);
          fenceF(o); fenceF(l);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            if constexpr (APPROX) {
              const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
              const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
              const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
              const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
              if (kk == 3) {
                P[4 * kk + 0] = ex2h2Wide(d0);
                P[4 * kk + 2] = ex2h2Wide(d2);
                P[4 * kk + 1] = ex2h2Wide(d1);
                P[4 * kk + 3] = ex2h2Wide(d3);
              } else {
                P[4 * kk + 0] = ex2h2(d0);
                P[4 * kk + 2] = ex2h2(d2);
                P[4 * kk + 1] = ex2h2(d1);
                P[4 * kk + 3] = ex2h2(d3);
              }
            } else {
              const float2 a0 = __half22float2(asH2(S[4 * kk + 0])), a1 = __half22float2(asH2(S[4 * kk + 1]));
              const float2 a2 = __half22float2(asH2(S[4 * kk + 2])), a3 = __half22float2(asH2(S[4 * kk + 3]));
              P[4 * kk + 0] = packH(ex2f(a0.x - pf.x), ex2f(a0.y - pf.x));
              P[4 * kk + 1] = packH(ex2f(a1.x - pf.y), ex2f(a1.y - pf.y));
              P[4 * kk + 2] = packH(ex2f(a2.x - pf.x), ex2f(a2.y - pf.x));
              P[4 * kk + 3] = packH(ex2f(a3.x - pf.y), ex2f(a3.y - pf.y));
            }
            asm volatile("" : "+r"(P[4 * kk + 0]), "+r"(P[4 * kk + 1]), "+r"(P[4 * kk + 2]), "+r"(P[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (uint64_t)(start + (uint32_t)kk * (64u - (64u << 16)));
            mmaOL_F32(l, o, P + 4 * kk, vd);
          }
          wgCommit();
          if (!isLast) {
            const uint64_t dkN = desc32(kBaseA + (uint32_t)(kt + 1) * 2048u);
            wgFence(); mmaS_E8_SS_h(S, dq, dkN); wgCommit();
            wgWait0();
            fenceR(P); fenceF(o); fenceF(l); fenceR(S);
          } else {
            wgWait0();
            fenceR(P); fenceF(o); fenceF(l);
          }
        }

        uint8_t* dstTile = myOstg + (size_t)pass * 2048u;
        const uint8_t* gTile = gBase + (size_t)qt * 2048u;
        const float sc0f = p.outScale / l[0];
        const float sc1f = p.outScale / l[2];
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int lr = wiw * 16 + side * 8 + g;
          const uint2 gw = *reinterpret_cast<const uint2*>(gTile + lr * 32 + tig * 8);
          uint32_t g4[4] = { gw.x & 0xffffu, gw.x >> 16, gw.y & 0xffffu, gw.y >> 16 };
          lanes4x4w(tig, g4);
          const float sc = side ? sc1f : sc0f;
          uint32_t e[4];
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const float ox = o[4 * et + 2 * side], oy = o[4 * et + 2 * side + 1];
            const float2 sg = sigE8x2f(g4[et]);
            e[et] = e8x2(ox * sc * sg.x, oy * sc * sg.y);
          }
          lanes4x4w(tig, e);
          *reinterpret_cast<uint2*>(dstTile + lr * 32 + tig * 8) = make_uint2(e[0] | (e[1] << 16), e[2] | (e[3] << 16));
        }
      }
    }

    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (elect) {
      barArrive(slotEmpty + s);
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mo), "r"(myOstgU), "r"(h * 32), "r"(col), "r"(qTile0 * 64) : "memory");
      if (hasQ1)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mo), "r"(myOstgU + 2048u), "r"(h * 32), "r"(col), "r"(qTile1 * 64) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    ++oPending;
  }
  if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  if constexpr (HACC) {
    if ((hOvfBad(ovfH) || ovfBad) && p.pvOvf) atomicExch(p.pvOvf, 1u);
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

template <class K>
bool enableKernel(K kern, size_t bytes, int nthr, int minTotalRegs) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, kern) != cudaSuccess) return false;
  if (a.binaryVersion != 90 || a.numRegs * nthr < minTotalRegs) return false;
  return cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess;
}

}  // namespace

bool tu_ready(cudaStream_t stream) {
  static thread_local std::map<int, bool> devices;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  auto it = devices.find(dev);
  if (it != devices.end()) return it->second;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return false;
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
  bool ok = false;
  if (major == 9 && minor == 0) {
    ok = enableKernel(colQkvgE8F32PackK, LayColQkvgE8F32::SMEM, LayColQkvgE8F32::NTHR, 128 * 40 + 256 * 232) &&
         enableKernel(colFlash90E8PackK<true, true>,   LayColFlashE8::SMEM, LayColFlashE8::NTHR, 128 * 24 + 512 * 112) &&
         enableKernel(colFlash90E8PackK<true, false>,  LayColFlashE8::SMEM, LayColFlashE8::NTHR, 128 * 24 + 512 * 112) &&
         enableKernel(colFlash90E8PackK<false, true>,  LayColFlashE8::SMEM, LayColFlashE8::NTHR, 128 * 24 + 512 * 112) &&
         enableKernel(colFlash90E8PackK<false, false>, LayColFlashE8::SMEM, LayColFlashE8::NTHR, 128 * 24 + 512 * 112);
  }
  return devices.emplace(dev, ok).first->second;
}

void tu_launchColQkvgE8F32(const ColQkvgE8F32Params* p, int grid, cudaStream_t stream) {
  colQkvgE8F32PackK<<<(unsigned)grid, LayColQkvgE8F32::NTHR, LayColQkvgE8F32::SMEM, stream>>>(*p);
}

void tu_launchColFlashE8(bool hacc, bool approx, const ColFlashE8Params* p, int grid, cudaStream_t stream) {
  if (hacc) {
    if (approx) colFlash90E8PackK<true, true>  <<<(unsigned)grid, LayColFlashE8::NTHR, LayColFlashE8::SMEM, stream>>>(*p);
    else        colFlash90E8PackK<true, false> <<<(unsigned)grid, LayColFlashE8::NTHR, LayColFlashE8::SMEM, stream>>>(*p);
  } else {
    if (approx) colFlash90E8PackK<false, true> <<<(unsigned)grid, LayColFlashE8::NTHR, LayColFlashE8::SMEM, stream>>>(*p);
    else        colFlash90E8PackK<false, false><<<(unsigned)grid, LayColFlashE8::NTHR, LayColFlashE8::SMEM, stream>>>(*p);
  }
}

#else
bool tu_ready(cudaStream_t) { return false; }
void tu_launchColQkvgE8F32(const ColQkvgE8F32Params*, int, cudaStream_t) {}
void tu_launchColFlashE8(bool, bool, const ColFlashE8Params*, int, cudaStream_t) {}
#endif
}  // namespace colfp8_90
