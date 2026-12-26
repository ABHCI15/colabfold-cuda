// goutw90_tu.cu - the width-generic grid-out kernel as its own unit, so iterating on it costs a
// relink rather than a rebuild. Carries only what the kernel needs: tr90's PTX helpers and gin90's
// m64n128k16 wgmma wrapper (the same one gout90_tu.cu defines).
#define LF_GOUTW90_TU 1
#include "tu_common.cuh"
#include "tr90_ptx.cuh"
#ifndef LF_GIN90
#define LF_GIN90 LF_TR90
#endif

// gout90_tu.cu declares the same tr90 constants. Separate translation units in the real build, but
// test_goutw90.cu includes both to compare the kernels directly, so defer to its copy there.
#if !defined(LF_GOUT90_TU)
namespace tr90 {
constexpr int C = 128, I = 512, BM = 128, BH = 64, NHC = I / BH, KS = C / 16;
}
#endif

// gout90_tu.cu defines an identical gin90::mmaSS. The two live in separate translation units in the
// real build, but test_goutw90.cu includes both to compare the kernels directly, so skip ours there.
#if !defined(LF_GOUT90_TU)
namespace gin90 {
#if LF_GIN90
template <int OFFA, int OFFB, int SD = 1>
__device__ __forceinline__ void mmaSS(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#endif
}  // namespace gin90
#endif  // !LF_GOUT90_TU


// The same m64n128k16 product on BF16 operands. wgmma needs both operands the same type, and the
// wide 16-bit path hands the output projection a bf16 gathered buffer (P16 is __nv_bfloat16 in the
// default build, pair16.h:21), so the f16 form cannot consume it. Shape, k and descriptors are
// identical - only the operand type in the instruction changes.
namespace gin90bf {
#if LF_GIN90
template <int OFFA, int OFFB, int SD = 1>
__device__ __forceinline__ void mmaSS(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#endif
}  // (bf16 operands) namespace gin90bf


// The same accumulator shape on E4M3 operands. FP8 wgmma is m64n128k32 - k32, not k16 - and its
// operands are one byte, so a slab covers 128 k instead of 64. The BYTES work out identical:
// a gathered slab is 64 rows x 128 k x 1 = 8,192 as the f16 one is 64 x 64 x 2, a weight slab is
// 128 k x 128 n x 1 = 16,384 as the f16 one is 64 x 128 x 2, and a k-step is 32 bytes either way.
// So only the slab COUNT changes: KSL = Wd/128 rather than Wd/64.
namespace gin90e8 {
#if LF_GIN90
template <int OFFA, int OFFB, int SD = 1>
__device__ __forceinline__ void mmaSS(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#endif
}  // namespace gin90e8

#include "goutw90.cuh"

namespace goutw90 {

// The e4m3 entry point for pairtrack's FP8 grid-attention output projection. One instantiation a
// width; an unlisted width returns false and the caller keeps its cuBLAS GEMM, so adding 320/448/512
// later is additive and cannot break a model that works today.
bool tu_launchGoutwE8(const Params& p, int C, int Wd, int sms, cudaStream_t stream) {
  // NO #if LF_GIN90 here. This is host code, and LF_GIN90 comes from LF_TR90, which is gated on
  // __CUDA_ARCH_FEAT_SM90_ALL - defined only on the DEVICE pass. Guarding the dispatch on it made
  // this function "return false" in the host compilation, so goutw90K could never be launched at
  // all. The kernel's body is already guarded inside goutw90.cuh; the launch site must not be.
  // Measured threshold, not a guessed one. ABBA with six pairs a point, Protenix-2, f8a:
  //   n=200  +1.55%  95% CI [+0.99, +2.12]   a real regression
  //   n=250  -0.16%  95% CI [-0.60, +0.29]   indistinguishable from zero
  //   n>=300 -0.34% to -0.53%                 the win
  // At short n the fold is launch-bound and this kernel's one-CTA-per-SM shape loses to cuBLAS's
  // tiling. Below the cutoff keep the GEMM. The cutoff lives here rather than in pairtrack.cuh so
  // that changing it is a 5-second rebuild of this unit instead of a 29-minute rebuild of all 23.
  if (p.n < 256) return false;
  // Experiment selector for the widths that are not wired on yet. 0 = shipped behaviour.
  // Lives in this unit so that changing an arm is a 40-second rebuild, not a 29-minute one.
  static const int split = [] { const char* e = std::getenv("LF_GOUTW_SPLIT"); return e && *e ? atoi(e) : 0; }();
  (void)split;
  auto go = [&](auto cc, auto ww, auto rr, auto ss, auto wr, auto wb, auto kp, auto bo, auto nd) {
    constexpr int CV = decltype(cc)::value, WV = decltype(ww)::value;
    constexpr int RGV = decltype(rr)::value, STGV = decltype(ss)::value, WBV = decltype(wb)::value;
    constexpr int KPV = decltype(kp)::value;
    constexpr bool WRV = decltype(wr)::value, BOV = decltype(bo)::value, NDV = decltype(nd)::value;
    using L = LayW<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, WRV, WBV, KPV>;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce((goutw90K<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, WRV, WBV, KPV, BOV, NDV>), a, (size_t)L::SMEM, "goutw90::goutw90K<e4m3>");
    goutw90K<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, WRV, WBV, KPV, BOV, NDV>
        <<<(unsigned)std::min((p.tiles + RGV - 1) / RGV, sms), L::NTHR, L::SMEM, stream>>>(p);
    return true;
  };
  // Wd = heads * D, so a pair width of 256 can arrive with Wd 128/256/384/512 depending on the head
  // count. The first wired build accepted only Wd == C and the kernel never fired, so cover the
  // plausible set; each shape's RG is solved from the LayW budget and validated in test_goutw90x.cu
  // before it ships. An unlisted width still returns false and keeps cuBLAS.
  #define GOUTW_CASE_N(CC, WW, RGV, STGV, WRV, WBV, KPV, BOV, NDV) \
    if (C == (CC) && Wd == (WW)) return go(std::integral_constant<int, CC>{}, std::integral_constant<int, WW>{}, \
                                           std::integral_constant<int, RGV>{}, std::integral_constant<int, STGV>{}, \
                                           std::integral_constant<bool, WRV>{}, std::integral_constant<int, WBV>{}, \
                                           std::integral_constant<int, KPV>{}, std::integral_constant<bool, BOV>{}, \
                                           std::integral_constant<bool, NDV>{});
  #define GOUTW_CASE_S(CC, WW, RGV, STGV, WRV, WBV, KPV, BOV) GOUTW_CASE_N(CC, WW, RGV, STGV, WRV, WBV, KPV, BOV, false)
  #define GOUTW_CASE_B(CC, WW, RGV, STGV, WRV, WBV) GOUTW_CASE_S(CC, WW, RGV, STGV, WRV, WBV, 1, false)
  #define GOUTW_CASE(CC, WW, RGV, STGV, WRV) GOUTW_CASE_B(CC, WW, RGV, STGV, WRV, 0)
  // cuBLAS controls. Returning false here leaves the caller on its cuBLAS GEMM, so these give a
  // paired control at a width the gate admits unconditionally, without touching pairtrack.
  //   12 = force cuBLAS at 320      14 = force cuBLAS at 256
  // The 320-vs-cuBLAS sweep recorded further down (+11.1%, +0.6%, +0.2%) PREDATES the shared
  // weight block and the ring and must not be quoted for the current kernel; measure it again.
  if (split == 12 && C == 320) return false;
  if (split == 14 && C == 256) return false;
  GOUTW_CASE(128, 128, 3, 2, true)
  // 256 as shipped is WRES=1 (resident weights), WBUF=0, KSP=1, NDIV=0 - it carries the same
  // dry-warpgroup guard that cost 448 eight points, and it serves Protenix-2 and Chai-1.
  //   13 = NDIV alone at 256, everything else as shipped
  if (split == 13) GOUTW_CASE_N(256, 256, 5, 1, true, 0, 1, false, true)
  GOUTW_CASE(256, 256, 5, 1, true)
  GOUTW_CASE(256, 128, 5, 1, true)
  GOUTW_CASE(256, 384, 3, 1, true)
  GOUTW_CASE(256, 512, 2, 1, true)
  GOUTW_CASE(384, 384, 2, 1, true)
  // Mol-1 (448) and OpenDDE (512) with the weight column-blocked: resident weight is C*Wd and runs
  // out above 384, blocked weight is 128*Wd and does not. 448 pads to 512x512, which is 117,784 B
  // at RG=1; RG=2 would be 232,488, forty bytes over the 232,448 budget, so this is four warps/SM
  // until the weight block is shared across warpgroups rather than held one a warpgroup.
  // Mol-1 runs MOST of its pairformer at 320, not 448 (profile at 600 tokens: ginw90K256<320> 1600
  // launches against <448> 175), and the 461 ms cuBLAS GEMM left after wiring 448 is this width.
  // 320 = 2*128 + 64 pads to 384 the same way 448 pads to 512 - the earlier "needs a 64-wide tail
  // block, real work" note predates the TMA padding result and was wrong. Resident at RG=2: 231,960 B.
  // 320 takes the SHARED weight block, not the resident one. Resident is RG=2 - 231,960 B, 488
  // bytes under the budget - and measures at best parity. One 128-column block shared by the CTA
  // is 215,600 B, which fits RG=4: sixteen warps per SM instead of eight. Measured, Mol-1,
  // --fp8 --approx, H100 SXM, 1,600 calls move at every length, profiles 1:1 launch matched:
  //
  //     n     cuBLAS      resident     shared
  //   400     (never fires - prs 160,000 is below this gate's 360,000 rows)
  //   600    405.89 ms       --       394.16 ms   -2.89%
  //   800    720.39 ms       --       683.11 ms   -5.17%
  //  1000   1131.05 ms   1139.52 ms   1071.89 ms  -5.23%  (resident +0.75%)
  //
  // So shared is negative at every length the row gate admits, and no extra length threshold is
  // needed. Whole fold at n=1000, warm ABBA ctl/sh/sh/ctl, 3 folds an arm, fold 1 discarded:
  // 14501.53 -> 14473.65, -0.192%, against a measured 0.172% null floor, with every treated fold
  // faster than every control fold and within-arm spreads of 0.083% and 0.070%.
  // Boustrophedon arms, off by default (LF_GOUTW_SPLIT). The column-block walk reverses on every
  // other row tile so a tile opens on the block the previous tile closed on, whose weight is still
  // in the staging slots - one staging in every NBLK is then skipped outright. Bit-exact: column
  // blocks are independent outputs. 320 has NBLK == 3, so it skips one load in three, and it is
  // KSP == 1 so it carries no C7520 and needs no undivergent MMA. Measured, Mol-1, 1,600 calls,
  // same md5: n=1000 1070.41 -> 1048.91 ms (-2.01%), n=800 681.30 -> 673.21 (-1.19%).
  if (split == 7) GOUTW_CASE_S(320, 320, 4, 1, false, 1, 1, true)
  // 320 is where Mol-1's goutw90 time actually is. Profile, n=1000, bench flags: goutw90K<320>
  // is 1,070.17 ms over 1,600 calls and 6.7% of GPU time; goutw90K<448> is 159.50 ms over 175
  // calls and 1.0%. 320 CAN take a ring, three ways, which the allowlist at goutw90.cuh:119 was
  // alone in excluding - KITE's arithmetic, issue 5 #8104067750. KSL is 3 at this width, so
  // KSP=3 gives KSTG=1 at 215,296 B, no more weight bytes than the unsplit block. The compiler
  // agrees: the kernel reports smem 215296.
  //   9  = NDIV alone at KSP=1. INERT - KITE: at KSP=1 the kernel takes the Chain branch
  //        (goutw90.cuh:379) and NDIV is only read in the discarded else. Kept as a null control.
  //   15 = split ring, KSP=3
  //   16 = split ring, KSP=3, + the undivergent MMA (NDIV is live once KSP > 1)
  // Measured, Mol-1, one H100 SXM, 1,600 calls, launch-matched against all cuBLAS kernels:
  //                   n=400            n=600            n=1000
  //   cuBLAS         396.38 ms        978.22 ms       2633.64 ms
  //   as shipped     410.38  +3.53%   951.47  -2.74%  2572.35  -2.33%
  //   15 ring        409.44  +3.30%   939.04  -4.01%  2526.29  -4.08%
  //   16 ring+NDIV   398.55  +0.55%   919.91  -5.96%  2474.38  -6.05%
  // The +3.53% at n=400 is the loss the prs >= 360,000 floor was built to exclude; arm 16 takes
  // it to parity. Every case bit-exact against the host reference, dry trailing warpgroup and
  // transposed store included.
  if (split == 9)  GOUTW_CASE_N(320, 320, 4, 1, false, 1, 1, false, true)
  if (split == 15) GOUTW_CASE_N(320, 320, 4, 1, false, 3, 3, false, false)
  if (split == 16) GOUTW_CASE_N(320, 320, 4, 1, false, 3, 3, false, true)
  GOUTW_CASE_B(320, 320, 4, 1, false, 1)
  // 448, the split ring (KSP == 4, one slab a stage on its own barrier) at twelve warps/SM, with
  // the undivergent MMA. cuBLAS does the same 175 calls in 170.47 ms @1000 / 108.85 @800:
  //   arm                              n=1000            n=800        C7520
  //    1 undivided shared block      179.48  +5.29%    118.30 +8.68%    -
  //    3 split ring                  173.79  +1.95%    114.36 +5.06%   yes
  //    5 ring + boustrophedon        169.61  -0.50%    112.17 +3.05%   yes
  //    6 ring + undivergent MMA      160.42  -5.90%    105.01 -3.53%   CLEARED
  //    8 ring + boustrophedon + und  166.32  -2.43%    110.13 +1.18%   yes
  // Arm 8 was built before PLUMB's phase fix (#8102604622) and is re-measured with it.
  if (split == 1) GOUTW_CASE_N(448, 448, 3, 1, false, 1, 1, false, false)
  if (split == 3) GOUTW_CASE_N(448, 448, 3, 1, false, 4, 4, false, false)
  if (split == 5) GOUTW_CASE_N(448, 448, 3, 1, false, 4, 4, true,  false)
  if (split == 6) GOUTW_CASE_N(448, 448, 3, 1, false, 4, 4, false, true)
  if (split == 8) GOUTW_CASE_N(448, 448, 3, 1, false, 4, 4, true,  true)
  // 448 and 512 are OFF until the weight block is shared across warpgroups. Measured, paired
  // profiles with 1:1 launch matching, Mol-1, bench flags (175 calls at 448 in every arm):
  //   n=400   cuBLAS  26.64 ms -> goutw90  52.63 ms   +97.6%
  //   n=800   cuBLAS 108.87 ms -> goutw90 197.25 ms   +81.2%
  //   n=1200  cuBLAS 246.94 ms -> goutw90 429.48 ms   +73.9%
  // The 320 path converges to parity over the same sweep (+11.1%, +0.6%, +0.2%) because its
  // resident weight amortizes over more row tiles as n grows. 448 does not converge, so the cost
  // is not amortization: at RG=1/WRES=false it is 117,784 B of a 232,448 B budget and four warps
  // per SM, and no amount of row work fixes an occupancy ceiling. RG=2 resident is 232,488 B,
  // forty bytes over. Sharing the weight block across warpgroups instead of holding one per
  // warpgroup gives RG=2 at 166,952 B and RG=3 at 216,120 B (twelve warps/SM).
  //
  // That shared block was prototyped and measured, and it is NOT in this change, because it does
  // not earn its place yet. It is exact - a WBUF-buffered block staged once per output column
  // block, all RG warpgroups reading it, every goutw90K case in test_goutw90x.cu bit-identical to
  // the host reference including a deliberately dry trailing warpgroup - and it does lift 448 from
  // four warps/SM to twelve. Same paired profiles, same 175 calls at 448, RG=3:
  //   n=400   cuBLAS  26.78 ms -> goutw90  32.66 ms   +22.0%   (was +97.6% at RG=1)
  //   n=800   cuBLAS 108.89 ms -> goutw90 118.11 ms    +8.5%   (was +81.2%)
  //   n=1200  cuBLAS 246.16 ms -> goutw90 257.53 ms    +4.6%   (was +73.9%)
  // So the occupancy ceiling was real and the shared block removes it, but 448 is still short of
  // cuBLAS and still converging from above - it flattens near +4%, it does not cross zero. RG=2
  // is worse at every length (+32.6%, +19.4%, +14.1%), which is the occupancy story again.
  // The same build leaves the resident 320 path unchanged to within noise (+11.1%, +0.80%, +0.54%
  // against +10.8%, +0.8%, +0.2% measured separately), which is what says the two paths are
  // independent. Re-enable this line only against a measurement that crosses zero.
  // GOUTW_CASE(448, 448, 1, 1, false)
  //
  // 512 (OpenDDE-v2, IntelliFold-2). The RG=1 arm that used to sit commented out here was the
  // weak one the note above measured; this is the arm the ring produced instead, and it is the
  // 448 winner's shape at the next width: RG=3, the shared block split four ways with a slot per
  // stage, and the undivergent MMA.
  //
  // Chosen on two checks, not on symmetry with 448:
  //   exactness - exactE8<512, 512, 3, 1, false, 4, 4, false, true> is bit-exact against the
  //     integer host reference, including a dry trailing warpgroup, the transposed store and the
  //     end-of-launch parity a real launch finishes on.
  //   codegen - of the five 512 instantiations ptxas sees, the four with NDIV=0 or BOUS=1 are all
  //     flagged C7520 (wgmma serialized on a compiler-inserted WG.AR in a divergent path). THIS
  //     one is the only 512 arm that is not. Same split 448 showed: NDIV clears it, BOUS puts it
  //     back, and the two do not combine.
  //
  // UNMEASURED, and that is not a formality: no input on the box this was written on is
  // featurised for either 512 model, so this arm has never run on a fold. It is reachable only
  // under LF_GOUTW90=1, which is off in a stock build. Anyone with an OpenDDE-v2 or IntelliFold-2
  // input can now get the number that the commented-out line made impossible to get.
  GOUTW_CASE_N(512, 512, 3, 1, false, 4, 4, false, true)
  #undef GOUTW_CASE
  #undef GOUTW_CASE_B
  #undef GOUTW_CASE_S
  #undef GOUTW_CASE_N
  return false;
}

}  // namespace goutw90
