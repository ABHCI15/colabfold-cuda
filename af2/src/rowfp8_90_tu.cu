// rowfp8_90_tu.cu - Standalone Hopper (sm_90a) TU for FP32-accum E4M3 AF2 MSA Row Attention (LF_AF2_ROW_FP8).
#define LF_ROWFP8_90_TU
#include "rowfp8_90.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <utility>

namespace rowfp8_90 {
#if LF_AF2_ROW_FP8 || LF_AF2_COL_FP8
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define R8_DEVI __device__ __forceinline__
R8_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
R8_DEVI void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
R8_DEVI void barInitFence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
R8_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}
R8_DEVI void barArrive(uint64_t* b) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }\n" :: "r"(su(b)) : "memory");
}
R8_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
R8_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
R8_DEVI void cpAsync16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(dst)), "l"(src) : "memory");
}
R8_DEVI void cpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
R8_DEVI void cpAsyncWait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
R8_DEVI uint64_t desc128(uint32_t addr) {
  return ((uint64_t)(addr >> 4) & 0x3fffu) | ((uint64_t)1 << 16) |
         ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
template <int R> R8_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
template <int R> R8_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R) : "memory"); }
R8_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
R8_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
R8_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
R8_DEVI void fence128(float (&a)[128]) {
#pragma unroll
  for (int i = 0; i < 128; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
#if LF_AF2_ROW_FP8
R8_DEVI uint32_t packH(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
#endif
R8_DEVI uint32_t e8x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}

#define R8_REGS \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
  "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31," \
  "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47," \
  "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63," \
  "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79," \
  "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95," \
  "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111," \
  "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}"
#define R8_OUTS(R) \
  R(d[0]),R(d[1]),R(d[2]),R(d[3]),R(d[4]),R(d[5]),R(d[6]),R(d[7]), \
  R(d[8]),R(d[9]),R(d[10]),R(d[11]),R(d[12]),R(d[13]),R(d[14]),R(d[15]), \
  R(d[16]),R(d[17]),R(d[18]),R(d[19]),R(d[20]),R(d[21]),R(d[22]),R(d[23]), \
  R(d[24]),R(d[25]),R(d[26]),R(d[27]),R(d[28]),R(d[29]),R(d[30]),R(d[31]), \
  R(d[32]),R(d[33]),R(d[34]),R(d[35]),R(d[36]),R(d[37]),R(d[38]),R(d[39]), \
  R(d[40]),R(d[41]),R(d[42]),R(d[43]),R(d[44]),R(d[45]),R(d[46]),R(d[47]), \
  R(d[48]),R(d[49]),R(d[50]),R(d[51]),R(d[52]),R(d[53]),R(d[54]),R(d[55]), \
  R(d[56]),R(d[57]),R(d[58]),R(d[59]),R(d[60]),R(d[61]),R(d[62]),R(d[63]), \
  R(d[64]),R(d[65]),R(d[66]),R(d[67]),R(d[68]),R(d[69]),R(d[70]),R(d[71]), \
  R(d[72]),R(d[73]),R(d[74]),R(d[75]),R(d[76]),R(d[77]),R(d[78]),R(d[79]), \
  R(d[80]),R(d[81]),R(d[82]),R(d[83]),R(d[84]),R(d[85]),R(d[86]),R(d[87]), \
  R(d[88]),R(d[89]),R(d[90]),R(d[91]),R(d[92]),R(d[93]),R(d[94]),R(d[95]), \
  R(d[96]),R(d[97]),R(d[98]),R(d[99]),R(d[100]),R(d[101]),R(d[102]),R(d[103]), \
  R(d[104]),R(d[105]),R(d[106]),R(d[107]),R(d[108]),R(d[109]),R(d[110]),R(d[111]), \
  R(d[112]),R(d[113]),R(d[114]),R(d[115]),R(d[116]),R(d[117]),R(d[118]),R(d[119]), \
  R(d[120]),R(d[121]),R(d[122]),R(d[123]),R(d[124]),R(d[125]),R(d[126]),R(d[127])

template <int OFFA, int OFFB, int SD>
R8_DEVI void mmaE8_256(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n"
                 "add.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
                 "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
                 "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 " R8_REGS ", da, db, 0, 1, 1;\n}\n"
                 : R8_OUTS("=f")
                 : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n"
                 "add.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
                 "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
                 "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 " R8_REGS ", da, db, 1, 1, 1;\n}\n"
                 : R8_OUTS("+f")
                 : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#undef R8_OUTS
#undef R8_REGS

template <int... I>
R8_DEVI void chainE8_256_(float (&acc)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi,
                          std::integer_sequence<int, I...>) {
  (mmaE8_256<(I >> 2) * 16384 + (I & 3) * 32, (I >> 2) * 32768 + (I & 3) * 32, I == 0 ? 0 : 1>(
       acc, alo, ahi, blo, bhi), ...);
}
R8_DEVI void chainE8_256(float (&acc)[128], uint64_t da, uint64_t db) {
  chainE8_256_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32),
               std::make_integer_sequence<int, 8>{});
}
#undef R8_DEVI
#endif

#if LF_AF2_ROW_FP8
// =================================================================================================
// Kernel 1: rowQkvgE8F32K (W-resident FP32-accum E4M3 -> Q8 / K8 / V16 / G8)
// =================================================================================================
struct LayQkvg {
  static constexpr int BM = 128, BN = 256, NTHR = 384;
  static constexpr int W_BYTES = 256 * 256;          // 65,536 B (2 slabs of [256][128] e4m3)
  static constexpr int X_SLOT = 32768;               // 32,768 B (2 slabs of [128][128] e4m3)
  static constexpr int STG8_LD = 272;                // 16B-aligned, bank-conflict-free (68 % 32 == 4)
  static constexpr int STG16_LD = 528;               // 16B-aligned, bank-conflict-free (132 % 32 == 4)
  static constexpr int STG_WARP = 16 * STG8_LD;      // 4,352 B (>= 8 * STG16_LD = 4,224 B)
  static constexpr int O_X = W_BYTES;
  static constexpr int O_STG = O_X + 2 * X_SLOT;
  static constexpr int O_B = O_STG + 8 * STG_WARP;
  static constexpr int O_BAR = O_B + BN * 4;
  static constexpr int SMEM = O_BAR + 128;
};
static_assert(LayQkvg::SMEM <= 232448 && LayQkvg::BM == 128 && LayQkvg::STG16_LD == 528, "rowQkvgE8F32K shared memory");
static_assert(LayQkvg::O_X % 1024 == 0 && LayQkvg::O_STG % 16 == 0 && LayQkvg::O_BAR % 8 == 0, "align");

__global__ void __launch_bounds__(LayQkvg::NTHR, 1) rowQkvgE8F32K(const __grid_constant__ QkvgParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayQkvg;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem + L::O_X;
  uint8_t* sStg = smem + L::O_STG;
  float* sGb = reinterpret_cast<float*>(smem + L::O_B);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::O_BAR);
  uint64_t *wReady = bars, *full = bars + 1, *empty = bars + 3;

  const int tid = threadIdx.x;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int colGrp = (int)blockIdx.x & 3, cta = (int)blockIdx.x >> 2, n0 = colGrp * L::BN;
  const int iters = (p.tiles - cta + p.ctasPerGrp - 1) / p.ctasPerGrp;

  if (colGrp == 3 && tid < L::BN) sGb[tid] = p.gb ? (p.gb[tid] * p.gbScale) : 0.f;
  if (tid == 0) {
    barInit(wReady, 1);
    for (int s = 0; s < 2; ++s) { barInit(full + s, 1); barInit(empty + s, 2); }
    barInitFence();
    asm volatile("prefetch.tensormap [%0];\nprefetch.tensormap [%1];\n" :: "l"(&p.mx), "l"(&p.mw) : "memory");
    barExpect(wReady, L::W_BYTES);
    tma3(su(smem),         &p.mw, wReady, 0,   n0);
    tma3(su(smem) + 32768, &p.mw, wReady, 128, n0);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<40>();
    if (tid == 0) {
      const uint32_t sXu = su(sX);
      for (int t = 0; t < iters; ++t) {
        const int slot = t & 1, epoch = t >> 1;
        if (t >= 2) barWait(empty + slot, (epoch - 1) & 1);
#if LF_AF2_EXACT_HALVELAST
        const int tile = cta + t * p.ctasPerGrp;
        const int row0 = (p.half0 && tile >= p.half0)
            ? (p.half0 + ((tile - p.half0) >> 1)) * L::BM + ((tile - p.half0) & 1) * 64
            : tile * L::BM;
#else
        const int row0 = (cta + t * p.ctasPerGrp) * L::BM;
#endif
        barExpect(full + slot, L::X_SLOT);
        tma3(sXu + slot * L::X_SLOT,         &p.mx, full + slot, 0,   row0);
        tma3(sXu + slot * L::X_SLOT + 16384, &p.mx, full + slot, 128, row0);
      }
    }
    __syncwarp();
    return;
  }

  regsInc<232>();
  const int cw = wg - 1, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const uint32_t sXu = su(sX);
  const uint64_t dw = desc128(su(smem));
  uint8_t* wStg = sStg + (cw * 4 + wiw) * L::STG_WARP;
  const float sc = (colGrp == 0) ? p.sQ : (colGrp == 1) ? p.sK : (colGrp == 2) ? p.sV : p.sG;
  const size_t dstOff = (colGrp == 0) ? 0u : (colGrp == 1) ? 512u : (colGrp == 2) ? 1024u : 1536u;

  barWait(wReady, 0);
#if LF_AF2_EXACT_HALVELAST
  const bool idle = cw && p.half0 && iters > 0 && (cta + (iters - 1) * p.ctasPerGrp) >= p.half0;
  const int mine = iters - (idle ? 1 : 0);
  for (int t = 0; t < mine; ++t) {
#else
  for (int t = 0; t < iters; ++t) {
#endif
    const int slot = t & 1, ph = (t >> 1) & 1;
    float acc[128];
    barWait(full + slot, ph);
    const uint64_t dx = desc128(sXu + slot * L::X_SLOT + cw * 8192);
    wgFence();
    chainE8_256(acc, dx, dw);
    wgCommit();
    wgWait0();
    fence128(acc);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(cw + 1) : "memory");
    if ((tid & 127) == 0) barArrive(empty + slot);

#if LF_AF2_EXACT_HALVELAST
    const int tile = cta + t * p.ctasPerGrp;
    const long long row0 = (p.half0 && tile >= p.half0)
        ? (long long)(p.half0 + ((tile - p.half0) >> 1)) * L::BM + ((tile - p.half0) & 1) * 64
        : (long long)tile * L::BM;
    const long long rowBase = row0 + cw * 64 + wiw * 16;
#else
    const long long rowBase = (long long)(cta + t * p.ctasPerGrp) * L::BM + cw * 64 + wiw * 16;
#endif
    if (colGrp == 2) {
      // V16: 16-bit half [16 rows x 256 cols] in 2 passes of 8 rows, 512B coalesced STG.E.128!
      const int c16 = lane * 16;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
        for (int cc = 0; cc < 32; ++cc) {
          const int col = 8 * cc + 2 * q;
          *reinterpret_cast<uint32_t*>(wStg + g * L::STG16_LD + col * 2) =
              packH(acc[4 * cc + 2 * hh] * sc, acc[4 * cc + 2 * hh + 1] * sc);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const long long gr = rowBase + 8 * hh + r;
          if (gr < p.rows)
            *reinterpret_cast<uint4*>(p.y + (size_t)gr * 2048 + 1024 + c16) =
                *reinterpret_cast<const uint4*>(wStg + r * L::STG16_LD + c16);
        }
        __syncwarp();
      }
    } else {
      // Q8 / K8 / G8: E4M3 [16 rows x 256 cols] in 1 pass, 256B coalesced STG.E.128!
#pragma unroll
      for (int cc = 0; cc < 32; ++cc) {
        const int col = 8 * cc + 2 * q;
        float b0 = 0.f, b1 = 0.f;
        if (colGrp == 3) {
          const float2 bv = *reinterpret_cast<const float2*>(sGb + col);
          b0 = bv.x; b1 = bv.y;
        }
        *reinterpret_cast<uint16_t*>(wStg + g * L::STG8_LD + col) =
            (uint16_t)e8x2(fmaf(acc[4 * cc + 0], sc, b0), fmaf(acc[4 * cc + 1], sc, b1));
        *reinterpret_cast<uint16_t*>(wStg + (g + 8) * L::STG8_LD + col) =
            (uint16_t)e8x2(fmaf(acc[4 * cc + 2], sc, b0), fmaf(acc[4 * cc + 3], sc, b1));
      }
      __syncwarp();
      const int sr = lane >> 4, sc16 = (lane & 15) * 16;
#pragma unroll
      for (int r2 = 0; r2 < 16; r2 += 2) {
        const long long gr = rowBase + r2 + sr;
        if (gr < p.rows)
          *reinterpret_cast<uint4*>(p.y + (size_t)gr * 2048 + dstOff + sc16) =
              *reinterpret_cast<const uint4*>(wStg + (r2 + sr) * L::STG8_LD + sc16);
      }
      __syncwarp();
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

#endif  // LF_AF2_ROW_FP8

// =================================================================================================
// Kernel 2: outLn90E8F32K (W-resident double-buffered FP32-accum E4M3 O8 * W8^T + msa + exact 2-pass LN)
// =================================================================================================
struct LayOutLn {
  static constexpr int C = 256, BM = 128, NCWG = 2, NTHR = 384;
  static constexpr int W_BYTES = C * C;              // 65,536 B (2 slabs of [256][128] e4m3)
  static constexpr int O_SLOT = BM * C;              // 32,768 B (2 slabs of [128][128] e4m3)
  static constexpr int LDV = C + 8;                  // 264 bf16/row (bank-conflict-free)
  static constexpr int V_WG = 32 * LDV * 2;          // 16,896 B per WG (4 warps x 8 rows)
  static constexpr int O_O = W_BYTES;
  static constexpr int O_V = O_O + 2 * O_SLOT;
  static constexpr int O_B = O_V + NCWG * V_WG;
  static constexpr int O_BAR = O_B + C * 4;
  static constexpr int SMEM = O_BAR + 128;
};
static_assert(LayOutLn::SMEM <= 232448, "outLn90E8F32K shared memory");

template <int TRANS_MODE = 0>
__global__ void __launch_bounds__(LayOutLn::NTHR, 1) outLn90E8F32K(const __grid_constant__ OutLnParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayOutLn;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sO = smem + L::O_O;
  __nv_bfloat16* sV = reinterpret_cast<__nv_bfloat16*>(smem + L::O_V);
  float* sB = reinterpret_cast<float*>(smem + L::O_B);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::O_BAR);
  uint64_t *wRes = bars, *oFull = bars + 1, *oEmpty = bars + 3;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;

  if (tid < L::C) sB[tid] = p.bias[tid];
  if (tid == 0) {
    barInit(wRes, 1);
    for (int s = 0; s < 2; ++s) { barInit(oFull + s, 1); barInit(oEmpty + s, L::NCWG); }
    barInitFence();
    asm volatile("prefetch.tensormap [%0];\nprefetch.tensormap [%1];\n" :: "l"(&p.tm_o), "l"(&p.tm_w) : "memory");
    barExpect(wRes, L::W_BYTES);
    tma3(su(sW),         &p.tm_w, wRes, 0,   0);
    tma3(su(sW) + 32768, &p.tm_w, wRes, 128, 0);
  }
  __syncthreads();

  if (wg == 0) {
    regsDec<40>();
    if (warp == 0 && lane == 0) {
      const uint32_t sOu = su(sO);
      for (int t = 0; t < nIter; ++t) {
        const int slot = t & 1, epoch = t >> 1;
        if (t >= 2) barWait(oEmpty + slot, (epoch - 1) & 1);
#if LF_AF2_EXACT_HALVELAST
        const int tile = (int)blockIdx.x + t * (int)gridDim.x;
        const int row0 = (p.half0 && tile >= p.half0)
            ? (p.half0 + ((tile - p.half0) >> 1)) * L::BM + ((tile - p.half0) & 1) * 64
            : tile * L::BM;
#else
        const int row0 = ((int)blockIdx.x + t * (int)gridDim.x) * L::BM;
#endif
        barExpect(oFull + slot, L::O_SLOT);
        tma3(sOu + slot * L::O_SLOT,         &p.tm_o, oFull + slot, 0,   row0);
        tma3(sOu + slot * L::O_SLOT + 16384, &p.tm_o, oFull + slot, 128, row0);
      }
    }
    __syncwarp();
    return;
  }

  regsInc<232>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sOu = su(sO);
  const uint64_t dwb = desc128(su(sW));
  __nv_bfloat16* Vw = sV + (cw * 4 + wiw) * 8 * L::LDV;
  const int c0 = lane * 8;

  // Hoist this lane's LN scale/offset once per CTA
  float sc[8], of[8];
  *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(p.lnS + c0));
  *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(p.lnS + c0 + 4));
  *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(p.lnO + c0));
  *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(p.lnO + c0 + 4));

  barWait(wRes, 0);
#if LF_AF2_EXACT_HALVELAST
  const bool idle = cw && p.half0 && nIter > 0 && ((int)blockIdx.x + (nIter - 1) * (int)gridDim.x) >= p.half0;
  const int mine = nIter - (idle ? 1 : 0);
  for (int t = 0; t < mine; ++t) {
    const int slot = t & 1, ph = (t >> 1) & 1;
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    const long long row0 = (p.half0 && tile >= p.half0)
        ? (long long)(p.half0 + ((tile - p.half0) >> 1)) * L::BM + ((tile - p.half0) & 1) * 64
        : (long long)tile * L::BM;
    const long long rowBase = row0 + 64 * cw + 16 * wiw;
#else
  for (int t = 0; t < nIter; ++t) {
    const int slot = t & 1, ph = (t >> 1) & 1;
    const long long rowBase = ((long long)blockIdx.x + (long long)t * gridDim.x) * L::BM + 64 * cw + 16 * wiw;
#endif
    float out[128];
    barWait(oFull + slot, ph);
    const uint64_t doa = desc128(sOu + slot * L::O_SLOT + (uint32_t)(cw * 8192));
    wgFence();
    chainE8_256(out, doa, dwb);
    wgCommit();
    // Prefetch h=0 residual rows of msa into warp-private Vw while chainE8_256 executes
#pragma unroll
    for (int r8 = 0; r8 < 8; ++r8) {
      const long long row = rowBase + r8;
      if (row < p.rows) cpAsync16(Vw + r8 * L::LDV + c0, p.msa + (size_t)row * L::C + c0);
      else *reinterpret_cast<uint4*>(Vw + r8 * L::LDV + c0) = make_uint4(0, 0, 0, 0);
    }
    cpAsyncCommit();
    wgWait0();
    fence128(out);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (wiw == 0 && lane == 0) barArrive(oEmpty + slot);

    int sr = 0, lr = 0;
    if constexpr (TRANS_MODE == 1) {
      const int r0 = (int)rowBase;
      sr = r0 / p.L;
      lr = r0 - sr * p.L;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (h == 1 && rowBase + 8 >= p.rows) break;
      cpAsyncWait0();
      __syncwarp();
#pragma unroll
      for (int cc = 0; cc < 32; ++cc) {
        const int col = 8 * cc + 2 * q;
        const float2 bf = *reinterpret_cast<const float2*>(sB + col);
        __nv_bfloat162* vp = reinterpret_cast<__nv_bfloat162*>(Vw + g * L::LDV + col);
        const float2 rf = __bfloat1622float2(*vp);
        const float a = fmaf(out[4 * cc + 2 * h],     p.outScale, bf.x) + rf.x;
        const float b = fmaf(out[4 * cc + 2 * h + 1], p.outScale, bf.y) + rf.y;
        *vp = __floats2bfloat162_rn(a, b);
      }
      __syncwarp();
      uint4 mv[8];
#pragma unroll
      for (int r8 = 0; r8 < 8; ++r8)
        mv[r8] = *reinterpret_cast<const uint4*>(Vw + r8 * L::LDV + c0);
      if (h == 0 && rowBase + 8 < p.rows) {
        __syncwarp();
#pragma unroll
        for (int r8 = 0; r8 < 8; ++r8) {
          const long long row1 = rowBase + 8 + r8;
          if (row1 < p.rows) cpAsync16(Vw + r8 * L::LDV + c0, p.msa + (size_t)row1 * L::C + c0);
          else *reinterpret_cast<uint4*>(Vw + r8 * L::LDV + c0) = make_uint4(0, 0, 0, 0);
        }
        cpAsyncCommit();
      }
#pragma unroll
      for (int r8 = 0; r8 < 8; ++r8) {
        const long long row = rowBase + 8 * h + r8;
        if (row >= p.rows) break;
        const uint4 ob = mv[r8];
        *reinterpret_cast<uint4*>(p.msa + (size_t)row * L::C + c0) = ob;
        float v[8];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&ob);
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(bp[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) s += v[e];
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / 256.f);
        float q2 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q2 += d * d; }
        for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(~0u, q2, o);
        const float inv = rsqrtf(q2 * (1.f / 256.f) + 1e-5f);
        const float k0 = (v[0] - mean) * inv * sc[0] + of[0], k1 = (v[1] - mean) * inv * sc[1] + of[1];
        const float k2 = (v[2] - mean) * inv * sc[2] + of[2], k3 = (v[3] - mean) * inv * sc[3] + of[3];
        const float k4 = (v[4] - mean) * inv * sc[4] + of[4], k5 = (v[5] - mean) * inv * sc[5] + of[5];
        const float k6 = (v[6] - mean) * inv * sc[6] + of[6], k7 = (v[7] - mean) * inv * sc[7] + of[7];
        const uint32_t p0 = e8x2(k0 * 16.f, k1 * 16.f) | (e8x2(k2 * 16.f, k3 * 16.f) << 16);
        const uint32_t p1 = e8x2(k4 * 16.f, k5 * 16.f) | (e8x2(k6 * 16.f, k7 * 16.f) << 16);
        if constexpr (TRANS_MODE == 1) {
          const size_t dstRow = (size_t)lr * (size_t)p.N + (size_t)sr;
          if (++lr == p.L) { lr = 0; ++sr; }
          asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
                       :: "l"(p.xn + dstRow * L::C + c0), "r"(p0), "r"(p1) : "memory");
        } else {
          *reinterpret_cast<uint2*>(p.xn + (size_t)row * L::C + c0) = make_uint2(p0, p1);
        }
      }
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

template <class K>
bool enableKernel(K kern, size_t bytes) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, kern) != cudaSuccess) return false;
  if (a.binaryVersion != 90 || a.numRegs * 384 < 128 * 40 + 256 * 232) return false;
  return cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess;
}

}  // namespace

bool tu_outLnReady(cudaStream_t stream) {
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
    ok = enableKernel(outLn90E8F32K<0>, LayOutLn::SMEM);
#if LF_AF2_ROW_FP8 && LF_AF2_COL_FP8
    ok = ok && enableKernel(outLn90E8F32K<1>, LayOutLn::SMEM);
#endif
  }
  return devices.emplace(dev, ok).first->second;
}

bool tu_ready(cudaStream_t stream) {
#if LF_AF2_ROW_FP8
  static thread_local std::map<int, bool> devices;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  auto it = devices.find(dev);
  if (it != devices.end()) return it->second;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return false;
  int major = 0, minor = 0, sms = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return false;
  bool ok = false;
  if (major == 9 && minor == 0 && sms >= 4)
    ok = enableKernel(rowQkvgE8F32K, LayQkvg::SMEM) && tu_outLnReady(stream);
  return devices.emplace(dev, ok).first->second;
#else
  (void)stream;
  return false;
#endif
}

void tu_launchRowQkvgE8F32(const QkvgParams* p, int grid, cudaStream_t stream) {
#if LF_AF2_ROW_FP8
  rowQkvgE8F32K<<<(unsigned)grid, LayQkvg::NTHR, LayQkvg::SMEM, stream>>>(*p);
#else
  (void)p; (void)grid; (void)stream;
#endif
}

void tu_launchOutLn90E8F32(const OutLnParams* p, int grid, cudaStream_t stream) {
#if LF_AF2_ROW_FP8 && LF_AF2_COL_FP8
  if (p->transMode == 1) {
    outLn90E8F32K<1><<<(unsigned)grid, LayOutLn::NTHR, LayOutLn::SMEM, stream>>>(*p);
    return;
  }
#endif
  outLn90E8F32K<0><<<(unsigned)grid, LayOutLn::NTHR, LayOutLn::SMEM, stream>>>(*p);
}

#else
bool tu_ready(cudaStream_t) { return false; }
bool tu_outLnReady(cudaStream_t) { return false; }
void tu_launchRowQkvgE8F32(const QkvgParams*, int, cudaStream_t) {}
void tu_launchOutLn90E8F32(const OutLnParams*, int, cudaStream_t) {}
#endif
}  // namespace rowfp8_90
