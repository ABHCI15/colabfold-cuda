// The denoiser's FP8 output and down projections on Hopper: C = X @ W^T, X [M][K] and W [768][K] e4m3, C [M][768] f16, f32 sums.
// From WARP's opus-55-opt-h100 (e149e7ab, fp8ZeroYTileK and its launchers), one kernel for every tile shape.
//
// W's output rows are packed permuted inside each 32 (zy8SrcRow, denoisegemm90.cuh), so the eight columns a lane of a quad holds in its wgmma registers
// are eight neighbours in memory: the epilogue is one 16-byte store a group, no shuffles, no shared memory. The weights are read
// before the wait on the kernel ahead, and a stage is handed back by its own barrier instead of a block-wide sync.
// Same products in the same order as the K-major forms in denoisegemm90.cuh: the same bytes.
//
// Included by denoisegemm90_tu.cu only (the launchers use that unit's stream).
#pragma once
namespace zy8 {
using namespace dgemm90;

struct P {
  CUtensorMap tmX, tmW;
  half* out;
  const uint8_t* warm;   // a byte of the weights, read ahead of the wait: this kernel's first global access is otherwise its last step
  int M, N, nFast;
  float alpha;
  const float *xSc, *wSc;   // SC: a scale a row of X (the kernel ahead writes it) and one a column of W, in place of alpha
};

// How many pieces of the weight are on their way before the kernel ahead has finished (they do not depend on it)
#ifndef LF_ZY_PRE_W
#define LF_ZY_PRE_W 1      // 0: two for the 64-row tile and one for the others, as before
#endif
template <int NW, int ST, bool QKV>
struct ZyPre {
  static constexpr int V = !LF_ZY_PRE_W ? (NW == 1 ? 2 : 1) : NW == 1 ? (ST < 4 ? ST : 4) : NW == 2 && QKV ? 2 : 1;
};
template <int NW, int BN, int ST, int K, bool SC>
__global__ void __launch_bounds__(128 * NW, 1) outK(const __grid_constant__ P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BN == 64 || BN == 96 || BN == 192 || BN == 256, "zy8 BN");
  constexpr int BM = 64 * NW, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB, CH = K / BK, PRE = ZyPre<NW, ST, false>::V;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)(p.nFast ? blockIdx.y : blockIdx.x) * BM, n0 = (int)(p.nFast ? blockIdx.x : blockIdx.y) * BN;
  constexpr int HB = BN > 128 ? BN / 2 : BN, HA = BM > 128 ? BM / 2 : BM;          // rows of one TMA box
  auto loadB = [&](int s, int ch) {
    tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
    if constexpr (HB < BN) tma_load_2d(sB + s * BB + HB * BK, &p.tmW, bars + s, ch * BK, n0 + HB);
  };
  auto loadA = [&](int s, int ch) {
    tma_load_2d(sA + s * AB, &p.tmX, bars + s, ch * BK, m0);
    if constexpr (HA < BM) tma_load_2d(sA + s * AB + HA * BK, &p.tmX, bars + s, ch * BK, m0 + HA);
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    if constexpr (NW > 1) {
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(bars + ST + s, 4 * NW);
    }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE; ++s) { mbar_expect(bars + s, SB); loadB(s, s); }
  }
  static_assert((NW > 1 ? 2 : 1) * ST * 8 <= 96, "zy8 spare word");
  float* sSc = reinterpret_cast<float*>(sm + ST * SB + 128);
  if constexpr (SC) { for (int i = tid; i < BN; i += 128 * NW) sSc[i] = __ldg(p.wSc + n0 + i); }
  if (tid == 128 * NW - 1) {                       // the constant bank's epilogue lines, fetched while the kernel ahead still runs
    uint32_t w, t = (uint32_t)p.M;
    asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w) : "l"(p.warm) : "memory");
    t ^= w;
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 96)), "r"(t) : "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE; ++s) loadA(s, s);
#pragma unroll
    for (int s = PRE; s < ST; ++s)
      if (s < CH) { mbar_expect(bars + s, SB); loadB(s, s); loadA(s, s); }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK)), dB0 = desc_sw128(smem_u32(sB));
  constexpr bool TWO = BN == 256;                  // two n128 products: a 256-column one leaves too few registers
  float acc[TWO ? 64 : BN / 2], acc1[TWO ? 64 : 1];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (BN == 64) {
      wgmma_fp8_n64<SD>(acc, dA, dB);             wgmma_fp8_n64<1>(acc, dA + 2ull, dB + 2ull);
      wgmma_fp8_n64<1>(acc, dA + 4ull, dB + 4ull); wgmma_fp8_n64<1>(acc, dA + 6ull, dB + 6ull);
    } else if constexpr (BN == 96) {
      wgmma_fp8_n96<SD>(acc, dA, dB);             wgmma_fp8_n96<1>(acc, dA + 2ull, dB + 2ull);
      wgmma_fp8_n96<1>(acc, dA + 4ull, dB + 4ull); wgmma_fp8_n96<1>(acc, dA + 6ull, dB + 6ull);
    } else if constexpr (BN == 192) {
      wgmma_fp8_n192<SD>(acc, dA, dB);             wgmma_fp8_n192<1>(acc, dA + 2ull, dB + 2ull);
      wgmma_fp8_n192<1>(acc, dA + 4ull, dB + 4ull); wgmma_fp8_n192<1>(acc, dA + 6ull, dB + 6ull);
    } else {
      const uint64_t dB1 = dB + (uint64_t)((128u * BK) >> 4);
      wgmma_fp8_n128<SD>(acc, dA, dB);             wgmma_fp8_n128<SD>(acc1, dA, dB1);
      wgmma_fp8_n128<1>(acc, dA + 2ull, dB + 2ull); wgmma_fp8_n128<1>(acc1, dA + 2ull, dB1 + 2ull);
      wgmma_fp8_n128<1>(acc, dA + 4ull, dB + 4ull); wgmma_fp8_n128<1>(acc1, dA + 4ull, dB1 + 4ull);
      wgmma_fp8_n128<1>(acc, dA + 6ull, dB + 6ull); wgmma_fp8_n128<1>(acc1, dA + 6ull, dB1 + 6ull);
    }
    wgmma_commit();
  };
  mbar_wait(bars, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto step = [&](int ch) {
    const int cur = ch % ST, old = ch - 1, nxt = old + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{}, dA0 + (uint64_t)(cur * (AB >> 4)), dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxt < CH) {
      const int rs = old % ST;
      wgmma_wait<1>();                             // this warpgroup is done with stage rs
      if constexpr (NW > 1) { if (lane == 0) mbar_arrive_cta(bars + ST + rs); }
      if (tid == 0) {
        if constexpr (NW > 1) mbar_wait(bars + ST + rs, (uint32_t)(old / ST) & 1u);
        mbar_expect(bars + rs, SB);
        loadB(rs, nxt);
        loadA(rs, nxt);
      }
    }
  };
  if constexpr (CH <= 6) {
#pragma unroll
    for (int ch = 1; ch < CH; ++ch) step(ch);
  } else {
#pragma unroll 4
    for (int ch = 1; ch < CH; ++ch) step(ch);
  }
  wgmma_wait<0>();

  const float al = p.alpha;
  const int g = lane >> 2, tig = lane & 3, r0 = m0 + wg * 64 + wiw * 16 + g;
  auto store = [&](const float* a, half* dst, int o, const float* sc, float sx) {
#pragma unroll
    for (int gg = 0; gg < (TWO ? 4 : BN / 32); ++gg) {
      const int b = gg * 16 + o;
      if constexpr (SC) {
        const float4 w0 = *reinterpret_cast<const float4*>(sc + gg * 32), w1 = *reinterpret_cast<const float4*>(sc + gg * 32 + 4);
        *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(pack_h2(a[b] * (w0.x * sx), a[b + 1] * (w0.y * sx)),
                                                              pack_h2(a[b + 4] * (w0.z * sx), a[b + 5] * (w0.w * sx)),
                                                              pack_h2(a[b + 8] * (w1.x * sx), a[b + 9] * (w1.y * sx)),
                                                              pack_h2(a[b + 12] * (w1.z * sx), a[b + 13] * (w1.w * sx)));
      } else
      *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(pack_h2(a[b] * al, a[b + 1] * al), pack_h2(a[b + 4] * al, a[b + 5] * al),
                                                            pack_h2(a[b + 8] * al, a[b + 9] * al), pack_h2(a[b + 12] * al, a[b + 13] * al));
    }
  };
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = r0 + 8 * side;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      const float sx = SC ? (p.xSc ? p.xSc[row] : p.alpha) : 0.f;
      store(acc, dst, 2 * side, sSc + tig * 8, sx);
      if constexpr (TWO) store(acc1, dst + 128, 2 * side, sSc + 128 + tig * 8, sx);
    }
  }
#endif
}

template <int NW, int BN, int ST, int K, bool SC = false>
inline void launch(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, int N = 768, const float* xSc = nullptr, const float* wSc = nullptr) {
  constexpr int BM = 64 * NW, smem = ST * (BM + BN) * 128 + 128 + (SC ? BN * 4 : 0);
  static_assert(smem <= 232448, "zy8 smem");
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(outK<NW, BN, ST, K, SC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, 128, BM > 128 ? BM / 2 : BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, 128, BN > 128 ? BN / 2 : BN);
  p.out = out; p.warm = w8; p.M = M; p.N = N; p.alpha = alpha; p.xSc = xSc; p.wSc = wSc;
  const unsigned mt = (unsigned)((M + BM - 1) / BM), nt = (unsigned)(N / BN);
  p.nFast = !SC && M > N && (nt & 1u);
  if (p.nFast) pdlLaunch(outK<NW, BN, ST, K, SC>, dim3(nt, mt), dim3(128 * NW), smem, p);
  else clusterLaunch2D(outK<NW, BN, ST, K, SC>, dim3(mt, nt), dim3(128 * NW), smem, 1, (nt & 1u) ? 1 : 2, true, p);
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void xa_bar_sync(int id, int n) { __syncwarp(); asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void xa_bar_arrive(int id, int n) { __syncwarp(); asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
#endif

// Weight-resident 192-column FP8 ZeroY QKV+G projection (K=768, N=3072, exact per-row xSc * per-col wSc -> FP16).
// 16 strips x (sms/16) CTAs (128 CTAs on 132-SM H100), 144 KiB resident sW + 48 KiB shared 6-slot sX ring + 768 B sSc + 240 B mbarriers
// = 197,632 B (193.0 KiB, preserving PDL co-residency). Whole-unit turns across 3 consumer WGs hide the ZeroY STG.128 epilogue.
// Same FP8 WGMMA products, K-chunk order, and FP32 scale rounding as zy8::outK / qkvAllE8_144WsPersistK: 0-ULP bit-identical.
__global__ void __launch_bounds__(512, 1) qkvAllE8WResZyK(const __grid_constant__ P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BN = 192, BK = 128, NCH = 6;
  constexpr int BB = BN * BK, XB = 64 * BK;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sX = sm + NCH * BB;
  float* sSc = reinterpret_cast<float*>(sX + NCH * XB);
  uint64_t* wfull = reinterpret_cast<uint64_t*>(sSc + BN);
  uint64_t* xfull = wfull + NCH;
  uint64_t* xempty = xfull + NCH;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int col = (int)blockIdx.x & 15, sj = (int)blockIdx.x >> 4, per = (int)gridDim.x >> 4;
  const int n0 = col * BN, U = (p.M + 63) >> 6, ring = 3 * per;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < NCH; ++s) { mbar_init(wfull + s, 1); }
#pragma unroll
    for (int s = 0; s < NCH; ++s) {
      mbar_init(xfull + s, 1);
      mbar_init(xempty + s, 1);
      mbar_init(xempty + NCH + s, 1);
      mbar_init(xempty + 2 * NCH + s, 1);
    }
    fence_barrier_init();
  }
  if (tid < BN) sSc[tid] = __ldg(p.wSc + n0 + tid);
  __syncthreads();

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (lane != 0 || wiw == 3) return;
    const int w = wiw;
    const bool any = sj < U;
    const int u0 = sj + w * per;
    if (any) {
      mbar_expect(wfull + w, BB);
      tma_load_2d(sW + w * BB, &p.tmW, wfull + w, w * BK, n0);
    }
    PDL_WAIT();
    if (w == 0) { PDL_TRIGGER(); }
    if (any && w != 0) {
      mbar_expect(wfull + w + 3, BB);
      tma_load_2d(sW + (w + 3) * BB, &p.tmW, wfull + w + 3, (w + 3) * BK, n0);
    }
    uint64_t* xeP = xempty + NCH * (w == 0 ? 2 : w - 1);
    int rk = 0;
    for (int u = u0; u < U; u += ring, ++rk) {
      const int r0 = 64 * u;
#pragma unroll
      for (int ch = 0; ch < NCH; ++ch) {
        if (w == 0 && ch == 2 && rk == 0) {
          mbar_expect(wfull + 3, BB);
          tma_load_2d(sW + 3 * BB, &p.tmW, wfull + 3, 3 * BK, n0);
        }
        if (w != 0)      { mbar_wait(xeP + ch, (uint32_t)rk & 1u); }
        else if (rk > 0) { mbar_wait(xeP + ch, (uint32_t)(rk - 1) & 1u); }
        mbar_expect(xfull + ch, XB);
        tma_load_2d(sX + ch * XB, &p.tmX, xfull + ch, ch * BK, r0);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
  if (sj + wg * per >= U) return;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  uint64_t* xeM = xempty + NCH * wg;
  int turn = wg;
  const int myBar = 1 + wg;
  const bool rel = (wiw == 0 && lane == 0);
  if (wg != 0) xa_bar_sync(myBar, 256);
  for (int ub = sj; ub + wg * per < U; ub += ring, turn += 3) {
    const int na = 1 + (ub + per < U ? 1 : 0) + (ub + 2 * per < U ? 1 : 0);
    const bool lastWg = (wg + 1 == na);
    const bool hasNext = (ub + wg * per + ring) < U;
    const bool next0 = (ub + ring) < U;
    const int nxtBar = 1 + (lastWg ? 0 : wg + 1);
    const int un = ub + wg * per;
    float acc[96];
    auto runChunk = [&](auto tag) {
      constexpr int CH = decltype(tag)::value;
      if (ub == sj) mbar_wait(wfull + CH, 0u);
      mbar_wait(xfull + CH, (uint32_t)turn & 1u);
      const uint64_t da = desc_sw128(sX_u + (uint32_t)(CH * XB)), db = desc_sw128(sW_u + (uint32_t)(CH * BB));
      wgmma_fence();
      if constexpr (CH == 0) { wgmma_fp8_n192<0>(acc, da, db); }
      else                   { wgmma_fp8_n192<1>(acc, da, db); }
      wgmma_fp8_n192<1>(acc, da + 2ull, db + 2ull);
      wgmma_fp8_n192<1>(acc, da + 4ull, db + 4ull);
      wgmma_fp8_n192<1>(acc, da + 6ull, db + 6ull);
      wgmma_commit();
    };
    runChunk(std::integral_constant<int, 0>{});
    if (ub == sj) PDL_WAIT();
    const int r0 = 64 * un + wiw * 16 + g, r1 = r0 + 8;
    const float sx0 = (r0 < p.M) ? (p.xSc ? p.xSc[r0] : p.alpha) : 0.f;
    const float sx1 = (r1 < p.M) ? (p.xSc ? p.xSc[r1] : p.alpha) : 0.f;
    runChunk(std::integral_constant<int, 1>{});
    wgmma_wait<1>();
    if (rel) mbar_arrive_cta(xeM + 0);
    runChunk(std::integral_constant<int, 2>{});
    wgmma_wait<1>();
    if (rel) mbar_arrive_cta(xeM + 1);
    runChunk(std::integral_constant<int, 3>{});
    wgmma_wait<1>();
    if (rel) mbar_arrive_cta(xeM + 2);
    runChunk(std::integral_constant<int, 4>{});
    wgmma_wait<1>();
    if (rel) mbar_arrive_cta(xeM + 3);
    runChunk(std::integral_constant<int, 5>{});
    wgmma_wait<1>();
    if (rel) mbar_arrive_cta(xeM + 4);
    if (!lastWg || next0) xa_bar_arrive(nxtBar, 256);
    wgmma_wait<0>();
    if (rel) mbar_arrive_cta(xeM + 5);

    const float* sc = sSc + tig * 8;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int row = side ? r1 : r0;
      if (row < p.M) {
        const float sx = side ? sx1 : sx0;
        half* dst = p.out + (size_t)row * 3072 + n0 + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 6; ++gg) {
          const int b = gg * 16 + 2 * side;
          const float4 w0 = *reinterpret_cast<const float4*>(sc + gg * 32);
          const float4 w1 = *reinterpret_cast<const float4*>(sc + gg * 32 + 4);
          *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(
              pack_h2(acc[b] * (w0.x * sx),      acc[b + 1] * (w0.y * sx)),
              pack_h2(acc[b + 4] * (w0.z * sx),  acc[b + 5] * (w0.w * sx)),
              pack_h2(acc[b + 8] * (w1.x * sx),  acc[b + 9] * (w1.y * sx)),
              pack_h2(acc[b + 12] * (w1.z * sx), acc[b + 13] * (w1.w * sx)));
        }
      }
    }
    if (hasNext) xa_bar_sync(myBar, 256);
  }
#endif
}

inline void launchQkvWRes(const uint8_t* x8, const uint8_t* w8, const float* xSc, const float* wSc, half* out, int M, int sms) {
  constexpr int smem = 6 * 192 * 128 + 6 * 64 * 128 + 192 * 4 + 256;
  static_assert(smem == 197632 && smem <= 232448, "qkvAllE8WResZyK smem");
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(qkvAllE8WResZyK, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, 768, M, 768, 128, 64,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, 768, 3072, 768, 128, 192,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  p.out = out; p.M = M; p.N = 3072; p.alpha = 1.f / 16.f; p.xSc = xSc; p.wSc = wSc;
  const int per = sms / 16;
  pdlLaunch(qkvAllE8WResZyK, dim3((unsigned)(16 * per)), dim3(512), smem, p);
}

// The Q, K, V and G projection, [M][3072] in one launch, with a scale a row of X and one a column of W: the smallest tile that gives
// every tile its own SM (or weight-resident qkvAllE8WResZyK past one wave). The same bytes as qkvAllE8_144WsPersistK.
// (no xSc: every row of x at x16)
inline void runQkv(const uint8_t* x8, const uint8_t* w8, const float* xSc, const float* wSc, half* out, int M, int sms) {
  const int m64 = (M + 63) / 64, m128 = (M + 127) / 128, m192 = (M + 191) / 192, m256 = (M + 255) / 256;
  if (m256 * 16 > sms)       { launchQkvWRes(x8, w8, xSc, wSc, out, M, sms); return; }
  if (m64 * 32 <= sms)       launch<1, 96, 4, 768, true>(x8, w8, out, M, 1.f / 16.f, 3072, xSc, wSc);
  else if (m64 * 16 <= sms)  launch<1, 192, 4, 768, true>(x8, w8, out, M, 1.f / 16.f, 3072, xSc, wSc);
  else if (m128 * 16 <= sms) launch<2, 192, 4, 768, true>(x8, w8, out, M, 1.f / 16.f, 3072, xSc, wSc);
  else if (m192 * 16 <= sms) launch<3, 192, 4, 768, true>(x8, w8, out, M, 1.f / 16.f, 3072, xSc, wSc);
  else                       launch<4, 192, 4, 768, true>(x8, w8, out, M, 1.f / 16.f, 3072, xSc, wSc);
}

// SwiGLU as upswiglu90.cuh's sv and sv_h2 round it: x sigmoid(x) v, the sigmoid from a tanh
__device__ __forceinline__ float gluF(float x, float v) {
  const float h = 0.5f * x; float t;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(h));
  return fmaf(h, t, h) * v;
}
__device__ __forceinline__ uint32_t gluH2(uint32_t x2, uint32_t v2) {
  uint32_t h2, th, sl, r2;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h2) : "r"(x2), "r"(0x38003800u));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h2));
  asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sl) : "r"(h2), "r"(th));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r2) : "r"(sl), "r"(v2));
  return r2;
}

// The 16-bit Q, K, V and G projection in the same shape (WARP's f16Tile192ZeroYK and f16Tile192x256_3WgZeroYK, e149e7ab): X [M][768] and
// W [3072][768] f16, W's rows permuted inside each 32 (kMajor<true>), 64 of K a stage. HACC: f16 sums, else f32: in both the
// products and their order are those of f16CtK and launchF16ZeroY192, so the bytes are too.
// (GLU: the up-projection, x and gate columns 32 and 32 as upswiglu90's packUpW16CtK leaves them, SwiGLU on the way out, half as many columns)
template <int NW, int BN, int ST, bool HACC, int K = 768, bool GLU = false>
__global__ void __launch_bounds__(128 * NW, 1) qkv16K(const __grid_constant__ P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64 * NW, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB, CH = K / BK, PRE = ZyPre<NW, ST, true>::V;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN;
  constexpr int HB = BN > 128 ? BN / 2 : BN, HA = BM > 128 ? BM / 2 : BM;
  auto loadB = [&](int s, int ch) {
    tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
    if constexpr (HB < BN) tma_load_2d(sB + s * BB + HB * BK * 2, &p.tmW, bars + s, ch * BK, n0 + HB);
  };
  auto loadA = [&](int s, int ch) {
    tma_load_2d(sA + s * AB, &p.tmX, bars + s, ch * BK, m0);
    if constexpr (HA < BM) tma_load_2d(sA + s * AB + HA * BK * 2, &p.tmX, bars + s, ch * BK, m0 + HA);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    if constexpr (NW > 1) {
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(bars + ST + s, 4 * NW);
    }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE; ++s) { mbar_expect(bars + s, SB); loadB(s, s); }
  }
  static_assert(K == 768 || K == 1536, "qkv16 K");
  static_assert((NW > 1 ? 2 : 1) * ST * 8 <= 96, "qkv16 spare word");
  if (tid == 128 * NW - 1) {
    uint32_t w, t = (uint32_t)p.M;
    asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w) : "l"(p.warm) : "memory");
    t ^= w;
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 96)), "r"(t) : "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE; ++s) loadA(s, s);
#pragma unroll
    for (int s = PRE; s < ST; ++s) { mbar_expect(bars + s, SB); loadB(s, s); loadA(s, s); }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK * 2)), dB0 = desc_sw128(smem_u32(sB));
  std::conditional_t<HACC, uint32_t[BN / 4], float[BN / 2]> acc;
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    auto one = [&](auto sd, uint64_t o) {
      constexpr int D = decltype(sd)::value;
      if constexpr (HACC) {
        if constexpr (BN == 96) wgmma_f16h_n96<D>(acc, dA + o, dB + o);
        else if constexpr (BN == 192) wgmma_f16h_n192<D>(acc, dA + o, dB + o);
        else wgmma_f16h_n256<D>(acc, dA + o, dB + o);
      } else {
        if constexpr (BN == 96) wgmma_f16_n96<D>(acc, dA + o, dB + o);
        else if constexpr (BN == 192) wgmma_f16_n192<D>(acc, dA + o, dB + o);
        else wgmma_f16_n256<D>(acc, dA + o, dB + o);
      }
    };
    one(std::integral_constant<int, SD>{}, 0ull);
    one(std::integral_constant<int, 1>{}, 2ull);
    one(std::integral_constant<int, 1>{}, 4ull);
    one(std::integral_constant<int, 1>{}, 6ull);
    wgmma_commit();
  };
  mbar_wait(bars, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto step = [&](int ch) {
    const int cur = ch % ST, old = ch - 1, nxt = old + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{}, dA0 + (uint64_t)(cur * (AB >> 4)), dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxt < CH) {
      const int rs = old % ST;
      wgmma_wait<1>();
      if constexpr (NW > 1) { if (lane == 0) mbar_arrive_cta(bars + ST + rs); }
      if (tid == 0) {
        if constexpr (NW > 1) mbar_wait(bars + ST + rs, (uint32_t)(old / ST) & 1u);
        mbar_expect(bars + rs, SB);
        loadB(rs, nxt);
        loadA(rs, nxt);
      }
    }
  };
#pragma unroll 4
  for (int ch = 1; ch < CH; ++ch) step(ch);
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3, r0 = m0 + wg * 64 + wiw * 16 + g;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = r0 + 8 * side;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + (GLU ? n0 / 2 : n0) + tig * 8;
      if constexpr (GLU) {
#pragma unroll
        for (int gg = 0; gg < BN / 64; ++gg) {
          uint4 v;
          if constexpr (HACC) {
            const uint32_t* a = acc + gg * 16 + side;
            v = make_uint4(gluH2(a[0], a[2]), gluH2(a[4], a[6]), gluH2(a[8], a[10]), gluH2(a[12], a[14]));
          } else {
            const float* a = acc + gg * 32 + 2 * side;
            v = make_uint4(pack_h2(gluF(a[0], a[4]), gluF(a[1], a[5])), pack_h2(gluF(a[8], a[12]), gluF(a[9], a[13])),
                           pack_h2(gluF(a[16], a[20]), gluF(a[17], a[21])), pack_h2(gluF(a[24], a[28]), gluF(a[25], a[29])));
          }
          *reinterpret_cast<uint4*>(dst + gg * 32) = v;
        }
        continue;
      }
#pragma unroll
      for (int gg = 0; gg < BN / 32; ++gg) {
        uint4 v;
        if constexpr (HACC) {
          const uint32_t* a = acc + gg * 8 + side;
          v = make_uint4(a[0], a[2], a[4], a[6]);
        } else {
          const float* a = acc + gg * 16 + 2 * side;
          v = make_uint4(pack_h2(a[0], a[1]), pack_h2(a[4], a[5]), pack_h2(a[8], a[9]), pack_h2(a[12], a[13]));
        }
        *reinterpret_cast<uint4*>(dst + gg * 32) = v;
      }
    }
  }
#endif
}

template <int NW, int BN, int ST, bool HACC, int K = 768, int N = 3072, bool GLU = false>
inline void launchQkv16(const half* x, const half* w, half* out, int M) {
  constexpr int BM = 64 * NW, smem = ST * (BM + BN) * 128 + 128;
  static_assert(smem <= 232448, "qkv16 smem");
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(qkv16K<NW, BN, ST, HACC, K, GLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, 64, BM > 128 ? BM / 2 : BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, K, N, (size_t)K * 2, 64, BN > 128 ? BN / 2 : BN);
  p.out = out; p.warm = reinterpret_cast<const uint8_t*>(w); p.M = M; p.N = GLU ? N / 2 : N;
  const dim3 gr((unsigned)((M + BM - 1) / BM), (unsigned)(N / BN));
  // (the output projections: two blocks of the same rows on neighbouring SMs, as launchF16ZeroYTile has them)
  if constexpr (N == 768) clusterLaunch2D(qkv16K<NW, BN, ST, HACC, K, GLU>, gr, dim3(128 * NW), smem, 1, (zyCl12Mask() & 2) && (gr.y & 1u) == 0 ? 2 : 1, true, p);
  else pdlLaunch(qkv16K<NW, BN, ST, HACC, K, GLU>, gr, dim3(128 * NW), smem, p);
}
// The 16-bit up-projection with its SwiGLU, [M][1536] (the caller has asked up16Takes)
template <bool HACC>
inline void runUp16(const half* x, const half* w, half* out, int M, int sms) {
  if ((M + 127) / 128 * 16 <= sms) launchQkv16<2, 192, 4, HACC, 768, 3072, true>(x, w, out, M);
  else                             launchQkv16<3, 256, 4, HACC, 768, 3072, true>(x, w, out, M);
}
// The 16-bit output and down projections, [M][768] from K = 768 or 1536, on the same kernel (the caller has asked out16Takes)
template <bool HACC, int K>
inline void runOut16(const half* x, const half* w, half* out, int M, int sms) {
  if ((M + 63) / 64 * 8 <= sms)        launchQkv16<1, 96, 8, HACC, K, 768>(x, w, out, M);
  else if ((M + 127) / 128 * 8 <= sms) launchQkv16<2, 96, 6, HACC, K, 768>(x, w, out, M);
  else if ((M + 127) / 128 * 4 <= sms) launchQkv16<2, 192, 5, HACC, K, 768>(x, w, out, M);
  else                                 launchQkv16<3, 192, 4, HACC, K, 768>(x, w, out, M);
}
// (the caller has asked qkv16Takes: the largest tile gives every tile its own SM)
template <bool HACC>
inline void runQkv16(const half* x, const half* w, half* out, int M, int sms) {
  const int m64 = (M + 63) / 64, m128 = (M + 127) / 128, m192 = (M + 191) / 192;
  if (m64 * 32 <= sms)       launchQkv16<1, 96, 6, HACC>(x, w, out, M);
  else if (m64 * 16 <= sms)  launchQkv16<1, 192, 5, HACC>(x, w, out, M);
  else if (m128 * 16 <= sms) launchQkv16<2, 192, 4, HACC>(x, w, out, M);
  else if (m192 * 16 <= sms) launchQkv16<3, 192, 4, HACC>(x, w, out, M);
  else                       launchQkv16<3, 256, 4, HACC>(x, w, out, M);
}

// The smallest tile that still gives every tile its own SM (the caller has asked fits(): the largest one does)
template <int K>
inline void run(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, int sms) {
  const int m64 = (M + 63) / 64, m128 = (M + 127) / 128, m192 = (M + 191) / 192, m256 = (M + 255) / 256;
  if (m64 * 8 <= sms)       launch<1, 96, K == 768 ? 7 : 6, K>(x8, w8, out, M, alpha);
  else if (m128 * 12 <= sms) launch<2, 64, 6, K>(x8, w8, out, M, alpha);
  else if (m128 * 8 <= sms) launch<2, 96, 5, K>(x8, w8, out, M, alpha);
  else if (m192 * 8 <= sms) launch<3, 96, 6, K>(x8, w8, out, M, alpha);
  else if (m128 * 4 <= sms) launch<2, 192, 5, K>(x8, w8, out, M, alpha);
  else if (m128 * 3 <= sms) launch<2, 256, 4, K>(x8, w8, out, M, alpha);
  else if (m192 * 4 <= sms) launch<3, 192, 4, K>(x8, w8, out, M, alpha);
  else if (m256 * 4 <= sms) launch<4, 192, 4, K>(x8, w8, out, M, alpha);
  else                      launch<3, 256, 4, K>(x8, w8, out, M, alpha);
}
}  // namespace zy8
