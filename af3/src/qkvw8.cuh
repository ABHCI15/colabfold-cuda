// qkvw8.cuh - the denoiser's Q, K, V and gate projection straight to the bytes tokw8.cuh reads: Q and K e4m3 with the query bias and the
// logits' scale in them ([M][2048], 48 columns a head and 16 zeros), V^T e4m3 ([samples x 16][n / 64][3072]), the gate a u8 of its sigmoid.
// WARP's mixXaWResK (opus-55-opt-h100, 9c4de55c) with qkvAllE8WResZyK's scales, one a row of X and one a column of W. The weights stay in
// shared memory; the sixteen strips' V goes to the blocks the other twelve leave over. Included by denoisegemm90_tu.cu alone, after zy8out90.cuh.
#pragma once
#ifndef LF_TOKW8_V16
#define LF_TOKW8_V16 0
#endif
namespace zy8 {
struct BytesP {
  CUtensorMap tmX, tmW;
  uint8_t *vt, *qk8, *g8;
  const float *xSc, *wSc, *qBias;
  int M, ntok, nT64, samples, packed, per, perV, U, UV;   // packed: V's rows as they lie (a token count that is a multiple of 16)
};
__global__ void __launch_bounds__(512, 1) qkvBytesWResK(const __grid_constant__ BytesP p) {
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
  // blocks 0 .. 12 per - 1: the strips of Q, K (0..7) and the gate (12..15); behind them perV blocks for each strip of V (8..11)
  const int bid = (int)blockIdx.x, nQG = 12 * p.per;
  const bool isVt = bid >= nQG;
  int col, sj, per, U;
  if (!isVt) { const int c = bid / p.per; col = c < 8 ? c : c + 4; sj = bid - c * p.per; per = p.per; U = p.U; }
  else       { const int vb = bid - nQG, c = vb / p.perV; col = 8 + c; sj = vb - c * p.perV; per = p.perV; U = p.UV; }
  const int n0 = col * BN, ring = 3 * per;
  const bool smpUnits = isVt && !p.packed;       // (V's units are then the 64-token tiles of each sample)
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
      const int s = smpUnits ? u / p.nT64 : 0;
      const int r0 = smpUnits ? s * p.ntok + 64 * (u - s * p.nT64) : 64 * u;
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
    int r0 = 64 * un + wiw * 16 + g, smp = 0, tg = 0;
    if (isVt && !LF_TOKW8_V16) {   // (this warp's sixteen rows: tokens tg .. tg + 15 of sample smp)
      if (smpUnits) { smp = un / p.nT64; tg = 64 * (un - smp * p.nT64) + 16 * wiw; }
      else          { smp = (64 * un + 16 * wiw) / p.ntok; tg = 64 * un + 16 * wiw - smp * p.ntok; }
      r0 = smp * p.ntok + tg + g;
    }
    const int r1 = r0 + 8;
    const float sx0 = (r0 < p.M) ? p.xSc[r0] : 0.f;
    const float sx1 = (r1 < p.M) ? p.xSc[r1] : 0.f;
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

    auto e8x2 = [](float lo, float hi) __attribute__((always_inline)) -> uint32_t {
      uint16_t e;
      DG90_CVT_E4M3X2(e, hi, lo);
      return e;
    };
    if (isVt) {
#if LF_TOKW8_V16
      // Contiguous compact [sample, n, 768]. Keep the scale of the transposed byte path.
      half* v = reinterpret_cast<half*>(p.vt) + (n0 - 1536) + 2 * tig;
      const float2* sc = reinterpret_cast<const float2*>(sSc) + tig;
#pragma unroll
      for (int j = 0; j < 24; ++j) {
        const float2 w = sc[4 * j];
        if (r0 < p.M) *reinterpret_cast<half2*>(v + (size_t)r0 * 768 + 8 * j) =
          __floats2half2_rn(acc[4 * j] * (w.x * sx0), acc[4 * j + 1] * (w.y * sx0));
        if (r1 < p.M) *reinterpret_cast<half2*>(v + (size_t)r1 * 768 + 8 * j) =
          __floats2half2_rn(acc[4 * j + 2] * (w.x * sx1), acc[4 * j + 3] * (w.y * sx1));
      }
#else
      // Lane (g, tig) holds [V(t, d), V(t, d + 1), V(t + 8, d), V(t + 8, d + 1)], t = tg + g, d = 2 tig in each group of eight columns; one
      // exchange with lane g ^ 1 gives the stored word [t, t + 1, t + 8, t + 9] of one column, and a warp's 32 words are one 128-byte line.
      if (smp < p.samples && tg < p.ntok) {
        const uint32_t mk = (tg + g < p.ntok ? 0xffffu : 0u) | (tg + g + 8 < p.ntok ? 0xffff0000u : 0u);
        const uint32_t sel = (g & 1) ? 0x3715u : 0x6240u;
        const bool pad = tg + 16 >= p.ntok && !(tg & 16);
        const size_t hs = (size_t)p.nT64 * 3072;
        uint8_t* base = p.vt + (size_t)(smp * 16 + (col - 8) * 4) * hs + (size_t)(tg >> 6) * 3072 + ((tg >> 4) & 3) * 128
                      + (4 * (2 * tig + (g & 1)) + (g >> 1)) * 4;
        const float2* sc = reinterpret_cast<const float2*>(sSc) + tig;
#pragma unroll
        for (int j = 0; j < 24; ++j) {
          const float2 w = sc[4 * j];
          const uint32_t x = (e8x2(acc[4 * j] * (w.x * sx0), acc[4 * j + 1] * (w.y * sx0))
                              | (e8x2(acc[4 * j + 2] * (w.x * sx1), acc[4 * j + 3] * (w.y * sx1)) << 16)) & mk;
          const uint32_t y = __shfl_xor_sync(~0u, x, 4);
          uint8_t* dst = base + (size_t)(j / 6) * hs + (j % 6) * 512;
          *reinterpret_cast<uint32_t*>(dst) = __byte_perm(x, y, sel);
          if (pad) *reinterpret_cast<uint32_t*>(dst + 128) = 0u;
        }
      }
#endif
    } else if (col < 8) {
      const bool isQ = n0 < 768;
      const int cc0 = n0 - (isQ ? 0 : 768) + tig * 8;
      const bool lo = tig < 2;
#pragma unroll
      for (int t = 0; t < 2; ++t) {      // (a pair of heads at a time)
        uint2 wq[2][3];
        int ofs[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int gg = 3 * t + j, cc = cc0 + gg * 32, q6 = cc >> 3, head = q6 / 6;
          ofs[j] = head * 64 + (q6 - head * 6) * 8;
          const float4 w0 = *reinterpret_cast<const float4*>(sSc + tig * 8 + gg * 32);
          const float4 w1 = *reinterpret_cast<const float4*>(sSc + tig * 8 + gg * 32 + 4);
          float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
          if (isQ && p.qBias) {
            const float2* qb = reinterpret_cast<const float2*>(p.qBias + cc);
            const float2 v0 = __ldg(qb), v1 = __ldg(qb + 1), v2 = __ldg(qb + 2), v3 = __ldg(qb + 3);
            b0 = make_float4(v0.x, v0.y, v1.x, v1.y); b1 = make_float4(v2.x, v2.y, v3.x, v3.y);
          }
#pragma unroll
          for (int side = 0; side < 2; ++side) {
            const int b = gg * 16 + 2 * side;
            const float sx = side ? sx1 : sx0;
            wq[side][j] = make_uint2(
                e8x2(__fmaf_rn(acc[b], w0.x * sx, b0.x),      __fmaf_rn(acc[b + 1], w0.y * sx, b0.y))
                    | (e8x2(__fmaf_rn(acc[b + 4], w0.z * sx, b0.z),  __fmaf_rn(acc[b + 5], w0.w * sx, b0.w)) << 16),
                e8x2(__fmaf_rn(acc[b + 8], w1.x * sx, b1.x),  __fmaf_rn(acc[b + 9], w1.y * sx, b1.y))
                    | (e8x2(__fmaf_rn(acc[b + 12], w1.z * sx, b1.z), __fmaf_rn(acc[b + 13], w1.w * sx, b1.w)) << 16));
          }
        }
        // Whole 32-byte sectors a store: a head is 48 bytes and 16 of zeros. Of heads A and B the four lanes hold A[0, 32) in group 0,
        // A[32, 48) (the low two) and B[0, 16) (the high two) in group 1, B[16, 48) in group 2; the lanes with nothing there write the zeros.
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int row = side ? r1 : r0;
          if (row >= p.M) continue;
          uint8_t* base = p.qk8 + (size_t)row * 2048 + (isQ ? 0 : 1024);
          const int hA = ofs[0] - tig * 8, hB = ofs[2] - 16 - tig * 8;
          const uint2 z = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(base + ofs[0]) = wq[side][0];
          *reinterpret_cast<uint2*>(base + (lo ? ofs[2] : ofs[1])) = lo ? wq[side][2] : wq[side][1];
          *reinterpret_cast<uint2*>(base + (lo ? ofs[1] : hA + 48 + (tig - 2) * 8)) = lo ? wq[side][1] : z;
          *reinterpret_cast<uint2*>(base + (lo ? hB + 48 + tig * 8 : ofs[2])) = lo ? z : wq[side][2];
        }
      }
    } else {
      // the gate: s = 0.5 tanh(0.5 x) + 0.5, and the low byte of fma(s, 255, 1024) is 255 s rounded to even
      auto enc2 = [](float x0, float x1) __attribute__((always_inline)) -> uint32_t {
        const uint32_t h = pack_h2(0.5f * x0, 0.5f * x1);
        uint32_t th, sv, u;
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(sv) : "r"(th), "r"(0x38003800u));
        asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(u) : "r"(sv), "r"(0x5bf85bf8u), "r"(0x64006400u));
        return u;
      };
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0;
        if (row >= p.M) continue;
        const float sx = side ? sx1 : sx0;
        uint8_t* dst = p.g8 + (size_t)row * 768 + (n0 - 2304) + tig * 8;
#pragma unroll
        for (int gg = 0; gg < 6; ++gg) {
          const int b = gg * 16 + 2 * side;
          const float4 w0 = *reinterpret_cast<const float4*>(sSc + tig * 8 + gg * 32);
          const float4 w1 = *reinterpret_cast<const float4*>(sSc + tig * 8 + gg * 32 + 4);
          const uint32_t a = enc2(acc[b] * (w0.x * sx), acc[b + 1] * (w0.y * sx)), c = enc2(acc[b + 4] * (w0.z * sx), acc[b + 5] * (w0.w * sx));
          const uint32_t d = enc2(acc[b + 8] * (w1.x * sx), acc[b + 9] * (w1.y * sx)), e = enc2(acc[b + 12] * (w1.z * sx), acc[b + 13] * (w1.w * sx));
          *reinterpret_cast<uint2*>(dst + gg * 32) = make_uint2(__byte_perm(a, c, 0x6420), __byte_perm(d, e, 0x6420));
        }
      }
    }
    if (hasNext) xa_bar_sync(myBar, 256);
  }
#endif
}

// w8: e4m3 [3072][768], the rows of Q, K and the gate in zy8's order and V's as they are. wSc: a column's scale, the logits' and V's in it.
inline void launchQkvBytes(const uint8_t* x8, const uint8_t* w8, const float* xSc, const float* wSc, const float* qBias, uint8_t* qk8,
                           uint8_t* vt, uint8_t* g8, int ntok, int samples, int sms) {
  constexpr int smem = 6 * 192 * 128 + 6 * 64 * 128 + 192 * 4 + 256;
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(qkvBytesWResK, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  BytesP p{};
  const int M = ntok * samples;
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, 768, M, 768, 128, 64,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, 768, 3072, 768, 128, 192,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  p.vt = vt; p.qk8 = qk8; p.g8 = g8; p.xSc = xSc; p.wSc = wSc; p.qBias = qBias;
  p.M = M; p.ntok = ntok; p.nT64 = (ntok + 63) / 64; p.samples = samples; p.packed = LF_TOKW8_V16 || ntok % 16 == 0;
  p.U = (M + 63) / 64; p.UV = p.packed ? p.U : samples * p.nT64;
  p.per = std::max(1, std::min(sms / 16, (p.U + 2) / 3));
  p.perV = std::max(1, std::min((sms - 12 * p.per) / 4, (p.UV + 2) / 3));
  pdlLaunch(qkvBytesWResK, dim3((unsigned)(12 * p.per + 4 * p.perV)), dim3(512), smem, p);
}
}  // namespace zy8
