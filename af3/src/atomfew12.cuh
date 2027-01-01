// atomfew12.cuh - an atom block's transition for few atoms: atomFfnLn80K<false, true, false, false, false>'s bytes from blocks twice as wide in
// columns (included by atom80.cuh). One sample of 100 to 500 tokens is 13 to 64 blocks of 64 atoms, a fraction of the card's SMs, and the time is
// one block's: here a warp makes 16 rows x 32 columns, not 64, and half the LayerNorm rows.
// An RTX PRO 4000, one sample, 200 steps: the diffusion -6 ms at 100 tokens, -7 at 200, -9 at 400. --define=LF_ATOM_FEW12=0: without it
// MW: groups of four warps, 16 atoms each. 2: 32 atoms, 8 warps, three weight stages, the first loaded with the input; 4: 64 atoms, 16 warps, two.
#pragma once
#include "kshard.h"
#ifndef LF_ATOM_FEW12
#define LF_ATOM_FEW12 1
#endif
#if LF_ATOM_FEW12
template <int MW> __host__ __device__ constexpr int few12Smem() { return MW * 16 * 128 * 4 + (MW == 2 ? 3 : 2) * 24576; }

template <int MW>
__global__ void __launch_bounds__(MW * 128, 1)
atomFfnFew12K(float* __restrict__ act, const half* __restrict__ y, const float* __restrict__ gate, const float* __restrict__ scale,
              const float* __restrict__ shift, const half* __restrict__ wTr2, const half* __restrict__ w1t, const half* __restrict__ w2,
              const float* __restrict__ tg, const float* __restrict__ postMask, half* __restrict__ act16Out, int A, int q1, int I, int roundOut)
#if LF_OWN(0)
{
  if constexpr (LF_ON_SM90A) LF_TRAP      // atom80.cuh: only cc 120 or cc 89 with fewer than 114 SMs
  constexpr int BM = MW * 16, NT = MW * 128, NC = 32, ST = MW == 2 ? 3 : 2, STG = 24576;
  constexpr bool EARLY = ST == 3;      // (stage 0 is free while the attention's output is projected)
  extern __shared__ __align__(16) uint8_t smem[];
  half *sX = reinterpret_cast<half*>(smem), *sAtt = sX + BM * 128;
  uint8_t* ring = smem + BM * 128 * 4;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int mw = warp >> 2, nw = warp & 3, nCol = nw * 32, row0 = (int)blockIdx.x * BM, c4 = lane << 2;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8, chunks = I / NC;

  auto issue = [&](int j) {
    half *a = reinterpret_cast<half*>(ring + (j % ST) * STG), *b = a + 128 * NC, *d = b + 128 * NC;
    const size_t base = (size_t)j * 128 * NC;
#pragma unroll
    for (int idx = tid; idx < 512; idx += NT) {
      const size_t so = (size_t)idx * 8;
      const int sw1 = stageSw<32>(idx >> 2, (idx & 3) * 8);
      cpAsync16(a + sw1, w1t + base + so, true);
      cpAsync16(b + sw1, w1t + (size_t)128 * I + base + so, true);
      cpAsync16(d + w2Sw<128>(idx >> 4, (idx & 15) * 8), w2 + base + so, true);
    }
    cpCommit();
  };

  // the attention's output, projected (Transition2)
  half* sT = reinterpret_cast<half*>(ring + (EARLY ? STG : 0));
#pragma unroll
  for (int p = tid; p < BM * 16; p += NT) {
    const int r = p >> 4, c = (p & 15) * 8, row = row0 + r;
    cpAsync16(sX + xSw128(r, c), y + (size_t)(row < A ? row : 0) * 128 + c, row < A);
  }
#pragma unroll
  for (int p = tid; p < 128 * 16; p += NT) cpAsync16(sT + w2Sw<128>(p >> 4, (p & 15) * 8), wTr2 + (size_t)p * 8, true);
  cpCommit();
  if (EARLY) { issue(0); cpWait<1>(); } else cpWait<0>();
  __syncthreads();
  {
    float att[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t ga[4], wb[4];
      ldsm4(ga, sX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        ldsm4t(wb, sT + w2Sw<128>(ks * 16 + kl, nCol + e2 * 16 + cl8));
        mma16816(att[2 * e2], ga, wb[0], wb[1]);
        mma16816(att[2 * e2 + 1], ga, wb[2], wb[3]);
      }
    }
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int c2 = nCol + et * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(sAtt + xSw128(mw * 16 + g, c2)) = pack2(att[et][0], att[et][1]);
      *reinterpret_cast<uint32_t*>(sAtt + xSw128(mw * 16 + g + 8, c2)) = pack2(att[et][2], att[et][3]);
    }
  }
  __syncthreads();
  if (!EARLY) issue(0);
  if (chunks > 1) issue(1);
  if (ST == 3 && chunks > 2) issue(2);

  // the gated residual and the adaptive LayerNorm, a row a warp
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int srow = warp * 4 + i, row = row0 + srow;
    uint2 htn = make_uint2(0u, 0u);
    if (row < A) {
      const int pr = (row < q1) ? row : (int)((unsigned)row % (unsigned)q1);
      float4 v = *reinterpret_cast<const float4*>(act + (size_t)row * 128 + c4);
      const float4 dv = u2f4(*reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c4)));
      const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + (size_t)pr * 128 + c4));
      v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
      *reinterpret_cast<float4*>(act + (size_t)row * 128 + c4) = v;
      float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 128.f);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<false>());
      const float4 sc = __ldg(reinterpret_cast<const float4*>(scale + (size_t)pr * 128 + c4));
      const float4 sh = __ldg(reinterpret_cast<const float4*>(shift + (size_t)pr * 128 + c4));
      htn = f4u2(sc.x * (d0 * inv) + sh.x, sc.y * (d1 * inv) + sh.y, sc.z * (d2 * inv) + sh.z, sc.w * (d3 * inv) + sh.w);
    }
    *reinterpret_cast<uint2*>(sX + xSw128(srow, c4)) = htn;
  }
  __syncthreads();
  uint32_t xa[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) ldsm4(xa[ks], sX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));

  float acc[4][4] = {};
  const int upCol = (nw >> 1) * 16;      // (a warp makes 8 of a chunk's 32 widened columns)
  for (int j = 0; j < chunks; ++j) {
    const int left = chunks - 1 - j;
    if (ST == 3 && left >= 2) cpWait<2>(); else if (left >= 1) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    half *a = reinterpret_cast<half*>(ring + (j % ST) * STG), *b = a + 128 * NC, *d = b + 128 * NC;
    float ha[4] = {}, hb[4] = {};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t fa[4], fb[4];
      ldsm4t(fa, a + stageSw<32>(ks * 16 + kl, upCol + cl8));
      ldsm4t(fb, b + stageSw<32>(ks * 16 + kl, upCol + cl8));
      mma16816(ha, xa[ks], (nw & 1) ? fa[2] : fa[0], (nw & 1) ? fa[3] : fa[1]);
      mma16816(hb, xa[ks], (nw & 1) ? fb[2] : fb[0], (nw & 1) ? fb[3] : fb[1]);
    }
    auto gt = [&](int e) { const float v = ha[e]; return v * sigmH(v) * hb[e]; };
    const uint32_t p0 = pack2(gt(0), gt(1)), p1 = pack2(gt(2), gt(3));
    __syncthreads();
    uint32_t* exch = reinterpret_cast<uint32_t*>(a);
    exch[(warp * 2) * 32 + lane] = p0; exch[(warp * 2 + 1) * 32 + lane] = p1;
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) pa[r] = exch[((mw * 4 + t * 2) * 2 + r) * 32 + lane];
#pragma unroll
      for (int e2 = 0; e2 < 2; ++e2) {
        uint32_t vb[4];
        ldsm4t(vb, d + w2Sw<128>(t * 16 + kl, nCol + e2 * 16 + cl8));
        mma16816(acc[2 * e2], pa, vb[0], vb[1]);
        mma16816(acc[2 * e2 + 1], pa, vb[2], vb[3]);
      }
    }
    if (j + ST < chunks) { __syncthreads(); issue(j + ST); }
  }

  // the residual, a warp's 16 rows x 32 columns staged for whole lines
  __syncthreads();
  float* Yw = reinterpret_cast<float*>(ring) + warp * 16 * 36;
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const int c8 = et * 8 + tig * 2;
    *reinterpret_cast<float2*>(Yw + g * 36 + c8) = make_float2(acc[et][0], acc[et][1]);
    *reinterpret_cast<float2*>(Yw + (g + 8) * 36 + c8) = make_float2(acc[et][2], acc[et][3]);
  }
  __syncwarp();
  const int cl = (lane & 7) * 4, c = nCol + cl;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int lr = (lane >> 3) + i * 4, row = row0 + mw * 16 + lr;
    if (row >= A) continue;
    float4 a4 = *reinterpret_cast<const float4*>(Yw + lr * 36 + cl);
    const int pr = (row < q1) ? row : (int)((unsigned)row % (unsigned)q1);
    float4 xv = *reinterpret_cast<const float4*>(act + (size_t)row * 128 + c);
    const float4 tgv = __ldg(reinterpret_cast<const float4*>(tg + (size_t)pr * 128 + c));
    if (roundOut) a4 = u2f4(f4u2(a4.x, a4.y, a4.z, a4.w));
    xv.x += a4.x * tgv.x; xv.y += a4.y * tgv.y; xv.z += a4.z * tgv.z; xv.w += a4.w * tgv.w;
    if (postMask) { const float m = __ldg(postMask + pr); xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m; }
    *reinterpret_cast<float4*>(act + (size_t)row * 128 + c) = xv;
    if (act16Out) *reinterpret_cast<uint2*>(act16Out + (size_t)row * 128 + c) = f4u2(xv.x, xv.y, xv.z, xv.w);
  }
}
#else
;
#endif

template <int MW>
inline void launchFfnFew12(float* act, const half* y, const float* gate, const float* scale, const float* shift, const half* wTr2, const half* w1t,
                           const half* w2, const float* tg, const float* postMask, half* act16Out, int A, int q1, int I, int roundOut) {
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr(atomFfnFew12K<MW>, few12Smem<MW>()); attr = true; }
  atomFfnFew12K<MW><<<(unsigned)((A + MW * 16 - 1) / (MW * 16)), MW * 128, few12Smem<MW>(), STREAM>>>(act, y, gate, scale, shift, wTr2, w1t, w2, tg,
                                                                                                postMask, act16Out, A, q1, I, roundOut);
}
#endif
