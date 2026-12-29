// af2_pairfuse80_tu.cu - Separate TU for non-Hopper (sm_80/86/87/89/120/121) C=128 cross-module
// pairformer fusion in cf-af2 (exact FP32-accum mma.sync.m16n8k16, 0 B spills/stack, BF16 pair):
//   1. af2ToutTin80K:   TriOut(outgoing, +ob) + TriIn(incoming, +5C bias, in-place t2)       [19.0 KB]
//   2. af2ToutGin80K:   TriOut(incoming, +ob) + GridRow In (+gate bias, +LOG2E bias, pad)    [32.0 KB]
//   3. af2GoutGin80K:   GridRow Out (+ob) + GridCol In (+gate bias, +swapBias, 8x8 2D tile)  [32.0 KB]
//   4. af2GoutTrans80K: GridCol Out (+ob) + PairTransition ReLU (+b1, +b2, 8x8 2D tile)      [32.0 KB]
// Empty device bodies on pre-Ampere (sm_75) and Hopper (sm_90a) so sm_90a SASS is untouched.
#include "af2_pairfuse80.h"
#if LF_AF2_PAIRFUSE80
#include <cstdint>

namespace af2pf80 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 900 && __CUDA_ARCH__ != 1000
#define AF2PF80_DEV 1
#else
#define AF2PF80_DEV 0
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

#if AF2PF80_DEV
static constexpr float LOG2E_F = 1.44269504088896340736f;
#endif

__device__ __forceinline__ float2 p2f(B162 v) { return __bfloat1622float2(v); }
__device__ __forceinline__ B162 f2p(float a, float b) { return __floats2bfloat162_rn(a, b); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float sigmH(float x) {
#if AF2PF80_DEV
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
#else
  return 1.f / (1.f + __expf(-x));
#endif
}

#if AF2PF80_DEV
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cpWait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

template <int NC>
__device__ __forceinline__ int stageSw(int k, int c) {
  if constexpr (NC == 16) return k * NC + (c ^ (((k >> 2) & 1) << 3));
  else return k * NC + (c ^ (((k >> 1) & 3) << 3));
}
__device__ __forceinline__ int sw128(int r, int c) { return r * 128 + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int sw64(int k, int c) { return k * 64 + (c ^ ((k & 7) << 3)); }
__device__ __forceinline__ int swW2_128(int k, int c) { return k * 128 + (c ^ ((k & 7) << 3)); }

__device__ __forceinline__ void q4Transpose(uint32_t (&w)[4], int lane) {
  const bool o1 = lane & 1, o2 = lane & 2;
  uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}

// -----------------------------------------------------------------------------
// Kernel 1: af2ToutTin80K — TriOut(outgoing, +obOut) + TriIn(incoming, +biasIn)
//   19.0 KB SMEM (3 blk/SM), 4 warps (128t), 0 B spills, exact FP32 accum.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
af2ToutTin80K(const B16* __restrict__ prod,
              const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
              const half* __restrict__ Woutt, const float* __restrict__ obOut,
              half* __restrict__ t2, float* __restrict__ pair,
              const float* __restrict__ mask,
              const float* __restrict__ inLnScale, const float* __restrict__ inLnOffset,
              const half* __restrict__ WtIn, const float* __restrict__ biasIn,
              B16* __restrict__ aIn, B16* __restrict__ bIn,
              int n, int np, size_t cs) {
#if AF2PF80_DEV
  constexpr int C = 128, WARPS = 4, R = 64, NTH = 128, LDP = R + 8, KS = 8, LDT = R + 8;
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;  // 8 KB
  constexpr size_t ST_IN  = (size_t)2 * C * 16 * 2; // 8 KB
  extern __shared__ __align__(16) unsigned char smem[];
  B16* Ps = reinterpret_cast<B16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t / (R / 8), r = (t % (R / 8)) * 8;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait0();
  __syncthreads();
  // STATS8 exact center-norm statistics
  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += (float)reinterpret_cast<const B16*>(&words[j][k])[e];
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = (float)reinterpret_cast<const B16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();
  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = Woutt + ((size_t)nC * C + k0) * 32 + c0_;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16(w + it * 32 * 32, s + it * 32 * 32, true);
    cpCommit();
  };
  auto W0In = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_IN); };
  auto W1In = [&](int s) { return W0In(s) + C * 16; };
  auto issueIn = [&](int j, int st) {
    const int k0 = tid >> 1, c0_ = (tid & 1) * 8, sw0 = stageSw<16>(k0, c0_);
    half *w0 = W0In(st) + sw0, *w1 = W1In(st) + sw0;
    const half* base = j < 16 ? WtIn + ((size_t)j * C + k0) * 16 + c0_
                              : WtIn + ((size_t)(16 + 2 * (j - 16)) * C + k0) * 16 + c0_ + (size_t)2 * C * C;
    const size_t w1Off = j < 16 ? (size_t)2 * C * C : (size_t)C * 16;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int off = it * 64 * 16;
      cpAsync16(w0 + off, base + off, true);
      cpAsync16(w1 + off, base + off + w1Off, true);
    }
    cpCommit();
  };

  issueOut(0, 0);
  size_t prIdx[2];
  bool live[2];
  const B16* pr2[2];
  const half* gr2[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
    pr2[h] = reinterpret_cast<const B16*>(pair) + (live[h] ? prIdx[h] : 0) * C + tig * 8;
    gr2[h] = t2 + (live[h] ? row : 0) * C + tig * 8;
  }

  uint32_t zNew[2][4][4];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h] = *reinterpret_cast<const uint4*>(gr2[h] + nC * 32);
        pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + nC * 32);
      }
    }
    cpWait0();
    __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueIn(0, 0); // nC==3 reads stage 1 [8..16KB) -> stage 0 [0..8KB) is FREE for TriIn!
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const int cBase = nC * 32 + tig * 8;
    const float4 ob0 = __ldg(reinterpret_cast<const float4*>(obOut + cBase));
    const float4 ob1 = __ldg(reinterpret_cast<const float4*>(obOut + cBase + 4));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zNew[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        float2 v = p2f(*reinterpret_cast<const B162*>(&ps[s]));
        float ox = __uint_as_float(ov[0][s]) + (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
        float oy = __uint_as_float(ov[1][s]) + (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
        v.x += ox * sigmH(g2.x);
        v.y += oy * sigmH(g2.y);
        B162 b = f2p(v.x, v.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zNew[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(const_cast<B16*>(pr2[h]) + nC * 32) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const B162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const B162*>(&zNew[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(inLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(inLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const B162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const B162*>(&zNew[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: TriIn Incoming (aIn, bIn, and in-place t2) with AF2 5C biases
  B16* Ta = reinterpret_cast<B16*>(smem + 2 * ST_IN);
  B16* Tb = Ta + 8 * LDT;
  const float m0 = live[0] ? (mask ? mask[prIdx[0]] : 1.f) : 0.f;
  const float m1 = live[1] ? (mask ? mask[prIdx[1]] : 1.f) : 0.f;
  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const int ch0 = tid >> 3, r8 = (tid & 7) * 8;
  for (int j = 0; j < 20; ++j) {
    const int st = j & 1;
    cpWait0();
    __syncthreads();
    if (j + 1 < 20) issueIn(j + 1, st ^ 1);
    const half *w0 = W0In(st), *w1 = W1In(st);
    float p[2][4] = {}, q[2][4] = {};
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + stageSw<16>(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4t(f1, w1 + stageSw<16>(ks * 16 + kl, cl));
      mma16816(p[0], xa[ks], f0[0], f0[1]); mma16816(p[1], xa[ks], f0[2], f0[3]);
      if (ks + 1 < KS) ldsm4t(f0, w0 + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(q[0], xa[ks], f1[0], f1[1]); mma16816(q[1], xa[ks], f1[2], f1[3]);
    }
    const bool gating = j >= 16;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int col = gating ? 512 + 32 * (j - 16) + nt * 8 + tig * 2 : j * 16 + nt * 8 + tig * 2;
      const int qcol = gating ? col + 16 : 256 + col;
      const float2 bp = __ldg(reinterpret_cast<const float2*>(biasIn + col));
      const float2 bq = __ldg(reinterpret_cast<const float2*>(biasIn + qcol));
      p[nt][0] += bp.x; p[nt][1] += bp.y; p[nt][2] += bp.x; p[nt][3] += bp.y;
      q[nt][0] += bq.x; q[nt][1] += bq.y; q[nt][2] += bq.x; q[nt][3] += bq.y;
    }
    if (gating) {
      const int c0 = 32 * (j - 16);
      const size_t rA = row0 + lr0, rB = row0 + lr1;
      uint32_t wA[4] = { pack2(p[0][0], p[0][1]), pack2(p[1][0], p[1][1]), pack2(q[0][0], q[0][1]), pack2(q[1][0], q[1][1]) };
      uint32_t wB[4] = { pack2(p[0][2], p[0][3]), pack2(p[1][2], p[1][3]), pack2(q[0][2], q[0][3]), pack2(q[1][2], q[1][3]) };
      q4Transpose(wA, lane); q4Transpose(wB, lane);
      if (rA < pp) *reinterpret_cast<uint4*>(t2 + rA * C + c0 + tig * 8) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
      if (rB < pp) *reinterpret_cast<uint4*>(t2 + rB * C + c0 + tig * 8) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
    } else {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ch = nt * 4 + tig;
        Ta[ch * LDT + lr0] = __float2bfloat16(p[nt][0] * sigmH(q[nt][0]) * m0);
        Tb[ch * LDT + lr0] = __float2bfloat16(p[nt][1] * sigmH(q[nt][1]) * m0);
        Ta[ch * LDT + lr1] = __float2bfloat16(p[nt][2] * sigmH(q[nt][2]) * m1);
        Tb[ch * LDT + lr1] = __float2bfloat16(p[nt][3] * sigmH(q[nt][3]) * m1);
      }
      __syncthreads();
      if (ch0 < 8 && row0 + r8 < cs) {
        const size_t at = (size_t)(j * 8 + ch0) * cs + row0 + r8;
        *reinterpret_cast<uint4*>(aIn + at) = *reinterpret_cast<const uint4*>(Ta + ch0 * LDT + r8);
        *reinterpret_cast<uint4*>(bIn + at) = *reinterpret_cast<const uint4*>(Tb + ch0 * LDT + r8);
      }
    }
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Woutt; (void)obOut; (void)t2; (void)pair;
  (void)mask; (void)inLnScale; (void)inLnOffset; (void)WtIn; (void)biasIn; (void)aIn; (void)bIn;
  (void)n; (void)np; (void)cs;
#endif
}

// -----------------------------------------------------------------------------
// Kernel 2: af2ToutGin80K — TriOut(incoming, +obOut) + GridRow In (+qb, +bias)
//   32.0 KB SMEM (3 blk/SM), 4 warps (128t), 0 B spills, exact FP32 accum.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
af2ToutGin80K(const B16* __restrict__ prod,
              const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
              const half* __restrict__ Woutt, const float* __restrict__ obOut,
              const half* __restrict__ t2In, float* __restrict__ pair,
              const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
              const half* __restrict__ Wq, const half* __restrict__ Wb, const float* __restrict__ qb,
              half* __restrict__ qkvgOut, half* __restrict__ biasOut,
              int n, int np, size_t cs, int heads, int biasStride) {
#if AF2PF80_DEV
  constexpr int C = 128, NQ = 512, WARPS = 4, R = 64, NTH = 128, LDP = R + 8, KS = 8, NC_G = 64;
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;   // 8 KB
  constexpr size_t ST_G   = (size_t)C * NC_G * 2; // 16 KB (2 stages = 32 KB)
  extern __shared__ __align__(16) unsigned char smem[];
  B16* Ps = reinterpret_cast<B16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return i < nu && j < nu ? (size_t)i * nu + j : SIZE_MAX;
  };
  for (int t = tid; t < C * (R / 8); t += NTH) {
    int c = t / (R / 8), r = (t % (R / 8)) * 8;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait0();
  __syncthreads();
  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(~0u, v, 4, W);
      v += __shfl_xor_sync(~0u, v, 2, W);
      v += __shfl_xor_sync(~0u, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) sum[j] += (float)reinterpret_cast<const B16*>(&words[j][k])[e];
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float x = (float)reinterpret_cast<const B16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();
  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = pack2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = pack2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = pack2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = pack2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();
  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = Woutt + ((size_t)nC * C + k0) * 32 + c0_;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16(w + it * 32 * 32, s + it * 32 * 32, true);
    cpCommit();
  };
  auto WsG = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_G); };
  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = WsG(st);
    const half* s = Wq + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 8; ++it) cpAsync16(w + sw64(k0 + it * 16, c0), s + (size_t)it * 16 * NQ, true);
    cpCommit();
  };
  issueOut(0, 0);
  size_t prIdx[2];
  const B16* pr2[2];
  const half* gr2[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    prIdx[h] = pairAt(row);
    live[h] = prIdx[h] != SIZE_MAX;
    pr2[h] = reinterpret_cast<const B16*>(pair) + (live[h] ? prIdx[h] : 0) * C + tig * 8;
    gr2[h] = t2In + (live[h] ? row : 0) * C + tig * 8;
  }

  uint32_t zNew[2][4][4];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (live[h]) {
        gw[h] = *reinterpret_cast<const uint4*>(gr2[h] + nC * 32);
        pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + nC * 32);
      }
    }
    cpWait0();
    __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueG(0, 1); // nC==3 reads [8..16KB) -> stage 1 [16..32KB) is FREE for GridIn chunk 0!
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const int cBase = nC * 32 + tig * 8;
    const float4 ob0 = __ldg(reinterpret_cast<const float4*>(obOut + cBase));
    const float4 ob1 = __ldg(reinterpret_cast<const float4*>(obOut + cBase + 4));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zNew[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        float2 v = p2f(*reinterpret_cast<const B162*>(&ps[s]));
        float ox = __uint_as_float(ov[0][s]) + (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
        float oy = __uint_as_float(ov[1][s]) + (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
        v.x += ox * sigmH(g2.x);
        v.y += oy * sigmH(g2.y);
        B162 b = f2p(v.x, v.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zNew[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(const_cast<B16*>(pr2[h]) + nC * 32) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const B162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const B162*>(&zNew[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const B162*>(&zNew[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const B162*>(&zNew[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: GridRow QKVG + inline pair bias (LOG2E) + inline stride zero-padding
  for (int j = 0; j < 8; ++j) {
    const int st = (j & 1) ^ 1;
    float2 qbv[8];
    if (qb && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + (j - 6) * 64 + nt * 8 + tig * 2));
    }
    cpWait0();
    __syncthreads();
    if (j + 1 < 8) issueG(j + 1, st ^ 1);
    else {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = WsG(st ^ 1);
#pragma unroll
      for (int it = 0; it < 2; ++it)
        cpAsync16(Wbs + stageSw<16>(kb0 + it * 64, cb0), Wb + (size_t)(kb0 + it * 64) * 16 + cb0, true);
      cpCommit();
    }
    const half* w = WsG(st);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (qb && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y;
        acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y;
      }
    }
    if (__any_sync(~0u, live[0] || live[1])) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wA[q] = pack2(acc[h4 * 4 + q][0], acc[h4 * 4 + q][1]);
          wB[q] = pack2(acc[h4 * 4 + q][2], acc[h4 * 4 + q][3]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (live[0]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgOut + prIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
  cpWait0();
  __syncthreads();
  const half* Wbs = WsG(1);
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], Wbs + stageSw<16>(kl, cl));
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    auto stB = [&](size_t p, float v0, float v1) {
      if (p == SIZE_MAX) return;
      const unsigned pu = (unsigned)p, pi = pu / nu, pj = pu - pi * nu;
      half* d0 = biasOut + ((size_t)h0 * nu + pi) * biasStride;
      d0[pj] = __float2half(v0 * LOG2E_F);
      if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasOut + ((size_t)(h0 + 1) * nu + pi) * biasStride;
        d1[pj] = __float2half(v1 * LOG2E_F);
        if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(prIdx[0], bacc[nt][0], bacc[nt][1]);
    stB(prIdx[1], bacc[nt][2], bacc[nt][3]);
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Woutt; (void)obOut; (void)t2In; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)Wq; (void)Wb; (void)qb; (void)qkvgOut; (void)biasOut;
  (void)n; (void)np; (void)cs; (void)heads; (void)biasStride;
#endif
}

// -----------------------------------------------------------------------------
// Kernel 3: af2GoutGin80K — GridRow Out (+obRow) + GridCol In (+qbCol, +bias)
//   32.0 KB SMEM (3 blk/SM), 4 warps (128t), 8x8 2D tile, 0 B spills.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
af2GoutGin80K(const half* __restrict__ gatheredRow, const half* __restrict__ WoutRow, const float* __restrict__ obRow,
              float* __restrict__ pair,
              const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
              const half* __restrict__ WqCol, const half* __restrict__ WbCol, const float* __restrict__ qbCol,
              half* __restrict__ qkvgCol, half* __restrict__ biasCol,
              int n, int heads, int biasStride, bool swapBias) {
#if AF2PF80_DEV
  constexpr int C = 128, NQ = 512, KS = 8, NC_G = 64;
  constexpr size_t ST_G = (size_t)C * NC_G * 2; // 16 KB (2 stages = 32 KB)
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto ijOf = [&](int r, unsigned& iOut, unsigned& jOut) -> bool {
    iOut = blockIdx.y * 8u + (unsigned)(r >> 3);
    jOut = blockIdx.x * 8u + (unsigned)(r & 7);
    return iOut < nu && jOut < nu;
  };

  half* Gs = reinterpret_cast<half*>(smem);
  auto Ws = [&](int st) { return reinterpret_cast<half*>(smem + (size_t)st * ST_G); };
  {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w0 = Ws(1);
#pragma unroll
    for (int it = 0; it < 8; ++it)
      cpAsync16(w0 + sw64(k0 + it * 16, c0), WoutRow + (size_t)(k0 + it * 16) * C + c0, true);
  }
  {
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 8;
      unsigned ri, rj;
      const bool ok = ijOf(r, ri, rj);
      cpAsync16(Gs + sw128(r, c0), gatheredRow + (ok ? ((size_t)ri * nu + rj) : 0) * C + c0, ok);
    }
  }
  cpCommit();
  cpWait0();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
  __syncthreads();

  auto issueOut1 = [&]() {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = Ws(0);
#pragma unroll
    for (int it = 0; it < 8; ++it)
      cpAsync16(w + sw64(k0 + it * 16, c0), WoutRow + (size_t)(k0 + it * 16) * C + 64 + c0, true);
    cpCommit();
  };
  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = Ws(st);
    const half* s = WqCol + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 8; ++it) cpAsync16(w + sw64(k0 + it * 16, c0), s + (size_t)it * 16 * NQ, true);
    cpCommit();
  };
  issueOut1();

  unsigned pi[2], pj[2];
  bool live[2];
  size_t rowIdx[2], colIdx[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    live[h] = ijOf(warp * 16 + g + 8 * h, pi[h], pj[h]);
    rowIdx[h] = live[h] ? (size_t)pi[h] * nu + pj[h] : 0;
    colIdx[h] = live[h] ? (size_t)pj[h] * nu + pi[h] : 0;
  }

  uint32_t zNew[2][16];
  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    if (hh == 1) {
      cpWait0();
      __syncthreads();
      issueG(0, 1);
    }
    const half* w = Ws(hh ^ 1);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int colOff = hh * 64 + h4 * 32 + tig * 8;
      float4 ob0, ob1;
      if (obRow) {
        ob0 = __ldg(reinterpret_cast<const float4*>(obRow + colOff));
        ob1 = __ldg(reinterpret_cast<const float4*>(obRow + colOff + 4));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[h4 * 4 + s][2 * h + e]);
          q4Transpose(ov[e], lane);
        }
        if (!live[h]) {
#pragma unroll
          for (int s = 0; s < 4; ++s) zNew[h][(hh * 2 + h4) * 4 + s] = 0u;
          continue;
        }
        uint4 pw = *reinterpret_cast<const uint4*>(reinterpret_cast<const B16*>(pair) + rowIdx[h] * C + colOff);
        const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          float2 v = p2f(*reinterpret_cast<const B162*>(&ps[s]));
          float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
          if (obRow) {
            ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
            oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
          }
          B162 b = f2p(v.x + ox, v.y + oy);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
          zNew[h][(hh * 2 + h4) * 4 + s] = o[s];
          float2 zf = p2f(b);
          sumZ[h] += zf.x + zf.y;
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<B16*>(pair) + rowIdx[h] * C + colOff) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    float2 v0 = p2f(*reinterpret_cast<const B162*>(&zNew[0][k]));
    float2 v1 = p2f(*reinterpret_cast<const B162*>(&zNew[1][k]));
    float d0x = v0.x - mean0, d0y = v0.y - mean0;
    float d1x = v1.x - mean1, d1y = v1.y - mean1;
    q0 += d0x * d0x + d0y * d0y;
    q1 += d1x * d1x + d1y * d1y;
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const B162*>(&zNew[0][nC * 4 + s]));
      float2 v1 = p2f(*reinterpret_cast<const B162*>(&zNew[1][nC * 4 + s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: GridCol QKVG + inline bias
  for (int j = 0; j < 8; ++j) {
    const int st = (j & 1) ^ 1;
    float2 qbv[8];
    if (qbCol && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qbCol + (j - 6) * 64 + nt * 8 + tig * 2));
    }
    cpWait0();
    __syncthreads();
    if (j + 1 < 8) issueG(j + 1, st ^ 1);
    else {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = Ws(st ^ 1);
#pragma unroll
      for (int it = 0; it < 2; ++it)
        cpAsync16(Wbs + stageSw<16>(kb0 + it * 64, cb0), WbCol + (size_t)(kb0 + it * 64) * 16 + cb0, true);
      cpCommit();
    }
    const half* w = Ws(st);
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (qbCol && j >= 6) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y;
        acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y;
      }
    }
    if (__any_sync(~0u, live[0] || live[1])) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wA[q] = pack2(acc[h4 * 4 + q][0], acc[h4 * 4 + q][1]);
          wB[q] = pack2(acc[h4 * 4 + q][2], acc[h4 * 4 + q][3]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (live[0]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgCol + colIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
  cpWait0();
  __syncthreads();
  const half* Wbs = Ws(1);
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], Wbs + stageSw<16>(kl, cl));
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    auto stB = [&](int h, float v0, float v1) {
      if (!live[h]) return;
      const unsigned bi = swapBias ? pj[h] : pi[h], bj = swapBias ? pi[h] : pj[h];
      half* d0 = biasCol + ((size_t)h0 * nu + bi) * biasStride;
      d0[bj] = __float2half(v0 * LOG2E_F);
      if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasCol + ((size_t)(h0 + 1) * nu + bi) * biasStride;
        d1[bj] = __float2half(v1 * LOG2E_F);
        if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(0, bacc[nt][0], bacc[nt][1]);
    stB(1, bacc[nt][2], bacc[nt][3]);
  }
#else
  (void)gatheredRow; (void)WoutRow; (void)obRow; (void)pair; (void)gLnScale; (void)gLnOffset;
  (void)WqCol; (void)WbCol; (void)qbCol; (void)qkvgCol; (void)biasCol; (void)n; (void)heads;
  (void)biasStride; (void)swapBias;
#endif
}

// -----------------------------------------------------------------------------
// Kernel 4: af2GoutTrans80K — GridCol Out (+ob) + PairTransition ReLU (+b1, +b2)
//   32.0 KB SMEM = 16 KB Zmid + 2 * 8 KB ReLU stages (3 blk/SM on ALL sm_80/86/89/120!),
//   4 warps (128t), 8x8 2D tile, 0 B spills, exact 2.0x HBM reduction on pair.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 3)
af2GoutTrans80K(const half* __restrict__ gathered, const half* __restrict__ Wout, const float* __restrict__ ob,
                float* __restrict__ pair,
                const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const half* __restrict__ W1t, const float* __restrict__ b1,
                const half* __restrict__ W2, const float* __restrict__ b2,
                int n, size_t r0Chunk, size_t rowsChunk, int I) {
#if AF2PF80_DEV
  constexpr int C = 128, NC = 16, KS = 8, NT = 16;
  constexpr size_t STAGE = (size_t)2 * C * NC * 2; // 8 KB (4 KB W1a + 4 KB W2)
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;

  auto idxOf = [&](int r, size_t& gIdx, size_t& pIdx) -> bool {
    const size_t rl = (size_t)blockIdx.y * 8 + (unsigned)(r >> 3);
    const unsigned j = blockIdx.x * 8u + (unsigned)(r & 7);
    if (rl >= rowsChunk || j >= nu) { gIdx = 0; pIdx = 0; return false; }
    gIdx = rl * nu + j;
    pIdx = (size_t)j * nu + (r0Chunk + rl);
    return true;
  };

  half* Gs = reinterpret_cast<half*>(smem); // [0..16KB)
  // Wout stages at [16..24KB) and [24..32KB) so nC==3 ([24..32KB)) overlaps Trans stage 0 ([16..24KB)) cleanly!
  auto WsOut = [&](int st) { return reinterpret_cast<half*>(smem + 16384 + (size_t)st * 8192); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0 = (tid & 3) * 8;
    half* w = WsOut(st);
    const half* s = Wout + (size_t)k0 * C + nC * 32 + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int kk = k0 + it * 32;
      cpAsync16(w + stageSw<32>(kk, c0), s + (size_t)it * 32 * C, true);
    }
    cpCommit();
  };
  auto W1a = [&](int st) { return reinterpret_cast<half*>(smem + 16384 + (size_t)st * STAGE); };
  auto W2s = [&](int st) { return W1a(st) + C * NC; };
  auto issueTr = [&](int j, int st) {
    const int k1 = tid >> 1, c1 = (tid & 1) * 8, sw1 = stageSw<16>(k1, c1);
    const int k2 = tid >> 4, c2 = (tid & 15) * 8, sw2 = swW2_128(k2, c2);
    half *a = W1a(st) + sw1, *w2 = W2s(st) + sw2;
    const half* s1 = W1t + ((size_t)j * C + k1) * NC + c1;
    const half* s2 = W2 + (size_t)(j * NC + k2) * C + c2;
#pragma unroll
    for (int it = 0; it < 2; ++it) cpAsync16(a + it * 64 * NC, s1 + it * 64 * NC, true);
#pragma unroll
    for (int it = 0; it < 2; ++it) cpAsync16(w2 + it * 8 * C, s2 + it * 8 * C, true);
    cpCommit();
  };

  {
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 8;
      size_t gi, pi;
      const bool ok = idxOf(r, gi, pi);
      cpAsync16(Gs + sw128(r, c0), gathered + gi * C + c0, ok);
    }
  }
  issueOut(0, 0);
  cpWait0();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
  __syncthreads(); // Gs [0..16KB) is now FREE for Zmid!

  B16* Zmid = reinterpret_cast<B16*>(smem);
  bool live[2];
  {
    size_t gTmp, pTmp;
#pragma unroll
    for (int h = 0; h < 2; ++h) live[h] = idxOf(warp * 16 + g + 8 * h, gTmp, pTmp);
  }

  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t zReg[2][4][4];

#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t gTmp, pIdx;
      if (idxOf(warp * 16 + g + 8 * h, gTmp, pIdx))
        pw[h] = *reinterpret_cast<const uint4*>(reinterpret_cast<const B16*>(pair) + pIdx * C + nC * 32 + tig * 8);
    }
    if (nC > 0) { cpWait0(); __syncthreads(); }
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    else issueTr(0, 0);
    const half* w = WsOut(nC & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) {
        const int nk = ((s + 1) >> 1) * 16 + kl, nc = ((s + 1) & 1) * 16 + cl;
        ldsm4t(fb[cur ^ 1], w + stageSw<32>(nk, nc));
      }
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const int cBase = nC * 32 + tig * 8;
    float4 ob0, ob1;
    if (ob) {
      ob0 = __ldg(reinterpret_cast<const float4*>(ob + cBase));
      ob1 = __ldg(reinterpret_cast<const float4*>(ob + cBase + 4));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) {
#pragma unroll
        for (int s = 0; s < 4; ++s) zReg[h][nC][s] = 0u;
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 v = p2f(*reinterpret_cast<const B162*>(&ps[s]));
        float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
        if (ob) {
          ox += (s == 0 ? ob0.x : s == 1 ? ob0.z : s == 2 ? ob1.x : ob1.z);
          oy += (s == 0 ? ob0.y : s == 1 ? ob0.w : s == 2 ? ob1.y : ob1.w);
        }
        B162 b = f2p(v.x + ox, v.y + oy);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
        zReg[h][nC][s] = o[s];
        float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      *reinterpret_cast<uint4*>(Zmid + sw128(warp * 16 + g + 8 * h, cBase)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }

  // Register-direct 2-shuffle LN (centered variance) + q4Transpose -> overwrite xa[8][4]
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 1); sumZ[h] += __shfl_xor_sync(~0u, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float2 v0 = p2f(*reinterpret_cast<const B162*>(&zReg[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const B162*>(&zReg[1][nC][s]));
      float d0x = v0.x - mean0, d0y = v0.y - mean0;
      float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(~0u, q0, 1); q0 += __shfl_xor_sync(~0u, q0, 2);
  q1 += __shfl_xor_sync(~0u, q1, 1); q1 += __shfl_xor_sync(~0u, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(lnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(lnOffset + cBase + 2 * s));
      float2 v0 = p2f(*reinterpret_cast<const B162*>(&zReg[0][nC][s]));
      float2 v1 = p2f(*reinterpret_cast<const B162*>(&zReg[1][nC][s]));
      hA[s] = live[0] ? pack2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? pack2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  // Phase 2: Fused PairTransition ReLU (+b1, +b2), NC=16, 2 stages of 8 KB, exact F32 accum
  float acc[NT][4] = {};
  const int chunks = I / NC;
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait0();
    __syncthreads();
    if (j + 1 < chunks) issueTr(j + 1, st ^ 1);
    const half *a = W1a(st), *w2 = W2s(st);
    const float2 b1v0 = __ldg(reinterpret_cast<const float2*>(b1 + j * NC + tig * 2));
    const float2 b1v1 = __ldg(reinterpret_cast<const float2*>(b1 + j * NC + 8 + tig * 2));
    float ha[2][4] = {};
    uint32_t fa[2][4];
    ldsm4t(fa[0], a + stageSw<16>(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fa[cur ^ 1], a + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816(ha[0], xa[ks], fa[cur][0], fa[cur][1]);
      mma16816(ha[1], xa[ks], fa[cur][2], fa[cur][3]);
    }
    uint32_t hh[4] = {
      pack2(fmaxf(ha[0][0] + b1v0.x, 0.f), fmaxf(ha[0][1] + b1v0.y, 0.f)),
      pack2(fmaxf(ha[0][2] + b1v0.x, 0.f), fmaxf(ha[0][3] + b1v0.y, 0.f)),
      pack2(fmaxf(ha[1][0] + b1v1.x, 0.f), fmaxf(ha[1][1] + b1v1.y, 0.f)),
      pack2(fmaxf(ha[1][2] + b1v1.x, 0.f), fmaxf(ha[1][3] + b1v1.y, 0.f))
    };
    uint32_t f2[2][4];
    ldsm4t(f2[0], w2 + swW2_128(kl, cl));
#pragma unroll
    for (int et = 0; et < NT; et += 2) {
      const int cur = (et >> 1) & 1;
      if (et + 2 < NT) ldsm4t(f2[cur ^ 1], w2 + swW2_128(kl, (et + 2) * 8 + cl));
      mma16816(acc[et],     hh, f2[cur][0], f2[cur][1]);
      mma16816(acc[et + 1], hh, f2[cur][2], f2[cur][3]);
    }
  }

  // Epilogue: add Zmid from SMEM + b2 + q4Transpose 16B coalesced stores
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const int cBase = nC * 32 + tig * 8;
    const float4 b2_0 = __ldg(reinterpret_cast<const float4*>(b2 + cBase));
    const float4 b2_1 = __ldg(reinterpret_cast<const float4*>(b2 + cBase + 4));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[nC * 4 + s][2 * h + e]);
        q4Transpose(ov[e], lane);
      }
      if (!live[h]) continue;
      size_t gTmp, pIdx;
      idxOf(warp * 16 + g + 8 * h, gTmp, pIdx);
      uint4 zm = *reinterpret_cast<const uint4*>(Zmid + sw128(warp * 16 + g + 8 * h, cBase));
      const uint32_t zs[4] = {zm.x, zm.y, zm.z, zm.w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 z = p2f(*reinterpret_cast<const B162*>(&zs[s]));
        float ax = __uint_as_float(ov[0][s]) + (s == 0 ? b2_0.x : s == 1 ? b2_0.z : s == 2 ? b2_1.x : b2_1.z);
        float ay = __uint_as_float(ov[1][s]) + (s == 0 ? b2_0.y : s == 1 ? b2_0.w : s == 2 ? b2_1.y : b2_1.w);
        B162 b = f2p(z.x + ax, z.y + ay);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<B16*>(pair) + pIdx * C + cBase) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
#else
  (void)gathered; (void)Wout; (void)ob; (void)pair; (void)lnScale; (void)lnOffset;
  (void)W1t; (void)b1; (void)W2; (void)b2; (void)n; (void)r0Chunk; (void)rowsChunk; (void)I;
#endif
}

// Only consume a matching, recoverable error from a clean optional probe.
static bool probeOk(cudaError_t err) {
  if (err == cudaSuccess) return true;
  if ((err == cudaErrorInvalidDeviceFunction || err == cudaErrorNoKernelImageForDevice ||
       err == cudaErrorInvalidValue || err == cudaErrorNotSupported) && cudaPeekAtLastError() == err)
    (void)cudaGetLastError();
  return false;
}

bool ready() {
  cudaFuncAttributes a{};
  if (cudaPeekAtLastError() != cudaSuccess || !probeOk(cudaFuncGetAttributes(&a, af2ToutTin80K))) return false;
  return a.binaryVersion >= 80 && a.binaryVersion != 90 && a.binaryVersion != 100 && a.ptxVersion >= 80 && a.numRegs > 4;
}

#if LF_AF2_PAIRFUSE80_EXT
template<class Kernel>
static bool nativeBridge(Kernel kernel, int cc, size_t bytes) {
  cudaFuncAttributes a{};
  if (cudaPeekAtLastError() != cudaSuccess || !probeOk(cudaFuncGetAttributes(&a, kernel))) return false;
  if (a.binaryVersion != cc || a.ptxVersion < cc || a.numRegs <= 4 || a.maxThreadsPerBlock < 128) return false;
  // Normally 32 KiB fits without opt-in. Configure only on a cold, uncaptured probe.
  return a.maxDynamicSharedSizeBytes >= (int)bytes ||
         probeOk(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

int readyExtensions(int cc, int requested) {
  int mask = 0;
  if ((requested & 1) && nativeBridge(af2ToutGin80K, cc, SMEM_TOUT_GIN)) mask |= 1;
  if ((requested & 2) && nativeBridge(af2GoutGin80K, cc, SMEM_GOUT_GIN)) mask |= 2;
  if ((requested & 4) && nativeBridge(af2GoutTrans80K, cc, SMEM_GOUT_TRANS)) mask |= 4;
  return mask;
}
#endif

void launchToutTin(const B16* prod, const float* cnScale, const float* cnOffset,
                   const half* Woutt, const float* obOut, half* t2, float* pair,
                   const float* mask, const float* inLnScale, const float* inLnOffset,
                   const half* WtIn, const float* biasIn, B16* aIn, B16* bIn,
                   int n, int np, size_t cs, cudaStream_t stream) {
  af2ToutTin80K<<<(unsigned)((cs + 63) / 64), 128, SMEM_TOUT_TIN, stream>>>(
      prod, cnScale, cnOffset, Woutt, obOut, t2, pair, mask,
      inLnScale, inLnOffset, WtIn, biasIn, aIn, bIn, n, np, cs);
}

void launchToutGin(const B16* prod, const float* cnScale, const float* cnOffset,
                   const half* Woutt, const float* obOut, const half* t2In, float* pair,
                   const float* gLnScale, const float* gLnOffset,
                   const half* Wq, const half* Wb, const float* qb,
                   half* qkvgOut, half* biasOut,
                   int n, int np, size_t cs, int heads, int biasStride, cudaStream_t stream) {
  af2ToutGin80K<<<(unsigned)((cs + 63) / 64), 128, SMEM_TOUT_GIN, stream>>>(
      prod, cnScale, cnOffset, Woutt, obOut, t2In, pair,
      gLnScale, gLnOffset, Wq, Wb, qb, qkvgOut, biasOut, n, np, cs, heads, biasStride);
}

void launchGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow,
                   float* pair,
                   const float* gLnScale, const float* gLnOffset,
                   const half* WqCol, const half* WbCol, const float* qbCol,
                   half* qkvgCol, half* biasCol,
                   int n, int heads, int biasStride, bool swapBias, cudaStream_t stream) {
  const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((n + 7) / 8), 1u);
  af2GoutGin80K<<<grid, 128, SMEM_GOUT_GIN, stream>>>(
      gatheredRow, WoutRow, obRow, pair,
      gLnScale, gLnOffset, WqCol, WbCol, qbCol, qkvgCol, biasCol,
      n, heads, biasStride, swapBias);
}

void launchGoutTrans(const half* gathered, const half* Wout, const float* ob,
                     float* pair,
                     const float* lnScale, const float* lnOffset,
                     const half* W1t, const float* b1, const half* W2, const float* b2,
                     int n, size_t r0Chunk, size_t rowsChunk, int I, cudaStream_t stream) {
  const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((rowsChunk + 7) / 8), 1u);
  af2GoutTrans80K<<<grid, 128, SMEM_GOUT_TRANS, stream>>>(
      gathered, Wout, ob, pair, lnScale, lnOffset, W1t, b1, W2, b2, n, r0Chunk, rowsChunk, I);
}

}  // namespace af2pf80
#endif
