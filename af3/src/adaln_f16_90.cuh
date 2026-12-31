// The denoiser's residual add and adaptive LayerNorm with the residual kept as f16 / 64 (WARP's gatedAddAdaLnW32K<ACT_F16, FAST_A2,
// SH_COND> on opus-55-opt-h100, their #514 and #1072): f16 pairs from the load to the store, no conversion on the way. The BF16 residual
// has 8 significant bits, this one 11 for anything above 0.004 (range 4.2e6). The gate, the scale and the shift of a token are read and
// squashed once, by three of the block's five warps, into shared memory; the five samples read them after the wait.
// --approx on a Hopper card, five samples, to 448 tokens. LF_ADALN_F16=0: gatedAddAdaLnW8K, the residual in BF16.
#pragma once
#include "kshard.h"
#ifndef LF_ADALN_F16
#define LF_ADALN_F16 0       // (off: alone, OpenBind-0 --fp8 --approx loses 0.8 points of mean DockQ and Mol-1 0.3 on FoldBench up to 448 tokens)
#endif
#ifndef LF_ADALN_F16_MAX
#define LF_ADALN_F16_MAX 448
#endif
#ifndef LF_QKV_HAD256
#define LF_QKV_HAD256 2
#endif
#ifndef LF_QKV_HAD256_H2
#define LF_QKV_HAD256_H2 1
#endif
namespace adaf16 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#define LF_ADAF16_ON 1
#endif
__device__ __forceinline__ __half2 h2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t u2(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
// sigmoid(x) 2 c
__device__ __forceinline__ uint32_t sig(uint32_t x, __half2 c) {
#ifdef LF_ADAF16_ON
  const uint32_t hx = u2(__hmul2(h2(x), __float2half2_rn(0.5f))); uint32_t t;
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(hx));
  return u2(__hfma2(c, h2(t), c));
#else
  return x;
#endif
}
__device__ __forceinline__ uint4 sig4(uint4 u, __half2 c) { return make_uint4(sig(u.x, c), sig(u.y, c), sig(u.z, c), sig(u.w, c)); }
__device__ __forceinline__ uint32_t e4m3x4(uint32_t a, uint32_t b) {
#ifdef LF_ADAF16_ON
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(lo) : "r"(a));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(hi) : "r"(b));
  return (uint32_t)lo | ((uint32_t)hi << 16);
#else
  return a;
#endif
}
// MODE 0: f16 out. 1: e4m3 at e8. 2: e4m3 at a scale a row (and the f16 row if out is given). ADROP: gatedAddAdaLnW8K's rounding of the f16 row
template <int MODE, int ADROP = 0, bool HAD = (LF_QKV_HAD256 == 1)>
__global__ void __launch_bounds__(160, 8)
gatedAddAdaLnF16K(half* __restrict__ act, const half* y, const half* gate, int ldg, const half* scale, const half* shift, int lds,
                  half* out, int period, float e8, uint64_t aProp, uint8_t* __restrict__ dual8, float* __restrict__ dualSc)
#if LF_OWN_DIFF
{
#ifdef LF_ADAF16_ON
  uint64_t aPol;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; gate += dtOff.y; }
  __shared__ uint4 sCond[3][3][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned token = blockIdx.x, c0 = (unsigned)lane * 8, row = (unsigned)warp * (unsigned)period + token, base = row * 768u + c0;
  uint32_t a[3][4];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    const uint4* ap = reinterpret_cast<const uint4*>(act + base + h * 256);
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(a[h][0]), "=r"(a[h][1]), "=r"(a[h][2]), "=r"(a[h][3]) : "l"(ap) : "memory");
  }
  if (warp < 3) {
    const half* src = warp == 0 ? gate + (size_t)token * (unsigned)ldg : warp == 1 ? scale + (size_t)token * (unsigned)lds : shift + (size_t)token * (unsigned)lds;
    const __half2 c = __float2half2_rn(warp == 0 ? 0.5f / 64.f : 0.5f);
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      const uint4 v = __ldca(reinterpret_cast<const uint4*>(src + c0 + h * 256));
      sCond[warp][h][lane] = warp == 2 ? v : sig4(v, c);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  uint4 upd[3];
#pragma unroll
  for (int h = 0; h < 3; ++h) upd[h] = *reinterpret_cast<const uint4*>(y + base + h * 256);
  float s = 0.f, ss = 0.f;
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    const uint4 g = sCond[0][h][lane];
    a[h][0] = u2(__hfma2(h2(upd[h].x), h2(g.x), h2(a[h][0]))); a[h][1] = u2(__hfma2(h2(upd[h].y), h2(g.y), h2(a[h][1])));
    a[h][2] = u2(__hfma2(h2(upd[h].z), h2(g.z), h2(a[h][2]))); a[h][3] = u2(__hfma2(h2(upd[h].w), h2(g.w), h2(a[h][3])));
    uint4* ap = reinterpret_cast<uint4*>(act + base + h * 256);
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n" :: "l"(ap), "r"(a[h][0]), "r"(a[h][1]), "r"(a[h][2]), "r"(a[h][3]), "l"(aPol) : "memory");
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2(a[h][j]));
      s += f.x + f.y; ss += fmaf(f.x, f.x, f.y * f.y);
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  const float mean = s * (1.f / 768.f);
  const float inv = rsqrtf(fmaxf(ss * (1.f / 768.f) - mean * mean, 0.f) + 1e-5f / 4096.f);       // (at most 20,238)
  const __half2 inv2 = __float2half2_rn(inv), mean2 = __float2half2_rn(mean), e2 = __float2half2_rn(e8);
  uint32_t mx = 0u;
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    const uint4 sc = sCond[1][h][lane], sh = sCond[2][h][lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t cs = j == 0 ? sc.x : j == 1 ? sc.y : j == 2 ? sc.z : sc.w, cb = j == 0 ? sh.x : j == 1 ? sh.y : j == 2 ? sh.z : sh.w;
      a[h][j] = u2(__hfma2(__hmul2(h2(cs), inv2), __hsub2(h2(a[h][j]), mean2), h2(cb)));
      if constexpr (MODE == 2 && !HAD) { const uint32_t m = a[h][j] & 0x7fff7fffu; asm("max.u16x2 %0, %0, %1;\n" : "+r"(mx) : "r"(m)); }   // (as integers: a NaN is the largest)
    }
    if (MODE == 0 || (MODE == 2 && out)) {
      uint4 pk = make_uint4(a[h][0], a[h][1], a[h][2], a[h][3]);
      if constexpr (ADROP > 0) {
        constexpr uint32_t kHalf = ((1u << (ADROP - 1)) - 1u) * 0x00010001u, kMask = (~((1u << ADROP) - 1u) & 0xffffu) * 0x00010001u;
        const __half2 lim = __float2half2_rn(64512.f);
        auto r2 = [&](uint32_t u) -> uint32_t { return __hblt2(__habs2(h2(u)), lim) ? (u + kHalf + ((u >> ADROP) & 0x00010001u)) & kMask : u; };
        pk.x = r2(pk.x); pk.y = r2(pk.y); pk.z = r2(pk.z); pk.w = r2(pk.w);
      }
      *reinterpret_cast<uint4*>(out + base + h * 256) = pk;
    }
    if constexpr (MODE == 1)
      *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + base + h * 256) =
          make_uint2(e4m3x4(u2(__hmul2(h2(a[h][0]), e2)), u2(__hmul2(h2(a[h][1]), e2))), e4m3x4(u2(__hmul2(h2(a[h][2]), e2)), u2(__hmul2(h2(a[h][3]), e2))));
  }
  if constexpr (MODE == 2) {
#if LF_QKV_HAD256
    if constexpr (HAD) {
      mx = 0u;
#if LF_QKV_HAD256_H2
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        qkvWht256Lane8H2(a[h], lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t m = a[h][j] & 0x7fff7fffu;
          asm("max.u16x2 %0, %0, %1;\n" : "+r"(mx) : "r"(m));
        }
      }
#else
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        float fv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(h2(a[h][j]));
          fv[2 * j] = f.x; fv[2 * j + 1] = f.y;
        }
        qkvWht256Lane8(fv, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          a[h][j] = u2(__floats2half2_rn(fv[2 * j], fv[2 * j + 1]));
          const uint32_t m = a[h][j] & 0x7fff7fffu;
          asm("max.u16x2 %0, %0, %1;\n" : "+r"(mx) : "r"(m));
        }
      }
#endif
    }
#endif
    uint32_t m1 = max(mx >> 16, mx & 0xffffu);
    m1 = __reduce_max_sync(~0u, m1);
    const float rowMax = __half2float(*reinterpret_cast<const half*>(&m1));
    // (a scale an f16 holds: a row whose largest value is under 416 / 65,504 keeps less of e4m3's range)
    const float sc = m1 >= 0x7c00u ? NAN : rowMax > 1e-6f ? fminf(416.f / rowMax, 65504.f) : 1.f;
    const float scH = __half2float(__float2half(sc));                       // (the scale the products see)
    if (lane == 0) dualSc[row] = 1.f / scH;
    const __half2 sc2 = __float2half2_rn(scH);
#pragma unroll
    for (int h = 0; h < 3; ++h)
      *reinterpret_cast<uint2*>(dual8 + base + h * 256) =
          make_uint2(e4m3x4(u2(__hmul2(h2(a[h][0]), sc2)), u2(__hmul2(h2(a[h][1]), sc2))), e4m3x4(u2(__hmul2(h2(a[h][2]), sc2)), u2(__hmul2(h2(a[h][3]), sc2))));
  }
#endif
}
#else
;
#endif

#ifndef LF_ADALN_A2_WARP90
#define LF_ADALN_A2_WARP90 0
#endif
#if LF_ADALN_A2_WARP90 && defined(LF_AF3_MAIN_TU)
// gatedAddAdaLnTokK<false,false,true,true,true> for a byte-only QKV input. Keep
// the BF16 residual, A2 arithmetic and per-row scales. One warp now owns a sample's
// entire row, so neither the moments nor the peak need a block-wide exchange.
template <bool HAD>
__global__ void __launch_bounds__(160, 5)
gatedAddAdaLnA2WarpK(__nv_bfloat16* __restrict__ act, const half* y, const half* gate, int ldg,
                     const half* scale, const half* shift, int lds, int period, uint64_t aProp,
                     uint8_t* __restrict__ dual8, float* __restrict__ dualSc)
#if LF_OWN_DIFF
{
#ifdef LF_ADAF16_ON
  uint64_t aPol;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
  const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
  scale += dtOff.x; shift += dtOff.x; gate += dtOff.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned token = blockIdx.x, row = warp * (unsigned)period + token;
  const unsigned c = lane * 8, base = row * 768u + c;
  __shared__ uint4 cond[3][3][32];
  uint4 v[3], upd[3];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    const uint4* p = reinterpret_cast<const uint4*>(act + base + h * 256);
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v[h].x), "=r"(v[h].y), "=r"(v[h].z), "=r"(v[h].w) : "l"(p) : "memory");
  }
  if (warp < 3) {
    const half* src = warp == 0 ? gate + (size_t)token * ldg :
                      (warp == 1 ? scale : shift) + (size_t)token * lds;
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      uint4 z = __ldca(reinterpret_cast<const uint4*>(src + c + h * 256));
      if (warp != 2) z = sig4(z, __float2half2_rn(0.5f));
      cond[warp][h][lane] = z;
    }
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
#pragma unroll
  for (int h = 0; h < 3; ++h) upd[h] = *reinterpret_cast<const uint4*>(y + base + h * 256);

  // The original lane pair sums adjacent groups of four. Its second h (128
  // channels away) becomes XOR 16 here, followed by the original XORs / 2.
  float s[3], ss[3];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    const uint4 g = cond[0][h][lane];
    float t[2], tt[2];
    uint2 st[2], vu[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float4 a = affn90::bf2f4(j ? make_uint2(v[h].z, v[h].w) : make_uint2(v[h].x, v[h].y));
      const float2 d0 = __half22float2(__hmul2(h2(j ? upd[h].z : upd[h].x), h2(j ? g.z : g.x)));
      const float2 d1 = __half22float2(__hmul2(h2(j ? upd[h].w : upd[h].y), h2(j ? g.w : g.y)));
      a.x += d0.x; a.y += d0.y; a.z += d1.x; a.w += d1.y;
      st[j] = affn90::f42bf2(a);
      vu[j] = make_uint2(u2(__floats2half2_rn(a.x, a.y)), u2(__floats2half2_rn(a.z, a.w)));
      t[j] = a.x + a.y + a.z + a.w;
      tt[j] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    uint4* p = reinterpret_cast<uint4*>(act + base + h * 256);
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n" ::
                 "l"(p), "r"(st[0].x), "r"(st[0].y), "r"(st[1].x), "r"(st[1].y), "l"(aPol) : "memory");
    v[h] = make_uint4(vu[0].x, vu[0].y, vu[1].x, vu[1].y);
    // TokK adds its first pair of four-channel sums to +0, including for signed zero.
    s[h] = 0.f + (t[0] + t[1]); ss[h] = 0.f + (tt[0] + tt[1]);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
#pragma unroll
    for (int h = 0; h < 3; ++h) { s[h] += __shfl_xor_sync(~0u, s[h], o); ss[h] += __shfl_xor_sync(~0u, ss[h], o); }
  }
  const float mean = (s[0] + s[1] + s[2]) * (1.f / 768.f);
  const float inv = rsqrtf(fmaxf((ss[0] + ss[1] + ss[2]) * (1.f / 768.f) - mean * mean, 0.f) + 1e-5f);
  const __half2 negMean = __float2half2_rn(-mean), invH = __float2half2_rn(inv);
  uint32_t mx = 0;
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    const uint4 sc = cond[1][h][lane], sh = cond[2][h][lane];
    v[h].x = gaaAdaH2(v[h].x, negMean, invH, sc.x, sh.x);
    v[h].y = gaaAdaH2(v[h].y, negMean, invH, sc.y, sh.y);
    v[h].z = gaaAdaH2(v[h].z, negMean, invH, sc.z, sh.z);
    v[h].w = gaaAdaH2(v[h].w, negMean, invH, sc.w, sh.w);
    if constexpr (!HAD) {
      const uint32_t a = gaaAbsMaxH2(v[h].x, v[h].y), b = gaaAbsMaxH2(v[h].z, v[h].w);
      mx = gaaAbsMaxH2(mx, gaaAbsMaxH2(a, b));
    }
  }
#if LF_QKV_HAD256
  if constexpr (HAD) {
    mx = 0u;
#if LF_QKV_HAD256_H2
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      uint32_t u[4] = { v[h].x, v[h].y, v[h].z, v[h].w };
      qkvWht256Lane8H2(u, lane);
      v[h] = make_uint4(u[0], u[1], u[2], u[3]);
      const uint32_t a = gaaAbsMaxH2(u[0], u[1]), b = gaaAbsMaxH2(u[2], u[3]);
      mx = gaaAbsMaxH2(mx, gaaAbsMaxH2(a, b));
    }
#else
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      const float2 f0 = __half22float2(h2(v[h].x)), f1 = __half22float2(h2(v[h].y));
      const float2 f2 = __half22float2(h2(v[h].z)), f3 = __half22float2(h2(v[h].w));
      float fv[8] = { f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y };
      qkvWht256Lane8(fv, lane);
      v[h].x = u2(__floats2half2_rn(fv[0], fv[1]));
      v[h].y = u2(__floats2half2_rn(fv[2], fv[3]));
      v[h].z = u2(__floats2half2_rn(fv[4], fv[5]));
      v[h].w = u2(__floats2half2_rn(fv[6], fv[7]));
      const uint32_t a = gaaAbsMaxH2(v[h].x, v[h].y), b = gaaAbsMaxH2(v[h].z, v[h].w);
      mx = gaaAbsMaxH2(mx, gaaAbsMaxH2(a, b));
    }
#endif
  }
#endif
  const uint32_t peak = __reduce_max_sync(~0u, max(mx >> 16, mx & 0xffffu));
  const uint16_t p16 = (uint16_t)peak;
  const float amax = __half2float(*reinterpret_cast<const half*>(&p16));
  const float sc = peak >= 0x7c00u ? NAN : (amax > 1e-6f ? fminf(416.f / amax, 65504.f) : 1.f);
  if (!lane) dualSc[row] = 1.f / sc;  // TokK takes the reciprocal before conversion to half.
  const __half2 q = __float2half2_rn(sc);
#pragma unroll
  for (int h = 0; h < 3; ++h)
    *reinterpret_cast<uint2*>(dual8 + base + h * 256) =
        make_uint2(e4m3x4(gaaMulH2(v[h].x, q), gaaMulH2(v[h].y, q)),
                   e4m3x4(gaaMulH2(v[h].z, q), gaaMulH2(v[h].w, q)));
#endif
}
#else
;
#endif
#endif
}  // namespace adaf16
