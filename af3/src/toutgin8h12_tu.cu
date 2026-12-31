// toutgin8h12_tu.cu - standalone TU for 0-ULP C=128 fused Incoming triOutG8K + Row gin8h12 +
// optional 64-token Seer Q/K mean writer on sm_120 --fp8 --approx=2.
// Phase 1: exact triOutG8K (direct=true, mma8fLegacy, center norm, Wo mma16816, BF16 pair residual)
//          writing updated BF16 pair to global memory AND warp-private SMEM (Ps, dead after ldsm4t).
// Phase 2: exact gin8h12 (noGate=true, tr=false, swap=false) reading updated BF16 pair from SMEM
//          (zero global pair reload!), writing Q (f16), K8 (e4m3), V8t (e4m3 transposed), bias (f16),
//          and optional 0-ULP Seer Q/K 64-token tile means.
// Compiles to empty TU when LF_TOUT_GIN8H_SM12 == 0.
#include "toutgin8h12.h"
#if LF_TOUT_GIN8H_SM12
#include "ln8.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <mutex>

namespace toutgin8h12 {
namespace {

#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 1200 && LN8_DEVICE) || (LF_TOUT_GIN8H_SM121 && __CUDA_ARCH__ == 1210)) && \
    ((__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208)
#define TOUTGIN8H12_DEV 1
#else
#define TOUTGIN8H12_DEV 0
#endif

#if TOUTGIN8H12_DEV
constexpr float XN_SCALE = 16.f;
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cpWait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void stCsU4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma8fLegacy(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8h(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ int swx8(int r, int c) {
  return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15);
}
__device__ __forceinline__ void ldA8(uint32_t (&xa)[4], const unsigned char* Xs, int r0, int ks, int lane) {
  ldsm4(xa, Xs + swx8(r0 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}
__device__ __forceinline__ void ldB8(uint32_t (&fb)[4], const unsigned char* Ws, int n0, int ks, int lane) {
  const int nn = n0 + (lane & 7) + ((lane >> 4) << 3);
  ldsm4(fb, Ws + swx8(nn, ks * 32 + ((lane >> 3) & 1) * 16));
}
__device__ __forceinline__ uint32_t e2(uint32_t h) {
  __half2_raw r;
  r.x = (unsigned short)(h & 0xFFFFu);
  r.y = (unsigned short)(h >> 16);
  return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t mulH2(uint32_t x, __half2 s) {
  const __half2 y = __hmul2(*reinterpret_cast<const __half2*>(&x), s);
  return *reinterpret_cast<const uint32_t*>(&y);
}
__device__ __forceinline__ bool bad(uint32_t h) {
  return (h & 0x7C00u) == 0x7C00u || (h & 0x7C000000u) == 0x7C000000u;
}
#endif

template <bool SEER>
__global__ void __launch_bounds__(WARPS * 32, 1) toutGin8h12K(
    const __nv_bfloat16* __restrict__ prod,
    const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
    const half* __restrict__ Wo,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const __nv_fp8_e4m3* __restrict__ Wg8, float alphaOut,
    __nv_bfloat16* __restrict__ pair,
    const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
    const uint8_t* __restrict__ W8Row, float inv0, float inv1, float inv2,
    const half* __restrict__ WbRow,
    half* __restrict__ outQ, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
    half* __restrict__ bias,
    int n, int np, int heads, int stride, unsigned* __restrict__ pvOvf,
    half* __restrict__ seerQ, half* __restrict__ seerK, float seerQs) {
#if TOUTGIN8H12_DEV
  constexpr int NTH = WARPS * 32;  // 256
  constexpr int KS = C / 16;       // 8
  constexpr int KG = C / 32;       // 4
  constexpr int WQ = 128;
  constexpr int NQ = 512;
  constexpr uint32_t STAGE = 16384u;

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int grp = warp >> 2, sub = warp & 3;

  const unsigned t64PerRow = ((unsigned)n + 63u) >> 6;
  const unsigned nk = t64PerRow << 6;
  const unsigned totalT64 = (unsigned)n * t64PerRow;
  const unsigned blkT64 = blockIdx.x * 2u + (unsigned)grp;
  const bool gLive = blkT64 < totalT64;
  const unsigned gr = gLive ? (blkT64 / t64PerRow) : 0u;
  const unsigned t64 = gLive ? (blkT64 - gr * t64PerRow) : 0u;
  const unsigned p0 = t64 * 64u + (unsigned)sub * 16u;
  const int tileLen = (gLive && p0 < (unsigned)n) ? min(16, n - (int)p0) : 0;
  const int tLen = gLive ? min(64, n - (int)(t64 * 64u)) : 0;

  // ==================== PHASE 1: Incoming triOutG8K (direct=true, row-major) ====================
  half* Ws = reinterpret_cast<half*>(smem);
  unsigned char* Wg = smem + TOG_WG;
  float* cn = reinterpret_cast<float*>(smem + TOG_CN);
  unsigned char* Ps = smem + TOG_PS + (size_t)warp * 4096u;
  unsigned char* Xs = smem + TOG_XS + (size_t)warp * 2048u;
  auto wo = [](int k, int c) { return k * 32 + (c ^ (((k >> 1) & 3) << 3)); };

  for (int t = tid; t < 4 * C * 4; t += NTH) {
    const int k = t >> 2, c = (t & 3) * 8;
    cpAsync16(Ws + wo(k, c), Wo + (size_t)k * 32 + c, true);
  }
  for (int t = tid; t < C * (C / 16); t += NTH) {
    const int r = t >> 3, c = (t & 7) * 16;
    cpAsync16(Wg + swx8(r, c), Wg8 + (size_t)r * C + c, true);
  }
  {
    const size_t plane = (size_t)np * (size_t)np;
    const int t4 = tid & 127, cw = (t4 & 7) >> 1, ch = t4 & 1;
    const unsigned p0cw = t64 * 64u + (unsigned)cw * 16u;
    const bool ok = gLive && (p0cw < (unsigned)np);
    const __nv_bfloat16* src = ok ? (prod + (size_t)gr * (size_t)np + (size_t)p0cw + (size_t)(ch * 8) + (size_t)(t4 >> 3) * plane) : prod;
    unsigned char* dst = smem + TOG_PS + (size_t)(grp * 4 + cw) * 4096u + (size_t)ch * 2048u + (size_t)(t4 >> 3) * 16u;
#pragma unroll
    for (int it = 0; it < C / 16; ++it) {
      cpAsync16(dst + it * 256, ok ? (src + (size_t)(it * 16) * plane) : prod, ok);
    }
  }
  cpCommit();
  if (tid < C) {
    cn[tid] = cnScale[tid];
    cn[C + tid] = cnOffset[tid];
  }

  __nv_bfloat16* const pr = pair + (tileLen ? ((size_t)gr * (size_t)n + (size_t)p0) * C : 0u);
  uint4 res[2][4] = {};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (g + 8 * h < tileLen) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        res[h][q] = *reinterpret_cast<const uint4*>(pr + (g + 8 * h) * C + q * 32 + tig * 8);
      }
    }
  }
  if (tileLen) {
    float4 sc[8], of[8];
    ln8Weights(lnScale, lnOffset, lane, sc, of);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sc[i].x *= XN_SCALE; sc[i].y *= XN_SCALE; sc[i].z *= XN_SCALE; sc[i].w *= XN_SCALE;
      of[i].x *= XN_SCALE; of[i].y *= XN_SCALE; of[i].z *= XN_SCALE; of[i].w *= XN_SCALE;
    }
    ln8Rows8<16, 1>([&](int r) {
      const bool ok = r < tileLen;
      const __nv_bfloat16* x = pr + (ok ? r * C : 0);
      return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
    }, sc, of, 0, lane, [&](int r, int c, float4 y) {
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y.x, y.y), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y.z, y.w), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(Xs + swx8(r, c)) = (lo & 0xFFFFu) | (hi << 16);
    });
  }

  cpWait0();
  __syncthreads();

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = (lane & 1) != 0, o2 = (lane & 2) != 0;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
    const uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
    const uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };
  auto bf2 = [](uint32_t w) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w)); };

  uint32_t xa[KS][4];
  if (tileLen) {
    uint32_t la[KG][4];
#pragma unroll
    for (int ks = 0; ks < KG; ++ks) ldA8(la[ks], Xs, 0, ks, lane);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4t(xa[ks], Ps + ((lane >> 3) & 1) * 2048 + (ks * 16 + (lane & 7) + cl) * 16);
    __syncwarp();  // Ps is now warp-private and free to hold updated BF16 pair rows!

    float m[2], inv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      auto sum = [&](auto f) {
        float s[2][2][2] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float2 v = bf2(xa[ks][h + 2 * e]);
            s[ks & 1][e][0] = f(s[ks & 1][e][0], v.x);
            s[ks & 1][e][1] = f(s[ks & 1][e][1], v.y);
          }
        }
        float a = (s[0][0][0] + s[1][0][0]) + (s[0][1][0] + s[1][1][0]);
        float b = (s[0][0][1] + s[1][0][1]) + (s[0][1][1] + s[1][1][1]);
        a += __shfl_xor_sync(~0u, a, 2); b += __shfl_xor_sync(~0u, b, 2);
        a += __shfl_xor_sync(~0u, a, 1); b += __shfl_xor_sync(~0u, b, 1);
        return a + b;
      };
      const float mean = sum([](float s, float v) { return s + v; }) / C;
      m[h] = mean;
      inv[h] = rsqrtf(sum([=](float s, float v) { const float d = v - mean; return fmaf(d, d, s); }) / C + 1e-5f);
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int k = ks * 16 + e * 8 + tig * 2;
        const float2 s = *reinterpret_cast<const float2*>(cn + k);
        const float2 o = *reinterpret_cast<const float2*>(cn + C + k);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 v = bf2(xa[ks][h + 2 * e]);
          const half2 y = __floats2half2_rn((v.x - m[h]) * inv[h] * s.x + o.x,
                                            (v.y - m[h]) * inv[h] * s.y + o.y);
          xa[ks][h + 2 * e] = *reinterpret_cast<const uint32_t*>(&y);
        }
      }
    }
    __nv_bfloat16* const updS = reinterpret_cast<__nv_bfloat16*>(Ps);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float gl[4][4] = {}, acc[4][4] = {};
#pragma unroll
      for (int ks = 0; ks < KG; ++ks) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t f[4];
          ldB8(f, Wg, q * 32 + e * 16, ks, lane);
          mma8fLegacy(gl[2 * e], la[ks], f[0], f[1]);
          mma8fLegacy(gl[2 * e + 1], la[ks], f[2], f[3]);
        }
      }
      uint32_t gw[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(gl[s][0] * alphaOut, gl[s][1] * alphaOut), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(gl[s][2] * alphaOut, gl[s][3] * alphaOut), __NV_SATFINITE, __NV_E4M3);
        gw[s] = (lo & 0xFFFFu) | (hi << 16);
      }
      turn(gw);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t f[4];
          ldsm4t(f, Ws + q * C * 32 + wo(ks * 16 + kl, e * 16 + cl));
          mma16816(acc[2 * e], xa[ks], f[0], f[1]);
          mma16816(acc[2 * e + 1], xa[ks], f[2], f[3]);
        }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
          turn(ov[e]);
        }
        if (g + 8 * h >= tileLen) continue;
        const uint32_t ps[4] = {res[h][q].x, res[h][q].y, res[h][q].z, res[h][q].w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(h ? (gw[s] >> 16) : (gw[s] & 0xFFFFu)), __NV_E4M3);
          const float2 l = __half22float2(*reinterpret_cast<const half2*>(&r));
          float2 v = bf2(ps[s]);
          v.x += __uint_as_float(ov[0][s]) * sigmH(l.x);
          v.y += __uint_as_float(ov[1][s]) * sigmH(l.y);
          const __nv_bfloat162 b = __floats2bfloat162_rn(v.x, v.y);
          o[s] = *reinterpret_cast<const uint32_t*>(&b);
        }
        const uint4 outV = make_uint4(o[0], o[1], o[2], o[3]);
        const int off = (g + 8 * h) * C + q * 32 + tig * 8;
        stCsU4(pr + off, outV);
        *reinterpret_cast<uint4*>(updS + off) = outV;
      }
    }
  }
  __syncthreads();

  // ==================== PHASE 2: Row gin8h12 (noGate=true, tr=false, swap=false) + optional Seer ====================
  // SMEM layout in Phase 2:
  //   [0, 16384):      stage 0 (W8 Q/K/V e4m3)
  //   [16384, 49152):  Xs16 (8 warps x 4096 B) during LN+ldsm4, then stage 1 [16384, 32768) + Ys [32768, 49152)
  //   [49152, 51200):  SeerRed (2 groups x 1024 B) during emit (after Ps/Upd is consumed)
  //   [50176, 82944):  Ps/Upd (8 warps x 4096 B, updated BF16 pair from Phase 1; consumed during LN, dead before emit!)
  auto issueW8 = [&](int s, int stIdx) {
    const uint32_t dstBase = sb + (uint32_t)stIdx * STAGE;
    const uint8_t* const src = W8Row + (size_t)s * 16384u;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int u = tid + it * NTH;
      const int r = u >> 3, c = u & 7;
      cp16(dstBase + (uint32_t)r * 128u + ((uint32_t)(c ^ (r & 7)) << 4), src + (size_t)u * 16u);
    }
    cpCommit();
  };
  issueW8(0, 0);

  unsigned char* const Xs16 = smem + STAGE;
  {
    const __nv_bfloat16* const updS = reinterpret_cast<const __nv_bfloat16*>(Ps);
    float4 scG[8], ofG[8];
    ln8Weights(gLnScale, gLnOffset, lane, scG, ofG);
    ln8Rows8<16, 1>([&](int r) {
      const bool ok = r < tileLen;
      const __nv_bfloat16* x = updS + (ok ? r * C : 0);
      return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
    }, scG, ofG, 0, lane, [&](int r, int c, float4 y) {
      const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
      *reinterpret_cast<uint2*>(Xs16 + (warp * 16 + r) * 256 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    });
  }
  __syncwarp();
  {
    const uint32_t xLane = (uint32_t)(warp * 16 + (lane & 15)) * 256u + ((uint32_t)((lane >> 4) ^ (lane & 7)) << 4);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4u(xa[ks], sb + STAGE + (xLane ^ ((uint32_t)ks << 5)));
  }
  __syncwarp();  // Ps/Upd is now dead for this warp; use Ps as coalesced bias staging!

  // Pair bias (exact gin8h12 / gridInK: f32 sums of xa x WbRow from L1; !tr && !swap -> coalesced along p0 + r)
  if (bias) {
    float bacc[4] = {};
    const unsigned short* const wb = reinterpret_cast<const unsigned short*>(WbRow);
    auto bf = [&](int k, int col) -> uint32_t {
      return (uint32_t)__ldg(wb + k * 16 + col) | ((uint32_t)__ldg(wb + (k + 1) * 16 + col) << 16);
    };
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) mma16816(bacc, xa[ks], bf(ks * 16 + 2 * tig, g), bf(ks * 16 + 8 + 2 * tig, g));
    half* Bs = reinterpret_cast<half*>(Ps);
    const int h0 = tig * 2;
    Bs[h0 * 20 + g] = __float2half(LOG2E * bacc[0]);
    Bs[(h0 + 1) * 20 + g] = __float2half(LOG2E * bacc[1]);
    Bs[h0 * 20 + g + 8] = __float2half(LOG2E * bacc[2]);
    Bs[(h0 + 1) * 20 + g + 8] = __float2half(LOG2E * bacc[3]);
    __syncwarp();
    const int r = lane & 15;
    if (r < tileLen) {
      const size_t base = (size_t)gr * (size_t)stride + (size_t)(p0 + (unsigned)r);
      const size_t hStep = (size_t)n * (size_t)stride;
      for (int h = lane >> 4; h < heads; h += 2) bias[(size_t)h * hStep + base] = Bs[h * 20 + r];
    }
  }

  // Convert f16 xa[8][4] -> e4m3 xa8[4][4] (exact gin8h12)
  uint32_t xa8[4][4];
  {
    const int src = (lane & ~3) | ((lane & 1) << 1);
    const uint32_t sel = tig < 2 ? 0x5410u : 0x7632u;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int rg = 0; rg < 2; ++rg) {
        const uint32_t w = e2(xa[ks][rg]) | (e2(xa[ks][rg + 2]) << 16);
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, w, src), hi = __shfl_sync(0xFFFFFFFFu, w, src | 1);
        xa8[ks >> 1][2 * (ks & 1) + rg] = __byte_perm(lo, hi, sel);
      }
    }
  }

  cpWait0();
  __syncthreads();  // W8[0] landed; Xs16 and Ps/Bs dead -> stage 1 [16K,32K), Ys [32K,48K), SeerRed [48K,50K) ready!
  issueW8(1, 1);

  unsigned char* const ys = smem + 2u * STAGE + (size_t)warp * 2048u;
  bool ovf = false;
  const uint32_t bLane8 = (uint32_t)(lane & 7) * 128u + ((uint32_t)((lane >> 3) ^ (lane & 7)) << 4);

  auto emit = [&](uint32_t (&acc)[8][2], int s, int col, __half2 iv) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int off = ((t ^ g) << 4) + tig * 4;
      *reinterpret_cast<uint32_t*>(ys + g * 128 + off) = acc[t][0];
      *reinterpret_cast<uint32_t*>(ys + (g + 8) * 128 + off) = acc[t][1];
    }
    __syncwarp();
    if (s == 2) {
      if (gLive) {
        uint32_t b[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const uint32_t x = mulH2(*reinterpret_cast<const uint32_t*>(ys + i * 128 + (((lane >> 2) ^ (i & 7)) << 4) + (lane & 3) * 4), iv);
          const bool in = i < tileLen;
          if (in && bad(x)) ovf = true;
          b[i] = in ? e2(x) : 0u;
        }
        uint32_t w0[4], w1[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t x0 = b[2 * w], x1 = b[2 * w + 1], x2 = b[2 * w + 8], x3 = b[2 * w + 9];
          w0[w] = (x0 & 0xFFu) | ((x1 & 0xFFu) << 8) | ((x2 & 0xFFu) << 16) | ((x3 & 0xFFu) << 24);
          w1[w] = ((x0 >> 8) & 0xFFu) | (((x1 >> 8) & 0xFFu) << 8) | (((x2 >> 8) & 0xFFu) << 16) | (((x3 >> 8) & 0xFFu) << 24);
        }
        uint8_t* cl = vt8 + ((size_t)gr * WQ + col + lane * 2) * (size_t)nk;
        *reinterpret_cast<uint4*>(cl + p0) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
        *reinterpret_cast<uint4*>(cl + nk + p0) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
      }
      __syncwarp();
      return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = i * 4 + (lane >> 3), c = lane & 7;
      if (r >= tileLen) continue;
      unsigned char* const cell = ys + r * 128 + ((c ^ (r & 7)) << 4);
      uint4 h = *reinterpret_cast<const uint4*>(cell);
      h.x = mulH2(h.x, iv); h.y = mulH2(h.y, iv); h.z = mulH2(h.z, iv); h.w = mulH2(h.w, iv);
      if (bad(h.x) || bad(h.y) || bad(h.z) || bad(h.w)) { ovf = true; continue; }
      const size_t wr = (size_t)gr * (size_t)n + (size_t)(p0 + (unsigned)r);
      if (s == 1) {
        const uint2 p8 = make_uint2(e2(h.x) | (e2(h.y) << 16), e2(h.z) | (e2(h.w) << 16));
        *reinterpret_cast<uint2*>(k8 + wr * WQ + col + c * 8) = p8;
        if constexpr (SEER) { *reinterpret_cast<uint2*>(cell) = p8; }
      } else {
        *reinterpret_cast<uint4*>(outQ + wr * NQ + col + c * 8) = h;
        if constexpr (SEER) { *reinterpret_cast<uint4*>(cell) = h; }
      }
    }
    if constexpr (SEER) {
      auto grpSync = [&]() { asm volatile("barrier.cta.sync %0, 128;" :: "r"(1 + grp) : "memory"); };
      grpSync();
      float s0 = 0.f, s1 = 0.f;
      if (gLive) {
        const unsigned char* const baseY = smem + 2u * STAGE + (size_t)(grp * 4) * 2048u;
        const int col2 = lane * 2, cBlk = col2 >> 3, cSub = col2 & 7;
        if (s == 0) {
#pragma unroll 4
          for (int j = sub; j < tLen; j += 4) {
            const int sW = j >> 4, sR = j & 15;
            const half2 hv = *reinterpret_cast<const half2*>(baseY + (size_t)sW * 2048u + (size_t)sR * 128u + (size_t)((cBlk ^ (sR & 7)) << 4) + (size_t)cSub * 2u);
            const float2 fv = __half22float2(hv);
            s0 += fv.x; s1 += fv.y;
          }
        } else {
#pragma unroll 4
          for (int j = sub; j < tLen; j += 4) {
            const int sW = j >> 4, sR = j & 15;
            const uint16_t e16 = *reinterpret_cast<const uint16_t*>(baseY + (size_t)sW * 2048u + (size_t)sR * 128u + (size_t)((cBlk ^ (sR & 7)) << 4) + (size_t)cSub);
            uint32_t h01;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h01) : "h"(e16));
            const float2 fv = __half22float2(*reinterpret_cast<const half2*>(&h01));
            s0 += fv.x; s1 += fv.y;
          }
        }
      }
      float2* const red = reinterpret_cast<float2*>(smem + 3u * STAGE + (size_t)grp * 1024u);
      if (gLive) red[sub * 32 + lane] = make_float2(s0, s1);
      grpSync();
      if (gLive && sub == 0) {
        const float2 a = red[lane], b = red[32 + lane], c = red[64 + lane], d = red[96 + lane];
        const float invLen = 1.f / fmaxf((float)tLen, 1.f);
        const float sc = (s == 0) ? (seerQs * invLen) : invLen;
        const half2 h01 = __floats2half2_rn((a.x + b.x + c.x + d.x) * sc, (a.y + b.y + c.y + d.y) * sc);
        half* const dst = (s == 0) ? seerQ : seerK;
        const size_t outOff = ((size_t)gr * (size_t)t64PerRow + (size_t)t64) * 128u + (size_t)col + (size_t)(lane * 2);
        *reinterpret_cast<half2*>(dst + outOff) = h01;
      }
      grpSync();
    } else {
      __syncwarp();
    }
  };

#pragma unroll 1
  for (int s = 0; s < 3; ++s) {
    if (s > 0) {
      cpWait0();
      __syncthreads();
      if (s + 1 < 3) issueW8(s + 1, (s + 1) & 1);
    }
    const uint32_t stAddr = sb + (uint32_t)(s & 1) * STAGE;
    const __half2 iv = __float2half2_rn(s == 0 ? inv0 : (s == 1 ? inv1 : inv2));
#pragma unroll 1
    for (int hf = 0; hf < 2; ++hf) {
      const uint32_t subAddr = stAddr + (uint32_t)hf * 8192u;
      uint32_t acc[8][2];
#pragma unroll
      for (int t = 0; t < 8; ++t) { acc[t][0] = acc[t][1] = 0u; }
      uint32_t f[2][4];
      ldsm4u(f[0], subAddr + bLane8);
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int cur = (k2 * 8 + nt) & 1;
          if (nt + 1 < 8) ldsm4u(f[cur ^ 1], subAddr + (uint32_t)(nt + 1) * 1024u + (bLane8 ^ ((uint32_t)k2 << 6)));
          else if (k2 + 1 < 2) ldsm4u(f[cur ^ 1], subAddr + (bLane8 ^ ((uint32_t)(k2 + 1) << 6)));
          mma8h(acc[nt], xa8[2 * k2], f[cur][0], f[cur][1]);
          mma8h(acc[nt], xa8[2 * k2 + 1], f[cur][2], f[cur][3]);
        }
      }
      emit(acc, s, hf * 64, iv);
    }
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wo; (void)lnScale; (void)lnOffset; (void)Wg8; (void)alphaOut;
  (void)pair; (void)gLnScale; (void)gLnOffset; (void)W8Row; (void)inv0; (void)inv1; (void)inv2; (void)WbRow;
  (void)outQ; (void)k8; (void)vt8; (void)bias; (void)n; (void)np; (void)heads; (void)stride; (void)pvOvf;
  (void)seerQ; (void)seerK; (void)seerQs;
#endif
}

}  // namespace

bool ready() {
  int dev = 0, maj = 0, min = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj != 12 || !(min == 0 || (LF_TOUT_GIN8H_SM121 && min == 1)) || (size_t)maxSmem < SMEM) return false;
  static std::mutex mu;
  const auto checkOne = [maxSmem](auto k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (a.ptxVersion < 120 || a.numRegs <= 4 || (size_t)a.sharedSizeBytes + SMEM > (size_t)maxSmem) {
      return false;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  return checkOne(toutGin8h12K<false>) && checkOne(toutGin8h12K<true>);
}

bool launch(const __nv_bfloat16* prod,
            const float* cnScale, const float* cnOffset, const half* Wo,
            const float* lnScale, const float* lnOffset,
            const __nv_fp8_e4m3* Wg8, float alphaOut,
            void* pair,
            const float* gLnScale, const float* gLnOffset,
            const uint8_t* W8Row, const float invRow[3], const half* WbRow,
            half* outQ, uint8_t* k8, uint8_t* vt8, half* bias,
            int n, int np, int heads, int stride, unsigned* pvOvf,
            half* seerQ, half* seerK, float seerQs,
            cudaStream_t stream) {
  if (n <= 0 || np < n || (np & 15) != 0 || heads <= 0 || heads > 8 || stride < n || (stride & 7) != 0) return false;
  if (!prod || !cnScale || !cnOffset || !Wo || !lnScale || !lnOffset || !Wg8 || !pair ||
      !gLnScale || !gLnOffset || !W8Row || !invRow || !WbRow || !outQ || !k8 || !vt8 || !bias)
    return false;
  if ((((uintptr_t)prod | (uintptr_t)cnScale | (uintptr_t)cnOffset | (uintptr_t)Wo |
        (uintptr_t)lnScale | (uintptr_t)lnOffset | (uintptr_t)Wg8 | (uintptr_t)pair |
        (uintptr_t)gLnScale | (uintptr_t)gLnOffset | (uintptr_t)W8Row | (uintptr_t)WbRow |
        (uintptr_t)outQ | (uintptr_t)vt8 | (uintptr_t)bias) & 15u) != 0 ||
      ((uintptr_t)k8 & 7u) != 0)
    return false;
  const bool doSeer = (seerQ != nullptr && seerK != nullptr);
  if (doSeer && (seerQ == seerK || (((uintptr_t)seerQ | (uintptr_t)seerK) & 3u) != 0)) return false;
  const unsigned t64PerRow = ((unsigned)n + 63u) >> 6;
  const uint64_t totalT64 = (uint64_t)(unsigned)n * (uint64_t)t64PerRow;
  const uint64_t blocks = (totalT64 + 1ull) >> 1;
  if (blocks == 0ull || blocks > 2147483647ull) return false;
  const auto go = [&](auto k) {
    k<<<(unsigned)blocks, WARPS * 32, SMEM, stream>>>(
        prod, cnScale, cnOffset, Wo, lnScale, lnOffset, Wg8, alphaOut,
        reinterpret_cast<__nv_bfloat16*>(pair),
        gLnScale, gLnOffset, W8Row, invRow[0], invRow[1], invRow[2], WbRow,
        outQ, k8, vt8, bias, n, np, heads, stride, pvOvf, seerQ, seerK, seerQs);
  };
  if (doSeer) go(toutGin8h12K<true>);
  else go(toutGin8h12K<false>);
  return true;
}

}  // namespace toutgin8h12
#endif
