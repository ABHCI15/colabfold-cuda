// ef2triprod8h_tu.cu - Ada (sm_89) mma8h e4m3.e4m3.f16 triangle contraction (128x128, KC=64, ST=3, MINB=2)
// with Cauchy-Schwarz downscale-only per-channel power-of-2 prescaling baked into projection E4M3 tiles.
// Compiles cleanly across all target archs; emits zero device code outside sm_89 and zero symbols when
// LF_EF2_TRIPROD8H_SM89=0.
#include "ef2triprod8h.h"
#if LF_EF2_TRIPROD8H_SM89

namespace ef2triprod8h {
namespace {
using F8 = __nv_fp8_e4m3;
using B16 = __nv_bfloat16;
using B162 = __nv_bfloat162;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890) && \
    ((__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208)
#define EF2_TRIPROD8H_SM89_DEV 1
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
// Non-volatile mma8hZ allows overlapping ldsm4(fb1) with ks=0 MMAs; volatile mma8hC pins the per-n2 boundary
// so ptxas cannot hoard t16 across unrolled n2 iterations and spill.
__device__ __forceinline__ void mma8hZ(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};"
      : "=r"(c[0]), "=r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0u), "r"(0u));
}
__device__ __forceinline__ void mma8hC(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void promoteH2(float (&dst)[4], const uint32_t (&src)[2]) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&src[0]));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&src[1]));
  dst[0] += f0.x;
  dst[1] += f0.y;
  dst[2] += f1.x;
  dst[3] += f1.y;
}
__device__ __forceinline__ bool badBf2(uint32_t w) {
  return ((w & 0x7F80u) == 0x7F80u) || ((w & 0x7F800000u) == 0x7F800000u);
}
#else
#define EF2_TRIPROD8H_SM89_DEV 0
#endif

// Downscale-only (s >= 0) per-channel power-of-2 shift from original FP16 projection weights
// via the Cauchy-Schwarz bound over LayerNorm'd inputs (sum_k z_k^2 < C).
// sc[0, C): a's 2^-s, sc[C, 2C): b's, sc[2C, 3C): 2^(s_a + s_b). One warp per projection column (2c: a, 2c+1: b).
__global__ void scalesK(const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ Wp,
                        int C, float* __restrict__ sc, int* __restrict__ sh) {
  const int col = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)), lane = (int)threadIdx.x & 31;
  if (col >= 2 * C) return;
  float ss = 0.f, ob = 0.f;
  for (int k = lane; k < C; k += 32) {
    const float w = __half2float(Wp[(size_t)k * 2 * C + col]);
    const float gw = lnS[k] * w;
    ss = fmaf(gw, gw, ss);
    ob += fabsf(lnO[k] * w);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    ss += __shfl_xor_sync(~0u, ss, o);
    ob += __shfl_xor_sync(~0u, ob, o);
  }
  if (lane) return;
  const float B = 1.15f * (sqrtf((float)C * ss) + ob) + 0.5f;
  int s = 0;
  if (B > 0.f && B < 3.0e38f) {
    const int e = (int)((__float_as_uint(B) >> 23) & 0xFF) - 127;
    s = e - 3;
    if (s < 0) s = 0;
    if (s > 60) s = 60;
  }
  const int c = col >> 1, side = col & 1;
  sc[side * C + c] = __uint_as_float((uint32_t)(127 - s) << 23);
  sh[side * C + c] = s;
}

__global__ void scalesJoinK(const int* __restrict__ sh, int C, float* __restrict__ sc) {
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (c < C) sc[2 * C + c] = __uint_as_float((uint32_t)(127 + sh[c] + sh[C + c]) << 23);
}

// Prescaled twin of f8t::triTiles8K: applies downscale-only 2^-s solely to projection tiles (tile < 2*C/16),
// leaving gate (32..63) and gatingLinear (64..79) bit-identical under the global 2^k scale.
__global__ void triTiles8ScK(const half* __restrict__ wt, const float* __restrict__ sc, F8* __restrict__ out,
                             int Cc, float s) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)5 * Cc * Cc) return;
  const int tile = (int)(t / ((size_t)16 * Cc)), rem = (int)(t % ((size_t)16 * Cc)), nn = rem / Cc, k = rem % Cc;
  float scale = s;
  if (tile < (2 * Cc) / 16) {
    const int col = tile * 16 + nn;
    scale *= sc[(col & 1) * Cc + (col >> 1)];
  }
  out[t] = F8(__half2float(wt[(size_t)tile * Cc * 16 + (size_t)k * 16 + nn]) * scale);
}

// 128x128 tile (WM=4, WN=2, MT=2, NT2=4), KC=64, ST=3, MINB=2, 48 KiB SMEM (128 regs, 0 B spills on sm_89).
#if EF2_TRIPROD8H_SM89_DEV && LF_EF2_TRIPROD8H_PROD8_SM89
__device__ __forceinline__ uint16_t packE4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
#endif
template <bool OUT8 = false>
__global__ void __launch_bounds__(256, 2)
triProd8hSm89K(const F8* __restrict__ a, const F8* __restrict__ b, void* __restrict__ p,
               int np, int ld, size_t csA, int ldC, size_t csC, float alpha, const float* __restrict__ epi,
               int tilesM, int tilesN, unsigned* __restrict__ ovf) {
#if EF2_TRIPROD8H_SM89_DEV
  constexpr int WM = 4, WN = 2, MT = 2, NT2 = 4, KC = 64, ST = 3, CP = KC / 16;
  constexpr int RA = WM * MT * 16, RB = WN * NT2 * 16, NTH = WM * WN * 32, STAGE = (RA + RB) * KC;
  static_assert((size_t)ST * STAGE == SMEM_PROD, "SMEM mismatch");
  static_assert((size_t)WM * WN * MT * 16 * NT2 * 32 <= SMEM_PROD, "epilogue SMEM");
  static_assert((RA * CP) % NTH == 0 && (RB * CP) % NTH == 0, "whole stage iters");
  extern __shared__ __align__(16) unsigned char smemBuf[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp % WM, wn = warp / WM;
  const unsigned bx = blockIdx.x, tj = bx % (unsigned)tilesN;
  const unsigned ti = (bx / (unsigned)tilesN) % (unsigned)tilesM, c = bx / (unsigned)(tilesN * tilesM);
  const int i0 = (int)ti * 128, j0 = (int)tj * 128;
  const int mLive = 128 < np - i0 ? 128 : np - i0;
  const int nLive = 128 < np - j0 ? 128 : np - j0;
  const F8* ap = a + (size_t)c * csA + (size_t)i0 * ld;
  const F8* bp = b + (size_t)c * csA + (size_t)j0 * ld;
  const int S = (np + KC - 1) / KC;
  auto sw = [](int r, int k) { return r * KC + ((((k >> 4) ^ (r >> 1)) & 3) << 4) + (k & 15); };
  auto issue = [&](int s, int st) {
    if (s < S) {
      unsigned char* A = smemBuf + st * STAGE;
      unsigned char* B = A + RA * KC;
#pragma unroll
      for (int q = 0; q < (RA * CP) / NTH; ++q) {
        const int idx = tid + q * NTH, r = idx / CP, k16 = (idx % CP) * 16, k = s * KC + k16;
        const bool ok = r < mLive && k < np;
        cpAsync16(A + sw(r, k16), ok ? (ap + (size_t)r * ld + k) : ap, ok);
      }
#pragma unroll
      for (int q = 0; q < (RB * CP) / NTH; ++q) {
        const int idx = tid + q * NTH, r = idx / CP, k16 = (idx % CP) * 16, k = s * KC + k16;
        const bool ok = r < nLive && k < np;
        cpAsync16(B + sw(r, k16), ok ? (bp + (size_t)r * ld + k) : bp, ok);
      }
    }
    cpCommit();
  };
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) issue(s, s);
  float acc[MT][NT2 * 2][4] = {};
  const int r0 = wm * MT * 16, c0 = wn * NT2 * 16;
  const bool live = r0 < mLive && c0 < nLive;
  const int brBase = c0 + (lane & 7) + ((lane >> 4) << 3), bk = ((lane >> 3) & 1) * 16;
  int st = 0;
  for (int s = 0; s < S; ++s) {
    cpWait<ST - 2>();
    __syncthreads();
    issue(s + ST - 1, st == 0 ? ST - 1 : st - 1);
    const unsigned char* A = smemBuf + st * STAGE;
    const unsigned char* B = A + RA * KC;
    st = st == ST - 1 ? 0 : st + 1;
    if (!live) continue;
    uint32_t xa0[MT][4], xa1[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int ar = r0 + mt * 16 + (lane & 15), ak = (lane >> 4) * 16;
      ldsm4(xa0[mt], A + sw(ar, ak));
      ldsm4(xa1[mt], A + sw(ar, 32 + ak));
    }
#pragma unroll
    for (int n2 = 0; n2 < NT2; ++n2) {
      uint32_t fb0[4], fb1[4];
      ldsm4(fb0, B + sw(brBase + n2 * 16, bk));
      ldsm4(fb1, B + sw(brBase + n2 * 16, 32 + bk));
      uint32_t t16[MT][2][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma8hZ(t16[mt][0], xa0[mt], fb0[0], fb0[1]);
        mma8hZ(t16[mt][1], xa0[mt], fb0[2], fb0[3]);
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma8hC(t16[mt][0], xa1[mt], fb1[0], fb1[1]);
        mma8hC(t16[mt][1], xa1[mt], fb1[2], fb1[3]);
        promoteH2(acc[mt][2 * n2], t16[mt][0]);
        promoteH2(acc[mt][2 * n2 + 1], t16[mt][1]);
      }
    }
  }
  cpWait<0>();
  __syncthreads();
  if (!live) return;
  const float sc = alpha * (epi ? __ldg(epi + c) : 1.f);
  constexpr int CH = NT2 * 2;
  if constexpr (!OUT8) {
    constexpr int YR = CH * 16;
    unsigned char* Y = smemBuf + warp * (MT * 16 * YR);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < CH; ++nt) {
        const int off = ((nt ^ (g & (CH - 1))) << 4) + tig * 4;
        *reinterpret_cast<B162*>(Y + (mt * 16 + g) * YR + off) =
            __floats2bfloat162_rn(sc * acc[mt][nt][0], sc * acc[mt][nt][1]);
        *reinterpret_cast<B162*>(Y + (mt * 16 + g + 8) * YR + off) =
            __floats2bfloat162_rn(sc * acc[mt][nt][2], sc * acc[mt][nt][3]);
      }
    }
    __syncwarp();
    B16* pp = reinterpret_cast<B16*>(p) + (size_t)c * csC + (size_t)(i0 + r0) * ldC + j0 + c0;
    bool bad = false;
#pragma unroll 1
    for (int it = 0; it < MT * CH / 2; ++it) {
      const int q = lane + 32 * it, r = q / CH, ch = q % CH;
      if (r0 + r < mLive && c0 + ch * 8 < nLive) {
        const uint4 v = *reinterpret_cast<const uint4*>(Y + r * YR + ((ch ^ (r & 7 & (CH - 1))) << 4));
        if (badBf2(v.x) || badBf2(v.y) || badBf2(v.z) || badBf2(v.w)) bad = true;
        *reinterpret_cast<uint4*>(pp + (size_t)r * ldC + ch * 8) = v;
      }
    }
    if (__any_sync(0xFFFFFFFFu, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  } else {
#if LF_EF2_TRIPROD8H_PROD8_SM89
    constexpr int YR = CH * 8;
    unsigned char* Y = smemBuf + warp * (MT * 16 * YR);
    bool bad = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < CH; ++nt) {
        const float v0 = sc * acc[mt][nt][0], v1 = sc * acc[mt][nt][1];
        const float v2 = sc * acc[mt][nt][2], v3 = sc * acc[mt][nt][3];
        if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3)) bad = true;
        const int g0 = g, g1 = g + 8;
        const int c16 = nt >> 1;
        const int bOff = (nt & 1) * 8 + tig * 2;
        *reinterpret_cast<uint16_t*>(Y + (mt * 16 + g0) * YR + ((c16 ^ (g0 & 3)) << 4) + bOff) = packE4m3x2(v0, v1);
        *reinterpret_cast<uint16_t*>(Y + (mt * 16 + g1) * YR + ((c16 ^ (g1 & 3)) << 4) + bOff) = packE4m3x2(v2, v3);
      }
    }
    __syncwarp();
    uint8_t* pp = reinterpret_cast<uint8_t*>(p) + (size_t)c * csC + (size_t)(i0 + r0) * ldC + j0 + c0;
    constexpr int C16 = CH / 2;
#pragma unroll 1
    for (int it = 0; it < MT * 16 * C16 / 32; ++it) {
      const int q = lane + 32 * it, r = q / C16, ch = q % C16;
      if (r0 + r < mLive && c0 + ch * 16 < nLive) {
        const uint4 v = *reinterpret_cast<const uint4*>(Y + r * YR + ((ch ^ (r & 3)) << 4));
        *reinterpret_cast<uint4*>(pp + (size_t)r * ldC + ch * 16) = v;
      }
    }
    if (__any_sync(0xFFFFFFFFu, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#endif
  }
#else
  (void)a; (void)b; (void)p; (void)np; (void)ld; (void)csA; (void)ldC; (void)csC;
  (void)alpha; (void)epi; (void)tilesM; (void)tilesN; (void)ovf;
#endif
}

}  // namespace

bool ready() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    defined(__CUDACC_VER_MAJOR__) && ((__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208)
  int dev = -1, maj = 0, min = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  // Exclude L4 (58 SMs, 16F/32F~1.035x) and datacenter L40/L40S/RTX 6000 Ada (142 SMs, fmla32=0).
  if (maj * 10 + min != 89 || sms < 60 || sms == 142) return false;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, triProd8hSm89K<false>) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (!(attr.numRegs > 4 && attr.binaryVersion == 89 && attr.ptxVersion >= 89 &&
        attr.maxThreadsPerBlock >= 256 && attr.sharedSizeBytes == 0)) return false;
  if (cudaFuncSetAttribute(triProd8hSm89K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_PROD) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
#else
  return false;
#endif
}

int triPadLp(int L) {
  if (L >= 640 && L <= 65472) return (L + 31) / 32 * 32;
  return (L + 15) / 16 * 16;
}

void computeScales(const float* lnS, const float* lnO, const half* Wp, int C,
                   float* sc, int* sh, cudaStream_t stream) {
  scalesK<<<(unsigned)((2 * C + 7) / 8), 256, 0, stream>>>(lnS, lnO, Wp, C, sc, sh);
  scalesJoinK<<<(unsigned)((C + 127) / 128), 128, 0, stream>>>(sh, C, sc);
}

void packTiles8Sc(const half* wt, const float* sc, F8* out, int C, float s, cudaStream_t stream) {
  const size_t n = (size_t)5 * C * C;
  triTiles8ScK<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(wt, sc, out, C, s);
}

bool launchProd(const F8* a, const F8* b, B16* p,
                int np, int ld, size_t csA, int ldC, size_t csC,
                int C, float alpha, const float* epi, unsigned* ovf, cudaStream_t stream) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    defined(__CUDACC_VER_MAJOR__) && ((__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208)
  if (!a || !b || !p || !ovf) return false;
  if (np < MIN_NP || np > 32768 || C <= 0 || C > 65535) return false;
  if ((np & 15) || (ld & 15) || (ldC & 7) || (csA & 15) || (csC & 7)) return false;
  if (ld < np || ldC < np) return false;
  if (((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15) return false;
  const int tilesM = (np + 127) / 128;
  const int tilesN = (np + 127) / 128;
  triProd8hSm89K<false><<<(unsigned)(C * tilesM * tilesN), 256, SMEM_PROD, stream>>>(
      a, b, p, np, ld, csA, ldC, csC, alpha, epi, tilesM, tilesN, ovf);
  return true;
#else
  (void)a; (void)b; (void)p; (void)np; (void)ld; (void)csA; (void)ldC; (void)csC;
  (void)C; (void)alpha; (void)epi; (void)ovf; (void)stream;
  return false;
#endif
}

#if LF_EF2_TRIPROD8H_PROD8_SM89
bool ready8() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    defined(__CUDACC_VER_MAJOR__) && ((__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208)
  int dev = -1, maj = 0, min = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj * 10 + min != 89 || sms < 60 || sms == 142) return false;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, triProd8hSm89K<true>) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (!(attr.numRegs > 4 && attr.binaryVersion == 89 && attr.ptxVersion >= 89 &&
        attr.maxThreadsPerBlock >= 256 && attr.sharedSizeBytes == 0)) return false;
  if (cudaFuncSetAttribute(triProd8hSm89K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_PROD) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
#else
  return false;
#endif
}

bool launchProd8(const F8* a, const F8* b, uint8_t* p8,
                 int np, int ld, size_t csA, int ldC, size_t csC,
                 int C, float alpha, const float* epi, unsigned* ovf, cudaStream_t stream) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    defined(__CUDACC_VER_MAJOR__) && ((__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208)
  if (!a || !b || !p8 || !ovf) return false;
  if (np < MIN_NP || np > 32768 || C <= 0 || C > 65535) return false;
  if ((np & 15) || (ld & 15) || (ldC & 15) || (csA & 15) || (csC & 15)) return false;
  if (ld < np || ldC < np) return false;
  if (((uintptr_t)a | (uintptr_t)b | (uintptr_t)p8) & 15) return false;
  const int tilesM = (np + 127) / 128;
  const int tilesN = (np + 127) / 128;
  triProd8hSm89K<true><<<(unsigned)(C * tilesM * tilesN), 256, SMEM_PROD, stream>>>(
      a, b, p8, np, ld, csA, ldC, csC, alpha, epi, tilesM, tilesN, ovf);
  return true;
#else
  (void)a; (void)b; (void)p8; (void)np; (void)ld; (void)csA; (void)ldC; (void)csC;
  (void)C; (void)alpha; (void)epi; (void)ovf; (void)stream;
  return false;
#endif
}
#endif

}  // namespace ef2triprod8h
#endif
