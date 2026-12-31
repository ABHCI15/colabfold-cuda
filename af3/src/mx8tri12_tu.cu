// mx8tri12_tu.cu — Dedicated sm_120a/sm_121a translation unit for GeForce RTX 5090 MXFP8 triContractTN.
// Adapted from verified af2/src/af2fp8gemm12_tu.cu (0-ULP unity ue8m0 scale passed as kernel arg
// to guarantee zero mainloop MOV 0x7f7f), with 64x128 wave-tail split, 128x128 (2 CTAs/SM),
// and 128x256 (1 CTA/SM). 0 LOC changes to fp8kern.cuh.
#include "mx8tri12.h"
#if LF_MX8TRI12
#include <atomic>
#include <cstring>
#include <type_traits>

namespace mx8tri12 {
namespace {

constexpr int SMEM_36K = 3 * (64 + 128) * 64;   // 36,864 B (64x128x64, 3 stages, 2 CTAs/SM)
constexpr int SMEM_48K = 3 * (128 + 128) * 64;  // 49,152 B (128x128x64, 3 stages, 2 CTAs/SM)
constexpr int SMEM_72K = 3 * (128 + 256) * 64;  // 73,728 B (128x256x64, 3 stages, 1 CTA/SM)
#if LF_MX8TRI12_BK128
constexpr int SMEM_96K = 2 * (128 + 256) * 128;  // 98,304 B (128x256x128, 2 stages, 1 CTA/SM)
static_assert(SMEM_96K == 98304 && SMEM_96K <= 101376, "SMEM_96K fits sm_120a opt-in");
#endif

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define LF_MX8TRI12_DEV 1
#else
#define LF_MX8TRI12_DEV 0
#endif

__global__ void mx8Tri12ProbeK(int* out) {
#if LF_MX8TRI12_DEV
  __shared__ int s[512];
  s[threadIdx.x & 511] = (int)threadIdx.x;
  __syncthreads();
  if (out) *out = s[threadIdx.x & 511];
#else
  (void)out;
#endif
}

#if LF_MX8TRI12_DEV
__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mx8Unit(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t unit) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
}
__device__ __forceinline__ uint32_t sw64(int r, int c16) {
  return (uint32_t)(r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4));
}
#if LF_MX8TRI12_BK128
template <int BK>
__device__ __forceinline__ uint32_t swBK(int r, int c16) {
  if constexpr (BK == 64) {
    return sw64(r, c16);
  } else {
    static_assert(BK == 128, "swBK supports 64 or 128");
    return (uint32_t)(r * 128 + ((c16 ^ (r & 7)) << 4));
  }
}
#endif
template <int BN> __device__ __forceinline__ int epIdx(int r, int col) {
  const int c8 = col >> 3, ci = col & 7;
  return r * BN + ((c8 ^ (r & 7)) << 3) + ci;
}
#endif

#if LF_MX8TRI12_BK128
template <int BM, int BN, int WM, int WN, int STAGES, int MINB, int GROUP_M = 8, int BK = 64>
#else
template <int BM, int BN, int WM, int WN, int STAGES, int MINB, int GROUP_M = 8>
#endif
__global__ void __launch_bounds__(WM * WN * 32, MINB)
mx8Tri12K(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, __nv_bfloat16* __restrict__ C,
          int np, int ldA, int ldC, size_t strideA, size_t strideC, float alpha, uint32_t unit) {
#if LF_MX8TRI12_DEV
#if LF_MX8TRI12_BK128
  static_assert(BK == 64 || BK == 128, "mx8Tri12K supports BK=64 or 128");
  static_assert(STAGES >= 2, "mx8Tri12K requires at least 2 pipeline stages");
#else
  constexpr int BK = 64;
#endif
  constexpr int NTH = WM * WN * 32;
  constexpr int RM = BM / WM;
  constexpr int RN = BN / WN;
  constexpr int MT = RM / 16;
  constexpr int NT = RN / 8;
  constexpr int K_STEPS = BK / 32;
  constexpr uint32_t A_BYTES = (uint32_t)(BM * BK);
  constexpr uint32_t B_BYTES = (uint32_t)(BN * BK);
  constexpr uint32_t STAGE = A_BYTES + B_BYTES;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / WN, wn = warp % WN;
  const int batch = (int)blockIdx.z;

  const int numM = (np + BM - 1) / BM;
  const int numN = (np + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GROUP_M * numN;
  const int grpId = lin / grpTiles;
  const int firstM = grpId * GROUP_M;
  const int grpM = (numM - firstM < GROUP_M) ? (numM - firstM) : GROUP_M;
  const int inGrp = lin - grpId * grpTiles;
  const int bmIdx = firstM + (inGrp % grpM);
  const int bnIdx = inGrp / grpM;
  const int m0 = bmIdx * BM;
  const int n0 = bnIdx * BN;

  const uint8_t* Ab = A + (size_t)batch * strideA;
  const uint8_t* Bb = B + (size_t)batch * strideA;

#if LF_MX8TRI12_BK128
  constexpr int K16 = BK / 16;
  constexpr int KSH = (BK == 64) ? 2 : 3;
#endif
  constexpr int A_CH = (BM * BK) / 16, B_CH = (BN * BK) / 16;
  constexpr int A_PER = A_CH / NTH, B_PER = B_CH / NTH;
  static_assert(A_CH % NTH == 0 && B_CH % NTH == 0, "tile chunks divisible by threads");

  const uint8_t* aPtr[A_PER];
  uint32_t aOff[A_PER];
  bool aRowOk[A_PER];
#pragma unroll
  for (int i = 0; i < A_PER; ++i) {
    const int u = i * NTH + tid;
#if LF_MX8TRI12_BK128
    const int r = u >> KSH, c16 = u & (K16 - 1);
#else
    const int r = u >> 2, c16 = u & 3;
#endif
    const int mr = m0 + r;
    aRowOk[i] = (mr < np);
    aPtr[i] = Ab + (size_t)(aRowOk[i] ? mr : 0) * ldA + (c16 << 4);
#if LF_MX8TRI12_BK128
    aOff[i] = swBK<BK>(r, c16);
#else
    aOff[i] = sw64(r, c16);
#endif
  }
  const uint8_t* bPtr[B_PER];
  uint32_t bOff[B_PER];
  bool bRowOk[B_PER];
#pragma unroll
  for (int i = 0; i < B_PER; ++i) {
    const int u = i * NTH + tid;
#if LF_MX8TRI12_BK128
    const int r = u >> KSH, c16 = u & (K16 - 1);
#else
    const int r = u >> 2, c16 = u & 3;
#endif
    const int nr = n0 + r;
    bRowOk[i] = (nr < np);
    bPtr[i] = Bb + (size_t)(bRowOk[i] ? nr : 0) * ldA + (c16 << 4);
#if LF_MX8TRI12_BK128
    bOff[i] = A_BYTES + swBK<BK>(r, c16);
#else
    bOff[i] = A_BYTES + sw64(r, c16);
#endif
  }

  auto issueFull = [&](int k0, int st) {
    const uint32_t stBase = sb + (uint32_t)st * STAGE;
#pragma unroll
    for (int i = 0; i < A_PER; ++i) cpAsync16(stBase + aOff[i], aPtr[i] + k0, aRowOk[i]);
#pragma unroll
    for (int i = 0; i < B_PER; ++i) cpAsync16(stBase + bOff[i], bPtr[i] + k0, bRowOk[i]);
    cpCommit();
  };
  auto issueTail = [&](int k0, int st) {
    const uint32_t stBase = sb + (uint32_t)st * STAGE;
#pragma unroll
    for (int i = 0; i < A_PER; ++i) {
#if LF_MX8TRI12_BK128
      const int u = i * NTH + tid, c16 = u & (K16 - 1);
#else
      const int u = i * NTH + tid, c16 = u & 3;
#endif
      const bool ok = aRowOk[i] && (k0 + (c16 << 4) < np);
      cpAsync16(stBase + aOff[i], ok ? (aPtr[i] + k0) : Ab, ok);
    }
#pragma unroll
    for (int i = 0; i < B_PER; ++i) {
#if LF_MX8TRI12_BK128
      const int u = i * NTH + tid, c16 = u & (K16 - 1);
#else
      const int u = i * NTH + tid, c16 = u & 3;
#endif
      const bool ok = bRowOk[i] && (k0 + (c16 << 4) < np);
      cpAsync16(stBase + bOff[i], ok ? (bPtr[i] + k0) : Bb, ok);
    }
    cpCommit();
  };

  const int nK = (np + BK - 1) / BK;
  const int fullK = np / BK;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < fullK) issueFull(s * BK, s);
    else if (s < nK) issueTail(s * BK, s);
    else cpCommit();
  }

  float acc[MT][NT][4] = {};
  const int aRow = wm * RM + (lane & 15);
  const int aC16 = lane >> 4;
  const int bRow = wn * RN + (lane & 7) + ((lane >> 4) * 8);
  const int bC16 = (lane >> 3) & 1;

  for (int kt = 0; kt < nK; ++kt) {
    cpWait<STAGES - 2>();
    __syncthreads();
    const int nxt = kt + STAGES - 1;
    if (nxt < fullK) issueFull(nxt * BK, nxt % STAGES);
    else if (nxt < nK) issueTail(nxt * BK, nxt % STAGES);
    else cpCommit();
    const uint32_t aSt = sb + (uint32_t)(kt % STAGES) * STAGE;
    const uint32_t bSt = aSt + A_BYTES;
#pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
      uint32_t af[MT][4];
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) {
#if LF_MX8TRI12_BK128
        ldsm4(af[mi], aSt + swBK<BK>(aRow + mi * 16, ks * 2 + aC16));
#else
        ldsm4(af[mi], aSt + sw64(aRow + mi * 16, ks * 2 + aC16));
#endif
      }
      uint32_t bf[2][4];
#if LF_MX8TRI12_BK128
      ldsm4(bf[0], bSt + swBK<BK>(bRow, ks * 2 + bC16));
#else
      ldsm4(bf[0], bSt + sw64(bRow, ks * 2 + bC16));
#endif
#pragma unroll
      for (int nj = 0; nj < NT; nj += 2) {
        const int cur = (nj >> 1) & 1;
        if (nj + 2 < NT) {
#if LF_MX8TRI12_BK128
          ldsm4(bf[cur ^ 1], bSt + swBK<BK>(bRow + (nj + 2) * 8, ks * 2 + bC16));
#else
          ldsm4(bf[cur ^ 1], bSt + sw64(bRow + (nj + 2) * 8, ks * 2 + bC16));
#endif
        }
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          mx8Unit(acc[mi][nj],     af[mi], bf[cur][0], bf[cur][1], unit);
          mx8Unit(acc[mi][nj + 1], af[mi], bf[cur][2], bf[cur][3], unit);
        }
      }
    }
  }

  static_assert((size_t)BM * BN * 2 <= (size_t)STAGES * (BM + BN) * BK, "epilogue fits in smem");
  __syncthreads();
  __nv_bfloat16* ep = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) {
    const int r0 = wm * RM + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nj = 0; nj < NT; ++nj) {
      const int c0 = wn * RN + nj * 8 + tig * 2;
      *reinterpret_cast<__nv_bfloat162*>(ep + epIdx<BN>(r0, c0)) =
          __floats2bfloat162_rn(alpha * acc[mi][nj][0], alpha * acc[mi][nj][1]);
      *reinterpret_cast<__nv_bfloat162*>(ep + epIdx<BN>(r1, c0)) =
          __floats2bfloat162_rn(alpha * acc[mi][nj][2], alpha * acc[mi][nj][3]);
    }
  }
  __syncthreads();

  __nv_bfloat16* Cb = C + (size_t)batch * strideC;
  constexpr int VECS_PER_ROW = BN / 8;
  constexpr int TOT_VECS = BM * VECS_PER_ROW;
  constexpr int EP_ITERS = TOT_VECS / NTH;
  static_assert(TOT_VECS % NTH == 0, "epilogue vectors divisible by threads");
#pragma unroll
  for (int i = 0; i < EP_ITERS; ++i) {
    const int v = i * NTH + tid;
    const int r = v / VECS_PER_ROW, c8 = v % VECS_PER_ROW;
    const int gr = m0 + r, gc = n0 + (c8 << 3);
    if (gr < np && gc + 7 < np) {
      const uint4 val = *reinterpret_cast<const uint4*>(ep + epIdx<BN>(r, c8 << 3));
      *reinterpret_cast<uint4*>(Cb + (size_t)gr * ldC + gc) = val;
    }
  }
#else
  (void)A; (void)B; (void)C; (void)np; (void)ldA; (void)ldC; (void)strideA; (void)strideC; (void)alpha; (void)unit;
#endif
}

}  // namespace

static std::atomic<int8_t> sGeForceCache[64]{};
static std::atomic<int> sMaskCache[64]{};

#if LF_MX8TRI12_BK128
inline bool bk128Eligible(int np) { return np > 640 && ((np & 127) == 0 || (np & 127) > 64); }
#endif

bool geforce12() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  int8_t cached = sGeForceCache[dev].load(std::memory_order_relaxed);
  if (cached == 0) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    const bool ok = (p.major == 12 && p.minor == 0 && p.multiProcessorCount == 170 &&
                     p.name[0] != '\0' && std::strstr(p.name, "GeForce") != nullptr);
    cached = ok ? 1 : -1;
    sGeForceCache[dev].store(cached, std::memory_order_relaxed);
  }
  return cached > 0;
}

int initMask() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return 0; }
  const int cached = sMaskCache[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0 ? cached : 0;
  if (!geforce12()) { sMaskCache[dev].store(-1, std::memory_order_relaxed); return 0; }
  cudaFuncAttributes pa{};
  if (cudaFuncGetAttributes(&pa, mx8Tri12ProbeK) != cudaSuccess ||
      pa.sharedSizeBytes < 2048 || pa.numRegs <= 4 ||
      (pa.ptxVersion != 120 && pa.ptxVersion != 121)) {
    (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_relaxed);
    return 0;
  }
  int optin = 0;
  if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_relaxed);
    return 0;
  }
  int mask = 0;
  if (optin >= SMEM_48K &&
      cudaFuncSetAttribute(mx8Tri12K<64, 128, 2, 2, 3, 2>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_36K) == cudaSuccess &&
      cudaFuncSetAttribute(mx8Tri12K<128, 128, 4, 2, 3, 2>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_48K) == cudaSuccess) {
    mask |= READY_48K;
  } else {
    (void)cudaGetLastError();
  }
  if (optin >= SMEM_72K &&
      cudaFuncSetAttribute(mx8Tri12K<128, 256, 2, 4, 3, 1>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_72K) == cudaSuccess) {
    mask |= READY_72K;
  } else {
    (void)cudaGetLastError();
  }
#if LF_MX8TRI12_BK128
  // Check metadata before touching CUDA API state; do not clear sticky error on metadata-only declines.
  if (optin >= SMEM_96K) {
    cudaFuncAttributes kpa{};
    if (cudaFuncGetAttributes(&kpa, mx8Tri12K<128, 256, 2, 4, 2, 1, 8, 128>) == cudaSuccess) {
      if (kpa.binaryVersion >= 120 && kpa.maxThreadsPerBlock >= 256) {
        if (cudaFuncSetAttribute(mx8Tri12K<128, 256, 2, 4, 2, 1, 8, 128>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_96K) == cudaSuccess) {
          mask |= READY_96K;
        } else {
          (void)cudaGetLastError();
        }
      }
    } else {
      (void)cudaGetLastError();
    }
  }
#endif
  sMaskCache[dev].store(mask ? mask : -1, std::memory_order_relaxed);
  return mask;
}

bool launch(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
            const void* a, const void* b, __nv_bfloat16* p, cudaStream_t stream) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  int mask = sMaskCache[dev].load(std::memory_order_relaxed);
  if (mask == 0) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return false;
    }
    const int init = initMask();
    mask = init ? init : -1;
  }
#if LF_MX8TRI_LIVE_SM12
  if (mask < 0 || np <= 512 || C < 0 || C > 65535 || ldA < np || ldC < np) return false;
#else
  if (mask < 0 || np <= 512 || C <= 0 || C > 65535 || ldA < np || ldC < np) return false;
#endif
  // Require 16 B alignment on FP8 rows/strides and BF16 rows/strides (N%8==0 for uint4 epilogue)
  if ((np & 15) || (ldA & 15) || (ldC & 7) || (csA & 15) || (csC & 7)) return false;
  if (((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15) return false;
#if LF_MX8TRI_LIVE_SM12
#if LF_MX8TRI12_BK128
  if (C == 0) return (np > 640 && ((bk128Eligible(np) && (mask & READY_96K)) || (mask & READY_72K))) || (mask & READY_48K);
#else
  if (C == 0) return (np > 640 && (mask & READY_72K)) || (mask & READY_48K);
#endif
#endif

  // Deterministic tile selection (np > 512 crossover avoids small-shape regression at np <= 400):
  //   Form B (128x256, 1 CTA/SM) for np > 640
  //   Form A (128x128, 2 CTAs/SM) for 512 < np <= 640
  //   Row-half wave-tail split (64x128, 2 CTAs/SM) when underfilling 170 SMs (< 340 tiles for 128x128)
  const uint32_t unit = 0x7F7F7F7Fu;
  const auto* A = reinterpret_cast<const uint8_t*>(a);
  const auto* B = reinterpret_cast<const uint8_t*>(b);

  const int tilesA = ((np + 127) / 128) * ((np + 127) / 128) * C;
#if LF_MX8TRI12_BK128
  if (bk128Eligible(np) && (mask & READY_96K)) {
    const int gridX = ((np + 127) / 128) * ((np + 255) / 256);
    mx8Tri12K<128, 256, 2, 4, 2, 1, 8, 128><<<dim3((unsigned)gridX, 1, (unsigned)C), 256, SMEM_96K, stream>>>(
        A, B, p, np, ldA, ldC, csA, csC, alpha, unit);
    return true;
  }
#endif
#if LF_MX8TRI12_ODD128_SM12
  // For odd m = ceil(np/128) in [7, 11] (640 < np <= 1536), BN=256 wastes one 128-wide half-tile;
  // route to the already-compiled 128x128x64 (2 CTAs/SM, READY_48K, 0-BYTE BK=64) when available.
  const bool prefer128 = np <= 1536 && (ldA & 31) == 0 && ((((np + 127) / 128) & 1) != 0) && (mask & READY_48K);
#else
  constexpr bool prefer128 = false;
#endif
  if (np > 640 && !prefer128 && (mask & READY_72K)) {
    const int gridX = ((np + 127) / 128) * ((np + 255) / 256);
    mx8Tri12K<128, 256, 2, 4, 3, 1><<<dim3((unsigned)gridX, 1, (unsigned)C), 256, SMEM_72K, stream>>>(
        A, B, p, np, ldA, ldC, csA, csC, alpha, unit);
    return true;
  }
  if (!(mask & READY_48K)) return false;
#if LF_MX8TRI12_TAIL
  // If 128x128 leaves a small partial wave (e.g., 171..255 tiles on 170 SMs) or < 170 CTAs, try 64x128
  const int rem = tilesA % 340;
  if ((tilesA < 170 || (rem > 0 && rem < 170)) && np <= 640) {
    const int gridX = ((np + 63) / 64) * ((np + 127) / 128);
    mx8Tri12K<64, 128, 2, 2, 3, 2><<<dim3((unsigned)gridX, 1, (unsigned)C), 128, SMEM_36K, stream>>>(
        A, B, p, np, ldA, ldC, csA, csC, alpha, unit);
    return true;
  }
#endif
  const int gridX = ((np + 127) / 128) * ((np + 127) / 128);
  mx8Tri12K<128, 128, 4, 2, 3, 2><<<dim3((unsigned)gridX, 1, (unsigned)C), 256, SMEM_48K, stream>>>(
      A, B, p, np, ldA, ldC, csA, csC, alpha, unit);
  return true;
}

}  // namespace mx8tri12
#endif  // LF_MX8TRI12
