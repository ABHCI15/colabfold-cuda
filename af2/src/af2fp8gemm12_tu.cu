// af2fp8gemm12_tu.cu - Standalone Blackwell (sm_120a/sm_121a) translation unit for AF2 FP8-F32 GEMMs.
// Uses kind::mxf8f6f4.block_scale.scale_vec::1X with constant unity ue8m0 scale 0x7F7Fu (2^0 = 1.0),
// executing at full 2.0x FP8 tensor rate with exact IEEE-754 FP32 accumulation (0-ULP bit-exact
// to legacy sm89_xmma FP8-F32 GEMMs). Non-sm_120a/121a builds compile empty stubs with 0 spills.
#include "af2fp8gemm12.h"
#include <type_traits>

namespace af2fp8gemm12 {
#if LF_AF2_FP8GEMM12
namespace {

constexpr int SMEM_48K = 3 * (128 + 128) * 64;  // 49,152 B (128x128x64, 3 stages, 2 CTAs/SM)
constexpr int SMEM_72K = 3 * (128 + 256) * 64;  // 73,728 B (128x256x64, 3 stages, 1 CTA/SM)

#if LF_AF2_FP8GEMM12 && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define LF_AF2_FP8GEMM12_DEV 1
#else
#define LF_AF2_FP8GEMM12_DEV 0
#endif

// Portable-binary probe: retains 2048 B static SMEM iff compiled with sm_120a/sm_121a feature support.
__global__ void af2Fp8Gemm12ProbeK(int* out) {
#if LF_AF2_FP8GEMM12_DEV
  __shared__ int s[512];
  s[threadIdx.x & 511] = (int)threadIdx.x;
  __syncthreads();
  if (out) *out = s[threadIdx.x & 511];
#else
  (void)out;
#endif
}

#if LF_AF2_FP8GEMM12_DEV
__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mx8Unit(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  const uint32_t unit = 0x7F7Fu;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
}

__device__ __forceinline__ uint32_t sw64(int r, int c16) {
  return (uint32_t)(r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4));
}

template <int BN>
__device__ __forceinline__ int epIdx(int r, int col) {
  const int c8 = col >> 3, ci = col & 7;
  return r * BN + ((c8 ^ (r & 7)) << 3) + ci;
}
#endif

template <class OT, int BM, int BN, int WM, int WN, int STAGES, int MINB, int GROUP_M = 8>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
af2Fp8Gemm12K(const uint8_t* A, const uint8_t* B, OT* C,
              int M, int N, int K, int ldA, int ldB, int ldC,
              size_t strideA, size_t strideB, size_t strideC, float alpha) {
#if LF_AF2_FP8GEMM12_DEV
  constexpr int BK = 64;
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

  // L2 CTA swizzle over flattened blockIdx.x = [0, numM * numN)
  const int numM = (M + BM - 1) / BM;
  const int numN = (N + BN - 1) / BN;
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
  const uint8_t* Bb = B + (size_t)batch * strideB;

  constexpr int A_CH = (BM * BK) / 16, B_CH = (BN * BK) / 16;
  constexpr int A_PER = A_CH / NTH, B_PER = B_CH / NTH;
  static_assert(A_CH % NTH == 0 && B_CH % NTH == 0, "tile chunks divisible by threads");

  const uint8_t* aPtr[A_PER];
  uint32_t aOff[A_PER];
  bool aRowOk[A_PER];
#pragma unroll
  for (int i = 0; i < A_PER; ++i) {
    const int u = i * NTH + tid;
    const int r = u >> 2, c16 = u & 3;
    const int mr = m0 + r;
    aRowOk[i] = (mr < M);
    aPtr[i] = Ab + (size_t)(aRowOk[i] ? mr : 0) * ldA + (c16 << 4);
    aOff[i] = sw64(r, c16);
  }
  const uint8_t* bPtr[B_PER];
  uint32_t bOff[B_PER];
  bool bRowOk[B_PER];
#pragma unroll
  for (int i = 0; i < B_PER; ++i) {
    const int u = i * NTH + tid;
    const int r = u >> 2, c16 = u & 3;
    const int nr = n0 + r;
    bRowOk[i] = (nr < N);
    bPtr[i] = Bb + (size_t)(bRowOk[i] ? nr : 0) * ldB + (c16 << 4);
    bOff[i] = A_BYTES + sw64(r, c16);
  }

  auto issueFull = [&](int k0, int st) {
    const uint32_t stBase = sb + (uint32_t)st * STAGE;
#pragma unroll
    for (int i = 0; i < A_PER; ++i)
      cpAsync16(stBase + aOff[i], aPtr[i] + k0, aRowOk[i]);
#pragma unroll
    for (int i = 0; i < B_PER; ++i)
      cpAsync16(stBase + bOff[i], bPtr[i] + k0, bRowOk[i]);
    cpCommit();
  };
  auto issueTail = [&](int k0, int st) {
    const uint32_t stBase = sb + (uint32_t)st * STAGE;
#pragma unroll
    for (int i = 0; i < A_PER; ++i) {
      const int u = i * NTH + tid;
      const int c16 = u & 3;
      const bool ok = aRowOk[i] && (k0 + (c16 << 4) < K);
      cpAsync16(stBase + aOff[i], ok ? (aPtr[i] + k0) : Ab, ok);
    }
#pragma unroll
    for (int i = 0; i < B_PER; ++i) {
      const int u = i * NTH + tid;
      const int c16 = u & 3;
      const bool ok = bRowOk[i] && (k0 + (c16 << 4) < K);
      cpAsync16(stBase + bOff[i], ok ? (bPtr[i] + k0) : Bb, ok);
    }
    cpCommit();
  };

  const int nK = (K + BK - 1) / BK;
  const int fullK = K / BK;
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
      for (int mi = 0; mi < MT; ++mi)
        ldsm4(af[mi], aSt + sw64(aRow + mi * 16, ks * 2 + aC16));
      uint32_t bf[2][4];
      ldsm4(bf[0], bSt + sw64(bRow, ks * 2 + bC16));
#pragma unroll
      for (int nj = 0; nj < NT; nj += 2) {
        const int cur = (nj >> 1) & 1;
        if (nj + 2 < NT) ldsm4(bf[cur ^ 1], bSt + sw64(bRow + (nj + 2) * 8, ks * 2 + bC16));
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          mx8Unit(acc[mi][nj],     af[mi], bf[cur][0], bf[cur][1]);
          mx8Unit(acc[mi][nj + 1], af[mi], bf[cur][2], bf[cur][3]);
        }
      }
    }
  }

  static_assert((size_t)BM * BN * 2 <= (size_t)STAGES * (BM + BN) * BK, "epilogue fits in smem");
  __syncthreads();
  OT* ep = reinterpret_cast<OT*>(smem);
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) {
    const int r0 = wm * RM + mi * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nj = 0; nj < NT; ++nj) {
      const int c0 = wn * RN + nj * 8 + tig * 2;
      if constexpr (std::is_same_v<OT, __nv_bfloat16>) {
        *reinterpret_cast<__nv_bfloat162*>(ep + epIdx<BN>(r0, c0)) =
            __floats2bfloat162_rn(alpha * acc[mi][nj][0], alpha * acc[mi][nj][1]);
        *reinterpret_cast<__nv_bfloat162*>(ep + epIdx<BN>(r1, c0)) =
            __floats2bfloat162_rn(alpha * acc[mi][nj][2], alpha * acc[mi][nj][3]);
      } else {
        *reinterpret_cast<half2*>(ep + epIdx<BN>(r0, c0)) =
            __floats2half2_rn(alpha * acc[mi][nj][0], alpha * acc[mi][nj][1]);
        *reinterpret_cast<half2*>(ep + epIdx<BN>(r1, c0)) =
            __floats2half2_rn(alpha * acc[mi][nj][2], alpha * acc[mi][nj][3]);
      }
    }
  }
  __syncthreads();

  OT* Cb = C + (size_t)batch * strideC;
  constexpr int VECS_PER_ROW = BN / 8;
  constexpr int TOT_VECS = BM * VECS_PER_ROW;
  constexpr int EP_ITERS = TOT_VECS / NTH;
  static_assert(TOT_VECS % NTH == 0, "epilogue vectors divisible by threads");
#pragma unroll
  for (int i = 0; i < EP_ITERS; ++i) {
    const int v = i * NTH + tid;
    const int r = v / VECS_PER_ROW;
    const int c8 = v % VECS_PER_ROW;
    const int gr = m0 + r;
    const int gc = n0 + (c8 << 3);
    if (gr < M && gc + 7 < N) {
      const uint4 val = *reinterpret_cast<const uint4*>(ep + epIdx<BN>(r, c8 << 3));
      *reinterpret_cast<uint4*>(Cb + (size_t)gr * ldC + gc) = val;
    }
  }
#else
  (void)A; (void)B; (void)C;
  (void)M; (void)N; (void)K; (void)ldA; (void)ldB; (void)ldC;
  (void)strideA; (void)strideB; (void)strideC; (void)alpha;
#endif
}

}  // namespace
#endif

int initMask() {
#if !LF_AF2_FP8GEMM12
  return 0;
#else
  cudaFuncAttributes pa{};
  if (cudaFuncGetAttributes(&pa, af2Fp8Gemm12ProbeK) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (pa.sharedSizeBytes < 2048 || (pa.ptxVersion != 120 && pa.ptxVersion != 121)) return 0;

  int dev = 0, optin = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }

  int mask = 0;
  if (optin >= SMEM_48K &&
      cudaFuncSetAttribute(af2Fp8Gemm12K<__nv_bfloat16, 128, 128, 4, 2, 3, 2>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_48K) == cudaSuccess &&
      cudaFuncSetAttribute(af2Fp8Gemm12K<half, 128, 128, 2, 2, 3, 2>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_48K) == cudaSuccess) {
    mask |= READY_48K;
  } else {
    (void)cudaGetLastError();
  }
  if (optin >= SMEM_72K &&
      cudaFuncSetAttribute(af2Fp8Gemm12K<__nv_bfloat16, 128, 256, 2, 4, 3, 1>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_72K) == cudaSuccess) {
    mask |= READY_72K;
  } else {
    (void)cudaGetLastError();
  }
  return mask;
#endif
}

void launchTriBf16(const uint8_t* A, const uint8_t* B, __nv_bfloat16* C,
                   int M, int N, int K, int ldA, int ldB, int ldC,
                   size_t strideA, size_t strideB, size_t strideC,
                   int batch, float alpha, bool wideTile, cudaStream_t stream) {
#if LF_AF2_FP8GEMM12
  if (wideTile) {
    const unsigned tiles = (unsigned)((M + 127) / 128) * (unsigned)((N + 255) / 256);
    dim3 g(tiles, 1, (unsigned)batch);
    af2Fp8Gemm12K<__nv_bfloat16, 128, 256, 2, 4, 3, 1><<<g, 256, SMEM_72K, stream>>>(
        A, B, C, M, N, K, ldA, ldB, ldC, strideA, strideB, strideC, alpha);
  } else {
    const unsigned tiles = (unsigned)((M + 127) / 128) * (unsigned)((N + 127) / 128);
    dim3 g(tiles, 1, (unsigned)batch);
    af2Fp8Gemm12K<__nv_bfloat16, 128, 128, 4, 2, 3, 2><<<g, 256, SMEM_48K, stream>>>(
        A, B, C, M, N, K, ldA, ldB, ldC, strideA, strideB, strideC, alpha);
  }
#else
  (void)A; (void)B; (void)C; (void)M; (void)N; (void)K;
  (void)ldA; (void)ldB; (void)ldC; (void)strideA; (void)strideB; (void)strideC;
  (void)batch; (void)alpha; (void)wideTile; (void)stream;
#endif
}

void launchOpmF16(const uint8_t* A, const uint8_t* B, half* C,
                  int M, int N, int K, int ldA, int ldB, int ldC,
                  float alpha, cudaStream_t stream) {
#if LF_AF2_FP8GEMM12
  const unsigned tiles = (unsigned)((M + 127) / 128) * (unsigned)((N + 127) / 128);
  dim3 g(tiles, 1, 1);
  af2Fp8Gemm12K<half, 128, 128, 2, 2, 3, 2><<<g, 128, SMEM_48K, stream>>>(
      A, B, C, M, N, K, ldA, ldB, ldC, 0, 0, 0, alpha);
#else
  (void)A; (void)B; (void)C; (void)M; (void)N; (void)K;
  (void)ldA; (void)ldB; (void)ldC; (void)alpha; (void)stream;
#endif
}

}  // namespace af2fp8gemm12
