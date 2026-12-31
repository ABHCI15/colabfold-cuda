// Offline CPU-only regression test for af2/src/af2_sp80.h and af2/src/af2_sp80_tu.cu.
//
// Compile & run:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -DLF_AF2_SP80=1 af2/test_af2_sp80.cpp -o /tmp/test_af2_sp80 && /tmp/test_af2_sp80
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -DLF_AF2_SP80=1 -DLF_AF2_SP80_ENV=1 af2/test_af2_sp80.cpp -o /tmp/test_af2_sp80_env && /tmp/test_af2_sp80_env
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -DLF_AF2_SP80=0 af2/test_af2_sp80.cpp -o /tmp/test_af2_sp80_off && /tmp/test_af2_sp80_off

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal Mock CUDA Runtime & FP16/BF16 Types (CPU-only host harness)
// ---------------------------------------------------------------------------
#define LF_AF2_SP80_NO_CUDA_HEADERS 1
#define LF_AF2_SP80_HOST_HOOKS 1
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__

struct half {
  uint16_t bits = 0;
};
struct __nv_bfloat16 {
  uint16_t bits = 0;
};
using cudaStream_t = void*;

enum cudaError_t {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorInvalidDeviceFunction = 98,
  cudaErrorNoKernelImageForDevice = 209,
  cudaErrorNotSupported = 801,
  cudaErrorIllegalAddress = 700,
  cudaErrorLaunchFailure = 719,
};

enum cudaDeviceAttr {
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76,
  cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
  cudaDevAttrMaxSharedMemoryPerMultiprocessor = 81,
};

enum cudaFuncAttribute {
  cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
};

enum cudaStreamCaptureMode {
  cudaStreamCaptureModeGlobal = 0,
  cudaStreamCaptureModeThreadLocal = 1,
  cudaStreamCaptureModeRelaxed = 2,
};

struct cudaFuncAttributes {
  int ptxVersion = 0;
  int binaryVersion = 0;
  int numRegs = 0;
};

#if defined(LF_AF2_SP80) && LF_AF2_SP80
namespace mock_cuda {

struct DevSpec {
  int major = 8;
  int minor = 0;
  int maxSmemOptIn = 166912;
  int perSm = 167936;
  int ptxVersion = 80;
  int binaryVersion = 80;
  int numRegs = 64;
  cudaError_t attrErr = cudaSuccess;
  cudaError_t funcAttrErr = cudaSuccess;
  cudaError_t funcSetErr = cudaSuccess;
};

static int gCurDev = 0;
static cudaError_t gLastErr = cudaSuccess;
static int gGetLastErrCalls = 0;
static int gFuncAttrCalls = 0;
static DevSpec gDevs[16];

static void resetDevDefaults() {
  for (int i = 0; i < 16; ++i) gDevs[i] = DevSpec{};
}

}  // namespace mock_cuda

static cudaError_t cudaPeekAtLastError() { return mock_cuda::gLastErr; }
static cudaError_t cudaGetLastError() {
  ++mock_cuda::gGetLastErrCalls;
  const cudaError_t e = mock_cuda::gLastErr;
  mock_cuda::gLastErr = cudaSuccess;
  return e;
}
static cudaError_t cudaGetDevice(int* dev) {
  if (mock_cuda::gLastErr != cudaSuccess) return mock_cuda::gLastErr;
  *dev = mock_cuda::gCurDev;
  return cudaSuccess;
}
static cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int dev) {
  if (dev < 0 || dev >= 16) {
    mock_cuda::gLastErr = cudaErrorInvalidValue;
    return cudaErrorInvalidValue;
  }
  const auto& d = mock_cuda::gDevs[dev];
  if (d.attrErr != cudaSuccess) {
    mock_cuda::gLastErr = d.attrErr;
    return d.attrErr;
  }
  switch (attr) {
    case cudaDevAttrComputeCapabilityMajor: *val = d.major; break;
    case cudaDevAttrComputeCapabilityMinor: *val = d.minor; break;
    case cudaDevAttrMaxSharedMemoryPerBlockOptin: *val = d.maxSmemOptIn; break;
    case cudaDevAttrMaxSharedMemoryPerMultiprocessor: *val = d.perSm; break;
  }
  return cudaSuccess;
}
static cudaError_t cudaThreadExchangeStreamCaptureMode(cudaStreamCaptureMode* mode) {
  (void)mode;
  return cudaSuccess;
}
template <class Fn>
static cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, Fn) {
  ++mock_cuda::gFuncAttrCalls;
  const auto& d = mock_cuda::gDevs[mock_cuda::gCurDev];
  if (d.funcAttrErr != cudaSuccess) {
    mock_cuda::gLastErr = d.funcAttrErr;
    return d.funcAttrErr;
  }
  attr->ptxVersion = d.ptxVersion;
  attr->binaryVersion = d.binaryVersion;
  attr->numRegs = d.numRegs;
  return cudaSuccess;
}
template <class Fn>
static cudaError_t cudaFuncSetAttribute(Fn, cudaFuncAttribute, int) {
  const auto& d = mock_cuda::gDevs[mock_cuda::gCurDev];
  if (d.funcSetErr != cudaSuccess) {
    mock_cuda::gLastErr = d.funcSetErr;
    return d.funcSetErr;
  }
  return cudaSuccess;
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 binary16 / bfloat16 Conversion Helpers
// ---------------------------------------------------------------------------
static uint32_t floatToBits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}
static float bitsToFloat(uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static bool halfIsNonFin(half h) { return (h.bits & 0x7C00u) == 0x7C00u; }
static bool bf16IsNonFin(__nv_bfloat16 b) { return (b.bits & 0x7F80u) == 0x7F80u; }

static float halfToFloatSlow(half h) {
  const uint32_t sign = (uint32_t)(h.bits & 0x8000u) << 16;
  const uint32_t exp = (h.bits >> 10) & 0x1Fu;
  const uint32_t mant = h.bits & 0x03FFu;
  if (exp == 0) {
    if (mant == 0) return bitsToFloat(sign);
    float v = std::ldexp((float)mant, -24);
    return sign ? -v : v;
  }
  if (exp == 31) {
    if (mant == 0) return bitsToFloat(sign | 0x7F800000u);
    return bitsToFloat(sign | 0x7FC00000u | (mant << 13));
  }
  return bitsToFloat(sign | ((exp + 112u) << 23) | (mant << 13));
}

static const std::array<float, 65536>& halfLut() {
  static const std::array<float, 65536> lut = [] {
    std::array<float, 65536> t{};
    for (uint32_t i = 0; i < 65536u; ++i) t[i] = halfToFloatSlow(half{(uint16_t)i});
    return t;
  }();
  return lut;
}

static inline float halfToFloat(half h) { return halfLut()[h.bits]; }

static half floatToHalf(float f) {
  const uint32_t u = floatToBits(f);
  const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
  const uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t mant = u & 0x007FFFFFu;
  if (exp == 255) {
    if (mant == 0) return half{(uint16_t)(sign | 0x7C00u)};
    return half{(uint16_t)(sign | 0x7E00u)};
  }
  const int e = (int)exp - 127 + 15;
  if (e >= 31) return half{(uint16_t)(sign | 0x7C00u)};
  if (e <= 0) {
    if (e < -10) return half{sign};
    const uint32_t m = mant | 0x00800000u;
    const int shift = 14 - e;
    uint32_t res = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t halfBit = 1u << (shift - 1);
    if (rem > halfBit || (rem == halfBit && (res & 1u))) ++res;
    return half{(uint16_t)(sign | res)};
  }
  uint32_t res = ((uint32_t)e << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
  return half{(uint16_t)(sign | res)};
}

static __nv_bfloat16 floatToBf16(float f) {
  const uint32_t u = floatToBits(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return __nv_bfloat16{(uint16_t)((u >> 16) | 0x0040u)};
  const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  return __nv_bfloat16{(uint16_t)(r >> 16)};
}

// ---------------------------------------------------------------------------
// Host Hooks Implementing Exact Semantics of the 4 Kernels in af2_sp80_tu.cu
// ---------------------------------------------------------------------------
namespace af2sp80_host_hooks {

static constexpr int QB = 32;
static constexpr int BK = 8;
static constexpr int RB = 8;
static constexpr int D_HEAD = 32;
static constexpr float INV_LOG2E = 0.6931471805599453f;
static constexpr float LOG2E_F = 1.4426950408889634f;
static constexpr float INV_T_PM = 0.8f;
static constexpr float C_ENV = 0.45f;
static constexpr float W_LSE = 1.0f;
static constexpr float W_PM = 3.0f;
static constexpr float W_BM = 0.35f;

struct Recorder {
  int aggBiasCalls = 0;
  int poolQkCalls = 0;
  int topkCalls = 0;
  int flashCalls = 0;
  std::vector<int> sliceRowCounts;
  std::vector<int32_t> capturedBlkIdx;  // flattened across all slices of a call
  std::vector<float> capturedQrad;
  std::vector<float> capturedKrad;
  bool recordAll = false;
  bool flashSampledQ = false;  // when true, flash evaluates qb in {0, nqBlk/2, nqBlk-1} for speed at L=4096

  void reset(bool record = false, bool sampled = false) {
    aggBiasCalls = poolQkCalls = topkCalls = flashCalls = 0;
    sliceRowCounts.clear();
    capturedBlkIdx.clear();
    capturedQrad.clear();
    capturedKrad.clear();
    recordAll = record;
    flashSampledQ = sampled;
  }
};

static Recorder gRec;

static size_t kMeanOffset(int gh, int NK_BLK, int kb, int d) {
  return (((size_t)gh * 8 + (d >> 2)) * NK_BLK + kb) * 4 + (d & 3);
}

static void aggBias(
    const half* bias_log2, float* b_lse_out, float* b_mean_out, float* b_pmass_out,
    int N, int stride, int NQ_BLK, int NK_BLK, int heads, unsigned* pvOvf, cudaStream_t) {
  ++gRec.aggBiasCalls;
  for (int h = 0; h < heads; ++h) {
    const half* bHead = bias_log2 + (size_t)h * N * stride;
    for (int qb = 0; qb < NQ_BLK; ++qb) {
      const int q0 = qb * QB;
      const int q1 = std::min(N, q0 + QB);
      std::vector<float> lseT(NK_BLK);
      float gmax = -1e30f;
      for (int kb = 0; kb < NK_BLK; ++kb) {
        const int k0 = kb * BK;
        const int k1 = std::min(N, k0 + BK);
        float mx = -1e30f, sum = 0.0f;
        int cnt = 0;
        bool hasNonFin = false;
        for (int q = q0; q < q1; ++q) {
          for (int k = k0; k < k1; ++k) {
            const half hv = bHead[(size_t)q * stride + k];
            const float v = halfToFloat(hv) * INV_LOG2E;
            if (!std::isfinite(v)) hasNonFin = true;
            mx = std::fmax(mx, v);
            sum += v;
            ++cnt;
          }
        }
        float esum = 0.0f;
        if (!hasNonFin) {
          for (int q = q0; q < q1; ++q) {
            for (int k = k0; k < k1; ++k) {
              esum += std::exp(halfToFloat(bHead[(size_t)q * stride + k]) * INV_LOG2E - mx);
            }
          }
        } else if (pvOvf) {
          *pvOvf = 1u;
        }
        const float lse = hasNonFin ? bitsToFloat(0x7fc00000u) : (mx + std::log(esum / (float)std::max(cnt, 1) + 1e-12f));
        const float mean = hasNonFin ? bitsToFloat(0x7fc00000u) : (sum / (float)std::max(cnt, 1));
        const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
        b_lse_out[o] = lse;
        b_mean_out[o] = mean;
        const float lt = lse * INV_T_PM;
        lseT[kb] = lt;
        if (std::isfinite(lt)) gmax = std::fmax(gmax, lt);
      }
      float gsum = 0.0f;
      for (int kb = 0; kb < NK_BLK; ++kb) {
        if (std::isfinite(lseT[kb])) {
          const float e = std::exp(lseT[kb] - gmax);
          lseT[kb] = e;
          gsum += e;
        }
      }
      gsum += 1e-12f;
      for (int kb = 0; kb < NK_BLK; ++kb) {
        const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
        b_pmass_out[o] = lseT[kb] / gsum;
      }
    }
  }
}

static void poolQk(
    const half* qkvg, float* q_mean_out, float* q_rad_out, float* k_mean_out, float* k_rad_out,
    int B, int N, int heads, int NQ_BLK, int NK_BLK, int G, unsigned* pvOvf, cudaStream_t) {
  ++gRec.poolQkCalls;
  gRec.sliceRowCounts.push_back(B);
  const size_t Wd = (size_t)heads * D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)N * posStride;

  for (int gh = 0; gh < G * heads; ++gh) {
    const int g = gh / heads;
    const int h = gh % heads;
    const int b0 = g * RB;
    const int b1 = std::min(B, b0 + RB);
    const int nRows = (b1 - b0 + 1) >> 1;

    for (int qb = 0; qb < NQ_BLK; ++qb) {
      float qSum[D_HEAD] = {};
      int totalCnt = 0;
      bool anyQbad = false;

      for (int warp = 0; warp < 4; ++warp) {
        const int kb = qb * 4 + warp;
        const int k0 = kb * BK;
        const int k1 = std::min(N, k0 + BK);
        const int nTok = (k0 < N) ? (k1 - k0) : 0;
        const int nSamples = nRows * nTok;
        if (nSamples == 0) continue;

        bool kBad = false, qBad = false;
        float kAcc[D_HEAD] = {}, kWsum = 0.0f;

        for (int r = 0; r < nRows; ++r) {
          const int bEven = b0 + r * 2;
          const int bOdd = bEven + 1;
          for (int t = 0; t < nTok; ++t) {
            const int kPhys = k0 + t;
            const half* pEven = qkvg + (size_t)bEven * rowStride + (size_t)kPhys * posStride + (size_t)h * D_HEAD;
            float n2 = 0.0f;
            float kf[D_HEAD];
            for (int c = 0; c < D_HEAD; ++c) {
              if (halfIsNonFin(pEven[c])) qBad = true;
              if (halfIsNonFin(pEven[Wd + c])) kBad = true;
              const float fq = halfToFloat(pEven[c]);
              const float fk = halfToFloat(pEven[Wd + c]);
              qSum[c] += fq;
              kf[c] = fk;
              n2 += fk * fk;
            }
            const float w = std::sqrt(n2 + 1e-8f);
            kWsum += w;
            for (int c = 0; c < D_HEAD; ++c) kAcc[c] += kf[c] * w;

            // Odd row non-finite scan (exact match with sp80_pool_qk_k).
            if (bOdd < b1) {
              const half* pOdd = qkvg + (size_t)bOdd * rowStride + (size_t)kPhys * posStride + (size_t)h * D_HEAD;
              for (int c = 0; c < D_HEAD; ++c) {
                if (halfIsNonFin(pOdd[c])) qBad = true;
                if (halfIsNonFin(pOdd[Wd + c])) kBad = true;
              }
            }
          }
        }

        if ((kBad || qBad) && pvOvf) *pvOvf = 1u;
        if (qBad) anyQbad = true;

        float mk[D_HEAD];
        const float invKw = !(kWsum <= 1e-8f) ? (1.0f / kWsum) : 0.0f;
        for (int c = 0; c < D_HEAD; ++c) {
          mk[c] = kAcc[c] * invKw;
          k_mean_out[kMeanOffset(gh, NK_BLK, kb, c)] = mk[c];
        }

        float kRad = 0.0f;
        for (int r = 0; r < nRows; ++r) {
          const int bEven = b0 + r * 2;
          for (int t = 0; t < nTok; ++t) {
            const half* pEven = qkvg + (size_t)bEven * rowStride + (size_t)(k0 + t) * posStride + (size_t)h * D_HEAD + Wd;
            float d2 = 0.0f;
            for (int c = 0; c < D_HEAD; ++c) {
              const float d = halfToFloat(pEven[c]) - mk[c];
              d2 += d * d;
            }
            kRad += std::sqrt(d2 + 1e-12f);
          }
        }
        k_rad_out[(size_t)gh * NK_BLK + kb] = kBad ? bitsToFloat(0x7fc00000u) : (kRad / (float)nSamples);
        totalCnt += nSamples;
      }

      const float invTot = (totalCnt > 0) ? (1.0f / (float)totalCnt) : 0.0f;
      float mq[D_HEAD];
      float* qOut = q_mean_out + ((size_t)gh * NQ_BLK + qb) * D_HEAD;
      for (int c = 0; c < D_HEAD; ++c) {
        mq[c] = qSum[c] * invTot;
        qOut[c] = mq[c];
      }

      float qRad = 0.0f;
      for (int warp = 0; warp < 4; ++warp) {
        const int kb = qb * 4 + warp;
        const int k0 = kb * BK;
        const int k1 = std::min(N, k0 + BK);
        const int nTok = (k0 < N) ? (k1 - k0) : 0;
        for (int r = 0; r < nRows; ++r) {
          const int bEven = b0 + r * 2;
          for (int t = 0; t < nTok; ++t) {
            const half* pEven = qkvg + (size_t)bEven * rowStride + (size_t)(k0 + t) * posStride + (size_t)h * D_HEAD;
            float d2 = 0.0f;
            for (int c = 0; c < D_HEAD; ++c) {
              const float d = halfToFloat(pEven[c]) - mq[c];
              d2 += d * d;
            }
            qRad += std::sqrt(d2 + 1e-12f);
          }
        }
      }
      q_rad_out[(size_t)gh * NQ_BLK + qb] = anyQbad ? bitsToFloat(0x7fc00000u) : (qRad * invTot);
    }
  }

  if (gRec.recordAll) {
    gRec.capturedQrad.insert(gRec.capturedQrad.end(), q_rad_out, q_rad_out + (size_t)G * heads * NQ_BLK);
    gRec.capturedKrad.insert(gRec.capturedKrad.end(), k_rad_out, k_rad_out + (size_t)G * heads * NK_BLK);
  }
}

static void topk(
    int nkKeep, const float* Q_blk, const float* q_rad, const float* K_blk, const float* k_rad,
    const float* b_lse, const float* b_mean, const float* b_pmass, int32_t* BlkIdx,
    int heads, int NQ_BLK, int NK_BLK, int G, float scale, cudaStream_t) {
  ++gRec.topkCalls;
  std::vector<uint32_t> ord(NK_BLK);
  for (int gh = 0; gh < G * heads; ++gh) {
    const int h = gh % heads;
    for (int qb = 0; qb < NQ_BLK; ++qb) {
      const float* qPtr = Q_blk + ((size_t)gh * NQ_BLK + qb) * D_HEAD;
      const float qr = q_rad[(size_t)gh * NQ_BLK + qb];
      uint32_t hiKey = 0u, loKey = 0xFFFFFFFFu;
      for (int kb = 0; kb < NK_BLK; ++kb) {
        float dot = 0.0f;
        for (int c = 0; c < D_HEAD; ++c) dot += qPtr[c] * K_blk[kMeanOffset(gh, NK_BLK, kb, c)];
        const float kr = k_rad[(size_t)gh * NK_BLK + kb];
        const size_t b_off = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
        const float bm = b_mean[b_off];
        float sc = (dot + C_ENV * qr * kr) * scale
                 + W_LSE * b_lse[b_off]
                 + W_PM * b_pmass[b_off]
                 + W_BM * (bm > 0.0f ? bm : 0.0f);
        if (std::isnan(sc) || std::isnan(qr) || std::isnan(kr)) sc = bitsToFloat(0x7f800000u);
        uint32_t u = floatToBits(sc);
        if (u == 0x80000000u) u = 0u;
        const uint32_t k = u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
        ord[kb] = k;
        hiKey = std::max(hiKey, k);
        loKey = std::min(loKey, k);
      }

      uint32_t lo = loKey, hi = hiKey, thr = lo;
      int gtCnt = -1;
      for (int it = 0; it < 32; ++it) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        int cnt = 0;
        for (int idx = 0; idx < NK_BLK; ++idx) {
          if (ord[idx] > mid) ++cnt;
        }
        if (cnt == nkKeep) {
          thr = mid;
          gtCnt = cnt;
          break;
        }
        if (cnt > nkKeep) lo = mid + 1u;
        else hi = mid;
        if (lo >= hi) {
          thr = lo;
          break;
        }
      }

      int32_t* outIdx = BlkIdx + ((size_t)gh * NQ_BLK + qb) * nkKeep;
      if (gtCnt == nkKeep) {
        int pos = 0;
        for (int idx = 0; idx < NK_BLK; ++idx) {
          if (ord[idx] > thr && pos < nkKeep) outIdx[pos++] = idx;
        }
      } else {
        int gtTot = 0;
        for (int idx = 0; idx < NK_BLK; ++idx) {
          if (ord[idx] > thr) ++gtTot;
        }
        const int eqNeed = nkKeep - gtTot;
        int pos = 0, eqTaken = 0;
        for (int idx = 0; idx < NK_BLK; ++idx) {
          if (ord[idx] > thr) {
            if (pos < nkKeep) outIdx[pos++] = idx;
          } else if (ord[idx] == thr && eqTaken < eqNeed) {
            if (pos < nkKeep) outIdx[pos++] = idx;
            ++eqTaken;
          }
        }
      }
    }
  }
  if (gRec.recordAll) {
    gRec.capturedBlkIdx.insert(gRec.capturedBlkIdx.end(), BlkIdx, BlkIdx + (size_t)G * heads * NQ_BLK * nkKeep);
  }
}

template <class OT>
static void flash(
    int nkKeep, const half* qkvg, const half* bias, int biasStride, const int32_t* BlkIdx, OT* out,
    int n, int heads, float scale, size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride, int nqBlk, unsigned* pvOvf, cudaStream_t) {
  ++gRec.flashCalls;
  const size_t Wd = (size_t)heads * D_HEAD;
  std::vector<int> qBlocks;
  if (gRec.flashSampledQ) {
    qBlocks.push_back(0);
    if (nqBlk > 2) qBlocks.push_back(nqBlk / 2);
    if (nqBlk > 1) qBlocks.push_back(nqBlk - 1);
  } else {
    qBlocks.resize(nqBlk);
    for (int qb = 0; qb < nqBlk; ++qb) qBlocks[qb] = qb;
  }

  for (size_t rl = 0; rl < rowsTotal; ++rl) {
    const int g = (int)(rl / RB);
    for (int h = 0; h < heads; ++h) {
      const half* base = qkvg + rl * rowStride + (size_t)h * D_HEAD;
      const half* bHead = bias + (size_t)h * n * biasStride;
      for (int qb : qBlocks) {
        const int32_t* blks = BlkIdx + (((size_t)g * heads + h) * nqBlk + qb) * nkKeep;
        const int q0 = qb * QB;
        const int q1 = std::min(n, q0 + QB);
        for (int qi = q0; qi < q1; ++qi) {
          float qf[D_HEAD];
          for (int d = 0; d < D_HEAD; ++d) qf[d] = halfToFloat(base[(size_t)qi * posStride + d]) * scale * LOG2E_F;

          float mx = -std::numeric_limits<float>::infinity();
          float logits[256];
          for (int bi = 0; bi < nkKeep; ++bi) {
            const int kb = blks[bi];
            for (int kk = 0; kk < BK; ++kk) {
              const int phys = kb * BK + kk;
              if (phys >= n) {
                logits[bi * BK + kk] = -std::numeric_limits<float>::infinity();
                continue;
              }
              float s = halfToFloat(bHead[(size_t)qi * biasStride + phys]);
              const half* kp = base + (size_t)phys * posStride + Wd;
              for (int d = 0; d < D_HEAD; ++d) s += qf[d] * halfToFloat(kp[d]);
              logits[bi * BK + kk] = s;
              if (std::isnan(s) || s > mx) mx = s;
            }
          }

          float lsum = 0.0f;
          float acc[D_HEAD] = {};
          for (int bi = 0; bi < nkKeep; ++bi) {
            const int kb = blks[bi];
            for (int kk = 0; kk < BK; ++kk) {
              const int phys = kb * BK + kk;
              if (phys >= n) continue;
              const float p = std::exp2(logits[bi * BK + kk] - mx);
              lsum += p;
              const half* vp = base + (size_t)phys * posStride + 2 * Wd;
              for (int d = 0; d < D_HEAD; ++d) acc[d] += p * halfToFloat(vp[d]);
            }
          }
          const float inv = 1.0f / lsum;
          OT* outP = out + rl * outRowStride + (size_t)qi * outPosStride + (size_t)h * D_HEAD;
          const half* gp = base + (size_t)qi * posStride + 3 * Wd;
          bool bad = false;
          for (int d = 0; d < D_HEAD; ++d) {
            const float sig = 1.0f / (1.0f + std::exp(-halfToFloat(gp[d])));
            const float y = acc[d] * inv * sig;
            if constexpr (std::is_same_v<OT, half>) {
              const half yh = floatToHalf(y);
              if (halfIsNonFin(yh)) bad = true;
              outP[d] = yh;
            } else {
              const __nv_bfloat16 yb = floatToBf16(y);
              if (bf16IsNonFin(yb)) bad = true;
              outP[d] = yb;
            }
          }
          if (bad && pvOvf) *pvOvf = 1u;
        }
      }
    }
  }
}

}  // namespace af2sp80_host_hooks
#endif

// Include the REAL production TU directly so every host function is tested verbatim.
#include "src/af2_sp80_tu.cu"

#if LF_AF2_SP80
// ---------------------------------------------------------------------------
// Test Utilities
// ---------------------------------------------------------------------------
static uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

static float randSigned(uint32_t& s, float amp = 0.5f) {
  const float u = (float)(xorshift32(s) & 0xFFFFu) / 32768.0f - 1.0f;
  return u * amp;
}

struct AlignedBuf {
  std::vector<uint8_t> raw;
  size_t usableBytes = 0;
  static constexpr size_t GUARD = 64;
  static constexpr uint8_t CANARY = 0xA5;

  explicit AlignedBuf(size_t bytes) : raw(bytes + 2 * GUARD + 16, CANARY), usableBytes(bytes) {}

  void* data() {
    uintptr_t p = reinterpret_cast<uintptr_t>(raw.data() + GUARD);
    p = (p + 15u) & ~uintptr_t(15u);
    return reinterpret_cast<void*>(p);
  }
  size_t leadOffset() const {
    uintptr_t base = reinterpret_cast<uintptr_t>(raw.data());
    uintptr_t p = (base + GUARD + 15u) & ~uintptr_t(15u);
    return (size_t)(p - base);
  }
  void checkCanaries() const {
    const size_t lo = leadOffset();
    for (size_t i = 0; i < lo; ++i) assert(raw[i] == CANARY);
    for (size_t i = lo + usableBytes; i < raw.size(); ++i) assert(raw[i] == CANARY);
  }
};

static af2sp80::FoldPolicy validPolicy(int L = 1000) {
  af2sp80::FoldPolicy p{};
  p.cc = 80;
  p.L = L;
  p.fast = true;
  p.pair16 = true;
  p.tight = false;
  p.warm = false;
  p.hasOracle = false;
  p.writeFrames = false;
  p.saveEmbeddings = false;
  p.dropout = false;
  p.tolerance = 0.0;
  p.passes = 4;
  p.pvHaccOff = false;
  p.pvHaccHold = false;
  p.sparseApprox2 = true;
  return p;
}

static void testBoundedScratchAndAlignment() {
  // 1. Bounded scratch math at L=4096, K=192 (nkKeep=24)
  const auto mTri4096 = af2sp80::layout(4096, 4096, 4, 24);
  assert(mTri4096.sliceRows == af2sp80::SLICE_ROWS);
  assert(mTri4096.offBlse == 0);
  // Shared bias stats: 3 * (4 * 128 * 512 * 4) = 3,145,728 B = exact 3.0 MiB
  assert(mTri4096.offQblk == 3u * 1048576u);
  // Total: 3 MiB + (2 + 0.0625 + 8 + 0.25 + 1.5) MiB = 14.8125 MiB = 15,532,032 B (vs 192 MiB unsliced!)
  assert(mTri4096.totalBytes == 15532032u);
  assert(af2sp80::metaBytes(4096, 4096, 4, 24) == af2sp80::metaBytes(4096, 256, 4, 24));
  assert(af2sp80::metaBytes(4096, 100000, 4, 24) == 15532032u);

  // MSA RowAttn (H=8, L=4096, nkKeep=24) bounded even for 5120 rows
  assert(af2sp80::metaBytes(4096, 5120, 8, 24) == 31064064u);

  // Bias offsets invariant across rows and nkKeep (required for reuseBias across outer chunks)
  const auto refL = af2sp80::layout(1003, 1003, 4, 16);
  for (size_t r : {size_t(1), size_t(3), size_t(107), size_t(128), size_t(256), size_t(1003)}) {
    for (int nk : {8, 16, 24, 32}) {
      const auto cur = af2sp80::layout(1003, r, 4, nk);
      assert(cur.offBlse == refL.offBlse);
      assert(cur.offBmean == refL.offBmean);
      assert(cur.offBpm == refL.offBpm);
      assert(cur.offQblk == refL.offQblk);
      assert((cur.offBlse & 15u) == 0 && (cur.offBmean & 15u) == 0 && (cur.offBpm & 15u) == 0);
      assert((cur.offQblk & 15u) == 0 && (cur.offQrad & 15u) == 0 && (cur.offKblk & 15u) == 0);
      assert((cur.offKrad & 15u) == 0 && (cur.offBidx & 15u) == 0);
    }
  }

  // Outer chunk alignment: AF2_CHUNK / (L * 4 * 128) rounded down to multiple of RB=8
  constexpr size_t AF2_CHUNK = (size_t)64 << 20;
  assert(af2sp80::alignChunkRows(AF2_CHUNK / ((size_t)1000 * 512)) == 128);  // 131 -> 128
  assert(af2sp80::alignChunkRows(AF2_CHUNK / ((size_t)1003 * 512)) == 128);  // 130 -> 128
  assert(af2sp80::alignChunkRows(AF2_CHUNK / ((size_t)1400 * 512)) == 88);   //  93 -> 88
  assert(af2sp80::alignChunkRows(AF2_CHUNK / ((size_t)4096 * 512)) == 32);   //  32 -> 32
  assert(af2sp80::alignChunkRows(16) == 16);
  assert(af2sp80::alignChunkRows(8) == 8);
  assert(af2sp80::alignChunkRows(7) == 7);
  assert(af2sp80::alignChunkRows(1) == 1);
  std::printf("[PASS] bounded scratch layout & RB=8 chunk alignment\n");
}

template <class OT>
static void checkWholeVsChunkedCase(int L, size_t totalRows, size_t chunkR, int heads, int nkKeep, bool sampledFlash) {
  assert(chunkR >= (size_t)af2sp80::RB && (chunkR % (size_t)af2sp80::RB) == 0);
  const int stride = ((L + 7) / 8) * 8;
  const size_t Wd = (size_t)heads * af2sp80::D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)L * posStride;
  const size_t outRowStride = (size_t)L * Wd;

  AlignedBuf qkvgBuf(totalRows * rowStride * sizeof(half));
  AlignedBuf biasBuf((size_t)heads * L * stride * sizeof(half));
  half* qkvg = static_cast<half*>(qkvgBuf.data());
  half* bias = static_cast<half*>(biasBuf.data());

  uint32_t rng = 0x12345678u ^ (uint32_t)L ^ ((uint32_t)totalRows << 16);
  for (size_t i = 0; i < totalRows * rowStride; ++i) qkvg[i] = floatToHalf(randSigned(rng, 0.35f));
  for (size_t i = 0; i < (size_t)heads * L * stride; ++i) bias[i] = floatToHalf(randSigned(rng, 1.5f));

  const float scale = 1.0f / std::sqrt((float)af2sp80::D_HEAD);

  // 1) Whole-call execution (internally sliced by SLICE_ROWS = 256)
  AlignedBuf outWholeBuf(totalRows * outRowStride * sizeof(OT));
  OT* outWhole = static_cast<OT*>(outWholeBuf.data());
  std::memset(outWhole, 0, totalRows * outRowStride * sizeof(OT));
  AlignedBuf metaWholeBuf(af2sp80::metaBytes(L, totalRows, heads, nkKeep));
  unsigned pvWhole = 0u;
  af2sp80_host_hooks::gRec.reset(true, sampledFlash);
  const bool okWhole = af2sp80::launch<OT>(qkvg, bias, stride, outWhole, L, heads, totalRows, scale, nkKeep,
                                           metaWholeBuf.data(), &pvWhole, nullptr, false);
  assert(okWhole);
  assert(pvWhole == 0u);
  metaWholeBuf.checkCanaries();
  assert(af2sp80_host_hooks::gRec.aggBiasCalls == 1);
  const auto wholeBlkIdx = af2sp80_host_hooks::gRec.capturedBlkIdx;
  const auto wholeSlices = af2sp80_host_hooks::gRec.sliceRowCounts;
  const size_t expectedSlices = (totalRows + af2sp80::SLICE_ROWS - 1) / af2sp80::SLICE_ROWS;
  assert(wholeSlices.size() == expectedSlices);
  for (size_t s = 0; s + 1 < wholeSlices.size(); ++s) assert((size_t)wholeSlices[s] == af2sp80::SLICE_ROWS);

  // Snapshot shared bias stats after whole call to verify reuseBias preserves them byte-for-byte.
  const size_t biasStatBytes = af2sp80::layout(L, totalRows, heads, nkKeep).offQblk;
  std::vector<uint8_t> biasStatsSnap(biasStatBytes);
  std::memcpy(biasStatsSnap.data(), metaWholeBuf.data(), biasStatBytes);

  // 2) Outer-chunked execution (with chunk size chunkR aligned to RB=8 and reuseBias for b0 > 0)
  AlignedBuf outChunkBuf(totalRows * outRowStride * sizeof(OT));
  OT* outChunk = static_cast<OT*>(outChunkBuf.data());
  std::memset(outChunk, 0, totalRows * outRowStride * sizeof(OT));
  AlignedBuf metaChunkBuf(af2sp80::metaBytes(L, chunkR, heads, nkKeep));
  unsigned pvChunk = 0u;
  af2sp80_host_hooks::gRec.reset(true, sampledFlash);
  for (size_t b0 = 0; b0 < totalRows; b0 += chunkR) {
    const size_t bc = std::min(chunkR, totalRows - b0);
    const bool ok = af2sp80::launch<OT>(qkvg + b0 * rowStride, bias, stride, outChunk + b0 * outRowStride,
                                        L, heads, bc, scale, nkKeep, metaChunkBuf.data(), &pvChunk, nullptr, b0 > 0);
    assert(ok);
    // Shared bias stats must remain byte-for-byte untouched across every chunk.
    assert(std::memcmp(metaChunkBuf.data(), biasStatsSnap.data(), biasStatBytes) == 0);
  }
  assert(pvChunk == 0u);
  metaChunkBuf.checkCanaries();
  assert(af2sp80_host_hooks::gRec.aggBiasCalls == 1);  // computed ONCE across all outer chunks!
  const auto chunkBlkIdx = af2sp80_host_hooks::gRec.capturedBlkIdx;

  // 3) BIT-EXACT comparison of every single BlkIdx entry and every single output bit!
  assert(wholeBlkIdx.size() == chunkBlkIdx.size());
  assert(wholeBlkIdx == chunkBlkIdx);
  for (size_t i = 0; i < totalRows * outRowStride; ++i) {
    assert(outWhole[i].bits == outChunk[i].bits);
  }
}

static void testWholeVsChunkedBitExact() {
  // Ensure device 0 is ready on sm_80.
  mock_cuda::resetDevDefaults();
  mock_cuda::gCurDev = 0;
  mock_cuda::gLastErr = cudaSuccess;
  assert(af2sp80::ready());

  // Full all-query flash + topk across SLICE_ROWS=256 and R=128 (with odd tail!)
  checkWholeVsChunkedCase<half>(1003, 267, 128, 4, 16, false);

  // Full rows = L for L=1000, L=1003 (half & bf16), L=1400 (all BlkIdx bit-exact + boundary-query flash bit-exact)
  checkWholeVsChunkedCase<half>(1000, 1000, 128, 4, 16, true);
  checkWholeVsChunkedCase<half>(1003, 1003, 128, 4, 16, true);
  checkWholeVsChunkedCase<__nv_bfloat16>(1003, 267, 128, 4, 16, true);
  checkWholeVsChunkedCase<half>(1400, 1400, 88, 4, 16, true);
  checkWholeVsChunkedCase<half>(1400, 1400, 128, 4, 16, true);

  // L=4096 crossing SLICE_ROWS=256 with R=32 (exact AF2_CHUNK/4096/512) and R=128 + odd tail
  checkWholeVsChunkedCase<half>(4096, 291, 32, 4, 24, true);
  checkWholeVsChunkedCase<half>(4096, 291, 128, 4, 24, true);

  std::printf("[PASS] whole vs chunked bit-exact BlkIdx & outputs (L=1000, 1003, 1400, 4096; half & bf16)\n");
  std::fflush(stdout);
}

static void testOddRowNonFiniteFailClosed() {
  const int L = 1003;
  const int stride = ((L + 7) / 8) * 8;
  const int heads = 4;
  const int nkKeep = 16;  // K=128 out of NK_BLK=126 blocks
  const size_t rows = 267;  // crosses SLICE_ROWS=256 AND ends in a partial tail group [264..267) with odd row 265
  const size_t Wd = (size_t)heads * af2sp80::D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)L * posStride;
  const size_t outRowStride = (size_t)L * Wd;
  const float scale = 1.0f / std::sqrt((float)af2sp80::D_HEAD);
  const int nqBlk = (L + af2sp80::QB - 1) / af2sp80::QB;
  const int nkBlk = (L + af2sp80::BK - 1) / af2sp80::BK;

  // Target key block kbBad = 100: suppress its bias strongly (-50.0) so finite inputs NEVER select it.
  const int kbBad = 100;
  const int kTokBad = kbBad * af2sp80::BK + 3;

  AlignedBuf qkvgBuf(rows * rowStride * sizeof(half));
  AlignedBuf biasBuf((size_t)heads * L * stride * sizeof(half));
  half* qkvg = static_cast<half*>(qkvgBuf.data());
  half* bias = static_cast<half*>(biasBuf.data());

  uint32_t rng = 0xCAFEBABEu;
  for (size_t i = 0; i < rows * rowStride; ++i) qkvg[i] = floatToHalf(randSigned(rng, 0.2f));
  for (int h = 0; h < heads; ++h) {
    for (int q = 0; q < L; ++q) {
      for (int k = 0; k < stride; ++k) {
        const int kb = k / af2sp80::BK;
        const float v = (kb == kbBad) ? -50.0f : randSigned(rng, 0.5f);
        bias[((size_t)h * L + q) * stride + k] = floatToHalf(v);
      }
    }
  }

  AlignedBuf metaBuf(af2sp80::metaBytes(L, rows, heads, nkKeep));
  AlignedBuf outBuf(rows * outRowStride * sizeof(half));

  auto blkSelected = [&](const std::vector<int32_t>& blkIdx, size_t row, int h, int qb, int kb) {
    const size_t g = row / af2sp80::RB;
    const int32_t* p = blkIdx.data() + ((g * (size_t)heads + (size_t)h) * (size_t)nqBlk + (size_t)qb) * (size_t)nkKeep;
    for (int i = 0; i < nkKeep; ++i) {
      if (p[i] == kb) return true;
    }
    return false;
  };

  // Control: all finite -> pvOvf == 0 and kbBad is NOT selected.
  {
    unsigned pvOvf = 0u;
    af2sp80_host_hooks::gRec.reset(true, true);
    assert(af2sp80::launchF16(qkvg, bias, stride, static_cast<half*>(outBuf.data()),
                              L, heads, rows, scale, nkKeep, metaBuf.data(), &pvOvf, nullptr, false));
    assert(pvOvf == 0u);
    assert(!blkSelected(af2sp80_host_hooks::gRec.capturedBlkIdx, 1, 2, 0, kbBad));
    assert(!blkSelected(af2sp80_host_hooks::gRec.capturedBlkIdx, 265, 2, 0, kbBad));
  }

  const std::array<half, 3> badVals = {
      half{0x7E00u},  // qNaN
      half{0x7C00u},  // +Inf
      half{0xFC00u},  // -Inf
  };

  // Odd-row K non-finite on unselected block kbBad (rows 1, 7, and partial tail odd row 265)
  for (size_t badRow : {size_t(1), size_t(7), size_t(265)}) {
    assert((badRow & 1u) == 1u);
    const int badHead = 2;
    const size_t idx = badRow * rowStride + (size_t)kTokBad * posStride + Wd + (size_t)badHead * af2sp80::D_HEAD + 17;
    const half saved = qkvg[idx];
    for (half badH : badVals) {
      qkvg[idx] = badH;
      unsigned pvOvf = 0u;
      af2sp80_host_hooks::gRec.reset(true, true);
      assert(af2sp80::launchF16(qkvg, bias, stride, static_cast<half*>(outBuf.data()),
                                L, heads, rows, scale, nkKeep, metaBuf.data(), &pvOvf, nullptr, true));
      assert(pvOvf == 1u);
      const size_t g = badRow / af2sp80::RB;
      const size_t krIdx = (g * (size_t)heads + (size_t)badHead) * (size_t)nkBlk + (size_t)kbBad;
      assert(std::isnan(af2sp80_host_hooks::gRec.capturedKrad[krIdx]));
      assert(blkSelected(af2sp80_host_hooks::gRec.capturedBlkIdx, badRow, badHead, 0, kbBad));
    }
    qkvg[idx] = saved;
  }

  // Odd-row Q non-finite (rows 1 and partial tail odd row 265)
  for (size_t badRow : {size_t(1), size_t(265)}) {
    const int badHead = 1;
    const size_t idx = badRow * rowStride + (size_t)kTokBad * posStride + (size_t)badHead * af2sp80::D_HEAD + 5;
    const half saved = qkvg[idx];
    for (half badH : badVals) {
      qkvg[idx] = badH;
      unsigned pvOvf = 0u;
      af2sp80_host_hooks::gRec.reset(true, true);
      assert(af2sp80::launchF16(qkvg, bias, stride, static_cast<half*>(outBuf.data()),
                                L, heads, rows, scale, nkKeep, metaBuf.data(), &pvOvf, nullptr, true));
      assert(pvOvf == 1u);
      const size_t g = badRow / af2sp80::RB;
      const int badQb = kTokBad / af2sp80::QB;
      const size_t qrIdx = (g * (size_t)heads + (size_t)badHead) * (size_t)nqBlk + (size_t)badQb;
      assert(std::isnan(af2sp80_host_hooks::gRec.capturedQrad[qrIdx]));
    }
    qkvg[idx] = saved;
  }

  // Even-row K non-finite check too (row 0)
  {
    const size_t idx = 0 * rowStride + (size_t)kTokBad * posStride + Wd + 0 * af2sp80::D_HEAD + 3;
    const half saved = qkvg[idx];
    qkvg[idx] = badVals[0];
    unsigned pvOvf = 0u;
    af2sp80_host_hooks::gRec.reset(true, true);
    assert(af2sp80::launchF16(qkvg, bias, stride, static_cast<half*>(outBuf.data()),
                              L, heads, rows, scale, nkKeep, metaBuf.data(), &pvOvf, nullptr, true));
    assert(pvOvf == 1u);
    assert(blkSelected(af2sp80_host_hooks::gRec.capturedBlkIdx, 0, 0, 0, kbBad));
    qkvg[idx] = saved;
  }

  // Bias non-finite (NaN / +Inf / -Inf) on unselected block kbBad
  {
    const size_t bIdx = ((size_t)3 * L + 11) * stride + kTokBad;
    const half saved = bias[bIdx];
    for (half badH : badVals) {
      bias[bIdx] = badH;
      unsigned pvOvf = 0u;
      af2sp80_host_hooks::gRec.reset(true, true);
      assert(af2sp80::launchF16(qkvg, bias, stride, static_cast<half*>(outBuf.data()),
                                L, heads, rows, scale, nkKeep, metaBuf.data(), &pvOvf, nullptr, false));
      assert(pvOvf == 1u);
      assert(blkSelected(af2sp80_host_hooks::gRec.capturedBlkIdx, 0, 3, 0, kbBad));
    }
    bias[bIdx] = saved;
  }

  metaBuf.checkCanaries();
  std::printf("[PASS] odd-row K/Q & bias NaN/+Inf/-Inf fail-closed detection & promotion\n");
}

static void testFoldPolicyAndGating() {
  mock_cuda::resetDevDefaults();
  mock_cuda::gCurDev = 0;
  mock_cuda::gLastErr = cudaSuccess;

  const char* mainTri = "evoformer/evoformer_iteration/triangle_attention_starting_node";
  const char* mainMsa = "evoformer/evoformer_iteration/msa_row_attention_with_pair_bias";
  const char* extraTri = "evoformer/extra_msa_stack/triangle_attention_starting_node";

  // Valid baseline policy activates fold and both TriAttn + MSA RowAttn.
  assert(af2sp80::foldBegin(validPolicy(1000)));
  assert(af2sp80::isFoldActive());
  assert(af2sp80::isPassActive());
  assert(af2sp80::triEligible(mainTri, 2, 1000, 1000, 4, 32, 128, false));
  assert(af2sp80::msaEligible(mainMsa, 2, 1000, 1000, 8, 32, 256, false, 1.0f));

  // Block skip, extra MSA, mask, vScale, stride checks
  assert(!af2sp80::triEligible(mainTri, 0, 1000, 1000, 4, 32, 128, false));
  assert(!af2sp80::triEligible(mainTri, 1, 1000, 1000, 4, 32, 128, false));
  assert(!af2sp80::triEligible(extraTri, 2, 1000, 1000, 4, 32, 128, false));
  assert(!af2sp80::triEligible(mainTri, 2, 1000, 1000, 4, 32, 128, true));
  assert(!af2sp80::triEligible(mainTri, 2, 1000, 1001, 4, 32, 128, false));  // unaligned stride
  assert(!af2sp80::msaEligible(mainMsa, 2, 1000, 1000, 8, 32, 256, true, 1.0f));
  assert(!af2sp80::msaEligible(mainMsa, 2, 1000, 1000, 8, 32, 256, false, 0.5f));

  // DENSE_LAST transition: setPassDense(true) disables all call sites while keeping foldActive.
  af2sp80::setPassDense(true);
  assert(af2sp80::isFoldActive());
  assert(!af2sp80::isPassActive());
  assert(!af2sp80::triEligible(mainTri, 2, 1000, 1000, 4, 32, 128, false));
  assert(!af2sp80::msaEligible(mainMsa, 2, 1000, 1000, 8, 32, 256, false, 1.0f));
  af2sp80::foldReset();
  assert(!af2sp80::isFoldActive());

  auto assertDisabled = [&](af2sp80::FoldPolicy p) {
    assert(!af2sp80::foldBegin(p));
    assert(!af2sp80::isFoldActive());
    assert(!af2sp80::isPassActive());
    assert(!af2sp80::triEligible(mainTri, 2, 1000, 1000, 4, 32, 128, false));
    assert(!af2sp80::msaEligible(mainMsa, 2, 1000, 1000, 8, 32, 256, false, 1.0f));
  };

  // TOLERANCE > 0 must disable sparse fold completely (no early stop on sparse pass!)
  { auto p = validPolicy(); p.tolerance = 0.1; assertDisabled(p); }
  { auto p = validPolicy(); p.tolerance = 1e-6; assertDisabled(p); }
  // --f32 (!FAST) must disable sparse fold completely (never disrupt CUDA graph!)
  { auto p = validPolicy(); p.fast = false; assertDisabled(p); }
  // All remaining seerAf216Want parity gates
  { auto p = validPolicy(); p.pair16 = false; assertDisabled(p); }
  { auto p = validPolicy(); p.tight = true; assertDisabled(p); }
  { auto p = validPolicy(); p.warm = true; assertDisabled(p); }
  { auto p = validPolicy(); p.hasOracle = true; assertDisabled(p); }
  { auto p = validPolicy(); p.writeFrames = true; assertDisabled(p); }
  { auto p = validPolicy(); p.saveEmbeddings = true; assertDisabled(p); }
  { auto p = validPolicy(); p.dropout = true; assertDisabled(p); }
  { auto p = validPolicy(); p.passes = 1; assertDisabled(p); }
  { auto p = validPolicy(); p.pvHaccOff = true; assertDisabled(p); }
  { auto p = validPolicy(); p.pvHaccHold = true; assertDisabled(p); }
  { auto p = validPolicy(); p.sparseApprox2 = false; assertDisabled(p); }
  // Non-sm_80 devices and out-of-range lengths
  for (int cc : {75, 86, 89, 90, 100, 120}) {
    auto p = validPolicy(); p.cc = cc; assertDisabled(p);
  }
  { auto p = validPolicy(af2sp80::minN() - 1); assertDisabled(p); }
  { auto p = validPolicy(af2sp80::maxN() + 1); assertDisabled(p); }

  std::printf("[PASS] TOLERANCE > 0, --f32, DENSE_LAST, and full FoldPolicy gating\n");
}

static void testReadyPreExistingErrorGuard() {
  mock_cuda::resetDevDefaults();

  // Case 1: Fresh uncached device (dev 1) with pre-existing unrelated CUDA error.
  mock_cuda::gCurDev = 1;
  mock_cuda::gLastErr = cudaErrorIllegalAddress;
  mock_cuda::gGetLastErrCalls = 0;
  assert(!af2sp80::ready());
  // Must NOT swallow error and must NOT call cudaGetLastError().
  assert(cudaPeekAtLastError() == cudaErrorIllegalAddress);
  assert(mock_cuda::gGetLastErrCalls == 0);
  // Clear error; dev 1 must NOT have been permanently cached as 0!
  assert(cudaGetLastError() == cudaErrorIllegalAddress);
  assert(cudaPeekAtLastError() == cudaSuccess);
  assert(af2sp80::ready());
  assert(cudaPeekAtLastError() == cudaSuccess);

  // Case 2: Already-cached ready device (dev 1) sees a new pre-existing error -> returns false without swallowing.
  mock_cuda::gLastErr = cudaErrorIllegalAddress;
  mock_cuda::gGetLastErrCalls = 0;
  assert(!af2sp80::ready());
  assert(cudaPeekAtLastError() == cudaErrorIllegalAddress);
  assert(mock_cuda::gGetLastErrCalls == 0);
  assert(cudaGetLastError() == cudaErrorIllegalAddress);
  assert(af2sp80::ready());

  // Case 3: Unexpected CUDA error during cudaFuncGetAttributes on fresh dev 2 -> NOT swallowed, NOT cached as 0.
  mock_cuda::gCurDev = 2;
  mock_cuda::gDevs[2].funcAttrErr = cudaErrorLaunchFailure;
  mock_cuda::gLastErr = cudaSuccess;
  assert(!af2sp80::ready());
  assert(cudaPeekAtLastError() == cudaErrorLaunchFailure);
  assert(cudaGetLastError() == cudaErrorLaunchFailure);
  mock_cuda::gDevs[2].funcAttrErr = cudaSuccess;
  assert(af2sp80::ready());

  // Case 4: Expected probe error (cudaErrorNoKernelImageForDevice) on fresh dev 3 -> cleanly cleared & cached as 0.
  mock_cuda::gCurDev = 3;
  mock_cuda::gDevs[3].funcAttrErr = cudaErrorNoKernelImageForDevice;
  mock_cuda::gLastErr = cudaSuccess;
  assert(!af2sp80::ready());
  assert(cudaPeekAtLastError() == cudaSuccess);
  const int callsBefore = mock_cuda::gFuncAttrCalls;
  assert(!af2sp80::ready());
  assert(mock_cuda::gFuncAttrCalls == callsBefore);  // served from cache

  // Case 5: Non-sm_80 device (dev 4 = Hopper sm_90) -> returns false, clean error state, cached as 0.
  mock_cuda::gCurDev = 4;
  mock_cuda::gDevs[4].major = 9;
  mock_cuda::gDevs[4].minor = 0;
  mock_cuda::gLastErr = cudaSuccess;
  assert(!af2sp80::ready());
  assert(cudaPeekAtLastError() == cudaSuccess);

  std::printf("[PASS] ready() pre-existing CUDA error guard & caching semantics\n");
}
#endif

int main() {
#if LF_AF2_SP80
  testBoundedScratchAndAlignment();
  testReadyPreExistingErrorGuard();
  testFoldPolicyAndGating();
  testWholeVsChunkedBitExact();
  testOddRowNonFiniteFailClosed();
#if LF_AF2_SP80_ENV
  if (const char* expectMin = std::getenv("TEST_EXPECT_MIN_N")) {
    assert(af2sp80::minN() == std::atoi(expectMin));
  }
  if (const char* expectK = std::getenv("TEST_EXPECT_K")) {
    assert(af2sp80::triNkKeep(1000) * af2sp80::BK == std::atoi(expectK));
  }
  if (const char* expectForce = std::getenv("TEST_EXPECT_FORCE_CHUNK")) {
    assert(af2sp80::forceChunk() == (std::atoi(expectForce) != 0));
  }
  std::printf("[PASS] AF2_SP80_* env configuration checks\n");
#endif
  std::printf("ALL af2_sp80 tests PASSED\n");
#else
  assert(!af2sp80::enabled());
  assert(!af2sp80::ready());
  assert(!af2sp80::foldBegin(af2sp80::FoldPolicy{}));
  assert(!af2sp80::isFoldActive());
  assert(!af2sp80::isPassActive());
  assert(!af2sp80::triEligible("evoformer/evoformer_iteration/triangle_attention_starting_node", 2, 1000, 1000, 4, 32, 128, false));
  assert(!af2sp80::msaEligible("evoformer/evoformer_iteration/msa_row_attention_with_pair_bias", 2, 1000, 1000, 8, 32, 256, false, 1.0f));
  std::printf("[PASS] LF_AF2_SP80=0 stubs disabled cleanly\n");
#endif
  return 0;
}
