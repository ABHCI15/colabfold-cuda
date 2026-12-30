// --define=LF_EF2_OPM_DIRECT80=1. Full ESMFold2, after the scaled OPM contraction.
// A block owns 64 consecutive (i,j) pairs and all output channels, in 2 x 4 warps of 32 x 64.
#pragma once
#include "../../af3/src/kshard.h"
namespace opm_direct80 {
using B16 = __nv_bfloat16;
constexpr int BM = 64, BN = 256, BK = 32, STAGE = (BM + BN) * BK;
template <class T> struct alignas(16) Vec8 { T v[4]; };  // four pairs

__global__ void __launch_bounds__(256, 2)
project(const half* __restrict__ P, const half* __restrict__ W, const float* __restrict__ bias,
        const float* __restrict__ count, const B16* base, B16* pair, unsigned rows, unsigned T, float scale)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 900
  __shared__ __align__(16) half sm[2 * STAGE];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int m0 = (warp >> 2) * 32, n0 = (warp & 3) * 64;
  const unsigned first = blockIdx.x * BM, q = first + (tid >> 2);
  // Four lanes gather each row. Resolve the wrap at j=T once, then step by T*32 halves in c.
  // Even a zero-byte copy has a valid source address.
  const unsigned r = q < rows ? q : 0, i = r / T, j = r - i * T;
  const int e = (tid & 3) * 8;
  const half* p = P + (i * BK * T + j) * BK + e;
  const int dst = stageSw<32>(tid >> 2, e);
  auto sw = [](int row, int col) { return col ^ ((row & 7) * 8); };
  auto issue = [&](int c) {
    half* s = sm + (c & 1) * STAGE;
    cpAsync16(s + dst, p + c * T * BK, q < rows);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int k = warp + h * 8, col = lane * 8;
      cpAsync16(s + BM * BK + k * BN + sw(k, col), W + (c * BK + k) * BN + col, true);
    }
    cpCommit();
  };
  issue(0);
  float d[2][8][4] = {};
  const int row = lane & 15, col = (lane >> 4) * 8;
#pragma unroll 1
  for (int c = 0; c < 32; ++c) {
    cpWait<0>();
    __syncthreads();  // current stage ready, all warps done reading the other stage
    if (c < 31) issue(c + 1);
    const half* s = sm + (c & 1) * STAGE;
#pragma unroll
    for (int k = 0; k < BK; k += 16) {
      uint32_t a[2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m) ldsm4(a[m], s + stageSw<32>(m0 + m * 16 + row, k + col));
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        uint32_t b[4];
        ldsm4t(b, s + BM * BK + (k + row) * BN + sw(row, n0 + n * 16 + col));
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          mma16816(d[m][2 * n], a[m], b[0], b[1]);
          mma16816(d[m][2 * n + 1], a[m], b[2], b[3]);
        }
      }
    }
  }

  // Reuse both stages for warp-private tiles. Round exactly where ltGemm wrote half,
  // exchanging MMA fragments for contiguous 16-byte residual loads and stores.
  __syncthreads();
  half* tile = sm + warp * 32 * 64;
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
      for (int l = 0; l < 2; ++l) {
        const int y = m * 16 + l * 8 + (lane >> 2), x = n * 8 + (lane & 3) * 2;
        *reinterpret_cast<__half2*>(tile + y * 64 + sw(y, x)) = __floats2half2_rn(d[m][n][2 * l], d[m][n][2 * l + 1]);
      }
  __syncwarp();
  const int x = (lane & 7) * 8;
  const float2* b = reinterpret_cast<const float2*>(bias + n0 + x);
#pragma unroll 2
  for (int h = 0; h < 8; ++h) {
    const int y = h * 4 + (lane >> 3);
    const unsigned at = first + m0 + y;
    if (at < rows) {
      const float inv = 1.f / fmaxf(__ldg(count + at), 1.f);
      const unsigned off = at * BN + n0 + x;
      const auto v = *reinterpret_cast<const Vec8<__half2>*>(tile + y * 64 + sw(y, x));
      // base may be pair. Each vector has one owner and uses an ordinary load.
      auto z = *reinterpret_cast<const Vec8<__nv_bfloat162>*>(base + off);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float2 a = __half22float2(v.v[u]), p0 = __bfloat1622float2(z.v[u]), bv = __ldg(b + u);
        z.v[u] = __floats2bfloat162_rn(p0.x + (a.x * scale + bv.x) * inv, p0.y + (a.y * scale + bv.y) * inv);
      }
      *reinterpret_cast<Vec8<__nv_bfloat162>*>(pair + off) = z;
    }
  }
#endif
}
#else
;
#endif

inline bool eligible(int S, int T, int C, int Hh, int Bi) {
  if (S <= 0 || T < 128 || C != BN || Hh != BK || Bi <= 0 || Bi > T) return false;
  const size_t rows = (size_t)Bi * T;
  if (rows > UINT32_MAX / (BK * BK) || (rows + BM - 1) / BM > INT32_MAX) return false;
  // ccOf() caches one device per process. Key this check by the calling thread's actual device.
  static thread_local int verified = -1;
  int device;
  CK(cudaGetDevice(&device));
  if (verified == device) return true;
  int major, minor;
  CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  const int cc = major * 10 + minor;
  if (cc != 80 && cc != 86 && cc != 89 && cc != 100 && cc != 120) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, project) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (a.binaryVersion != cc || a.ptxVersion < cc || a.numRegs <= 4) return false;
  verified = device;
  return true;
}

inline bool aligned(const half* P, const half* W, const float* bias, const float* count, const B16* base, B16* pair) {
  // Pair rows are 512 bytes apart. The count offset for a chunk need only be float-aligned.
  return !(((uintptr_t)P | (uintptr_t)W | (uintptr_t)base | (uintptr_t)pair) & 15) &&
         !((uintptr_t)bias & 7) && !((uintptr_t)count & 3);
}

inline void run(const half* P, const half* W, const float* bias, const float* count,
                const B16* base, B16* pair, int bi, int T, float scale) {
  const unsigned rows = (unsigned)bi * T;
  project<<<(rows + BM - 1) / BM, 256, 0, STREAM>>>(P, W, bias, count, base, pair, rows, T, scale);
}
}  // namespace opm_direct80
