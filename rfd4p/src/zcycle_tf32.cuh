// Nonzero-cycle pair update. One CTA owns complete rows, including the output.
#pragma once
#include "../../af3/src/kshard.h"

namespace rfd4p::zcycle {

constexpr int P = 384, Rows = 64, K = 16;
constexpr int Bytes = (Rows * P + 2 * P * K) * sizeof(float);
static_assert(Bytes == 144 * 1024 && P * sizeof(half) % 16 == 0);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || \
    (__CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)) || \
    (__CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)))

__device__ __forceinline__ unsigned tf32(float x) {
  unsigned bits;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
  return bits;
}

// Permute 16-byte vectors within each row. Across eight rows, the vector
// starts for a fixed K occupy all eight groups of four banks.
__device__ __forceinline__ int aIndex(int row, int k) {
  return row * P + (k ^ ((row & 7) << 2));
}
__device__ __forceinline__ int bIndex(int out, int k) {
  return out * K + (k ^ ((out & 6) << 1));
}

__device__ __forceinline__ void stage(unsigned* b, const float* w) {
  const int col = (threadIdx.x & 3) * 4;
  #pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int out = (threadIdx.x >> 2) + i * 64;
    const unsigned dst = __cvta_generic_to_shared(b + bIndex(out, col));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(dst), "l"(w + out * P + col) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// Each pair of b16 units moves one intact 32-bit word, with no f16 conversion.
__device__ __forceinline__ uint4 load4(const unsigned* src) {
  const unsigned addr = __cvta_generic_to_shared(src);
  uint4 x;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(addr) : "memory");
  return x;
}

__device__ __forceinline__ void mma(float (&d)[4], uint4 a, unsigned lo, unsigned hi) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(lo), "r"(hi));
}

__global__ void __maxnreg__(176)
projectK(half* z, const half* __restrict__ init, const float* __restrict__ weight,
         const float* __restrict__ scale, const float* __restrict__ bias, size_t rows)
#if LF_OWN(0)
{
  extern __shared__ __align__(16) unsigned panel[];
  unsigned* weights = panel + Rows * P;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t base = (size_t)blockIdx.x * Rows;
  stage(weights, weight);

  // Match rmsNormInK<12, half, float>. The aligned rmsNormIn80K path uses
  // a 16-lane sum and a rounded reciprocal multiply. Both can affect TF32 rounding.
  // Pad dead rows in shared memory only.
  #pragma unroll 1
  for (int r = warp; r < Rows; r += 8) {
    float x[12], v = 0.f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
      x[i] = base + r < rows ? (float)z[(base + r) * P + i * 32 + lane] : 0.f;
      v += x[i] * x[i];
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    const float inv = rsqrtf(v / (float)P + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
      const int c = i * 32 + lane;
      float y = x[i] * inv;
      if (scale) y *= scale[c];
      panel[aIndex(r, c)] = tf32(y);
    }
  }

  const int m = (warp >> 2) * 32, n = (warp & 3) * 96;
  float acc[2][12][4] = {};
  #pragma unroll 1
  for (int t = 0; t < P / K; ++t) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    // First iteration retires ALL reads of z before any in-place store.
    // Later iterations also retire all readers of the stage about to be reused.
    __syncthreads();
    const unsigned* b = weights + (t & 1) * P * K;
    if (t + 1 < P / K) stage(weights + ((t + 1) & 1) * P * K, weight + (t + 1) * K);

    #pragma unroll
    for (int h = 0; h < K; h += 8) {
      // x4 address suppliers: A selects rows 0/8 then K halves 0/4,
      // B selects K halves 0/4 then columns 0/8 of a pair of N tiles.
      const int ar = m + (lane & 15), ak = t * K + h + (lane >> 4) * 4;
      const uint4 a0 = load4(panel + aIndex(ar, ak));
      const uint4 a1 = load4(panel + aIndex(ar + 16, ak));
      #pragma unroll
      for (int j = 0; j < 12; j += 2) {
        const int out = n + j * 8 + (lane & 7) + (lane >> 4) * 8;
        const uint4 w = load4(b + bIndex(out, h + ((lane >> 3) & 1) * 4));
        const unsigned b0 = tf32(__uint_as_float(w.x)), b1 = tf32(__uint_as_float(w.y));
        const unsigned b2 = tf32(__uint_as_float(w.z)), b3 = tf32(__uint_as_float(w.w));
        mma(acc[0][j], a0, b0, b1);
        mma(acc[1][j], a1, b0, b1);
        mma(acc[0][j + 1], a0, b2, b3);
        mma(acc[1][j + 1], a1, b2, b3);
      }
    }
  }

  #pragma unroll
  for (int j = 0; j < 12; ++j) {
    const int c = n + j * 8 + 2 * (lane & 3);
    const float2 add = bias ? *reinterpret_cast<const float2*>(bias + c) : make_float2(0.f, 0.f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const size_t row = base + m + i * 8 + (lane >> 2);
      if (row < rows) {
        const size_t idx = row * P + c;
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(init + idx));
        float x = acc[i >> 1][j][(i & 1) * 2], y = acc[i >> 1][j][(i & 1) * 2 + 1];
        if (bias) {
          x = __fadd_rn(x, add.x);
          y = __fadd_rn(y, add.y);
        }
        *reinterpret_cast<half2*>(z + idx) =
            __floats2half2_rn(__fadd_rn(a.x, x), __fadd_rn(a.y, y));
      }
    }
  }
}
#else
;
#endif

#else
// Same registration for generic PTX and smaller cards. The launch bound
// distinguishes an empty image even when its JIT binary version matches.
__global__ void __launch_bounds__(32)
projectK(half*, const half*, const float*, const float*, const float*, size_t) LF_PROBE
#endif

inline bool ready() {
  static thread_local int prepared = -1;
  int dev;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (dev == prepared) return true;
  cudaStreamCaptureStatus st;
  if (cudaStreamIsCapturing(STREAM, &st) != cudaSuccess || st != cudaStreamCaptureStatusNone)
    return false;

  int major, minor, limit;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int cc = major * 10 + minor;
  if ((cc != 80 && cc != 90 && cc != 100) || limit < 148 * 1024) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, projectK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (a.binaryVersion != cc || a.ptxVersion < cc || a.numRegs <= 4 || a.maxThreadsPerBlock < 256 ||
      a.sharedSizeBytes + 148 * 1024 > (size_t)limit) return false;
  if (cudaFuncSetAttribute(projectK, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  prepared = dev;
  return true;
}

}  // namespace rfd4p::zcycle
