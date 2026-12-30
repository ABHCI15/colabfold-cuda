// Included inside msa16. W[128][256] and vg[rows][256] both store value then gate.
#pragma once
#include "../../af3/src/kshard.h"
namespace pwa_vg {

__device__ __forceinline__ int sw(int r, int c) { return c ^ ((r & 7) << 3); }

// layerNormVK<128, B16, half> with the same four channels per lane and half rounding before the product.
__device__ __forceinline__ uint2 norm(uint2 raw, float4 sc, float4 of) {
  const B16* p = reinterpret_cast<const B16*>(&raw);
  const float2 a = ld2f(p), b = ld2f(p + 2);
  float v[4] = {a.x, a.y, b.x, b.y}, sum = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) sum += v[i];
#pragma unroll
  for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
  const float mean = sum / 128;
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) { v[i] -= mean; var += v[i] * v[i]; }
#pragma unroll
  for (int i = 16; i; i >>= 1) var += __shfl_xor_sync(~0u, var, i);
  const float inv = rsqrtf(var / 128 + 1e-5f);
  return make_uint2(emuU32(__floats2half2_rn(v[0] * inv * sc.x + of.x, v[1] * inv * sc.y + of.y)),
                    emuU32(__floats2half2_rn(v[2] * inv * sc.z + of.z, v[3] * inv * sc.w + of.w)));
}

__global__ void __launch_bounds__(256, 2)
project(const B16* __restrict__ m, const float* __restrict__ scale, const float* __restrict__ offset,
        const half* __restrict__ W, uint4* __restrict__ vg, unsigned rows, unsigned tiles)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) half sX[64 * 128], sW[3 * 16 * 256];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row0 = (warp >> 2) * 32, col0 = (warp & 3) * 64;
  auto issueW = [&](int k) {
#pragma unroll
    for (int r = warp; r < 16; r += 8) {
      const int c = lane * 8;
      cpAsync16(sW + (k % 3 * 16 + r) * 256 + sw(r, c), W + (k * 16 + r) * 256 + c, true);
    }
    cpCommit();
  };
  issueW(0);
  issueW(1);
  const float4 sc = __ldg(reinterpret_cast<const float4*>(scale) + lane);
  const float4 of = __ldg(reinterpret_cast<const float4*>(offset) + lane);
#pragma unroll 1
  for (unsigned tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    half* h = sX + warp * 1024;
#pragma unroll 2
    for (int i = 0; i < 8; ++i) {
      const unsigned row = tile * 64 + warp * 8 + i;
      const uint2 raw = row < rows ? __ldg(reinterpret_cast<const uint2*>(m) + (size_t)row * 32 + lane) : make_uint2(0, 0);
      *reinterpret_cast<uint2*>(h + i * 128 + sw(i, lane * 4)) = norm(raw, sc, of);
    }

    float d[2][8][4] = {};
    const int r = lane & 15, c = (lane >> 4) * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      // Keep one prefetch group in flight across the 3-stage ring; drain on the last panel.
      if (k < 7) cpWait<1>(); else cpWait<0>();
      __syncthreads();
      if (k < 6) issueW(k + 2);
      uint32_t av[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) ldsm4(av[i], sX + (row0 + i * 16 + r) * 128 + sw(r, k * 16 + c));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t bv[4];
        ldsm4t(bv, sW + (k % 3 * 16 + r) * 256 + sw(r, col0 + j * 16 + c));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          mma16816(d[i][2 * j], av[i], bv[0], bv[1]);
          mma16816(d[i][2 * j + 1], av[i], bv[2], bv[3]);
        }
      }
    }
    __syncthreads();  // All warps are done reading sX and the last weight stage.
    if (tile + gridDim.x < tiles) { issueW(0); issueW(1); }

    // Two 16 x 64 panels in turn, each in the warp's own eight input rows.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int y = lane >> 2, x = sw(y, j * 8 + (lane & 3) * 2);
        const float* q = d[i][j];
        *reinterpret_cast<half2*>(h + y * 64 + x) = __floats2half2_rn(q[0], q[1]);
        *reinterpret_cast<half2*>(h + (y + 8) * 64 + x) = __floats2half2_rn(q[2], q[3]);
      }
      __syncwarp();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int y = j * 4 + (lane >> 3), x = lane & 7;
        const unsigned row = tile * 64 + row0 + i * 16 + y;
        if (row < rows) vg[(size_t)row * 32 + col0 / 8 + x] = *reinterpret_cast<const uint4*>(h + y * 64 + sw(y, x * 8));
      }
      __syncwarp();  // The next panel or the next tile's norm writes only this warp's slice.
    }
  }
#endif
}
#else
;
#endif

// A zero grid cap selects the original projection for every chunk. All row strides preserve alignment.
inline unsigned gridCap(bool hopper, int S, int T, int Cm, int Wd, size_t maxRows, const B16* m,
                        const float* scale, const float* offset, const half* W, half* vg) {
  if (hopper || S <= 0 || T <= 0 || Cm != 128 || Wd != 128 || !maxRows || maxRows > UINT_MAX) return 0;
  if (!m || !scale || !offset || !W || !vg ||
      (((uintptr_t)m | (uintptr_t)scale | (uintptr_t)offset | (uintptr_t)W | (uintptr_t)vg) & 15)) return 0;
  if (cudaPeekAtLastError() != cudaSuccess) return 0;
  int dev;
  cudaStreamCaptureStatus cap;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (cap == cudaStreamCaptureStatusInvalidated) return 0;
  static std::mutex mu;
  static std::map<int, unsigned> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(dev);
  if (it != cache.end()) return it->second;
  if (cap != cudaStreamCaptureStatusNone) return 0;
  int major = 0, sms = 0;
  cudaFuncAttributes f{};
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
      cudaFuncGetAttributes(&f, (const void*)project) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  const bool ok = major >= 8 && sms > 0 && f.binaryVersion >= 80 && f.ptxVersion >= 80 &&
                  f.maxThreadsPerBlock >= 256 && f.sharedSizeBytes >= 40960 && f.sharedSizeBytes <= 48 * 1024;
  return cache.emplace(dev, ok ? 2u * sms : 0u).first->second;
}

inline void run(const B16* m, const float* scale, const float* offset, const half* W, half* vg,
                unsigned rows, unsigned cap) {
  const unsigned tiles = 1 + (rows - 1) / 64;
  project<<<std::min(tiles, cap), 256, 0, STREAM>>>(m, scale, offset, W, reinterpret_cast<uint4*>(vg), rows, tiles);
  CK(cudaPeekAtLastError());
}

}  // namespace pwa_vg
