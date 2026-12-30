// --define=LF_EF2_RECYCLE80=1. The 256-channel recycle after the first pass on Ampere and Ada.
#pragma once
#include "../../af3/src/kshard.h"
// Additional devices with LF_EF2_RECYCLE80=1: 1 = sm_87, 2 = sm_100a, 4 = sm_120a, 8 = sm_121a.
#ifndef LF_EF2_RECYCLE80_EXT
#define LF_EF2_RECYCLE80_EXT 0
#endif
// Match one expanded token. Only a listed spelling puts a comma in the lookup result.
#define LF_EF2_R80_0_OK , 1
#define LF_EF2_R80_1_OK , 1
#define LF_EF2_R80_2_OK , 1
#define LF_EF2_R80_3_OK , 1
#define LF_EF2_R80_4_OK , 1
#define LF_EF2_R80_5_OK , 1
#define LF_EF2_R80_6_OK , 1
#define LF_EF2_R80_7_OK , 1
#define LF_EF2_R80_8_OK , 1
#define LF_EF2_R80_9_OK , 1
#define LF_EF2_R80_10_OK , 1
#define LF_EF2_R80_11_OK , 1
#define LF_EF2_R80_12_OK , 1
#define LF_EF2_R80_13_OK , 1
#define LF_EF2_R80_14_OK , 1
#define LF_EF2_R80_15_OK , 1
#define LF_EF2_R80_SECOND(a, b, ...) b
#define LF_EF2_R80_CHECK(...) LF_EF2_R80_SECOND(__VA_ARGS__, 0, 0)
#define LF_EF2_R80_VALID_(n) LF_EF2_R80_CHECK(LF_EF2_R80_##n##_OK)
#define LF_EF2_R80_VALID(n) LF_EF2_R80_VALID_(n)
#if !LF_EF2_R80_VALID(LF_EF2_RECYCLE80_EXT)
#error "LF_EF2_RECYCLE80_EXT must be a single decimal value from 0 to 15"
#endif
#undef LF_EF2_R80_VALID
#undef LF_EF2_R80_VALID_
#undef LF_EF2_R80_CHECK
#undef LF_EF2_R80_SECOND
#undef LF_EF2_R80_0_OK
#undef LF_EF2_R80_1_OK
#undef LF_EF2_R80_2_OK
#undef LF_EF2_R80_3_OK
#undef LF_EF2_R80_4_OK
#undef LF_EF2_R80_5_OK
#undef LF_EF2_R80_6_OK
#undef LF_EF2_R80_7_OK
#undef LF_EF2_R80_8_OK
#undef LF_EF2_R80_9_OK
#undef LF_EF2_R80_10_OK
#undef LF_EF2_R80_11_OK
#undef LF_EF2_R80_12_OK
#undef LF_EF2_R80_13_OK
#undef LF_EF2_R80_14_OK
#undef LF_EF2_R80_15_OK

namespace recycle80 {
using B16 = __nv_bfloat16;
constexpr int BM = 64;

// Eight warps first share the 64 normalized rows, then each owns 32 output columns over all 64 rows.
// Two private 16 x 32 weight stages per warp keep the block at 48 KiB without a packed weight copy.
template <class TI>
__global__ void __launch_bounds__(256, 2)
recycle80K(const B16* __restrict__ lm, const TI* __restrict__ zi, const float* __restrict__ scale,
           const float* __restrict__ offset, const half* __restrict__ W, const float* __restrict__ decay,
           B16* __restrict__ z, size_t rows)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900) || \
    (__CUDA_ARCH__ == 1000 && ((LF_EF2_RECYCLE80_EXT) & 2)) || \
    (__CUDA_ARCH__ == 1200 && ((LF_EF2_RECYCLE80_EXT) & 4)) || \
    (__CUDA_ARCH__ == 1210 && ((LF_EF2_RECYCLE80_EXT) & 8)))
  __shared__ __align__(16) half x[BM][256];
  __shared__ __align__(16) half weights[8][2][16 * 32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n0 = warp * 32;
  const size_t row0 = (size_t)blockIdx.x * BM;
  // W[k,c] as in gemmHPre. Four lanes copy 32 adjacent halves, eight rows at a time.
  auto issue = [&](int step) {
    const int c = (lane & 3) * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int k = (lane >> 2) + 8 * h;
      cpAsync16(weights[warp][step & 1] + stageSw<32>(k, c), W + (step * 16 + k) * 256 + n0 + c, true);
    }
    cpCommit();
  };
  issue(0);

  // Same eight terms per lane and both XOR trees as recycleNormBf16K. Swizzle 16-byte groups
  // so ldmatrix can read eight rows of the same K group without a bank conflict.
  auto sw = [](int r, int c) { return c ^ ((r & 7) * 8); };
  float sc[8], of[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sc[i] = __ldg(scale + i * 32 + lane);
    of[i] = __ldg(offset + i * 32 + lane);
  }
#pragma unroll 2
  for (int j = 0; j < BM / 8; ++j) {
    const int r = j * 8 + warp;
    const size_t row = row0 + r;
    if (row >= rows) {
#pragma unroll
      for (int i = 0; i < 8; ++i) x[r][sw(r, i * 32 + lane)] = __float2half(0.f);
      continue;
    }
    float xv[8], s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const size_t at = row * 256 + i * 32 + lane;
      xv[i] = __bfloat162float(__ldg(lm + at)) + (float)__ldg(zi + at);
      s += xv[i];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mean = s / 256.f;
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float d = xv[i] - mean;
      v += d * d;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    const float inv = rsqrtf(v / 256.f + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      x[r][sw(r, i * 32 + lane)] = __float2half_rn((xv[i] - mean) * inv * sc[i] + of[i]);
  }
  __syncthreads();

  float acc[4][4][4] = {};
#pragma unroll 2
  for (int step = 0; step < 16; ++step) {
    cpWait<0>();
    __syncwarp();  // all lanes have filled this stage and finished reading the other one
    if (step + 1 < 16) issue(step + 1);
    const int k = sw(lane & 15, step * 16 + (lane >> 4) * 8);
    uint32_t a[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m) ldsm4(a[m], &x[m * 16 + (lane & 15)][k]);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      uint32_t b[4];
      ldsm4t(b, weights[warp][step & 1] + stageSw<32>(lane & 15, n * 16 + (lane >> 4) * 8));
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        mma16816(acc[m][2 * n], a[m], b[0], b[1]);
        mma16816(acc[m][2 * n + 1], a[m], b[2], b[3]);
      }
    }
  }

  // A lane owns adjacent pairs in rows g and g+8 of each m16n8 tile. Round only after decay.
  const int c = n0 + (lane & 3) * 2;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t row = row0 + m * 16 + h * 8 + (lane >> 2);
      if (row >= rows) continue;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        auto* dst = reinterpret_cast<__nv_bfloat162*>(z + row * 256 + c + n * 8);
        const float2 old = __bfloat1622float2(*dst);
        const float2 d = __ldg(reinterpret_cast<const float2*>(decay + c + n * 8));
        *dst = __floats2bfloat162_rn(d.x * old.x + acc[m][n][2 * h], d.y * old.y + acc[m][n][2 * h + 1]);
      }
    }
  }
#endif
}
#else
;
#endif

#if LF_EF2_RECYCLE80_EXT
template <class TI>
inline bool nativeImage() {
  // ccOf() caches the first device and probes a kernel. Check this device outside capture instead.
  static std::atomic<int> state[64]{};  // per specialization: 0 unknown, 1 usable, -1 fall back
  int dev;
  if (cudaPeekAtLastError() != cudaSuccess || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  const int known = state[dev].load(std::memory_order_relaxed);
  if (known) return known > 0;
  cudaStreamCaptureStatus cap;
  if (cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;

  int major, minor;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
  const int cc = major * 10 + minor;
  constexpr int ext = (LF_EF2_RECYCLE80_EXT);
  bool ok = cc == 80 || cc == 86 || cc == 89 || (cc == 87 && (ext & 1)) ||
            (cc == 100 && (ext & 2)) || (cc == 120 && (ext & 4)) || (cc == 121 && (ext & 8));
  if (ok) {
    cudaFuncAttributes a{};
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    const cudaError_t err = cudaFuncGetAttributes(&a, recycle80K<TI>);
    if (err != cudaSuccess) {
      if (err != cudaErrorInvalidDeviceFunction && err != cudaErrorNoKernelImageForDevice) return false;
      if (cudaPeekAtLastError() != err) return false;
      (void)cudaGetLastError();
      ok = false;
    } else {
      ok = a.binaryVersion == cc && a.ptxVersion >= cc && a.numRegs > 4 &&
           a.maxThreadsPerBlock >= 256 && a.sharedSizeBytes <= 48 * 1024;
    }
  }
  state[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}
#endif

template <class TI>
inline bool run(const B16* lm, const TI* zi, B16* z, size_t rows) {
#if LF_EF2_RECYCLE80_EXT
  const bool native = nativeImage<TI>();
#else
  // Match the loaded specialization as well as the device. A T4's PTX carries an empty body.
  static LF_TLS const bool native = [] {
    const int cc = ccOf();
    if (cc != 80 && cc != 86 && cc != 89) return false;
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, recycle80K<TI>) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    return a.binaryVersion == cc && a.ptxVersion >= cc && a.numRegs > 4;
  }();
#endif
  if (!native || !rows || rows > (size_t)0x7fffffff * BM) return false;
  const uintptr_t l = (uintptr_t)lm, p = (uintptr_t)z;
  if ((l > p ? l - p : p - l) < rows * 256 * sizeof(B16)) return false;
  const half* w = Fh("recycle/projection");
  const float *sc = F("recycle/norm/scale"), *of = F("recycle/norm/offset"), *a = F("recycle/decay");
  if ((l | p | (uintptr_t)zi | (uintptr_t)w | (uintptr_t)sc | (uintptr_t)of | (uintptr_t)a) & 15) return false;
  recycle80K<TI><<<(unsigned)((rows + BM - 1) / BM), 256, 0, STREAM>>>(lm, zi, sc, of, w, a, z, rows);
  return true;
}
}  // namespace recycle80
