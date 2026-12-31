// ofold_nv4_lt.cuh - Default-OFF Blackwell (sm_120a) cuBLASLt NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3, ws=0)
// for OpenFold OPM and OPM output projection (C_z=512 BF16 beta=1). No runtime env lookups.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cstdint>
#include <map>
#include <tuple>
#include "ofold_ops.cuh"

namespace ofo {
namespace nv4lt {

#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120900

#ifndef OFOLD_NV4LT_PTX_OK
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
#define OFOLD_NV4LT_PTX_OK 1
#else
#define OFOLD_NV4LT_PTX_OK 0
#endif
#endif

__device__ __forceinline__ uint32_t absBitsF32(float x) {
  return __float_as_uint(x) & 0x7fffffffu;
}

__device__ __forceinline__ uint8_t cvtE2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_NV4LT_PTX_OK
  uint32_t out;
  asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }\n"
               : "=r"(out) : "f"(hi), "f"(lo));
  return (uint8_t)out;
#else
  (void)lo; (void)hi; __trap(); return 0u;
#endif
}

// Fast UE4M3 scale-up using native sm_120a cvt.e4m3x2 + cvt.f16x2.e4m3x2 (0x7f NaN/Inf sentinel, 0x00 zero/pad).
__device__ __forceinline__ uint8_t ue4m3ScaleFast(uint32_t maxAbsU, float& invOut) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_NV4LT_PTX_OK
  if (maxAbsU >= 0x7f800000u) { invOut = 0.f; return 0x7fu; }
  const float amax = __uint_as_float(maxAbsU);
  if (amax <= 0.f) { invOut = 0.f; return 0u; }
  const float t = fminf(amax * (1.f / 6.f), 448.f);
  uint32_t b;
  asm volatile("{ .reg .b16 r; cvt.rn.satfinite.e4m3x2.f32 r, 0.0, %1; cvt.u32.u16 %0, r; }\n" : "=r"(b) : "f"(t));
  b &= 0xffu;
  if (b == 0u) { invOut = 0.f; return 0u; }
  uint32_t hv;
  asm volatile("{ .reg .b16 q; cvt.u16.u32 q, %1; cvt.rn.f16x2.e4m3x2 %0, q; }\n" : "=r"(hv) : "r"(b));
  const float qf = __half22float2(*reinterpret_cast<const half2*>(&hv)).x;
  invOut = (qf > 0.f) ? __fdividef(1.f, qf) : 0.f;
  return (uint8_t)b;
#else
  (void)maxAbsU; invOut = 0.f; __trap(); return 0u;
#endif
}

__device__ __forceinline__ size_t sfOff128x4(int row, int kb, int nKb) {
  const int kTile = kb >> 2, rTile = row >> 7, rIn = row & 127, kIn = kb & 3;
  const int tilesPerRow = (nKb + 3) >> 2;
  return (size_t)(rTile * tilesPerRow + kTile) * 512u
       + (size_t)(rIn & 31) * 16u + (size_t)(rIn >> 5) * 4u + (size_t)kIn;
}

inline size_t sfSize(int rows, int kp) {
  const int kb = kp >> 4;
  return (((size_t)rows + 127u) / 128u * 128u) * (((size_t)kb + 3u) / 4u * 4u);
}

// Coalesced [M, K] half (K%16==0, 16B aligned) -> [M, K/2] E2M1 + 128x4 UE4M3 (no memset needed).
__global__ void __launch_bounds__(256)
quantRowHalfToNv4K(const half* __restrict__ X, uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                   int M, int K, int nKb)
#if LF_OFOLD_OWN(0)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_NV4LT_PTX_OK
  const int row = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int mPad = (M + 127) & ~127;
  const int kPad = (nKb + 3) & ~3;
  if (row >= M) {
    if (row < mPad) {
      for (int kb = lane; kb < kPad; kb += 32) Sc[sfOff128x4(row, kb, nKb)] = 0u;
    }
    return;
  }
  const int halfK = K >> 1;
  uint32_t* qDst = reinterpret_cast<uint32_t*>(Q + (size_t)row * (size_t)halfK);
  const half* xSrc = X + (size_t)row * (size_t)K;
  for (int base = 0; base < K; base += 256) {
    const int col = base + lane * 8;
    const int kb = col >> 4;
    const bool valid = (col < K);
    float2 f0{}, f1{}, f2{}, f3{};
    uint32_t m = 0u;
    if (valid) {
      const uint4 u = *reinterpret_cast<const uint4*>(xSrc + col);
      const half2* h2 = reinterpret_cast<const half2*>(&u);
      f0 = __half22float2(h2[0]);
      f1 = __half22float2(h2[1]);
      f2 = __half22float2(h2[2]);
      f3 = __half22float2(h2[3]);
      m = max(max(absBitsF32(f0.x), absBitsF32(f0.y)), max(absBitsF32(f1.x), absBitsF32(f1.y)));
      m = max(m, max(max(absBitsF32(f2.x), absBitsF32(f2.y)), max(absBitsF32(f3.x), absBitsF32(f3.y))));
    }
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
    if (valid) {
      float inv = 0.f;
      const uint8_t sc = ue4m3ScaleFast(m, inv);
      uint32_t qp = 0x77777777u;
      if (sc != 0x7fu) {
        const uint8_t b0 = cvtE2m1x2(f0.x * inv, f0.y * inv);
        const uint8_t b1 = cvtE2m1x2(f1.x * inv, f1.y * inv);
        const uint8_t b2 = cvtE2m1x2(f2.x * inv, f2.y * inv);
        const uint8_t b3 = cvtE2m1x2(f3.x * inv, f3.y * inv);
        qp = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
      }
      qDst[col >> 3] = qp;
      if ((lane & 1) == 0) Sc[sfOff128x4(row, kb, nKb)] = sc;
    }
  }
  for (int kb = nKb + lane; kb < kPad; kb += 32) {
    Sc[sfOff128x4(row, kb, nKb)] = 0u;
  }
#else
  (void)X; (void)Q; (void)Sc; (void)M; (void)K; (void)nKb; __trap();
#endif
}
#else
;
#endif

// Pack 16 floats across half-warp (lanes 0..15 or 16..31) into 8 bytes -> uint2 valid at lane 0 and lane 16.
__device__ __forceinline__ uint2 pack16E2m1HalfWarp(float v, uint8_t& scOut) {
  uint32_t m = absBitsF32(v);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  float inv = 0.f;
  scOut = ue4m3ScaleFast(m, inv);
  const float vHi = __shfl_down_sync(0xffffffffu, v, 1);
  uint32_t b = 0x77u;
  if (scOut != 0x7fu) b = (uint32_t)cvtE2m1x2(v * inv, vHi * inv);
  const uint32_t b1 = __shfl_down_sync(0xffffffffu, b, 2);
  const uint32_t b2 = __shfl_down_sync(0xffffffffu, b, 4);
  const uint32_t b3 = __shfl_down_sync(0xffffffffu, b, 6);
  const uint32_t w0 = (b & 0xffu) | ((b1 & 0xffu) << 8) | ((b2 & 0xffu) << 16) | ((b3 & 0xffu) << 24);
  const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 8);
  return make_uint2(w0, w1);
}

// Coalesced SMEM-tiled transpose + quantize [S, N] half -> [N, Sp/2] E2M1 + 128x4 UE4M3 (Sp%64==0).
// Launch grid.y = Sp / 32 so tail rows [S, Sp) are zero-initialized in both Q and Sc.
__global__ void __launch_bounds__(256)
quantSbyNToNv4128x4K(const half* __restrict__ X, uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                     int S, int N, int Sp, int ldn, int colOffset)
#if LF_OFOLD_OWN(0)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_NV4LT_PTX_OK
  __shared__ float sm[32][33];
  const int s0 = (int)blockIdx.y * 32;
  const int n0 = (int)blockIdx.x * 32;
  const int tid = (int)threadIdx.x;
  const int r = tid >> 3, c4 = (tid & 7) * 4;
  if (n0 + c4 < N) {
    const int sr = s0 + r;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (sr < S) {
      const half* p = X + (size_t)sr * (size_t)ldn + (size_t)(colOffset + n0 + c4);
      if (n0 + c4 + 4 <= N && (((uintptr_t)p & 7u) == 0u)) {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v = make_float4(a.x, a.y, b.x, b.y);
      } else {
        if (n0 + c4 + 0 < N) v.x = __half2float(p[0]);
        if (n0 + c4 + 1 < N) v.y = __half2float(p[1]);
        if (n0 + c4 + 2 < N) v.z = __half2float(p[2]);
        if (n0 + c4 + 3 < N) v.w = __half2float(p[3]);
      }
    }
    sm[r][c4] = v.x; sm[r][c4 + 1] = v.y; sm[r][c4 + 2] = v.z; sm[r][c4 + 3] = v.w;
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31;
  const int nKb = Sp >> 4;
  const int kbBase = (int)blockIdx.y * 2;
  const int hSp = Sp >> 1;
  for (int cc = warp; cc < 32; cc += 8) {
    const int nc = n0 + cc;
    if (nc >= N) continue;
    const float v = sm[lane][cc];
    uint8_t sc = 0u;
    const uint2 pk = pack16E2m1HalfWarp(v, sc);
    if ((lane & 15) == 0) {
      const int kb = kbBase + (lane >> 4);
      *reinterpret_cast<uint2*>(Q + (size_t)nc * (size_t)hSp + (size_t)(kb << 3)) = pk;
      Sc[sfOff128x4(nc, kb, nKb)] = sc;
    }
  }
#else
  (void)X; (void)Q; (void)Sc; (void)S; (void)N; (void)Sp; (void)ldn; (void)colOffset; __trap();
#endif
}
#else
;
#endif

// OPM BF16 output rearrange + preScale -> [nPairs, 512] E2M1 + 128x4 UE4M3 (K=32, K*K=1024, nKb=64).
// preScale=16.f (paired with alpha=1.f/16.f in cuBLASLt) keeps count-divided outputs in UE4M3 normal range.
__global__ void __launch_bounds__(128)
opmRearrangeBf16ToNv4K(uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                       const uint4* __restrict__ O, int nPairs, int T,
                       const float* __restrict__ count, float eps, float preScale)
#if LF_OFOLD_OWN(0)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_NV4LT_PTX_OK
  const int pair = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (pair >= nPairs) {
    if (tid < 64) Sc[sfOff128x4(pair, tid, 64)] = 0u;
    return;
  }
  const int i = pair / T, j = pair - i * T;
  const int h = tid >> 2;
  const int sub = tid & 3;
  const float invD = preScale / (count[pair] + eps);
  const size_t baseO = ((size_t)(i * 32 + h) * (size_t)T + (size_t)j) * 4u + (size_t)sub;
  const uint4 u = O[baseO];
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
  float v[8];
  uint32_t m = 0u;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 f = __bfloat1622float2(bp[q]);
    v[2 * q] = f.x * invD;
    v[2 * q + 1] = f.y * invD;
    m = max(m, max(absBitsF32(v[2 * q]), absBitsF32(v[2 * q + 1])));
  }
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
  float inv = 0.f;
  const uint8_t sc = ue4m3ScaleFast(m, inv);
  uint32_t qp = 0x77777777u;
  if (sc != 0x7fu) {
    const uint8_t b0 = cvtE2m1x2(v[0] * inv, v[1] * inv);
    const uint8_t b1 = cvtE2m1x2(v[2] * inv, v[3] * inv);
    const uint8_t b2 = cvtE2m1x2(v[4] * inv, v[5] * inv);
    const uint8_t b3 = cvtE2m1x2(v[6] * inv, v[7] * inv);
    qp = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
  }
  reinterpret_cast<uint32_t*>(Q + (size_t)pair * 512u)[tid] = qp;
  if ((sub & 1) == 0) Sc[sfOff128x4(pair, h * 2 + (sub >> 1), 64)] = sc;
#else
  (void)Q; (void)Sc; (void)O; (void)nPairs; (void)T; (void)count; (void)eps; (void)preScale; __trap();
#endif
}
#else
;
#endif

template <typename T>
struct TmpGuard {
  T* p;
  TmpFree<T> cleanup;
  explicit TmpGuard(size_t n, bool allowFail = false)
      : p(n ? tmp<T>(n, allowFail) : nullptr), cleanup(p) {}
  T* get() const { return p; }
  explicit operator bool() const { return p != nullptr; }
  void reset() { if (p) { fr(p); p = nullptr; } }
};

struct State {
  cublasLtHandle_t lt = nullptr;
  int boundDev = -1;
  int devOk = 0;
  bool hookReg = false;
  uint8_t* dummySc = nullptr;
  struct Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool ok = false;
    void destroy() {
      if (la) { cublasLtMatrixLayoutDestroy(la); la = nullptr; }
      if (lb) { cublasLtMatrixLayoutDestroy(lb); lb = nullptr; }
      if (lc) { cublasLtMatrixLayoutDestroy(lc); lc = nullptr; }
      if (op) { cublasLtMatmulDescDestroy(op); op = nullptr; }
      ok = false;
    }
  };
  struct WPack {
    uint8_t* q = nullptr;
    uint8_t* sc = nullptr;
    int kp = 0;
    size_t sBytes = 0;
    bool ok = false;
  };
  std::map<std::tuple<int, int, int, int, int>, Plan> plans;
  std::map<std::tuple<const half*, int, int>, WPack> wCache;
  // Cleared by FORGET_HOOKS while CUDA is live; intentionally no ~State() calling cublasLtDestroy.
  void clear() {
    for (auto& kv : plans) kv.second.destroy();
    plans.clear();
    for (auto& kv : wCache) {
      if (kv.second.q) CK(lfFree(kv.second.q));
      if (kv.second.sc) CK(lfFree(kv.second.sc));
    }
    wCache.clear();
    if (dummySc) { CK(lfFree(dummySc)); dummySc = nullptr; }
    if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    boundDev = -1;
    devOk = 0;
  }
  bool ready() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != boundDev) {
      if (capturingNow()) return false;
      clear();
      boundDev = dev;
    }
    if (devOk != 0) return devOk > 0;
    if (capturingNow()) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { devOk = -1; return false; }
    if (prop.major != 12 || prop.minor != 0 || !OFOLD_NV4LT_PTX_OK) { devOk = -1; return false; }
    // Plain sm_120 and compatible PTX images can have the same device
    // capability but only trap stubs. Probe the loaded kernels before use.
    auto usable = [](auto kernel, int threads, size_t shared) {
      cudaFuncAttributes a{};
      if (cudaFuncGetAttributes(&a, kernel) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      return a.binaryVersion >= 120 && a.ptxVersion >= 120 && a.numRegs > 4 &&
             a.maxThreadsPerBlock >= threads && a.sharedSizeBytes >= shared;
    };
    if (!usable(quantSbyNToNv4128x4K, 256, 32u * 33u * sizeof(float)) ||
        !usable(quantRowHalfToNv4K, 256, 0) || !usable(opmRearrangeBf16ToNv4K, 128, 0)) {
      devOk = -1;
      return false;
    }
    if (keptMalloc(&dummySc, 16) != cudaSuccess) { (void)cudaGetLastError(); dummySc = nullptr; devOk = -1; return false; }
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) { CK(lfFree(dummySc)); dummySc = nullptr; lt = nullptr; devOk = -1; return false; }
    if (!hookReg) {
      FORGET_HOOKS.push_back([this] { this->clear(); });
      hookReg = true;
    }
    devOk = 1;
    return true;
  }
  Plan* ensurePlan(int m, int n, int kp, int batch, cudaDataType dt) {
    if (!ready() || !dummySc || (kp & 63) != 0 || (m & 15) != 0 || n <= 0) return nullptr;
    auto key = std::make_tuple(m, n, kp, batch, (int)dt);
    auto it = plans.find(key);
    if (it != plans.end()) return it->second.ok ? &it->second : nullptr;
    if (capturingNow()) return nullptr;
    Plan pl{};
    const cublasOperation_t tT = CUBLAS_OP_T, tN = CUBLAS_OP_N;
    const int sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    const void* dummy = dummySc;  // cuBLASLt rejects nullptr scale pointers during heuristic query.
    if (cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &tT, sizeof(tT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy, sizeof(dummy)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy, sizeof(dummy)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_4F_E2M1, kp, m, kp) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_4F_E2M1, kp, n, kp) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.lc, dt, m, n, m) == CUBLAS_STATUS_SUCCESS) {
      bool bOk = true;
      if (batch > 1) {
        const int64_t oA = (int64_t)kp * m, oB = (int64_t)kp * n, oC = (int64_t)m * n;
        bOk = cublasLtMatrixLayoutSetAttribute(pl.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, 4) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, 4) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, 4) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &oA, 8) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &oB, 8) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &oC, 8) == CUBLAS_STATUS_SUCCESS;
      }
      if (bOk) {
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
          const size_t ws = 0;  // ws=0 is CUDA Graph safe and excludes split-K for beta=1.0 in-place safety.
          cublasLtMatmulHeuristicResult_t res[6]; int got = 0;
          if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 6, res, &got) == CUBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < got; ++i) {
              if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= ws) {
                pl.algo = res[i].algo;
                pl.ok = true;
                break;
              }
            }
          }
          cublasLtMatmulPreferenceDestroy(pref);
        }
      }
    }
    if (!pl.ok) pl.destroy();
    it = plans.emplace(key, pl).first;
    return it->second.ok ? &it->second : nullptr;
  }
  const WPack* getWeight(const half* wH, int N, int K) {
    auto key = std::make_tuple(wH, N, K);
    auto it = wCache.find(key);
    if (it != wCache.end()) return it->second.ok ? &it->second : nullptr;
    if (capturingNow() || !wH || !ready() || (K & 63) != 0 || (((uintptr_t)wH & 15u) != 0)) return nullptr;
    WPack wp{};
    wp.kp = K;
    wp.sBytes = sfSize(N, K);
    if (keptMalloc(&wp.q, (size_t)N * (size_t)(K >> 1)) != cudaSuccess ||
        keptMalloc(&wp.sc, wp.sBytes) != cudaSuccess) {
      (void)cudaGetLastError();
      if (wp.q) CK(lfFree(wp.q));
      if (wp.sc) CK(lfFree(wp.sc));
      return nullptr;
    }
    quantRowHalfToNv4K<<<((N + 127) & ~127) / 8, 256, 0, STREAM>>>(wH, wp.q, wp.sc, N, K, K >> 4);
    const cudaError_t packed = cudaGetLastError();
    if (packed != cudaSuccess) {
      CK(lfFree(wp.sc));
      CK(lfFree(wp.q));
      CK(packed);
      return nullptr;
    }
    wp.ok = true;
    it = wCache.emplace(key, wp).first;
    return &it->second;
  }
};
inline State& st() { static LF_TLS State s; return s; }

inline cublasStatus_t runGemmStatus(int m, int n, int kp, int batch, const uint8_t* A, const uint8_t* sA,
                                    const uint8_t* B, const uint8_t* sB, void* C, cudaDataType dt,
                                    float beta = 0.f, float alpha = 1.f) {
  auto& s = st();
  auto* pl = s.ensurePlan(m, n, kp, batch, dt);
  if (!pl) return CUBLAS_STATUS_NOT_SUPPORTED;
  const cublasStatus_t stA = cublasLtMatmulDescSetAttribute(pl->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
  if (stA != CUBLAS_STATUS_SUCCESS) return stA;
  const cublasStatus_t stB = cublasLtMatmulDescSetAttribute(pl->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
  if (stB != CUBLAS_STATUS_SUCCESS) return stB;
  return cublasLtMatmul(s.lt, pl->op, &alpha, A, pl->la, B, pl->lb, &beta, C, pl->lc, C, pl->lc,
                        &pl->algo, nullptr, 0, STREAM);
}

inline cublasStatus_t gemmPreQuantXStatus(const uint8_t* xQ, const uint8_t* xSc, const half* wH, void* Y,
                                          size_t n, int in, int out, cudaDataType dtOut,
                                          float beta = 0.f, float alpha = 1.f) {
  if (!xQ || !xSc || !wH || !Y || n < 128 || (in & 63) != 0 || (out & 15) != 0)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  const auto* wp = st().getWeight(wH, out, in);
  if (!wp) return CUBLAS_STATUS_NOT_SUPPORTED;
  return runGemmStatus(out, (int)n, in, 1, wp->q, wp->sc, xQ, xSc, Y, dtOut, beta, alpha);
}

inline cublasStatus_t opmGemmTNStatus(const half* lH, void* O, int mRows, int nCols, int S, int ldn, int i0K,
                                      const uint8_t* rQ, const uint8_t* rSc, int Sp,
                                      cudaDataType dtOut = CUDA_R_16BF) {
  if (!st().ready() || mRows <= 0 || (nCols & 15) != 0 || (Sp & 63) != 0 || !rQ || !rSc)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (!st().ensurePlan(nCols, mRows, Sp, 1, dtOut)) return CUBLAS_STATUS_NOT_SUPPORTED;
  const size_t slBytes = sfSize(mRows, Sp);
  TmpGuard<uint8_t> lQ((size_t)mRows * (size_t)(Sp >> 1), /*allowFail=*/false);
  TmpGuard<uint8_t> lSc(slBytes, /*allowFail=*/false);
  if (!lQ || !lSc) lfFailJob("ofold: nv4lt opm lQ/lSc alloc failed");
  CK(cudaMemsetAsync(lSc.get(), 0, slBytes, STREAM));
  quantSbyNToNv4128x4K<<<dim3((mRows + 31) / 32, (Sp + 31) / 32), 256, 0, STREAM>>>(
      lH, lQ.get(), lSc.get(), S, mRows, Sp, ldn, i0K);
  return runGemmStatus(nCols, mRows, Sp, 1, rQ, rSc, lQ.get(), lSc.get(), O, dtOut, 0.f, 1.f);
}

#endif  // CUBLAS_VERSION >= 120900

}  // namespace nv4lt
}  // namespace ofo
