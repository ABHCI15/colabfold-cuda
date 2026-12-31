// Two independent atom-block hooks. A zero mask leaves the extra translation unit empty.
#pragma once
#ifndef LF_TC5_ATOM
#define LF_TC5_ATOM 0
#endif

#if LF_TC5_ATOM
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "h90_api.h"

namespace tc5atom {

enum Path { Qkv, Ffn, FfnUp };
constexpr int tile = 128 * 128;  // half elements
constexpr int threads = 512;
constexpr int smem(Path path) { return (path == Qkv ? 6 : 7) * tile * 2 + 1024; }

// SW128. Consecutive slabs hold 64 halves (or 32 floats) per row.
template<int Width>
__host__ __device__ constexpr int sw(int row, int col) {
  return (col / Width * 128 + row) * Width + ((col % Width) ^ ((row & 7) * (Width / 8)));
}

struct QkvArgs {
  float* act;
  const half *prevY, *prevAtt;
  const float *prevGate, *prevAttGate, *mask, *qs, *qh, *ks, *kh;
  const half *xq, *xk;
  half *qg, *kv;
  int rows, period;
  bool pre, raw, chained;
};

struct FfnArgs {
  float* act;
  const half* y;
  const float *gate, *scale, *shift, *tg, *mask;
  half *out, *attOut, *act16Out;
  int rows, period;
  bool tr2, noRes, raw, roundOut;
};

LF_SM100_FALSE(bool prepare(Path path));
LF_SM100_ACTION(void launchQkv(QkvArgs p, CUtensorMap q, CUtensorMap g, CUtensorMap k, CUtensorMap v, cudaStream_t stream));
LF_SM100_ACTION(void launchFfn(FfnArgs p, CUtensorMap tr, CUtensorMap w1, CUtensorMap w2, bool up, cudaStream_t stream));

#if defined(LF_AF3_MAIN_TU)
// use* knows the shapes but not the weight pointers. Cache one map per physical
// layout, then bind each launch's Wh() address on a private copy of the map.
// All Wh() rows start on 16-byte boundaries. No device pack or weight lifetime
// dependency, including on a change of block inside a captured graph.
struct Layout {
  CUtensorMap map{};
  bool warm = false;
};
using Encode = CUresult (CUDAAPI *)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                                    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
                                    CUtensorMapFloatOOBfill);
using Replace = CUresult (CUDAAPI *)(CUtensorMap*, void*);
struct Cache {
  int device = -1;
  Encode encode = nullptr;
  Replace replace = nullptr;
  bool native[3]{};
  Layout square, wide[2], down;
};
inline LF_TLS Cache cache;

inline bool ready(Path path, bool /*tr2*/ = false) {
  if (ccOf() != 100) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (cache.device >= 0 && cache.device != dev) return false;
  if (cache.native[path]) return true;
  cudaStreamCaptureStatus status{};
  if (cudaStreamIsCapturing(STREAM, &status) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (status != cudaStreamCaptureStatusNone) return false;
  if (!bf16Kernels() || !fitsSmem(smem(path))) return false;
  if (!prepare(path)) return false;
  auto queryFn = [](const char* name, void** fn) -> bool {
    cudaDriverEntryPointQueryResult result{};
#if CUDART_VERSION >= 12050
    cudaError_t err = cudaGetDriverEntryPointByVersion(name, fn, 12000, cudaEnableDefault, &result);
#else
    cudaError_t err = cudaGetDriverEntryPoint(name, fn, cudaEnableDefault, &result);
#endif
    if (err != cudaSuccess) { (void)cudaGetLastError(); return false; }
    return result == cudaDriverEntryPointSuccess && *fn != nullptr;
  };
  if (!cache.encode) {
    void* fn = nullptr;
    if (!queryFn("cuTensorMapEncodeTiled", &fn)) return false;
    cache.encode = reinterpret_cast<Encode>(fn);
  }
  if (!cache.replace) {
    void* fn = nullptr;
    if (!queryFn("cuTensorMapReplaceAddress", &fn)) return false;
    cache.replace = reinterpret_cast<Replace>(fn);
  }
  static LF_TLS bool hooked = false;
  if (!hooked) {
    // Clear cached host CUtensorMap templates on weight reload while keeping the resolved
    // driver pointers and device kernel readiness so cold captures after FORGET_HOOKS stay
    // on tc5atom without eager-vs-capture divergence.
    FORGET_HOOKS.push_back([] {
      cache.square = {};
      cache.wide[0] = {};
      cache.wide[1] = {};
      cache.down = {};
    });
    hooked = true;
  }
  cache.device = dev;
  cache.native[path] = true;
  return true;
}

inline CUtensorMap weight(Layout& layout, const half* w, uint64_t cols, uint64_t rows) {
  if (!w || (reinterpret_cast<uintptr_t>(w) & 15u) != 0)
    lfFailJob("tc5atom: weight pointer is null or not 16-byte aligned");
  if (!layout.warm) {
    const cuuint64_t dims[3] = {cols, rows, 1};
    const cuuint64_t strides[2] = {2 * cols, 2 * cols * rows};
    const cuuint32_t box[3] = {64, 128, 1}, step[3] = {1, 1, 1};
    if (cache.encode(&layout.map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half*>(w),
                     dims, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      lfFailJob("tc5atom: cuTensorMapEncodeTiled failed");
    layout.warm = true;
    return layout.map;
  }
  CUtensorMap m = layout.map;
  if (cache.replace(&m, const_cast<half*>(w)) != CUDA_SUCCESS)
    lfFailJob("tc5atom: cuTensorMapReplaceAddress failed");
  return m;
}
inline CUtensorMap square(const half* w) { return weight(cache.square, w, 128, 128); }

inline bool shape(int C, size_t rows, size_t period) {
  return C == 128 && period > 0 && rows <= 0x7fffff80u && period <= rows &&
         (rows == period || rows == 5 * period);
}
#endif
}  // namespace tc5atom
#endif
