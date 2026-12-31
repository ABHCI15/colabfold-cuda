// Optional sm_100a diffusion token transition. Only the two-way FP16 UP and SwiGLU.
#pragma once
#ifndef LF_TC5_DIFF_UP
#define LF_TC5_DIFF_UP 0
#endif

#if LF_TC5_DIFF_UP
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include <map>
#include "h90_api.h"
#if defined(LF_AF3_MAIN_TU)
#include "tc5optional.cuh"
#endif

namespace tc5diffup {
constexpr int K = 768, Hidden = 1536, Pairs = 128, Groups = Hidden / Pairs;
constexpr int TileM = 256, TileK = 64;

LF_SM100_FALSE(bool configure());
LF_SM100_UNSUP(cudaError_t pack(const half* w, half* dst, cudaStream_t stream));
LF_SM100_UNSUP(cudaError_t launch(const CUtensorMap& x, const CUtensorMap& w, const CUtensorMap& y,
                   int rows, cudaStream_t stream));

#if defined(LF_AF3_MAIN_TU)
inline bool validW1(const half* w, size_t elements);

struct Packed {
  half* data;
  CUtensorMap map;
};

inline bool encode(CUtensorMap& map, const half* p, int width, int height) {
  const cuuint64_t dims[] = {(cuuint64_t)width, (cuuint64_t)height, 1};
  const cuuint64_t strides[] = {dims[0] * 2, dims[0] * dims[1] * 2};
  const cuuint32_t box[] = {TileK, 128, 1}, step[] = {1, 1, 1};
  return tc5opt::encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half*>(p),
                         dims, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

inline bool run(const half* x, const half* w, half* y, int rows, int C, int I) {
  if (cudaPeekAtLastError() != cudaSuccess || ptc::f16WeightDropBits(3) != 0) return false;
  if (!DIFF_HALF || proc().f32 || C != K || I != Hidden || rows < 512 || rows > INT_MAX - 255 ||
      !x || !w || !y || (((uintptr_t)x | (uintptr_t)w | (uintptr_t)y) & 15u)) return false;
  // Twelve clusters per 256 rows. Require at least one wave of useful rows, excluding tail padding.
  if (2LL * Groups * rows < (long long)TileM * gemm16Sms()) return false;

  static LF_TLS std::map<const half*, Packed> cache;
  auto it = cache.find(w);
  if (it == cache.end() && (capturingNow() || !validW1(w, (size_t)C * 2 * (size_t)I))) return false;
  // A warm entry implies attributes and the thread's encoder have already been initialized.
  static LF_TLS const bool ready = tc5opt::encoder() && configure();
  if (!ready) return false;
  CUtensorMap mx{}, my{};
  if (!encode(mx, x, K, rows) || !encode(my, y, Hidden, rows)) return false;
  if (it == cache.end()) {
    constexpr size_t bytes = K * (2 * Hidden) * sizeof(half);
    if (!roomFor(bytes)) return false;
    static LF_TLS bool hooked = false;
    if (!hooked) {
      FORGET_HOOKS.push_back([] {
        for (auto& kv : cache) CK(cudaFreeAsync(kv.second.data, STREAM));
        cache.clear();
      });
      hooked = true;
    }
    Packed entry{};
    ++MEM_GEN;
    cudaError_t e = cudaMallocFromPoolAsync(&entry.data, bytes, heldPool(), STREAM);
    if (e == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return false; }
    CK(e);
    if (!encode(entry.map, entry.data, K, 2 * Hidden)) {
      CK(cudaFreeAsync(entry.data, STREAM));
      return false;
    }
    const auto packed = pack(w, entry.data, STREAM);
    if (packed != cudaSuccess) {
      (void)cudaFreeAsync(entry.data, STREAM);
      tc5opt::check(packed, "tc5diffup pack");
    }
    pdlMarkPack();
    it = cache.emplace(w, entry).first;
  }
  tc5opt::check(launch(mx, it->second.map, my, rows, STREAM), "tc5diffup launch");
  return true;
}
#endif
}  // namespace tc5diffup
#endif
