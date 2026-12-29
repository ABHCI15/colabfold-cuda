// AF3 pair projections. Bits 0/1/2 select transition, triangle output and grid output.
#pragma once
#ifndef LF_TC5_PAIR128_2CTA
#define LF_TC5_PAIR128_2CTA 0
#endif
#if LF_TC5_PAIR128_2CTA < 0 || LF_TC5_PAIR128_2CTA > 7
#error "LF_TC5_PAIR128_2CTA must be in [0,7]"
#endif

#if LF_TC5_PAIR128_2CTA
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <array>
#include <map>
#include <tuple>
#if defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16
#include "tc5optional.cuh"
#endif

namespace tc5pair2cta {
enum Op { Transition = 1, Triangle = 2, Grid = 4 };
struct Maps {
  CUtensorMap a, w, aux, pair, last;  // aux: W2 or t2. last: clipped last grid row
};
struct Plan {
  Maps maps;
  unsigned blocks;
};
int configure(Op op, int device);
cudaError_t launch(Op op, const Plan& plan, const void* x, const float* scale, const float* offset,
                   const float* bias, int n, int first, int head, int count, cudaStream_t stream, bool partial = false);

#if defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16
// In the main TU only, after flash_tc5.cuh. Maps name the exact addresses in the
// graph, including the activation chunk. Never publish a partially encoded set.
using Key = std::tuple<int, cudaStream_t, Op, const void*, const void*, const void*, const void*,
                       int, int, int, int, bool, int>;
inline bool aligned(const void* p) { return p && !(reinterpret_cast<uintptr_t>(p) & 15u); }
inline bool floats(const float* p) { return p && !(reinterpret_cast<uintptr_t>(p) & 3u); }

inline bool encode(CUtensorMap& m, const void* p, CUtensorMapDataType type,
                   std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                   bool product = false) {
  if (!aligned(p)) return false;
  const cuuint32_t box[3] = {product ? 128u : 64u, product ? 1u : 128u, product ? 128u : 1u};
  const cuuint32_t step[3] = {1, 1, 1};
  auto enc = tc5opt::encoder();
  return enc && enc(&m, type, 3, const_cast<void*>(p), dims.data(), strides.data(), box, step,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, product ? CU_TENSOR_MAP_SWIZZLE_NONE : CU_TENSOR_MAP_SWIZZLE_128B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
inline bool weight(CUtensorMap& m, const void* p, uint64_t k = 128, uint64_t chunks = 1) {
  return encode(m, p, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, {k,128,chunks}, {k*2,k*256});
}

// The existing pack caches own the storage and the weight rounding policy. The
// caller supplies a builder so even a first-seen weight cannot be packed here in capture.
template<class Build>
inline const Plan* prepare(Op op, const void* a, const void* w, const void* aux, const void* pair,
                           int n, int first, int head, int rows, bool tr, int drop, size_t tiles, Build build) {
  cudaStreamCaptureStatus cap;
  int dev;
  if (cudaPeekAtLastError() != cudaSuccess || !tc5opt::probe(cudaStreamIsCapturing(STREAM, &cap)) ||
      !tc5opt::probe(cudaGetDevice(&dev))) return nullptr;
  static LF_TLS std::map<Key, Plan> plans;
  const Key key{dev, STREAM, op, a, w, aux, pair, n, first, head, rows, tr, drop};
  auto it = plans.find(key);
  if (cap == cudaStreamCaptureStatusInvalidated) return nullptr;
  if (it != plans.end()) return &it->second;
  // Once this operation is configured the remaining descriptor work is on
  // the host. Scratch addresses and row windows can change during capture.
  static LF_TLS int preparedDevice = -1, sms = 0;
  if (preparedDevice != dev) {
    if (cap != cudaStreamCaptureStatusNone || !tc5opt::encoder()) return nullptr;
    sms = configure(op, dev);
    preparedDevice = dev;
  }
  if (sms < 2) return nullptr;
  Plan plan{};
  plan.blocks = 2u * (unsigned)std::min<size_t>((tiles + 1) / 2, sms / 2);
  if (!plan.blocks || !build(plan.maps)) return nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { plans.clear(); });
    hooked = true;
  }
  // Submitted kernel arguments are copied by value, including graph nodes.
  // Keep bounded host storage even when serving many distinct lengths.
  if (plans.size() >= 1024) plans.clear();
  return &plans.emplace(key, plan).first->second;
}
#endif
}  // namespace tc5pair2cta
#endif
