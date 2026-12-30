// Two-CTA transition for 128-channel BF16 MSA rows.
#pragma once
#ifndef LF_TC5_EF2_MSA_TRANS
#define LF_TC5_EF2_MSA_TRANS 0
#endif
#if LF_TC5_EF2_MSA_TRANS != 0 && LF_TC5_EF2_MSA_TRANS != 1
#error "LF_TC5_EF2_MSA_TRANS must be 0 or 1"
#endif

#if LF_TC5_EF2_MSA_TRANS
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#if defined(LF_EF2_MAIN_TU) && !defined(LF_EF2_TEST_COUNTERS)
#include "../../af3/src/tc5optional.cuh"
#include <climits>
#include <map>
#include <tuple>
#endif

namespace tc5ef2msa {
constexpr int Threads = 192, Stage = 16 * 64 * 2, Bytes = 16384 + 2 * Stage + 8192 + 128;
static_assert(2 * Bytes <= 59392, "two CTAs fit the MT=2 allocation");
struct Weights { CUtensorMap up, down; };
struct Params {
  Weights weights;
  __nv_bfloat16* m;
  const float *scale, *offset;
  int rows, width;
};
const void* kernel();

#if defined(LF_EF2_MAIN_TU) && !defined(LF_EF2_TEST_COUNTERS)
inline bool ready(int dev) {
  int major, minor, cluster, sms, bytes;
  auto attr = [&](int& n, cudaDeviceAttr field) {
    return tc5opt::probe(cudaDeviceGetAttribute(&n, field, dev));
  };
  cudaFuncAttributes a{};
  return attr(major, cudaDevAttrComputeCapabilityMajor) && major == 10 &&
         attr(minor, cudaDevAttrComputeCapabilityMinor) && minor == 0 &&
         attr(cluster, cudaDevAttrClusterLaunch) && cluster &&
         attr(sms, cudaDevAttrMultiProcessorCount) && sms >= 2 &&
         attr(bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin) && bytes >= Bytes &&
         tc5opt::probe(cudaFuncGetAttributes(&a, kernel())) && a.binaryVersion == 100 &&
         a.ptxVersion >= 100 && a.numRegs > 4 && a.maxThreadsPerBlock == Threads &&
         tc5opt::probe(cudaFuncSetAttribute(kernel(), cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
}

inline bool encode(CUtensorMap& map, const half* w, int cols, int rows, bool up) {
  const cuuint64_t dims[] = {(cuuint64_t)cols, (cuuint64_t)rows}, stride[] = {2ull * cols};
  const cuuint32_t box[] = {up ? 32u : 64u, 16u}, step[] = {1, 1};
  auto enc = tc5opt::encoder();
  return enc && enc(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<half*>(w), dims, stride, box, step,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, up ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

inline bool run(__nv_bfloat16* m, size_t rows, int C, int I, const std::string& name) {
  // A single 64-row fallback block needs less shared memory than a cluster.
  if (!FAST || C != 128 || rows <= 64 || rows > INT_MAX || I < 128 || I > INT_MAX / 2 || (I & 127) ||
      !m || ((uintptr_t)m & 15u)) return false;
  CK(cudaGetLastError());
  cudaStreamCaptureStatus cap;
  int dev;
  if (!tc5opt::probe(cudaStreamIsCapturing(STREAM, &cap)) ||
      (cap != cudaStreamCaptureStatusNone && cap != cudaStreamCaptureStatusActive) ||
      !tc5opt::probe(cudaGetDevice(&dev)) || dev < 0) return false;

  // Read the same FP16 mirrors as fusedTransitionK. Only the two host
  // descriptors survive a call. In capture even the mirrors must be warm.
  const std::string base = "f/" + name;
  const auto u = base + "transition1", d = base + "transition2";
  const auto s = base + "inputLayerNormScale", o = base + "inputLayerNormOffset";
  if (!hasW(u) || !hasW(d) || !hasW(s) || !hasW(o) ||
      lenW(u) != 256ull * I || lenW(d) != 128ull * I || lenW(s) != 128 || lenW(o) != 128) return false;
  using Key = std::tuple<int, cudaStream_t, const half*, const half*, int>;
  static LF_TLS std::map<Key, Weights> maps;
  static LF_TLS bool hooked = false;
  if (cap == cudaStreamCaptureStatusActive) {
    if (!WH.count(u) || !WH.count(d) || !WF.count(s) || !WF.count(o)) return false;
  } else if (!ready(dev)) {
    maps.clear();
    return false;
  }
  const half *up = Wh(u), *down = Wh(d);
  const float *scale = W(s), *offset = W(o);
  if (!up || !down || !scale || !offset || (((uintptr_t)up | (uintptr_t)down) & 15u) ||
      (((uintptr_t)scale | (uintptr_t)offset) & 3u)) return false;
  const Key key{dev, STREAM, up, down, I};
  auto it = maps.find(key);
  if (it == maps.end()) {
    if (cap != cudaStreamCaptureStatusNone) return false;
    Weights w{};
    if (!encode(w.up, up, 2 * I, 128, true) || !encode(w.down, down, 128, I, false)) return false;
    if (!hooked) {
      FORGET_HOOKS.push_back([] { maps.clear(); });
      hooked = true;
    }
    it = maps.emplace(key, w).first;
  }

  Params p{it->second, m, scale, offset, (int)rows, I};
  cudaLaunchAttribute a{};
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim = {2, 1, 1};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(2u * (unsigned)((rows + 127) / 128));
  cfg.blockDim = dim3(Threads);
  cfg.dynamicSmemBytes = Bytes;
  cfg.stream = STREAM;
  cfg.attrs = &a;
  cfg.numAttrs = 1;
  void* args[] = {&p};
  // Once submitted, a launch error must never retry the in-place addition.
  CK(cudaLaunchKernelExC(&cfg, kernel(), args));
  return true;
}
#endif
}  // namespace tc5ef2msa
#endif
