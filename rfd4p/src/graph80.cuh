// Zero-sync sampling support + per-(depth, wantInsertion) CUDA Graph capture for rfd4p::forward.
//
// Guarded by LF_RFD4P_GRAPH80 (default 0). Captures the entire multi-cycle trunk forward pass on
// fixed device staging buffers after an eager warm-up pass primes all lazy weight caches, scratch
// slots, smem attributes, and cuBLAS / cuBLASLt plans. Cross-arch (sm_75..sm_120a), bit-exact vs
// eager, and gracefully falls back to eager on OOM or capture failure without terminating --serve.
#pragma once

#ifndef LF_RFD4P_GRAPH80
#define LF_RFD4P_GRAPH80 0
#endif

#if LF_RFD4P_GRAPH80
#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace rfd4p {
namespace graph80 {

// Persistent 32 MiB cuBLAS workspace so cublasGemmEx / cublasGemmStridedBatchedEx never allocate
// internally during CUDA stream capture. Bound once before the first eager pass so eager and
// captured passes select identical cuBLAS algorithms.
inline bool ensureCublasWorkspace(bool release = false) {
  static LF_TLS void* ws = nullptr;
  static LF_TLS cublasHandle_t boundH = nullptr;
  static LF_TLS bool hooked = false;
  auto clear = [] {
    if (ws) {
      // Restoring the stream returns cuBLAS to its default workspace.
      if (H && boundH == H) CB(cublasSetStream(H, STREAM));
      CK(lfFree(ws));
      ws = nullptr;
    }
    boundH = nullptr;
  };
  if (release) { clear(); return false; }
  if (!hooked) {
    FORGET_HOOKS.push_back(clear);
    hooked = true;
  }
  if (!H) return false;
  if (ws && boundH == H) return true;
  constexpr size_t WS_BYTES = (size_t)32 << 20;
  if (!ws) {
    if (keptMalloc(&ws, WS_BYTES) != cudaSuccess || !ws) {
      cudaGetLastError();
      ws = nullptr;
      return false;
    }
  }
  cudaStreamSynchronize(STREAM);
  if (cublasSetWorkspace(H, ws, WS_BYTES) != CUBLAS_STATUS_SUCCESS) {
    lfFree(ws);
    ws = nullptr;
    boundH = nullptr;
    return false;
  }
  boundH = H;
  return true;
}

struct TrunkGraphCache {
  struct Key {
    int depth = 0;
    bool wantInsertion = false;
    bool operator<(const Key& o) const {
      if (depth != o.depth) return depth < o.depth;
      return wantInsertion < o.wantInsertion;
    }
  };

  // Fixed device staging buffers so every captured graph reads constant device addresses.
  float* cond0Buf = nullptr;
  float* cond1Buf = nullptr;
  float* pairCondBuf = nullptr;
  std::vector<float*> bucketBufs;
  std::vector<const float*> bucketPtrs;
  size_t condFloats = 0;
  size_t pairCondFloats = 0;

  std::map<Key, cudaGraphExec_t> execs;
  uint64_t capturedMemGen = 0;
  int primedMaxDepth = 0;
  bool primedInsertion = false;
  bool graphRefused = false;
  bool wsReady = false;

  TrunkGraphCache() = default;
  TrunkGraphCache(const TrunkGraphCache&) = delete;
  TrunkGraphCache& operator=(const TrunkGraphCache&) = delete;

  void destroyAll() {
    if (!execs.empty()) {
      cudaStreamSynchronize(STREAM);
      for (auto& kv : execs) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
      }
      execs.clear();
      SLOT_CAPTURED.clear();
    }
    capturedMemGen = 0;
    primedMaxDepth = 0;
    primedInsertion = false;
  }

  ~TrunkGraphCache() { destroyAll(); }

  void init(int n, int condDim, int pairCondF, int recycleCondDim, bool hasPair,
            const std::vector<uint8_t>& hasBucket) {
    if (STAGES || !ensureCublasWorkspace()) return;
    // A partially populated staging set is unusable. Return it before
    // running eager, including the workspace reserved just for capture.
    auto decline = [&] {
      releaseScratch({"rfd4p.g80."});
      ensureCublasWorkspace(/*release=*/true);
    };
    condFloats = (size_t)n * (size_t)condDim;
    pairCondFloats = (hasPair && pairCondF > 0) ? (size_t)pairCondF : 0;
    if (condFloats > 0) {
      cond0Buf = scratch<float>("rfd4p.g80.c0", condFloats, false);
      if (!cond0Buf) return decline();
      cond1Buf = scratch<float>("rfd4p.g80.c1", condFloats, false);
      if (!cond1Buf) return decline();
    }
    if (pairCondFloats > 0) {
      pairCondBuf = scratch<float>("rfd4p.g80.pc", pairCondFloats, false);
      if (!pairCondBuf) return decline();
    }
    const int nBuckets = std::max(0, recycleCondDim);
    bucketBufs.assign((size_t)nBuckets, nullptr);
    bucketPtrs.assign((size_t)nBuckets, nullptr);
    for (int b = 0; b < nBuckets; ++b) {
      if ((size_t)b < hasBucket.size() && hasBucket[(size_t)b] && condFloats > 0) {
        bucketBufs[(size_t)b] = scratch<float>("rfd4p.g80.cb." + std::to_string(b), condFloats, false);
        if (!bucketBufs[(size_t)b]) return decline();
        bucketPtrs[(size_t)b] = bucketBufs[(size_t)b];
      }
    }
    wsReady = true;
  }

  bool enabled() const { return wsReady && !graphRefused && !STAGES; }

  void stageInputs(const float* cond0Src, const float* cond1Src, const float* pairCondSrc,
                   const std::vector<const float*>* stepBuckets) const {
    if (condFloats > 0 && cond0Src && cond0Buf) {
      CK(cudaMemcpyAsync(cond0Buf, cond0Src, condFloats * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    }
    if (condFloats > 0 && cond1Src && cond1Buf) {
      CK(cudaMemcpyAsync(cond1Buf, cond1Src, condFloats * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    }
    if (pairCondFloats > 0 && pairCondSrc && pairCondBuf) {
      CK(cudaMemcpyAsync(pairCondBuf, pairCondSrc, pairCondFloats * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    }
    if (stepBuckets && condFloats > 0) {
      const size_t nb = std::min(stepBuckets->size(), bucketBufs.size());
      for (size_t b = 0; b < nb; ++b) {
        if ((*stepBuckets)[b] && bucketBufs[b]) {
          CK(cudaMemcpyAsync(bucketBufs[b], (*stepBuckets)[b], condFloats * sizeof(float),
                             cudaMemcpyDeviceToDevice, STREAM));
        }
      }
    }
  }

  template <class Stage, class Fn>
  void run(int depth, bool wantInsertion, int remainingUses, Stage&& stage, Fn&& fn) {
    if (!enabled()) { fn(false); return; }
    if (capturedMemGen != 0 && MEM_GEN != capturedMemGen) {
      CK(cudaStreamSynchronize(STREAM));
      destroyAll();
    }
    const Key key{depth, wantInsertion};
    auto it = execs.find(key);
    if (it != execs.end()) {
      stage();
      CK(cudaGraphLaunch(it->second, STREAM));
      return;
    }

    const bool primed = (depth <= primedMaxDepth) && (!wantInsertion || primedInsertion);
    if (!primed || remainingUses < 2) {
      SCRATCH_ASKED.clear();
      fn(false);
      if (depth > primedMaxDepth) primedMaxDepth = depth;
      if (wantInsertion) primedInsertion = true;
      return;
    }

    // Attempt capture under CAPTURE_MU; any failure falls back cleanly to eager.
    std::lock_guard<std::recursive_mutex> lk(CAPTURE_MU);
    if (!sizeScratchForCapture()) {
      graphRefused = true;
      fn(false);
      return;
    }
    const cudaError_t beginErr = cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal);
    if (beginErr != cudaSuccess) {
      cudaGetLastError();
      graphRefused = true;
      fn(false);
      return;
    }
    try {
      fn(true);
    } catch (...) {
      cudaGraph_t g = nullptr;
      cudaStreamEndCapture(STREAM, &g);
      if (g) cudaGraphDestroy(g);
      cudaGetLastError();
      graphRefused = true;
      throw;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t endErr = cudaStreamEndCapture(STREAM, &graph);
    if (endErr != cudaSuccess || !graph) {
      if (graph) cudaGraphDestroy(graph);
      cudaGetLastError();
      graphRefused = true;
      fn(false);
      return;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t instErr = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (instErr != cudaSuccess || !exec) {
      if (exec) cudaGraphExecDestroy(exec);
      cudaGetLastError();
      graphRefused = true;
      fn(false);
      return;
    }
    if (capturedMemGen != 0 && MEM_GEN != capturedMemGen) {
      for (auto& kv : execs) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
      }
      execs.clear();
    }
    capturedMemGen = MEM_GEN;
    execs[key] = exec;
    stage();
    CK(cudaGraphLaunch(exec, STREAM));
  }
};

}  // namespace graph80
}  // namespace rfd4p
#endif
