// ef2dn8host.cuh - Host dispatch helpers for ef2/src/ef2dn8_tu.cu.
// Included strictly by ef2.cu (LF_EF2_MAIN_TU) so sibling ports preprocess identically.
#pragma once

#if defined(LF_EF2_MAIN_TU)
#include "ef2dn8.h"

#if LF_EF2_ATOMFUSE
namespace dnatomHost {

inline std::map<const half*, half*>& packedQkvMap() {
  static LF_TLS std::map<const half*, half*> packed;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { packed.clear(); });
    hooked = true;
  }
  return packed;
}

inline std::map<const half*, half*>& packedFfnMap() {
  static LF_TLS std::map<const half*, half*> packed;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { packed.clear(); });
    hooked = true;
  }
  return packed;
}

inline void checkLaunch(const char* op) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) lfFailJob(std::string("ef2dn8 ") + op + ": " + cudaGetErrorString(err));
}

inline bool useQkv(int C, size_t A, int S = 1, const half* wqkvg = nullptr) {
  if (hopperKernels() || C != 128 || A < 64 || (size_t)A * (size_t)S < 2560) return false;
  const int cc = ccOf();
  if (cc < 80 || !fitsSmem(dnatom::QKV_SMEM)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int dev = -1;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 ||
      cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess) {
    return false;
  }
  if (cap == cudaStreamCaptureStatusInvalidated) return false;
  static LF_TLS int stateDev = -1, state = -1;
  if (stateDev != dev) { stateDev = dev; state = -1; }
  if (state < 0) {
    if (cap != cudaStreamCaptureStatusNone) return false;
    state = dnatom::readyQkv(cc) ? 1 : 0;
  }
  if (state <= 0) return false;
  if (wqkvg && cap != cudaStreamCaptureStatusNone) {
    auto& packed = packedQkvMap();
    const auto it = packed.find(wqkvg);
    if (it == packed.end() || !it->second) return false;
  }
  return true;
}

inline bool useFfn(int C, int H, size_t A, int S = 1, const half* wup = nullptr) {
  if (hopperKernels() || C != 128 || H < 64 || (H & 63) != 0 || A < 64 || (size_t)A * (size_t)S < 2560) return false;
  const int cc = ccOf();
  if (cc < 80 || !fitsSmem(dnatom::FFN_SMEM)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int dev = -1;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 ||
      cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess) {
    return false;
  }
  if (cap == cudaStreamCaptureStatusInvalidated) return false;
  static LF_TLS int stateDev = -1, state = -1;
  if (stateDev != dev) { stateDev = dev; state = -1; }
  if (state < 0) {
    if (cap != cudaStreamCaptureStatusNone) return false;
    state = dnatom::readyFfn(cc) ? 1 : 0;
  }
  if (state <= 0) return false;
  if (wup && cap != cudaStreamCaptureStatusNone) {
    auto& packed = packedFfnMap();
    const auto it = packed.find(wup);
    if (it == packed.end() || !it->second) return false;
  }
  return true;
}

inline void runQkv(const float* x, const half* mod, const float* cosT, const float* sinT,
                   const half* wqkvg, uint16_t* qkv16, half* gate, int A, int S = 1) {
  auto& packed = packedQkvMap();
  const auto it = packed.find(wqkvg);
  half* pw = (it != packed.end()) ? it->second : nullptr;
  if (!pw) {
    if (!lfOutsideCapture(STREAM)) lfFailJob("ef2dn8: missing packed QKV weights during CUDA graph capture");
    if (!wqkvg) lfFailJob("ef2dn8: null QKV weight pointer");
    if (const cudaError_t prev = cudaPeekAtLastError(); prev != cudaSuccess) {
      lfFailJob(std::string("ef2dn8 pending error before packQkvW: ") + cudaGetErrorString(prev));
    }
    half* dst = wpool<half>((size_t)16 * 32 * 128);
    if (!dst) lfFailJob("ef2dn8: failed to allocate packed QKV weights");
    dnatom::packQkvW(wqkvg, dst, STREAM);
    checkLaunch("packQkvW");
    packed[wqkvg] = dst;
    pw = dst;
  }
  dnatom::launchQkv(x, mod, cosT, sinT, pw, qkv16, gate, A, S, STREAM);
  checkLaunch("launchQkv");
}

inline void runFfn(float* x, const half* ctxh, const half* mod,
                   const half* wao, const half* wup, const half* wdn, int A, int H, int S = 1) {
  auto& packed = packedFfnMap();
  const auto it = packed.find(wup);
  half* pw = (it != packed.end()) ? it->second : nullptr;
  if (!pw) {
    if (!lfOutsideCapture(STREAM)) lfFailJob("ef2dn8: missing packed FFN weights during CUDA graph capture");
    if (!wao || !wup || !wdn || H < 64 || (H & 63) != 0) lfFailJob("ef2dn8: invalid FFN weight pack inputs");
    if (const cudaError_t prev = cudaPeekAtLastError(); prev != cudaSuccess) {
      lfFailJob(std::string("ef2dn8 pending error before packFfnW: ") + cudaGetErrorString(prev));
    }
    const int nChunks = H >> 5;
    half* dst = wpool<half>((size_t)(4 + 3 * nChunks) * 4096);
    if (!dst) lfFailJob("ef2dn8: failed to allocate packed FFN weights");
    dnatom::packFfnW(wao, wup, wdn, dst, H, STREAM);
    checkLaunch("packFfnW");
    packed[wup] = dst;
    pw = dst;
  }
  dnatom::launchFfn(x, ctxh, mod, pw, A, H, S, STREAM);
  checkLaunch("launchFfn");
}

}  // namespace dnatomHost
#endif

#endif
