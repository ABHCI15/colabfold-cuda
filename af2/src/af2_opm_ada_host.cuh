// af2_opm_ada_host.cuh - Load-time weight preparation & host dispatcher for Ada (sm_89) cf-af2 deep OPM (O=32, C=128).
// Included inside af2/src/evoformer.cuh when LF_AF2_OPM_ADA && defined(LF_FLASH90_LINKED).
//
// Load-time-only invariant (lone == --serve == capture == replay == eager):
//   - prepareModel() probes ready(), resolves fl90::pvOvfDev(), and pre-packs ALL extra + main OPM output_w weights
//     ONCE at model load (outside capture) and re-prepares automatically before pass 0 if FORGET_HOOKS clears the cache.
//   - runHost() NEVER branches on capturingNow() or dynamic roomFor() and NEVER lazily packs weights inside a pass/capture.
#pragma once
#include "af2_opm_ada.h"
#if LF_AF2_OPM_ADA && defined(LF_FLASH90_LINKED)
#if LF_AF2_OPM_ADA_SM12
#include <climits>
#endif
#include <map>
#include <string>

namespace af2opm89 {

struct State {
  int readySt = -1;       // -1 unprobed, 0 unavailable, 1 ready
  bool prepared = false;  // true iff all extra + main OPM output_w weights are pre-packed for this model
  unsigned* ovf = nullptr;
  std::map<std::string, PackedW> cache;
  bool hooked = false;
#if LF_AF2_OPM_ADA_SM12
  int device = -1;       // fl90's overflow slot and the weight mirrors belong to one worker device
#endif
};

inline State& state() {
  static LF_TLS State s;
  return s;
}

inline void clearCache() {
  State& s = state();
#if LF_AF2_OPM_ADA_SM12
  int restore = -1;
  if (!s.cache.empty()) {
    CK(cudaGetDevice(&restore));
    if (restore != s.device) CK(cudaSetDevice(s.device));
  }
#endif
  for (auto& kv : s.cache) {
    if (kv.second.w8) CK(lfFree(kv.second.w8));
    if (kv.second.scW) CK(lfFree(kv.second.scW));
  }
  s.cache.clear();
  s.prepared = false;
#if LF_AF2_OPM_ADA_SM12
  if (restore >= 0 && restore != s.device) CK(cudaSetDevice(restore));
  s.device = s.readySt = -1;
  s.ovf = nullptr;
#endif
}

#if LF_AF2_OPM_ADA_SM12
inline bool sm12Enabled(int cc) {
  return (cc == 120 || cc == 121) && (LF_AF2_OPM_ADA_SM12 == 2 || !lfmath::allowApprox()) && FAST;
}

// PH and P both stride by length / dimW(name, 0). Check the stacked
// [blocks, 32, 32, 128] (or flattened) weights and [blocks, 128] bias first.
inline bool validStack(const char* prefix, const char* countKey) {
  const double count = M.meta(std::string("w/") + countKey + "#0", -1);
  if (!(count >= 1 && count <= INT_MAX) || count != (int)count) return false;
  const std::string op = std::string("w/") + prefix + "outer_product_mean/";
  const std::string w = op + "output_w", b = op + "output_b";
  const bool shape = (M.meta(w + "#r", -1) == 4 && M.meta(w + "#1", -1) == 32 &&
                      M.meta(w + "#2", -1) == 32 && M.meta(w + "#3", -1) == 128) ||
                     (M.meta(w + "#r", -1) == 3 && M.meta(w + "#1", -1) == 1024 &&
                      M.meta(w + "#2", -1) == 128);
  return shape && M.has(w) && M.has(b) && M.meta(w + "#0", -1) == count &&
         M.meta(b + "#r", -1) == 2 && M.meta(b + "#0", -1) == count && M.meta(b + "#1", -1) == 128 &&
         M.len(w) == (size_t)count * 1024 * 128 && M.len(b) == (size_t)count * 128;
}
#endif

// Probe readiness & pre-pack ALL extra + main OPM output_w keys once at load (and again after any FORGET_HOOKS clear).
// Must be called outside CUDA graph capture (right after M.upload(0) and before fold pass 0).
inline void prepareModel() {
  State& s = state();
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] { clearCache(); });
    s.hooked = true;
  }
  if (s.prepared) return;
  if (capturingNow()) return;
#if LF_AF2_OPM_ADA_SM12
  const int cc = ccOf();
  const bool sm12 = sm12Enabled(cc);
  if (!sm12 && cc != 89) return;
  if (cc == 89 && LF_AF2_OPM_ADA < 2 && lfmath::allowApprox()) return;
  if (!FAST || !fp8Tensor() || LF_FP8_EMULATE || !f8m::on() || !fitsSmem(ADA_SMEM)) return;

  // Both builds of the probe have 32 threads. ccOf() is process-wide.
  int dev;
  if (cudaPeekAtLastError() != cudaSuccess || !probeOk(cudaGetDevice(&dev))) return;
  if (sm12) {
    if (!readySm12(cc, dev)) return;
  } else {
    int major, minor;
    if (!probeOk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev)) ||
        !probeOk(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev)) ||
        10 * major + minor != cc || !ready()) return;
  }
  unsigned* ovf = fl90::pvOvfDev();
  cudaPointerAttributes attr{};
  if (!ovf || !probeOk(cudaPointerGetAttributes(&attr, ovf)) || attr.device != dev) return;
  s.device = dev;
  s.ovf = ovf;
  s.readySt = 1;
  auto allocated = [&](cudaError_t e) {
    if (e == cudaSuccess) return true;
    if (e == cudaErrorMemoryAllocation && cudaPeekAtLastError() == e) (void)cudaGetLastError();
    return false;
  };
#else
  if (LF_AF2_OPM_ADA < 2 && lfmath::allowApprox()) return;     // (a flag of the process: af2_msa_ada.h)
  if (ccOf() != 89 || !FAST || !fp8Tensor() || LF_FP8_EMULATE || !f8m::on() || !fitsSmem(ADA_SMEM)) return;
  if (s.readySt < 0) {
    s.readySt = ready() ? 1 : 0;
    if (s.readySt && !s.ovf) {
      s.ovf = fl90::pvOvfDev();
      if (!s.ovf) s.readySt = 0;
    }
  }
#endif
  if (s.readySt != 1 || !s.ovf) return;

  auto packStack = [&](const char* stackPrefix, const char* countKey) -> bool {
#if LF_AF2_OPM_ADA_SM12
    // MXFP8 runs first but skips L < 512 or S > 1024. Either stack may
    // need this cache, and a served job's shape is unknown at load time.
    if (sm12 && !validStack(stackPrefix, countKey)) return false;
#endif
    const int nblk = (int)dimW(countKey, 0);
    for (int b = 0; b < nblk; ++b) {
      const std::string op = std::string(stackPrefix) + "outer_product_mean";
      const std::string key = op + "#" + std::to_string(b);
      const half* wOut = PH(op + "/output_w", b);
      if (!wOut) return false;
      auto it = s.cache.find(key);
      if (it != s.cache.end() && it->second.srcW == wOut) continue;
      if (it != s.cache.end()) {
        if (it->second.w8) CK(lfFree(it->second.w8));
        if (it->second.scW) CK(lfFree(it->second.scW));
        s.cache.erase(it);
      }
      uint8_t* w8 = nullptr;
      float* scW = nullptr;
#if LF_AF2_OPM_ADA_SM12
      if (cudaPeekAtLastError() != cudaSuccess) return false;
      if (!allocated(keptMalloc(&w8, (size_t)128 * 1024))) return false;
      if (!allocated(keptMalloc(&scW, (size_t)4 * 128 * sizeof(float)))) {
#else
      if (keptMalloc(&w8, (size_t)128 * 1024) != cudaSuccess) { cudaGetLastError(); return false; }
      if (keptMalloc(&scW, (size_t)4 * 128 * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
#endif
        CK(lfFree(w8));
        return false;
      }
      PackedW pw{};
      // (no overflow flag here: a weight that is not finite is stored as NaN and raises it where a fold uses it. Raised at load, for a
      // block no fold runs, it would send a later job's fold round again for nothing)
      if (!packWOut(wOut, w8, scW, pw, nullptr, STREAM)) {
        CK(lfFree(w8));
        CK(lfFree(scW));
        return false;
      }
      s.cache[key] = pw;
#if LF_AF2_OPM_ADA_SM12
      CK(cudaGetLastError());
#endif
    }
    return true;
  };

  if (!packStack("evoformer/extra_msa_stack/", "evoformer/extra_msa_stack/msa_transition/transition1/weights") ||
      !packStack("evoformer/evoformer_iteration/", "evoformer/evoformer_iteration/msa_transition/transition1/weights")) {
    clearCache();
    return;
  }
  s.prepared = true;
}

inline bool runHost(const std::string& key, const half* L, const half* R,
                    const half* wOut, const float* bias, const float* norm,
                    float* pair, int n, int S, int O) {
  // Pure deterministic load/job constants: NEVER consults capturingNow() or dynamic roomFor().
#if LF_AF2_OPM_ADA_SM12
  if (O != 32 || n < 192 || S <= OPM_SHALLOW) return false;
  const int cc = ccOf();
  if (cc == 89) {
    if (LF_AF2_OPM_ADA < 2 && lfmath::allowApprox()) return false;
  } else {
    if (!sm12Enabled(cc) || (PAIR16 && LF_PAIR_FP16) || ((uintptr_t)norm & 3) ||
        S > 65535 * 128 || n > 4 * 65535) return false;
  }
#else
  if (ccOf() != 89 || O != 32 || n < 192 || S <= OPM_SHALLOW) return false;
  if (LF_AF2_OPM_ADA < 2 && lfmath::allowApprox()) return false;
#endif
  if (!fp8Tensor() || LF_FP8_EMULATE || !f8m::on()) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!L || !R || !wOut || !bias || !pair) return false;
  if ((((uintptr_t)L | (uintptr_t)R | (uintptr_t)bias) & 15) != 0) return false;
  if (((uintptr_t)pair & (PAIR16 ? 7 : 15)) != 0) return false;
  if (!fitsSmem(ADA_SMEM)) return false;

  const State& s = state();
  if (!s.prepared || s.readySt != 1 || !s.ovf) return false;
#if LF_AF2_OPM_ADA_SM12
  // The mirrors and the overflow slot must belong to the executing device.
  int dev;
  if (cudaPeekAtLastError() != cudaSuccess || !probeOk(cudaGetDevice(&dev)) ||
      dev != s.device || s.ovf != fl90::pvOvfSlot()) return false;
#endif

  auto it = s.cache.find(key);
  if (it == s.cache.end() || it->second.srcW != wOut) return false;

  const int nI = (n + 7) / 8, nJ = (n + 3) / 4;
  const int Sp = (S + 127) & ~127;
  const size_t nLrows = (size_t)nI * 256;
  const size_t nRrows = (size_t)nJ * 128;
  const size_t lBytes = nLrows * (size_t)Sp;
  const size_t rBytes = nRrows * (size_t)Sp;
  const size_t needBytes = lBytes + rBytes + (nLrows + nRrows) * sizeof(float);
  // Deterministic card-size cap (identical for lone and --serve folds; strictly smaller than fallback fopm.P + l8 + r8).
  if (needBytes > cardBytes() / 4) return false;

  // Split into separate fopm.l89 / fopm.r89 slots matching base's fopm.l8 / fopm.r8 so SHARED_SLOT reuses existing holes.
  uint8_t* Lt8 = scratch<uint8_t>("fopm.l89", lBytes);
  uint8_t* Rt8 = scratch<uint8_t>("fopm.r89", rBytes);
  float* scL = scratch<float>("fopm.scl89", nLrows);
  float* scR = scratch<float>("fopm.scr89", nRrows);
  fl90::PV_HACC_USED = true;
#if LF_AF2_OPM_ADA_SM12
  const bool ran = run(PAIR16, L, R, Lt8, Rt8, scL, scR, it->second, bias, norm, pair, n, S, s.ovf, STREAM);
  // Never fall through to a second residual update after a failed launch.
  CK(cudaGetLastError());
  return ran;
#else
  return run(PAIR16, L, R, Lt8, Rt8, scL, scR, it->second, bias, norm, pair, n, S, s.ovf, STREAM);
#endif
}

}  // namespace af2opm89
#endif
