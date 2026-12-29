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
#include <map>
#include <string>
#include "tc5af2opm.h"

#if LF_TC5_AF2_OPM
namespace tc5af2opm {
// Only prepareModel can opt in to large shared memory. A device change without
// preparation must take the original path, including during graph capture.
inline bool ready(bool prepare) {
  static LF_TLS int preparedDevice = -1;
  int dev;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (prepare && dev != preparedDevice) preparedDevice = configure(dev) ? dev : -1;
  return dev == preparedDevice;
}

inline bool runHost(const half* a, const half* b, const half* w, const float* bias,
                    const float* norm, float* pair, int L, int S, int O) {
  // outerProductMean always projects to 128 pair channels (independent of MSA width).
  if (!FAST || !PAIR16 || LF_PAIR_FP16 || LF_FP8_EMULATE || proc().noFp8 || proc().f32 || !fp8Tensor() ||
      O != 32 || L < 512 || L > 8 * 65535 || S <= OPM_SHALLOW || S > 1024 || !ready(false)) return false;
  if (!a || !b || !w || !bias || !pair ||
      (((uintptr_t)a | (uintptr_t)b | (uintptr_t)w | (uintptr_t)bias | (uintptr_t)norm | (uintptr_t)pair) & 15))
    return false;
  const int Sp = (S + 31) & ~31, LO = L * O;
  auto* l8 = scratch<__nv_fp8_e4m3>("fopm.l8", (size_t)LO * Sp);
  auto* r8 = scratch<__nv_fp8_e4m3>("fopm.r8", (size_t)LO * Sp);
  if (!l8 || !r8 || (((uintptr_t)l8 | (uintptr_t)r8) & 15)) return false;
  const dim3 grid(L, Sp / 32), block(32, 8);
  opmToF8K<<<grid, block, 0, STREAM>>>(a, l8, S, Sp, LO);
  opmToF8K<<<grid, block, 0, STREAM>>>(b, r8, S, Sp, LO);
  launch(l8, r8, w, bias, norm, pair, L, S, Sp, STREAM);
  return true;
}
}  // namespace tc5af2opm
#endif

namespace af2opm89 {

struct State {
  int readySt = -1;       // -1 unprobed, 0 unavailable, 1 ready
  bool prepared = false;  // true iff all extra + main OPM output_w weights are pre-packed for this model
  unsigned* ovf = nullptr;
  std::map<std::string, PackedW> cache;
  bool hooked = false;
};

inline State& state() {
  static LF_TLS State s;
  return s;
}

inline void clearCache() {
  State& s = state();
  for (auto& kv : s.cache) {
    if (kv.second.w8) CK(lfFree(kv.second.w8));
    if (kv.second.scW) CK(lfFree(kv.second.scW));
  }
  s.cache.clear();
  s.prepared = false;
}

// Probe readiness & pre-pack ALL extra + main OPM output_w keys once at load (and again after any FORGET_HOOKS clear).
// Must be called outside CUDA graph capture (right after M.upload(0) and before fold pass 0).
inline void prepareModel() {
#if LF_TC5_AF2_OPM
  if (FAST && !LF_FP8_EMULATE && !capturingNow() && fp8Tensor() && tc5af2opm::ready(true)) return;
#endif
  State& s = state();
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] { clearCache(); });
    s.hooked = true;
  }
  if (s.prepared) return;
  if (capturingNow()) return;
  if (LF_AF2_OPM_ADA < 2 && lfmath::allowApprox()) return;     // (a flag of the process: af2_msa_ada.h)
  if (ccOf() != 89 || !FAST || !fp8Tensor() || LF_FP8_EMULATE || !f8m::on() || !fitsSmem(ADA_SMEM)) return;
  if (s.readySt < 0) {
    s.readySt = ready() ? 1 : 0;
    if (s.readySt && !s.ovf) {
      s.ovf = fl90::pvOvfDev();
      if (!s.ovf) s.readySt = 0;
    }
  }
  if (s.readySt != 1 || !s.ovf) return;

  auto packStack = [&](const char* stackPrefix, const char* countKey) -> bool {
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
      if (keptMalloc(&w8, (size_t)128 * 1024) != cudaSuccess) { cudaGetLastError(); return false; }
      if (keptMalloc(&scW, (size_t)4 * 128 * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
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
#if LF_TC5_AF2_OPM
  if (tc5af2opm::runHost(L, R, wOut, bias, norm, pair, n, S, O)) return true;
#endif
  // Pure deterministic load/job constants: NEVER consults capturingNow() or dynamic roomFor().
  if (ccOf() != 89 || O != 32 || n < 192 || S <= OPM_SHALLOW) return false;
  if (LF_AF2_OPM_ADA < 2 && lfmath::allowApprox()) return false;
  if (!fp8Tensor() || LF_FP8_EMULATE || !f8m::on()) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!L || !R || !wOut || !bias || !pair) return false;
  if ((((uintptr_t)L | (uintptr_t)R | (uintptr_t)bias) & 15) != 0) return false;
  if (((uintptr_t)pair & (PAIR16 ? 7 : 15)) != 0) return false;
  if (!fitsSmem(ADA_SMEM)) return false;

  const State& s = state();
  if (!s.prepared || s.readySt != 1 || !s.ovf) return false;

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
  return run(PAIR16, L, R, Lt8, Rt8, scL, scR, it->second, bias, norm, pair, n, S, s.ovf, STREAM);
}

}  // namespace af2opm89
#endif
