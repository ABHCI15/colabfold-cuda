// Host cache, --serve-safe OOM fallback, and explicit --fp8 gating for Ampere (sm_80..sm_88) INT8 IMMA + RHad64 PairTransition.
#pragma once
#include "pairtrans_i8_80.h"
#include <map>
#include <string>

namespace rfd4p {

inline bool transitionI8_80() {
#if LF_RFD4P_I8_TRANS_ANY
  static LF_TLS int hwOk = -1;
  if (hwOk < 0) {
    const int cc = ccOf(), la = loadedArch();
    const bool archOk =
        (LF_RFD4P_I8_TRANS80 && cc >= 80 && cc < 89 && la >= 80 && la < 89) ||
        (LF_RFD4P_TRANS8_SM89 && cc == 89 && la == 89);
    hwOk = (archOk && trans_i8_80::kernelReady()) ? 1 : 0;
  }
  const bool modeOk =
      (LF_RFD4P_TRANS8_SM89 && ccOf() == 89)
          ? (fp8Tensor() && !proc().noFp8 && !proc().f32)
          : (proc().fp8Asked && !proc().noFp8 && !proc().f32);
  return hwOk == 1 && !INT8_HELD && modeOk && F32_TF32;
#else
  return false;
#endif
}

#if LF_RFD4P_I8_TRANS_ANY
inline const uint8_t* transitionI8_80Pack(const std::string& w1n, const std::string& w2n) {
  static LF_TLS std::map<std::string, uint8_t*> cache;
  static LF_TLS cudaStream_t packSide = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (!cache.empty()) {
        for (auto& [k, ptr] : cache) {
          if (ptr) CK(lfFree(ptr));
        }
        cache.clear();
        ++MEM_GEN;
      }
      if (packSide) {
        CK(cudaStreamDestroy(packSide));
        packSide = nullptr;
      }
    });
    hooked = true;
  }
  const std::string key = w1n + "|" + w2n;
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (lenW(w1n) != (size_t)trans_i8_80::PT_H * trans_i8_80::PT_P ||
      lenW(w2n) != (size_t)trans_i8_80::PT_P * trans_i8_80::PT_H) {
    return nullptr;
  }
  uint8_t* slab = nullptr;
  if (keptMalloc(&slab, trans_i8_80::PACKED_BYTES) != cudaSuccess || !slab) {
    cudaGetLastError();
    return nullptr;  // --serve safe: decline cleanly to 16-bit ltH rather than killing server
  }
  trans_i8_80::PackParams pp{};
  pp.w1 = W(w1n);
  pp.w2 = W(w2n);
  pp.packed = slab;
  if (capturingNow()) {
    CaptureRelaxed scope;
    if (!packSide && cudaStreamCreateWithFlags(&packSide, cudaStreamNonBlocking) != cudaSuccess) {
      cudaGetLastError();
      CK(lfFree(slab));
      ++MEM_GEN;
      return nullptr;
    }
    trans_i8_80::packWeights(pp, packSide);
    CK(cudaStreamSynchronize(packSide));
  } else {
    trans_i8_80::packWeights(pp, STREAM);
  }
  return cache.emplace(key, slab).first->second;
}

inline bool transitionI8_80Run(half* z, const float2* stats, const float* lnW, const float* lnB,
                               const float* pairMask, size_t rows, int P, int hidden,
                               const std::string& w1n, const std::string& b1n,
                               const std::string& w2n, const std::string& b2n) {
  if (!transitionI8_80() || P != trans_i8_80::PT_P || hidden != trans_i8_80::PT_H ||
      rows < trans_i8_80::PT_MIN_ROWS) return false;
  if ((((uintptr_t)z) & 15u) != 0u) return false;
  const uint8_t* packed = transitionI8_80Pack(w1n, w2n);
  if (!packed) return false;
  trans_i8_80::RunParams rp{};
  rp.z = z;
  rp.stats = stats;
  rp.lnW = lnW;
  rp.lnB = lnB;
  rp.packed = packed;
  rp.b1 = (!b1n.empty() && hasW(b1n)) ? W(b1n) : nullptr;
  rp.b2 = (!b2n.empty() && hasW(b2n)) ? W(b2n) : nullptr;
  rp.pairMask = PAIRS_ALL_LIVE ? nullptr : pairMask;
  rp.rows = rows;
  return trans_i8_80::launch(rp, STREAM);
}
#endif

}  // namespace rfd4p
