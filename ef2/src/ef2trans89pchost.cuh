// ef2trans89pchost.cuh - Host dispatcher & weight cache for Ada (sm_89) per-channel single-pass C=256 FP8 transition.
// Included inside ef2/src/trunk.cuh ONLY when LF_EF2_TRANS89_PC && defined(LF_EF2_MAIN_TU).
#pragma once
#include "ef2trans89pc.h"
#if LF_EF2_TRANS89_PC && defined(LF_EF2_MAIN_TU)
#include <map>
#include <string>

namespace ef2tr89pc {

inline LF_TLS bool OVF_OFF = false;
inline LF_TLS bool OVF_USED = false;

inline unsigned*& ovfSlot() {
  static LF_TLS unsigned* d = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (d) { CK(lfFree(d)); d = nullptr; }
    });
    hooked = true;
  }
  return d;
}

inline unsigned* ovfDev() {
  unsigned*& d = ovfSlot();
  if (!d) {
    if (capturingNow()) return nullptr;
    const cudaError_t err = keptMalloc(&d, sizeof(unsigned));
    if (err != cudaSuccess) {
      if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
      return nullptr;
    }
    CK(cudaMemsetAsync(d, 0, sizeof(unsigned), STREAM));
  }
  return d;
}

inline void resetJobOvf() {
  OVF_OFF = false;
  OVF_USED = false;
  if (unsigned* d = ovfSlot()) {
    if (!capturingNow()) CK(cudaMemsetAsync(d, 0, sizeof(unsigned), STREAM));
  }
}

inline bool overflowed() {
  if (!OVF_USED || OVF_OFF || capturingNow()) return false;
  unsigned v = 0u;
  if (unsigned* d = ovfSlot()) {
    CK(cudaMemcpyAsync(&v, d, sizeof(v), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if (v) CK(cudaMemsetAsync(d, 0, sizeof(unsigned), STREAM));
  }
  OVF_USED = false;
  return v != 0u;
}

inline bool ensureReady() {
  static LF_TLS int cachedDev = -1, st = -1;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev != cachedDev || st < 0) {
    if (capturingNow()) return false;
    cachedDev = dev;
    st = ready() ? 1 : 0;
  }
  return st == 1;
}

struct Packed {
  uint8_t* slab = nullptr;
  uint8_t* w1_8 = nullptr;
  float*   w1Inv = nullptr;
  uint8_t* w2_8 = nullptr;
  float*   w2Inv = nullptr;
  const half* w1 = nullptr;
  const half* w2 = nullptr;
  int I = 0;
};

inline constexpr size_t alignUp256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline const Packed* cachedWeights(const std::string& Tn, int I) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool declined = false;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.slab) CK(lfFree(kv.second.slab));
      }
      cache.clear();
      declined = false;
    });
    hooked = true;
  }
  if (declined) return nullptr;
  const half* dW1 = Fh(Tn + "transition1");
  const half* dW2 = Fh(Tn + "transition2");
  if (!dW1 || !dW2) return nullptr;

  auto it = cache.find(Tn);
  if (it != cache.end()) {
    if (it->second.w1 == dW1 && it->second.w2 == dW2 && it->second.I == I) return &it->second;
    if (it->second.slab) CK(lfFree(it->second.slab));
    cache.erase(it);
  }
  if (capturingNow()) return nullptr;

  const size_t o1 = 0;
  const size_t o2 = alignUp256(w1Bytes(I));
  const size_t o3 = o2 + alignUp256(w1InvCount(I) * sizeof(float));
  const size_t o4 = o3 + alignUp256(w2Bytes(I));
  const size_t total = o4 + alignUp256(w2InvCount() * sizeof(float));

  uint8_t* slab = nullptr;
  const cudaError_t err = keptMalloc(&slab, total);
  if (err != cudaSuccess) {
    if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
    declined = true;
    return nullptr;
  }

  Packed p{};
  p.slab  = slab;
  p.w1_8  = slab + o1;
  p.w1Inv = reinterpret_cast<float*>(slab + o2);
  p.w2_8  = slab + o3;
  p.w2Inv = reinterpret_cast<float*>(slab + o4);
  p.w1 = dW1;
  p.w2 = dW2;
  p.I  = I;
  packWeights(dW1, dW2, p.w1_8, p.w1Inv, p.w2_8, p.w2Inv, I, nullptr, STREAM);
  CK(cudaGetLastError());
  return &cache.emplace(Tn, p).first->second;
}

inline bool run(float* pair, size_t P, int C, int I, const std::string& Tn) {
  if (OVF_OFF || ccOf() != 89 || !PAIR16 || !fp8Tensor()) return false;
  if (!Tn.compare(0, 11, "confidence/")) return false;  // confidence head runs after trunk overflow-retry boundary
  if (C != C_WIDTH || I <= 0 || (I & 31) != 0 || P == 0 || !pair) return false;
  if (((uintptr_t)pair & 15u) != 0) return false;
  CK(cudaGetLastError());
  if (!fitsSmem(SMEM) || !ensureReady()) return false;
  const float* lnS = F(Tn + "inputLayerNormScale");
  const float* lnO = F(Tn + "inputLayerNormOffset");
  if (!lnS || !lnO) return false;
  unsigned* ovf = ovfDev();
  if (!ovf) return false;
  const Packed* p = cachedWeights(Tn, I);
  if (!p) return false;
  const bool ok = launch(reinterpret_cast<__nv_bfloat16*>(pair), lnS, lnO,
                         p->w1_8, p->w1Inv, p->w2_8, p->w2Inv, P, I, ovf, STREAM);
  if (ok) {
    CK(cudaGetLastError());
    OVF_USED = true;
  }
  return ok;
}

}  // namespace ef2tr89pc
#endif
