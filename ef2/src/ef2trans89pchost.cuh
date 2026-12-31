// ef2trans89pchost.cuh - Host dispatcher & weight cache for Ada (sm_89) per-channel single-pass C=256 FP8 transition.
// Included inside ef2/src/trunk.cuh ONLY when LF_EF2_TRANS89_PC && defined(LF_EF2_MAIN_TU).
#pragma once
#include "ef2trans89pc.h"
#if LF_EF2_TRANS89_PC && defined(LF_EF2_MAIN_TU)
#include <map>
#include <string>

namespace ef2tr89pc {

inline LF_TLS bool OVF_OFF = false;
inline LF_TLS bool OVF_HOLD = false;
inline LF_TLS bool OVF_USED = false;

inline unsigned*& ovfSlot() {
  static LF_TLS unsigned* d = nullptr;
  static LF_TLS bool hooked = false;
  if (capturingNow()) return d;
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
    CK(cudaGetLastError());
    const cudaError_t err = keptMalloc(&d, sizeof(unsigned));
    if (err == cudaErrorMemoryAllocation) {
      if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void)cudaGetLastError();
      return nullptr;
    }
    CK(err);
    CK(cudaMemsetAsync(d, 0, sizeof(unsigned), STREAM));
  }
  return d;
}

inline void resetJobOvf() {
  OVF_OFF = false;
  OVF_HOLD = false;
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
  int dev = -1;
  CK(cudaGetDevice(&dev));
  if (dev != cachedDev || st < 0) {
    if (capturingNow()) return false;
    CK(cudaGetLastError());
    cachedDev = dev;
    st = ready() ? 1 : 0;
  }
  return st == 1;
}

inline const float* f32WeightIfResident(const std::string& k) {
  const std::string fk = "f/" + k;
  if (!hasW(fk)) return nullptr;
  if (M.has(fk) && !WF.count(fk) && !CONCAT.count(fk)) {
    const Entry& e = M.at(fk);
    if (e.kind != 't' || e.devOffset == Model::DROPPED) return nullptr;
  }
  return F(k);
}

struct Packed {
  uint8_t* slab = nullptr;
  uint8_t* w1_8 = nullptr;
  float*   w1Inv = nullptr;
  uint8_t* w2_8 = nullptr;
  float*   w2Inv = nullptr;
  const float* w1 = nullptr;
  const float* w2 = nullptr;
  const float* lnS = nullptr;
  const float* lnO = nullptr;
  int I = 0;
  bool oom = false;
};

inline constexpr size_t alignUp256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline const Packed* cachedWeights(const std::string& Tn, int I) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (capturingNow()) {
    auto it = cache.find(Tn);
    return (it != cache.end() && !it->second.oom && it->second.slab &&
            it->second.lnS && it->second.lnO && it->second.I == I)
               ? &it->second
               : nullptr;
  }
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.slab) CK(lfFree(kv.second.slab));
      }
      cache.clear();
    });
    hooked = true;
  }
  const float* dW1 = f32WeightIfResident(Tn + "transition1");
  const float* dW2 = f32WeightIfResident(Tn + "transition2");
  const float* lnS = f32WeightIfResident(Tn + "inputLayerNormScale");
  const float* lnO = f32WeightIfResident(Tn + "inputLayerNormOffset");
  if (!dW1 || !dW2 || !lnS || !lnO) return nullptr;

  auto it = cache.find(Tn);
  if (it != cache.end()) {
    if (it->second.w1 == dW1 && it->second.w2 == dW2 &&
        it->second.lnS == lnS && it->second.lnO == lnO && it->second.I == I)
      return it->second.oom ? nullptr : &it->second;
    if (it->second.slab) CK(lfFree(it->second.slab));
    cache.erase(it);
  }

  const size_t o1 = 0;
  const size_t o2 = alignUp256(w1Bytes(I));
  const size_t o3 = o2 + alignUp256(w1InvCount(I) * sizeof(float));
  const size_t o4 = o3 + alignUp256(w2Bytes(I));
  const size_t total = o4 + alignUp256(w2InvCount() * sizeof(float));

  CK(cudaGetLastError());
  uint8_t* slab = nullptr;
  const cudaError_t err = keptMalloc(&slab, total);
  if (err == cudaErrorMemoryAllocation) {
    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void)cudaGetLastError();
    // Cache per-block OOM miss until FORGET_HOOKS so already-cached blocks stay consistent
    // and OOM blocks stay on fallback with zero slab leaks.
    Packed miss{};
    miss.w1 = dW1;
    miss.w2 = dW2;
    miss.lnS = lnS;
    miss.lnO = lnO;
    miss.I  = I;
    miss.oom = true;
    cache[Tn] = miss;
    return nullptr;
  }
  CK(err);
  // The cache only assumes ownership after packing and insertion succeed.
  struct PendingSlab {
    uint8_t* ptr;
    ~PendingSlab() { if (ptr) (void)lfFree(ptr); }
  } pending{slab};

  Packed p{};
  p.slab  = slab;
  p.w1_8  = slab + o1;
  p.w1Inv = reinterpret_cast<float*>(slab + o2);
  p.w2_8  = slab + o3;
  p.w2Inv = reinterpret_cast<float*>(slab + o4);
  p.w1 = dW1;
  p.w2 = dW2;
  p.lnS = lnS;
  p.lnO = lnO;
  p.I  = I;
  p.oom = false;
  packWeights(dW1, dW2, p.w1_8, p.w1Inv, p.w2_8, p.w2Inv, I, nullptr, STREAM);
  CK(cudaGetLastError());
  auto placed = cache.emplace(Tn, p);
  if (!placed.second) return nullptr;
  pending.ptr = nullptr;
  return &placed.first->second;
}

inline bool run(float* pair, size_t P, int C, int I, const std::string& Tn) {
  if (OVF_OFF || OVF_HOLD || ccOf() != 89 || !PAIR16 || !fp8Tensor()) return false;
  if (!Tn.compare(0, 11, "confidence/")) return false;  // confidence head runs after trunk overflow-retry boundary
  if (C != C_WIDTH || I <= 0 || (I & 31) != 0 || P == 0 || !pair) return false;
  if (((uintptr_t)pair & 15u) != 0) return false;
  CK(cudaGetLastError());
  if (!fitsSmem(SMEM) || !ensureReady()) return false;
  unsigned* ovf = ovfDev();
  if (!ovf) return false;
  const Packed* p = cachedWeights(Tn, I);
  if (!p) return false;
  const bool ok = launch(reinterpret_cast<__nv_bfloat16*>(pair), p->lnS, p->lnO,
                         p->w1_8, p->w1Inv, p->w2_8, p->w2Inv, P, I, ovf, STREAM);
  if (ok) {
    CK(cudaGetLastError());
    OVF_USED = true;
  }
  return ok;
}

}  // namespace ef2tr89pc
#endif
