// ef2triout89host.cuh - Host dispatcher & weight cache for Ada (sm_89) cf-ef2 C=256 FP8 Triangle Output.
// Included inside ef2/src/trunk.cuh ONLY when LF_EF2_TRIOUT89 && defined(LF_EF2_MAIN_TU).
#pragma once
#include "ef2triout89.h"
#if LF_EF2_TRIOUT89 && defined(LF_EF2_MAIN_TU)
#include <map>
#include <string>

namespace ef2triout89 {

inline LF_TLS bool OVF_OFF = false;
inline LF_TLS bool OVF_HOLD = false;
inline LF_TLS bool OVF_USED = false;

inline constexpr size_t alignUp256(size_t n) { return (n + 255u) & ~size_t(255u); }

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

inline const float* f32WeightIfResident(const std::string& k) {
  const std::string fk = "f/" + k;
  if (!hasW(fk)) return nullptr;
  if (M.has(fk) && !WF.count(fk) && !CONCAT.count(fk)) {
    const Entry& e = M.at(fk);
    if (e.kind != 't' || e.devOffset == Model::DROPPED) return nullptr;
  }
  return F(k);
}

struct PackedOut {
  uint8_t* slab = nullptr;
  uint8_t* w8 = nullptr;
  float*   colInv = nullptr;
  const float* wout = nullptr;
  bool oom = false;
};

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

inline const PackedOut* cachedOut(const std::string& Tn) {
  static LF_TLS std::map<std::string, PackedOut> cache;
  static LF_TLS bool hooked = false;
  if (capturingNow()) {
    auto it = cache.find(Tn);
    return (it != cache.end() && !it->second.oom && it->second.slab) ? &it->second : nullptr;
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
  const float* Wout = f32WeightIfResident(Tn + "outputProjection");
  if (!Wout) return nullptr;

  auto it = cache.find(Tn);
  if (it != cache.end()) {
    if (it->second.wout == Wout) return it->second.oom ? nullptr : &it->second;
    if (it->second.slab) CK(lfFree(it->second.slab));
    cache.erase(it);
  }

  constexpr size_t wBytes = alignUp256((size_t)C_WIDTH * (size_t)C_WIDTH);
  constexpr size_t scBytes = alignUp256((size_t)C_WIDTH * sizeof(float));
  CK(cudaGetLastError());
  uint8_t* slab = nullptr;
  const cudaError_t err = keptMalloc(&slab, wBytes + scBytes);
  if (err == cudaErrorMemoryAllocation) {
    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void)cudaGetLastError();
    // Cache per-block OOM miss until FORGET_HOOKS so already-cached blocks stay consistent
    // and OOM blocks stay on fallback with zero slab leaks.
    PackedOut miss{};
    miss.wout = Wout;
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

  PackedOut p{};
  p.slab = slab;
  p.w8 = slab;
  p.colInv = reinterpret_cast<float*>(slab + wBytes);
  p.wout = Wout;
  p.oom = false;
  // Pass nullptr for ovf at pack time: non-finite weights poison colInv=NaN & w8=0x7F
  // so every job reading that block reliably trips *ovf inside triOut89K.
  packWout(Wout, p.w8, p.colInv, nullptr, STREAM);
  CK(cudaGetLastError());
  auto placed = cache.emplace(Tn, p);
  if (!placed.second) return nullptr;
  pending.ptr = nullptr;
  return &placed.first->second;
}

inline bool run(const std::string& Tn,
                const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                const __nv_fp8_e4m3* t2, float* pair,
                int L, int Lp, int C, RectMap rm = {}) {
  if (OVF_OFF || OVF_HOLD || !PAIR16 || ccOf() != 89 || !fp8Tensor() || C != C_WIDTH) return false;
  if (!Tn.compare(0, 11, "confidence/")) return false;  // confidence head runs after trunk overflow-retry boundary
  if (!prod || !cnScale || !cnOffset || !t2 || !pair) return false;
  if (L <= 0 || Lp <= 0 || rm.T || rm.J < 0 || rm.i0 < 0 || rm.j0 < 0) return false;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  if (plane == 0 || plane > 0xFFFFFFFFull || (plane & 7u) != 0 || (stride & 7u) != 0) return false;
  if ((((uintptr_t)prod | (uintptr_t)t2 | (uintptr_t)pair) & 15u) != 0) return false;
  CK(cudaGetLastError());
  if (!fitsSmem(SMEM) || !ensureReady()) return false;
  unsigned* ovf = ovfDev();
  if (!ovf) return false;
  const PackedOut* p = cachedOut(Tn);
  if (!p) return false;

  const RectDesc rd{rm.i0, rm.J, rm.j0, rm.size, rm.stride};
  const bool ok = launch(p->w8, p->colInv, prod, cnScale, cnOffset, t2,
                         reinterpret_cast<__nv_bfloat16*>(pair), L, Lp, rd, ovf, STREAM);
  if (ok) {
    CK(cudaGetLastError());
    OVF_USED = true;
  }
  return ok;
}

}  // namespace ef2triout89
#endif
