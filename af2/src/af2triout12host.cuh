// af2triout12host.cuh - Host dispatcher & LF_TLS 32-column weight tile cache for cf-af2 C=128 triangleOut.
// Included inside af2/src/evoformer.cuh when LF_AF2_TRIOUT12.
#pragma once
#include "af2triout12.h"
#if LF_AF2_TRIOUT12
#include <type_traits>
#if LF_AF2_TRIOUT12_8X
#include <map>
#include <vector>
#endif

namespace af2triout12 {

inline bool ensureReady() {
  static LF_TLS int st = -1;
#if LF_AF2_TRIOUT12_8X
  // ccOf() is process-wide. Never reuse a warm Blackwell wpool on another device.
  static LF_TLS int owner = -1;
  int dev;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (owner != dev) {
    if (st == 1) return false;
    st = -1;  // A failed probe on another ordinal says nothing about this one.
  }
#endif
  if (st < 0) {
    if (capturingNow()) return false;
    st = ready() ? 1 : 0;
#if LF_AF2_TRIOUT12_8X
    owner = dev;
#endif
  }
  return st == 1;
}

inline const half* cachedWout32(const half* Wout) {
  static LF_TLS std::map<const half*, const half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  auto it = cache.find(Wout);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  half* d = wpool<half>((size_t)C_WIDTH * C_WIDTH);
  tileColumns(Wout, C_WIDTH, C_WIDTH, 0, C_WIDTH, NC, d);
  return cache[Wout] = d;
}

#if LF_AF2_TRIOUT12_8X
inline const half* cachedWout32(int cc, const half* Wout) {
  // wpool is thread-local but has no device key. Keep the 8.x allocations
  // with their owning ordinal and release them when derived weights expire.
  struct State {
    int cc;
    unsigned* overflow;
    std::map<const half*, half*> tiles;
    std::vector<half*> slabs;
  };
  static LF_TLS std::map<int, State> devices;
  static LF_TLS bool hooked = false;
  int dev;
  cudaStreamCaptureStatus capture;
  if (((uintptr_t)Wout & 15) || cudaGetDevice(&dev) != cudaSuccess ||
      cudaStreamIsCapturing(STREAM, &capture) != cudaSuccess ||
      capture == cudaStreamCaptureStatusInvalidated) return nullptr;
  auto it = devices.find(dev);
  if (it != devices.end()) {
    if (it->second.cc != cc || it->second.overflow != fl90::pvOvfSlot()) return nullptr;
    auto hit = it->second.tiles.find(Wout);
    if (hit != it->second.tiles.end()) return hit->second;
  }
  if (capture != cudaStreamCaptureStatusNone) return nullptr;
  if (it == devices.end()) {
    if (!ready8x(dev, cc)) return nullptr;
    // First use on this device, always outside capture.
    unsigned* overflow = fl90::pvOvfDev();
    cudaPointerAttributes attr{};
    CK(cudaPointerGetAttributes(&attr, overflow));
    if (attr.device != dev) return nullptr;
    it = devices.emplace(dev, State{cc, overflow, {}, {}}).first;
  }
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      int original;
      CK(cudaGetDevice(&original));
      for (auto& [id, state] : devices) {
        if (id != original) CK(cudaSetDevice(id));
        for (half* p : state.slabs) CK(lfFree(p));
        if (id != original) CK(cudaSetDevice(original));
      }
      devices.clear();
    });
    hooked = true;
  }
  auto& state = it->second;
  constexpr size_t elems = (size_t)C_WIDTH * C_WIDTH, perSlab = 32;
  const size_t slot = state.tiles.size();
  if (slot / perSlab == state.slabs.size()) {
    // devMalloc may retry. Only consume this optional allocation's final error.
    if (cudaPeekAtLastError() != cudaSuccess) return nullptr;
    half* p;
    const cudaError_t err = devMalloc(&p, perSlab * elems * sizeof(half));
    if (err != cudaSuccess) {
      if (err == cudaErrorMemoryAllocation && cudaPeekAtLastError() == err)
        (void)cudaGetLastError();
      return nullptr;
    }
    state.slabs.push_back(p);
  }
  half* d = state.slabs.back() + (slot % perSlab) * elems;
  tileColumns(Wout, C_WIDTH, C_WIDTH, 0, C_WIDTH, NC, d);
  CK(cudaGetLastError());
  return state.tiles[Wout] = d;
}
#endif

template <class T2>
inline bool run(const __nv_bfloat16* prod, const float* sc, const float* of,
                const half* Wout, const T2* t2, float* pair,
                int L, int Lp, const float* ob) {
  static_assert(std::is_same_v<T2, __nv_fp8_e4m3> || std::is_same_v<T2, half>,
                "af2triout12: T2 must be e4m3 or half");
  if (!PAIR16 || LF_PAIR_FP16) return false;
#if LF_AF2_TRIOUT12_8X
  if (cudaPeekAtLastError() != cudaSuccess) return false;
#endif
  const int cc = ccOf();
#if LF_AF2_TRIOUT12_8X
  const bool use8x = AF2TRIOUT12_8X_ARCH(cc * 10) && (cc == 89 || std::is_same_v<T2, half>);
  if (!use8x && cc != 120 && cc != 121) return false;
#else
  if (cc != 120 && cc != 121) return false;
#endif
  if (L <= 0 || Lp < L || (Lp & 7) != 0 || (size_t)Lp * (size_t)Lp > 0xffffffffu) return false;
  if (!prod || !sc || !of || !Wout || !t2 || !pair || !ob) return false;
  if ((((uintptr_t)prod | (uintptr_t)t2 | (uintptr_t)pair | (uintptr_t)ob) & 15) != 0) return false;
#if LF_AF2_TRIOUT12_8X
  if (use8x && (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || (((uintptr_t)sc | (uintptr_t)of) & 3))) return false;
  if (!use8x && (!fitsSmem(SMEM) || !ensureReady())) return false;
  const half* w32 = use8x ? cachedWout32(cc, Wout) : cachedWout32(Wout);
  unsigned* overflow = use8x ? fl90::pvOvfSlot() : nullptr;
#else
  if (!fitsSmem(SMEM) || !ensureReady()) return false;
  const half* w32 = cachedWout32(Wout);
#endif
  if (!w32 || (((uintptr_t)w32) & 15) != 0) return false;
  if constexpr (std::is_same_v<T2, __nv_fp8_e4m3>) {
    launchF8(prod, sc, of, w32, t2, reinterpret_cast<__nv_bfloat16*>(pair), L, Lp, ob, STREAM AF2TRIOUT12_FLAG(overflow));
  } else {
    launchF16(prod, sc, of, w32, t2, reinterpret_cast<__nv_bfloat16*>(pair), L, Lp, ob, STREAM AF2TRIOUT12_FLAG(overflow));
  }
#if LF_AF2_TRIOUT12_8X
  CK(cudaGetLastError());
  if (use8x) fl90::PV_HACC_USED = true;
#endif
  return true;
}

}  // namespace af2triout12
#endif
