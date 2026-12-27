// af2triout12host.cuh - Host dispatcher & LF_TLS 32-column weight tile cache for Blackwell cf-af2 C=128 triangleOut.
// Included inside af2/src/evoformer.cuh when LF_AF2_TRIOUT12.
#pragma once
#include "af2triout12.h"
#if LF_AF2_TRIOUT12
#include <type_traits>

namespace af2triout12 {

inline bool ensureReady() {
  static LF_TLS int st = -1;
  if (st < 0) {
    if (capturingNow()) return false;
    st = ready() ? 1 : 0;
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

template <class T2>
inline bool run(const __nv_bfloat16* prod, const float* sc, const float* of,
                const half* Wout, const T2* t2, float* pair,
                int L, int Lp, const float* ob) {
  static_assert(std::is_same_v<T2, __nv_fp8_e4m3> || std::is_same_v<T2, half>,
                "af2triout12: T2 must be e4m3 or half");
  if (!PAIR16 || LF_PAIR_FP16) return false;
  const int cc = ccOf();
  if (cc != 120 && cc != 121) return false;
  if (L <= 0 || Lp < L || (Lp & 7) != 0 || (size_t)Lp * (size_t)Lp > 0xffffffffu) return false;
  if (!prod || !sc || !of || !Wout || !t2 || !pair || !ob) return false;
  if ((((uintptr_t)prod | (uintptr_t)t2 | (uintptr_t)pair | (uintptr_t)ob) & 15) != 0) return false;
  if (!fitsSmem(SMEM) || !ensureReady()) return false;
  const half* w32 = cachedWout32(Wout);
  if (!w32 || (((uintptr_t)w32) & 15) != 0) return false;
  if constexpr (std::is_same_v<T2, __nv_fp8_e4m3>) {
    launchF8(prod, sc, of, w32, t2, reinterpret_cast<__nv_bfloat16*>(pair), L, Lp, ob, STREAM);
  } else {
    launchF16(prod, sc, of, w32, t2, reinterpret_cast<__nv_bfloat16*>(pair), L, Lp, ob, STREAM);
  }
  return true;
}

}  // namespace af2triout12
#endif
