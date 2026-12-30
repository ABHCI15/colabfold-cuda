// ef2rhad8host.cuh - Host dispatch helpers for ef2/src/ef2rhad8_tu.cu.
// Included strictly by ef2.cu (LF_EF2_MAIN_TU) so sibling ports preprocess identically.
#pragma once

#if defined(LF_EF2_MAIN_TU)
#include "ef2rhad8.h"

#if LF_EF2_DN8
#include <tuple>

namespace ef2dn8Host {
inline LF_TLS bool HI = false;
inline LF_TLS bool PASS_OK = false;

struct HiGuard {
  bool prev;
  explicit HiGuard(bool v) : prev(HI) { HI = v; }
  ~HiGuard() { HI = prev; }
};

struct PassGuard {
  bool prev;
  explicit PassGuard(bool v) : prev(PASS_OK) { PASS_OK = v; }
  ~PassGuard() { PASS_OK = prev; }
};

struct ColW {
  int8_t* w8 = nullptr;
  float* sc = nullptr;
};

struct QkvSplitW {
  half* wqk = nullptr;
  int8_t* wvg8 = nullptr;
  float* vgSc = nullptr;
};

inline int curDev() {
  if (cudaPeekAtLastError() != cudaSuccess) return -1;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
  return dev;
}

inline uint32_t*& ovfSlot(int dev) {
  static LF_TLS std::map<int, uint32_t*> slots;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      int cur = 0;
      const bool haveCur = (cudaGetDevice(&cur) == cudaSuccess);
      for (auto& [dId, p] : slots) {
        if (!p) continue;
        if (!haveCur || cur == dId) {
          CK(lfFree(p));
        } else if (cudaSetDevice(dId) == cudaSuccess) {
          CK(lfFree(p));
          (void)cudaSetDevice(cur);
        }
      }
      slots.clear();
    });
    hooked = true;
  }
  return slots[dev];
}

inline uint32_t* ovfDev() {
  const int dev = curDev();
  if (dev < 0) return nullptr;
  uint32_t*& p = ovfSlot(dev);
  if (!p) {
    if (capturingNow()) return nullptr;
    const cudaError_t rc = keptMalloc(&p, sizeof(uint32_t));
    if (rc != cudaSuccess) {
      if (rc == cudaErrorMemoryAllocation) (void)cudaGetLastError();
      return nullptr;
    }
    CK(cudaMemsetAsync(p, 0, sizeof(uint32_t), STREAM));
  }
  return p;
}

inline void resetOvf() {
  if (capturingNow()) return;
  if (uint32_t* p = ovfDev()) CK(cudaMemsetAsync(p, 0, sizeof(uint32_t), STREAM));
}

inline uint32_t readOvf() {
  if (capturingNow()) return 0u;
  uint32_t* p = ovfDev();
  if (!p) return 0u;
  uint32_t v = 0u;
  CK(cudaMemcpyAsync(&v, p, sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  return v;
}

inline bool ready() {
  if (ccOf() < 80) return false;
  if (!fitsSmem(ef2dn8::SMEM_128)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const int dev = curDev();
  if (dev < 0) return false;
  static LF_TLS int stateDev = -1;
  static LF_TLS int state = -1;
  if (state < 0 || stateDev != dev) {
    if (capturingNow()) return false;
    state = ef2dn8::ready(ccOf()) ? 1 : 0;
    stateDev = dev;
  }
  return state == 1;
}

inline bool& packedFlag(int dev) {
  static LF_TLS std::map<int, bool> flags;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { flags.clear(); });
    hooked = true;
  }
  return flags[dev];
}

inline void markPackedPass() {
  if (!PASS_OK || capturingNow()) return;
  if (cudaPeekAtLastError() != cudaSuccess) return;
  const int dev = curDev();
  if (dev >= 0) packedFlag(dev) = true;
}

inline size_t coldPackBytes() {
  const int dev = curDev();
  if (dev < 0) return (size_t)256 << 20;
  return packedFlag(dev) ? 0 : ((size_t)256 << 20);
}

inline bool eligible(int Ct, int M, bool isGHalf, bool qrows, size_t needBytes) {
  return approxAllowed(2) && isGHalf && Ct == 768 && M >= LF_EF2_DN8_MIN_M &&
         !qrows && !proc().f32 && roomFor(needBytes) && ready() && ovfDev() != nullptr;
}

inline bool wantHi(double gamma, double t) {
#if LF_EF2_DN8_SWITCH_MILLI > 0
  (void)gamma;
  return t * 1000.0 >= (double)LF_EF2_DN8_SWITCH_MILLI;
#else
  (void)t;
  return gamma > 0.0;
#endif
}

inline const ColW& getColW(const half* src, int K, int N, int srcLd, int srcColOff) {
  static LF_TLS std::map<std::tuple<int, const half*, int>, ColW> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  const int dev = curDev();
  auto& e = cache[{dev, src, srcColOff}];
  if (!e.w8) {
    e.w8 = wpool<int8_t>((size_t)N * K);
    e.sc = wpool<float>((size_t)N);
    ef2dn8::packRhadI8ColW(src, e.w8, e.sc, K, N, srcLd, srcColOff, STREAM);
  }
  return e;
}

inline const QkvSplitW& getQkvSplitW(const half* wqkvg, int C) {
  static LF_TLS std::map<std::pair<int, const half*>, QkvSplitW> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  const int dev = curDev();
  auto& e = cache[{dev, wqkvg}];
  if (!e.wqk) {
    e.wqk = wpool<half>((size_t)C * 2 * C);
    e.wvg8 = wpool<int8_t>((size_t)2 * C * C);
    e.vgSc = wpool<float>((size_t)2 * C);
    ef2dn8::packQK16(wqkvg, e.wqk, C, STREAM);
    ef2dn8::packRhadI8ColW(wqkvg, e.wvg8, e.vgSc, C, 2 * C, 4 * C, 2 * C, STREAM);
  }
  return e;
}

inline const ColW& getUpSwiW(const half* wup, int K, int Hd) {
  static LF_TLS std::map<std::pair<int, const half*>, ColW> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  const int dev = curDev();
  auto& e = cache[{dev, wup}];
  if (!e.w8) {
    e.w8 = wpool<int8_t>((size_t)2 * Hd * K);
    e.sc = wpool<float>((size_t)2 * Hd);
    ef2dn8::packUpSwiI8W(wup, e.w8, e.sc, K, Hd, STREAM);
  }
  return e;
}

inline const ColW& getDownBlk64W(const half* wdn, int Hd, int C) {
  static LF_TLS std::map<std::pair<int, const half*>, ColW> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  const int dev = curDev();
  auto& e = cache[{dev, wdn}];
  if (!e.w8) {
    e.w8 = wpool<int8_t>((size_t)C * Hd);
    e.sc = wpool<float>((size_t)(Hd >> 6) * C);
    ef2dn8::packDownBlk64I8W(wdn, e.w8, e.sc, Hd, C, STREAM);
  }
  return e;
}

inline void runSingle(const half* snScaledH, const half* wAda, const half* wOut,
                      half* gh, int T, int C, int n, int ld) {
  uint32_t* ovf = ovfDev();
  int8_t* x8 = scratch<int8_t>("dc.dn8x8", (size_t)T * C);
  float* xs = scratch<float>("dc.dn8xs", (size_t)T);
  const ColW& wa = getColW(wAda, C, 2 * n * C, 2 * n * C, 0);
  const ColW& wo = getColW(wOut, C, n * C, n * C, 0);
  ef2dn8::quantRow768(snScaledH, x8, xs, T, ovf, STREAM);
  ef2dn8::launchI8Gemm(x8, xs, wa.w8, wa.sc, gh, T, 2 * n * C, C, ld, ovf, STREAM);
  ef2dn8::quantRow768(snScaledH + (size_t)2 * T * C, x8, xs, T, ovf, STREAM);
  ef2dn8::launchI8Gemm(x8, xs, wo.w8, wo.sc, gh + (size_t)2 * n * C, T, n * C, C, ld, ovf, STREAM);
}
}  // namespace ef2dn8Host
#endif

#endif
