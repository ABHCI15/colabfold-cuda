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

inline bool useQkv(int C, size_t A, int S = 1, const half* wqkvg = nullptr) {
  if (hopperKernels() || C != 128 || A < 64 || (size_t)A * (size_t)S < 2560) return false;
  const int cc = ccOf();
  if (cc < 80 || !fitsSmem(dnatom::QKV_SMEM)) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  static LF_TLS int stateDev = -1, state = -1;
  if (stateDev != dev) { stateDev = dev; state = -1; }
  if (state < 0) {
    if (capturingNow()) return false;
    state = dnatom::readyQkv(cc) ? 1 : 0;
  }
  if (state <= 0) return false;
  if (wqkvg && capturingNow()) {
    auto& packed = packedQkvMap();
    if (packed.find(wqkvg) == packed.end()) return false;
  }
  return true;
}

inline bool useFfn(int C, int H, size_t A, int S = 1, const half* wup = nullptr) {
  if (hopperKernels() || C != 128 || H < 64 || (H & 63) != 0 || A < 64 || (size_t)A * (size_t)S < 2560) return false;
  const int cc = ccOf();
  if (cc < 80 || !fitsSmem(dnatom::FFN_SMEM)) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  static LF_TLS int stateDev = -1, state = -1;
  if (stateDev != dev) { stateDev = dev; state = -1; }
  if (state < 0) {
    if (capturingNow()) return false;
    state = dnatom::readyFfn(cc) ? 1 : 0;
  }
  if (state <= 0) return false;
  if (wup && capturingNow()) {
    auto& packed = packedFfnMap();
    if (packed.find(wup) == packed.end()) return false;
  }
  return true;
}

inline void runQkv(const float* x, const half* mod, const float* cosT, const float* sinT,
                   const half* wqkvg, uint16_t* qkv16, half* gate, int A, int S = 1) {
  auto& packed = packedQkvMap();
  half*& pw = packed[wqkvg];
  if (!pw) {
    if (capturingNow()) return;
    pw = wpool<half>((size_t)16 * 32 * 128);
    dnatom::packQkvW(wqkvg, pw, STREAM);
  }
  dnatom::launchQkv(x, mod, cosT, sinT, pw, qkv16, gate, A, S, STREAM);
}

inline void runFfn(float* x, const half* ctxh, const half* mod,
                   const half* wao, const half* wup, const half* wdn, int A, int H, int S = 1) {
  auto& packed = packedFfnMap();
  half*& pw = packed[wup];
  if (!pw) {
    if (capturingNow()) return;
    const int nChunks = H >> 5;
    pw = wpool<half>((size_t)(4 + 3 * nChunks) * 4096);
    dnatom::packFfnW(wao, wup, wdn, pw, H, STREAM);
  }
  dnatom::launchFfn(x, ctxh, mod, pw, A, H, S, STREAM);
}

}  // namespace dnatomHost
#endif

#endif
