// diff_ada_fp8_host.cuh - Host dispatcher, packed-weight cache, and scratch management for diff_ada_fp8_tu.cu.
// Included inside diffusion.cuh ONLY when LF_DIFF_ADA_FP8 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD).
#pragma once
#include "diff_ada_fp8.h"
#if LF_DIFF_ADA_FP8 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
#include <climits>
#include <map>
#include <string>
#include <tuple>

namespace diff_ada_fp8 {

struct WEntry {
  uint8_t* w8 = nullptr;
  float*   wSc = nullptr;
  int K = 0, N = 0;
};

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state && !ovf) {
      ovf = fl90::pvOvfDev();
      if (!ovf) state = 0;
    }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

// mode: 0 = linear [K, N], 1 = slice [K, ldW] cols [arg .. arg+N), 2 = up2 (arg=I), 3 = up3 (arg=I)
inline const WEntry* packedWeight(const half* wPtr, int K, int N, int mode, int arg, int ldW, unsigned* ovf) {
  using Key = std::tuple<const half*, int, int, int, int, int>;
  static LF_TLS std::map<Key, WEntry> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w8)  CK(lfFree(kv.second.w8));
        if (kv.second.wSc) CK(lfFree(kv.second.wSc));
      }
      cache.clear();
    });
    hooked = true;
  }
  const Key key{wPtr, K, N, mode, arg, mode == 1 ? ldW : 0};
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  if (capturingNow()) return nullptr;

  const size_t wBytes = (size_t)N * (size_t)K;
  const size_t sBytes = (size_t)N * sizeof(float);
  if (!roomFor(wBytes + sBytes)) return nullptr;

  WEntry e{};
  e.K = K; e.N = N;
  if (keptMalloc(&e.w8, wBytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  if (keptMalloc(&e.wSc, sBytes) != cudaSuccess) {
    (void)cudaGetLastError();
    CK(lfFree(e.w8));
    return nullptr;
  }
  if      (mode == 1) packLinearSlice(wPtr, e.w8, e.wSc, K, ldW, arg, N, ovf, STREAM);
  else if (mode == 2) packUp2(wPtr, e.w8, e.wSc, K, arg, ovf, STREAM);
  else if (mode == 3) packUp3(wPtr, e.w8, e.wSc, K, arg, ovf, STREAM);
  else                packLinear(wPtr, e.w8, e.wSc, K, N, ovf, STREAM);
  pdlMarkPack();
  return &(cache[key] = e);
}

// Pure host eligibility check (unit-testable without GPU allocations).
// Active ONLY on Ada (sm_89) in default --fp8 mode (!approx); excludes Chai-1 (DENOISER16),
// HelixFold-3 (seqIndexRope / confidence.hf3), --no-fp8 (!fp8Ok), --approx, and pvOvf redo (pvOff/pvHold).
inline bool eligibleBase(int cc, bool fp8Ok, bool approx, bool denoiser16,
                         bool pvOff, bool pvHold, bool rope, bool hf3Conf, bool smemOk) {
  return cc == 89 && fp8Ok && !approx && !denoiser16 && !pvOff && !pvHold && !rope && !hf3Conf && smemOk;
}

inline bool active() {
  return eligibleBase(ccOf(), fp8Tensor(), lfmath::allowApprox(), DENOISER16,
                      fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD,
                      M.flag("trunk.dialect.seqIndexRope"), M.flag("confidence.hf3"),
                      fitsSmem(49152u));
}

// Hybrid QKVg (C -> 4*Wd): exact FP16-F32 Q+K via cublasGemmEx + exact FP32-accum E4M3 V+G (strided ldy = 4*Wd).
inline bool runQkvHybrid(const half* X, half* qkvg, size_t rows, int C, int Wd, const std::string& wqName) {
  if (!active() || rows < 64 || C <= 0 || (C & 63) != 0 || Wd <= 0 || (Wd & 31) != 0 ||
      !X || !qkvg || X == qkvg || (((uintptr_t)X | (uintptr_t)qkvg) & 15u) != 0)
    return false;
  const int nHalf = 2 * Wd, ldy = 4 * Wd;
  if ((nHalf & 63) != 0 || (ldy & 7) != 0 || (((uintptr_t)(qkvg + nHalf)) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(C, ldy) ||
      lenW(wqName) != (size_t)C * (size_t)ldy)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* wPtr = Wh(wqName);
  const WEntry* weVG = packedWeight(wPtr, C, nHalf, 1, nHalf, ldy, ovf);
  if (!weVG) return false;
  const int nRows = (int)rows;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  uint8_t* x8 = scratch<uint8_t>(isSide ? "dt.ada8x.s" : "dt.ada8x", (size_t)nRows * (size_t)C);
  float*  xSc = scratch<float>(isSide ? "dt.ada8xsc.s" : "dt.ada8xsc", (size_t)nRows + 16u);
  const float one = 1.f, zero = 0.f;
  // 1) Exact FP16-F32 Q+K directly into qkvg[:, 0..2*Wd)
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, nHalf, nRows, C, &one, wPtr, CUDA_R_16F, ldy,
                  X, CUDA_R_16F, C, &zero, qkvg, CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  // 2) Exact FP32-accum per-row/per-col E4M3 V+G directly into qkvg[:, 2*Wd..4*Wd)
  fl90::PV_HACC_USED = true;
  quantRow(X, x8, xSc, nRows, C, ovf, STREAM);
  return launchGemm(x8, xSc, weVG->w8, weVG->wSc, qkvg + nHalf, nRows, C, nHalf, ldy, 1.f, false,
                    gemm16Sms(), ovf, STREAM);
}

// Attention output projection (Wd -> C) in default --fp8 mode.
inline bool runOut(const half* X, half* Y, size_t rows, int inK, int outN, const std::string& wName, float alpha = 1.f) {
  if (!active() || rows < 64 || inK <= 0 || (inK & 63) != 0 || outN <= 0 || (outN & 63) != 0 ||
      !X || !Y || X == Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(inK, outN) || lenW(wName) != (size_t)inK * (size_t)outN)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* wPtr = Wh(wName);
  const WEntry* we = packedWeight(wPtr, inK, outN, 0, 0, outN, ovf);
  if (!we) return false;
  const int nRows = (int)rows;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  uint8_t* x8 = scratch<uint8_t>(isSide ? "dt.ada8x.s" : "dt.ada8x", (size_t)nRows * (size_t)inK);
  float*  xSc = scratch<float>(isSide ? "dt.ada8xsc.s" : "dt.ada8xsc", (size_t)nRows + 16u);
  fl90::PV_HACC_USED = true;
  quantRow(X, x8, xSc, nRows, inK, ovf, STREAM);
  return launchGemm(x8, xSc, we->w8, we->wSc, Y, nRows, inK, outN, outN, alpha, false,
                    gemm16Sms(), ovf, STREAM);
}

// Fused SwiGLU FFN (both 2-branch !up and Boltz-2 3-branch up, plus RF3 noResidual & DT_FORK side stream):
//   quantRow(tn) -> launchUpSwiglu2/3 -> (g8 [M, I], gSc [I/32, M]) -> launchGemm(Down, block32A=true) -> proj [M, C].
inline bool runFusedFfw(const half* tn, half* proj, size_t rows, int C, int I, bool up3,
                        const std::string& w1Name, const std::string& w2Name) {
  const int upCols = (up3 ? 3 : 2) * I;
  if (!active() || rows < 64 || C <= 0 || (C & 63) != 0 || I < 64 || (I & 63) != 0 ||
      !tn || !proj || tn == proj || (((uintptr_t)tn | (uintptr_t)proj) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)upCols ||
      lenW(w1Name) != (size_t)C * (size_t)upCols || lenW(w2Name) != (size_t)I * (size_t)C)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* w1Ptr = Wh(w1Name);
  const half* w2Ptr = Wh(w2Name);
  const WEntry* we1 = packedWeight(w1Ptr, C, upCols, up3 ? 3 : 2, I, upCols, ovf);
  const WEntry* we2 = packedWeight(w2Ptr, I, C, 0, 0, C, ovf);
  if (!we1 || !we2) return false;
  const int nRows = (int)rows;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  const size_t gScLen = (size_t)(I >> 5) * (size_t)nRows;
  uint8_t* x8  = scratch<uint8_t>(isSide ? "dt.ada8x.s" : "dt.ada8x", (size_t)nRows * (size_t)C);
  float*   xSc = scratch<float>(isSide ? "dt.ada8xsc.s" : "dt.ada8xsc", (size_t)nRows + 16u);
  uint8_t* g8  = scratch<uint8_t>(isSide ? "dt.ada8g.s" : "dt.ada8g", (size_t)nRows * (size_t)I);
  float*   gSc = scratch<float>(isSide ? "dt.ada8gsc.s" : "dt.ada8gsc", gScLen);
  if (M.flag("diffusion.transformer.noResidual") && !isSide && !capturingNow()) {
    scratch<uint8_t>("dt.ada8x.s", (size_t)nRows * (size_t)C);
    scratch<float>("dt.ada8xsc.s", (size_t)nRows + 16u);
    scratch<uint8_t>("dt.ada8g.s", (size_t)nRows * (size_t)I);
    scratch<float>("dt.ada8gsc.s", gScLen);
  }
  const int sms = gemm16Sms();
  fl90::PV_HACC_USED = true;
  quantRow(tn, x8, xSc, nRows, C, ovf, STREAM);
  const bool upOk = up3
      ? launchUpSwiglu3(x8, xSc, we1->w8, we1->wSc, g8, gSc, nRows, C, I, sms, ovf, STREAM)
      : launchUpSwiglu2(x8, xSc, we1->w8, we1->wSc, g8, gSc, nRows, C, I, sms, ovf, STREAM);
  if (!upOk) return false;
  return launchGemm(g8, gSc, we2->w8, we2->wSc, proj, nRows, I, C, C, 1.f, true, sms, ovf, STREAM);
}

}  // namespace diff_ada_fp8
#endif
