// nv4diff12host.cuh - Host dispatcher, weight cache, and scratch management
// for Blackwell (sm_120a / sm_121a) Multi-CTA <= 49.7 KB NVFP4 + H16 Diffusion Suite (nv4diff12_tu.cu).
// Included inside diffusion.cuh ONLY when LF_DIFF_NVFP4_SM12 != 0 && LF_AF3_MAIN_TU && LF_FL90 && !LF_EF2_BUILD.
#pragma once
#include "nv4diff12.h"
#if LF_DIFF_NVFP4_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
#include <climits>
#include <map>
#include <tuple>

namespace nv4df12 {

struct WEntry {
  uint8_t* w4 = nullptr;
  uint2* sf = nullptr;
  int K = 0, N = 0, Np = 0;
};

inline LF_TLS bool READY_CACHED = false;
inline LF_TLS bool FORKS = false;  // RosettaFold3: transition runs beside attention (af3.cu)

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int devCached = -1;
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (dev != devCached) {
    devCached = dev;
    state = -1;
    ovf = nullptr;
  }
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) {
      ovf = fl90::pvOvfDev();
      if (!ovf) state = 0;
    }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline const half* tryWh(const std::string& wName) {
  auto it = WH.find(wName);
  if (it != WH.end()) return it->second;
  if (capturingNow()) return nullptr;
  return Wh(wName);
}

template <class T>
inline T* tryScratch(const char* name, size_t count) {
  if (capturingNow()) {
    const auto it = SCRATCH.find(SCRATCH_NS ? std::string(SCRATCH_NS) + name : heldAs(name));
    if (it == SCRATCH.end() || !it->second.first || it->second.second < count * sizeof(T))
      return nullptr;
  }
  return scratch<T>(name, count, false);
}

// Strict gating: active ONLY under --fp8 --approx=2 on sm_120 / sm_121 (never --approx=0/1, --no-fp8, --f32).
inline bool eligibleForFold() {
  if (!MODEL_ON || !fp8Tensor() || !approxAllowed(2) || DENOISER16) return false;
  if (ccOf() != 120 && ccOf() != 121) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (M.flag("trunk.dialect.seqIndexRope") || M.flag("confidence.hf3")) return false;
  return fitsSmem(49712u);
}

inline bool warm() {
  if (!eligibleForFold()) return false;
  unsigned* ovf = nullptr;
  return ensureReady(ovf);
}

inline bool mode() {
  // Stays true on overflow retry (PV_HACC_OFF) so diffE8Lt() and mx8df2::approxMode()
  // stay off and the retry executes in clean FP16/F32 instead of unguarded cuBLASLt FP8.
  return !diffStep16() && READY_CACHED && !DENOISER16 && !fl90::PV_HACC_HOLD &&
         (fl90::PV_HACC_OFF || lever("diff.nv4df12", 192ull << 20));
}

inline bool active() {
  return !fl90::PV_HACC_OFF && mode();
}

inline const WEntry* packedWeight(const half* wPtr, int inK, int outN, int ldw, int colOff, int tag, unsigned* ovf) {
  using Key = std::tuple<const half*, int, int, int, int, int>;
  static LF_TLS std::map<Key, WEntry> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w4) CK(lfFree(v.w4));
        if (v.sf) CK(lfFree(v.sf));
      }
      cache.clear();
    });
    hooked = true;
  }
  const Key key{wPtr, inK, outN, ldw, colOff, tag};
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  if (capturingNow()) return nullptr;

  const int Np = (outN + 255) & ~255;
  WEntry e{};
  e.K = inK; e.N = outN; e.Np = Np;
  if (keptMalloc(&e.w4, (size_t)outN * (size_t)(inK >> 1)) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  if (keptMalloc(&e.sf, (size_t)(inK >> 7) * (size_t)Np * sizeof(uint2)) != cudaSuccess) {
    (void)cudaGetLastError();
    CK(lfFree(e.w4));
    return nullptr;
  }
  if (tag == 1)      quantUpSwiglu2WH16(wPtr, e.w4, e.sf, inK, outN >> 1, Np, ovf, STREAM);
  else if (tag == 2) quantUpSwiglu3WH16(wPtr, e.w4, e.sf, inK, outN / 3, Np, ovf, STREAM);
  else               quantWeightH16(wPtr, e.w4, e.sf, inK, outN, Np, ldw, colOff, ovf, STREAM);
  pdlMarkPack();
  return &(cache[key] = e);
}

// Hybrid QKVg projection (C -> 4*Wd): exact FP16-F32 Q+K + Multi-CTA NVFP4+H16 V+G (strided ldy=4*Wd).
inline bool runQkvHybrid(const half* X, half* qkvg, size_t rows, int C, int Wd, const std::string& wqName) {
  if (!active() || rows < 64 || C < 128 || (C & 127) != 0 || Wd <= 0 || (Wd & 15) != 0 ||
      !X || !qkvg || X == qkvg || (((uintptr_t)X | (uintptr_t)qkvg) & 15u) != 0)
    return false;
  const int nHalf = 2 * Wd, ldy = 4 * Wd;
  if ((ldy & 7) != 0 || (((uintptr_t)(qkvg + nHalf)) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(C, ldy) ||
      lenW(wqName) != (size_t)C * (size_t)ldy)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* wPtr = tryWh(wqName);
  const WEntry* weVG = wPtr ? packedWeight(wPtr, C, nHalf, ldy, nHalf, 0, ovf) : nullptr;
  if (!weVG) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  uint8_t* x4 = tryScratch<uint8_t>(isSide ? "dt.nv4x.s" : "dt.nv4x", (size_t)M * (size_t)(C >> 1));
  uint2* sfX = tryScratch<uint2>(isSide ? "dt.nv4sfx.s" : "dt.nv4sfx", (size_t)(C >> 7) * (size_t)Mp);
  if (!x4 || !sfX) return false;

  if (capturingNow() && DT_FORK && !FORKS && !::M.flag("diffusion.transformer.noResidual") &&
      SCRATCH_NS == nullptr && STREAM != sideStream().s && wantQkvFork(M, nHalf, C)) {
    quantF16H16(X, x4, sfX, M, Mp, C, ovf, STREAM);
    CK(cudaEventRecord(sideStream().ev[2], STREAM));
    CK(cudaStreamWaitEvent(sideStream().s, sideStream().ev[2], 0));
    const bool vgOk = launchGemm(x4, sfX, weVG->w4, weVG->sf, qkvg + nHalf,
                                 M, nHalf, C, Mp, weVG->Np, ldy, 1.f, ovf, sideStream().s, true);
    bool qkDone = false;
#if LF_DT_F16_SM12
    qkDone = dtf16_12::runSlice(X, wPtr, qkvg, rows, C, nHalf, ldy, 0, ldy, 1.f);
#endif
    if (!qkDone) {
      const float one = 1.f, zero = 0.f;
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, nHalf, M, C, &one, wPtr, CUDA_R_16F, ldy,
                      X, CUDA_R_16F, C, &zero, qkvg, CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    CK(cudaEventRecord(sideStream().ev[3], sideStream().s));
    CK(cudaStreamWaitEvent(STREAM, sideStream().ev[3], 0));
    fl90::PV_HACC_USED = true;
    return vgOk;
  }

  bool qkDone = false;
#if LF_DT_F16_SM12
  qkDone = dtf16_12::runSlice(X, wPtr, qkvg, rows, C, nHalf, ldy, 0, ldy, 1.f);
#endif
  if (!qkDone) {
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, nHalf, M, C, &one, wPtr, CUDA_R_16F, ldy,
                    X, CUDA_R_16F, C, &zero, qkvg, CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  fl90::PV_HACC_USED = true;
  quantF16H16(X, x4, sfX, M, Mp, C, ovf, STREAM);
  return launchGemm(x4, sfX, weVG->w4, weVG->sf, qkvg + nHalf, M, nHalf, C, Mp, weVG->Np, ldy, 1.f, ovf, STREAM);
}

// Attention output projection (Wd -> C).
inline bool runLinear(const half* X, half* Y, size_t rows, int inK, int outN, const std::string& wName, float alpha = 1.f) {
  if (!active() || rows < 64 || inK < 128 || (inK & 127) != 0 || outN <= 0 || (outN & 15) != 0 ||
      !X || !Y || X == Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(inK, outN) || lenW(wName) != (size_t)inK * (size_t)outN)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* wPtr = tryWh(wName);
  const WEntry* we = wPtr ? packedWeight(wPtr, inK, outN, outN, 0, 0, ovf) : nullptr;
  if (!we) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  uint8_t* x4 = tryScratch<uint8_t>(isSide ? "dt.nv4x.s" : "dt.nv4x", (size_t)M * (size_t)(inK >> 1));
  uint2* sfX = tryScratch<uint2>(isSide ? "dt.nv4sfx.s" : "dt.nv4sfx", (size_t)(inK >> 7) * (size_t)Mp);
  if (!x4 || !sfX) return false;
  fl90::PV_HACC_USED = true;
  quantF16H16(X, x4, sfX, M, Mp, inK, ovf, STREAM);
  return launchGemm(x4, sfX, we->w4, we->sf, Y, M, outN, inK, Mp, we->Np, outN, alpha, ovf, STREAM, SCRATCH_NS != nullptr);
}

// Fused 2-way SwiGLU FFW (!up): tn -> H16+NVFP4 -> nv4UpSwiglu2 (fused H16+NVFP4) -> nv4Down -> proj.
inline bool runFusedFfw(const half* tn, half* proj, size_t rows, int C, int I,
                        const std::string& w1Name, const std::string& w2Name) {
  const int upCols = 2 * I;
  if (!active() || rows < 64 || C < 128 || (C & 127) != 0 || I < 128 || (I & 127) != 0 ||
      !tn || !proj || tn == proj || (((uintptr_t)tn | (uintptr_t)proj) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)upCols ||
      lenW(w1Name) != (size_t)C * (size_t)upCols || lenW(w2Name) != (size_t)I * (size_t)C)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* w1Ptr = tryWh(w1Name);
  const half* w2Ptr = w1Ptr ? tryWh(w2Name) : nullptr;
  const WEntry* we1 = w2Ptr ? packedWeight(w1Ptr, C, upCols, upCols, 0, 1, ovf) : nullptr;
  const WEntry* we2 = we1 ? packedWeight(w2Ptr, I, C, C, 0, 0, ovf) : nullptr;
  if (!we1 || !we2) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  uint8_t* x4 = tryScratch<uint8_t>(isSide ? "dt.nv4x.s" : "dt.nv4x", (size_t)M * (size_t)(C >> 1));
  uint2* sfX = tryScratch<uint2>(isSide ? "dt.nv4sfx.s" : "dt.nv4sfx", (size_t)(C >> 7) * (size_t)Mp);
  if (!x4 || !sfX) return false;
  uint8_t* g4 = tryScratch<uint8_t>(isSide ? "dt.nv4g.s" : "dt.nv4g", (size_t)M * (size_t)(I >> 1));
  uint2* sfG = tryScratch<uint2>(isSide ? "dt.nv4sfg.s" : "dt.nv4sfg", (size_t)(I >> 7) * (size_t)Mp);
  if (!g4 || !sfG) return false;
  if (FORKS && !isSide && !capturingNow()) {
    (void)scratch<uint8_t>("dt.nv4x.s", (size_t)M * (size_t)(C >> 1), false);
    (void)scratch<uint2>("dt.nv4sfx.s", (size_t)(C >> 7) * (size_t)Mp, false);
    (void)scratch<uint8_t>("dt.nv4g.s", (size_t)M * (size_t)(I >> 1), false);
    (void)scratch<uint2>("dt.nv4sfg.s", (size_t)(I >> 7) * (size_t)Mp, false);
  }
  fl90::PV_HACC_USED = true;
  quantF16H16(tn, x4, sfX, M, Mp, C, ovf, STREAM);
  return launchUpSwiglu2(x4, sfX, we1->w4, we1->sf, g4, sfG, M, I, C, Mp, we1->Np, ovf, STREAM) &&
         launchGemm(g4, sfG, we2->w4, we2->sf, proj, M, C, I, Mp, we2->Np, C, 1.f, ovf, STREAM,
                    isSide || SCRATCH_NS != nullptr);
}

// Fused 3-way SwiGLU FFW (Boltz-2, up == true): tn -> H16+NVFP4 -> nv4UpSwiglu3 -> nv4Down -> proj.
inline bool runFusedFfw3(const half* tn, half* proj, size_t rows, int C, int I,
                         const std::string& w1Name, const std::string& w2Name) {
  const int upCols = 3 * I;
  if (!active() || (DT_FORK && STREAM == sideStream().s) || rows < 64 ||
      C < 128 || (C & 127) != 0 || I < 128 || (I & 127) != 0 ||
      !tn || !proj || tn == proj || (((uintptr_t)tn | (uintptr_t)proj) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)upCols ||
      lenW(w1Name) != (size_t)C * (size_t)upCols || lenW(w2Name) != (size_t)I * (size_t)C)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* w1Ptr = tryWh(w1Name);
  const half* w2Ptr = w1Ptr ? tryWh(w2Name) : nullptr;
  const WEntry* we1 = w2Ptr ? packedWeight(w1Ptr, C, upCols, upCols, 0, 2, ovf) : nullptr;
  const WEntry* we2 = we1 ? packedWeight(w2Ptr, I, C, C, 0, 0, ovf) : nullptr;
  if (!we1 || !we2) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  uint8_t* x4 = tryScratch<uint8_t>("dt.nv4x", (size_t)M * (size_t)(C >> 1));
  uint2* sfX = tryScratch<uint2>("dt.nv4sfx", (size_t)(C >> 7) * (size_t)Mp);
  uint8_t* g4 = tryScratch<uint8_t>("dt.nv4g", (size_t)M * (size_t)(I >> 1));
  uint2* sfG = tryScratch<uint2>("dt.nv4sfg", (size_t)(I >> 7) * (size_t)Mp);
  if (!x4 || !sfX || !g4 || !sfG) return false;
  fl90::PV_HACC_USED = true;
  quantF16H16(tn, x4, sfX, M, Mp, C, ovf, STREAM);
  return launchUpSwiglu3(x4, sfX, we1->w4, we1->sf, g4, sfG, M, I, C, Mp, we1->Np, ovf, STREAM) &&
         launchGemm(g4, sfG, we2->w4, we2->sf, proj, M, C, I, Mp, we2->Np, C, 1.f, ovf, STREAM);
}

}  // namespace nv4df12
#endif
