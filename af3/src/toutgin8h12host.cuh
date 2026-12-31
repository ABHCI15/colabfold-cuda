// toutgin8h12host.cuh - host dispatcher for 0-ULP C=128 fused Incoming triOutG8K + Row gin8h12 +
// optional 64-token Seer Q/K mean writer on sm_120 --fp8 --approx=2.
// Included inside pairtrack.cuh ONLY when LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 &&
// LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "toutgin8h12.h"
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
namespace toutgin8h12 {

struct FuseState {
  bool want = false;
  bool done = false;
  bool wantSeer = false;
  bool seerDone = false;
  const float* gLnScale = nullptr;
  const float* gLnOffset = nullptr;
  const uint8_t* W8Row = nullptr;
  float invRow[3] = {1.f, 1.f, 1.f};
  const half* WbRow = nullptr;
  unsigned* pvOvf = nullptr;
  half* out = nullptr;
  uint8_t* kv8 = nullptr;
  uint8_t* vt8 = nullptr;
  half* bias = nullptr;
  int n = 0;
  int heads = 0;
  int stride = 0;
  float seerQs = 0.f;
};
inline LF_TLS FuseState FUSE;

inline bool readyDev() {
  static LF_TLS int devCached = -1;
  static LF_TLS bool ok = false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev != devCached) {
    if (capturingNow()) return false;
    ok = ready() && gin8h12::ready(ccOf());
    devCached = dev;
  }
  return ok;
}

inline unsigned* pvOvfDevCached() {
  static LF_TLS int devCached = -1;
  static LF_TLS unsigned* ovf = nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
  if (dev != devCached || !ovf) {
    if (capturingNow()) return nullptr;
    ovf = fl90::pvOvfDev();
    if (ovf) devCached = dev;
  }
  return ovf;
}

inline bool disjointRanges(const void* const ptrs[6], const size_t sizes[6]) {
  for (int i = 0; i < 6; ++i) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(ptrs[i]);
    if (a0 > UINTPTR_MAX - sizes[i]) return false;
    const uintptr_t a1 = a0 + sizes[i];
    for (int j = i + 1; j < 6; ++j) {
      const uintptr_t b0 = reinterpret_cast<uintptr_t>(ptrs[j]);
      if (b0 > UINTPTR_MAX - sizes[j]) return false;
      const uintptr_t b1 = b0 + sizes[j];
      if (a0 < b1 && b0 < a1) return false;
    }
  }
  return true;
}

inline bool canArm(int n, int C, int heads, int D, int stride, bool f8, bool pair16,
                   bool approx, bool maskOk, bool split,
                   bool resInto, bool resUntrans, bool releaseBetw, bool tightStack, bool shortP,
                   bool gridFused, bool rawBias, bool go12On) {
  if (!pair16 || !f8 || !approx || !haccAllowed() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD ||
      !maskOk || split || resInto || resUntrans || releaseBetw || tightStack || shortP ||
      !gridFused || rawBias || !go12On)
    return false;
  if (C != 128 || heads != 4 || D != 32 || (stride & 7) != 0) return false;
  const int cc = ccOf();
  const bool cardOk = (cc == 120 && gemm16Sms() >= LF_TOUT_GIN8H_SM12_SMS && gemm16Sms() >= 150 && n >= LF_TOUT_GIN8H_SM12_MIN) ||
                      (LF_TOUT_GIN8H_SM121 && cc == 121);
  if (!cardOk || n < 240 || n > 2048)
    return false;
  if (!fitsSmem(SMEM) || !fitsSmem(go12::gridOutGSmem())) return false;
  return readyDev();
}

inline bool takes(const void* prod, const void* pair, int n, int np) {
  auto& f = FUSE;
  if (!f.want || f.done || f.n != n || n < 240 || np < n || (np & 15) != 0) return false;
  if (!prod || !pair || !f.gLnScale || !f.gLnOffset || !f.W8Row || !f.WbRow || !f.pvOvf) return false;
  if ((((uintptr_t)prod | (uintptr_t)pair | (uintptr_t)f.gLnScale | (uintptr_t)f.gLnOffset |
        (uintptr_t)f.W8Row | (uintptr_t)f.WbRow) & 15u) != 0)
    return false;
  constexpr int Wd = 128;
  const size_t pairs = (size_t)n * (size_t)n;
  const size_t nk = ((size_t)n + 63u) & ~(size_t)63u;
  const size_t q = (pairs + 128u) * (size_t)(4 * Wd);
  const size_t k = pairs * (size_t)Wd;
  const size_t v = (size_t)n * (size_t)Wd * nk;
  const size_t b = (size_t)f.heads * (size_t)n * (size_t)f.stride;
  const char* key = strcmp(MEM_PHASE, "confidence") == 0 ? "tg.fuse8h.conf" : "tg.fuse8h";
  if (!leverForScratch(key, { {"tg.qkvg", q * sizeof(half)}, {"tg.kv8", k}, {"attn.vt8", v},
                              {"tg.bias", b * sizeof(half)}, {"grid.gathered", pairs * (size_t)Wd * sizeof(half)} }))
    return false;
  auto fail = [&]() {
    releaseScratchStream({ "tg." });
    f.bias = nullptr;
    f.out = nullptr;
    f.kv8 = nullptr;
    f.vt8 = nullptr;
    return false;
  };
  f.bias = scratch<half>("tg.bias", b);
  f.out = scratch<half>("tg.qkvg", q);
  f.kv8 = scratch<uint8_t>("tg.kv8", k);
  f.vt8 = scratch<uint8_t>("attn.vt8", v);
  if (!f.bias || !f.out || !f.kv8 || !f.vt8) return fail();
  if ((((uintptr_t)f.out | (uintptr_t)f.vt8 | (uintptr_t)f.bias) & 15u) != 0 || ((uintptr_t)f.kv8 & 7u) != 0)
    return fail();
  const void* ptrs[6] = {prod, pair, f.out, f.kv8, f.vt8, f.bias};
  const size_t sizes[6] = {
      (size_t)128u * (size_t)np * (size_t)np * sizeof(__nv_bfloat16),
      pairs * 128u * 2u,
      q * sizeof(half),
      pairs * 128u,
      (size_t)n * 128u * nk,
      (size_t)f.heads * (size_t)n * (size_t)f.stride * sizeof(half),
  };
  if (!disjointRanges(ptrs, sizes)) return fail();
  return true;
}

inline bool tryRun(const std::string& pre, const half* wt, const __nv_bfloat16* prod, float* pair, int n, int np) {
  auto& f = FUSE;
  if (!f.want || f.done || f.n != n) return false;
  const f8a::E4& w = f8a::triTiles8(pre + ".triIn#8", wt, 128);
  if (!w.wt) return false;
  const half* woRaw = Wh(pre + ".outputProjection");
  if (!woRaw) return false;
  const float* cnSc = W(pre + ".centerNormScale");
  const float* cnOf = W(pre + ".centerNormOffset");
  const half* Wo = triangleOutTiles(woRaw, 128, 32);
  const float* lnSc = W(pre + ".leftNormInputScale");
  const float* lnOf = W(pre + ".leftNormInputOffset");
  const __nv_fp8_e4m3* Wg8 = w.wt + 4 * 128 * 128;
  if (!cnSc || !cnOf || !Wo || !lnSc || !lnOf) return false;
  if ((((uintptr_t)cnSc | (uintptr_t)cnOf | (uintptr_t)Wo | (uintptr_t)lnSc | (uintptr_t)lnOf | (uintptr_t)Wg8) & 15u) != 0)
    return false;
  if (!readyDev()) return false;

  half* seerQ = nullptr;
  half* seerK = nullptr;
  bool seerDone = false;
#if defined(LF_GIN8H_SEER_SM12) && LF_GIN8H_SEER_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
  if (f.wantSeer && BW_SELECTOR.n == n && BW_SELECTOR.quantum == 4) {
    if (!BW_SELECTOR.tried && !capturingNow()) {
      BW_SELECTOR.tried = true;
      BW_SELECTOR.used = fl90::prepareSeer16(n);
    }
    auto& sm = seer::metaDev16();
    if (BW_SELECTOR.used && sm.qMean && sm.kMean) {
      seerQ = sm.qMean;
      seerK = sm.kMean;
      seerDone = true;
    }
  }
#endif

  CK(cudaGetLastError());
  if (n < f.stride)
    CK(cudaMemsetAsync(f.bias, 0, (size_t)f.heads * (size_t)n * (size_t)f.stride * sizeof(half), STREAM));
  if (!launch(prod, cnSc, cnOf, Wo, lnSc, lnOf, Wg8, w.inv / f8a::XN_SCALE,
              pair, f.gLnScale, f.gLnOffset, f.W8Row, f.invRow, f.WbRow,
              f.out, f.kv8, f.vt8, f.bias,
              n, np, f.heads, f.stride, f.pvOvf,
              seerQ, seerK, f.seerQs, STREAM))
    return false;
  CK(cudaGetLastError());
  fl90::PV_HACC_USED = true;
  f.seerDone = seerDone;
  f.done = true;
  return true;
}

}  // namespace toutgin8h12
#endif
