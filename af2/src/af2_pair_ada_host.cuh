// af2_pair_ada_host.cuh - Host dispatcher & unit-testable eligibility guards for af2_pair_ada_tu.cu.
// Included inside af2/src/evoformer.cuh ONLY when LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED).
#pragma once
#include "af2_pair_ada.h"
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
#include <climits>
#include <cmath>
#include <string>

namespace af2_pair_ada {

struct FuseTinState {
  bool want = false;
  bool done = false;
  const float* mask = nullptr;
  const float* inLnScale = nullptr;
  const float* inLnOffset = nullptr;
  std::string inKey;
  const half* wtIn = nullptr;
  const float* biasIn = nullptr;
  __nv_fp8_e4m3* aIn = nullptr;
  __nv_fp8_e4m3* bIn = nullptr;
  __nv_fp8_e4m3* t2In = nullptr;
  int L = 0;
  int np8 = 0;
  size_t cs8 = 0;
};

struct FuseTransState {
  bool want = false;
  size_t doneRows = 0;
  std::string key;
  const float* lnScale = nullptr;
  const float* lnOffset = nullptr;
  const half* W1 = nullptr;
  const float* b1 = nullptr;
  const half* W2 = nullptr;
  const float* b2 = nullptr;
  int I = 0;
};

inline LF_TLS FuseTinState FUSE_TIN;
inline LF_TLS FuseTransState FUSE_TRANS;

// Pure host eligibility predicates (unit-testable without GPU allocations).
inline bool eligibleBase(int cc, bool pair16, bool pairFp16, bool fp8Ok, bool f8mOn, bool emul,
                         bool pvOff, bool pvHold, bool smemOk, int C) {
  if (cc != 89 || !pair16 || pairFp16 || !fp8Ok || !f8mOn || emul || pvOff || pvHold || !smemOk) return false;
  return C == C_WIDTH;
}

inline bool eligibleTriOut(int cc, bool pair16, bool pairFp16, bool fp8Ok, bool f8mOn, bool emul,
                           bool pvOff, bool pvHold, bool smemOk, int C, bool t28, int L, int Lp) {
  if (!eligibleBase(cc, pair16, pairFp16, fp8Ok, f8mOn, emul, pvOff, pvHold, smemOk, C)) return false;
  if (!t28 || L <= 0 || Lp < L || (Lp & 15) != 0 || (size_t)Lp * (size_t)Lp > 0xffffffffu) return false;
  return true;
}

inline bool eligibleGrid(int cc, bool pair16, bool pairFp16, bool fp8Ok, bool f8mOn, bool emul,
                         bool pvOff, bool pvHold, bool smemOk, bool f8, bool hasMask, bool inPlace,
                         int C, int Wp, int Dp, int H, int L) {
  if (!eligibleBase(cc, pair16, pairFp16, fp8Ok, f8mOn, emul, pvOff, pvHold, smemOk, C)) return false;
  if (!f8 || hasMask || !inPlace || Wp != C_WIDTH || Dp != HEAD_DIM || H != HEADS) return false;
  if (L < 256 || (size_t)L * (size_t)L > 0xffffffffu) return false;
  const size_t perHead = ((size_t)L + 3u) / 4u;
  if (perHead * (size_t)HEADS > 65535u || (size_t)((L + 63) / 64) > 65535u) return false;
  return true;
}

inline bool eligibleOutTrans(bool gridOk, bool tr, bool fuseWant, bool smemOk, int transI, size_t rows) {
  return gridOk && tr && fuseWant && smemOk && transI == TRANS_I && rows > 0 && rows <= (size_t)INT_MAX;
}

// Primed once outside capture via warm(); never checks capturingNow() or roomFor().
inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int st = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (st < 0) {
    st = ready() ? 1 : 0;
    if (st && !ovf) {
      ovf = fl90::pvOvfDev();
      if (!ovf) st = 0;
    }
  }
  if (!st || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline void warm() {
  unsigned* ovf = nullptr;
  (void)ensureReady(ovf);
}

inline bool canArmFuseTin(int L, bool pair16, bool hasKeep, bool attnFirst) {
  const int np8 = (L + 15) / 16 * 16;
  return !hasKeep && !attnFirst &&
         eligibleTriOut(ccOf(), pair16, LF_PAIR_FP16 != 0, fp8Tensor(), f8m::on(), LF_FP8_EMULATE != 0,
                        fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, fitsSmem(SMEM_TRIOUT_TIN),
                        C_WIDTH, f8p::triIn8Applies(C_WIDTH), L, np8);
}

inline bool canArmFuseTrans(int L, bool pair16, bool hasKeep, int transI) {
  return !hasKeep && transI == TRANS_I && L >= 256 &&
         eligibleBase(ccOf(), pair16, LF_PAIR_FP16 != 0, fp8Tensor(), f8m::on(), LF_FP8_EMULATE != 0,
                      fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, fitsSmem(SMEM_GRID_OUT_TRANS), C_WIDTH);
}

// 1) Standalone 4-CTA/SM VST triangleOut (F8 gate, exact FP16 Wout).
inline bool runTriOut(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                      const half* Wout, const __nv_fp8_e4m3* t2, float* pair,
                      int L, int Lp, const float* ob, bool t28) {
  if (!eligibleTriOut(ccOf(), PAIR16, LF_PAIR_FP16 != 0, fp8Tensor(), f8m::on(), LF_FP8_EMULATE != 0,
                      fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, fitsSmem(SMEM_TRIOUT),
                      C_WIDTH, t28, L, Lp))
    return false;
  if (!prod || !cnScale || !cnOffset || !Wout || !t2 || !pair || !ob) return false;
  if ((((uintptr_t)prod | (uintptr_t)Wout | (uintptr_t)t2 | (uintptr_t)pair | (uintptr_t)ob) & 15u) != 0)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;

  fl90::PV_HACC_USED = true;
  launchTriOut(prod, cnScale, cnOffset, Wout, t2, reinterpret_cast<__nv_bfloat16*>(pair), L, Lp, ob, ovf, STREAM);
  return true;
}

// Pre-contraction check for fused Outgoing triangleOut + Incoming triIn8 (guarantees swapped TN never falls through).
inline bool canRunTriOutTin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                            const half* Wout, const float* ob, const __nv_fp8_e4m3* t2Out, float* pair,
                            __nv_fp8_e4m3* aIn, __nv_fp8_e4m3* bIn, __nv_fp8_e4m3* t2In,
                            int L, int Lp, bool t28) {
  if (!FUSE_TIN.want || FUSE_TIN.L != L || !t28) return false;
  if (!eligibleTriOut(ccOf(), PAIR16, LF_PAIR_FP16 != 0, fp8Tensor(), f8m::on(), LF_FP8_EMULATE != 0,
                      fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, fitsSmem(SMEM_TRIOUT_TIN),
                      C_WIDTH, t28, L, Lp))
    return false;
  if (!prod || !cnScale || !cnOffset || !Wout || !ob || !t2Out || !pair || !aIn || !bIn || !t2In) return false;
  if (!FUSE_TIN.inLnScale || !FUSE_TIN.inLnOffset || !FUSE_TIN.wtIn || !FUSE_TIN.biasIn) return false;
  if ((((uintptr_t)prod | (uintptr_t)Wout | (uintptr_t)ob | (uintptr_t)t2Out | (uintptr_t)pair |
        (uintptr_t)aIn | (uintptr_t)bIn | (uintptr_t)t2In) & 15u) != 0)
    return false;
  unsigned* ovf = nullptr;
  return ensureReady(ovf);
}

// 2) Fused Outgoing triangleOut (on swapped TN contraction prod^T) + Incoming triIn8.
// Writes t2In into the second half of ftri.t2 (offset cs8 * C_WIDTH bytes -> zero aliasing, zero extra VRAM).
inline bool runTriOutTin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                         const half* Wout, const float* ob, const __nv_fp8_e4m3* t2Out, float* pair,
                         __nv_fp8_e4m3* aIn, __nv_fp8_e4m3* bIn, __nv_fp8_e4m3* t2In,
                         int L, int Lp, size_t cs8, bool t28) {
  if (!canRunTriOutTin(prod, cnScale, cnOffset, Wout, ob, t2Out, pair, aIn, bIn, t2In, L, Lp, t28))
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;

  const f8m::W& wIn = f8p::triTiles8(FUSE_TIN.inKey, FUSE_TIN.wtIn, C_WIDTH);
  if (!wIn.wt || (((uintptr_t)wIn.wt) & 15u) != 0) return false;

  TriOutTinParams p{};
  p.prod       = prod;
  p.cnScale    = cnScale;
  p.cnOffset   = cnOffset;
  p.Wout       = Wout;
  p.ob         = ob;
  p.t2Out      = t2Out;
  p.pair       = reinterpret_cast<__nv_bfloat16*>(pair);
  p.mask       = FUSE_TIN.mask;
  p.inLnScale  = FUSE_TIN.inLnScale;
  p.inLnOffset = FUSE_TIN.inLnOffset;
  p.Wt8In      = wIn.wt;
  p.biasIn     = FUSE_TIN.biasIn;
  p.aIn        = aIn;
  p.bIn        = bIn;
  p.t2In       = t2In;
  p.alphaIn    = wIn.inv / XN_SCALE;
  p.L          = L;
  p.Lp         = Lp;
  p.ovf        = ovf;

  fl90::PV_HACC_USED = true;
  launchTriOutTin(p, STREAM);
  FUSE_TIN.done = true;
  FUSE_TIN.aIn  = aIn;
  FUSE_TIN.bIn  = bIn;
  FUSE_TIN.t2In = t2In;
  FUSE_TIN.np8  = Lp;
  FUSE_TIN.cs8  = cs8;
  return true;
}

// 3) Full Ada C=128 TriAttn pipeline: gridInAdaK (Q8+K8+Vt8+bias, NOGATE) -> flash8AdaK -> gridOutG(Trans)AdaK.
// Skips Pairformer fatt.qkvg allocation completely (stores K8 + contiguous Q8 inside existing fatt.kv8).
inline bool canUseGrid(bool f8, bool pair16, int C, int Wp, int Dp, bool hasMask, bool inPlace, int H, int L) {
  return eligibleGrid(ccOf(), pair16, LF_PAIR_FP16 != 0, fp8Tensor(), f8m::on(), LF_FP8_EMULATE != 0,
                      fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD,
                      fitsSmem(SMEM_GRID_OUT) && fitsSmem(SMEM_FLASH),
                      f8, hasMask, inPlace, C, Wp, Dp, H, L);
}

inline bool runGridAttn(const std::string& key, float* pair, const float* lnS, const float* lnO,
                        const AttnW& w, const float* ob, const half* Wb, half* bias,
                        int L, int H, int stride, bool tr, float scale) {
  if (!pair || !lnS || !lnO || !w.qkvg || !w.out || !Wb || !bias) return false;
  if (stride < L || (stride & 7) != 0) return false;
  if ((((uintptr_t)pair | (uintptr_t)lnS | (uintptr_t)lnO | (uintptr_t)w.out | (uintptr_t)bias) & 15u) != 0)
    return false;
  if (ob && (((uintptr_t)ob & 15u) != 0)) return false;
  const float* qbGate = w.qkvgBias ? (w.qkvgBias + 3 * C_WIDTH) : nullptr;
  if (qbGate && (((uintptr_t)qbGate & 15u) != 0)) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;

  const f8m::W& wq8 = f8m::weight(key + "/qkvg", w.qkvg, C_WIDTH, 4 * C_WIDTH);
  const f8m::W& wb8 = f8m::weight(key + "/feat2d", Wb, C_WIDTH, 16);
  if (!wq8.wt || !wb8.wt || (((uintptr_t)wq8.wt | (uintptr_t)wb8.wt) & 15u) != 0) return false;

  const size_t pairs = (size_t)L * (size_t)L;
  const int NK = (L + 63) / 64 * 64;

  // Decide fused Ending Out+Gate+PairTransition upfront before launching kernels.
  const f8m::W* w1 = nullptr;
  const f8m::W* w2 = nullptr;
  bool fuseTrans = false;
  if (eligibleOutTrans(true, tr, FUSE_TRANS.want, fitsSmem(SMEM_GRID_OUT_TRANS), FUSE_TRANS.I, pairs) &&
      FUSE_TRANS.lnScale && FUSE_TRANS.lnOffset && FUSE_TRANS.W1 && FUSE_TRANS.W2 &&
      FUSE_TRANS.b1 && FUSE_TRANS.b2 &&
      ((((uintptr_t)FUSE_TRANS.lnScale | (uintptr_t)FUSE_TRANS.lnOffset |
         (uintptr_t)FUSE_TRANS.b1 | (uintptr_t)FUSE_TRANS.b2) & 15u) == 0)) {
    w1 = &f8m::weight(FUSE_TRANS.key + "/w1", FUSE_TRANS.W1, C_WIDTH, TRANS_I);
    w2 = &f8m::weight(FUSE_TRANS.key + "/w2", FUSE_TRANS.W2, TRANS_I, C_WIDTH);
    if (w1->wt && w2->wt && ((((uintptr_t)w1->wt | (uintptr_t)w2->wt) & 15u) == 0))
      fuseTrans = true;
  }

  // Reuse fatt.kv8 (K8 + contiguous Q8), attn.vt8, and fatt.o — completely skips fatt.qkvg!
  uint8_t* kv8 = scratch<uint8_t>("fatt.kv8", pairs * 2u * (size_t)C_WIDTH);
  uint8_t* vt8 = scratch<uint8_t>("attn.vt8", (size_t)L * (size_t)C_WIDTH * (size_t)NK);
  half*    o   = scratch<half>("fatt.o", pairs * (size_t)C_WIDTH);
  if ((((uintptr_t)kv8 | (uintptr_t)vt8 | (uintptr_t)o) & 15u) != 0) return false;
  uint8_t* k8 = kv8;
  uint8_t* q8 = kv8 + pairs * (size_t)C_WIDTH;

  const float alphaQ = wq8.inv / XN_SCALE;
  const float alphaB = wb8.inv / XN_SCALE;
  const float q8s    = scale * 1.4426950408889634f;
  const int sw       = (L >= 3500) ? 4 : 0;

  fl90::PV_HACC_USED = true;
  launchGridIn(reinterpret_cast<const __nv_bfloat16*>(pair), lnS, lnO, wq8.wt, alphaQ,
               q8, k8, vt8, L, 0, L, tr, wb8.wt, alphaB, bias, H, stride, tr, q8s, ovf, STREAM);
  launchFlash(q8, k8, vt8, bias, stride, o, L, NK, H, (size_t)L, sw, ovf, STREAM);

  const __nv_fp8_e4m3* wg8 = wq8.wt + (size_t)384 * (size_t)C_WIDTH;
  if (fuseTrans) {
    OutTransParams tp{};
    tp.gathered   = o;
    tp.Wout       = w.out;
    tp.Wg8        = wg8;
    tp.lnScale    = lnS;
    tp.lnOffset   = lnO;
    tp.qb         = qbGate;
    tp.ob         = ob;
    tp.pair       = reinterpret_cast<__nv_bfloat16*>(pair);
    tp.trLnScale  = FUSE_TRANS.lnScale;
    tp.trLnOffset = FUSE_TRANS.lnOffset;
    tp.W1t        = w1->wt;
    tp.W2t        = w2->wt;
    tp.b1         = FUSE_TRANS.b1;
    tp.b2         = FUSE_TRANS.b2;
    tp.alphaG     = alphaQ;
    tp.s1         = w1->inv / XN_SCALE;
    tp.s2         = w2->inv / MID_SCALE;
    tp.n          = L;
    tp.q0         = 0;
    tp.rows       = pairs;
    tp.ovf        = ovf;
    launchGridOutGTrans(tp, STREAM);
    FUSE_TRANS.doneRows = pairs;
    return true;
  }

  launchGridOutG(o, w.out, wg8, alphaQ, lnS, lnO, qbGate, ob,
                 reinterpret_cast<__nv_bfloat16*>(pair), L, 0, pairs, tr, ovf, STREAM);
  return true;
}

}  // namespace af2_pair_ada
#endif
