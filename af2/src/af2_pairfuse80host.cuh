// af2_pairfuse80host.cuh - Host handoff state and launch wrappers for non-Hopper C=128 cross-module
// pairformer fusion in cf-af2 (included by af2/src/evoformer.cuh).
#pragma once
#include "af2_pairfuse80.h"
#if LF_AF2_PAIRFUSE80_EXT
#include <map>
#endif

namespace af2pf80 {

struct FuseTinState {
  bool want = false, done = false;
  const float* mask = nullptr;
  const float* inLnScale = nullptr;
  const float* inLnOffset = nullptr;
  const half* WtIn = nullptr;
  const float* biasIn = nullptr;
  __nv_bfloat16* a = nullptr;
  __nv_bfloat16* b = nullptr;
  half* t2 = nullptr;
  int n = 0, np = 0;
  size_t cs = 0;
};

struct FuseGinState {
  bool want = false, done = false;
  const float* gLnScale = nullptr;
  const float* gLnOffset = nullptr;
  const half* Wq = nullptr;
  const half* Wb = nullptr;
  const float* qb = nullptr;
  half* out = nullptr;
  half* bias = nullptr;
  int n = 0, heads = 0, stride = 0;
};

struct FuseGoutGinState {
  bool want = false, done = false, swapBias = false;
  const float* gLnScale = nullptr;
  const float* gLnOffset = nullptr;
  const half* WqCol = nullptr;
  const half* WbCol = nullptr;
  const float* qbCol = nullptr;
  half* out = nullptr;
  half* bias = nullptr;
  int n = 0, heads = 0, stride = 0;
};

struct FuseTransState {
  bool want = false;
  size_t doneRows = 0;
  const float* lnScale = nullptr;
  const float* lnOffset = nullptr;
  const half* W1 = nullptr;
  const float* b1 = nullptr;
  const half* W2 = nullptr;
  const float* b2 = nullptr;
  int I = 0;
};

inline LF_TLS FuseTinState FUSE_TIN;
inline LF_TLS FuseGinState FUSE_GIN;
inline LF_TLS FuseGoutGinState FUSE_GOUT_GIN;
inline LF_TLS FuseTransState FUSE_TRANS;

#ifndef LF_AF2_PAIRFUSE80_SM89_GIN
#define LF_AF2_PAIRFUSE80_SM89_GIN 0
#endif

inline bool isAmpere() {
  const int cc = ccOf();
  return cc == 80 || cc == 86 || cc == 87;
}

inline bool ensureReady(int bridge = 0) {
#if LF_AF2_PAIRFUSE80
#if LF_AF2_PAIRFUSE80_EXT
  // ccOf() and the surrounding dispatchers assume one architecture per process.
  // Never reuse another device's positive probe, even for the same cc.
  struct State { int base = -1, extra = 0; };
  static LF_TLS std::map<int, State> devices;
  int dev;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  State& state = devices[dev];
  int& st = state.base;
#else
  static LF_TLS int st = -1;
#endif
  if (st < 0) {
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(STREAM, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone)
      return false;
#if LF_AF2_PAIRFUSE80_EXT
    int major, minor;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
    const int cc = major * 10 + minor;
    if (cc != ccOf()) return false;
#endif
    st = ready() ? 1 : 0;
#if LF_AF2_PAIRFUSE80_EXT
    const int requested = cc == 89 ? (LF_AF2_PAIRFUSE80_EXT) & 7 :
                          (cc == 120 || cc == 121) ? (LF_AF2_PAIRFUSE80_EXT) >> 3 : 0;
    if (st && requested && proc().noFp8 && !proc().f32)
      state.extra = readyExtensions(cc, requested);
#endif
  }
  if (st != 1) return false;
  if (!bridge || isAmpere()) return true;
  // A requested extension must pass its own native-code and retry gates,
  // even if this build also enables the older Ada Tout -> Gin switch.
  if (bridge == 1 && LF_AF2_PAIRFUSE80_SM89_GIN && !((LF_AF2_PAIRFUSE80_EXT) & 1) && ccOf() == 89) return true;
#if LF_AF2_PAIRFUSE80_EXT
  // Keep the retry and held-precision passes on their original path.
  return (state.extra & bridge) && FAST && proc().noFp8 && !proc().f32 && !fp8Tensor() && !fp8Attn() &&
         !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#else
  return false;
#endif
#else
  return false;
#endif
}

inline bool on(int bridge = 0) {
#if LF_AF2_PAIRFUSE80 && !LF_REG_STAGES
  const int cc = ccOf();
  return !LF_PAIR_FP16 && !hopperKernels() && bf16Kernels() &&
         (cc == 80 || cc == 86 || cc == 87 || cc == 89 || cc == 120 || cc == 121) &&
         ensureReady(bridge);
#else
  return false;
#endif
}

inline bool onToutTin()   { return on(); }
inline bool onToutGin()   { return on(1); }
inline bool onGoutGin()   { return on(2); }
inline bool onGoutTrans() { return on(4); }

inline bool runToutTin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                       const half* Wout, const float* obOut, half* t2, float* pair,
                       __nv_bfloat16* aIn, __nv_bfloat16* bIn, int n, int np, size_t cs) {
#if LF_AF2_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_TIN.want || !PAIR16 || !on() || !fitsSmem(SMEM_TOUT_TIN) || FUSE_TIN.n != n) return false;
  const half* woutt = triangleOutTiles(Wout, 128, 32);
  launchToutTin(prod, cnScale, cnOffset, woutt, obOut, t2, pair, FUSE_TIN.mask,
                FUSE_TIN.inLnScale, FUSE_TIN.inLnOffset, FUSE_TIN.WtIn, FUSE_TIN.biasIn,
                aIn, bIn, n, np, cs, STREAM);
  CK(cudaGetLastError());
  FUSE_TIN.done = true;
  FUSE_TIN.a = aIn;
  FUSE_TIN.b = bIn;
  FUSE_TIN.t2 = t2;
  FUSE_TIN.np = np;
  FUSE_TIN.cs = cs;
  return true;
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)obOut; (void)t2; (void)pair;
  (void)aIn; (void)bIn; (void)n; (void)np; (void)cs;
  return false;
#endif
}

inline bool runToutGin(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                       const half* Wout, const float* obOut, const half* t2In, float* pair,
                       int n, int np, size_t cs) {
#if LF_AF2_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_GIN.want || !PAIR16 || !onToutGin() || !fitsSmem(SMEM_TOUT_GIN) || FUSE_GIN.n != n) return false;
#if LF_AF2_PAIRFUSE80_EXT
  // If startup could not probe, later success cannot retroactively protect live scratch.
  if (!nested("ftri.", "fatt.") || !nested("ftri.", "fbias.")) return false;
#endif
  const half* woutt = triangleOutTiles(Wout, 128, 32);
  // Allocate after triContractBf16 finishes (ftriab.abf/bbf are dead, ftri.pbf/t2 nested-protected)
  // so fatt.qkvg reuses the dead ftriab.abf shared slot with ~0 MiB extra peak VRAM.
  half* bias = scratch<half>("fbias.bias", (size_t)FUSE_GIN.heads * n * FUSE_GIN.stride);
  half* qkvg = scratch<half>("fatt.qkvg", ((size_t)n * n + 128) * 4 * 128);
  FUSE_GIN.bias = bias;
  FUSE_GIN.out = qkvg;
  launchToutGin(prod, cnScale, cnOffset, woutt, obOut, t2In, pair,
                FUSE_GIN.gLnScale, FUSE_GIN.gLnOffset, FUSE_GIN.Wq, FUSE_GIN.Wb, FUSE_GIN.qb,
                qkvg, bias, n, np, cs, FUSE_GIN.heads, FUSE_GIN.stride, STREAM);
  CK(cudaGetLastError());
  FUSE_GIN.done = true;
  return true;
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout; (void)obOut; (void)t2In; (void)pair;
  (void)n; (void)np; (void)cs;
  return false;
#endif
}

inline bool runGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow, float* pair,
                       half* qkvgCol, half* biasCol, int n, int heads, int stride) {
#if LF_AF2_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_GOUT_GIN.want || !PAIR16 || !onGoutGin() || !fitsSmem(SMEM_GOUT_GIN) || FUSE_GOUT_GIN.n != n) return false;
  launchGoutGin(gatheredRow, WoutRow, obRow, pair,
                FUSE_GOUT_GIN.gLnScale, FUSE_GOUT_GIN.gLnOffset,
                FUSE_GOUT_GIN.WqCol, FUSE_GOUT_GIN.WbCol, FUSE_GOUT_GIN.qbCol,
                qkvgCol, biasCol, n, heads, stride, FUSE_GOUT_GIN.swapBias, STREAM);
  CK(cudaGetLastError());
  FUSE_GOUT_GIN.done = true;
  FUSE_GOUT_GIN.out = qkvgCol;
  FUSE_GOUT_GIN.bias = biasCol;
  FUSE_GOUT_GIN.heads = heads;
  FUSE_GOUT_GIN.stride = stride;
  return true;
#else
  (void)gatheredRow; (void)WoutRow; (void)obRow; (void)pair;
  (void)qkvgCol; (void)biasCol; (void)n; (void)heads; (void)stride;
  return false;
#endif
}

template <class MakeW1t>
inline bool runGoutTrans(const half* gathered, const half* Wout, const float* ob, float* pair,
                         MakeW1t&& makeW1t, int n, size_t r0Chunk, size_t rowsChunk) {
#if LF_AF2_PAIRFUSE80 && !LF_REG_STAGES
  if (!FUSE_TRANS.want || !PAIR16 || !onGoutTrans() || !fitsSmem(SMEM_GOUT_TRANS)) return false;
  const half* W1t = makeW1t();
  launchGoutTrans(gathered, Wout, ob, pair,
                  FUSE_TRANS.lnScale, FUSE_TRANS.lnOffset,
                  W1t, FUSE_TRANS.b1, FUSE_TRANS.W2, FUSE_TRANS.b2,
                  n, r0Chunk, rowsChunk, FUSE_TRANS.I, STREAM);
  CK(cudaGetLastError());
  FUSE_TRANS.doneRows += rowsChunk * (size_t)n;
  return true;
#else
  (void)gathered; (void)Wout; (void)ob; (void)pair; (void)makeW1t;
  (void)n; (void)r0Chunk; (void)rowsChunk;
  return false;
#endif
}

}  // namespace af2pf80
