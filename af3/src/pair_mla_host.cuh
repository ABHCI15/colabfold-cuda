// pair_mla_host.cuh - Host dispatch & persistent workspace for LF_PAIR_MLA (included in pairtrack.cuh when LF_PAIR_MLA=1).
#pragma once
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
#include "pair_mla.h"

namespace pair_mla {

struct HostState {
  Workspace ws;
  bool allocated = false;
  bool hooked = false;
  int ready = -1;            // bit 0: 16-bit, bit 1: 8-bit sm_89
  int pass = -1;
  int blockIdx = -1;
  bool armed = false;        // true for current block iff solved fresh on STREAM
  bool is8bit = false;       // true -> 8-bit sm_89 path, false -> 16-bit path
  int armedN = 0;
  unsigned* ovf = nullptr;
};

inline int runtimeMode() {
  static const int m = [] {
    const char* e = getenv("AF3_PAIR_MLA");
    return e ? atoi(e) : 1;
  }();
  return m;
}
inline LF_TLS HostState STATE;

inline void ensureAllocated() {
  HostState& s = STATE;
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] {
      HostState& st = STATE;
      if (st.allocated) {
        auto rel = [](auto*& p) { if (p) { CK(cudaFreeAsync(p, STREAM)); p = nullptr; } };
        rel(st.ws.dU); rel(st.ws.dSum); rel(st.ws.dGraw); rel(st.ws.dGdir);
        rel(st.ws.dW); rel(st.ws.dGW); rel(st.ws.dGqk); rel(st.ws.dTqk);
        rel(st.ws.dWout); rel(st.ws.dWmlaRow); rel(st.ws.dWmlaCol);
        st.allocated = false;
      }
      st.ready = -1; st.ovf = nullptr; st.armed = false;
    });
    s.hooked = true;
  }
  if (!s.allocated) {
    CK(keptMalloc(&s.ws.dU,       (size_t)N_SAMP * C_PAIR * sizeof(float)));
    CK(keptMalloc(&s.ws.dSum,     (size_t)SAMP_CTAS * C_PAIR * sizeof(float)));
    CK(keptMalloc(&s.ws.dGraw,    (size_t)C_PAIR * C_PAIR * sizeof(float)));
    CK(keptMalloc(&s.ws.dGdir,    (size_t)2 * C_PAIR * C_PAIR * sizeof(float)));
    CK(keptMalloc(&s.ws.dW,       (size_t)2 * C_PAIR * 256 * sizeof(float)));
    CK(keptMalloc(&s.ws.dGW,      (size_t)2 * C_PAIR * 256 * sizeof(float)));
    CK(keptMalloc(&s.ws.dGqk,     (size_t)16 * 32 * 32 * sizeof(float)));
    CK(keptMalloc(&s.ws.dTqk,     (size_t)16 * 32 * 16 * sizeof(float)));
    CK(keptMalloc(&s.ws.dWout,    (size_t)2 * C_PAIR * 128 * sizeof(float)));
    CK(keptMalloc(&s.ws.dWmlaRow, (size_t)C_PAIR * NQ_MLA * sizeof(half)));
    CK(keptMalloc(&s.ws.dWmlaCol, (size_t)C_PAIR * NQ_MLA * sizeof(half)));
    s.allocated = true;
  }
  if (s.ready < 0 && !capturingNow()) {
    s.ready = readyMask(ccOf());
  }
  if (!s.ovf && !capturingNow()) {
    s.ovf = fl90::pvOvfDev();
  }
}

// Called around pairformerBlockAt in trunk.cuh. Pre-warms attributes & fixed ~3.5 MB workspace on pass 0 (eager!)
// so pass >= 1 CUDA Graph capture never allocates or calls cudaFuncSetAttribute.
inline void beginBlock(int pass, int blockIdx, int n) {
  HostState& s = STATE;
  s.pass = pass;
  s.blockIdx = blockIdx;
  s.armed = false;
  s.is8bit = false;
  s.armedN = 0;
  if (pass == 0 && blockIdx == BLOCK_START && (n >= MIN_L16 || n >= MIN_L8) &&
      lfmath::allowApprox() && !capturingNow()) {
    ensureAllocated();
  }
}

inline void endBlock() {
  HostState& s = STATE;
  s.pass = -1;
  s.blockIdx = -1;
  s.armed = false;
  s.is8bit = false;
  s.armedN = 0;
}

// Called inside pairUpdates<half> right after tri.out and BEFORE pairfuse80::FUSE_GIN arms & tri.in runs.
// Solves fresh per-block/pass D_QK=16 weights for BOTH row and col directions on STREAM.
inline void maybeSolve(const float* pair, int n, int C, const std::string& pre,
                       bool hasMask, bool hasRawBias, bool isSharded, bool hasResidualInto) {
  HostState& s = STATE;
  s.armed = false;
  s.is8bit = false;
  s.armedN = 0;
  if (runtimeMode() == 0) return;
  if (s.pass < PASS_MIN || s.blockIdx < BLOCK_START || s.blockIdx >= BLOCK_END) return;
  if (!PAIR16 || LF_PAIR_FP16 || C != C_PAIR || hasMask || hasRawBias || isSharded || hasResidualInto) return;
  if (!lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return;
  const std::string p1 = pre + ".pairAttention1", p2 = pre + ".pairAttention2";
  if (!M.has(p1 + ".heads") || !M.has(p2 + ".heads")) return;
  if (isDeadGridAttention(p1) || isDeadGridAttention(p2)) return;
  const int heads = (int)M.meta(p1 + ".heads"), D = (int)M.meta(p1 + ".dimension");
  if (heads != 4 || D != 32 || (int)M.meta(p2 + ".heads") != 4 || (int)M.meta(p2 + ".dimension") != 32) return;
  if (hasW(p1 + ".gatingQueryBias") || hasW(p2 + ".gatingQueryBias")) return;

  const bool f8 = fp8Attn();
  const int cc = ccOf();
  if (cc != 89) return;
  if (f8) {
    if (n < MIN_L8 || gemm16Sms() < LF_FLASH8_ADA_BFW_SMS) return;
    if (!fitsSmem(SMEM_FLASH8_DQK16) || !fitsSmem(SMEM_GRIDIN_MLA)) return;
  } else {
    if (n < MIN_L16 || !flash2RA16() || !haccAllowed()) return;
    if (!fitsSmem(SMEM_GRIDIN_MLA) || !fitsSmem(SMEM_FG2R_DQK16)) return;
  }

  ensureAllocated();
  if (s.ready < 0) return;
  if (f8 && !(s.ready & 2)) return;
  if (!f8 && !(s.ready & 1)) return;
  if (!s.ovf) return;

  const std::string q1 = qkvgWeight(p1, C, 128, true);
  const std::string q2 = qkvgWeight(p2, C, 128, true);
  const half* w1 = Wh(q1);
  const half* w2 = Wh(q2);
  const float *g1 = W(p1 + ".actNormScale"), *b1 = W(p1 + ".actNormOffset");
  const float *g2 = W(p2 + ".actNormScale"), *b2 = W(p2 + ".actNormOffset");
  if (!w1 || !w2 || !g1 || !b1 || !g2 || !b2) return;

  if (!solveBlock(s.ws, H, STREAM, reinterpret_cast<const __nv_bfloat16*>(pair), n, g1, b1, w1, g2, b2, w2)) return;
  if (cudaGetLastError() != cudaSuccess) return;
  static LF_TLS int loggedN = -1;
  static LF_TLS bool logged8 = false;
  if (loggedN != n || logged8 != f8) {
    fprintf(stderr, "[PAIR_MLA] active: %s n=%d (min_n=%d, blocks %d..%d, pass>=%d, D_QK=%d, D_V=%d; opt-out AF3_PAIR_MLA=0)\n",
            f8 ? "8-bit" : "16-bit", n, f8 ? MIN_L8 : MIN_L16, BLOCK_START, BLOCK_END - 1, PASS_MIN, DQK, DV);
    loggedN = n; logged8 = f8;
  }
  s.armed = true;
  s.is8bit = f8;
  s.armedN = n;
}

inline bool active16(int n) { return STATE.armed && !STATE.is8bit && STATE.armedN == n; }
inline bool active8(int n)  { return STATE.armed &&  STATE.is8bit && STATE.armedN == n; }
inline const half* wFor(bool tr) { return tr ? STATE.ws.dWmlaCol : STATE.ws.dWmlaRow; }
inline unsigned* ovfDev() { return STATE.ovf; }

}  // namespace pair_mla
#endif
