// pair_mla_host.cuh - Host dispatch & persistent workspace for LF_PAIR_MLA (included in pairtrack.cuh when LF_PAIR_MLA=1).
#pragma once
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
#include "pair_mla.h"

namespace pair_mla {

// One allocation keeps the eleven regions alive for exactly the same lifetime.
// Each region's size is a multiple of 256 bytes with the fixed MLA dimensions.
struct DeviceStorage {
  float u[N_SAMP * C_PAIR], sum[SAMP_CTAS * C_PAIR];
  float raw[C_PAIR * C_PAIR], dir[2 * C_PAIR * C_PAIR];
  float w[2 * C_PAIR * 256], gw[2 * C_PAIR * 256];
  float gqk[16 * 32 * 32], tqk[16 * 32 * 16], out[2 * C_PAIR * 128];
  half row[C_PAIR * NQ_MLA], col[C_PAIR * NQ_MLA];
};

struct HostState {
  Workspace ws;
  DeviceStorage* storage = nullptr;
  bool declined = false;
  bool hooked = false;
  int ready = -1;            // bit 0: 16-bit, bit 1: 8-bit sm_89
  int pass = -1;
  int blockIdx = -1;
  bool armed = false;        // true for current block iff solved fresh on STREAM
  bool is8bit = false;       // true -> 8-bit sm_89 path, false -> 16-bit path
  int armedN = 0;
  unsigned* ovf = nullptr;
};

inline LF_TLS HostState STATE;

inline bool ensureAllocated(bool f8) {
  HostState& s = STATE;
  const int bit = f8 ? 2 : 1;
  // A later block may be the first eligible one. Never probe or allocate in a graph.
  if (s.storage) return s.ovf && (s.ready & bit);
  if (s.declined || capturingNow()) return false;
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] {
      HostState& st = STATE;
      if (st.storage) CK(cudaFreeAsync(st.storage, STREAM));
      st = HostState{};
      st.hooked = true;
    });
    s.hooked = true;
  }
  if (s.ready < 0) s.ready = readyMask(ccOf());
  if (!(s.ready & bit)) return false;
  if (!s.ovf) s.ovf = fl90::pvOvfDev();
  if (!s.ovf) return false;
  DeviceStorage* d = nullptr;
  const cudaError_t status = keptMalloc(&d, sizeof(DeviceStorage));
  if (status == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    s.declined = true;  // Use ordinary attention for this fold.
    return false;
  }
  CK(status);
  s.storage = d;
  s.ws = Workspace{d->u, d->sum, d->raw, d->dir, d->w, d->gw,
                   d->gqk, d->tqk, d->out, d->row, d->col};
  return true;
}

// Pass zero prepares the workspace in maybeSolve, after the normal dispatch checks.
inline void beginBlock(int pass, int blockIdx) {
  HostState& s = STATE;
  s.pass = pass;
  s.blockIdx = blockIdx;
  s.armed = false;
  s.is8bit = false;
  s.armedN = 0;
  if (pass == 0 && blockIdx == BLOCK_START) s.declined = false;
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
  if (s.pass < 0 || s.blockIdx < BLOCK_START || s.blockIdx >= BLOCK_END) return;
  if (!PAIR16 || LF_PAIR_FP16 || C != C_PAIR || hasMask || hasRawBias || isSharded || hasResidualInto) return;
  if (!lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return;
  if (s.pass < PASS_MIN && s.storage) return;
  if (ccOf() != 89) return;
  const bool f8 = fp8Attn();
  if (f8) {
    if (!LF_GRID_VT16 || n < MIN_L8 || gemm16Sms() < 140 /* an L40S; no RTX 4090 has timed it */) return;
    if (!fitsSmem(SMEM_FLASH8_DQK16) || !fitsSmem(SMEM_GRIDIN_MLA)) return;
  } else {
    if (n < MIN_L16 || !flash2RA16() || !haccAllowed()) return;
    if (!fitsSmem(SMEM_GRIDIN_MLA) || !fitsSmem(SMEM_FG2R_DQK16)) return;
  }
  if (shortPair((size_t)n * n, C)) return;

  const std::string p1 = pre + ".pairAttention1", p2 = pre + ".pairAttention2";
  if (!M.has(p1 + ".heads") || !M.has(p2 + ".heads") ||
      !M.has(p1 + ".dimension") || !M.has(p2 + ".dimension")) return;
  if (isDeadGridAttention(p1) || isDeadGridAttention(p2)) return;
  const int heads = (int)M.meta(p1 + ".heads"), D = (int)M.meta(p1 + ".dimension");
  if (heads != 4 || D != 32 || (int)M.meta(p2 + ".heads") != 4 || (int)M.meta(p2 + ".dimension") != 32) return;
  if (hasW(p1 + ".gatingQueryBias") || hasW(p2 + ".gatingQueryBias")) return;

  if (!ensureAllocated(f8) || s.pass < PASS_MIN) return;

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
