// sparsegrid80_d64.cuh - True-Softmax Sub-128 Adaptive-K Sparse Grid Attention for D=64 (sm_80 / sm_86).
//
// Standalone translation unit (sparsegrid80_d64_tu.cu), gated strictly behind compile-time
// LF_SPARSE_GRID80_D64 (default 0: compiled out, 0-byte SASS diff on all existing TUs).
//
// Targets Chai-1 (D=64, H=4, C=256) and general D=64, H in [4..16] pair attention under --approx
// on Ampere (sm_80 A100/A30 and sm_86 RTX 30), while leaving Hopper (sm_90a #1339), Ada, Blackwell,
// and T4 (sm_75) completely untouched.
//
// Features:
//   - 100% PLUMB-legal under --approx: fresh selector on EVERY call, ZERO cross-recycle or
//     cross-step mask reuse, real keys only (no super-keys / synthetic keys).
//   - 5-tier real-key budget per (g, h, qb): K in {64, 128, 192, 256, DENSE}
//     (BlkCnt in {8, 16, 24, 32, 0}, consumed in BK_SLAB=32 double-buffered slabs).
//   - 0 B static SMEM consumer (36,864 B dyn + 0 B static + 1,024 B reserve = 37,888 B ->
//     4 CTAs/SM = 16 warps/SM on 164 KiB sm_80 A100/A30 and 2 CTAs/SM on 100 KiB sm_86!).
//   - True-Softmax HMMA.16816.F32 sampled-query selector across ALL 8 rows in RB=8 (zero
//     skipped odd rows or single-atom ligand rows!), combining normalized probabilities cleanly
//     before thresholding, plus exact worst-row retained-mass floor + optional diag/tail pinning.
//   - Strict PLUMB Rule #1 non-finite propagation: bitwise FP16 NaN/Inf check on EVERY Q, K, V,
//     and bias element forces exact DENSE fallback + NaN propagation + pvOvf flag.
//   - Zero-graph-break lastPass tighter floor via persistent 48-byte flat POD device D64Config
//     updated with cudaMemcpyAsync between trunkGraph replays.
//
// Compile-time switches (pass via build.sh --define=NAME=VALUE):
//   LF_SPARSE_GRID80_D64                 : 1 enables Chai-1 D=64 adaptive sparse (2 = all D=64 models; default 0)
//   LF_SPARSE_GRID80_D64_SM86            : 1 also enables sm_86 (RTX 30) alongside sm_80 (default 1)
//   LF_SPARSE_GRID80_D64_MIN_N           : minimum sequence length N to activate (default 600)
//   LF_SPARSE_GRID80_D64_SKIP_BLOCKS     : leading blocks kept dense per stack (default 2)
//   LF_SPARSE_GRID80_D64_PAIRFORMER_ONLY : 1 restricts to trunk.pairformerBlocks.<k> only (default 0)
//   LF_SPARSE_GRID80_D64_SKIP_CONF       : 1 keeps confidence.*/ddeConfidence.* blocks dense (default 0)
//   LF_SPARSE_GRID80_D64_HYB_EXP         : HFMA2 minimax exp2 offload: 0=off, 1=25%, 2=50% (default 2)
//   LF_SPARSE_GRID80_D64_THR64           : group-mean mass floor [0..1000] for K=64  (default 720, cal70)
//   LF_SPARSE_GRID80_D64_THR128          : group-mean mass floor [0..1000] for K=128 (default 740, cal70)
//   LF_SPARSE_GRID80_D64_THR192          : group-mean mass floor [0..1000] for K=192 (default 780, cal70)
//   LF_SPARSE_GRID80_D64_THR_DENSE       : K=256 floor [0..1000] below which -> DENSE (default 500, cal70)
//   LF_SPARSE_GRID80_D64_WORST64         : worst-row min mass [0..1000] for K=64  (default 580, cal70)
//   LF_SPARSE_GRID80_D64_WORST128        : worst-row min mass [0..1000] for K=128 (default 600, cal70)
//   LF_SPARSE_GRID80_D64_WORST192        : worst-row min mass [0..1000] for K=192 (default 650, cal70)
//   LF_SPARSE_GRID80_D64_WORST_DENSE     : worst-row min mass [0..1000] for K=256 -> DENSE (default 350, cal70)
//   LF_SPARSE_GRID80_D64_PEAK_GAP        : max unselected single-query bias prob (0..1000] (default 400, cal70)
//   LF_SPARSE_GRID80_D64_PIN_DIAG        : 1 pins query-block diagonal BK=8 blocks (default 1)
//   LF_SPARSE_GRID80_D64_PIN_TAIL        : 1 pins final tail BK=8 block nkBlk-1 (default 1)
//   LF_SPARSE_GRID80_D64_LAST_MIN_K      : min K on lastPass in {0=DENSE,64,128,192,256} (default 64, cal70)
//   LF_SPARSE_GRID80_D64_LAST_BUMP       : +permille mass bump on lastPass [0..300] (default 50)
//   LF_SPARSE_GRID80_D64_HIST            : 1 prints 5-tier (K64..DENSE) histogram at exit (default 0)
#pragma once

#ifndef LF_SPARSE_GRID80_D64
#define LF_SPARSE_GRID80_D64 0
#endif

#if LF_SPARSE_GRID80_D64

#ifndef LF_SPARSE_GRID80_D64_SM86
#define LF_SPARSE_GRID80_D64_SM86 1
#endif
#ifndef LF_SPARSE_GRID80_D64_MIN_N
#define LF_SPARSE_GRID80_D64_MIN_N 600
#endif
#ifndef LF_SPARSE_GRID80_D64_SKIP_BLOCKS
#define LF_SPARSE_GRID80_D64_SKIP_BLOCKS 2
#endif
#ifndef LF_SPARSE_GRID80_D64_PAIRFORMER_ONLY
#define LF_SPARSE_GRID80_D64_PAIRFORMER_ONLY 0
#endif
#ifndef LF_SPARSE_GRID80_D64_SKIP_CONF
#define LF_SPARSE_GRID80_D64_SKIP_CONF 0
#endif
#ifndef LF_SPARSE_GRID80_D64_HYB_EXP
#define LF_SPARSE_GRID80_D64_HYB_EXP 2
#endif
#ifndef LF_SPARSE_GRID80_D64_THR64
#define LF_SPARSE_GRID80_D64_THR64 720
#endif
#ifndef LF_SPARSE_GRID80_D64_THR128
#define LF_SPARSE_GRID80_D64_THR128 740
#endif
#ifndef LF_SPARSE_GRID80_D64_THR192
#define LF_SPARSE_GRID80_D64_THR192 780
#endif
#ifndef LF_SPARSE_GRID80_D64_THR_DENSE
#define LF_SPARSE_GRID80_D64_THR_DENSE 500
#endif
#ifndef LF_SPARSE_GRID80_D64_WORST64
#define LF_SPARSE_GRID80_D64_WORST64 580
#endif
#ifndef LF_SPARSE_GRID80_D64_WORST128
#define LF_SPARSE_GRID80_D64_WORST128 600
#endif
#ifndef LF_SPARSE_GRID80_D64_WORST192
#define LF_SPARSE_GRID80_D64_WORST192 650
#endif
#ifndef LF_SPARSE_GRID80_D64_WORST_DENSE
#define LF_SPARSE_GRID80_D64_WORST_DENSE 350
#endif
#ifndef LF_SPARSE_GRID80_D64_PEAK_GAP
#define LF_SPARSE_GRID80_D64_PEAK_GAP 400
#endif
#ifndef LF_SPARSE_GRID80_D64_PIN_DIAG
#define LF_SPARSE_GRID80_D64_PIN_DIAG 1
#endif
#ifndef LF_SPARSE_GRID80_D64_PIN_TAIL
#define LF_SPARSE_GRID80_D64_PIN_TAIL 1
#endif
#ifndef LF_SPARSE_GRID80_D64_LAST_MIN_K
#define LF_SPARSE_GRID80_D64_LAST_MIN_K 64
#endif
#ifndef LF_SPARSE_GRID80_D64_LAST_BUMP
#define LF_SPARSE_GRID80_D64_LAST_BUMP 50
#endif
#ifndef LF_SPARSE_GRID80_D64_HIST
#define LF_SPARSE_GRID80_D64_HIST 0
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sparsegrid80_d64 {

constexpr int D64_QB = 32;
constexpr int D64_BK = 8;
constexpr int D64_RB = 8;
constexpr int D64_D  = 64;
constexpr int D64_BK_SLAB = 32;                      // 4 BK=8 blocks per double-buffered slab
constexpr int D64_MAX_NK_BLK = 512;                  // supports up to N = 4096 tokens
constexpr int D64_K_MIN = 64;
constexpr int D64_K_MAX = 256;
constexpr int D64_MAX_NK_KEEP = D64_K_MAX / D64_BK;  // 32 blocks (8 slabs of 32 real keys; 0 = dense)
// 2 x (RR=2 x 2(KV) x 32 x 64 x 2B + 32 x 32 x 2B) = 2 x (16,384 + 2,048) = 36,864 B.
// With 0 B static SMEM + 1,024 B reserve = 37,888 B -> 4 CTAs/SM on 164 KiB sm_80, 2 CTAs/SM on 100 KiB sm_86.
constexpr size_t D64_SMEM_BYTES = 36864;

static_assert(LF_SPARSE_GRID80_D64_HYB_EXP >= 0 && LF_SPARSE_GRID80_D64_HYB_EXP <= 2,
              "LF_SPARSE_GRID80_D64_HYB_EXP must be 0, 1, or 2");
static_assert(LF_SPARSE_GRID80_D64_THR64 >= 0 && LF_SPARSE_GRID80_D64_THR64 <= 1000,
              "LF_SPARSE_GRID80_D64_THR64 must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_D64_THR128 >= 0 && LF_SPARSE_GRID80_D64_THR128 <= 1000,
              "LF_SPARSE_GRID80_D64_THR128 must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_D64_THR192 >= 0 && LF_SPARSE_GRID80_D64_THR192 <= 1000,
              "LF_SPARSE_GRID80_D64_THR192 must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_D64_THR_DENSE >= 0 && LF_SPARSE_GRID80_D64_THR_DENSE <= 1000,
              "LF_SPARSE_GRID80_D64_THR_DENSE must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_D64_WORST64 >= 0 && LF_SPARSE_GRID80_D64_WORST64 <= 1000,
              "LF_SPARSE_GRID80_D64_WORST64 must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_D64_WORST128 >= 0 && LF_SPARSE_GRID80_D64_WORST128 <= 1000,
              "LF_SPARSE_GRID80_D64_WORST128 must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_D64_WORST192 >= 0 && LF_SPARSE_GRID80_D64_WORST192 <= 1000,
              "LF_SPARSE_GRID80_D64_WORST192 must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_D64_WORST_DENSE >= 0 && LF_SPARSE_GRID80_D64_WORST_DENSE <= 1000,
              "LF_SPARSE_GRID80_D64_WORST_DENSE must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_D64_PEAK_GAP > 0 && LF_SPARSE_GRID80_D64_PEAK_GAP <= 1000,
              "LF_SPARSE_GRID80_D64_PEAK_GAP must be in (0, 1000]");
static_assert(LF_SPARSE_GRID80_D64_LAST_MIN_K == 0 || LF_SPARSE_GRID80_D64_LAST_MIN_K == 64 ||
              LF_SPARSE_GRID80_D64_LAST_MIN_K == 128 || LF_SPARSE_GRID80_D64_LAST_MIN_K == 192 ||
              LF_SPARSE_GRID80_D64_LAST_MIN_K == 256,
              "LF_SPARSE_GRID80_D64_LAST_MIN_K must be 0 (DENSE), 64, 128, 192, or 256");
static_assert(LF_SPARSE_GRID80_D64_LAST_BUMP >= 0 && LF_SPARSE_GRID80_D64_LAST_BUMP <= 300,
              "LF_SPARSE_GRID80_D64_LAST_BUMP must be in [0, 300]");

// Set when the model loads, outside any CUDA Graph capture (af3.cu).
inline bool ON = false;

inline constexpr bool deviceOk(int cc) {
  return cc == 80 || (cc == 86 && LF_SPARSE_GRID80_D64_SM86);
}

inline bool isEarlyBlock(const char* pre) {
  if constexpr (LF_SPARSE_GRID80_D64_SKIP_BLOCKS <= 0) return false;
  if (!pre) return false;
  const char* p = std::strstr(pre, "locks.");
  if (!p) return false;
  p += 6;
  if (*p < '0' || *p > '9') return false;
  int idx = 0;
  while (*p >= '0' && *p <= '9') {
    idx = idx * 10 + (*p - '0');
    ++p;
  }
  return *p == '.' && idx < LF_SPARSE_GRID80_D64_SKIP_BLOCKS;
}

inline bool eligible(int cc, int n, int heads, int d, size_t rows, const char* pre) {
  if (!ON || !deviceOk(cc) || heads < 4 || heads > 16 || d != D64_D || rows == 0) return false;
  if (n < LF_SPARSE_GRID80_D64_MIN_N || n <= D64_K_MIN + 64) return false;
  const int nkBlk = (n + D64_BK - 1) / D64_BK;
  if (nkBlk > D64_MAX_NK_BLK || (D64_K_MIN / D64_BK) >= nkBlk) return false;
#if LF_SPARSE_GRID80_D64_PAIRFORMER_ONLY
  if (!pre || std::strncmp(pre, "trunk.pairformerBlocks.", 23) != 0) return false;
#endif
#if LF_SPARSE_GRID80_D64_SKIP_CONF
  if (pre && (std::strncmp(pre, "confidence.", sizeof("confidence.") - 1) == 0 ||
              std::strncmp(pre, "ddeConfidence.", sizeof("ddeConfidence.") - 1) == 0)) return false;
#endif
  if (isEarlyBlock(pre)) return false;
  return true;
}

// Flat POD device config updated between trunkGraph passes (zero graph break, GCC 11 ABI safe).
struct alignas(16) D64Config {
  float thr64;
  float thr128;
  float thr192;
  float thrDense;
  float worst64;
  float worst128;
  float worst192;
  float worstDense;
  float log2PeakGap;
  int32_t minBlk;  // 8 (K=64), 16 (K=128), 24 (K=192), 32 (K=256), 0 (force DENSE)
  int32_t pad0;
  int32_t pad1;
};
static_assert(sizeof(D64Config) == 48 && alignof(D64Config) == 16 &&
              std::is_trivially_copyable_v<D64Config>, "D64Config must be flat 48-byte POD");

inline float clampProb(float v) { return (v > 0.99f) ? 0.99f : ((v < 0.0f) ? 0.0f : v); }

inline D64Config makeNormalConfig() {
  D64Config c{};
  c.thr64       = (float)LF_SPARSE_GRID80_D64_THR64 * 0.001f;
  c.thr128      = (float)LF_SPARSE_GRID80_D64_THR128 * 0.001f;
  c.thr192      = (float)LF_SPARSE_GRID80_D64_THR192 * 0.001f;
  c.thrDense    = (float)LF_SPARSE_GRID80_D64_THR_DENSE * 0.001f;
  c.worst64     = (float)LF_SPARSE_GRID80_D64_WORST64 * 0.001f;
  c.worst128    = (float)LF_SPARSE_GRID80_D64_WORST128 * 0.001f;
  c.worst192    = (float)LF_SPARSE_GRID80_D64_WORST192 * 0.001f;
  c.worstDense  = (float)LF_SPARSE_GRID80_D64_WORST_DENSE * 0.001f;
  c.log2PeakGap = (LF_SPARSE_GRID80_D64_PEAK_GAP >= 1000)
                      ? 1e30f
                      : std::log2((float)LF_SPARSE_GRID80_D64_PEAK_GAP * 0.001f);
  c.minBlk      = 8;  // K=64 enabled on normal passes
  c.pad0        = 0;
  c.pad1        = 0;
  return c;
}

inline D64Config makeLastPassConfig() {
  D64Config c = makeNormalConfig();
  const float bump = (float)LF_SPARSE_GRID80_D64_LAST_BUMP * 0.001f;
  c.thr64      = clampProb(c.thr64 + bump);
  c.thr128     = clampProb(c.thr128 + bump);
  c.thr192     = clampProb(c.thr192 + bump);
  c.thrDense   = clampProb(c.thrDense + bump);
  c.worst64    = clampProb(c.worst64 + bump);
  c.worst128   = clampProb(c.worst128 + bump);
  c.worst192   = clampProb(c.worst192 + bump);
  c.worstDense = clampProb(c.worstDense + bump);
  c.minBlk     = LF_SPARSE_GRID80_D64_LAST_MIN_K / D64_BK;
  return c;
}

inline constexpr size_t align16(size_t bytes) { return (bytes + 15u) & ~size_t(15u); }

struct D64Layout {
  size_t offQrow;    // half    [G*H, 8, NQ_BLK, 2, 64]
  size_t offKrow;    // half    [G*H, 8, NK_BLK, 64]
  size_t offKspr;    // float   [G*H, 8, NK_BLK]
  size_t offQbad;    // uint8_t [G*H, NQ_BLK]
  size_t offKbad;    // uint8_t [G*H, NK_BLK]
  size_t offBq8;     // float   [H, NK_BLK, NK_BLK]
  size_t offBq8max;  // float   [H, NK_BLK, NK_BLK]
  size_t offBbad;    // uint8_t [H, NK_BLK]
  size_t offBlkCnt;  // uint8_t [G*H, NQ_BLK]
  size_t offBlkIdx;  // int32_t [G*H, NQ_BLK, 32]
  size_t totalBytes;
};

inline D64Layout layout(int n, size_t rows, int heads) {
  const size_t G = (rows + D64_RB - 1) / D64_RB;
  const size_t H = (size_t)heads;
  const size_t nqBlk = (size_t)(n + D64_QB - 1) / D64_QB;
  const size_t nkBlk = (size_t)(n + D64_BK - 1) / D64_BK;
  D64Layout m{};
  size_t cur = 0;
  m.offQrow   = cur; cur = align16(cur + G * H * D64_RB * nqBlk * 2 * D64_D * sizeof(half));
  m.offKrow   = cur; cur = align16(cur + G * H * D64_RB * nkBlk * D64_D * sizeof(half));
  m.offKspr   = cur; cur = align16(cur + G * H * D64_RB * nkBlk * sizeof(float));
  m.offQbad   = cur; cur = align16(cur + G * H * nqBlk * sizeof(uint8_t));
  m.offKbad   = cur; cur = align16(cur + G * H * nkBlk * sizeof(uint8_t));
  m.offBq8    = cur; cur = align16(cur + H * nkBlk * nkBlk * sizeof(float));
  m.offBq8max = cur; cur = align16(cur + H * nkBlk * nkBlk * sizeof(float));
  m.offBbad   = cur; cur = align16(cur + H * nkBlk * sizeof(uint8_t));
  m.offBlkCnt = cur; cur = align16(cur + G * H * nqBlk * sizeof(uint8_t));
  m.offBlkIdx = cur; cur = align16(cur + G * H * nqBlk * (size_t)D64_MAX_NK_KEEP * sizeof(int32_t));
  m.totalBytes = cur;
  return m;
}

inline size_t metaBytes(int n, size_t rows, int heads) { return layout(n, rows, heads).totalBytes; }
inline size_t groupBytes(int n, int heads) { return metaBytes(n, D64_RB, heads) - metaBytes(n, 0, heads); }
inline size_t bytesPerRow(int n, int heads) { return (groupBytes(n, heads) + D64_RB - 1) / D64_RB; }
inline size_t fixedBytes(int n, int heads) { return metaBytes(n, 0, heads) + groupBytes(n, heads); }

// Probe loaded sm_80/sm_86 device code (ptxVersion in [80, 89)), set dynamic SMEM attributes,
// and arm exit histogram if enabled. Must be called outside any CUDA Graph capture.
bool ready();

// Pre-allocate the 48-byte persistent per-device D64Config outside CUDA Graph capture.
// Returns false cleanly on OOM or if called during capture before allocation (never calls lfExit).
bool prepareCfg(cudaStream_t stream);

// Update the persistent device D64Config between trunkGraph passes (zero graph break!).
void setPassConfig(bool isLastPass, cudaStream_t stream);

// Upload a custom D64Config to the current device (for standalone calibration / graph tests).
bool setCustomConfig(const D64Config& cfg, cudaStream_t stream);

// Release persistent device D64Config allocations (hooked into FORGET_HOOKS).
void releaseCfg();

// Launch D=64 True-Softmax Sub-128 Adaptive-K selector + 0-B-static-SMEM consumer.
bool launchF16(const half* qkvg, const half* bias, int stride, half* out,
               int n, int heads, size_t rows, float scale, bool trOut,
               void* metaBuf, unsigned* pvOvf, cudaStream_t stream);
bool launchBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                int n, int heads, size_t rows, float scale, bool trOut,
                void* metaBuf, unsigned* pvOvf, cudaStream_t stream);

template <class OT>
inline bool launch(const half* qkvg, const half* bias, int stride, OT* out,
                   int n, int heads, size_t rows, float scale, bool trOut,
                   void* metaBuf, unsigned* pvOvf, cudaStream_t stream) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>,
                "OT must be half or __nv_bfloat16");
  if constexpr (std::is_same_v<OT, half>) {
    return launchF16(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream);
  } else {
    return launchBf16(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream);
  }
}

}  // namespace sparsegrid80_d64
#endif  // LF_SPARSE_GRID80_D64
