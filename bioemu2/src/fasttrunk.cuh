// --fast: BioEmu2's pair track on ef2's fused 256-channel kernels (af3's fused256.cuh, tricontract.cuh -
// the f16/bf16 forms ESMFold2's trunk runs, through ef2's triangle256 / transition256 / triangleFast /
// transitionFast). Boltz-2's TriangleMultiplicationFull and ESMFold2's trunk triangle are one computation in two
// layouts, so each block's weights are re-laid once, as derived device weights under "f/be2/<block>/...":
//   projection, gate   [C, 2C] (in, out), a and b INTERLEAVED per channel (column 2ch is a's ch, 2ch + 1 b's), from
//                      p_in / g_in [2C, C] (out, in) whose rows [0, C) are a and [C, 2C) b
//   outputProjection, gatingLinear [C, C] (in, out): p_out^T, g_out^T;  LN in / out as leftNormInput / centerNorm
//   transition1 [C, 2I] = [fc1^T | fc2^T] (the SwiGLU's [gate | value]), transition2 [I, C] = fc3^T
// 🔴 THE INCOMING TRIANGLE SWAPS a AND b: ef2's incoming is sum_k a[k][j] b[k][i] and Boltz's sum_k a[k][i] b[k][j],
// so the incoming block's "a" is BioEmu2's b. The outgoing one (sum_k a[i][k] b[j][k]) is the same in both.
#pragma once
#include "../../af3/src/kshard.h"
// The fused 256-channel pair kernels from 80 tokens, as ESMFold2 took them before its small-pair forms: BioEmu2's
// trunk at 68 tokens is faster unfused (1.30 s against 1.375 for five samples on an A100), so ESMFold2's 60 is not taken.
constexpr int BIOEMU2_FUSED_MIN = 80;
#include "trunk.cuh"
// (declared for ef2's streamed z_init, which this port never calls: ESMFold2's language-model shim is not here)
int lmPairBlock(int T, int P);
void lmPairRows(const float* s, int T, int P, int i0, int b, float* o);
#include "../../ef2/src/trunk.cuh"

namespace be2 {

// dst[k][2ch + s] = __float2half(src[(sideOf(s)) * C + ch][k])   (src [2C, C] torch-layout; sideOf swaps for the incoming block)
__global__ void interleaveHalfK(const float* __restrict__ src, half* __restrict__ dst, int C, bool swap)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C)), ch = o >> 1, s = o & 1;
  int side = swap ? 1 - s : s;
  dst[t] = __float2half(src[((size_t)side * C + ch) * C + k]);
}
#else
;
#endif
// ...and in f32, for triangleBlockedEf2 (the blocked form where the fused blocks are not taken), which derives its
// operands from ef2's f32 "projection" and "gate"
__global__ void interleaveFloatK(const float* __restrict__ src, float* __restrict__ dst, int C, bool swap)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C)), ch = o >> 1, s = o & 1;
  int side = swap ? 1 - s : s;
  dst[t] = src[((size_t)side * C + ch) * C + k];
}
#else
;
#endif
// dst[k][o] (in, out) = __float2half(src[o][k]) (out, in), into a column slice [col0, col0 + out) of a row `ld` wide
__global__ void transposeColsHalfK(const float* __restrict__ src, half* __restrict__ dst, int out, int in, int ld, int col0)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)out * in) return;
  int k = (int)(t / out), o = (int)(t % out);
  dst[(size_t)k * ld + col0 + o] = __float2half(src[(size_t)o * in + k]);
}
#else
;
#endif
// dst[k][0..I-1] = src1[0..I-1][k], dst[k][I..2I-1] = src2[0..I-1][k] in one pass
__global__ void transposeCols2HalfK(const float* __restrict__ src1, const float* __restrict__ src2,
                                    half* __restrict__ dst, int I, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * I) return;
  int k = (int)(t / (2 * I)), o = (int)(t % (2 * I));
  const float* src = (o < I) ? src1 : src2;
  int oi = (o < I) ? o : (o - I);
  dst[t] = __float2half(src[(size_t)oi * C + k]);
}
#else
;
#endif
// Allocate derived trunk weights from wpool<half> directly into WH (instead of 676 individual cudaMalloc + toHalfK calls)
// and alias 1D LayerNorm scale/offset vectors directly to their existing device pointers without copying.
inline void deriveHalfWeight(const std::string& key, const std::function<void(half*)>& fill, size_t n) {
  std::string fk = "f/" + key;
  if (WH.count(fk)) return;
  half* d = wpool<half>(n);
  fill(d);
  WH[fk] = d;
  WLEN[fk] = n;
}
inline void aliasWeight(const std::string& key, const float* src, size_t n) {
  std::string fk = "f/" + key;
  if (WF.count(fk)) return;
  viewWeight(fk, src, n);
}
// the ef2-layout name prefix of a BioEmu2 triangle (prefix e.g. ".../pairmixer_module/layers/tri_mul_out/", layer l)
inline std::string ef2Triangle(const std::string& p, int l, bool incoming) {
  const int C = 256;
  const std::string Tn = "be2/" + p + std::to_string(l) + "/";
  auto w = [&](const std::string& n) { return PL(p + n, l); };
  deriveHalfWeight(Tn + "projection", [&](half* d) { interleaveHalfK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(w("p_in/weight"), d, C, incoming); }, (size_t)C * 2 * C);
  deriveHalfWeight(Tn + "gate", [&](half* d) { interleaveHalfK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(w("g_in/weight"), d, C, incoming); }, (size_t)C * 2 * C);
  deriveHalfWeight(Tn + "outputProjection", [&](half* d) { transposeColsHalfK<<<blocks((size_t)C * C), 256, 0, STREAM>>>(w("p_out/weight"), d, C, C, C, 0); }, (size_t)C * C);
  deriveHalfWeight(Tn + "gatingLinear", [&](half* d) { transposeColsHalfK<<<blocks((size_t)C * C), 256, 0, STREAM>>>(w("g_out/weight"), d, C, C, C, 0); }, (size_t)C * C);
  for (auto [mine, theirs] : std::initializer_list<std::pair<const char*, const char*>>{std::pair<const char*, const char*>{"norm_in/weight", "leftNormInputScale"}, {"norm_in/bias", "leftNormInputOffset"},
                              {"norm_out/weight", "centerNormScale"}, {"norm_out/bias", "centerNormOffset"}}) {
    aliasWeight(Tn + theirs, w(mine), C);
  }
  return Tn;
}
inline std::string ef2Transition(const std::string& p, int l) {
  const int C = 256;
  const int I = dimP(p + "fc1/weight", 1);
  const std::string Tn = "be2/" + p + std::to_string(l) + "/";
  auto w = [&](const std::string& n) { return PL(p + n, l); };
  deriveHalfWeight(Tn + "transition1", [&](half* d) {
    transposeCols2HalfK<<<blocks((size_t)C * 2 * I), 256, 0, STREAM>>>(w("fc1/weight"), w("fc2/weight"), d, I, C);
  }, (size_t)C * 2 * I);
  deriveHalfWeight(Tn + "transition2", [&](half* d) { transposeColsHalfK<<<blocks((size_t)C * I), 256, 0, STREAM>>>(w("fc3/weight"), d, C, I, C, 0); }, (size_t)I * C);
  // (ef2 reads the widths off the tensors' dims)
  M.index["f/" + Tn + "transition2#0"] = Entry{'m', 0, 0, (double)I, 0};
  M.index["f/" + Tn + "transition2#1"] = Entry{'m', 0, 0, (double)C, 0};
  M.index["f/" + Tn + "transition1#0"] = Entry{'m', 0, 0, (double)C, 0};
  M.index["f/" + Tn + "transition1#1"] = Entry{'m', 0, 0, (double)(2 * I), 0};
  for (auto [mine, theirs] : std::initializer_list<std::pair<const char*, const char*>>{std::pair<const char*, const char*>{"norm/weight", "inputLayerNormScale"}, {"norm/bias", "inputLayerNormOffset"}}) {
    aliasWeight(Tn + theirs, w(mine), C);
  }
  return Tn;
}
// Persistent dedicated device buffer (not in scratchPool, so releaseScratch() before the denoiser never reclaims or
// aliases it) for triangleFast's all-ones pair mask; triangle256 takes mask = nullptr directly (triIn256K treats a
// null mask as all-ones without global memory loads).
__global__ void fillOnesK(float* x, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] = 1.f;
}
#else
;
#endif
inline const float* pairOnes(size_t P) {
  static float* ones = nullptr;
  static size_t cap = 0;
  if (P > cap) {
    if (ones) CK(cudaFree(ones));
    cap = std::max<size_t>(P, 256 * 1024);
    ones = dalloc(cap);
    fillOnesK<<<blocks(cap), 256, 0, STREAM>>>(ones, cap);
  }
  return ones;
}
// the fast block pieces (ef2's own choice of form by size)
inline void trimulFast(float* z, const std::string& p, int l, bool outgoing) {
  const int T = D_.T, C = 256;
  const std::string Tn = ef2Triangle(p, l, !outgoing);
  // From BIOEMU2_FUSED_MIN (80) tokens a card without m16n8k16 (m8Runnable()) takes the unfused triangleFast,
  // whose scratch is 13 plane-sized units of plane*C*2 bytes: pg 5C, a/b/cn/xn C each (f16) and prod/out 2C each
  // (f32, two units each). The MSA pair-weighted averaging holds its own buffers across the layers, so check the
  // whole footprint with roomFor() here -- before the short-pair guard below, which budgets only 5 units and
  // releases the MSA scratch, after which the next call would see room that the following MSA layer's buffers
  // take back. If the unfused form does not fit, keep the MSA buffers and take the low-memory blocked form: at
  // T=1384 about 1.56 GB against 4.9 GB for fused (at T around 540 and below its fixed chunk and weight slab make
  // it larger than fused, e.g. T=255 about 0.59 GB vs 0.17 GB, with ample headroom on V100). A failed allocation
  // is left to the allocator's out-of-memory report -- fail-closed.
  if (T >= BIOEMU2_FUSED_MIN && fused256Fits() && m8Runnable()) {
    const int Lp = (T + 7) / 8 * 8; const size_t plane = (size_t)Lp * Lp;
    const bool unfused = roomFor(13 * plane * C * 2, { "ftri.a", "ftri.b", "ftri.prod", "ftri.xn", "ftri.pg", "ftri.cn", "ftri.out" });
    if (unfused) {
      if (proc().mem) fprintf(stderr, "  memory triangle T=%d: unfused triangleFast (roomFor yes)\n", T);
      triangleFast(z, pairOnes((size_t)T * T), T, C, Tn, outgoing);
      return;
    }
    // (the blocked form reads the f32 interleaved projection and gate; ef2Triangle derives only the f16 weights)
    const char* names[2][2] = {{"projection", "p_in/weight"}, {"gate", "g_in/weight"}};
    for (auto& [name, src] : names) {
      if (WF.count("f/" + Tn + name)) continue;
      float* d = wpool<float>((size_t)C * 2 * C);
      interleaveFloatK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(PL(p + src, l), d, C, !outgoing);
      deviceWeight("f/" + Tn + name, d, (size_t)C * 2 * C);
    }
    if (proc().mem) fprintf(stderr, "  memory triangle T=%d: blocked fallback (roomFor no)\n", T);
    triangleBlockedEf2(z, nullptr, T, C, Tn, outgoing);
    return;
  }
  if (shortPair((size_t)T * T, C)) {
    int Lp = (T + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
    if (!roomFor(5 * plane * C * 2, { "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.pg", "ftri.cn", "ftri.out" })) {
      releaseScratch({ "ftri.", "ftr.", "be2.pwa.", "be2.opm.", "be2.tr.", "be2.ie.", "be2.cl.", "be2.pt.", "be2.zi." });
      if (T >= BIOEMU2_FUSED_MIN && fused256Fits() && bf16Mma()) {
        triangleBlockedFusedEf2(z, nullptr, T, C, Tn, outgoing);
      } else {
        // (the plain blocked form - fewer than BIOEMU2_FUSED_MIN tokens, or no bf16 tensor instructions - reads the
        // f32 interleaved projection and gate, which ef2Triangle derives only in f16: without them W() refused the
        // fold at "model has no f/be2/.../gate" - a short input on a card short of room)
        const char* names[2][2] = {{"projection", "p_in/weight"}, {"gate", "g_in/weight"}};
        for (auto& [name, src] : names) {
          if (WF.count("f/" + Tn + name)) continue;
          float* d = wpool<float>((size_t)C * 2 * C);
          interleaveFloatK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(PL(p + src, l), d, C, !outgoing);
          deviceWeight("f/" + Tn + name, d, (size_t)C * 2 * C);
        }
        triangleBlockedEf2(z, nullptr, T, C, Tn, outgoing);
      }
      return;
    }
  }
  // The fused 256-channel kernels lower mma16816 to software emulation on code loaded below sm_75
  // (m8Runnable(): a V100's sm_70 image); take the unfused f16 cuBLASLt forms there. A T4's sm_75 target image,
  // an A100's sm_80+ image and newer keep the fused kernels (a sm_70-only image run on a T4 still has
  // m8Runnable() true and takes these unfused forms).
  if (T >= BIOEMU2_FUSED_MIN && fused256Fits() && !m8Runnable()) triangle256(z, nullptr, T, C, Tn, outgoing);
  else triangleFast(z, pairOnes((size_t)T * T), T, C, Tn, outgoing);
}
inline void pairTransitionFast(float* z, const std::string& p, int l) {
  const int T = D_.T, C = 256;
  const std::string Tn = ef2Transition(p, l);
  // (as in trimulFast: sm_70 takes the unfused f16 transition; T4's sm_75 / A100's sm_80+ target images keep fused)
  if (T >= BIOEMU2_FUSED_MIN && fused256Fits() && !m8Runnable()) transition256(z, (size_t)T * T, C, Tn);
  else transitionFast(z, (size_t)T * T, C, Tn);
}

}  // namespace be2
