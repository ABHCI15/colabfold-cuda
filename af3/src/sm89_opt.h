// Dedicated sm_89 (Ada Lovelace / L40S) high-throughput tensor-core kernels (sm89_opt.cu).
// Compiled in its own translation unit for fast parallel builds and clean register allocation.
// Strictly gated behind ccOf() == 89 && approxAllowed(2) at call sites.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>


namespace sm89 {

using F8 = __nv_fp8_e4m3;

// Safe activation scale for LN'd rows into mma8h (e4m3 x e4m3 -> f16):
// RMS ~ 2.0 stays well above e4m3 normal min (0.0156) while keeping f16 accumulators far below 65504.
constexpr float XN_SCALE = 2.f;

// Weight packing & quantization helpers (cached once per weight on device).
void absMaxHalf(const half* w, size_t n, unsigned* devMax, cudaStream_t stream);
void packWeight8_128x64(const half* W, F8* out, int K, int N, float wScale, cudaStream_t stream);
void packWeight8_TN(const half* W, F8* out, int K, int N, float wScale, cudaStream_t stream);
void packTransUp8(const half* W1, F8* out, int C, int I, float wScale, cudaStream_t stream);
void packTransUpH16(const half* W1, half* out, int C, int I, cudaStream_t stream);
void packWeightH16_128x32(const half* W, half* out, int K, int N, cudaStream_t stream);
void packTriIn8(const half* Wp, const half* Wg, const half* Wl, F8* out, int C, float wScale, cudaStream_t stream);
void packTriInH16(const half* Wp, const half* Wg, const half* Wl, half* out, int C, cudaStream_t stream);
void packTriOut8(const half* Wout, F8* out, int C, float wScale, cudaStream_t stream);
void packTriOutH16(const half* Wout, half* out, int C, cudaStream_t stream);
void packTriOutH16_64(const half* Wout, half* out, int C, cudaStream_t stream);
void packFusedTransW1_8(const half* W1, F8* out, int C, int I, float wScale, cudaStream_t stream);
void packFusedTransW2_8(const half* W2, F8* out, int I, int C, float wScale, cudaStream_t stream);
void packFusedTransW1_H16(const half* W1, half* out, int C, int I, cudaStream_t stream);
void packFusedTransW2_H16(const half* W2, half* out, int I, int C, cudaStream_t stream);

// ---- Pair Transition (C = 384) ----
void launchSmallTrans8_384(bool pairBf16, const float* inPair, float* outPair,
                           const float* sc, const float* of, const F8* W1, const F8* W2,
                           F8* G8, size_t rows, int I, float alpha1, float alpha2, cudaStream_t stream);
void launchAtomFfn8_128(const half* tn, const F8* W1, const F8* W2, half* out,
                        size_t rows, int I, float alpha1, float alpha2, cudaStream_t stream);
void launchFusedPairTrans8_384(bool pairBf16, const float* inPair, float* outPair,
                               const float* sc, const float* of, const F8* W1, const F8* W2,
                               size_t rows, int I, float alpha1, float alpha2, cudaStream_t stream,
                               F8* nextTriXn8 = nullptr, const float* nextTriSc = nullptr, const float* nextTriOf = nullptr);
void launchFusedPairTrans8Heads_384(bool pairBf16, const float* inPair, float* outPair,
                                    const float* sc, const float* of, const F8* W1, const F8* W2,
                                    const float* hSc, const float* hOf, const half* Wh16, float* pl,
                                    size_t rows, int I, float alpha1, float alpha2, cudaStream_t stream,
                                    F8* nextTriXn8 = nullptr, const float* nextTriSc = nullptr, const float* nextTriOf = nullptr,
                                    int plHeads = 16, const F8* Wh8 = nullptr, const float* hInv = nullptr,
                                    const float* extraBias = nullptr, half* pl16 = nullptr);
void launchGridOutColPairTrans8_384(bool pairBf16, bool fuseHeads,
                                    const F8* g8Col, const F8* Wo, float alphaGo,
                                    float* pair, const float* sc, const float* of,
                                    const F8* W1, const F8* W2, int n, int I, float alpha1, float alpha2,
                                    const float* hSc, const float* hOf, const half* Wh16, float* pl,
                                    cudaStream_t stream,
                                    F8* nextTriXn8 = nullptr, const float* nextTriSc = nullptr, const float* nextTriOf = nullptr,
                                    int plHeads = 16, const F8* Wh8 = nullptr, const float* hInv = nullptr,
                                    const float* extraBias = nullptr, half* pl16 = nullptr);
void launchGridOutColPairTransTriIn8_384(bool pairBf16, bool fuseHeads,
                                         const F8* g8Col, const F8* Wo, float alphaGo,
                                         float* pair, const float* sc, const float* of,
                                         const F8* W1, const F8* W2, int n, int np, size_t cs, int I,
                                         float alpha1, float alpha2,
                                         const float* hSc, const float* hOf, const half* Wh16, float* pl, int plHeads,
                                         const float* nextMask, const float* nextTriSc, const float* nextTriOf,
                                         const F8* WpNext, float alphaNext,
                                         F8* aOut, F8* bOut, F8* t2Out, cudaStream_t stream,
                                         const F8* Wh8 = nullptr, const float* hInv = nullptr,
                                         const float* extraBias = nullptr, half* pl16 = nullptr,
                                         bool t2OutU4 = false);
void launchFusedPairTransH16_384(bool pairBf16, const float* inPair, float* outPair,
                                 const float* sc, const float* of, const half* W1, const half* W2,
                                 size_t rows, int I, cudaStream_t stream);
void launchFusedPairTransH16Heads_384(bool pairBf16, const float* inPair, float* outPair,
                                      const float* sc, const float* of, const half* W1, const half* W2,
                                      const float* hSc, const float* hOf, const half* Wh16, float* pl,
                                      size_t rows, int I, cudaStream_t stream);
void launchTransUpH16_384(const half* xn, const half* W1p, half* gated, size_t rows, int I, cudaStream_t stream);
void launchGemmAddPair8(bool pairBf16, const F8* X8, const F8* Wp, float* pair,
                        size_t rows, int K, int C, float alpha, cudaStream_t stream);
void launchGemmAddPair8TrCol(bool pairBf16, const F8* X8, const F8* Wp, float* pair,
                             int n, size_t r0, size_t chunkRows, int K, int C, float alpha, cudaStream_t stream);
void launchGemmAddPairH16(bool pairBf16, const half* X, const half* Wp, float* pair,
                          size_t rows, int K, int C, cudaStream_t stream);

// ---- Triangle Input (C = 384, 1-kernel fused LN + GEMM + gate + pad) ----
void launchTriInFused8_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                           const float* sc, const float* of, const F8* Wp,
                           F8* a8, F8* b8, F8* t2, int n, int np, size_t cs,
                           float alpha, cudaStream_t stream);
void launchTriInFused8Rect_384(bool pairBf16, bool tr, int mode, const float* pair, const float* mask,
                               const float* sc, const float* of, const F8* Wp,
                               F8* a8, F8* b8, F8* t2, int n, int i0, int j0, int wRow, int wCol, size_t cs,
                               float alpha, cudaStream_t stream);
void launchTriInFusedH16_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                             const float* sc, const float* of, const half* Wp,
                             __nv_bfloat16* a, __nv_bfloat16* b, half* t2, int n, int np, size_t cs,
                             cudaStream_t stream);
void launchTriInFusedH16V2_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                               const float* sc, const float* of, const half* Wp,
                               half* a, half* b, half* t2, int n, int np, size_t cs,
                               float abScale, cudaStream_t stream);
void launchTriInFusedH16V2Rect_384(bool pairBf16, bool tr, int mode, const float* pair, const float* mask,
                                   const float* sc, const float* of, const half* Wp,
                                   half* a, half* b, half* t2, int n, int i0, int j0, int wRow, int wCol, size_t cs,
                                   float abScale, cudaStream_t stream);

// ---- Fused Triangle Output (C = 384, WARPS = 4, 2 blocks/SM, 0 spills) ----
void launchTriOut8_384(bool pairBf16, bool prodBf16, bool t2e4m3,
                       const void* prod, const float* cnScale, const float* cnOffset,
                       const F8* Wp, const void* t2, float* pair,
                       int n, int np, float alpha, cudaStream_t stream);
void launchTriOut8E4Rect_384(bool pairBf16, bool t2e4m3, const void* prod, const float* cnScale, const float* cnOffset,
                             const F8* Wp, const void* t2, float* pair,
                             int n, int i0, int j0, int wRow, int wCol, float alpha, float eps, cudaStream_t stream);
void launchTriOutH16_384(bool pairBf16, bool prodBf16,
                         const void* prod, const float* cnScale, const float* cnOffset,
                         const half* Wp, const half* t2, float* pair,
                         int n, int np, cudaStream_t stream, float eps = 1e-5f);
void launchTriOutH16V2_384(bool pairBf16, const half* prod, const float* cnScale, const float* cnOffset,
                           const half* Wp64, const half* t2, float* pair,
                           int n, int i0, int j0, int wRow, int wCol, float eps, cudaStream_t stream);

// ---- Grid Attention 8-bit & 16-bit (C = 384, heads = 12, D = 32, Wd = 384) ----
void packBiasW8PerHead(const half* WbPad16, F8* out, float* invScale, int C, cudaStream_t stream);
void launchLnQkvgBias8_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                           const float* pair, const float* sc, const float* of,
                           const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                           F8* Q8, F8* K8, F8* Vt8, F8* G8, half* bias,
                           int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                           float alphaQkvg, float qScaleLog2e, cudaStream_t stream);
void launchLnNormHeads8_384(bool pairBf16, const float* pair, const float* sc, const float* of,
                            const half* WbPad16, F8* norm8, half* bias,
                            int n, int heads, int stride, bool trNorm, bool swapBias, cudaStream_t stream);
void launchGridQkvg8_384(const F8* norm8, const F8* Wqkvg8, F8* Q8, F8* K8, F8* Vt8, F8* G8,
                         int n, int NK, size_t rows, float alpha, float qScaleLog2e, cudaStream_t stream);
void launchFlash8PreQV2(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8, const half* bias, int biasStride,
                        F8* out8, int n, int NK, int heads, size_t rows, bool trOut, cudaStream_t stream);

void launchLnQkvgBias8HM_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                             const float* pair, const float* sc, const float* of,
                             const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                             F8* Q8, F8* K8, F8* Vt8, F8* G8, half* bias,
                             int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                             float alphaQkvg, float qScaleLog2e, cudaStream_t stream);
void launchFlash8AllHm(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8, const half* bias, int biasStride,
                       F8* out8, int n, int NK, int heads, size_t rows, cudaStream_t stream);
void launchFlash8AllHmBias8(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8,
                            const F8* bias8, int NP_Q, F8* out8, int n, int NK, int heads, size_t rows,
                            cudaStream_t stream, bool g4Mode = false);
void launchGridOutAll384_8Hm(bool pairBf16, bool trOut, const F8* X8, const F8* Wp, float* pair,
                             int n, size_t r0, size_t rows, float alpha, cudaStream_t stream);

void launchLnQkvgBiasH16_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                             const float* pair, const float* sc, const float* of,
                             const half* Wqkvg, const half* Wbias16,
                             half* qkvg, half* bias,
                             int n, int heads, int biasStride, size_t r0, size_t rows, cudaStream_t stream);
void launchLnQkvgBiasH16HM_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                               const float* pair, const float* sc, const float* of,
                               const half* Wqkvg, const half* Wbias16,
                               half* Q16, half* K16, half* V16, half* G16, half* bias,
                               int n, int heads, int biasStride, size_t r0, size_t rows,
                               float qScaleLog2e, cudaStream_t stream);
void launchFlash16_D32(bool outBf16, const half* qkvg, const half* bias, int biasStride, void* out,
                       int n, int heads, size_t rows, float scale, bool trOut, const float* qBias, cudaStream_t stream);
void launchFlash16_D32_AllHm(const half* Q16, const half* K16, const half* V16, const half* G16,
                             const half* bias, int biasStride, half* out16,
                             int n, int heads, size_t rows, cudaStream_t stream);
void launchGridOutAll384_H16Hm(bool pairBf16, bool trOut, const half* X16, const half* Wp, float* pair,
                               int n, size_t r0, size_t rows, cudaStream_t stream);

// ---- Wave 9 Persistent L2-Staged 128x128 & High-MT Kernels (C = 384) ----
size_t l2SlotElems16();
size_t l2SlotElems8();
void launchTriInFusedH16L2_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                               const float* sc, const float* of, const half* Wp,
                               half* a, half* b, half* t2, half* slotBuf,
                               int n, int np, size_t cs, float abScale, cudaStream_t stream);
void launchLnQkvgBiasH16L2_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                               const float* pair, const float* sc, const float* of,
                               const half* Wqkvg, const half* Wbias16,
                               half* Q16, half* K16, half* V16, half* G16, half* bias, half* slotBuf,
                               int n, int heads, int biasStride, size_t r0, size_t rows,
                               float qScaleLog2e, cudaStream_t stream);
void launchTriInFused8L2_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                             const float* sc, const float* of, const F8* Wp,
                             F8* a8, F8* b8, F8* t2, F8* slotBuf,
                             int n, int np, size_t cs, float alpha, cudaStream_t stream);
void launchLnQkvgBias8L2_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                             const float* pair, const float* sc, const float* of,
                             const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                             F8* Q8, F8* K8, F8* Vt8, F8* G8, half* bias, F8* slotBuf,
                             int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                             float alphaQkvg, float qScaleLog2e, cudaStream_t stream);

// ---- Wave 14 Pillar C: 256-Thread Register-A 128x384 Kernels + Cross-Stage Fusions + OPM Output ----
void launchTriInFused8Reg_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                              const float* sc, const float* of, const F8* Wp,
                              F8* a8, F8* b8, F8* t2, int n, int np, size_t cs,
                              float alpha, cudaStream_t stream, const F8* preXn8 = nullptr);
void launchLnQkvgBias8Reg_384(bool pairBf16, bool tr, bool swapBias, bool doBias, bool bias8Mode,
                              const float* pair, const float* sc, const float* of,
                              const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                              F8* Q8, F8* K8, F8* Vt8, F8* G8, void* biasOut,
                              int n, int NK, int NP_Q, int heads, int biasStride, size_t r0, size_t rows,
                              float alphaQkvg, float qScaleLog2e, cudaStream_t stream);
void launchTriOutInFused8_384(bool pairBf16, const F8* prodOut, const float* cnScale, const float* cnOffset,
                              const F8* WpOut, const F8* t2Out, float* pair,
                              const float* mask, const float* inSc, const float* inOf,
                              const F8* WpIn, F8* aIn, F8* bIn, F8* t2In,
                              int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn,
                              cudaStream_t stream, bool t2OutU4 = false, bool t2InU4 = false);
void launchTriOutGridRowIn8_384(bool pairBf16, const F8* prodIn, const float* cnScale, const float* cnOffset,
                                const F8* WpOut, const F8* t2In, float* pair,
                                const float* gSc, const float* gOf,
                                const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                                F8* Q8, F8* K8, F8* Vt8, F8* G8, F8* bias8,
                                int n, int np, int NK, int NP_Q, int heads, size_t cs,
                                float alphaOut, float epsOut, float alphaQkvg, float qScaleLog2e,
                                cudaStream_t stream, bool g4Mode = false, bool t2InU4 = false);
void launchGridOutRowColIn8_384(bool pairBf16, const F8* g8Row, const F8* Wo, float* pair,
                                const float* gSc, const float* gOf,
                                const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                                F8* Q8, F8* K8, F8* Vt8, F8* G8, F8* bias8,
                                int n, int NK, int NP_Q, int heads,
                                float alphaOut, float alphaQkvg, float qScaleLog2e,
                                cudaStream_t stream, bool g4Mode = false);
void launchOpmOutH16_384(bool pairBf16, const half* Pm, const half* Wo, const float* outputB,
                         const float* norm, float* pair, int i0, int bi, int n,
                         bool biasAfterNorm, float xs, cudaStream_t stream);
void packOpmWo8(const half* Wo, F8* out, float wScale, cudaStream_t stream);
void launchOpmTransposeQuantLR8(const half* L, const half* R, F8* L8, F8* R8,
                                int S, int Sp, int nO, float scale, cudaStream_t stream);
void launchOpmOut8_384(bool pairBf16, const F8* P8, const F8* Wo8, const float* outputB,
                       const float* norm, float* pair, int i0, int bi, int n,
                       bool biasAfterNorm, float xs, cudaStream_t stream);
void launchOpmOutTriIn8_384(const F8* P8, const F8* Wo8, const float* outputB,
                            const float* norm, float* pair, int i0, int bi, int n, int np, size_t cs,
                            bool biasAfterNorm, float xs,
                            const float* nextMask, const float* nextTriSc, const float* nextTriOf,
                            const F8* WpNext, float alphaNext,
                            F8* aOut, F8* bOut, F8* t2Out, cudaStream_t stream);

// ---- Wave 23 Pillar 23.4: SMEM-Resident FP8 C = 64 Template Stack ----
void packWeight8_64x64(const half* W, F8* out, int K, float wScale, cudaStream_t stream);
void launchTriInFused8_64(bool tr, const float* pair, const float* mask,
                          const float* sc, const float* of, const F8* Wp,
                          F8* a8, F8* b8, F8* t2, int n, int np, size_t cs,
                          float alpha, cudaStream_t stream, bool pairBf16 = false);
void launchTriOut8E4_64(const F8* prod, const float* cnScale, const float* cnOffset,
                        const F8* Wp, const F8* t2, float* pair,
                        int n, int np, size_t cs, float alpha, float eps, cudaStream_t stream);
void launchLnQkvgBias8_64(bool tr, bool swapBias, const float* pair,
                          const float* sc, const float* of,
                          const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                          F8* Q8, F8* K8, F8* Vt8, F8* G8, F8* bias8,
                          int n, int NK, int NP_Q, int heads,
                          float alphaQkvg, float qScaleLog2e, cudaStream_t stream);
void launchGridOut8Hm_64(bool trOut, const F8* X8, const F8* Wp, float* pair,
                         int n, int heads, float alpha, cudaStream_t stream);
void launchTriOutInFused8_64(bool pairBf16, const F8* prodOut, const float* cnScale, const float* cnOffset,
                             const F8* WpOut, const F8* t2Out, float* pair,
                             const float* mask, const float* inSc, const float* inOf,
                             const F8* WpIn, F8* aIn, F8* bIn, F8* t2In,
                             int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn,
                             cudaStream_t stream);
void launchTriOutGridRowIn8_64(bool pairBf16, const F8* prodIn, const float* cnScale, const float* cnOffset,
                               const F8* WpOut, const F8* t2In, float* pair,
                               const float* gSc, const float* gOf,
                               const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                               F8* Q8, F8* K8, F8* Vt8, F8* G8, F8* bias8,
                               int n, int np, int NK, int NP_Q, int heads, size_t cs,
                               float alphaOut, float epsOut, float alphaQkvg, float qScaleLog2e,
                               cudaStream_t stream, bool g4Mode = false);
void launchGridOutRowColIn8_64(bool pairBf16, const F8* g8Row, const F8* Wo, float* pair,
                               const float* gSc, const float* gOf,
                               const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                               F8* Q8, F8* K8, F8* Vt8, F8* G8, F8* bias8,
                               int n, int NK, int NP_Q, int heads,
                               float alphaOut, float alphaQkvg, float qScaleLog2e,
                               cudaStream_t stream, bool g4Mode = false);
void launchGridOutColPairTrans8_64(bool pairBf16, int heads, bool doNextTri, bool doFinal,
                                   const F8* g8Col, const F8* Wo, float alphaGo,
                                   float* pair, const float* trSc, const float* trOf,
                                   const F8* W1, const F8* W2, int n, int np, size_t cs, int I,
                                   float alpha1, float alpha2,
                                   const float* nextMask, const float* nextTriSc, const float* nextTriOf,
                                   const F8* WpNext, float alphaNext,
                                   F8* aOut, F8* bOut, F8* t2Out,
                                   const void* before, const float* outLnSc, const float* outLnOf,
                                   float* summed, float repeat, cudaStream_t stream);

// ---- Diffusion (C = 768, I = 1536, D = 48) ----
void launchQuantHalfToF8(const half* in, F8* out, size_t count, float scale, cudaStream_t stream);
void packDiffBiasHalfToE5m2(const half* biasHalf, F8* bias8, int heads, int n, int biasStride,
                            int NP_Q, int NK, cudaStream_t stream);
void launchDiffQkvg8_768(const F8* X8, const F8* Wqkvg8, const float* qBias,
                         F8* Q8, F8* K8, F8* Vt8, F8* G8,
                         int n, int NK, int rows, float alpha, float qScaleLog2e, cudaStream_t stream,
                         bool g4Mode = false);
void launchFlash8_D48_Out8(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8,
                           const half* bias, int biasStride, F8* out8,
                           int n, int NK, int heads, int rows, cudaStream_t stream,
                           const F8* bias8 = nullptr, int bias8NPQ = 0, bool g4Mode = false);
void launchDiffGemmH16(const half* X, const half* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream);
void launchDiffGemmH16_64x64(const half* X, const half* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream);
void launchSingleGemmH16_64x64(const half* X, const half* Wp, void* Y, size_t rows, int K, int N, bool addF32, cudaStream_t stream);
void launchDiffGemm8(const F8* X8, const F8* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream);
void launchDiffGemm8_64x64(const F8* X8, const F8* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream);
void launchDiffGemmGatedAddAdaLn8(const F8* X8, const F8* Wp, float* act,
                                  const half* gate, int ldg,
                                  const half* scale, const half* shift, int lds,
                                  F8* out8, float* partials, unsigned* doneCnt,
                                  size_t rows, int K, int period, float alpha,
                                  bool raw, bool doAdaLn, cudaStream_t stream);
void launchTransUpH16_768(const half* xn, const half* W1p, half* gated, size_t rows, int I, cudaStream_t stream);
void launchTransUp8_768(const F8* xn8, const F8* W1p, F8* gated8, size_t rows, int I, float alpha, float gScale, cudaStream_t stream);

// ---- Wave 47/50: Custom sm_89 Strided-Batched E4M3 FP8 GEMM (TN, E4M3 output) ----
bool launchFp8GemmTN_E4M3(int m, int n, int k, float alpha,
                          const void* A, int lda, long long sA,
                          const void* B, int ldb, long long sB,
                          void* Cm, int ldc, long long sC,
                          int batch, cudaStream_t stream);

// ---- Wave 44 Pillar 4: Fused Tail Kernels (Trunk Recycle, Confidence PAE, Diffusion Cond Quant) ----
void launchRecyclePrevPair8_384(float* pairBf16, const float* left, const float* right,
                                const float* sc, const float* of, const F8* Wp,
                                int n, float alpha, cudaStream_t stream);
void launchPaeLnGemm8_384_64(bool pairBf16, const float* pair, const float* sc, const float* of,
                             const F8* Wpae8, float* logits, size_t rows, float alpha, cudaStream_t stream);
void launchLayerNormCondF8_384(const float* cond, F8* cn8, F8* condT8, int held, int nCondRows, cudaStream_t stream);

}  // namespace sm89
