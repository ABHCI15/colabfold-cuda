// extra_msa90.h - Track A3 BF16 Extra MSA Stack (E=2048, C=64) kernels for AlphaFold 2 (sm_90a & sm_80+):
//   1. extraTransBf16K: SMEM-resident W1[64,256]+W2[256,64] fused LN + W1 + ReLU + W2 + BF16 residual (zero H traffic).
//   2. gaInBf16K / gaOutBf16K: BF16 extra-MSA variants of MSAColumnGlobalAttention (halves 524 MB extra HBM traffic).
//   3. f32ToBf16K / lnBf16_64K / projAdd128To64Bf16K + D=8 RowAttn (lnQkvg64Bf16K / extraFlashD8K / projAdd64Bf16K).
//
// Opt-out: -DLF_AF2_EXTRA16=0 (also disabled under --oracle and --f32).
// Adapted from af2/src/globalattn.cuh (Beer-Ware License Rev. 42).
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <string>

#ifndef LF_AF2_EXTRA16
#define LF_AF2_EXTRA16 1      // (--approx arithmetic; scored on 81 complexes, four seeds: FASTER.md)
#endif
#ifndef LF_AF2_EXTRA_D8
#define LF_AF2_EXTRA_D8 1      // (--approx arithmetic; scored on 81 complexes, four seeds: FASTER.md)
#endif
#ifndef LF_AF2_EXTRAMSA_NONHOPPER
#define LF_AF2_EXTRAMSA_NONHOPPER 1
#endif

namespace extra90 {

bool tu_nonHopperOk();

void tu_f32ToBf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream);
void tu_lnBf16_64(const __nv_bfloat16* src, half* dst, size_t rows,
                  const float* lnS, const float* lnO, cudaStream_t stream);
void tu_extraTransBf16(const __nv_bfloat16* extraIn, __nv_bfloat16* extraOut, size_t rows,
                       const float* lnS, const float* lnO,
                       const half* w1, const float* b1, const half* w2, const float* b2,
                       cudaStream_t stream);
void tu_projAdd128To64Bf16(const half* x, const half* wo, const float* bo,
                           __nv_bfloat16* y, size_t rows, cudaStream_t stream);
void tu_lnQkvg64Bf16(const __nv_bfloat16* x, const float* lnS, const float* lnO,
                     const half* W, const float* qb, half* out,
                     size_t rows, cudaStream_t stream);
void tu_projAdd64Bf16(const half* x, const half* wo, const float* bo,
                      __nv_bfloat16* y, size_t rows, cudaStream_t stream);
bool tu_extraFlashD8(const half* qkvg, const half* bias, int biasStride,
                     half* out, int n, size_t rows, float scale, cudaStream_t stream, unsigned* pvOvf);
void tu_gaInBf16(const __nv_bfloat16* msa, const float* mask,
                 const float* lnS, const float* lnO,
                 const half* wk, const half* wv, const half* wg, const float* gb,
                 float* kv, half* gate, float* qsum, float* msum,
                 int L, int N, int rowsPerBlock, cudaStream_t stream);
void tu_gaOutBf16(const half* gate, const float* avg, const half* wo, const float* bo,
                  __nv_bfloat16* msa, int L, int N, int rowsPerBlock, cudaStream_t stream);

#if !defined(LF_EXTRA90_TU)

inline LF_TLS bool EXTRA16 = false;

inline bool on() {
#if LF_AF2_EXTRAMSA_NONHOPPER
  static const bool v = (LF_AF2_EXTRA16 != 0) && (hopperKernels() || (ccMajor() >= 8 && tu_nonHopperOk()));
#else
  static const bool v = (LF_AF2_EXTRA16 != 0) && hopperKernels();
#endif
  return v;
}
inline bool extraD8On() {
#if LF_AF2_EXTRAMSA_NONHOPPER
  static const bool v = (LF_AF2_EXTRA_D8 != 0) && (hopperKernels() || (ccMajor() >= 8 && tu_nonHopperOk()));
#else
  static const bool v = (LF_AF2_EXTRA_D8 != 0) && hopperKernels();
#endif
  return v && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}

inline void globalAttentionBf16(__nv_bfloat16* msa, const float* msaMask, int L, int N,
                                const std::string& A, int blk) {
  constexpr int ROWS = 64, ROWS_OUT = 32;
  float* kv = scratch<float>("gaf.kv", (size_t)L * N * 2 * ga::D);
  half* gate = scratch<half>("gaf.gate", (size_t)N * L * ga::H * ga::D);
  const int Y = (N + ROWS - 1) / ROWS;
  float* qsum = scratch<float>("gaf.qsum", ((size_t)L * ga::C + L) * Y);
  float* msum = qsum + (size_t)L * ga::C;
  float* q = scratch<float>("gaf.q", (size_t)L * ga::H * ga::D);
  float* avg = scratch<float>("gaf.avg", (size_t)L * ga::H * ga::D);
  tu_gaInBf16(msa, msaMask, P(A + "/query_norm/scale", blk), P(A + "/query_norm/offset", blk),
              PH(A + "/attention/key_w", blk), PH(A + "/attention/value_w", blk), PH(A + "/attention/gating_w", blk),
              P(A + "/attention/gating_b", blk), kv, gate, qsum, msum, L, N, ROWS, STREAM);
  gaQueryK<<<L, ga::C, 0, STREAM>>>(qsum, L, Y, P(A + "/attention/query_w", blk), q);
  gaAttnK<<<L, 256, 0, STREAM>>>(kv, msaMask, q, avg, L, N);
  tu_gaOutBf16(gate, avg, PH(A + "/attention/output_w", blk), P(A + "/attention/output_b", blk),
               msa, L, N, ROWS_OUT, STREAM);
}

#endif  // !LF_EXTRA90_TU
}  // namespace extra90
