// Ampere (sm_80..sm_88) INT8 IMMA + RHad64 fused PairTransition for RFD4-Proteina (P=384, H=768).
// Flat POD Params struct + standalone TU launch entrypoints (zero common.cuh bloat in TU).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#ifndef __CUDACC_RTC__
#include <type_traits>
#endif

#ifndef LF_RFD4P_I8_TRANS80
#define LF_RFD4P_I8_TRANS80 0
#endif

#ifndef LF_RFD4P_TRANS8_SM89
#define LF_RFD4P_TRANS8_SM89 0
#endif
#if LF_RFD4P_TRANS8_SM89 < 0 || LF_RFD4P_TRANS8_SM89 > 1
#error "LF_RFD4P_TRANS8_SM89 must be 0 or 1"
#endif

#define LF_RFD4P_I8_TRANS_ANY (LF_RFD4P_I8_TRANS80 || LF_RFD4P_TRANS8_SM89)

namespace rfd4p {
namespace trans_i8_80 {

inline constexpr int PT_P = 384;
inline constexpr int PT_H = 768;
// Guarded to N >= 192 (rows >= 36,864): below N=192 exact 16-bit cuBLASLt is faster on sm_80.
inline constexpr int PT_MIN_N = 192;
inline constexpr size_t PT_MIN_ROWS = (size_t)PT_MIN_N * (size_t)PT_MIN_N;

// Packed INT8 weight slab layout (16-byte aligned, single contiguous allocation):
//   [0 .. 294,912)         W1q: [6 chunks][12 k32][128 n][32 k] int8 (64-block RHad64 along K=384)
//   [294,912 .. 297,984)   sW1: [768] float per-column scale
//   [297,984 .. 592,896)   W2q: [3 outPass][12 blk64][2 k32][128 n][32 k] int8 (64-block RHad64 + kphys + nperm32)
//   [592,896 .. 594,432)   sW2: [384] float per-column scale (in nperm32 order)
constexpr size_t W1Q_BYTES = (size_t)PT_H * (size_t)PT_P;                // 294,912 B
constexpr size_t SW1_BYTES = (size_t)PT_H * sizeof(float);               //   3,072 B
constexpr size_t W2Q_BYTES = (size_t)PT_P * (size_t)PT_H;                // 294,912 B
constexpr size_t SW2_BYTES = (size_t)PT_P * sizeof(float);               //   1,536 B
constexpr size_t OFF_SW1   = W1Q_BYTES;                                  // 294,912
constexpr size_t OFF_W2Q   = OFF_SW1 + SW1_BYTES;                        // 297,984
constexpr size_t OFF_SW2   = OFF_W2Q + W2Q_BYTES;                        // 592,896
constexpr size_t PACKED_BYTES = OFF_SW2 + SW2_BYTES;                     // 594,432 B

static_assert((OFF_SW1 & 15u) == 0 && (OFF_W2Q & 15u) == 0 &&
              (OFF_SW2 & 15u) == 0 && (PACKED_BYTES & 15u) == 0,
              "all slab sections must be 16-byte aligned");

// Flat POD parameter struct (GCC 11 / nvcc ABI identical, no inheritance).
struct PackParams {
  const float* w1;     // [768, 384] f32 row-major
  const float* w2;     // [384, 768] f32 row-major
  uint8_t*     packed; // [PACKED_BYTES]
};

struct RunParams {
  half*         z;        // [rows, 384] f16 in-place residual
  const float2* stats;    // [rows] optional (mean, invStd) from triOut; nullptr => 2-pass inline LN
  const float*  lnW;      // [384] optional LN weight
  const float*  lnB;      // [384] optional LN bias
  const uint8_t* packed;  // [PACKED_BYTES]
  const float*  b1;       // [768] optional f32 bias
  const float*  b2;       // [384] optional f32 bias
  const float*  pairMask; // [rows] optional f32 mask (0.f => leave z untouched)
  size_t        rows;
};

#ifndef __CUDACC_RTC__
static_assert(std::is_standard_layout_v<PackParams> && std::is_trivially_copyable_v<PackParams>,
              "PackParams must be flat POD");
static_assert(std::is_standard_layout_v<RunParams> && std::is_trivially_copyable_v<RunParams>,
              "RunParams must be flat POD");

// Probes cudaFuncGetAttributes ptxVersion in [80, 89) (safe for sm_75-only builds on sm_80 hardware).
bool kernelReady();

// Packs W1 & W2 into `p.packed` on `stream` (CUDA-Graph safe when primed before capture).
void packWeights(const PackParams& p, cudaStream_t stream);

// Launches fused sm_80 INT8 IMMA + RHad64 PairTransition on `stream`.
// Returns false if unsupported (e.g., rows == 0 or kernel not ready).
bool launch(const RunParams& p, cudaStream_t stream);
#endif

}  // namespace trans_i8_80
}  // namespace rfd4p
