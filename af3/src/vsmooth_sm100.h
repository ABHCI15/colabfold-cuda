#pragma once
// Blackwell (sm_100a) 8-bit pair attention V-Smooth: exact static b_V = beta^T W_V deferral.
// Subtracts b_V in FP32 before E4M3 V quantization in tc5grid128::gridInTc2Vt8K and restores
// +b_V in FP32 in tc5a::flashTc after O / l (before sigmoid(gate)), preserving
// sum_j p_ij (V_j - b_V) / l_i + b_V = sum_j p_ij V_j / l_i.
// Compile-time switch only (default 0: compiled out, binary-exact to base).
#ifndef LF_VSMOOTH_SM100
#define LF_VSMOOTH_SM100 0
#endif
#if LF_VSMOOTH_SM100 && defined(__CUDACC__)
// Clamp b_V once per weight matrix in wideVCorrSm100K (0 hot-path cost) so the
// normalized E4M3 residual plus restored bias stays strictly finite in FP16
// (<= 448 + 32768 = 33216 < 65504) before flashTc's unchecked __floats2half2_rn cast.
// Non-finite b_V maps to 0.
static constexpr float LF_VSMOOTH_SM100_CAP = 32768.f;
__device__ __forceinline__ float lfVsmoothSm100Clamp(float v) {
  return isfinite(v) ? fminf(fmaxf(v, -LF_VSMOOTH_SM100_CAP), LF_VSMOOTH_SM100_CAP) : 0.f;
}
#endif
