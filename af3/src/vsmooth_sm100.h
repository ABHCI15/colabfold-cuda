#pragma once
// Blackwell (sm_100a) 8-bit pair attention V-Smooth: exact static b_V = beta^T W_V deferral.
// Subtracts b_V in FP32 before E4M3 V quantization in tc5grid128::gridInTc2Vt8K and restores
// +b_V in FP32 in tc5a::flashTc after O / l (before sigmoid(gate)), preserving
// sum_j p_ij (V_j - b_V) / l_i + b_V = sum_j p_ij V_j / l_i.
// Compile-time switch only (default 0: compiled out, binary-exact to base).
#ifndef LF_VSMOOTH_SM100
#define LF_VSMOOTH_SM100 0
#endif
