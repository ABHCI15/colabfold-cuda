#pragma once
// Ada (sm_89) 8-bit pair attention V-Smooth: exact static b_V = beta^T W_V deferral.
// Subtracts b_V before E4M3 quantization of V and restores +b_V in FP32 after O / l
// (before sigmoid(gate)), preserving sum_j p_ij (V_j - b_V) + b_V = sum_j p_ij V_j.
// Compile-time switch only (default 0: compiled out, byte-exact to base).
#ifndef LF_VSMOOTH_SM89
#define LF_VSMOOTH_SM89 0
#endif
