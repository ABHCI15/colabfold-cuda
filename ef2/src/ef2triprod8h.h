// ef2triprod8h.h - Ada (sm_89, consumer/workstation excluding L4 and 142-SM datacenter cards)
// mma.sync.m16n8k32.f16.e4m3.e4m3.f16 (660.6 TF/s) periodic-FP32-promoted C=256 triangle contraction
// for cf-ef2 (--fp8 --approx=2) with Cauchy-Schwarz downscale-only prescaled projection tiles.
// Default OFF (-DLF_EF2_TRIPROD8H_SM89=0).
#pragma once
#ifndef LF_EF2_TRIPROD8H_SM89
#define LF_EF2_TRIPROD8H_SM89 0
#endif
#if LF_EF2_TRIPROD8H_SM89 != 0 && LF_EF2_TRIPROD8H_SM89 != 1
#error "LF_EF2_TRIPROD8H_SM89 must be 0 or 1"
#endif
#ifndef LF_EF2_TRIPROD8H_PROD8_SM89
#define LF_EF2_TRIPROD8H_PROD8_SM89 0
#endif
#if LF_EF2_TRIPROD8H_PROD8_SM89 != 0 && LF_EF2_TRIPROD8H_PROD8_SM89 != 1
#error "LF_EF2_TRIPROD8H_PROD8_SM89 must be 0 or 1"
#endif
#if LF_EF2_TRIPROD8H_PROD8_SM89 && !LF_EF2_TRIPROD8H_SM89
#warning "LF_EF2_TRIPROD8H_PROD8_SM89=1 requires LF_EF2_TRIPROD8H_SM89=1; ignoring"
#endif
#if defined(LF_EF2_LD_PAD32_SM89) && LF_EF2_LD_PAD32_SM89 && !LF_EF2_TRIPROD8H_SM89
#warning "LF_EF2_LD_PAD32_SM89=1 requires LF_EF2_TRIPROD8H_SM89=1; ignoring"
#endif
#if LF_EF2_TRIPROD8H_SM89
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
namespace ef2triprod8h {
constexpr size_t SMEM_PROD = 49152u;
constexpr int MIN_NP = 256;
bool ready();
int triPadLp(int L);
void computeScales(const float* lnS, const float* lnO, const half* Wp, int C,
                   float* sc, int* sh, cudaStream_t stream);
void packTiles8Sc(const half* wt, const float* sc, __nv_fp8_e4m3* out,
                  int C, float s, cudaStream_t stream);
bool launchProd(const __nv_fp8_e4m3* a, const __nv_fp8_e4m3* b, __nv_bfloat16* p,
                int np, int ld, size_t csA, int ldC, size_t csC,
                int C, float alpha, const float* epi, unsigned* ovf, cudaStream_t stream);
#if LF_EF2_TRIPROD8H_PROD8_SM89
bool ready8();
bool launchProd8(const __nv_fp8_e4m3* a, const __nv_fp8_e4m3* b, uint8_t* p8,
                 int np, int ld, size_t csA, int ldC, size_t csC,
                 int C, float alpha, const float* epi, unsigned* ovf, cudaStream_t stream);
#endif
}  // namespace ef2triprod8h
#endif
