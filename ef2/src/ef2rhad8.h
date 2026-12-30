// ef2rhad8.h - Default-OFF sm_80+ RHad64+INT8 hybrid denoiser kernels (separate TU ef2rhad8_tu.cu):
//   - LF_EF2_DN8 : RHad64+INT8 hybrid token-block GEMM bitmask (1=FFN+attnOut, 2=V|G, 4=singleProjections)
#pragma once

#ifndef LF_EF2_DN8
#define LF_EF2_DN8 0
#endif
#if LF_EF2_DN8 < 0 || LF_EF2_DN8 > 7
#error "LF_EF2_DN8 must be in 0..7"
#endif
#ifndef LF_EF2_DN8_SWITCH_MILLI
#define LF_EF2_DN8_SWITCH_MILLI 0
#endif
#ifndef LF_EF2_DN8_MIN_M
#define LF_EF2_DN8_MIN_M 384
#endif

#if LF_EF2_DN8
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ef2dn8 {
constexpr size_t SMEM_128 = 49152;   // 3 * (128 + 128) * 64 B
constexpr size_t SMEM_64  = 36864;   // 3 * (64 + 128) * 64 B

bool ready(int cc);

void packRhadI8ColW(const half* w, int8_t* w8, float* colScale,
                    int K, int N, int srcLd, int srcColOff, cudaStream_t stream);
void packUpSwiI8W(const half* wup, int8_t* w8, float* colScale,
                  int K, int Hd, cudaStream_t stream);
void packDownBlk64I8W(const half* wdn, int8_t* w8, float* blkScale,
                      int Hd, int C, cudaStream_t stream);
void packQK16(const half* wqkvg, half* wqk, int C, cudaStream_t stream);

void quantRow768(const half* x, int8_t* x8, float* xScale, int M,
                 uint32_t* ovf, cudaStream_t stream);

void launchAdaLN768(bool hasO, bool writeH16, bool oHalf,
                    float* a, const half* g, const float* gb, const half* sh,
                    half* xh, int8_t* x8, float* xScale,
                    int ld, const void* o, const half* og, const float* ogb,
                    int T1, int S, uint32_t* ovf, cudaStream_t stream);

void launchI8Gemm(const int8_t* x8, const float* xScale,
                  const int8_t* w8, const float* wScale,
                  half* y, int M, int N, int K, int ldy,
                  uint32_t* ovf, cudaStream_t stream);

void launchUpSwiI8(const int8_t* x8, const float* xScale,
                   const int8_t* w8, const float* wScale,
                   int8_t* gh8, float* ghScale, int M, int K, int Hd,
                   uint32_t* ovf, cudaStream_t stream);

void launchDownBlk64(const int8_t* gh8, const float* ghScale,
                     const int8_t* w8, const float* blkScale,
                     half* o, int M, int C, int Hd,
                     uint32_t* ovf, cudaStream_t stream);
}  // namespace ef2dn8
#endif
