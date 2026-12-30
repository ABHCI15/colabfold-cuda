// af2_flash80.h - Dedicated Ampere (sm_80 A100) High-Occupancy Zero-Padding XOR-Swizzled Flash Attention (D=32):
//   - RR=2, WARPS=2, MT=2 (128 threads/CTA), BQ=64, BK=64, D=32.
//   - Zero-padding XOR-swizzled SMEM: 48 KB (NB=false) / 32 KB (NB=true) vs stock flashGrid2R's 58 KB!
//     -> Unlocks 3 blocks/SM = 12 warps/SM (+50% occupancy vs stock BK=64's 2 blk/SM = 8 warps/SM) on A100 (164 KB)!
//   - Same arithmetic as stock flashGrid2R<32,2,64,2,2,NB,false,B16,true> (ACC16, LF_SPEC_RISE16=4, ex2h2),
//     plus active pvOvf sticky overflow guard and 0 spills.
//   - Defers biased (!NB) n < 768 to upstream flash80v2 (16w/SM BK=32) when LF_FLASH80_V2=1; handles all
//     unbiased (NB=true) MSA Column Attention and all biased n >= 768.
// Compile-time switches:
//   - LF_AF2_SM8X=0    : disables all default-mode sm_80/sm_89 AF2 paths (empty TU)
//   - LF_AF2_FLASH80=0 : disables af2Flash80K alone (empty TU)
// Adapted from af3/src/flash.cuh (THE BEER-WARE LICENSE, Revision 42).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>

#ifndef LF_AF2_SM8X
#define LF_AF2_SM8X 1
#endif
#ifndef LF_AF2_FLASH80
#define LF_AF2_FLASH80 LF_AF2_SM8X
#endif

namespace flash80 {

#if LF_AF2_FLASH80
bool tu_ready();

bool tu_flash80(bool noBias, bool outBf16,
                const half* qkvg, const half* bias, int biasStride,
                void* out, int n, int heads, size_t rows, float scale,
                unsigned* pvOvf, cudaStream_t stream);

#if !defined(LF_FLASH80_TU)
inline bool on() {
  static LF_TLS int st = -1;
  if (st < 0) {
    if (ccOf() != 80) {
      st = 0;
    } else {
      int dev = 0, perSm = 0;
      const bool memOk = (cudaGetDevice(&dev) == cudaSuccess) &&
                         (cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess) &&
                         (perSm >= 150528);  // >= 3 * (49152 + 1024) on A100 164 KB SMEM/SM -> 3 blk/SM
      st = (memOk && tu_ready()) ? 1 : 0;
    }
  }
  return st == 1;
}
#endif
#else
#if !defined(LF_FLASH80_TU)
inline bool on() { return false; }
#endif
#endif

}  // namespace flash80
