// B200 diffusion output projections. Linked only by the AF3 main translation unit.
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "h90_api.h"

namespace tc5diff16 {

struct Args {
  void* act;
  const half *gate, *scale, *shift;
  half* out;
  const unsigned long long* offsets;  // live LF_DT_OFF, in half elements
  int rows, K, period, ldg, lds;
  float alpha;
  bool raw, act16, tanhGate, a2, drop;
};

LF_SM100_FALSE(bool configure());
LF_SM100_ACTION(void pack(const half* w, half* dst, int K, cudaStream_t stream));
LF_SM100_ACTION(void launch(const CUtensorMap& x, const CUtensorMap& w, int tile, Args a, cudaStream_t stream));

}  // namespace tc5diff16
