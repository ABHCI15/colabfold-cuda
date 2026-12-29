// Wide grid output projection. The weight map names the same [K,C] mirror as linear().
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace tc5gridout {

struct Params {
  CUtensorMap x, w;
  __nv_bfloat16* pair;
  const float* bias;
  unsigned n, first, rows, count;
  int layout;
};

int configure(int width, bool halfInput);
cudaError_t launch(const Params& p, int width, bool halfInput, int clusters, cudaStream_t stream);

}  // namespace tc5gridout
