#pragma once

#ifndef LF_TC5_GRID_WIDE
#define LF_TC5_GRID_WIDE 0
#endif

#if LF_TC5_GRID_WIDE && !LF_PAIR_FP16
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "h90_api.h"

namespace tc5gridwide {

// Only the model weights have stable addresses before gridAttention chooses its chunks.
struct Maps {
  CUtensorMap proj, bias;
};

struct Args {
  const void* pair;
  const float *scale, *offset, *gate;
  half *out, *bias;
  int n, stride;
  unsigned begin, end, writeEnd;
  bool tr, swap;
};

LF_SM100_FALSE(bool probe(int C));
LF_SM100_UNSUP(cudaError_t pack(const half* q, const half* k, const half* v, const half* g, const half* b,
                 half* dst, int C, cudaStream_t stream));
LF_SM100_UNSUP(cudaError_t launch(int C, const Maps& maps, Args args, cudaStream_t stream));

}  // namespace tc5gridwide
#endif
