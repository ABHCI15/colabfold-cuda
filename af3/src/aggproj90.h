#pragma once

// Hopper diffusion encoder, 128 -> 768. Set on both af3.cu and denoisegemm90_tu.cu.
#ifndef LF_AGG_PROJ90
#define LF_AGG_PROJ90 0
#endif
#if LF_AGG_PROJ90
namespace dgemm90 {
void tu_runAggProj(const half* x, const half* wPerm, half* out, int rows, cudaStream_t stream, bool usePdl);
}
#endif
