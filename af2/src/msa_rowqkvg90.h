// msa_rowqkvg90.h - Hopper (sm_90a): LayerNorm of the MSA rows and the row attention's Q/K/V/gate projection
// (--fp8 --approx), with the output written by bulk copies and the last, partly filled round split.
//
// Same arithmetic, input and output bytes as msa90::msaQkvgE8K<true, true> (msa_attn90_tu.cu). What differs:
//   * 256 rows a block (four product groups) and each group's normalised rows read eight at a time, so that a
//     warp waits for the card's memory twice a tile and not sixteen times;
//   * each 64 x 128 piece of the result is laid out in shared memory in the 128-byte swizzle (no bank conflicts)
//     and leaves by one bulk copy, so the products go on while it drains;
//   * 512 alignment rows by L residues are 2L tiles: at 200 residues 400 tiles on 132 blocks is three full rounds
//     and four tiles. The tiles of that last round are shared out by weight slab (up to eight blocks a tile).
//
// Opt-out: -DLF_AF2_ROWQKVG90=0.
// Adapted from msa_attn90_tu.cu and msa_colpack90_tu.cu (Beer-Ware License Rev. 42).
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

#ifndef LF_AF2_ROWQKVG90
#define LF_AF2_ROWQKVG90 1
#endif

namespace rowqkvg90 {
struct Params {
  CUtensorMap tm_w;          // W e4m3 [1024 n][256 k]: box {128, 128}, 128 B swizzle
  CUtensorMap tm_o;          // the output as bytes [rows][2048]: box {128, 64}, 128 B swizzle in shared memory
  const __nv_bfloat16* msa;  // [rows][256]
  const float* lnS;
  const float* lnO;
  const float* gb;           // [256] the gate's bias
  unsigned* pvOvf;
  float sQ, sK, sV, sG, gbScale;
  long long rows;
  int tiles;                 // of 256 rows
  int full, parts;           // tiles in whole rounds; blocks a tile of the last round is split over (1, 2, 4 or 8)
};
// False: the kernel is not in this program or not for this card.
bool ready();
void launch(Params* p, int sms, cudaStream_t stream);
}  // namespace rowqkvg90
