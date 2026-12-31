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
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
#endif
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

#ifndef LF_AF2_ROWQKVG90
#define LF_AF2_ROWQKVG90 1
#endif
#ifndef LF_AF2_ROWPACK
#define LF_AF2_ROWPACK 1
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
#if LF_AF2_ROWPACK
struct PackParams {
  CUtensorMap tm_w;          // W e4m3 [1024 n][256 k]: box {128, 128, 1}, 128 B swizzle
  CUtensorMap tm_qg;         // qg8 u8 {512, L, N}, strides {512, L*512}, box {128, 64, 1}, 128 B swizzle
  CUtensorMap mv8t;          // kvPack + 8192 as UINT32 {512, 4, rg4*KT*8}, strides {2048, 16384}, box {128, 4, 1}, NONE
  const __nv_bfloat16* msa;  // [N, L, 256] bf16
  const float* lnS;
  const float* lnO;
  const float* gb;           // [256] gate bias
  uint8_t* kvPack;           // [rg4, KT*8, 16384] u8: K8 [0..8191], V8T [8192..16383]
  unsigned* pvOvf;
  float sQ, sK, sV, sG, gbScale;
  int N, L, rg4, KT, totalTiles;
  int full, parts;
};
#endif
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline bool ready() { return false; }
inline void launch(Params* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
bool ready();
void launch(Params* p, int sms, cudaStream_t stream);
#endif
#if LF_AF2_ROWPACK
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline void launchPack(PackParams* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
void launchPack(PackParams* p, int sms, cudaStream_t stream);
#endif
#endif
}  // namespace rowqkvg90
