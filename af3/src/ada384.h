// The 384-channel pair block (OpenDDE) on an L40S in 8 bits: ada384_{pair,trans,attn}_tu.cu, run by ada384.cuh
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#ifndef LF_ADA384_REFINER
#define LF_ADA384_REFINER 0      // OpenDDE's refiner, whose pair the denoiser reads next: 0 all of it in 16-bit, 1 its last block, 2 none
#endif
#ifndef LF_ADA384
#define LF_ADA384 1      // 0: the pair's updates one by one (pairtrack.cuh)
#endif
namespace ada384 {
using half = __half;
using F8 = __nv_fp8_e4m3;
constexpr int C = 384, HEADS = 12;
constexpr float XN = 2.f;      // a normalised row's scale in E4M3
struct Attn { F8 *Q, *K, *V, *G, *bias; int NK, NQ; };      // [row, head, n, 32], K and V to NK keys; bias [head, NQ, NK]
struct Heads { const float *sc, *of; const F8* W; const float* inv; float* out; };      // the single track's 16 pair logits; out null: none
struct Next { const float *mask, *sc, *of; const F8* W; float alpha; F8 *a, *b, *t2; };      // the next block's outgoing triangle; a null: none
void triIn(const float* pair, const float* mask, const float* sc, const float* of, const F8* W, F8* a, F8* b, F8* t2, int n, int np, float alpha, unsigned* ovf, cudaStream_t s);
// (the product in E4M3, and what a stored 1 stands for in each tile of 64 x 64 pairs and channel: scale[tiles][tiles][C])
void product(const F8* A, const F8* B, F8* out, float* scale, int np, unsigned* ovf, cudaStream_t s);
void triOutIn(const F8* prod, const float* prodScale, const float* cSc, const float* cOf, const F8* Wout, const F8* t2, float* pair, const float* mask, const float* sc,
              const float* of, const F8* Win, F8* a, F8* b, F8* t2In, int n, int np, float alphaOut, float eps, float alphaIn, unsigned* ovf, cudaStream_t s);
void triOutRowIn(const F8* prod, const float* prodScale, const float* cSc, const float* cOf, const F8* Wout, const F8* t2, float* pair, const float* sc, const float* of,
                 const F8* Wq, const F8* Wb, const float* bInv, const Attn& o, int n, int np, float alphaOut, float eps, float alphaQ, float qScale, unsigned* ovf, cudaStream_t s);
void attn(const Attn& a, F8* out, int n, unsigned* ovf, cudaStream_t s);
void rowOutColIn(const F8* out, const F8* Wo, float* pair, const float* sc, const float* of, const F8* Wq, const F8* Wb, const float* bInv, const Attn& o,
                 int n, float alphaOut, float alphaQ, float qScale, unsigned* ovf, cudaStream_t s);
void colOutTrans(const F8* out, const F8* Wo, float alphaO, float* pair, const float* sc, const float* of, const F8* W1, const F8* W2, int n, int np, int I,
                 float a1, float a2, const Heads& h, const Next& x, unsigned* ovf, cudaStream_t s);
void absMax(const half* W, size_t n, unsigned* top, cudaStream_t s);
void packTN(const half* W, F8* out, int K, int N, float sc, cudaStream_t s);
void packTriIn(const half* Wp, const half* Wg, const half* Wl, F8* out, float sc, cudaStream_t s);
void packBias(const half* W, F8* out, float* inv, cudaStream_t s);
void packW1(const half* W, F8* out, int I, float s, cudaStream_t st);
void packW2(const half* W, F8* out, int I, float s, cudaStream_t st);
}  // namespace ada384
