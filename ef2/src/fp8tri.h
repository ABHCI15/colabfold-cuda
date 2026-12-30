// ESMFold2's triangle input kernel on e4m3 MMAs (triIn8K256, fp8tri.cu), compiled in a translation unit of its own:
// what ef2.cu's unit calls. The host side (trunk.cuh) decides when the form applies and prepares the e4m3 weight tiles.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#ifndef LF_EF2_TRIIN8_H16
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define LF_EF2_TRIIN8_H16 1
#else
#define LF_EF2_TRIIN8_H16 0
#endif
#endif
#ifndef LF_EF2_MMA8H_SM89
#define LF_EF2_MMA8H_SM89 0
#endif
#if LF_EF2_MMA8H_SM89 != 0 && LF_EF2_MMA8H_SM89 != 1
#error "LF_EF2_MMA8H_SM89 must be 0 or 1"
#endif
#ifndef LF_EF2_LD_PAD32_SM89
#define LF_EF2_LD_PAD32_SM89 0
#endif
#if LF_EF2_LD_PAD32_SM89 != 0 && LF_EF2_LD_PAD32_SM89 != 1
#error "LF_EF2_LD_PAD32_SM89 must be 0 or 1"
#endif
namespace f8t {
constexpr float XN_SCALE = 16.f, XN_SCALE_H = 0.5f;   // extra headroom for half sums, checked before E4M3 stores
// (RectMap's fields, af3/src/fused256.cuh: a rectangle of the pair's rows, read transposed under T, the a/b steps this launch makes)
struct Rect { int i0 = 0, J = 0, j0 = 0; size_t size = 0; bool T = false; int ab0 = 0, ab1 = -1; };
// the forms: 16 warps with the rows normed 32 at a time (the f16 kernel's sm_12x geometry), 8 warps whole, 4 warps of two
// row tiles - each 128 or 256 rows a block
enum Form { ROUNDS16 = 0, WHOLE8 = 1, TILES4 = 2 };
size_t triIn8Smem256(int form);
// the e4m3 weight tiles from the f16 ones (tileTriIn's layout at 16 columns: [tile][k][16]) -> [tile][16 n][C k] at a
// power-of-two scale s; n = 5 C C entries
void launchTriTiles8(const half* wt, __nv_fp8_e4m3* out, int C, float s, cudaStream_t stream);
// |w| over n halves into *out (an unsigned holding the float's bits, max'd), as a 256-block reduction
void launchAbsMaxHalf(const half* w, size_t n, unsigned* out, cudaStream_t stream);
// a, b e4m3 channel-major padded planes (their gated projections, masked); t2 the gating linear's raw output, e4m3
cudaError_t launchTriIn8_256(int form, bool pairBf16, unsigned* ovf, const float* pair, const float* mask, const float* lnScale,
                      const float* lnOffset, const __nv_fp8_e4m3* Wt8, float inv, __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, __nv_fp8_e4m3* t2,
                      int n, int np, size_t cs, Rect rm, cudaStream_t stream
#if LF_EF2_LD_PAD32_SM89
                      , int ldAB = 0
#endif
                      );
}
