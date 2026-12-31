// fg2r48l2.h - GeForce/Workstation Blackwell (sm_120 / sm_121, Ada sm_89-ready) 2-CTA/SM 42 KB
// 48-wide token diffusion attention (all AF3-family models: OpenDDE, Chai-1, Protenix-2, Mol-1,
// IntelliFold-2, OpenBind-0, Boltz-2, RF3; both uint8_t E4M3 x2 and half outputs).
// Separate translation unit (fg2r48l2_tu.cu) so af3.cu stays minimal and -DLF_FG2R48_L2_SM12=0
// restores stock SASS 100% bit-exact. Pure sm_80+/sm_89+ mma.sync + cp.async + ldmatrix (ZERO TMA).
//
// Scope control:
//   -DLF_FG2R48_L2_SM12=0 : compiled out (0 SASS diff vs stock)
//   -DLF_FG2R48_L2_SM12=1 : (default) exact FP32 P*V (R1_F32_48) in default/--no-fp8 on sm_120/sm_121
//                           and on sm_120 >176 SMs (PRO 6000) & sm_121 under --approx; 2x HMMA.F16 P*V
//                           (R1_A16_48) under --approx on sm_120 <=176 SMs (RTX 5090)
//   -DLF_FG2R48_L2_SM12=2 : exact FP32 P*V (R1_F32_48) everywhere (including --approx)
//   -DLF_FG2R48_L2_SM12=3 : enable R1_A16_48 under --approx on all sm_120 (including >176 SMs)
#pragma once
#ifndef LF_FG2R48_L2_SM12
#define LF_FG2R48_L2_SM12 1
#endif
#ifndef LF_FG2R48_L2_SM89
#define LF_FG2R48_L2_SM89 1
#endif
// Ampere half output (gated or QKV_ONLY). 0 off (default), 1 sm_86/87, 2 sm_80, 3 both.
// SM12=0 disables the entire TU. Ampere dispatch uses FP32 P*V even with --approx.
// E4M3 output stays on sm_89/120/121 and E4M3 bias stays on sm_89.
#ifndef LF_FG2R48_L2_SM8X
#define LF_FG2R48_L2_SM8X 0
#endif
#if LF_FG2R48_L2_SM8X < 0 || LF_FG2R48_L2_SM8X > 3
#error "LF_FG2R48_L2_SM8X must be in 0..3"
#endif
#line 21
#ifndef LF_DIFF_BIAS_E8_SM89
#define LF_DIFF_BIAS_E8_SM89 0
#endif
#ifndef LF_CHAI_DIFF_SM12
#define LF_CHAI_DIFF_SM12 1
#endif
#if LF_FG2R48_L2_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined(LF_BUILD_NO_SM8X_120) && LF_BUILD_NO_SM8X_120
#include <cstdio>
#include <cstdlib>
#endif

namespace fg2r48l2 {
constexpr int D = 48;
constexpr int WARPS = 4;
constexpr int MT = 2;
constexpr int BQ = 16 * MT * WARPS;                                // 128 queries/CTA
constexpr int BK = 48;
constexpr int MINB = 2;                                            // 2 CTAs/SM in 100 KB SMEM
constexpr size_t KV_BYTES = (size_t)BK * D * 2;                    // 4,608 B per matrix (K or V, zero pad)
constexpr size_t STAGE = 2 * KV_BYTES + (size_t)BQ * BK * 2;       // 21,504 B
constexpr size_t SMEM = 2 * STAGE;                                 // 43,008 B (42.0 KB)

#if defined(LF_BUILD_NO_SM8X_120) && LF_BUILD_NO_SM8X_120
inline bool ready(int) { return false; }
#if LF_FG2R48_L2_SM8X
#define FG2R48L2_SM8X_HOST 1
inline void launchHalfSm8x(bool, const half*, const half*, int, half*,
                           int, int, float, const float*, size_t, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2r48l2::launchHalfSm8x called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#else
#define FG2R48L2_SM8X_HOST 0
#endif
inline void launchOut8(bool, const half*, const half*, int, uint8_t*,
                       int, int, float, const float*, size_t, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2r48l2::launchOut8 called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchHalf(bool, const half*, const half*, int, half*,
                       int, int, float, const float*, size_t, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2r48l2::launchHalf called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#ifndef LF_TOK_PACK12
#define LF_TOK_PACK12 1
#endif
#ifndef LF_TOK_PACK_SM89
#define LF_TOK_PACK_SM89 1
#endif
#ifndef LF_TOK_PACK12_HI_SM12
#define LF_TOK_PACK12_HI_SM12 1
#endif
#if LF_TOK_PACK12
constexpr size_t PACK_SMEM = 8 * KV_BYTES + (size_t)BQ * BK * 2;
static_assert(2 * (PACK_SMEM + 1024) <= 100 << 10, "two blocks an SM");
constexpr size_t packBlocks(int n, size_t pairs) { return ((size_t)((n + 31) / 32) * pairs + WARPS - 1) / WARPS; }
inline bool readyPack(int) { return false; }
template <class OT>
inline void launchPack(bool, const half*, const half*, int, OT*, int, int, float, const float*,
                       size_t, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2r48l2::launchPack called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#endif
#if LF_CHAI_DIFF_SM12
inline bool readyQkvOnly(int) { return false; }
inline void launchHalfQkvOnly(bool, const half*, const half*, int, half*,
                              int, int, float, const float*, size_t, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2r48l2::launchHalfQkvOnly called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#if LF_TOK_PACK12
inline bool readyPackQkvOnly(int) { return false; }
inline void launchPackHalfQkvOnly(bool, const half*, const half*, int, half*,
                                  int, int, float, const float*, size_t, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2r48l2::launchPackHalfQkvOnly called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#endif
#endif
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM89
inline bool readyE8(int) { return false; }
inline void launchOut8E8(bool, const half*, const uint8_t*, int, uint8_t*,
                         int, int, float, const float*, size_t, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2r48l2::launchOut8E8 called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchHalfE8(bool, const half*, const uint8_t*, int, half*,
                         int, int, float, const float*, size_t, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2r48l2::launchHalfE8 called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#if LF_TOK_PACK12
inline bool readyPackE8(int) { return false; }
template <class OT>
inline void launchPackE8(bool, const half*, const uint8_t*, int, OT*, int, int, float,
                         const float*, size_t, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2r48l2::launchPackE8 called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#endif
#endif
#else
// Check the loaded code and configure dynamic SMEM outside graph capture.
// Probe both P*V variants for half on Ampere, and for both outputs on Ada and Blackwell.
bool ready(int cc);

#if LF_FG2R48_L2_SM8X
// nvcc lists virtual targets in ascending order. Omit the Ampere caller if
// even the lowest target is newer, retaining it for mixed or unknown lists.
#define FG2R48L2_FIRST_IMPL(first, ...) first
#define FG2R48L2_FIRST(...) FG2R48L2_FIRST_IMPL(__VA_ARGS__, 0)
#if !defined(__CUDA_ARCH_LIST__) || FG2R48L2_FIRST(__CUDA_ARCH_LIST__) <= 870
#define FG2R48L2_SM8X_HOST 1
void launchHalfSm8x(bool qkvOnly, const half* qkvg, const half* bias, int biasStride, half* out,
                    int n, int heads, float scale, const float* qBias, size_t rows,
                    cudaStream_t stream);
#else
#define FG2R48L2_SM8X_HOST 0
#endif
#undef FG2R48L2_FIRST
#undef FG2R48L2_FIRST_IMPL
#else
#define FG2R48L2_SM8X_HOST 0
#endif
#line 48
void launchOut8(bool useA16, const half* qkvg, const half* bias, int biasStride, uint8_t* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                unsigned* pvOvf, cudaStream_t stream);

void launchHalf(bool useA16, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                unsigned* pvOvf, cudaStream_t stream);

#ifndef LF_TOK_PACK12
#define LF_TOK_PACK12 1       // (tokpack12.cuh)
#endif
#ifndef LF_TOK_PACK_SM89
#define LF_TOK_PACK_SM89 1
#endif
#ifndef LF_TOK_PACK12_HI_SM12
#define LF_TOK_PACK12_HI_SM12 1  // 1: enable fg2r48l2 PACK on high-SM sm_120 (sms >= 170) when packed takes fewer waves
#endif
#if LF_TOK_PACK12
// the packed form (fg2r48K's PACK): one pair of K, V stages for each of two (head, sample) pairs, one bias stage: 48 KB, two blocks an SM
constexpr size_t PACK_SMEM = 8 * KV_BYTES + (size_t)BQ * BK * 2;
static_assert(2 * (PACK_SMEM + 1024) <= 100 << 10, "two blocks an SM");
constexpr size_t packBlocks(int n, size_t pairs) { return ((size_t)((n + 31) / 32) * pairs + WARPS - 1) / WARPS; }      // (a block spans two pairs at most from 65 queries)
bool readyPack(int cc); // as ready(): sm_120 (or sm_89 if LF_TOK_PACK_SM89) code and the shared memory; once, outside capture
template <class OT>
void launchPack(bool useA16, const half* qkvg, const half* bias, int biasStride, OT* out, int n, int heads, float scale, const float* qBias,
                size_t rows, unsigned* pvOvf, cudaStream_t stream);
#endif
#if LF_CHAI_DIFF_SM12
bool readyQkvOnly(int cc);
void launchHalfQkvOnly(bool useA16, const half* qkv, const half* bias, int biasStride, half* out,
                       int n, int heads, float scale, const float* qBias, size_t rows,
                       unsigned* pvOvf, cudaStream_t stream);
#if LF_TOK_PACK12
bool readyPackQkvOnly(int cc);
void launchPackHalfQkvOnly(bool useA16, const half* qkv, const half* bias, int biasStride, half* out,
                           int n, int heads, float scale, const float* qBias, size_t rows,
                           unsigned* pvOvf, cudaStream_t stream);
#endif
#endif
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM89
// Returns true iff native sm_89 device code for both FP16 (ready(89)) and E4M3 bias paths is configured.
bool readyE8(int cc);
void launchOut8E8(bool useA16, const half* qkvg, const uint8_t* biasE8, int biasStride, uint8_t* out,
                  int n, int heads, float scale, const float* qBias, size_t rows,
                  unsigned* pvOvf, cudaStream_t stream);
void launchHalfE8(bool useA16, const half* qkvg, const uint8_t* biasE8, int biasStride, half* out,
                  int n, int heads, float scale, const float* qBias, size_t rows,
                  unsigned* pvOvf, cudaStream_t stream);
#if LF_TOK_PACK12
bool readyPackE8(int cc);
template <class OT>
void launchPackE8(bool useA16, const half* qkvg, const uint8_t* biasE8, int biasStride, OT* out, int n, int heads, float scale,
                  const float* qBias, size_t rows, unsigned* pvOvf, cudaStream_t stream);
#endif
#endif
#endif
}  // namespace fg2r48l2
#endif
