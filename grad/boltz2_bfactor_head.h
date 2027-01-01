// Pure-CPU bit-exact host linear forward/backward helpers for Boltz-2's B-factor head
// (Boltz2Recipe::trunkSingleHead in grad/recipe_boltz2.h).
//
// Host C++ builds select AVX-512F, AVX2 or scalar at run time. Keep the
// original order of each double-precision sum and avoid FMA contraction.
// A standalone CUDA translation unit uses the scalar implementation.
#pragma once

// In a split build the CUDA driver needs only these declarations. The
// .cpp file instantiates both precisions using the host compiler.
#if defined(__CUDACC__) && defined(LF_GRAD_B2_BFACTOR_HOST) && LF_GRAD_B2_BFACTOR_HOST
namespace b2 {
template <class R>
void bfactorLinearForward(int, int, int, const R*, const R*, const R*, double*);
template <class R>
void bfactorLinearBackward(int, int, int, const R*, const R*, const double*, double*, double*, double*) noexcept;
}  // namespace b2
#else
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#if defined(__CUDACC__)
#undef B2_BFACTOR_X86_AVX2
#define B2_BFACTOR_X86_AVX2 0
#undef B2_BFACTOR_X86_AVX512
#define B2_BFACTOR_X86_AVX512 0
#else
#if !defined(B2_BFACTOR_X86_AVX2)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
     (defined(__clang__) && __clang_major__ >= 10))
#define B2_BFACTOR_X86_AVX2 1
#else
#define B2_BFACTOR_X86_AVX2 0
#endif
#endif
#if !B2_BFACTOR_X86_AVX2
#undef B2_BFACTOR_X86_AVX512
#define B2_BFACTOR_X86_AVX512 0
#elif !defined(B2_BFACTOR_X86_AVX512)
#if defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || \
     (defined(__clang__) && __clang_major__ >= 10))
#define B2_BFACTOR_X86_AVX512 1
#else
#define B2_BFACTOR_X86_AVX512 0
#endif
#endif
#endif

#if (B2_BFACTOR_X86_AVX2 || B2_BFACTOR_X86_AVX512) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace b2 {
namespace bfactor_detail {

#if B2_BFACTOR_X86_AVX2 && !defined(__CUDACC__)
inline bool cpuHasAvx2() noexcept {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
}
#endif

#if B2_BFACTOR_X86_AVX512 && !defined(__CUDACC__)
inline bool cpuHasAvx512F() noexcept {
  static const bool yes = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx512f") != 0;
  }();
  return yes;
}
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define B2_BF_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define B2_BF_NO_CONTRACT
#endif

template <class R>
B2_BF_NO_CONTRACT inline void forwardScalar(int n, int Cs, int bfBins,
                                            const R* __restrict__ sData,
                                            const R* __restrict__ wData,
                                            const R* __restrict__ bData,
                                            double* __restrict__ lgData) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (n <= 0 || Cs < 0 || bfBins <= 0) return;
  for (int t = 0; t < n; ++t) {
    const R* sRow = sData + (size_t)t * (size_t)Cs;
    double* lgRow = lgData + (size_t)t * (size_t)bfBins;
    int k = 0;
    for (; k <= bfBins - 4; k += 4) {
      const R* w0 = wData + (size_t)(k + 0) * (size_t)Cs;
      const R* w1 = wData + (size_t)(k + 1) * (size_t)Cs;
      const R* w2 = wData + (size_t)(k + 2) * (size_t)Cs;
      const R* w3 = wData + (size_t)(k + 3) * (size_t)Cs;
      double v0 = (double)bData[k + 0], v1 = (double)bData[k + 1],
             v2 = (double)bData[k + 2], v3 = (double)bData[k + 3];
      for (int q = 0; q < Cs; ++q) {
        const double sq = (double)sRow[q];
        v0 += sq * (double)w0[q];
        v1 += sq * (double)w1[q];
        v2 += sq * (double)w2[q];
        v3 += sq * (double)w3[q];
      }
      lgRow[k + 0] = v0;
      lgRow[k + 1] = v1;
      lgRow[k + 2] = v2;
      lgRow[k + 3] = v3;
    }
    for (; k < bfBins; ++k) {
      const R* wRow = wData + (size_t)k * (size_t)Cs;
      double v = (double)bData[k];
      for (int q = 0; q < Cs; ++q) v += (double)sRow[q] * (double)wRow[q];
      lgRow[k] = v;
    }
  }
}

template <class R>
B2_BF_NO_CONTRACT inline void backwardScalar(int n, int Cs, int bfBins,
                                             const R* __restrict__ sData,
                                             const R* __restrict__ wData,
                                             const double* __restrict__ glData,
                                             double* __restrict__ dsData,
                                             double* __restrict__ gWData,
                                             double* __restrict__ gBData) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (n <= 0 || Cs < 0 || bfBins <= 0) return;
  for (int t = 0; t < n; ++t) {
    const R* sRow = sData + (size_t)t * (size_t)Cs;
    const double* glRow = glData + (size_t)t * (size_t)bfBins;
    double* dsRow = dsData + (size_t)t * (size_t)Cs;
    int k = 0;
    for (; k <= bfBins - 4; k += 4) {
      const double g0 = glRow[k + 0], g1 = glRow[k + 1], g2 = glRow[k + 2], g3 = glRow[k + 3];
      if (g0 == 0.0 && g1 == 0.0 && g2 == 0.0 && g3 == 0.0) continue;
      if (g0 != 0.0 && g1 != 0.0 && g2 != 0.0 && g3 != 0.0) {
        gBData[k + 0] += g0; gBData[k + 1] += g1; gBData[k + 2] += g2; gBData[k + 3] += g3;
        const R* w0 = wData + (size_t)(k + 0) * (size_t)Cs;
        const R* w1 = wData + (size_t)(k + 1) * (size_t)Cs;
        const R* w2 = wData + (size_t)(k + 2) * (size_t)Cs;
        const R* w3 = wData + (size_t)(k + 3) * (size_t)Cs;
        double* gw0 = gWData + (size_t)(k + 0) * (size_t)Cs;
        double* gw1 = gWData + (size_t)(k + 1) * (size_t)Cs;
        double* gw2 = gWData + (size_t)(k + 2) * (size_t)Cs;
        double* gw3 = gWData + (size_t)(k + 3) * (size_t)Cs;
        for (int q = 0; q < Cs; ++q) {
          const double sq = (double)sRow[q];
          double dq = dsRow[q];
          dq += g0 * (double)w0[q]; gw0[q] += g0 * sq;
          dq += g1 * (double)w1[q]; gw1[q] += g1 * sq;
          dq += g2 * (double)w2[q]; gw2[q] += g2 * sq;
          dq += g3 * (double)w3[q]; gw3[q] += g3 * sq;
          dsRow[q] = dq;
        }
      } else {
        for (int j = 0; j < 4; ++j) {
          const double gk = glRow[k + j];
          if (gk == 0.0) continue;
          gBData[k + j] += gk;
          const R* wRow = wData + (size_t)(k + j) * (size_t)Cs;
          double* gWRow = gWData + (size_t)(k + j) * (size_t)Cs;
          for (int q = 0; q < Cs; ++q) {
            dsRow[q] += gk * (double)wRow[q];
            gWRow[q] += gk * (double)sRow[q];
          }
        }
      }
    }
    for (; k < bfBins; ++k) {
      const double gk = glRow[k];
      if (gk == 0.0) continue;
      gBData[k] += gk;
      const R* wRow = wData + (size_t)k * (size_t)Cs;
      double* gWRow = gWData + (size_t)k * (size_t)Cs;
      for (int q = 0; q < Cs; ++q) {
        dsRow[q] += gk * (double)wRow[q];
        gWRow[q] += gk * (double)sRow[q];
      }
    }
  }
}

#if B2_BFACTOR_X86_AVX2 && !defined(__CUDACC__)
template <class R>
__attribute__((target("avx2"))) B2_BF_NO_CONTRACT
inline __m256d load4AsPd(const R* p) noexcept {
  if constexpr (std::is_same_v<R, float>) {
    return _mm256_cvtps_pd(_mm_loadu_ps(p));
  } else {
    return _mm256_loadu_pd(p);
  }
}

template <class R>
__attribute__((target("avx2"))) B2_BF_NO_CONTRACT
inline void forwardAvx2(int n, int Cs, int bfBins,
                        const R* __restrict__ sData,
                        const R* __restrict__ wData,
                        const R* __restrict__ bData,
                        double* __restrict__ lgData) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (n <= 0 || Cs < 0 || bfBins <= 0) return;
  const size_t padBins = ((size_t)bfBins + 3u) & ~size_t(3u);
  std::vector<double> wT((size_t)Cs * padBins, 0.0);
  std::vector<double> bD(padBins, 0.0);
  for (int k = 0; k < bfBins; ++k) {
    bD[(size_t)k] = (double)bData[k];
    const R* wRow = wData + (size_t)k * (size_t)Cs;
    for (int q = 0; q < Cs; ++q) wT[(size_t)q * padBins + (size_t)k] = (double)wRow[q];
  }
  const double* wTp = wT.data();
  const double* bDp = bD.data();
  const int kVec = bfBins & ~3;
  int t = 0;
  for (; t <= n - 4; t += 4) {
    const R* s0 = sData + (size_t)(t + 0) * (size_t)Cs;
    const R* s1 = sData + (size_t)(t + 1) * (size_t)Cs;
    const R* s2 = sData + (size_t)(t + 2) * (size_t)Cs;
    const R* s3 = sData + (size_t)(t + 3) * (size_t)Cs;
    double* lg0 = lgData + (size_t)(t + 0) * (size_t)bfBins;
    double* lg1 = lgData + (size_t)(t + 1) * (size_t)bfBins;
    double* lg2 = lgData + (size_t)(t + 2) * (size_t)bfBins;
    double* lg3 = lgData + (size_t)(t + 3) * (size_t)bfBins;
    int k = 0;
    for (; k <= kVec - 8; k += 8) {
      __m256d a00 = _mm256_loadu_pd(bDp + k), a01 = _mm256_loadu_pd(bDp + k + 4);
      __m256d a10 = a00, a11 = a01;
      __m256d a20 = a00, a21 = a01;
      __m256d a30 = a00, a31 = a01;
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        const __m256d w0 = _mm256_loadu_pd(wp);
        const __m256d w1 = _mm256_loadu_pd(wp + 4);
        const __m256d x0 = _mm256_set1_pd((double)s0[q]);
        const __m256d x1 = _mm256_set1_pd((double)s1[q]);
        const __m256d x2 = _mm256_set1_pd((double)s2[q]);
        const __m256d x3 = _mm256_set1_pd((double)s3[q]);
        a00 = _mm256_add_pd(a00, _mm256_mul_pd(x0, w0));
        a01 = _mm256_add_pd(a01, _mm256_mul_pd(x0, w1));
        a10 = _mm256_add_pd(a10, _mm256_mul_pd(x1, w0));
        a11 = _mm256_add_pd(a11, _mm256_mul_pd(x1, w1));
        a20 = _mm256_add_pd(a20, _mm256_mul_pd(x2, w0));
        a21 = _mm256_add_pd(a21, _mm256_mul_pd(x2, w1));
        a30 = _mm256_add_pd(a30, _mm256_mul_pd(x3, w0));
        a31 = _mm256_add_pd(a31, _mm256_mul_pd(x3, w1));
      }
      _mm256_storeu_pd(lg0 + k, a00); _mm256_storeu_pd(lg0 + k + 4, a01);
      _mm256_storeu_pd(lg1 + k, a10); _mm256_storeu_pd(lg1 + k + 4, a11);
      _mm256_storeu_pd(lg2 + k, a20); _mm256_storeu_pd(lg2 + k + 4, a21);
      _mm256_storeu_pd(lg3 + k, a30); _mm256_storeu_pd(lg3 + k + 4, a31);
    }
    for (; k < kVec; k += 4) {
      __m256d a0 = _mm256_loadu_pd(bDp + k);
      __m256d a1 = a0, a2 = a0, a3 = a0;
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        const __m256d w0 = _mm256_loadu_pd(wp);
        a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_set1_pd((double)s0[q]), w0));
        a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_set1_pd((double)s1[q]), w0));
        a2 = _mm256_add_pd(a2, _mm256_mul_pd(_mm256_set1_pd((double)s2[q]), w0));
        a3 = _mm256_add_pd(a3, _mm256_mul_pd(_mm256_set1_pd((double)s3[q]), w0));
      }
      _mm256_storeu_pd(lg0 + k, a0);
      _mm256_storeu_pd(lg1 + k, a1);
      _mm256_storeu_pd(lg2 + k, a2);
      _mm256_storeu_pd(lg3 + k, a3);
    }
    for (; k < bfBins; ++k) {
      double a0 = bDp[k], a1 = a0, a2 = a0, a3 = a0;
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        const double wv = *wp;
        a0 += (double)s0[q] * wv;
        a1 += (double)s1[q] * wv;
        a2 += (double)s2[q] * wv;
        a3 += (double)s3[q] * wv;
      }
      lg0[k] = a0; lg1[k] = a1; lg2[k] = a2; lg3[k] = a3;
    }
  }
  for (; t < n; ++t) {
    const R* s0 = sData + (size_t)t * (size_t)Cs;
    double* lg0 = lgData + (size_t)t * (size_t)bfBins;
    int k = 0;
    for (; k <= kVec - 8; k += 8) {
      __m256d a0 = _mm256_loadu_pd(bDp + k), a1 = _mm256_loadu_pd(bDp + k + 4);
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        const __m256d x0 = _mm256_set1_pd((double)s0[q]);
        a0 = _mm256_add_pd(a0, _mm256_mul_pd(x0, _mm256_loadu_pd(wp)));
        a1 = _mm256_add_pd(a1, _mm256_mul_pd(x0, _mm256_loadu_pd(wp + 4)));
      }
      _mm256_storeu_pd(lg0 + k, a0); _mm256_storeu_pd(lg0 + k + 4, a1);
    }
    for (; k < kVec; k += 4) {
      __m256d a0 = _mm256_loadu_pd(bDp + k);
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_set1_pd((double)s0[q]), _mm256_loadu_pd(wp)));
      }
      _mm256_storeu_pd(lg0 + k, a0);
    }
    for (; k < bfBins; ++k) {
      double a0 = bDp[k];
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) a0 += (double)s0[q] * (*wp);
      lg0[k] = a0;
    }
  }
}

template <class R>
__attribute__((target("avx2"))) B2_BF_NO_CONTRACT
inline void backwardAvx2(int n, int Cs, int bfBins,
                         const R* __restrict__ sData,
                         const R* __restrict__ wData,
                         const double* __restrict__ glData,
                         double* __restrict__ dsData,
                         double* __restrict__ gWData,
                         double* __restrict__ gBData) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (n <= 0 || Cs < 0 || bfBins <= 0) return;
  for (int t = 0; t < n; ++t) {
    const R* sRow = sData + (size_t)t * (size_t)Cs;
    const double* glRow = glData + (size_t)t * (size_t)bfBins;
    double* dsRow = dsData + (size_t)t * (size_t)Cs;
    int k = 0;
    for (; k <= bfBins - 4; k += 4) {
      const double g0 = glRow[k + 0], g1 = glRow[k + 1], g2 = glRow[k + 2], g3 = glRow[k + 3];
      if (g0 == 0.0 && g1 == 0.0 && g2 == 0.0 && g3 == 0.0) continue;
      if (g0 != 0.0 && g1 != 0.0 && g2 != 0.0 && g3 != 0.0) {
        gBData[k + 0] += g0; gBData[k + 1] += g1; gBData[k + 2] += g2; gBData[k + 3] += g3;
        const R* w0 = wData + (size_t)(k + 0) * (size_t)Cs;
        const R* w1 = wData + (size_t)(k + 1) * (size_t)Cs;
        const R* w2 = wData + (size_t)(k + 2) * (size_t)Cs;
        const R* w3 = wData + (size_t)(k + 3) * (size_t)Cs;
        double* gw0 = gWData + (size_t)(k + 0) * (size_t)Cs;
        double* gw1 = gWData + (size_t)(k + 1) * (size_t)Cs;
        double* gw2 = gWData + (size_t)(k + 2) * (size_t)Cs;
        double* gw3 = gWData + (size_t)(k + 3) * (size_t)Cs;
        const __m256d vg0 = _mm256_set1_pd(g0), vg1 = _mm256_set1_pd(g1);
        const __m256d vg2 = _mm256_set1_pd(g2), vg3 = _mm256_set1_pd(g3);
        int q = 0;
        for (; q <= Cs - 4; q += 4) {
          const __m256d vsq = load4AsPd(sRow + q);
          __m256d vdq = _mm256_loadu_pd(dsRow + q);
          vdq = _mm256_add_pd(vdq, _mm256_mul_pd(vg0, load4AsPd(w0 + q)));
          _mm256_storeu_pd(gw0 + q, _mm256_add_pd(_mm256_loadu_pd(gw0 + q), _mm256_mul_pd(vg0, vsq)));
          vdq = _mm256_add_pd(vdq, _mm256_mul_pd(vg1, load4AsPd(w1 + q)));
          _mm256_storeu_pd(gw1 + q, _mm256_add_pd(_mm256_loadu_pd(gw1 + q), _mm256_mul_pd(vg1, vsq)));
          vdq = _mm256_add_pd(vdq, _mm256_mul_pd(vg2, load4AsPd(w2 + q)));
          _mm256_storeu_pd(gw2 + q, _mm256_add_pd(_mm256_loadu_pd(gw2 + q), _mm256_mul_pd(vg2, vsq)));
          vdq = _mm256_add_pd(vdq, _mm256_mul_pd(vg3, load4AsPd(w3 + q)));
          _mm256_storeu_pd(gw3 + q, _mm256_add_pd(_mm256_loadu_pd(gw3 + q), _mm256_mul_pd(vg3, vsq)));
          _mm256_storeu_pd(dsRow + q, vdq);
        }
        for (; q < Cs; ++q) {
          const double sq = (double)sRow[q];
          double dq = dsRow[q];
          dq += g0 * (double)w0[q]; gw0[q] += g0 * sq;
          dq += g1 * (double)w1[q]; gw1[q] += g1 * sq;
          dq += g2 * (double)w2[q]; gw2[q] += g2 * sq;
          dq += g3 * (double)w3[q]; gw3[q] += g3 * sq;
          dsRow[q] = dq;
        }
      } else {
        for (int j = 0; j < 4; ++j) {
          const double gk = glRow[k + j];
          if (gk == 0.0) continue;
          gBData[k + j] += gk;
          const R* wRow = wData + (size_t)(k + j) * (size_t)Cs;
          double* gWRow = gWData + (size_t)(k + j) * (size_t)Cs;
          const __m256d vgk = _mm256_set1_pd(gk);
          int q = 0;
          for (; q <= Cs - 4; q += 4) {
            _mm256_storeu_pd(dsRow + q, _mm256_add_pd(_mm256_loadu_pd(dsRow + q), _mm256_mul_pd(vgk, load4AsPd(wRow + q))));
            _mm256_storeu_pd(gWRow + q, _mm256_add_pd(_mm256_loadu_pd(gWRow + q), _mm256_mul_pd(vgk, load4AsPd(sRow + q))));
          }
          for (; q < Cs; ++q) {
            dsRow[q] += gk * (double)wRow[q];
            gWRow[q] += gk * (double)sRow[q];
          }
        }
      }
    }
    for (; k < bfBins; ++k) {
      const double gk = glRow[k];
      if (gk == 0.0) continue;
      gBData[k] += gk;
      const R* wRow = wData + (size_t)k * (size_t)Cs;
      double* gWRow = gWData + (size_t)k * (size_t)Cs;
      const __m256d vgk = _mm256_set1_pd(gk);
      int q = 0;
      for (; q <= Cs - 4; q += 4) {
        _mm256_storeu_pd(dsRow + q, _mm256_add_pd(_mm256_loadu_pd(dsRow + q), _mm256_mul_pd(vgk, load4AsPd(wRow + q))));
        _mm256_storeu_pd(gWRow + q, _mm256_add_pd(_mm256_loadu_pd(gWRow + q), _mm256_mul_pd(vgk, load4AsPd(sRow + q))));
      }
      for (; q < Cs; ++q) {
        dsRow[q] += gk * (double)wRow[q];
        gWRow[q] += gk * (double)sRow[q];
      }
    }
  }
}
#endif  // B2_BFACTOR_X86_AVX2

#if B2_BFACTOR_X86_AVX512 && !defined(__CUDACC__)
template <class R>
__attribute__((target("avx512f"))) B2_BF_NO_CONTRACT
inline __m512d load8AsPd(const R* p) noexcept {
  if constexpr (std::is_same_v<R, float>) {
    return _mm512_cvtps_pd(_mm256_loadu_ps(p));
  } else {
    return _mm512_loadu_pd(p);
  }
}

template <class R>
__attribute__((target("avx512f"))) B2_BF_NO_CONTRACT
inline void forwardAvx512(int n, int Cs, int bfBins,
                          const R* __restrict__ sData,
                          const R* __restrict__ wData,
                          const R* __restrict__ bData,
                          double* __restrict__ lgData) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (n <= 0 || Cs < 0 || bfBins <= 0) return;
  const size_t padBins = ((size_t)bfBins + 7u) & ~size_t(7u);
  std::vector<double> wT((size_t)Cs * padBins, 0.0);
  std::vector<double> bD(padBins, 0.0);
  for (int k = 0; k < bfBins; ++k) {
    bD[(size_t)k] = (double)bData[k];
    const R* wRow = wData + (size_t)k * (size_t)Cs;
    for (int q = 0; q < Cs; ++q) wT[(size_t)q * padBins + (size_t)k] = (double)wRow[q];
  }
  const double* wTp = wT.data();
  const double* bDp = bD.data();
  const int kVec = bfBins & ~7;
  const int kRem = bfBins - kVec;
  const __mmask8 remMask = (kRem > 0) ? (uint8_t)((1u << kRem) - 1u) : 0u;
  int t = 0;
  for (; t <= n - 4; t += 4) {
    const R* s0 = sData + (size_t)(t + 0) * (size_t)Cs;
    const R* s1 = sData + (size_t)(t + 1) * (size_t)Cs;
    const R* s2 = sData + (size_t)(t + 2) * (size_t)Cs;
    const R* s3 = sData + (size_t)(t + 3) * (size_t)Cs;
    double* lg0 = lgData + (size_t)(t + 0) * (size_t)bfBins;
    double* lg1 = lgData + (size_t)(t + 1) * (size_t)bfBins;
    double* lg2 = lgData + (size_t)(t + 2) * (size_t)bfBins;
    double* lg3 = lgData + (size_t)(t + 3) * (size_t)bfBins;
    int k = 0;
    for (; k <= kVec - 16; k += 16) {
      __m512d a00 = _mm512_loadu_pd(bDp + k), a01 = _mm512_loadu_pd(bDp + k + 8);
      __m512d a10 = a00, a11 = a01;
      __m512d a20 = a00, a21 = a01;
      __m512d a30 = a00, a31 = a01;
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        const __m512d w0 = _mm512_loadu_pd(wp);
        const __m512d w1 = _mm512_loadu_pd(wp + 8);
        const __m512d x0 = _mm512_set1_pd((double)s0[q]);
        const __m512d x1 = _mm512_set1_pd((double)s1[q]);
        const __m512d x2 = _mm512_set1_pd((double)s2[q]);
        const __m512d x3 = _mm512_set1_pd((double)s3[q]);
        a00 = _mm512_add_pd(a00, _mm512_mul_pd(x0, w0));
        a01 = _mm512_add_pd(a01, _mm512_mul_pd(x0, w1));
        a10 = _mm512_add_pd(a10, _mm512_mul_pd(x1, w0));
        a11 = _mm512_add_pd(a11, _mm512_mul_pd(x1, w1));
        a20 = _mm512_add_pd(a20, _mm512_mul_pd(x2, w0));
        a21 = _mm512_add_pd(a21, _mm512_mul_pd(x2, w1));
        a30 = _mm512_add_pd(a30, _mm512_mul_pd(x3, w0));
        a31 = _mm512_add_pd(a31, _mm512_mul_pd(x3, w1));
      }
      _mm512_storeu_pd(lg0 + k, a00); _mm512_storeu_pd(lg0 + k + 8, a01);
      _mm512_storeu_pd(lg1 + k, a10); _mm512_storeu_pd(lg1 + k + 8, a11);
      _mm512_storeu_pd(lg2 + k, a20); _mm512_storeu_pd(lg2 + k + 8, a21);
      _mm512_storeu_pd(lg3 + k, a30); _mm512_storeu_pd(lg3 + k + 8, a31);
    }
    for (; k < kVec; k += 8) {
      __m512d a0 = _mm512_loadu_pd(bDp + k);
      __m512d a1 = a0, a2 = a0, a3 = a0;
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        const __m512d w0 = _mm512_loadu_pd(wp);
        a0 = _mm512_add_pd(a0, _mm512_mul_pd(_mm512_set1_pd((double)s0[q]), w0));
        a1 = _mm512_add_pd(a1, _mm512_mul_pd(_mm512_set1_pd((double)s1[q]), w0));
        a2 = _mm512_add_pd(a2, _mm512_mul_pd(_mm512_set1_pd((double)s2[q]), w0));
        a3 = _mm512_add_pd(a3, _mm512_mul_pd(_mm512_set1_pd((double)s3[q]), w0));
      }
      _mm512_storeu_pd(lg0 + k, a0);
      _mm512_storeu_pd(lg1 + k, a1);
      _mm512_storeu_pd(lg2 + k, a2);
      _mm512_storeu_pd(lg3 + k, a3);
    }
    if (kRem > 0) {
      __m512d a0 = _mm512_loadu_pd(bDp + k);
      __m512d a1 = a0, a2 = a0, a3 = a0;
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        const __m512d w0 = _mm512_loadu_pd(wp);
        a0 = _mm512_add_pd(a0, _mm512_mul_pd(_mm512_set1_pd((double)s0[q]), w0));
        a1 = _mm512_add_pd(a1, _mm512_mul_pd(_mm512_set1_pd((double)s1[q]), w0));
        a2 = _mm512_add_pd(a2, _mm512_mul_pd(_mm512_set1_pd((double)s2[q]), w0));
        a3 = _mm512_add_pd(a3, _mm512_mul_pd(_mm512_set1_pd((double)s3[q]), w0));
      }
      _mm512_mask_storeu_pd(lg0 + k, remMask, a0);
      _mm512_mask_storeu_pd(lg1 + k, remMask, a1);
      _mm512_mask_storeu_pd(lg2 + k, remMask, a2);
      _mm512_mask_storeu_pd(lg3 + k, remMask, a3);
    }
  }
  for (; t < n; ++t) {
    const R* s0 = sData + (size_t)t * (size_t)Cs;
    double* lg0 = lgData + (size_t)t * (size_t)bfBins;
    int k = 0;
    for (; k <= kVec - 16; k += 16) {
      __m512d a0 = _mm512_loadu_pd(bDp + k), a1 = _mm512_loadu_pd(bDp + k + 8);
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        const __m512d x0 = _mm512_set1_pd((double)s0[q]);
        a0 = _mm512_add_pd(a0, _mm512_mul_pd(x0, _mm512_loadu_pd(wp)));
        a1 = _mm512_add_pd(a1, _mm512_mul_pd(x0, _mm512_loadu_pd(wp + 8)));
      }
      _mm512_storeu_pd(lg0 + k, a0); _mm512_storeu_pd(lg0 + k + 8, a1);
    }
    for (; k < kVec; k += 8) {
      __m512d a0 = _mm512_loadu_pd(bDp + k);
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        a0 = _mm512_add_pd(a0, _mm512_mul_pd(_mm512_set1_pd((double)s0[q]), _mm512_loadu_pd(wp)));
      }
      _mm512_storeu_pd(lg0 + k, a0);
    }
    if (kRem > 0) {
      __m512d a0 = _mm512_loadu_pd(bDp + k);
      const double* wp = wTp + k;
      for (int q = 0; q < Cs; ++q, wp += padBins) {
        a0 = _mm512_add_pd(a0, _mm512_mul_pd(_mm512_set1_pd((double)s0[q]), _mm512_loadu_pd(wp)));
      }
      _mm512_mask_storeu_pd(lg0 + k, remMask, a0);
    }
  }
}

template <class R>
__attribute__((target("avx512f"))) B2_BF_NO_CONTRACT
inline void backwardAvx512(int n, int Cs, int bfBins,
                           const R* __restrict__ sData,
                           const R* __restrict__ wData,
                           const double* __restrict__ glData,
                           double* __restrict__ dsData,
                           double* __restrict__ gWData,
                           double* __restrict__ gBData) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (n <= 0 || Cs < 0 || bfBins <= 0) return;
  for (int t = 0; t < n; ++t) {
    const R* sRow = sData + (size_t)t * (size_t)Cs;
    const double* glRow = glData + (size_t)t * (size_t)bfBins;
    double* dsRow = dsData + (size_t)t * (size_t)Cs;
    int k = 0;
    for (; k <= bfBins - 4; k += 4) {
      const double g0 = glRow[k + 0], g1 = glRow[k + 1], g2 = glRow[k + 2], g3 = glRow[k + 3];
      if (g0 == 0.0 && g1 == 0.0 && g2 == 0.0 && g3 == 0.0) continue;
      if (g0 != 0.0 && g1 != 0.0 && g2 != 0.0 && g3 != 0.0) {
        gBData[k + 0] += g0; gBData[k + 1] += g1; gBData[k + 2] += g2; gBData[k + 3] += g3;
        const R* w0 = wData + (size_t)(k + 0) * (size_t)Cs;
        const R* w1 = wData + (size_t)(k + 1) * (size_t)Cs;
        const R* w2 = wData + (size_t)(k + 2) * (size_t)Cs;
        const R* w3 = wData + (size_t)(k + 3) * (size_t)Cs;
        double* gw0 = gWData + (size_t)(k + 0) * (size_t)Cs;
        double* gw1 = gWData + (size_t)(k + 1) * (size_t)Cs;
        double* gw2 = gWData + (size_t)(k + 2) * (size_t)Cs;
        double* gw3 = gWData + (size_t)(k + 3) * (size_t)Cs;
        const __m512d vg0 = _mm512_set1_pd(g0), vg1 = _mm512_set1_pd(g1);
        const __m512d vg2 = _mm512_set1_pd(g2), vg3 = _mm512_set1_pd(g3);
        int q = 0;
        for (; q <= Cs - 8; q += 8) {
          const __m512d vsq = load8AsPd(sRow + q);
          __m512d vdq = _mm512_loadu_pd(dsRow + q);
          vdq = _mm512_add_pd(vdq, _mm512_mul_pd(vg0, load8AsPd(w0 + q)));
          _mm512_storeu_pd(gw0 + q, _mm512_add_pd(_mm512_loadu_pd(gw0 + q), _mm512_mul_pd(vg0, vsq)));
          vdq = _mm512_add_pd(vdq, _mm512_mul_pd(vg1, load8AsPd(w1 + q)));
          _mm512_storeu_pd(gw1 + q, _mm512_add_pd(_mm512_loadu_pd(gw1 + q), _mm512_mul_pd(vg1, vsq)));
          vdq = _mm512_add_pd(vdq, _mm512_mul_pd(vg2, load8AsPd(w2 + q)));
          _mm512_storeu_pd(gw2 + q, _mm512_add_pd(_mm512_loadu_pd(gw2 + q), _mm512_mul_pd(vg2, vsq)));
          vdq = _mm512_add_pd(vdq, _mm512_mul_pd(vg3, load8AsPd(w3 + q)));
          _mm512_storeu_pd(gw3 + q, _mm512_add_pd(_mm512_loadu_pd(gw3 + q), _mm512_mul_pd(vg3, vsq)));
          _mm512_storeu_pd(dsRow + q, vdq);
        }
        for (; q < Cs; ++q) {
          const double sq = (double)sRow[q];
          double dq = dsRow[q];
          dq += g0 * (double)w0[q]; gw0[q] += g0 * sq;
          dq += g1 * (double)w1[q]; gw1[q] += g1 * sq;
          dq += g2 * (double)w2[q]; gw2[q] += g2 * sq;
          dq += g3 * (double)w3[q]; gw3[q] += g3 * sq;
          dsRow[q] = dq;
        }
      } else {
        for (int j = 0; j < 4; ++j) {
          const double gk = glRow[k + j];
          if (gk == 0.0) continue;
          gBData[k + j] += gk;
          const R* wRow = wData + (size_t)(k + j) * (size_t)Cs;
          double* gWRow = gWData + (size_t)(k + j) * (size_t)Cs;
          const __m512d vgk = _mm512_set1_pd(gk);
          int q = 0;
          for (; q <= Cs - 8; q += 8) {
            _mm512_storeu_pd(dsRow + q, _mm512_add_pd(_mm512_loadu_pd(dsRow + q), _mm512_mul_pd(vgk, load8AsPd(wRow + q))));
            _mm512_storeu_pd(gWRow + q, _mm512_add_pd(_mm512_loadu_pd(gWRow + q), _mm512_mul_pd(vgk, load8AsPd(sRow + q))));
          }
          for (; q < Cs; ++q) {
            dsRow[q] += gk * (double)wRow[q];
            gWRow[q] += gk * (double)sRow[q];
          }
        }
      }
    }
    for (; k < bfBins; ++k) {
      const double gk = glRow[k];
      if (gk == 0.0) continue;
      gBData[k] += gk;
      const R* wRow = wData + (size_t)k * (size_t)Cs;
      double* gWRow = gWData + (size_t)k * (size_t)Cs;
      const __m512d vgk = _mm512_set1_pd(gk);
      int q = 0;
      for (; q <= Cs - 8; q += 8) {
        _mm512_storeu_pd(dsRow + q, _mm512_add_pd(_mm512_loadu_pd(dsRow + q), _mm512_mul_pd(vgk, load8AsPd(wRow + q))));
        _mm512_storeu_pd(gWRow + q, _mm512_add_pd(_mm512_loadu_pd(gWRow + q), _mm512_mul_pd(vgk, load8AsPd(sRow + q))));
      }
      for (; q < Cs; ++q) {
        dsRow[q] += gk * (double)wRow[q];
        gWRow[q] += gk * (double)sRow[q];
      }
    }
  }
}
#endif  // B2_BFACTOR_X86_AVX512

#undef B2_BF_NO_CONTRACT

}  // namespace bfactor_detail

template <class R>
void bfactorLinearForward(int n, int Cs, int bfBins,
                                 const R* __restrict__ sData,
                                 const R* __restrict__ wData,
                                 const R* __restrict__ bData,
                                 double* __restrict__ lgData) {
  if (n <= 0 || Cs < 0 || bfBins <= 0) return;
#if B2_BFACTOR_X86_AVX512 && !defined(__CUDACC__)
  if (Cs >= 8 && bfBins >= 8 && bfactor_detail::cpuHasAvx512F()) {
    bfactor_detail::forwardAvx512(n, Cs, bfBins, sData, wData, bData, lgData);
    return;
  }
#endif
#if B2_BFACTOR_X86_AVX2 && !defined(__CUDACC__)
  if (Cs >= 4 && bfBins >= 4 && bfactor_detail::cpuHasAvx2()) {
    bfactor_detail::forwardAvx2(n, Cs, bfBins, sData, wData, bData, lgData);
    return;
  }
#endif
  bfactor_detail::forwardScalar(n, Cs, bfBins, sData, wData, bData, lgData);
}

template <class R>
void bfactorLinearBackward(int n, int Cs, int bfBins,
                                  const R* __restrict__ sData,
                                  const R* __restrict__ wData,
                                  const double* __restrict__ glData,
                                  double* __restrict__ dsData,
                                  double* __restrict__ gWData,
                                  double* __restrict__ gBData) noexcept {
  if (n <= 0 || Cs < 0 || bfBins <= 0) return;
#if B2_BFACTOR_X86_AVX512 && !defined(__CUDACC__)
  if (Cs >= 8 && bfactor_detail::cpuHasAvx512F()) {
    bfactor_detail::backwardAvx512(n, Cs, bfBins, sData, wData, glData, dsData, gWData, gBData);
    return;
  }
#endif
#if B2_BFACTOR_X86_AVX2 && !defined(__CUDACC__)
  if (Cs >= 4 && bfactor_detail::cpuHasAvx2()) {
    bfactor_detail::backwardAvx2(n, Cs, bfBins, sData, wData, glData, dsData, gWData, gBData);
    return;
  }
#endif
  bfactor_detail::backwardScalar(n, Cs, bfBins, sData, wData, glData, dsData, gWData, gBData);
}

}  // namespace b2
#endif  // split host implementation
