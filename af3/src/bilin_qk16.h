// bilin_qk16.h - Load-time Bilinear QK rank-16 compression (D_QK: 32 -> 16, D_V = 32)
// for wide Hopper 16-bit pair attention (C in {256, 320, 384}, D = 32).
//
// Default OFF (LF_BILINEAR_QK_D16 = 0): zero SASS diff on all stock TUs.
// When enabled (--define=LF_BILINEAR_QK_D16=1):
//   - At model load (bilin_qk16::prepareModel(), 8-way parallel) with lazy fallback,
//     W_Q[h] W_K[h]^T (via QR + 32x32 one-sided Jacobi SVD in double) for each head h.
//   - If max_h relFro@16(h) <= LF_BILINEAR_QK_D16_THR / 100.0 (default 0.20), packs
//     [Q_16(C/2) | K_16(C/2) | V(C) | G(C)] (3*C cols) with symmetric Sigma_16^{1/2}
//     and H_16 Hadamard equalization into wpool<half> (freed by FORGET_HOOKS).
//   - Blocks above threshold stay 100% untouched stock D = 32.
#pragma once

#ifndef LF_BILINEAR_QK_D16
#define LF_BILINEAR_QK_D16 0
#endif

#ifndef LF_BILINEAR_QK_D16_THR
#define LF_BILINEAR_QK_D16_THR 20
#endif

#if LF_BILINEAR_QK_D16 && defined(__cplusplus)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#include <cuda_fp16.h>

namespace bilin_qk16 {

constexpr int D_FULL = 32;
constexpr int D_QK = 16;

inline float threshold() { return (float)LF_BILINEAR_QK_D16_THR * 0.01f; }

inline void mgsQr32(const double* W, int C, double* Q, double* R) {
  std::fill(Q, Q + (size_t)C * D_FULL, 0.0);
  std::fill(R, R + D_FULL * D_FULL, 0.0);
  std::vector<double> v(C);
  for (int j = 0; j < D_FULL; ++j) {
    for (int i = 0; i < C; ++i) { v[i] = W[i * D_FULL + j]; }
    // Two-pass Modified Gram-Schmidt for machine-precision orthogonality.
    for (int pass = 0; pass < 2; ++pass) {
      for (int k = 0; k < j; ++k) {
        double dot = 0.0;
        for (int i = 0; i < C; ++i) { dot += Q[i * D_FULL + k] * v[i]; }
        R[k * D_FULL + j] += dot;
        for (int i = 0; i < C; ++i) { v[i] -= dot * Q[i * D_FULL + k]; }
      }
    }
    double nrm2 = 0.0;
    for (int i = 0; i < C; ++i) { nrm2 += v[i] * v[i]; }
    const double nrm = std::sqrt(nrm2);
    if (nrm > 1e-12) {
      R[j * D_FULL + j] = nrm;
      const double inv = 1.0 / nrm;
      for (int i = 0; i < C; ++i) { Q[i * D_FULL + j] = v[i] * inv; }
    }
  }
}

// One-sided Jacobi SVD of 32x32 matrix M: outputs A (= U*Sigma), V, and singular values s[32].
inline void jacobiSvd32(const double* M, double* A, double* V, double* s) {
  std::copy(M, M + D_FULL * D_FULL, A);
  std::fill(V, V + D_FULL * D_FULL, 0.0);
  for (int i = 0; i < D_FULL; ++i) { V[i * D_FULL + i] = 1.0; }

  for (int sweep = 0; sweep < 40; ++sweep) {
    int rotated = 0;
    for (int p = 0; p < D_FULL - 1; ++p) {
      for (int q = p + 1; q < D_FULL; ++q) {
        double app = 0.0, aqq = 0.0, apq = 0.0;
        for (int i = 0; i < D_FULL; ++i) {
          const double ap = A[i * D_FULL + p], aq = A[i * D_FULL + q];
          app += ap * ap;
          aqq += aq * aq;
          apq += ap * aq;
        }
        if (std::fabs(apq) <= 1e-14 * std::sqrt(app * aqq)) { continue; }
        ++rotated;
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double sn = t * c;
        for (int i = 0; i < D_FULL; ++i) {
          const double ap = A[i * D_FULL + p], aq = A[i * D_FULL + q];
          A[i * D_FULL + p] = c * ap - sn * aq;
          A[i * D_FULL + q] = sn * ap + c * aq;
          const double vp = V[i * D_FULL + p], vq = V[i * D_FULL + q];
          V[i * D_FULL + p] = c * vp - sn * vq;
          V[i * D_FULL + q] = sn * vp + c * vq;
        }
      }
    }
    if (rotated == 0) { break; }
  }
  for (int j = 0; j < D_FULL; ++j) {
    double nrm2 = 0.0;
    for (int i = 0; i < D_FULL; ++i) { const double x = A[i * D_FULL + j]; nrm2 += x * x; }
    s[j] = std::sqrt(nrm2);
  }
}

// Compresses host FP16 Wq [C, 4*C] into out3c [C, 3*C] = [Q_16(C/2) | K_16(C/2) | V(C) | G(C)]
// if max_h relFro@16(h) <= thr. Returns true iff compressed.
inline bool compressHost(const half* Wq, int C, int heads, half* out3c, float thr = threshold(),
                         float* outMaxErr = nullptr) {
  if (heads * D_FULL != C || (C != 256 && C != 320 && C != 384)) { return false; }
  const int Wq16 = heads * D_QK;  // C / 2
  const int N3 = 3 * C;
  const int N4 = 4 * C;

  std::vector<double> wqH((size_t)C * D_FULL), wkH((size_t)C * D_FULL);
  std::vector<double> Qq((size_t)C * D_FULL), Qk((size_t)C * D_FULL);
  std::vector<double> U16((size_t)C * D_QK), V16((size_t)C * D_QK);
  double Rq[D_FULL * D_FULL], Rk[D_FULL * D_FULL], M[D_FULL * D_FULL];
  double A[D_FULL * D_FULL], V[D_FULL * D_FULL], s[D_FULL];

  // 16x16 normalized Walsh-Hadamard matrix H_16[r][c] = 0.25 * (-1)^{popcount(r & c)}
  double H16[D_QK][D_QK];
  for (int r = 0; r < D_QK; ++r) {
    for (int c = 0; c < D_QK; ++c) {
      H16[r][c] = (__builtin_parity(r & c) ? -0.25 : 0.25);
    }
  }

  double maxRel = 0.0;
  for (int h = 0; h < heads; ++h) {
    for (int k = 0; k < C; ++k) {
      const half* row = Wq + (size_t)k * N4;
      for (int d = 0; d < D_FULL; ++d) {
        const double qf = (double)__half2float(row[h * D_FULL + d]);
        const double kf = (double)__half2float(row[C + h * D_FULL + d]);
        if (!std::isfinite(qf) || !std::isfinite(kf)) { return false; }
        wqH[(size_t)k * D_FULL + d] = qf;
        wkH[(size_t)k * D_FULL + d] = kf;
      }
    }
    mgsQr32(wqH.data(), C, Qq.data(), Rq);
    mgsQr32(wkH.data(), C, Qk.data(), Rk);

    double tot2 = 0.0;
    for (int i = 0; i < D_FULL; ++i) {
      for (int j = 0; j < D_FULL; ++j) {
        double sum = 0.0;
        for (int t = 0; t < D_FULL; ++t) { sum += Rq[i * D_FULL + t] * Rk[j * D_FULL + t]; }
        M[i * D_FULL + j] = sum;
        tot2 += sum * sum;
      }
    }
    if (!std::isfinite(tot2)) { return false; }
    if (tot2 <= 1e-24) {
      for (int k = 0; k < C; ++k) {
        for (int r = 0; r < D_QK; ++r) {
          out3c[(size_t)k * N3 + h * D_QK + r] = __float2half(0.f);
          out3c[(size_t)k * N3 + Wq16 + h * D_QK + r] = __float2half(0.f);
        }
      }
      continue;
    }

    jacobiSvd32(M, A, V, s);
    for (int j = 0; j < D_FULL; ++j) {
      if (!std::isfinite(s[j]) || s[j] < 0.0) { return false; }
    }
    std::array<int, D_FULL> ord;
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return s[a] > s[b]; });

    double tail2 = 0.0, all2 = 0.0;
    for (int r = 0; r < D_FULL; ++r) {
      const double sv = s[ord[r]];
      all2 += sv * sv;
      if (r >= D_QK) { tail2 += sv * sv; }
    }
    if (!std::isfinite(all2) || !std::isfinite(tail2)) { return false; }
    const double rel = (all2 > 1e-24) ? std::sqrt(tail2 / all2) : 0.0;
    if (!std::isfinite(rel)) { return false; }
    if (rel > maxRel) { maxRel = rel; }
    if (rel > (double)thr) {
      if (outMaxErr) { *outMaxErr = (float)maxRel; }
      return false;
    }

    std::fill(U16.begin(), U16.end(), 0.0);
    std::fill(V16.begin(), V16.end(), 0.0);
    for (int r = 0; r < D_QK; ++r) {
      const int j = ord[r];
      const double sr = s[j];
      if (sr <= 1e-15) { continue; }
      const double invSr = 1.0 / sr;
      const double rt = std::sqrt(sr);
      for (int k = 0; k < C; ++k) {
        double uSum = 0.0, vSum = 0.0;
        for (int t = 0; t < D_FULL; ++t) {
          uSum += Qq[(size_t)k * D_FULL + t] * (A[t * D_FULL + j] * invSr);
          vSum += Qk[(size_t)k * D_FULL + t] * V[t * D_FULL + j];
        }
        U16[(size_t)k * D_QK + r] = uSum * rt;
        V16[(size_t)k * D_QK + r] = vSum * rt;
      }
    }

    for (int k = 0; k < C; ++k) {
      for (int c = 0; c < D_QK; ++c) {
        double qv = 0.0, kv = 0.0;
        for (int r = 0; r < D_QK; ++r) {
          qv += U16[(size_t)k * D_QK + r] * H16[r][c];
          kv += V16[(size_t)k * D_QK + r] * H16[r][c];
        }
        if (!std::isfinite(qv) || !std::isfinite(kv) || std::fabs(qv) > 65504.0 || std::fabs(kv) > 65504.0) { return false; }
        out3c[(size_t)k * N3 + h * D_QK + c] = __float2half((float)qv);
        out3c[(size_t)k * N3 + Wq16 + h * D_QK + c] = __float2half((float)kv);
      }
    }
  }

  // Copy V and G verbatim into [C .. 3*C).
  for (int k = 0; k < C; ++k) {
    const half* srcVG = Wq + (size_t)k * N4 + 2 * C;
    half* dstVG = out3c + (size_t)k * N3 + C;
    std::copy(srcVG, srcVG + 2 * C, dstVG);
  }
  if (outMaxErr) { *outMaxErr = (float)maxRel; }
  return true;
}

}  // namespace bilin_qk16
#endif
