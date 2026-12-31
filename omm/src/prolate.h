// The prolate spheroidal wave function psi_0^c on [-1,1], and what ESP builds from it. Host C++, double precision.
//
// psi_0^c is the eigenfunction of smallest eigenvalue of  L = -d/dx (1-x^2) d/dx + c^2 x^2, which in the normalised
// Legendre basis Pb_n = sqrt(n+1/2) P_n is symmetric tridiagonal over even n alone:
//   L[n][n]   = n(n+1) + c^2 (2n^2+2n-1) / ((2n+3)(2n-1))
//   L[n][n+2] = c^2 (n+1)(n+2) / ((2n+3) sqrt((2n+1)(2n+5)))
// solved by inverse iteration (L is positive definite; the gap to the next even eigenvalue is ~3x, so it converges
// in a few dozen steps). The kernels never see the Legendre series: they evaluate psi as a polynomial in u = x^2
// (Horner), fitted here by Chebyshev interpolation in u - as omm/ref/prolate.py does in numpy.
#pragma once
#include <array>
#include <climits>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace omm {

namespace prolate_detail {

struct GL160 {
    std::vector<double> gx, gw;
};

// 160-point Gauss-Legendre nodes and weights on [-1,1] (pure constant independent of c, terms, degree).
inline const GL160& gl160() {
    static const GL160 tbl = [] {
        GL160 r;
        const int Q = 160; r.gx.resize(Q); r.gw.resize(Q);
        for (int i = 0; i < Q; i++) {
            double x = std::cos(M_PI * (i + 0.75) / (Q + 0.5)), dp = 0;
            for (int it = 0; it < 100; it++) {
                double p0 = 1, p1 = x;
                for (int n = 2; n <= Q; n++) { double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2; }
                dp = Q * (x * p1 - p0) / (x * x - 1);
                double dx = p1 / dp; x -= dx;
                if (std::fabs(dx) < 1e-16) break;
            }
            r.gx[i] = x; r.gw[i] = 2 / ((1 - x * x) * dp * dp);
        }
        return r;
    }();
    return tbl;
}

inline const std::array<double, 128>& sqrt2kHalfTable() {
    static const std::array<double, 128> tbl = [] {
        std::array<double, 128> a{};
        for (int k = 0; k < 128; k++) a[k] = std::sqrt(2.0 * k + 0.5);
        return a;
    }();
    return tbl;
}

struct ChebBasis {
    std::vector<double> xNode;   // sqrt(0.5 * (cos(pi*(j+0.5)/K) + 1))
    std::vector<double> cosMat;  // cos(pi*m*(j+0.5)/K), [m * K + j]
};

inline ChebBasis buildChebBasis(int K) {
    ChebBasis cb;
    cb.xNode.resize(K);
    cb.cosMat.resize((size_t)K * K);
    for (int j = 0; j < K; j++) {
        double t = std::cos(M_PI * (j + 0.5) / K);
        cb.xNode[j] = std::sqrt(0.5 * (t + 1));
    }
    for (int m = 0; m < K; m++) {
        for (int j = 0; j < K; j++) cb.cosMat[(size_t)m * K + j] = std::cos(M_PI * m * (j + 0.5) / K);
    }
    return cb;
}

inline const ChebBasis* cachedChebBasis(int K) {
    if (K < 1 || K > 32) return nullptr;
    static std::once_flag flags[33];
    static ChebBasis tables[33];
    std::call_once(flags[K], [K]() { tables[K] = buildChebBasis(K); });
    return &tables[K];
}

inline double evalSeriesScaled(const double* bs, int M, double x) noexcept {
    double p0 = 1, p1 = x, s = bs[0];
    for (int n = 2; n < 2 * M; n++) {
        double p2 = ((2.0 * n - 1.0) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2;
        if ((n & 1) == 0) s += bs[n >> 1] * p1;
    }
    return s;
}

}  // namespace prolate_detail

struct Prolate {
    double c = 0;
    std::vector<double> b;      // psi = sum_k b[k] Pb_{2k}(x)
    double mass = 0;            // int_{-1}^{1} psi
    std::vector<double> a;      // psi(x) ~= sum_j a[j] x^(2j), |x| <= 1
    std::vector<double> gx, gw; // Gauss-Legendre nodes and weights on [-1,1], for chihat

    explicit Prolate(double c_, int terms = 48, int degree = 14) : c(c_) {
        const double c2 = c_ * c_;
        if (!std::isfinite(c_) || !std::isfinite(c2)) throw std::invalid_argument("Prolate: c must be finite with finite c^2");
        if (terms <= 0 || terms > INT_MAX / 2) throw std::invalid_argument("Prolate: terms must be in [1, INT_MAX / 2]");
        if (degree < 0 || degree > 512) throw std::invalid_argument("Prolate: degree must be in [0, 512]");
        const int M = terms;
        if (c2 <= 1e-30) {
            // For c^2 <= 1e-30, |b[1]/b[0]| < 5e-32 << DBL_EPSILON; avoid tiny-c^2 0/0 or y[0]^2 overflow in Thomas solve.
            b.assign(M, 0.0);
            b[0] = 1.0;
        } else {
            double sBuf[6 * 64];
            std::vector<double> hBuf;
            const size_t stride = (size_t)M;
            double* buf = M <= 64 ? sBuf : (hBuf.resize(6 * stride), hBuf.data());
            double* d = buf;
            double* e = buf + stride;
            double* cp = buf + 2 * stride;
            double* denom = buf + 3 * stride;
            double* dp = buf + 4 * stride;
            double* y = buf + 5 * stride;
            for (int k = 0; k < M; k++) {
                double n = 2.0 * k;
                d[k] = n * (n + 1) + c2 * ((2 * n * n + 2 * n - 1) / ((2 * n + 3) * (2 * n - 1)));
                e[k] = (k + 1 < M) ? c2 * (((n + 1) * (n + 2)) / ((2 * n + 3) * std::sqrt((2 * n + 1) * (2 * n + 5)))) : 0.0;
                if (!std::isfinite(d[k]) || !std::isfinite(e[k])) throw std::invalid_argument("Prolate: non-finite tridiagonal matrix");
            }
            // Hoist static Thomas LU sweeps out of the 200-step inverse-iteration loop.
            if (d[0] == 0.0) throw std::invalid_argument("Prolate: zero pivot in Thomas factorization");
            cp[0] = e[0] / d[0];
            for (int k = 1; k < M; k++) {
                denom[k] = d[k] - e[k - 1] * cp[k - 1];
                if (!std::isfinite(denom[k]) || denom[k] == 0.0) throw std::invalid_argument("Prolate: singular Thomas pivot");
                cp[k] = e[k] / denom[k];
            }
            b.assign(M, 1.0);
            double* bp = b.data();
            for (int it = 0; it < 200; it++) {            // inverse iteration: solve L y = b (Thomas), normalise
                dp[0] = bp[0] / d[0];
                for (int k = 1; k < M; k++) dp[k] = (bp[k] - e[k - 1] * dp[k - 1]) / denom[k];
                y[M - 1] = dp[M - 1];
                for (int k = M - 2; k >= 0; k--) y[k] = dp[k] - cp[k] * y[k + 1];
                double maxAbs = 0; for (int k = 0; k < M; k++) maxAbs = std::fmax(maxAbs, std::fabs(y[k]));
                if (!(maxAbs > 0.0) || !std::isfinite(maxAbs)) throw std::invalid_argument("Prolate: non-finite eigenvector");
                double sumSq = 0; for (int k = 0; k < M; k++) { double s = y[k] / maxAbs; sumSq += s * s; }
                double nrm = maxAbs * std::sqrt(sumSq);
                if (!(nrm > 0.0) || !std::isfinite(nrm)) throw std::invalid_argument("Prolate: non-finite norm");
                double change = 0;
                for (int k = 0; k < M; k++) { double v = y[k] / nrm; change += std::fabs(v - bp[k]); bp[k] = v; }
                if (change < 1e-15) break;
            }
        }
        const auto& sqTbl = prolate_detail::sqrt2kHalfTable();
        bs_.resize(M);
        double* bs = bs_.data();
        for (int k = 0; k < M; k++) bs[k] = b[k] * (k < 128 ? sqTbl[k] : std::sqrt(2.0 * k + 0.5));
        if (prolate_detail::evalSeriesScaled(bs, M, 0.0) < 0) {
            for (int k = 0; k < M; k++) { b[k] = -b[k]; bs[k] = -bs[k]; }
        }
        mass = std::sqrt(2.0) * b[0];                 // only Pb_0 integrates to nonzero: sqrt(1/2) * 2
        if (!std::isfinite(mass) || mass == 0.0) throw std::invalid_argument("Prolate: non-finite or zero mass");
        // Chebyshev interpolation of psi(sqrt(u)) on u in [0,1] at degree+1 nodes, then to monomials in u
        const int D = degree, K = D + 1;
        const prolate_detail::ChebBasis* cb = prolate_detail::cachedChebBasis(K);
        // For uncached degrees each cosine is consumed once. Keep workspace linear in K.
        double kStack[5 * 32];
        std::vector<double> kHeap;
        double* kb = K <= 32 ? kStack : (kHeap.resize(5 * (size_t)K), kHeap.data());
        double* f = kb;
        double* ch = kb + K;
        double* t0 = kb + 2 * K;
        double* t1 = kb + 3 * K;
        double* t2 = kb + 4 * K;
        for (int j = 0; j < K; j++) {
            const double x = cb ? cb->xNode[j] : std::sqrt(0.5 * (std::cos(M_PI * (j + 0.5) / K) + 1));
            f[j] = prolate_detail::evalSeriesScaled(bs, M, x);
        }
        for (int m = 0; m < K; m++) {
            double s = 0;
            if (cb) {
                const double* row = cb->cosMat.data() + (size_t)m * K;
                for (int j = 0; j < K; j++) s += f[j] * row[j];
            } else {
                for (int j = 0; j < K; j++) s += f[j] * std::cos(M_PI * m * (j + 0.5) / K);
            }
            ch[m] = s * (m == 0 ? 1.0 : 2.0) / K;
        }
        // sum_m ch[m] T_m(2u-1) -> monomials in u: build T_m(2u-1) coefficient vectors by the recurrence
        a.assign(K, 0.0);
        for (int j = 0; j < K; j++) { t0[j] = 0.0; t1[j] = 0.0; }
        t0[0] = 1; t1[0] = -1; if (K > 1) t1[1] = 2;
        double* ap = a.data();
        for (int j = 0; j < K; j++) {
            ap[j] += ch[0] * t0[j] + (K > 1 ? ch[1] * t1[j] : 0);
            if (!std::isfinite(ap[j])) throw std::invalid_argument("Prolate: non-finite monomial coefficient");
        }
        for (int m = 2; m < K; m++) {
            // T_m = 2 (2u-1) T_{m-1} - T_{m-2}
            for (int j = 0; j < K; j++) {
                t2[j] = -2 * t1[j] - t0[j] + (j ? 4 * t1[j - 1] : 0);
                if (!std::isfinite(t2[j])) throw std::invalid_argument("Prolate: Chebyshev-to-monomial overflow");
            }
            for (int j = 0; j < K; j++) {
                ap[j] += ch[m] * t2[j];
                if (!std::isfinite(ap[j])) throw std::invalid_argument("Prolate: non-finite monomial coefficient");
            }
            double* tmp = t0; t0 = t1; t1 = t2; t2 = tmp;
        }
        // Gauss-Legendre, 160 points (cached once per process)
        const auto& gl = prolate_detail::gl160();
        gx.assign(gl.gx.begin(), gl.gx.end());
        gw.assign(gl.gw.begin(), gl.gw.end());
        // Precompute Pg coefficients, quadrature weights gw[i]*psi(gx[i]), and second moment x2.
        pg_.resize(K);
        for (int j = 0; j < K; j++) {
            pg_[j] = 2 * ap[j] / ((2 * (size_t)j + 1) * mass);
            if (!std::isfinite(pg_[j])) throw std::invalid_argument("Prolate: non-finite Pg coefficient");
        }
        gwPsi_.resize(160);
        double sx2 = 0;
        for (int i = 0; i < 160; i++) {
            const double wp = gl.gw[i] * psi(gl.gx[i]);
            gwPsi_[i] = wp;
            sx2 += wp * gl.gx[i] * gl.gx[i];
        }
        x2_ = sx2 / mass;
        if (!std::isfinite(x2_)) throw std::invalid_argument("Prolate: non-finite second moment");
    }
    // psi from the Legendre series (the reference the fit is checked against)
    double eval_series(double x) const {
        return prolate_detail::evalSeriesScaled(bs_.data(), (int)bs_.size(), x);
    }
    double psi(double x) const {                    // the fit, as a kernel evaluates it; 0 outside [-1,1]
        double u = x * x; if (u >= 1) return 0;
        const double* ap = a.data();
        double s = 0; for (int j = (int)a.size() - 1; j >= 0; j--) s = s * u + ap[j];
        return s;
    }
    double chi(double x) const { return psi(x) / mass; }
    // g(s) = int_{-s}^{s} chi = s * Pg(s^2), Pg's coefficients 2 a_j / ((2j+1) mass); 1 for s >= 1
    std::vector<double> pg() const { return pg_; }
    double g(double s) const {
        s = std::fabs(s); if (s >= 1) return 1;
        const double* pp = pg_.data();
        double u = s * s, v = 0; for (int j = (int)pg_.size() - 1; j >= 0; j--) v = v * u + pp[j];
        return s * v;
    }
    double chihat(double k) const {                 // int chi(x) e^{-ikx} dx
        const double* wp = gwPsi_.data();
        const double* xp = gx.data();
        const size_t nq = gx.size();
        double s = 0; for (size_t i = 0; i < nq; i++) s += wp[i] * std::cos(k * xp[i]);
        return s / mass;
    }
    double x2() const { return x2_; }

private:
    std::vector<double> bs_;
    std::vector<double> pg_;
    std::vector<double> gwPsi_;
    double x2_ = 0;
};

}  // namespace omm
