// Standalone pure-CPU 0-ULP / byte-exact parity, edge-case, negative-refusal, and paired ABBA
// benchmark suite for omm/src/prolate.h (omm::Prolate) and omm/src/system.h (omm::HostSystem::load).
//
// Compile & run (default < 1 s; pass --bench for paired ABBA timings):
//   g++ -std=c++17 -O2 -ffp-contract=off -pthread -Wall -Wextra omm/src/omm_host_perf_parity_test.cpp -o omm_host_perf_parity_test && ./omm_host_perf_parity_test --bench
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "prolate.h"
#include "system.h"

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void check(bool ok, const std::string& msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

bool bitsEq(double a, double b) noexcept {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

void checkVecBitsD(const std::vector<double>& a, const std::vector<double>& b, const std::string& label) {
    check(a.size() == b.size(), label + ": size mismatch (" + std::to_string(a.size()) + " vs " + std::to_string(b.size()) + ")");
    if (!a.empty()) {
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) != 0) {
            for (size_t i = 0; i < a.size(); ++i) {
                if (!bitsEq(a[i], b[i])) {
                    uint64_t ua = 0, ub = 0;
                    std::memcpy(&ua, &a[i], 8);
                    std::memcpy(&ub, &b[i], 8);
                    char buf[256];
                    std::snprintf(buf, sizeof buf, "%s[%zu]: 0-ULP mismatch got=%.17g (0x%016llx) want=%.17g (0x%016llx)",
                                  label.c_str(), i, a[i], (unsigned long long)ua, b[i], (unsigned long long)ub);
                    check(false, buf);
                }
            }
        }
    }
}

void checkVecEqI(const std::vector<int>& a, const std::vector<int>& b, const std::string& label) {
    check(a.size() == b.size(), label + ": size mismatch");
    if (!a.empty()) check(std::memcmp(a.data(), b.data(), a.size() * sizeof(int)) == 0, label + ": int mismatch");
}

// ---- Verbatim unmodified pre-optimization reference implementations ----
namespace ref {

struct Prolate {
    double c = 0;
    std::vector<double> b;
    double mass = 0;
    std::vector<double> a;
    std::vector<double> gx, gw;

    explicit Prolate(double c_, int terms = 48, int degree = 14) : c(c_) {
        const double c2 = c_ * c_;
        if (!std::isfinite(c_) || !std::isfinite(c2)) throw std::invalid_argument("Prolate: c must be finite with finite c^2");
        if (terms <= 0) throw std::invalid_argument("Prolate: terms must be positive");
        if (degree < 0) throw std::invalid_argument("Prolate: degree must be non-negative");
        const int M = terms;
        if (c2 <= 1e-30) {
            b.assign(M, 0.0);
            b[0] = 1.0;
        } else {
            std::vector<double> d(M), e(M, 0.0);
            for (int k = 0; k < M; k++) {
                double n = 2.0 * k;
                d[k] = n * (n + 1) + c2 * (2 * n * n + 2 * n - 1) / ((2 * n + 3) * (2 * n - 1));
                if (k + 1 < M) e[k] = c2 * (n + 1) * (n + 2) / ((2 * n + 3) * std::sqrt((2 * n + 1) * (2 * n + 5)));
            }
            b.assign(M, 1.0);
            for (int it = 0; it < 200; it++) {
                std::vector<double> cp(M), dp(M);
                cp[0] = e[0] / d[0]; dp[0] = b[0] / d[0];
                for (int k = 1; k < M; k++) {
                    double m = d[k] - e[k - 1] * cp[k - 1];
                    cp[k] = e[k] / m; dp[k] = (b[k] - e[k - 1] * dp[k - 1]) / m;
                }
                std::vector<double> y(M);
                y[M - 1] = dp[M - 1];
                for (int k = M - 2; k >= 0; k--) y[k] = dp[k] - cp[k] * y[k + 1];
                double maxAbs = 0; for (double v : y) maxAbs = std::fmax(maxAbs, std::fabs(v));
                if (!(maxAbs > 0.0) || !std::isfinite(maxAbs)) throw std::invalid_argument("Prolate: non-finite eigenvector");
                double sumSq = 0; for (double v : y) { double s = v / maxAbs; sumSq += s * s; }
                double nrm = maxAbs * std::sqrt(sumSq);
                if (!(nrm > 0.0) || !std::isfinite(nrm)) throw std::invalid_argument("Prolate: non-finite norm");
                double change = 0;
                for (int k = 0; k < M; k++) { double v = y[k] / nrm; change += std::fabs(v - b[k]); b[k] = v; }
                if (change < 1e-15) break;
            }
        }
        if (eval_series(0.0) < 0) for (double& v : b) v = -v;
        mass = std::sqrt(2.0) * b[0];
        const int D = degree, K = D + 1;
        std::vector<double> f(K), ch(K, 0.0);
        for (int j = 0; j < K; j++) {
            double t = std::cos(M_PI * (j + 0.5) / K);
            f[j] = eval_series(std::sqrt(0.5 * (t + 1)));
        }
        for (int m = 0; m < K; m++) {
            double s = 0;
            for (int j = 0; j < K; j++) s += f[j] * std::cos(M_PI * m * (j + 0.5) / K);
            ch[m] = s * (m == 0 ? 1.0 : 2.0) / K;
        }
        a.assign(K, 0.0);
        std::vector<double> T0(K, 0.0), T1(K, 0.0), T2(K);
        T0[0] = 1; T1[0] = -1; if (K > 1) T1[1] = 2;
        for (int j = 0; j < K; j++) a[j] += ch[0] * T0[j] + (K > 1 ? ch[1] * T1[j] : 0);
        for (int m = 2; m < K; m++) {
            for (int j = 0; j < K; j++) T2[j] = -2 * T1[j] - T0[j] + (j ? 4 * T1[j - 1] : 0);
            for (int j = 0; j < K; j++) a[j] += ch[m] * T2[j];
            T0 = T1; T1 = T2;
        }
        const int Q = 160; gx.resize(Q); gw.resize(Q);
        for (int i = 0; i < Q; i++) {
            double x = std::cos(M_PI * (i + 0.75) / (Q + 0.5)), dp = 0;
            for (int it = 0; it < 100; it++) {
                double p0 = 1, p1 = x;
                for (int n = 2; n <= Q; n++) { double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2; }
                dp = Q * (x * p1 - p0) / (x * x - 1);
                double dx = p1 / dp; x -= dx;
                if (std::fabs(dx) < 1e-16) break;
            }
            gx[i] = x; gw[i] = 2 / ((1 - x * x) * dp * dp);
        }
    }
    double eval_series(double x) const {
        double p0 = 1, p1 = x, s = b[0] * std::sqrt(0.5);
        for (int n = 2; n < 2 * (int)b.size(); n++) {
            double p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n; p0 = p1; p1 = p2;
            if (n % 2 == 0) s += b[n / 2] * std::sqrt(n + 0.5) * p1;
        }
        return s;
    }
    double psi(double x) const {
        double u = x * x; if (u >= 1) return 0;
        double s = 0; for (int j = (int)a.size() - 1; j >= 0; j--) s = s * u + a[j];
        return s;
    }
    double chi(double x) const { return psi(x) / mass; }
    std::vector<double> pg() const {
        std::vector<double> p(a.size());
        for (size_t j = 0; j < a.size(); j++) p[j] = 2 * a[j] / ((2 * j + 1) * mass);
        return p;
    }
    double g(double s) const {
        s = std::fabs(s); if (s >= 1) return 1;
        auto p = pg(); double u = s * s, v = 0; for (int j = (int)p.size() - 1; j >= 0; j--) v = v * u + p[j];
        return s * v;
    }
    double chihat(double k) const {
        double s = 0; for (size_t i = 0; i < gx.size(); i++) s += gw[i] * psi(gx[i]) * std::cos(k * gx[i]);
        return s / mass;
    }
    double x2() const {
        double s = 0; for (size_t i = 0; i < gx.size(); i++) s += gw[i] * psi(gx[i]) * gx[i] * gx[i];
        return s / mass;
    }
};

inline omm::HostSystem loadHostSystem(const std::string& path) {
    struct FileCloser { void operator()(FILE* p) const { if (p) fclose(p); } };
    std::unique_ptr<FILE, FileCloser> fp(fopen(path.c_str(), "rb"));
    if (!fp) throw std::runtime_error("cannot open " + path);
    FILE* f = fp.get();
    omm::HostSystem s; int32_t h[3];
    auto rd = [&](void* p, size_t sz, size_t cnt) { if (fread(p, sz, cnt, f) != cnt) throw std::runtime_error("short read: " + path); };
    auto rdCount = [&]() {
        int32_t m = 0;
        rd(&m, 4, 1);
        if (m < 0) throw std::runtime_error("negative section count: " + path);
        return m;
    };
    auto chkIdx = [&](int idx) {
        if (idx < 0 || idx >= s.n) throw std::runtime_error("atom index out of range: " + path);
    };
    rd(h, 4, 3);
    if (h[0] != 0x4f4d4d31) throw std::runtime_error(path + " is not an omm system (magic)");
    if (h[1] < 0 || h[2] < 0) throw std::runtime_error("negative atom or exception count: " + path);
    s.n = h[1]; s.nexc = h[2];
    double hd[5]; rd(hd, 8, 5);
    s.box[0] = hd[0]; s.box[1] = hd[1]; s.box[2] = hd[2]; s.cutoff = hd[3]; s.tol = hd[4];
    auto vec = [&](std::vector<double>& v, size_t cnt) { v.resize(cnt); rd(v.data(), 8, cnt); };
    vec(s.pos, 3 * (size_t)s.n); vec(s.q, s.n); vec(s.sig, s.n); vec(s.eps, s.n);
    s.ei.resize(s.nexc); s.ej.resize(s.nexc); rd(s.ei.data(), 4, s.nexc); rd(s.ej.data(), 4, s.nexc);
    for (int k = 0; k < s.nexc; ++k) { chkIdx(s.ei[k]); chkIdx(s.ej[k]); }
    vec(s.eqq, s.nexc); vec(s.esig, s.nexc); vec(s.eeps, s.nexc);
    vec(s.ref_force, 3 * (size_t)s.n); rd(&s.ref_energy, 8, 1);
    s.mass.resize(s.n);
    bool hasFull = false;
    const int nextCh = fgetc(f);
    if (nextCh != EOF) {
        ungetc(nextCh, f);
        rd(s.mass.data(), 8, s.n);
        hasFull = true;
    }
    if (hasFull) {
        s.full = true;
        int32_t m = rdCount();
        for (int k = 0; k < m; k++) { int32_t ij[2]; double v[2]; rd(ij, 4, 2); rd(v, 8, 2); chkIdx(ij[0]); chkIdx(ij[1]); s.bi.push_back(ij[0]); s.bj.push_back(ij[1]); s.br0.push_back(v[0]); s.bk.push_back(v[1]); }
        m = rdCount();
        for (int k = 0; k < m; k++) { int32_t ij[3]; double v[2]; rd(ij, 4, 3); rd(v, 8, 2); chkIdx(ij[0]); chkIdx(ij[1]); chkIdx(ij[2]); s.ai.push_back(ij[0]); s.aj.push_back(ij[1]); s.ak.push_back(ij[2]); s.at0.push_back(v[0]); s.akk.push_back(v[1]); }
        m = rdCount();
        for (int k = 0; k < m; k++) { int32_t ij[5]; double v[2]; rd(ij, 4, 5); rd(v, 8, 2); chkIdx(ij[0]); chkIdx(ij[1]); chkIdx(ij[2]); chkIdx(ij[3]);
            s.ti.push_back(ij[0]); s.tj.push_back(ij[1]); s.tk.push_back(ij[2]); s.tl.push_back(ij[3]); s.tn.push_back(ij[4]); s.tph.push_back(v[0]); s.tkk.push_back(v[1]); }
        m = rdCount();
        for (int k = 0; k < m; k++) { int32_t ij[2]; double v; rd(ij, 4, 2); rd(&v, 8, 1); chkIdx(ij[0]); chkIdx(ij[1]); s.ci.push_back(ij[0]); s.cj.push_back(ij[1]); s.cd.push_back(v); }
        vec(s.all_force, 3 * (size_t)s.n); rd(&s.all_energy, 8, 1);
        const int dispCh = fgetc(f);
        if (dispCh != EOF) {
            ungetc(dispCh, f);
            rd(&s.disp, 8, 1);
        }
    }
    return s;
}

}  // namespace ref

void assertProlateBitExact(const omm::Prolate& got, const ref::Prolate& want, const std::string& tag) {
    check(bitsEq(got.c, want.c), tag + ": c");
    check(bitsEq(got.mass, want.mass), tag + ": mass");
    checkVecBitsD(got.b, want.b, tag + ": b");
    checkVecBitsD(got.a, want.a, tag + ": a");
    checkVecBitsD(got.gx, want.gx, tag + ": gx");
    checkVecBitsD(got.gw, want.gw, tag + ": gw");
    checkVecBitsD(got.pg(), want.pg(), tag + ": pg()");
    check(bitsEq(got.x2(), want.x2()), tag + ": x2()");

    for (int i = -25; i <= 25; ++i) {
        const double x = i * 0.04;
        check(bitsEq(got.eval_series(x), want.eval_series(x)), tag + ": eval_series");
        check(bitsEq(got.psi(x), want.psi(x)), tag + ": psi");
        check(bitsEq(got.chi(x), want.chi(x)), tag + ": chi");
        check(bitsEq(got.g(x * 1.1), want.g(x * 1.1)), tag + ": g");
    }
    for (int m = 0; m < 64; ++m) {
        const double k = m * 0.6125;
        check(bitsEq(got.chihat(k), want.chihat(k)), tag + ": chihat");
    }
}

void assertHostSystemBitExact(const omm::HostSystem& a, const omm::HostSystem& b, const std::string& tag) {
    check(a.n == b.n && a.nexc == b.nexc && a.full == b.full, tag + ": header mismatch");
    for (int k = 0; k < 3; ++k) {
        check(bitsEq(a.box[k], b.box[k]), tag + ": box");
        check(bitsEq(a.boxOff[k], b.boxOff[k]), tag + ": boxOff");
    }
    check(bitsEq(a.cutoff, b.cutoff) && bitsEq(a.tol, b.tol), tag + ": cutoff/tol");
    check(bitsEq(a.ref_energy, b.ref_energy) && bitsEq(a.all_energy, b.all_energy) && bitsEq(a.disp, b.disp), tag + ": energies/disp");
    checkVecBitsD(a.pos, b.pos, tag + ": pos");
    checkVecBitsD(a.q, b.q, tag + ": q");
    checkVecBitsD(a.sig, b.sig, tag + ": sig");
    checkVecBitsD(a.eps, b.eps, tag + ": eps");
    checkVecEqI(a.ei, b.ei, tag + ": ei");
    checkVecEqI(a.ej, b.ej, tag + ": ej");
    checkVecBitsD(a.eqq, b.eqq, tag + ": eqq");
    checkVecBitsD(a.esig, b.esig, tag + ": esig");
    checkVecBitsD(a.eeps, b.eeps, tag + ": eeps");
    checkVecBitsD(a.ref_force, b.ref_force, tag + ": ref_force");
    checkVecBitsD(a.mass, b.mass, tag + ": mass");
    checkVecEqI(a.bi, b.bi, tag + ": bi");
    checkVecEqI(a.bj, b.bj, tag + ": bj");
    checkVecBitsD(a.br0, b.br0, tag + ": br0");
    checkVecBitsD(a.bk, b.bk, tag + ": bk");
    checkVecEqI(a.ai, b.ai, tag + ": ai");
    checkVecEqI(a.aj, b.aj, tag + ": aj");
    checkVecEqI(a.ak, b.ak, tag + ": ak");
    checkVecBitsD(a.at0, b.at0, tag + ": at0");
    checkVecBitsD(a.akk, b.akk, tag + ": akk");
    checkVecEqI(a.ti, b.ti, tag + ": ti");
    checkVecEqI(a.tj, b.tj, tag + ": tj");
    checkVecEqI(a.tk, b.tk, tag + ": tk");
    checkVecEqI(a.tl, b.tl, tag + ": tl");
    checkVecEqI(a.tn, b.tn, tag + ": tn");
    checkVecBitsD(a.tph, b.tph, tag + ": tph");
    checkVecBitsD(a.tkk, b.tkk, tag + ": tkk");
    checkVecEqI(a.ci, b.ci, tag + ": ci");
    checkVecEqI(a.cj, b.cj, tag + ": cj");
    checkVecBitsD(a.cd, b.cd, tag + ": cd");
    checkVecBitsD(a.all_force, b.all_force, tag + ": all_force");
}

struct ByteWriter {
    std::vector<uint8_t> bytes;
    template <class T> void put(T v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        bytes.insert(bytes.end(), p, p + sizeof(T));
    }
    void putN(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        bytes.insert(bytes.end(), b, b + n);
    }
    void putZeros(size_t n) { bytes.insert(bytes.end(), n, 0); }
    void save(const fs::path& path) const {
        FILE* f = fopen(path.string().c_str(), "wb");
        check(f != nullptr, "open write " + path.string());
        if (!bytes.empty()) check(fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size(), "fwrite " + path.string());
        fclose(f);
    }
};

void writeSyntheticSystem(const fs::path& path, int32_t n, int32_t nexc, bool full, bool withDisp,
                          int32_t nb, int32_t na, int32_t nt, int32_t nc, uint32_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-12.5, 12.5);
    auto randIdx = [&]() -> int32_t { return n > 0 ? (int32_t)(rng() % (uint64_t)n) : 0; };

    ByteWriter w;
    w.put<int32_t>(0x4f4d4d31);
    w.put<int32_t>(n);
    w.put<int32_t>(nexc);
    const double hd[5] = {6.223, 6.223, 6.223, 0.9, 1e-4};
    w.putN(hd, sizeof hd);

    std::vector<double> vd((size_t)n * 3);
    for (size_t i = 0; i < vd.size(); ++i) vd[i] = (i == 0) ? -0.0 : dist(rng);
    w.putN(vd.data(), vd.size() * 8); // pos

    vd.resize((size_t)n);
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < n; ++i) vd[i] = std::fabs(dist(rng)) + 0.01;
        w.putN(vd.data(), vd.size() * 8); // q, sig, eps
    }

    std::vector<int32_t> vi((size_t)nexc);
    for (int i = 0; i < nexc; ++i) vi[i] = randIdx();
    w.putN(vi.data(), vi.size() * 4);
    for (int i = 0; i < nexc; ++i) vi[i] = randIdx();
    w.putN(vi.data(), vi.size() * 4);

    vd.resize((size_t)nexc);
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < nexc; ++i) vd[i] = dist(rng);
        w.putN(vd.data(), vd.size() * 8); // eqq, esig, eeps
    }

    vd.resize((size_t)n * 3);
    for (size_t i = 0; i < vd.size(); ++i) vd[i] = dist(rng) * 100.0;
    w.putN(vd.data(), vd.size() * 8); // ref_force
    w.put<double>(-123456.7890125);   // ref_energy

    if (full) {
        vd.resize((size_t)n);
        for (int i = 0; i < n; ++i) vd[i] = (i % 3 == 0) ? 1.008 : 12.011;
        w.putN(vd.data(), vd.size() * 8); // mass

        w.put<int32_t>(nb);
        for (int32_t k = 0; k < nb; ++k) {
            w.put<int32_t>(randIdx()); w.put<int32_t>(randIdx());
            w.put<double>(0.10 + 0.05 * (k % 5)); w.put<double>(250000.0 + k);
        }
        w.put<int32_t>(na);
        for (int32_t k = 0; k < na; ++k) {
            w.put<int32_t>(randIdx()); w.put<int32_t>(randIdx()); w.put<int32_t>(randIdx());
            w.put<double>(1.91); w.put<double>(460.0 + (k % 17));
        }
        w.put<int32_t>(nt);
        for (int32_t k = 0; k < nt; ++k) {
            w.put<int32_t>(randIdx()); w.put<int32_t>(randIdx()); w.put<int32_t>(randIdx()); w.put<int32_t>(randIdx());
            w.put<int32_t>((k % 4) - 1); // periodicity tn (including -1..2: tn is NOT checked as atom index)
            w.put<double>(3.141592653589793 * (k & 1)); w.put<double>(4.184 * ((k % 6) + 1));
        }
        w.put<int32_t>(nc);
        for (int32_t k = 0; k < nc; ++k) {
            w.put<int32_t>(randIdx()); w.put<int32_t>(randIdx());
            w.put<double>(0.09572 + 0.001 * (k & 3));
        }

        vd.resize((size_t)n * 3);
        for (size_t i = 0; i < vd.size(); ++i) vd[i] = dist(rng) * 95.0;
        w.putN(vd.data(), vd.size() * 8); // all_force
        w.put<double>(-321098.654321);    // all_energy
        if (withDisp) w.put<double>(-4567.125);
    }
    w.save(path);
}

void runProlateParitySuite() {
    const std::vector<double> cs = {
        0.0, -0.0, 1e-200, 1e-80, -1e-80, 1e-16, 1e-6, 0.5, 3.0, 5.0, 8.0, 9.99, 10.29, 12.0, 18.5, 25.0
    };
    for (double c : cs) {
        assertProlateBitExact(omm::Prolate(c, 48, 14), ref::Prolate(c, 48, 14), "Prolate(c,48,14)");
        assertProlateBitExact(omm::Prolate(c, 48, 7), ref::Prolate(c, 48, 7), "Prolate(c,48,7)");
        assertProlateBitExact(omm::Prolate(c, 48, 8), ref::Prolate(c, 48, 8), "Prolate(c,48,8)");
        assertProlateBitExact(omm::Prolate(c, 64, 20), ref::Prolate(c, 64, 20), "Prolate(c,64,20)");
    }
    // Exercise boundary & fallback parameter regimes: terms=1,2,16,96 (>64 heap fallback) and degree=0,1,40 (>32 uncached basis)
    for (int terms : {1, 2, 16, 96}) {
        for (int deg : {0, 1, 7, 14, 40}) {
            assertProlateBitExact(omm::Prolate(9.99, terms, deg), ref::Prolate(9.99, terms, deg),
                                  "Prolate(9.99," + std::to_string(terms) + "," + std::to_string(deg) + ")");
        }
    }
    // Exact invalid_argument message parity
    auto checkProlateThrows = [](double c, int terms, int deg) {
        std::string gotErr, wantErr;
        try { (void)omm::Prolate(c, terms, deg); } catch (const std::invalid_argument& e) { gotErr = e.what(); }
        try { (void)ref::Prolate(c, terms, deg); } catch (const std::invalid_argument& e) { wantErr = e.what(); }
        check(!gotErr.empty() && gotErr == wantErr,
              "Prolate error parity (" + gotErr + " vs " + wantErr + ")");
    };
    checkProlateThrows(std::numeric_limits<double>::quiet_NaN(), 48, 14);
    checkProlateThrows(std::numeric_limits<double>::infinity(), 48, 14);
    checkProlateThrows(1e200, 48, 14);
    checkProlateThrows(-1e200, 48, 14);
    checkProlateThrows(5.0, 0, 14);
    checkProlateThrows(5.0, -3, 14);
    checkProlateThrows(5.0, 48, -1);
}

void runSystemParitySuite(const fs::path& dir) {
    // 1. Valid systems across empty/small/medium non-full, full without disp, and full with disp
    const struct Case {
        const char* name; int32_t n, nexc; bool full, disp; int32_t nb, na, nt, nc; uint32_t seed;
    } cases[] = {
        {"n0_nonfull", 0, 0, false, false, 0, 0, 0, 0, 1},
        {"n0_full_nodisp", 0, 0, true, false, 0, 0, 0, 0, 2},
        {"n0_full_disp", 0, 0, true, true, 0, 0, 0, 0, 3},
        {"n1_nonfull", 1, 0, false, false, 0, 0, 0, 0, 4},
        {"n64_nonfull", 64, 120, false, false, 0, 0, 0, 0, 5},
        {"n128_full_nodisp", 128, 300, true, false, 120, 200, 350, 90, 6},
        {"n1024_full_disp", 1024, 2800, true, true, 1050, 1800, 3400, 700, 7},
    };
    for (const auto& c : cases) {
        const fs::path p = dir / (std::string(c.name) + ".ommsys");
        writeSyntheticSystem(p, c.n, c.nexc, c.full, c.disp, c.nb, c.na, c.nt, c.nc, c.seed);
        assertHostSystemBitExact(omm::HostSystem::load(p.string()), ref::loadHostSystem(p.string()), c.name);
    }

    // 2. Exact runtime_error message parity across corrupt, OOB, and truncated files
    auto checkLoadThrowsExact = [](const fs::path& p) {
        std::string gotErr, wantErr;
        try { (void)omm::HostSystem::load(p.string()); } catch (const std::runtime_error& e) { gotErr = e.what(); }
        try { (void)ref::loadHostSystem(p.string()); } catch (const std::runtime_error& e) { wantErr = e.what(); }
        check(!gotErr.empty() && gotErr == wantErr,
              "HostSystem::load error parity for " + p.filename().string() + ": '" + gotErr + "' vs '" + wantErr + "'");
    };

    checkLoadThrowsExact(dir / "does_not_exist.ommsys");
    { ByteWriter w; w.save(dir / "empty.ommsys"); checkLoadThrowsExact(dir / "empty.ommsys"); }
    { ByteWriter w; w.put<int32_t>(0x4f4d4d31); w.put<int32_t>(1); w.save(dir / "hdr8.ommsys"); checkLoadThrowsExact(dir / "hdr8.ommsys"); }
    { ByteWriter w; w.put<int32_t>(0x12345678); w.put<int32_t>(0); w.put<int32_t>(0); w.save(dir / "bad_magic.ommsys"); checkLoadThrowsExact(dir / "bad_magic.ommsys"); }
    { ByteWriter w; w.put<int32_t>(0x4f4d4d31); w.put<int32_t>(-1); w.put<int32_t>(0); w.save(dir / "neg_n.ommsys"); checkLoadThrowsExact(dir / "neg_n.ommsys"); }
    { ByteWriter w; w.put<int32_t>(0x4f4d4d31); w.put<int32_t>(1); w.put<int32_t>(-2); w.save(dir / "neg_nexc.ommsys"); checkLoadThrowsExact(dir / "neg_nexc.ommsys"); }

    // Mixed OOB atom index on bond 0 + truncated bond 1: must throw "atom index out of range" (matching streaming order!)
    {
        ByteWriter w;
        w.put<int32_t>(0x4f4d4d31); w.put<int32_t>(2); w.put<int32_t>(0);
        w.putZeros(5 * 8 + 2 * 6 * 8 + 2 * 3 * 8 + 8); // hd + pos/q/sig/eps + ref_force/ref_energy
        w.putZeros(2 * 8);                              // mass
        w.put<int32_t>(2);                              // m = 2 bonds declared
        w.put<int32_t>(0); w.put<int32_t>(5);           // bond 0: OOB atom index 5 >= 2
        w.put<double>(0.1); w.put<double>(100.0);
        w.put<int32_t>(0);                              // bond 1: truncated at 4 bytes!
        const fs::path p = dir / "oob_before_trunc.ommsys";
        w.save(p);
        checkLoadThrowsExact(p);
    }
    // Valid bond 0 + truncated bond 1: must throw "short read"
    {
        ByteWriter w;
        w.put<int32_t>(0x4f4d4d31); w.put<int32_t>(2); w.put<int32_t>(0);
        w.putZeros(5 * 8 + 2 * 6 * 8 + 2 * 3 * 8 + 8);
        w.putZeros(2 * 8);
        w.put<int32_t>(2);
        w.put<int32_t>(0); w.put<int32_t>(1);
        w.put<double>(0.1); w.put<double>(100.0);
        w.put<int32_t>(0); // truncated bond 1
        const fs::path p = dir / "valid_before_trunc.ommsys";
        w.save(p);
        checkLoadThrowsExact(p);
    }
}

template <typename FnRef, typename FnCand>
void runPairedAbba(const char* name, int rounds, int innerIters, FnRef&& fnRef, FnCand&& fnCand) {
    fnRef();
    fnCand();
    std::vector<double> refTimes, candTimes;
    refTimes.reserve((size_t)rounds * 2);
    candTimes.reserve((size_t)rounds * 2);
    for (int r = 0; r < rounds; ++r) {
        auto t0 = Clock::now();
        for (int i = 0; i < innerIters; ++i) fnRef();
        auto t1 = Clock::now();
        refTimes.push_back(elapsedMs(t0, t1) / innerIters);

        t0 = Clock::now();
        for (int i = 0; i < innerIters; ++i) fnCand();
        t1 = Clock::now();
        candTimes.push_back(elapsedMs(t0, t1) / innerIters);

        t0 = Clock::now();
        for (int i = 0; i < innerIters; ++i) fnCand();
        t1 = Clock::now();
        candTimes.push_back(elapsedMs(t0, t1) / innerIters);

        t0 = Clock::now();
        for (int i = 0; i < innerIters; ++i) fnRef();
        t1 = Clock::now();
        refTimes.push_back(elapsedMs(t0, t1) / innerIters);
    }
    std::sort(refTimes.begin(), refTimes.end());
    std::sort(candTimes.begin(), candTimes.end());
    const double medRef = refTimes[refTimes.size() / 2];
    const double medCand = candTimes[candTimes.size() / 2];
    std::printf("  %-50s  base=%8.3f ms   cand=%8.3f ms   speedup=%6.2fx\n",
                name, medRef, medCand, medRef / std::max(medCand, 1e-6));
}

void runBenchmarks(const fs::path& dir) {
    std::printf("\nPaired ABBA benchmarks (7 ABBA rounds = 14 warm samples each, median ms):\n");

    const fs::path dhfrPath = dir / "dhfr_23558.ommsys";
    const fs::path apoa1Path = dir / "apoa1_92224.ommsys";
    // Realistic DHFR (23,558 atoms, ~63k exceptions, ~24k bonds, ~11.5k angles, ~14.7k torsions, ~16.5k constraints)
    writeSyntheticSystem(dhfrPath, 23558, 63200, true, true, 23590, 11524, 14720, 16500, 1001);
    // Realistic ApoA1 (92,224 atoms, ~248k exceptions, ~92k bonds, ~45k angles, ~58k torsions, ~65k constraints)
    writeSyntheticSystem(apoa1Path, 92224, 248000, true, true, 92400, 45200, 58100, 65000, 1002);

    assertHostSystemBitExact(omm::HostSystem::load(dhfrPath.string()), ref::loadHostSystem(dhfrPath.string()), "DHFR bench parity");
    assertHostSystemBitExact(omm::HostSystem::load(apoa1Path.string()), ref::loadHostSystem(apoa1Path.string()), "ApoA1 bench parity");

    volatile double sinkD = 0;
    volatile size_t sinkN = 0;

    // 1. Exact Nonbonded::setup + setBox host Prolate workload (3 Prolates + pg + 384 chihat + 2 x2 on 128^3 mesh)
    runPairedAbba("Nonbonded::setup Prolate triad + 384 chihat (128^3)", 7, 20,
        [&]() {
            ref::Prolate s1(9.99, 48, 7);
            ref::Prolate win(12.0, 48, 8);
            ref::Prolate sp(9.99, 48, 7);
            auto pg = s1.pg();
            double acc = pg[0] + sp.x2();
            for (int axis = 0; axis < 3; ++axis)
                for (int m = 0; m < 128; ++m) {
                    const int f = m <= 64 ? m : m - 128;
                    acc += win.mass * win.chihat(M_PI * 5.0 * std::abs(f) / 128.0);
                }
            sinkD = sinkD + acc;
        },
        [&]() {
            omm::Prolate s1(9.99, 48, 7);
            omm::Prolate win(12.0, 48, 8);
            omm::Prolate sp(9.99, 48, 7);
            auto pg = s1.pg();
            double acc = pg[0] + sp.x2();
            for (int axis = 0; axis < 3; ++axis)
                for (int m = 0; m < 128; ++m) {
                    const int f = m <= 64 ? m : m - 128;
                    acc += win.mass * win.chihat(M_PI * 5.0 * std::abs(f) / 128.0);
                }
            sinkD = sinkD + acc;
        });

    // 2. Single Prolate(9.99, 48, 14) construction
    runPairedAbba("Prolate(9.99, 48, 14) construction", 7, 50,
        [&]() { ref::Prolate p(9.99, 48, 14); sinkD = sinkD + p.mass + p.a[0]; },
        [&]() { omm::Prolate p(9.99, 48, 14); sinkD = sinkD + p.mass + p.a[0]; });

    // 3. Double-precision Prolate(12.0, 64, 20) construction
    runPairedAbba("Prolate(12.0, 64, 20) double-mode construction", 7, 50,
        [&]() { ref::Prolate p(12.0, 64, 20); sinkD = sinkD + p.mass + p.a[0]; },
        [&]() { omm::Prolate p(12.0, 64, 20); sinkD = sinkD + p.mass + p.a[0]; });

    // 4. Prolate::g(s) + chihat(k) + x2() evaluation batch (1024 g + 512 chihat + 64 x2)
    {
        const ref::Prolate pRef(9.99, 48, 14);
        const omm::Prolate pCand(9.99, 48, 14);
        runPairedAbba("Prolate eval batch (1024 g + 512 chihat + 64 x2)", 7, 25,
            [&]() {
                double acc = 0;
                for (int i = 0; i < 1024; ++i) acc += pRef.g(i * (1.0 / 1024.0));
                for (int i = 0; i < 512; ++i) acc += pRef.chihat(i * 0.05);
                for (int i = 0; i < 64; ++i) acc += pRef.x2();
                sinkD = sinkD + acc;
            },
            [&]() {
                double acc = 0;
                for (int i = 0; i < 1024; ++i) acc += pCand.g(i * (1.0 / 1024.0));
                for (int i = 0; i < 512; ++i) acc += pCand.chihat(i * 0.05);
                for (int i = 0; i < 64; ++i) acc += pCand.x2();
                sinkD = sinkD + acc;
            });
    }

    // 5. HostSystem::load DHFR-scale (23,558 atoms, full)
    runPairedAbba("HostSystem::load DHFR (23,558 atoms, full)", 7, 4,
        [&]() { auto s = ref::loadHostSystem(dhfrPath.string()); sinkN = sinkN + s.pos.size() + s.ti.size(); },
        [&]() { auto s = omm::HostSystem::load(dhfrPath.string()); sinkN = sinkN + s.pos.size() + s.ti.size(); });

    // 6. HostSystem::load ApoA1-scale (92,224 atoms, full)
    runPairedAbba("HostSystem::load ApoA1 (92,224 atoms, full)", 7, 2,
        [&]() { auto s = ref::loadHostSystem(apoa1Path.string()); sinkN = sinkN + s.pos.size() + s.ti.size(); },
        [&]() { auto s = omm::HostSystem::load(apoa1Path.string()); sinkN = sinkN + s.pos.size() + s.ti.size(); });
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;

    std::string pattern = (fs::temp_directory_path() / "omm_host_perf_parity_XXXXXX").string();
    if (!mkdtemp(pattern.data())) {
        std::fprintf(stderr, "cannot create temp dir\n");
        return 1;
    }
    const fs::path dir = pattern;
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{dir};

    runProlateParitySuite();
    runSystemParitySuite(dir);
    std::printf("omm_host_perf_parity_test: ALL 0-ULP / byte-exact parity & negative refusal checks passed\n");
    if (bench) runBenchmarks(dir);
    return 0;
}
