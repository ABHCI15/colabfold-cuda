// BF16 accuracy, determinism, frozen-weight invariance, FP64 central-difference gradcheck, and benchmark harness for
// ESMFold2's trunk training glue (grad/ef2trunk.cuh): Shim, ZInit, Trunk (experimental & parcae), Distogram, MsaEncoder.
//
//   nvcc -O2 -std=c++17 -arch=sm_90a grad/test_ef2trunk_bf16.cu -lcublas -lcublasLt -ldl -lcurand -o test_ef2trunk_bf16
//   nvcc -O2 -std=c++17 -arch=sm_90a -DGRAD_F64 grad/test_ef2trunk_bf16.cu -lcublas -lcublasLt -ldl -lcurand -o test_ef2trunk_f64
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "cli.h"
#include "ef2trunk.cuh"
#include "gradcheck.cuh"

namespace g = grad;

static std::vector<double> gaussH(size_t n, unsigned seed, double sd) {
  std::vector<double> v(n);
  unsigned long long x = seed * 2654435761ull + 1;
  for (auto& e : v) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const double u1 = ((x >> 11) + 0.5) / 9007199254740992.0;
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const double u2 = ((x >> 11) + 0.5) / 9007199254740992.0;
    e = sd * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  return v;
}
static g::real* devR(const std::vector<double>& h) {
  std::vector<g::real> r(h.begin(), h.end());
  g::real* d = nullptr;
  GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(g::real)));
  if (!r.empty()) GK(cudaMemcpy(d, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}
static int* devI(const std::vector<int>& h) {
  int* d = nullptr;
  GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(int)));
  if (!h.empty()) GK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}

struct Init {
  g::Params ps;
  unsigned seed = 17;
  std::function<void(const std::string&, g::Param&, size_t)> fn(double wSd = 0.05) {
    return [this, wSd](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len);
      ps.add(p);
      std::vector<double> h(len, 0.0);
      if (nm.find("/scale") != std::string::npos || nm.find("Scale") != std::string::npos) {
        std::fill(h.begin(), h.end(), 1.0);
      } else if (nm.find("decay") != std::string::npos) {
        h = gaussH(len, ++seed, 0.05);
        for (auto& v : h) v += 0.75;
      } else if (nm.find("/offset") != std::string::npos || nm.find("Offset") != std::string::npos ||
                 nm.find("/bias") != std::string::npos || nm.find("Bias") != std::string::npos) {
        h = gaussH(len, ++seed, 0.02);
      } else {
        h = gaussH(len, ++seed, wSd);
      }
      std::vector<g::real> r(h.begin(), h.end());
      GK(cudaMemcpy(p.w, r.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
    };
  }
};

static g::ef2::Tokens makeTokens(int T, unsigned seed) {
  std::vector<int> ri(T), asym(T), sym(T), ent(T), ti(T);
  const int c1 = T / 2, c2 = (3 * T) / 4;
  for (int i = 0; i < T; ++i) {
    const int ch = i < c1 ? 0 : (i < c2 ? 1 : 2);
    const int base = ch == 0 ? 0 : (ch == 1 ? c1 : c2);
    ri[i] = (i - base) / ((i % 5 == 0) ? 2 : 1);
    asym[i] = ch;
    sym[i] = ch == 2 ? 1 : ch;
    ent[i] = ch == 2 ? 0 : ch;
    ti[i] = i;
  }
  std::vector<double> bonds((size_t)T * T, 0.0);
  unsigned long long x = seed * 2654435761ull + 13;
  for (int k = 0; k < std::max(2, T / 4); ++k) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const int i = (int)((x >> 16) % T);
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const int j = (int)((x >> 16) % T);
    if (i != j) bonds[(size_t)i * T + j] = bonds[(size_t)j * T + i] = 1.0;
  }
  return g::ef2::Tokens{devI(ri), devI(asym), devI(sym), devI(ent), devI(ti), devR(bonds), T};
}

static int* makeTokenToRow(int T, int R, bool shared = false) {
  std::vector<int> t2r(T, -1);
  int r = R - 1;
  for (int t = 0; t < T && r >= 0; ++t) {
    if (T - t > r + 1 && (t % 11 == 3)) continue;  // leave a sparse set of row-less tokens (-1)
    t2r[t] = r--;
  }
  if (shared && T > 3) t2r[3] = t2r[0];  // two nonadjacent tokens share a row, some still have no row
  return devI(t2r);
}

static g::ef2::MsaBatch makeMsaBatch(int S, int T, unsigned seed) {
  const size_t N = (size_t)S * T;
  std::vector<int> rows(N);
  std::vector<double> del(N, 0.0), mask(N, 1.0);
  unsigned long long x = seed * 2654435761ull + 29;
  for (size_t i = 0; i < N; ++i) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    rows[i] = (int)((x >> 20) % 33);
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    if (((x >> 20) & 3) == 0) del[i] = (double)(((x >> 24) % 9) + 1);
    if (i >= (size_t)T && ((x >> 30) % 7) == 0) mask[i] = 0.0;
  }
  return g::ef2::MsaBatch{devI(rows), devR(del), devR(mask), S, T};
}

#ifdef GRAD_F64
static int gradcheckPipeline(bool parcae, double rel, bool verbose) {
  const int T = 10, R = 8, S = 5, Cm = 32, C = 32, Si = 24, B = 16, pf = 2;
  const int nb = 2, nl = parcae ? 1 : 0, nc = parcae ? 1 : 0, lp = 2;
  const size_t PT = (size_t)T * T, P = PT * C;
  printf("gradcheck (%s): T %d, R %d, S %d, Cm %d, C %d, blocks %d, loops %d\n",
         parcae ? "parcae" : "experimental", T, R, S, Cm, C, nb, lp);
  Init in; in.seed = parcae ? 211 : 101;
  g::ef2::Shim sh; g::ef2::forEachParam(sh, Cm, C, S, in.fn(0.08));
  g::ef2::ZInit zm; g::ef2::forEachParam(zm, Si, C, in.fn(0.08));
  g::ef2::Trunk tk; g::ef2::forEachParam(tk, C, pf, nb, nl, nc, parcae, in.fn(0.08));
  g::ef2::Distogram dg; g::ef2::forEachParam(dg, C, B, in.fn(0.08));
  int* t2r = makeTokenToRow(T, R, parcae);
  std::vector<g::real*> st(S), dst(S); std::vector<const g::real*> stc(S);
  for (int k = 0; k < S; ++k) {
    stc[k] = st[k] = devR(gaussH((size_t)R * Cm, 300 + k, 1.0));
    if (k == 2) dst[k] = nullptr;  // verify null dstate handling
    else GK(cudaMalloc(&dst[k], (size_t)R * Cm * sizeof(g::real)));
  }
  g::ef2::Tokens tok = makeTokens(T, 7);
  g::real* sIn = devR(gaussH((size_t)T * Si, 401, 1.0));
  g::real* z0 = devR(gaussH(P, 402, 0.2));
  g::real *lm, *zi, *z, *lg, *sTok;
  GK(cudaMalloc(&lm, P * sizeof(g::real)));
  GK(cudaMalloc(&zi, P * sizeof(g::real)));
  GK(cudaMalloc(&z, P * sizeof(g::real)));
  GK(cudaMalloc(&lg, PT * B * sizeof(g::real)));
  GK(cudaMalloc(&sTok, (size_t)T * C * sizeof(g::real)));
  const g::real p = parcae ? (g::real)0.25 : (g::real)0.0;
  g::ef2::ShimSave ss; g::ef2::TrunkRun tr;
  auto fwd = [&] {
    g::ARENA.reset();
    ss = g::ef2::shimForward(sh, stc, R, t2r, T, lm);
    GK(cudaMemcpyAsync(sTok, ss.s, (size_t)T * C * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM));
    g::ef2::zinitForward(zm, tok, sIn, parcae ? nullptr : lm, zi);
    g::ef2::trunkForward(tk, tr, zi, parcae ? lm : nullptr, parcae ? z0 : nullptr, T, lp, p, 17, z);
    g::ef2::distogramForward(dg, z, T, lg);
  };
  g::real *ctLg = devR(gaussH(PT * B, 501, 1.0)), *ctZ = devR(gaussH(P, 502, 0.3)), *ctTok = devR(gaussH((size_t)T * C, 503, 0.2));
  in.ps.zeroGrad();
  fwd();
  g::real *dz, *dzi, *dlm, *dsIn, *dz0;
  for (g::real** q : {&dz, &dzi, &dlm, &dz0}) { GK(cudaMalloc(q, P * sizeof(g::real))); GK(cudaMemset(*q, 0, P * sizeof(g::real))); }
  GK(cudaMalloc(&dsIn, (size_t)T * Si * sizeof(g::real))); GK(cudaMemset(dsIn, 0, (size_t)T * Si * sizeof(g::real)));
  GK(cudaMemcpy(dz, ctZ, P * sizeof(g::real), cudaMemcpyDeviceToDevice));
  g::ef2::distogramBackward(dg, z, T, ctLg, dz);
  g::ef2::trunkBackward(tk, tr, zi, parcae ? lm : nullptr, dz, dzi, parcae ? dlm : nullptr, parcae ? dz0 : nullptr);
  g::ef2::zinitBackward(zm, tok, sIn, dzi, dsIn, parcae ? nullptr : dlm);
  g::ef2::shimBackward(sh, ss, dlm, ctTok, dst);
  GK(cudaStreamSynchronize(g::STREAM));
  g::GradCheck gc;
  gc.rel = rel; gc.verbose = verbose;
  for (int k = 0; k < S; ++k) if (dst[k]) gc.add("in/state" + std::to_string(k), st[k], dst[k], (size_t)R * Cm);
  gc.add("in/sInputs", sIn, dsIn, (size_t)T * Si);
  if (parcae) gc.add("in/z0", z0, dz0, P);
  for (auto* q : in.ps.all) gc.add(*q);
  gc.output(lg, ctLg, PT * B);
  gc.output(z, ctZ, P);
  gc.output(sTok, ctTok, (size_t)T * C);
  return gc.run(fwd);
}

static int gradcheckMsa(double rel, bool verbose) {
  const int T = 9, S = 6, Si = 24, Cm = 32, C = 32, H = 4, D = 8, Hh = 16, nb = 2, pf = 2, mf = 2;
  const size_t P = (size_t)T * T * C;
  printf("gradcheck (MsaEncoder): T %d, S %d, Cm %d, C %d, blocks %d\n", T, S, Cm, C, nb);
  Init in; in.seed = 313;
  g::ef2::MsaEncoder enc;
  g::ef2::forEachParam(enc, Si, Cm, C, H, D, Hh, nb, pf, mf, in.fn(0.08),
                       [nb](const std::string& nm) { return nm.find("blocks/" + std::to_string(nb - 1) + "/") == std::string::npos; });
  g::ef2::MsaBatch mb = makeMsaBatch(S, T, 19);
  g::real *z0 = devR(gaussH(P, 601, 1.0)), *sIn = devR(gaussH((size_t)T * Si, 602, 1.0)), *ct = devR(gaussH(P, 603, 1.0));
  g::real *z, *dz, *ds;
  GK(cudaMalloc(&z, P * sizeof(g::real)));
  GK(cudaMalloc(&dz, P * sizeof(g::real)));
  GK(cudaMalloc(&ds, (size_t)T * Si * sizeof(g::real)));
  g::ef2::MsaEncRun run;
  auto fwd = [&] {
    g::ARENA.reset();
    GK(cudaMemcpyAsync(z, z0, P * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM));
    g::ef2::msaEncForward(enc, mb, run, sIn, z);
  };
  in.ps.zeroGrad();
  fwd();
  GK(cudaMemcpy(dz, ct, P * sizeof(g::real), cudaMemcpyDeviceToDevice));
  GK(cudaMemset(ds, 0, (size_t)T * Si * sizeof(g::real)));
  g::ef2::msaEncBackward(enc, mb, run, sIn, dz, ds);
  GK(cudaStreamSynchronize(g::STREAM));
  g::GradCheck gc;
  gc.rel = rel; gc.verbose = verbose;
  gc.add("in/zInit", z0, dz, P);
  gc.add("in/sInputs", sIn, ds, (size_t)T * Si);
  for (auto* q : in.ps.all) gc.add(*q);
  gc.output(z, ct, P);
  return gc.run(fwd);
}

int main(int argc, char** argv) {
  bool verbose = false;
  double rel = 1e-7;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--verbose")) verbose = true;
    else if (auto v = g::cli::value(argv[i], "--rel")) rel = g::cli::number(argv[i], v);
    else g::cli::unknown(argv[i]);
  }
  g::init();
  int failed = 0;
  failed += gradcheckPipeline(false, rel, verbose);
  failed += gradcheckPipeline(true, rel, verbose);
  failed += gradcheckMsa(rel, verbose);
  printf("%s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}
#else

static std::vector<float> hostv(const float* d, size_t n) {
  std::vector<float> h(n);
  if (n) GK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
  return h;
}
struct Acc { double e = 0, y = 0; };
static double rms(const std::vector<float>& a, const std::vector<float>& b, Acc* acc = nullptr) {
  double e = 0, y = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = (double)a[i] - (double)b[i];
    e += d * d;
    y += (double)b[i] * (double)b[i];
  }
  if (acc) { acc->e += e; acc->y += y; }
  return std::sqrt(e / (y + 1e-30));
}
static size_t diffBits(const std::vector<float>& a, const std::vector<float>& b) {
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ua = 0, ub = 0;
    memcpy(&ua, &a[i], 4);
    memcpy(&ub, &b[i], 4);
    bad += (ua != ub);
  }
  return bad;
}

static int fails = 0;
static void report(const char* what, double r, double bar) {
  printf("  %-62s %.2e%s\n", what, r, r > bar ? "  <-- ABOVE" : "");
  fails += !(r <= bar);
}
static void reportBits(const char* what, size_t bad) {
  printf("  %-62s %zu differing elements%s\n", what, bad, bad ? "  <-- NON-DETERMINISTIC" : "");
  fails += (bad != 0);
}

struct Run { std::vector<std::vector<float>> out, grads; };
static void compareRuns(const char* title, const Run& fp, const Run& bf1, const Run& bf2,
                        const std::vector<g::Param*>& ps, const std::vector<const char*>& outNames,
                        size_t nFwdOuts, double outBar, double inBar, double allGradBar, double tensorBar) {
  printf("%s\n", title);
  for (size_t i = 0; i < fp.out.size(); ++i)
    report(outNames[i], rms(bf1.out[i], fp.out[i]), i < nFwdOuts ? outBar : inBar);
  Acc all; size_t count = 0;
  std::vector<Acc> per(ps.size());
  for (size_t i = 0; i < ps.size(); ++i) {
    rms(bf1.grads[i], fp.grads[i], &per[i]);
    all.e += per[i].e; all.y += per[i].y; count += ps[i]->n;
  }
  report("every parameter gradient", std::sqrt(all.e / (all.y + 1e-30)), allGradBar);
  double worst = 0; std::string wn;
  for (size_t i = 0; i < ps.size(); ++i) {
    const double r = std::sqrt(per[i].e / std::max(per[i].y, 1e-2 * ps[i]->n * all.y / std::max<size_t>(count, 1)));
    if (r > worst) { worst = r; wn = ps[i]->name; }
  }
  char buf[192];
  snprintf(buf, sizeof buf, "worst tensor (%s)", wn.c_str());
  report(buf, worst, tensorBar);
  double selfOut = 0, selfGrad = 0;
  for (size_t i = 0; i < bf1.out.size(); ++i) selfOut = std::max(selfOut, rms(bf1.out[i], bf2.out[i]));
  for (size_t i = 0; i < bf1.grads.size(); ++i) selfGrad = std::max(selfGrad, rms(bf1.grads[i], bf2.grads[i]));
  printf("  bf16 twice (non-det): max out/d_in %.2e, max param grad %.2e\n", selfOut, selfGrad);
}

static void checkPipelineAccuracy(bool parcae) {
  const int T = 48, R = parcae ? 45 : 44, S = 37, Cm = 256, C = 128, Si = 128, B = 64, pf = 2;
  const int nb = 3, nl = parcae ? 1 : 0, nc = parcae ? 1 : 0, lp = 2;
  const size_t PT = (size_t)T * T, P = PT * C;
  Init in; in.seed = parcae ? 41 : 19;
  g::ef2::Shim sh; g::ef2::forEachParam(sh, Cm, C, S, in.fn(0.04));
  g::ef2::ZInit zm; g::ef2::forEachParam(zm, Si, C, in.fn(0.04));
  g::ef2::Trunk tk; g::ef2::forEachParam(tk, C, pf, nb, nl, nc, parcae, in.fn(0.04));
  g::ef2::Distogram dg; g::ef2::forEachParam(dg, C, B, in.fn(0.04));

  int* t2r = makeTokenToRow(T, R, parcae);
  std::vector<float*> st(S), dst(S); std::vector<const float*> stc(S);
  for (int k = 0; k < S; ++k) {
    stc[k] = st[k] = devR(gaussH((size_t)R * Cm, 1000 + k, 1.0));
    if (k == 7) dst[k] = nullptr;
    else GK(cudaMalloc(&dst[k], (size_t)R * Cm * sizeof(float)));
  }
  g::ef2::Tokens tok = makeTokens(T, parcae ? 13 : 9);
  float* sIn = devR(gaussH((size_t)T * Si, 1200, 1.0));
  float* z0 = devR(gaussH(P, 1201, 0.2));
  float *ctLg = devR(gaussH(PT * B, 1202, 1.0)), *ctZ = devR(gaussH(P, 1203, 0.2)), *ctTok = devR(gaussH((size_t)T * C, 1204, 0.2));
  float *lm, *zi, *z, *lg, *dz, *dzi, *dlm, *dsIn, *dz0;
  for (float** q : {&lm, &zi, &z, &dz, &dzi, &dlm, &dz0}) GK(cudaMalloc(q, P * sizeof(float)));
  GK(cudaMalloc(&lg, PT * B * sizeof(float)));
  GK(cudaMalloc(&dsIn, (size_t)T * Si * sizeof(float)));
  const float p = parcae ? 0.25f : 0.f;

  auto runOnce = [&](bool bf, bool det, bool collectGrads = true) {
    g::setBf16(bf);
    g::setDeterministic(det);
    in.ps.zeroGrad();
    g::ARENA.reset();
    for (int k = 0; k < S; ++k) if (dst[k]) GK(cudaMemsetAsync(dst[k], 0, (size_t)R * Cm * sizeof(float), g::STREAM));
    GK(cudaMemsetAsync(dz, 0, P * sizeof(float), g::STREAM));
    GK(cudaMemsetAsync(dzi, 0, P * sizeof(float), g::STREAM));
    GK(cudaMemsetAsync(dlm, 0, P * sizeof(float), g::STREAM));
    GK(cudaMemsetAsync(dz0, 0, P * sizeof(float), g::STREAM));
    GK(cudaMemsetAsync(dsIn, 0, (size_t)T * Si * sizeof(float), g::STREAM));

    g::ef2::ShimSave ss = g::ef2::shimForward(sh, stc, R, t2r, T, lm);
    g::ef2::zinitForward(zm, tok, sIn, parcae ? nullptr : lm, zi);
    g::ef2::TrunkRun tr;
    g::ef2::trunkForward(tk, tr, zi, parcae ? lm : nullptr, parcae ? z0 : nullptr, T, lp, p, 77, z);
    g::ef2::distogramForward(dg, z, T, lg);

    GK(cudaMemcpyAsync(dz, ctZ, P * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
    g::ef2::distogramBackward(dg, z, T, ctLg, dz);
    g::ef2::trunkBackward(tk, tr, zi, parcae ? lm : nullptr, dz, dzi, parcae ? dlm : nullptr, parcae ? dz0 : nullptr);
    g::ef2::zinitBackward(zm, tok, sIn, dzi, dsIn, parcae ? nullptr : dlm);
    g::ef2::shimBackward(sh, ss, dlm, ctTok, dst);
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaGetLastError());

    Run r;
    r.out = {hostv(lg, PT * B), hostv(z, P), hostv(dsIn, (size_t)T * Si), hostv(dst[0], (size_t)R * Cm), hostv(dst[S - 1], (size_t)R * Cm)};
    if (parcae) r.out.push_back(hostv(dz0, P));
    if (collectGrads) for (auto* q : in.ps.all) r.grads.push_back(hostv(q->g, q->n));
    return r;
  };

  Run fp = runOnce(false, false);
  Run bf1 = runOnce(true, false);
  Run bf2 = runOnce(true, false);
  std::vector<const char*> names = {"distogram logits", "trunk pair", "d s_inputs", "d state[0]", "d state[36]"};
  if (parcae) names.push_back("d z0");
  compareRuns(parcae ? "ESMFold2 Parcae Trunk pipeline (T 48, R 45, S 37, nb 3, loops 2, p 0.25)"
                     : "ESMFold2 Experimental Trunk pipeline (T 48, R 44, S 37, nb 3, loops 2)",
              fp, bf1, bf2, in.ps.all, names, 2, 1.5e-2, 3.5e-2, 1.5e-2, 6e-2);

  // Bitwise determinism in BF16 mode
  Run det1 = runOnce(true, true);
  Run det2 = runOnce(true, true);
  size_t badDet = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badDet += diffBits(det1.out[i], det2.out[i]);
  for (size_t i = 0; i < det1.grads.size(); ++i) badDet += diffBits(det1.grads[i], det2.grads[i]);
  reportBits("BF16 deterministic run-to-run (outputs + d_in + all param grads)", badDet);

  // Partial freeze (zInit1 frozen, zInit2 active) + full freezeParams check
  float* savedZ1G = zm.z1.w.g;
  zm.z1.w.g = nullptr;
  Run partFz = runOnce(true, true, false);
  auto z2GradPart = hostv(zm.z2.w.g, zm.z2.w.n);
  zm.z1.w.g = savedZ1G;
  size_t z2Idx = 0;
  for (size_t i = 0; i < in.ps.all.size(); ++i) if (in.ps.all[i] == &zm.z2.w) z2Idx = i;
  size_t badPart = diffBits(z2GradPart, det1.grads[z2Idx]);
  for (size_t i = 0; i < det1.out.size(); ++i) badPart += diffBits(partFz.out[i], det1.out[i]);
  reportBits("BF16 partial-freeze (zInit1 frozen, zInit2 + d_in bitwise match)", badPart);

  g::freezeParams(in.ps);
  Run fullFz = runOnce(true, true, false);
  size_t badFz = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badFz += diffBits(fullFz.out[i], det1.out[i]);
  reportBits("BF16 freezeParams (outputs + d_in bitwise match)", badFz);
  g::setDeterministic(false);
}

static void checkMsaAccuracy() {
  const int T = 48, S = 64, Si = 128, Cm = 64, C = 128, H = 8, D = 8, Hh = 16, nb = 3, pf = 2, mf = 2;
  const size_t P = (size_t)T * T * C;
  Init in; in.seed = 83;
  g::ef2::MsaEncoder enc;
  g::ef2::forEachParam(enc, Si, Cm, C, H, D, Hh, nb, pf, mf, in.fn(0.04),
                       [nb](const std::string& nm) { return nm.find("blocks/" + std::to_string(nb - 1) + "/") == std::string::npos; });
  g::ef2::MsaBatch mb = makeMsaBatch(S, T, 53);
  float *z0 = devR(gaussH(P, 2001, 1.0)), *sIn = devR(gaussH((size_t)T * Si, 2002, 1.0)), *ct = devR(gaussH(P, 2003, 1.0));
  float *z, *dz, *ds;
  GK(cudaMalloc(&z, P * sizeof(float)));
  GK(cudaMalloc(&dz, P * sizeof(float)));
  GK(cudaMalloc(&ds, (size_t)T * Si * sizeof(float)));

  auto runOnce = [&](bool bf, bool det, bool collectGrads = true) {
    g::setBf16(bf);
    g::setDeterministic(det);
    in.ps.zeroGrad();
    g::ARENA.reset();
    GK(cudaMemcpyAsync(z, z0, P * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemcpyAsync(dz, ct, P * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemsetAsync(ds, 0, (size_t)T * Si * sizeof(float), g::STREAM));
    g::ef2::MsaEncRun run;
    g::ef2::msaEncForward(enc, mb, run, sIn, z);
    g::ef2::msaEncBackward(enc, mb, run, sIn, dz, ds);
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaGetLastError());
    Run r;
    r.out = {hostv(z, P), hostv(dz, P), hostv(ds, (size_t)T * Si)};
    if (collectGrads) for (auto* q : in.ps.all) r.grads.push_back(hostv(q->g, q->n));
    return r;
  };

  Run fp = runOnce(false, false);
  Run bf1 = runOnce(true, false);
  Run bf2 = runOnce(true, false);
  compareRuns("ESMFold2 MsaEncoder (T 48, S 64, Cm 64, C 128, nb 3, last block no-PWA)",
              fp, bf1, bf2, in.ps.all, {"pair out", "d z_init", "d s_inputs"}, 1, 1e-2, 3.5e-2, 1.5e-2, 5e-2);

  Run det1 = runOnce(true, true);
  Run det2 = runOnce(true, true);
  size_t badDet = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badDet += diffBits(det1.out[i], det2.out[i]);
  for (size_t i = 0; i < det1.grads.size(); ++i) badDet += diffBits(det1.grads[i], det2.grads[i]);
  reportBits("BF16 deterministic run-to-run (outputs + d_in + all param grads)", badDet);

  g::freezeParams(in.ps);
  Run fullFz = runOnce(true, true, false);
  size_t badFz = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badFz += diffBits(fullFz.out[i], det1.out[i]);
  reportBits("BF16 freezeParams (outputs + d_in bitwise match)", badFz);
  g::setDeterministic(false);
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static int runBench(int T, bool bf, const std::string& mode) {
  g::ARENA.growable();
  g::setBf16(bf);
  g::setDeterministic(false);
  const int warmup = 2, timed = 5;
  std::vector<double> fwds, bwds, tots;
  size_t fwdHigh = 0, stepHigh = 0;

  if (mode == "msa") {
    const int S = 128, Si = 448, Cm = 64, C = 256, H = 8, D = 8, Hh = 32, nb = 4, pf = 2, mf = 2;
    const size_t P = (size_t)T * T * C;
    Init in; in.seed = 97;
    g::ef2::MsaEncoder enc;
    g::ef2::forEachParam(enc, Si, Cm, C, H, D, Hh, nb, pf, mf, in.fn(0.03),
                         [nb](const std::string& nm) { return nm.find("blocks/" + std::to_string(nb - 1) + "/") == std::string::npos; });
    g::ef2::MsaBatch mb = makeMsaBatch(S, T, 61);
    float *z0 = devR(gaussH(P, 3001, 1.0)), *sIn = devR(gaussH((size_t)T * Si, 3002, 1.0)), *ct = devR(gaussH(P, 3003, 1.0));
    float *z, *dz, *ds;
    GK(cudaMalloc(&z, P * sizeof(float)));
    GK(cudaMalloc(&dz, P * sizeof(float)));
    GK(cudaMalloc(&ds, (size_t)T * Si * sizeof(float)));
    for (int r = 0; r < warmup + timed; ++r) {
      in.ps.zeroGrad();
      g::ARENA.reset(); g::ARENA.high = 0;
      GK(cudaMemcpyAsync(z, z0, P * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
      GK(cudaMemcpyAsync(dz, ct, P * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
      GK(cudaMemsetAsync(ds, 0, (size_t)T * Si * sizeof(float), g::STREAM));
      GK(cudaStreamSynchronize(g::STREAM));
      auto t0 = std::chrono::steady_clock::now();
      g::ef2::MsaEncRun run;
      g::ef2::msaEncForward(enc, mb, run, sIn, z);
      GK(cudaStreamSynchronize(g::STREAM));
      auto t1 = std::chrono::steady_clock::now();
      const size_t fh = g::ARENA.high;
      g::ef2::msaEncBackward(enc, mb, run, sIn, dz, ds);
      GK(cudaStreamSynchronize(g::STREAM));
      auto t2 = std::chrono::steady_clock::now();
      if (r >= warmup) {
        const double fm = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double bm = std::chrono::duration<double, std::milli>(t2 - t1).count();
        fwds.push_back(fm); bwds.push_back(bm); tots.push_back(fm + bm);
        fwdHigh = fh; stepHigh = g::ARENA.high;
      }
    }
  } else {
    const bool glueOnly = (mode == "glue");
    const int R = T - 2, S = 37, Cm = 1152, C = 256, Si = 448, B = 64, pf = 2;
    const int nb = 6, nl = 1, nc = 1, lp = 3;
    const size_t PT = (size_t)T * T, P = PT * C;
    Init in; in.seed = 71;
    g::ef2::Shim sh; g::ef2::forEachParam(sh, Cm, C, S, in.fn(0.03));
    g::ef2::ZInit zm; g::ef2::forEachParam(zm, Si, C, in.fn(0.03));
    g::ef2::Trunk tk; if (!glueOnly) g::ef2::forEachParam(tk, C, pf, nb, nl, nc, true, in.fn(0.03));
    g::ef2::Distogram dg; g::ef2::forEachParam(dg, C, B, in.fn(0.03));

    int* t2r = makeTokenToRow(T, R);
    std::vector<float*> st(S), dst(S); std::vector<const float*> stc(S);
    for (int k = 0; k < S; ++k) {
      stc[k] = st[k] = devR(gaussH((size_t)R * Cm, 4000 + k, 1.0));
      GK(cudaMalloc(&dst[k], (size_t)R * Cm * sizeof(float)));
    }
    g::ef2::Tokens tok = makeTokens(T, 37);
    float* sIn = devR(gaussH((size_t)T * Si, 4200, 1.0));
    float* ctLg = devR(gaussH(PT * B, 4201, 1.0));
    float* dsIn; GK(cudaMalloc(&dsIn, (size_t)T * Si * sizeof(float)));

    for (int r = 0; r < warmup + timed; ++r) {
      in.ps.zeroGrad();
      g::ARENA.reset(); g::ARENA.high = 0;
      GK(cudaMemsetAsync(dsIn, 0, (size_t)T * Si * sizeof(float), g::STREAM));
      GK(cudaStreamSynchronize(g::STREAM));
      auto t0 = std::chrono::steady_clock::now();
      float* lm = g::ARENA.get(P);
      g::ef2::ShimSave ss = g::ef2::shimForward(sh, stc, R, t2r, T, lm);
      float* zi = g::ARENA.get(P);
      g::ef2::zinitForward(zm, tok, sIn, glueOnly ? lm : nullptr, zi);
      g::ef2::TrunkRun tr;
      float* z = zi;
      if (!glueOnly) {
        z = g::ARENA.get(P);
        g::ef2::trunkForward(tk, tr, zi, lm, nullptr, T, lp, 0.25f, 99, z);
      }
      float* lg = g::ARENA.get(PT * B);
      g::ef2::distogramForward(dg, z, T, lg);
      GK(cudaStreamSynchronize(g::STREAM));
      auto t1 = std::chrono::steady_clock::now();
      const size_t fh = g::ARENA.high;

      float* dz = g::ARENA.zeros(P);
      g::ef2::distogramBackward(dg, z, T, ctLg, dz);
      float* dlm = g::ARENA.zeros(P);
      if (!glueOnly) {
        float* dzi = g::ARENA.zeros(P);
        g::ef2::trunkBackward(tk, tr, zi, lm, dz, dzi, dlm, nullptr);
        g::ef2::zinitBackward(zm, tok, sIn, dzi, dsIn, nullptr);
      } else {
        g::ef2::zinitBackward(zm, tok, sIn, dz, dsIn, dlm);
      }
      g::ef2::shimBackward(sh, ss, dlm, nullptr, dst);
      GK(cudaStreamSynchronize(g::STREAM));
      auto t2 = std::chrono::steady_clock::now();
      if (r >= warmup) {
        const double fm = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double bm = std::chrono::duration<double, std::milli>(t2 - t1).count();
        fwds.push_back(fm); bwds.push_back(bm); tots.push_back(fm + bm);
        fwdHigh = fh; stepHigh = g::ARENA.high;
      }
    }
  }
  printf("BENCH mode=%s T=%d precision=%s forward=%.2f ms backward=%.2f ms total=%.2f ms fwd_high=%.1f MiB arena_high=%.1f MiB\n",
         mode.c_str(), T, bf ? "bf16" : "fp32", median(fwds), median(bwds), median(tots),
         (double)fwdHigh / (1024.0 * 1024.0), (double)stepHigh / (1024.0 * 1024.0));
  return 0;
}

int main(int argc, char** argv) {
  bool bench = false, bf = false;
  int T = 192;
  std::string mode = "parcae";
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--bench")) bench = true;
    else if (!strcmp(argv[i], "--bf16")) bf = true;
    else if (auto v = g::cli::value(argv[i], "--T")) T = g::cli::count(argv[i], v);
    else if (auto v = g::cli::value(argv[i], "--mode")) mode = g::cli::path(argv[i], v);
    else g::cli::unknown(argv[i]);
  }
  g::init();
  if (bench) return runBench(T, bf, mode);

  checkPipelineAccuracy(false);
  checkPipelineAccuracy(true);
  checkMsaAccuracy();
  printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
#endif
