// BF16 accuracy, bitwise determinism, frozen-weight invariance, FP64 central-difference gradcheck, and benchmark
// harness for AlphaFold 2's template embedders (grad/af2tmpl.cuh): PairBlock, Templates (multimer & monomer), TemplateRows.
//
//   nvcc -O2 -std=c++17 -arch=sm_90a grad/test_af2tmpl_bf16.cu -lcublas -lcublasLt -ldl -lcurand -o test_af2tmpl_bf16
//   nvcc -O2 -std=c++17 -arch=sm_90a -DGRAD_F64 grad/test_af2tmpl_bf16.cu -lcublas -lcublasLt -ldl -lcurand -o test_af2tmpl_f64
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "cli.h"
#include "af2tmpl.cuh"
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
  unsigned seed = 23;
  std::function<void(const std::string&, g::Param&, size_t)> fn(double wSd = 0.05) {
    return [this, wSd](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len);
      ps.add(p);
      std::vector<double> h(len, 0.0);
      if (nm.find("/scale") != std::string::npos) {
        std::fill(h.begin(), h.end(), 1.0);
      } else if (nm.find("/offset") != std::string::npos || nm.find("/bias") != std::string::npos ||
                 nm.find("_b") != std::string::npos) {
        h = gaussH(len, ++seed, 0.02);
      } else {
        h = gaussH(len, ++seed, wSd);
      }
      std::vector<g::real> r(h.begin(), h.end());
      GK(cudaMemcpy(p.w, r.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
    };
  }
};

static g::real* makePairMask(int L, unsigned seed, bool allowEmptyLine = true) {
  std::vector<double> h((size_t)L * L, 1.0);
  for (int i = 0; i < L; ++i)
    for (int j = 0; j < L; ++j) {
      const size_t idx = (size_t)i * L + j;
      // In -DGRAD_F64 central-difference gradcheck, keep diagonal entries unmasked so no attention row is 100% masked:
      // af2Sdpa clips logits to [-1e8, 1e8] in forward with a straight-through gradient in softmaxBwdK, which agrees
      // with finite differences iff every row has >=1 unmasked key (so masked keys have P = exp(-1e8 - mx) == 0).
      if ((allowEmptyLine && (i == 1 || j == std::min(3, L - 1))) ||
          (i != j && ((idx * 2654435761ull + seed) % 11 == 0)))
        h[idx] = 0.0;
    }
  return devR(h);
}

static std::vector<const g::real*> makeTemplateFeats(int L, int T, bool multimer, unsigned seed) {
  const size_t pr = (size_t)L * L;
  std::vector<const g::real*> F(T, nullptr);
  for (int t = 0; t < T; ++t) {
    std::vector<int> aat(L);
    unsigned long long x = (seed + t * 31u) * 2654435761ull + 7;
    for (int i = 0; i < L; ++i) {
      x = x * 6364136223846793005ull + 1442695040888963407ull;
      aat[i] = (int)((x >> 20) % 21);
    }
    std::vector<double> pos((size_t)L * 37 * 3, 0.0), msk((size_t)L * 37, 1.0);
    auto jitter = gaussH(pos.size(), seed + 100 + t, 0.8);
    for (int i = 0; i < L; ++i) {
      for (int a = 0; a < 37; ++a) {
        pos[((size_t)i * 37 + a) * 3 + 0] = 3.8 * i + 0.5 * (a % 3) + jitter[((size_t)i * 37 + a) * 3 + 0];
        pos[((size_t)i * 37 + a) * 3 + 1] = 1.2 * (a % 5) + jitter[((size_t)i * 37 + a) * 3 + 1];
        pos[((size_t)i * 37 + a) * 3 + 2] = 0.9 * ((i + a) % 4) + jitter[((size_t)i * 37 + a) * 3 + 2];
      }
      if (i % 7 == 4) msk[(size_t)i * 37 + 3] = 0.0;
    }
    int* aatD = devI(aat);
    g::real *posD = devR(pos), *mskD = devR(msk), *fD = nullptr;
    GK(cudaMalloc(&fD, pr * 88 * sizeof(g::real)));
    g::af2::tmplPairFeatK<<<g::blocks(pr), 256, 0, g::STREAM>>>(aatD, posD, mskD, fD, L, multimer);
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaFree(aatD)); GK(cudaFree(posD)); GK(cudaFree(mskD));
    F[t] = fD;
  }
  return F;
}

#ifdef GRAD_F64
static int gradcheckArm(bool multimer, double rel, bool verbose) {
  const int L = 9, T = 3, nb = 2, Hh = 4, factor = 2, attH = 4, attD = 16, RF = multimer ? 34 : 57;
  const size_t pr = (size_t)L * L, R = (size_t)T * L;
  printf("gradcheck (%s): L %d, T %d, blocks %d, RF %d\n", multimer ? "multimer" : "monomer", L, T, nb, RF);
  Init in; in.seed = multimer ? 11 : 73;
  g::af2::Templates m;
  g::af2::forEachParam(m, multimer, nb, Hh, factor, attH, attD, in.fn(0.08));
  g::af2::TemplateRows rw;
  g::af2::forEachParam(rw, RF, in.fn(0.08));
  auto F = makeTemplateFeats(L, T, multimer, multimer ? 5 : 19);
  g::real* mask = makePairMask(L, 3, false);
  g::real *pair = devR(gaussH(pr * m.Cz, 301, 1.0)), *ct = devR(gaussH(pr * m.Cz, 302, 1.0));
  g::real *feat = devR(gaussH(R * RF, 303, 1.0)), *ctr = devR(gaussH(R * 256, 304, 1.0));
  g::real *out, *dp, *ro;
  GK(cudaMalloc(&out, pr * m.Cz * sizeof(g::real)));
  GK(cudaMalloc(&dp, pr * m.Cz * sizeof(g::real)));
  GK(cudaMalloc(&ro, R * 256 * sizeof(g::real)));

  auto fwd = [&] {
    g::ARENA.reset();
    GK(cudaMemsetAsync(out, 0, pr * m.Cz * sizeof(g::real), g::STREAM));
    g::af2::templatesForward(m, F, pair, mask, L, out);
    g::af2::rowsForward(rw, feat, ro, R);
  };
  in.ps.zeroGrad();
  g::ARENA.reset();
  GK(cudaMemsetAsync(out, 0, pr * m.Cz * sizeof(g::real), g::STREAM));
  GK(cudaMemsetAsync(dp, 0, pr * m.Cz * sizeof(g::real), g::STREAM));
  auto s = g::af2::templatesForward(m, F, pair, mask, L, out);
  g::af2::templatesBackward(m, F, s, pair, mask, ct, dp);
  auto rs = g::af2::rowsForward(rw, feat, ro, R);
  g::af2::rowsBackward(rw, rs, feat, ctr, R);
  GK(cudaStreamSynchronize(g::STREAM));

  g::GradCheck gc;
  gc.rel = rel; gc.verbose = verbose;
  gc.add("in/pair", pair, dp, pr * m.Cz);
  for (auto* p : in.ps.all) gc.add(*p);
  gc.output(out, ct, pr * m.Cz);
  gc.output(ro, ctr, R * 256);
  return gc.run(fwd);
}

int main(int argc, char** argv) {
  bool verbose = false;
  double rel = 1e-8;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--verbose")) verbose = true;
    else if (auto v = g::cli::value(argv[i], "--rel")) rel = g::cli::number(argv[i], v);
    else g::cli::unknown(argv[i]);
  }
  g::init();
  int failed = 0;
  failed += gradcheckArm(true, rel, verbose);
  failed += gradcheckArm(false, rel, verbose);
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
  printf("  %-62s %zu differing elements%s\n", what, bad, bad ? "  <-- MISMATCH" : "");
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

static void checkTemplatesArm(bool multimer, int L, int T, int nb, int attD, const char* title) {
  const int Hh = 4, factor = 2, attH = 4, RF = multimer ? 34 : 57;
  const size_t pr = (size_t)L * L, R = (size_t)T * L;
  Init in; in.seed = multimer ? 31 : (57 + attD + T);
  g::af2::Templates m;
  g::af2::forEachParam(m, multimer, nb, Hh, factor, attH, attD, in.fn(0.05));
  g::af2::TemplateRows rw;
  g::af2::forEachParam(rw, RF, in.fn(0.05));

  auto F = makeTemplateFeats(L, T, multimer, multimer ? 13 : 29);
  float* mask = makePairMask(L, 9);
  float *pair = devR(gaussH(pr * m.Cz, 701, 1.0)), *ct = devR(gaussH(pr * m.Cz, 702, 1.0));
  float *feat = devR(gaussH(R * RF, 703, 1.0)), *ctr = devR(gaussH(R * 256, 704, 1.0));
  float *out0 = devR(gaussH(pr * m.Cz, 705, 0.3));
  float *out, *dp, *ro;
  GK(cudaMalloc(&out, pr * m.Cz * sizeof(float)));
  GK(cudaMalloc(&dp, pr * m.Cz * sizeof(float)));
  GK(cudaMalloc(&ro, R * 256 * sizeof(float)));

  auto runOnce = [&](bool bf, bool det, bool collectGrads = true) {
    g::setBf16(bf);
    g::setDeterministic(det);
    in.ps.zeroGrad();
    g::ARENA.reset();
    GK(cudaMemcpyAsync(out, out0, pr * m.Cz * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemsetAsync(dp, 0, pr * m.Cz * sizeof(float), g::STREAM));
    auto s = g::af2::templatesForward(m, F, pair, mask, L, out);
    g::af2::templatesBackward(m, F, s, pair, mask, ct, dp);
    auto rs = g::af2::rowsForward(rw, feat, ro, R);
    g::af2::rowsBackward(rw, rs, feat, ctr, R);
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaGetLastError());
    Run r;
    r.out = {hostv(out, pr * m.Cz), hostv(ro, R * 256), hostv(dp, pr * m.Cz)};
    if (collectGrads) for (auto* p : in.ps.all) r.grads.push_back(hostv(p->g, p->n));
    return r;
  };

  Run fp = runOnce(false, false);
  Run bf1 = runOnce(true, false);
  Run bf2 = runOnce(true, false);
  compareRuns(title, fp, bf1, bf2, in.ps.all, {"pair out (+out0)", "template rows out", "d pair"},
              2, 1e-2, multimer ? 6.5e-2 : 3.5e-2, multimer ? 6.0e-2 : 3.5e-2, 9e-2);

  // Bitwise determinism in BF16 mode
  Run det1 = runOnce(true, true);
  Run det2 = runOnce(true, true);
  size_t badDet = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badDet += diffBits(det1.out[i], det2.out[i]);
  for (size_t i = 0; i < det1.grads.size(); ++i) badDet += diffBits(det1.grads[i], det2.grads[i]);
  reportBits("BF16 deterministic run-to-run (outputs + d_pair + all param grads)", badDet);

  // In-place out == pair aliasing check (pairCopy += templates(pairCopy); pass mutated pairCopy into backward!)
  {
    float* pairCopy = nullptr;
    GK(cudaMalloc(&pairCopy, pr * m.Cz * sizeof(float)));
    g::setBf16(true); g::setDeterministic(true);
    in.ps.zeroGrad(); g::ARENA.reset();
    GK(cudaMemcpyAsync(pairCopy, pair, pr * m.Cz * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemsetAsync(dp, 0, pr * m.Cz * sizeof(float), g::STREAM));
    auto sInPlace = g::af2::templatesForward(m, F, pairCopy, mask, L, pairCopy);
    g::af2::templatesBackward(m, F, sInPlace, pairCopy, mask, ct, dp);
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaGetLastError());
    auto ipDp = hostv(dp, pr * m.Cz);
    size_t badIp = diffBits(ipDp, det1.out[2]);
    // Compare all template parameter gradients (excluding TemplateRows params which weren't run here)
    for (size_t i = 0; i < in.ps.all.size(); ++i) {
      if (in.ps.all[i]->name.find("template_embedding") != std::string::npos)
        badIp += diffBits(hostv(in.ps.all[i]->g, in.ps.all[i]->n), det1.grads[i]);
    }
    reportBits("BF16 out==pair (mutated pairCopy -> bwd) d_pair + all tmpl grads", badIp);
    GK(cudaFree(pairCopy));
  }

  // Partial freeze + full freezeParams check
  if (multimer) {
    float *sw2 = m.w[2].g, *sb3 = m.b[3].g;
    m.w[2].g = nullptr; m.b[3].g = nullptr;
    Run pf = runOnce(true, true, false);
    m.w[2].g = sw2; m.b[3].g = sb3;
    size_t badPf = 0;
    for (size_t i = 0; i < det1.out.size(); ++i) badPf += diffBits(pf.out[i], det1.out[i]);
    reportBits("BF16 partial-freeze (w[2], b[3] frozen) bitwise match", badPf);
  } else {
    float* skw = m.kw.g;
    m.kw.g = nullptr;
    Run pf = runOnce(true, true, false);
    auto vwG = hostv(m.vw.g, m.vw.n);
    m.kw.g = skw;
    size_t vwIdx = 0;
    for (size_t i = 0; i < in.ps.all.size(); ++i) if (in.ps.all[i] == &m.vw) vwIdx = i;
    size_t badPf = diffBits(vwG, det1.grads[vwIdx]);
    for (size_t i = 0; i < det1.out.size(); ++i) badPf += diffBits(pf.out[i], det1.out[i]);
    reportBits("BF16 partial-freeze (kw frozen, vw + d_pair bitwise match)", badPf);
  }

  g::freezeParams(in.ps);
  Run fz = runOnce(true, true, false);
  size_t badFz = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badFz += diffBits(fz.out[i], det1.out[i]);
  reportBits("BF16 freezeParams (outputs + d_pair bitwise match)", badFz);
  g::setDeterministic(false);
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static int runBench(int L, int T, bool bf, const std::string& mode) {
  const bool multimer = (mode != "monomer");
  const int nb = 2, Hh = 4, factor = 2, attH = 4, attD = 16, RF = multimer ? 34 : 57;
  const size_t pr = (size_t)L * L, R = (size_t)T * L;

  g::ARENA.growable();
  g::setBf16(bf);
  g::setDeterministic(false);

  Init in; in.seed = multimer ? 101 : 202;
  g::af2::Templates m;
  g::af2::forEachParam(m, multimer, nb, Hh, factor, attH, attD, in.fn(0.04));
  g::af2::TemplateRows rw;
  g::af2::forEachParam(rw, RF, in.fn(0.04));

  auto F = makeTemplateFeats(L, T, multimer, 43);
  float* mask = makePairMask(L, 17);
  float *pair = devR(gaussH(pr * m.Cz, 801, 1.0)), *ct = devR(gaussH(pr * m.Cz, 802, 1.0));
  float *feat = devR(gaussH(R * RF, 803, 1.0)), *ctr = devR(gaussH(R * 256, 804, 1.0));
  float *out, *dp, *ro;
  GK(cudaMalloc(&out, pr * m.Cz * sizeof(float)));
  GK(cudaMalloc(&dp, pr * m.Cz * sizeof(float)));
  GK(cudaMalloc(&ro, R * 256 * sizeof(float)));

  const int warmup = 2, timed = 5;
  std::vector<double> fwds, bwds, tots;
  size_t fwdHigh = 0, stepHigh = 0;

  for (int r = 0; r < warmup + timed; ++r) {
    in.ps.zeroGrad();
    g::ARENA.reset(); g::ARENA.high = 0;
    GK(cudaMemcpyAsync(out, pair, pr * m.Cz * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemsetAsync(dp, 0, pr * m.Cz * sizeof(float), g::STREAM));
    GK(cudaStreamSynchronize(g::STREAM));
    auto t0 = std::chrono::steady_clock::now();
    auto s = g::af2::templatesForward(m, F, pair, mask, L, out);
    auto rs = g::af2::rowsForward(rw, feat, ro, R);
    GK(cudaStreamSynchronize(g::STREAM));
    auto t1 = std::chrono::steady_clock::now();
    const size_t fh = g::ARENA.high;
    g::af2::rowsBackward(rw, rs, feat, ctr, R);
    g::af2::templatesBackward(m, F, s, pair, mask, ct, dp);
    GK(cudaStreamSynchronize(g::STREAM));
    auto t2 = std::chrono::steady_clock::now();
    if (r >= warmup) {
      const double fm = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double bm = std::chrono::duration<double, std::milli>(t2 - t1).count();
      fwds.push_back(fm); bwds.push_back(bm); tots.push_back(fm + bm);
      fwdHigh = fh; stepHigh = g::ARENA.high;
    }
  }
  printf("BENCH mode=%s L=%d T=%d precision=%s forward=%.2f ms backward=%.2f ms total=%.2f ms fwd_high=%.1f MiB arena_high=%.1f MiB\n",
         mode.c_str(), L, T, bf ? "bf16" : "fp32", median(fwds), median(bwds), median(tots),
         (double)fwdHigh / (1024.0 * 1024.0), (double)stepHigh / (1024.0 * 1024.0));
  return 0;
}

int main(int argc, char** argv) {
  bool bench = false, bf = false;
  int L = 256, T = 4;
  std::string mode = "multimer";
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--bench")) bench = true;
    else if (!strcmp(argv[i], "--bf16")) bf = true;
    else if (auto v = g::cli::value(argv[i], "--L")) L = g::cli::count(argv[i], v);
    else if (auto v = g::cli::value(argv[i], "--T")) T = g::cli::count(argv[i], v);
    else if (auto v = g::cli::value(argv[i], "--mode")) mode = g::cli::path(argv[i], v);
    else g::cli::unknown(argv[i]);
  }
  g::init();
  if (bench) return runBench(L, T, bf, mode);

  checkTemplatesArm(true, 48, 4, 2, 16, "AF2 Multimer Templates + Rows (L 48, T 4, nb 2, C 64, Cz 128, RF 34)");
  checkTemplatesArm(false, 48, 4, 2, 16, "AF2 Monomer Templates + Rows (L 48, T 4, nb 2, C 64, Cz 128, attD 16, RF 57)");
  checkTemplatesArm(false, 32, 5, 1, 16, "AF2 Monomer Templates T>4 path (L 32, T 5, nb 1, attD 16)");
  checkTemplatesArm(false, 32, 5, 1, 8, "AF2 Monomer Templates general warp path (L 32, T 5, nb 1, attD 8)");
  checkTemplatesArm(true, 17, 2, 1, 16, "AF2 Multimer Templates odd-L fallback + BF16 Rows (L 17, T 2, nb 1)");
  checkTemplatesArm(false, 17, 10, 1, 16, "AF2 Monomer Templates odd-L + T=10 (>8) + out==pair qw.g check (L 17, T 10, nb 1)");
  printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
#endif
