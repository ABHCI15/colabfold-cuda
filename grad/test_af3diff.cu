// The AF3 lineage's diffusion transformer for training (grad/af3diff.cuh), three ways:
//   1. float32: the whole token transformer's forward against af3's prepareTransformer + diffusionTransformer<float>
//      on a family's bundle (read through its weight walk);
//   2. --bf16: BF16 mode (and DETERMINISTIC, frozen weights, CUDA graph capture) against float32 on DiffTransformer
//      and AtomStack across the dialect switches;
//   3. -DGRAD_F64: the backward against central differences, on small random transformers under every switch
//      (q/k LayerNorm, Boltz-2's up-gate, rf3's noResidual, chai-1's AdaLN, kept saves with batched samples).
//
//   nvcc -O2 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/test-af3diff grad/test_af3diff.cu -lcublas -lcublasLt -ldl -lcurand
//   grad/test-af3diff [--bundle=model-af3-full-f32] [--family=af3] [--n=29]
//   grad/test-af3diff --bf16
//   nvcc -O2 -std=c++17 -arch=sm_80 -DGRAD_F64 -o grad/test-af3diff-f64 grad/test_af3diff.cu -lcublas -lcurand
#ifndef GRAD_F64
#include "../af3/src/trunk.cuh"
#include "../af3/src/atom.cuh"
#include "../af3/src/diffusion.cuh"
#include "../cpp/featurise/af3_weights.h"
#endif
#include <cstring>
#include "af3diff.cuh"
#include "gradcheck.cuh"

namespace g = grad;

static g::real* devReal(const std::vector<double>& h) {
  std::vector<g::real> r(h.begin(), h.end());
  g::real* d; GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(g::real)));
  GK(cudaMemcpy(d, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}
static std::vector<double> gauss(size_t n, unsigned seed, double sd) {
  std::vector<double> v(n);
  unsigned long long x = seed * 2654435761ull + 1;
  for (auto& e : v) {
    double u1, u2;
    x = x * 6364136223846793005ull + 1442695040888963407ull; u1 = ((x >> 11) + 0.5) / 9007199254740992.0;
    x = x * 6364136223846793005ull + 1442695040888963407ull; u2 = ((x >> 11) + 0.5) / 9007199254740992.0;
    e = sd * std::sqrt(-2 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  return v;
}

#ifndef GRAD_F64
struct BfAcc { double e = 0, y = 0; };
static double rmsVec(const std::vector<float>& a, const std::vector<float>& b, BfAcc* acc = nullptr) {
  double e = 0, y = 0;
  for (size_t i = 0; i < a.size(); ++i) { e += (double)(a[i] - b[i]) * (a[i] - b[i]); y += (double)b[i] * b[i]; }
  if (acc) { acc->e += e; acc->y += y; }
  return std::sqrt(e / (y + 1e-30));
}
static int checkBf16Arm(const char* title, const std::vector<std::vector<float>>& fOut,
                        const std::vector<std::vector<float>>& bOut, const std::vector<std::vector<float>>& fG,
                        const std::vector<std::vector<float>>& bG, const std::vector<g::Param*>& ps,
                        const char* const* names) {
  int bad = 0;
  auto rep = [&](const char* what, double r, double bar) {
    printf("  %-58s %.2e%s\n", what, r, r > bar ? "  <-- ABOVE" : "");
    bad += !(r <= bar);
  };
  printf("%s\n", title);
  for (size_t i = 0; i < fOut.size(); ++i) rep(names[i], rmsVec(bOut[i], fOut[i]), 1e-2);
  BfAcc all; size_t count = 0;
  std::vector<BfAcc> per(ps.size());
  for (size_t i = 0; i < ps.size(); ++i) {
    rmsVec(bG[i], fG[i], &per[i]); all.e += per[i].e; all.y += per[i].y; count += ps[i]->n;
  }
  rep("every parameter gradient", std::sqrt(all.e / (all.y + 1e-30)), 1e-2);
  double worst = 0; std::string wn;
  for (size_t i = 0; i < ps.size(); ++i) {
    double r = std::sqrt(per[i].e / std::max(per[i].y, 1e-2 * ps[i]->n * all.y / std::max<size_t>(count, 1)));
    if (r > worst) { worst = r; wn = ps[i]->name; }
  }
  char buf[192]; snprintf(buf, sizeof buf, "worst tensor (%s)", wn.c_str());
  rep(buf, worst, 3e-2);
  return bad;
}
static size_t bitDiff(const std::vector<float>& a, const std::vector<float>& b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i) d += memcmp(&a[i], &b[i], 4) != 0;
  return d;
}

static int runBf16Checks() {
  int failed = 0;
  g::init();
  g::ARENA.growable();
  // 1. DiffTransformer across dialect arms + DETERMINISTIC + frozen + CUDA graph
  struct DtCase { const char* name; bool kq, up, noRes, chai, keep; };
  const DtCase dtCases[3] = {
      {"BF16 DiffTransformer (AF3, n 64, S 2, recompute)", false, false, false, false, false},
      {"BF16 DiffTransformer (kqNorm + upGate, n 64, S 2, keep)", true, true, false, false, true},
      {"BF16 DiffTransformer (chai AdaLN + noResidual, n 64, S 2)", false, false, true, true, false},
  };
  for (int ci = 0; ci < 3; ++ci) {
    const DtCase& c = dtCases[ci];
    const int n = 64, S = 2, pad = 5, rows = n * S;
    g::af3::DiffTransformer t;
    t.C = 256; t.Cc = 128; t.Cz = 64; t.H = 8; t.D = 32; t.perSuper = 2; t.factor = 2;
    t.noResidual = c.noRes; t.chai = c.chai;
    g::Params ps;
    g::af3::forEachParam(t, "dt", 2, c.up, c.kq, [&](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len); ps.add(p);
    });
    unsigned seed = 41 + ci * 100;
    for (auto* p : ps.all) {
      bool sc = p->name.find("Scale") != std::string::npos && p->name.find("ScaleWeights") == std::string::npos &&
                p->name.find("ScaleBias") == std::string::npos;
      auto v = gauss(p->n, ++seed, sc ? 0.05 : 0.05);
      if (sc) for (auto& x : v) x += 1.0;
      std::vector<float> r(v.begin(), v.end());
      GK(cudaMemcpy(p->w, r.data(), p->n * 4, cudaMemcpyHostToDevice));
    }
    std::vector<double> mk(rows, 1.0);
    for (int s = 0; s < S; ++s) for (int i = n - pad; i < n; ++i) mk[(size_t)s * n + i] = 0.0;
    auto ctH = gauss((size_t)rows * t.C, 91 + ci, 1.0);
    for (int s = 0; s < S; ++s)
      for (int i = n - pad; i < n; ++i)
        for (int ch = 0; ch < t.C; ++ch) ctH[((size_t)s * n + i) * t.C + ch] = 0.0;
    float *act = devReal(gauss((size_t)rows * t.C, 81 + ci, 1.0)),
          *cond = devReal(gauss((size_t)rows * t.Cc, 82 + ci, 1.0)),
          *pc = devReal(gauss((size_t)n * n * t.Cz, 83 + ci, 1.0)),
          *mask = devReal(mk), *ct = devReal(ctH);
    float *out, *dact, *dcond, *dpc;
    GK(cudaMalloc(&out, (size_t)rows * t.C * 4)); GK(cudaMalloc(&dact, (size_t)rows * t.C * 4));
    GK(cudaMalloc(&dcond, (size_t)rows * t.Cc * 4)); GK(cudaMalloc(&dpc, (size_t)n * n * t.Cz * 4));
    std::vector<std::vector<float>> outs[2], grads[2];
    g::af3::DiffRun run;
    run.keep = c.keep;
    for (int bfa = 0; bfa < 2; ++bfa) {
      g::setBf16(bfa == 1);
      ps.zeroGrad(); g::ARENA.reset();
      GK(cudaMemsetAsync(dcond, 0, (size_t)rows * t.Cc * 4, g::STREAM));
      GK(cudaMemsetAsync(dpc, 0, (size_t)n * n * t.Cz * 4, g::STREAM));
      g::af3::transformerForward(t, run, act, cond, mask, pc, out, n, S);
      g::af3::transformerBackward(t, run, cond, mask, pc, ct, dact, dcond, dpc);
      outs[bfa] = {g::host(out, (size_t)rows * t.C), g::host(dact, (size_t)rows * t.C),
                   g::host(dcond, (size_t)rows * t.Cc), g::host(dpc, (size_t)n * n * t.Cz)};
      for (auto* p : ps.all) grads[bfa].push_back(g::host(p->g, p->n));
    }
    const char* names[4] = {"out", "d act", "d cond", "d pairCond"};
    failed += checkBf16Arm(c.name, outs[0], outs[1], grads[0], grads[1], ps.all, names);
    if (ci == 1) {
      // DETERMINISTIC in BF16: run-to-run, CUDA graph capture, and frozen weights
      g::setBf16(true); g::setDeterministic(true);
      auto oneRun = [&]() {
        ps.zeroGrad(); g::ARENA.reset();
        GK(cudaMemsetAsync(dcond, 0, (size_t)rows * t.Cc * 4, g::STREAM));
        GK(cudaMemsetAsync(dpc, 0, (size_t)n * n * t.Cz * 4, g::STREAM));
        g::af3::transformerForward(t, run, act, cond, mask, pc, out, n, S);
        g::af3::transformerBackward(t, run, cond, mask, pc, ct, dact, dcond, dpc);
        return std::vector<std::vector<float>>{g::host(out, (size_t)rows * t.C), g::host(dact, (size_t)rows * t.C),
                                               g::host(dcond, (size_t)rows * t.Cc), g::host(dpc, (size_t)n * n * t.Cz)};
      };
      auto allP = [&]() {
        std::vector<float> v;
        for (auto* p : ps.all) if (p->g) { auto h = g::host(p->g, p->n); v.insert(v.end(), h.begin(), h.end()); }
        return v;
      };
      auto r1 = oneRun(); auto p1 = allP();
      auto r2 = oneRun(); auto p2 = allP();
      size_t pd = bitDiff(p1, p2), id = 0;
      for (size_t j = 0; j < r1.size(); ++j) id += bitDiff(r1[j], r2[j]);
      // CUDA graph capture on a non-blocking stream
      size_t gd = 0;
      {
        cudaStream_t own; GK(cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking));
        g::STREAM = own; GB(cublasSetStream(g::BLAS, own));
        oneRun();
        cudaGraph_t gr; cudaGraphExec_t ge;
        GK(cudaStreamBeginCapture(own, cudaStreamCaptureModeThreadLocal));
        ps.zeroGrad(); g::ARENA.reset();
        GK(cudaMemsetAsync(dcond, 0, (size_t)rows * t.Cc * 4, own));
        GK(cudaMemsetAsync(dpc, 0, (size_t)n * n * t.Cz * 4, own));
        g::af3::transformerForward(t, run, act, cond, mask, pc, out, n, S);
        g::af3::transformerBackward(t, run, cond, mask, pc, ct, dact, dcond, dpc);
        GK(cudaStreamEndCapture(own, &gr));
        GK(cudaGraphInstantiate(&ge, gr, 0));
        for (int rep = 0; rep < 2; ++rep) {
          GK(cudaGraphLaunch(ge, own)); GK(cudaStreamSynchronize(own));
          std::vector<std::vector<float>> rg = {g::host(out, (size_t)rows * t.C), g::host(dact, (size_t)rows * t.C),
                                                g::host(dcond, (size_t)rows * t.Cc), g::host(dpc, (size_t)n * n * t.Cz)};
          for (size_t j = 0; j < r1.size(); ++j) gd += bitDiff(r1[j], rg[j]);
        }
        GK(cudaGraphExecDestroy(ge)); GK(cudaGraphDestroy(gr));
        g::STREAM = 0; GB(cublasSetStream(g::BLAS, 0)); GK(cudaStreamDestroy(own));
      }
      g::freezeParams(ps);
      auto r3 = oneRun();
      size_t fd = 0;
      for (size_t j = 0; j < r1.size(); ++j) fd += bitDiff(r1[j], r3[j]);
      printf("  DETERMINISTIC BF16 DiffTransformer: param diff %zu, in diff %zu, graph diff %zu, frozen diff %zu\n",
             pd, id, gd, fd);
      if (pd || id || gd || fd) { printf("  <-- NOT BITWISE\n"); ++failed; }
      g::setDeterministic(false); g::setBf16(false);
    }
    g::af3::releaseRun(run);
  }

  // 2. AtomStack (both standalone and batched StackPre/StackGrads across S = 2 samples)
  for (int arm = 0; arm < 2; ++arm) {
    const bool shared = arm == 1;
    const int sub1 = 6, S = shared ? 2 : 1, subsets = sub1 * S, Q = 32, K = 128, C = 128, Cp = 16, H = 4, D = 32, nb = 2;
    const size_t Rq1 = (size_t)sub1 * Q, Rk1 = (size_t)sub1 * K, Rq = (size_t)subsets * Q, Rk = (size_t)subsets * K;
    g::af3::AtomStack st; st.C = C; st.Cp = Cp; st.H = H; st.D = D;
    g::Params ps;
    g::af3::forEachParam(st, "enc", nb, arm == 1, false, arm == 1,
                         [&](const std::string& nm, g::Param& p, size_t len) { g::allocParam(p, nm, len); ps.add(p); },
                         arm == 1, false);
    for (auto& bk : st.blocks) { bk.keyMasked = true; bk.chained = arm == 1; bk.maskActPerBlock = arm == 1; }
    unsigned seed = 311 + arm * 50;
    for (auto* p : ps.all) {
      bool sc = p->name.find("LayerNormScale") != std::string::npos;
      auto v = gauss(p->n, ++seed, 0.05);
      if (sc) for (auto& x : v) x += 1.0;
      std::vector<float> r(v.begin(), v.end());
      GK(cudaMemcpy(p->w, r.data(), p->n * 4, cudaMemcpyHostToDevice));
    }
    std::vector<int> idx(Rk); std::vector<double> gm(Rk, 1.0), qm(Rq, 1.0), km(Rk, 1.0);
    for (int s = 0; s < S; ++s) qm[(size_t)(s + 1) * Rq1 - 1] = 0.0;
    for (int s = 0; s < S; ++s)
      for (int w = 0; w < sub1; ++w)
        for (int kk = 0; kk < K; ++kk) {
          int qi = w * Q - 16 + kk;
          bool ok = qi >= 0 && qi < (int)Rq1;
          size_t at = ((size_t)s * sub1 + w) * K + kk;
          idx[at] = ok ? (int)(s * Rq1) + qi : (int)(s * Rq1);
          gm[at] = ok ? 1.0 : 0.0;
          km[at] = ok ? qm[idx[at]] : 0.0;
        }
    int *dIdx, *dIdx1;
    GK(cudaMalloc(&dIdx, Rk * 4)); GK(cudaMemcpy(dIdx, idx.data(), Rk * 4, cudaMemcpyHostToDevice));
    GK(cudaMalloc(&dIdx1, Rk1 * 4)); GK(cudaMemcpy(dIdx1, idx.data(), Rk1 * 4, cudaMemcpyHostToDevice));
    float *gmd = devReal(gm), *qmd = devReal(qm), *kmd = devReal(km);
    float *gmd1 = devReal(std::vector<double>(gm.begin(), gm.begin() + Rk1));
    float *qmd1 = devReal(std::vector<double>(qm.begin(), qm.begin() + Rq1));
    float *kmd1 = devReal(std::vector<double>(km.begin(), km.begin() + Rk1));
    float *act = devReal(gauss(Rq * C, 401 + arm, 1.0)), *qc = devReal(gauss(Rq1 * C, 402 + arm, 1.0)),
          *pair = devReal(gauss(Rq1 * K * Cp, 403 + arm, 1.0));
    auto ctH = gauss(Rq * C, 404 + arm, 1.0);
    for (size_t i = 0; i < Rq; ++i) if (qm[i] == 0.0) for (int ch = 0; ch < C; ++ch) ctH[i * C + ch] = 0.0;
    float* ct = devReal(ctH);
    float *kc, *mb, *out, *dact, *dqc, *dkc, *dpair;
    GK(cudaMalloc(&kc, Rk1 * C * 4)); GK(cudaMalloc(&mb, Rq1 * K * 4));
    GK(cudaMalloc(&out, Rq * C * 4)); GK(cudaMalloc(&dact, Rq * C * 4));
    GK(cudaMalloc(&dqc, Rq1 * C * 4)); GK(cudaMalloc(&dkc, Rk1 * C * 4)); GK(cudaMalloc(&dpair, Rq1 * K * Cp * 4));
    g::af3::AtomCtx c1{{dIdx1, gmd1, (int)Rk1}, qmd1, kmd1, qc, kc, mb, sub1, Q, K, 0};
    g::af3::AtomCtx cS{{dIdx, gmd, (int)Rk}, qmd, kmd, qc, kc, mb, subsets, Q, K, shared ? sub1 : 0};
    std::vector<std::vector<float>> outs[2], grads[2];
    for (int bfa = 0; bfa < 2; ++bfa) {
      g::setBf16(bfa == 1);
      ps.zeroGrad(); g::ARENA.reset();
      GK(cudaMemsetAsync(dqc, 0, Rq1 * C * 4, g::STREAM));
      GK(cudaMemsetAsync(dkc, 0, Rk1 * C * 4, g::STREAM));
      GK(cudaMemsetAsync(dpair, 0, Rq1 * K * Cp * 4, g::STREAM));
      g::af3::gather(c1.toKeys, qc, kc, C);
      g::af3::atomMaskBiasK<<<g::blocks(Rq1 * K), 256, 0, g::STREAM>>>(qmd1, kmd1, mb, sub1, Q, K, true);
      g::af3::StackRun sr;
      if (shared) {
        g::af3::StackPre pre = g::af3::stackPre(st, c1, pair);
        g::af3::StackGrads sg = g::af3::stackGrads(st, c1);
        g::af3::stackForward(st, cS, pair, act, out, sr, &pre);
        g::af3::stackBackward(st, cS, pair, sr, ct, dact, nullptr, nullptr, nullptr, &pre, &sg);
        g::af3::stackPreBackward(st, c1, pair, pre, sg, dqc, dkc, dpair);
      } else {
        g::af3::stackForward(st, c1, pair, act, out, sr);
        g::af3::stackBackward(st, c1, pair, sr, ct, dact, dqc, dkc, dpair);
      }
      g::af3::scatter(c1.toKeys, dkc, dqc, C, Rq1);
      outs[bfa] = {g::host(out, Rq * C), g::host(dact, Rq * C), g::host(dqc, Rq1 * C), g::host(dpair, Rq1 * K * Cp)};
      for (auto* p : ps.all) grads[bfa].push_back(g::host(p->g, p->n));
    }
    const char* names[4] = {"out", "d act", "d qCond", "d pair"};
    failed += checkBf16Arm(shared ? "BF16 AtomStack (shared StackPre, S 2, kqNorm + upGate + chained)"
                                  : "BF16 AtomStack (AF3 standalone)",
                           outs[0], outs[1], grads[0], grads[1], ps.all, names);
  }
  g::setBf16(false);
  return failed;
}
#endif

int main(int argc, char** argv) {
  int failed = 0;
#ifdef GRAD_F64
  (void)argc; (void)argv;
  g::init();
  struct Case { const char* what; bool kq, up, noRes, chai, keep; int S; };
  for (Case c : {Case{"AlphaFold 3", false, false, false, false, false, 1},
                 Case{"q/k LayerNorm", true, false, false, false, false, 1},
                 Case{"Boltz-2's up-gate", false, true, false, false, false, 1},
                 Case{"rf3's noResidual", false, false, true, false, false, 1},
                 Case{"chai-1's AdaLN", false, false, false, true, false, 1},
                 Case{"kept saves, S=2 batched (q/k LayerNorm + up-gate)", true, true, false, false, true, 2}}) {
    const int n = 9, pad = 2, rows = n * c.S;
    g::af3::DiffTransformer t;
    t.C = 24; t.Cc = 16; t.Cz = 8; t.H = 2; t.D = 6; t.perSuper = 2; t.factor = 2; t.noResidual = c.noRes; t.chai = c.chai;
    g::Params ps;
    g::af3::forEachParam(t, "dt", 2, c.up, c.kq, [&](const std::string& nm, g::Param& p, size_t len) { g::allocParam(p, nm, len); ps.add(p); });
    unsigned k = 31;
    for (auto* p : ps.all) {
      bool scale = p->name.find("Scale") != std::string::npos && p->name.find("ScaleWeights") == std::string::npos
                   && p->name.find("ScaleBias") == std::string::npos;
      auto v = gauss(p->n, ++k, scale ? 0.1 : 0.3);
      if (scale) for (auto& x : v) x += 1;
      std::vector<g::real> r(v.begin(), v.end());
      GK(cudaMemcpy(p->w, r.data(), p->n * sizeof(g::real), cudaMemcpyHostToDevice));
    }
    std::vector<double> mk(rows, 1);
    for (int s = 0; s < c.S; ++s) for (int i = n - pad; i < n; ++i) mk[(size_t)s * n + i] = 0;
    auto ctH = gauss((size_t)rows * t.C, 77, 1);
    for (int s = 0; s < c.S; ++s)
      for (int i = n - pad; i < n; ++i)
        for (int ch = 0; ch < t.C; ++ch) ctH[((size_t)s * n + i) * t.C + ch] = 0;
    g::real *act = devReal(gauss((size_t)rows * t.C, 71, 1)), *cond = devReal(gauss((size_t)rows * t.Cc, 72, 1)),
            *pc = devReal(gauss((size_t)n * n * t.Cz, 73, 1)), *mask = devReal(mk), *ct = devReal(ctH);
    g::real *out, *dact, *dcond, *dpc;
    GK(cudaMalloc(&out, (size_t)rows * t.C * sizeof(g::real))); GK(cudaMalloc(&dact, (size_t)rows * t.C * sizeof(g::real)));
    GK(cudaMalloc(&dcond, (size_t)rows * t.Cc * sizeof(g::real))); GK(cudaMalloc(&dpc, (size_t)n * n * t.Cz * sizeof(g::real)));
    GK(cudaMemset(dcond, 0, (size_t)rows * t.Cc * sizeof(g::real))); GK(cudaMemset(dpc, 0, (size_t)n * n * t.Cz * sizeof(g::real)));
    ps.zeroGrad();
    g::ARENA.reset();
    g::af3::DiffRun run;
    run.keep = c.keep;
    g::af3::transformerForward(t, run, act, cond, mask, pc, out, n, c.S);
    g::af3::transformerBackward(t, run, cond, mask, pc, ct, dact, dcond, dpc);
    g::GradCheck gc;
    gc.add("in/act", act, dact, (size_t)rows * t.C);
    gc.add("in/cond", cond, dcond, (size_t)rows * t.Cc);
    gc.add("in/pairCond", pc, dpc, (size_t)n * n * t.Cz);
    for (auto* p : ps.all) gc.add(*p);
    gc.output(out, ct, (size_t)rows * t.C);
    printf("diffusion transformer, %s:\n", c.what);
    run.keep = false;
    failed += gc.run([&] { g::ARENA.reset(); g::af3::transformerForward(t, run, act, cond, mask, pc, out, n, c.S); });
  }
#else
  std::string bundle = "model-af3-full-f32", family = "af3";
  int n = 29;
  bool bf16Check = false;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--bundle=", 9)) bundle = argv[i] + 9;
    else if (!strncmp(argv[i], "--family=", 9)) family = argv[i] + 9;
    else if (!strncmp(argv[i], "--n=", 4)) n = atoi(argv[i] + 4);
    else if (!strcmp(argv[i], "--bf16")) bf16Check = true;
  }
  if (bf16Check) {
    failed += runBf16Checks();
    printf("%s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
  }
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  g::STREAM = STREAM;
  g::init();
  M.loadBundle(bundle, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
    lf::weights::Shapes S; S.shape = shapes; return lf::weights::af3WeightLines(family, S); });
  const std::string Tn = "diffusion.transformer";
  g::af3::DiffTransformer t;
  t.C = (int)M.meta(Tn + ".channels"); t.Cc = (int)M.meta(Tn + ".condChannels"); t.Cz = (int)M.meta(Tn + ".pairChannels");
  t.H = (int)M.meta(Tn + ".heads"); t.D = (int)M.meta(Tn + ".dimension"); t.perSuper = (int)M.meta(Tn + ".blocksPerSuperBlock");
  t.factor = (int)M.meta(Tn + ".transitionFactor"); t.noResidual = M.flag(Tn + ".noResidual"); t.chai = M.flag(Tn + ".chaiAdaLn");
  int nSuper = 0; while (M.has(Tn + ".superBlocks." + std::to_string(nSuper) + ".pairLogitsProjection")) ++nSuper;
  const bool up = M.has(Tn + ".superBlocks.0.blocks.0.ffwAToB"), kq = M.has(Tn + ".superBlocks.0.blocks.0.queryLayerNormScale");
  g::Params ps;
  g::af3::forEachParam(t, Tn, nSuper, up, kq, [&](const std::string& nm, g::Param& p, size_t len) {
    g::allocParam(p, nm, len); ps.add(p);
    if (M.at(nm).length != len) { fprintf(stderr, "%s: %zu in the bundle, %zu expected\n", nm.c_str(), M.at(nm).length, len); exit(1); }
    GK(cudaMemcpy(p.w, W(nm), len * 4, cudaMemcpyDeviceToDevice));
  });
  setAdaMode(t.chai);
  const int pad = 3;
  std::vector<double> mk(n, 1); for (int i = n - pad; i < n; ++i) mk[i] = 0;
  auto actH = gauss((size_t)n * t.C, 1, 1), condH = gauss((size_t)n * t.Cc, 2, 1), pcH = gauss((size_t)n * n * t.Cz, 3, 1);
  g::real *act = devReal(actH), *cond = devReal(condH), *pc = devReal(pcH), *mask = devReal(mk), *out;
  GK(cudaMalloc(&out, (size_t)n * t.C * 4));
  g::af3::DiffRun run;
  g::af3::transformerForward(t, run, act, cond, mask, pc, out, n);
  float* ref; GK(cudaMalloc(&ref, (size_t)n * t.C * 4));
  GK(cudaMemcpy(ref, act, (size_t)n * t.C * 4, cudaMemcpyDeviceToDevice));
  prepareTransformer(pc, n);
  diffusionTransformer<float>(ref, cond, mask, n);
  CK(cudaStreamSynchronize(STREAM));
  auto a = g::host(out, (size_t)(n - pad) * t.C), r = g::host(ref, (size_t)(n - pad) * t.C);
  double e = g::relRms(a, r);
  printf("%s (%s): %d blocks (%d x %d), C %d, cond %d, pair %d, %dx%d heads, transition x%d%s%s%s%s\n", family.c_str(),
         bundle.c_str(), (int)t.blocks.size(), nSuper, t.perSuper, t.C, t.Cc, t.Cz, t.H, t.D, t.factor, kq ? ", q/k norm" : "",
         up ? ", up-gate" : "", t.noResidual ? ", noResidual" : "", t.chai ? ", chai's AdaLN" : "");
  printf("  against af3's diffusionTransformer<float>: %.3e over %d real tokens\n", e, n - pad);
  if (!(e < 1e-4)) { printf("  <-- ABOVE 1e-4\n"); ++failed; }
#endif
  printf("%s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}
