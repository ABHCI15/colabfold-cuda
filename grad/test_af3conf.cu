// The AF3 lineage's confidence head for training (grad/af3conf.cuh), three ways:
//   1. float32: its PDE, PAE and pLDDT logits - taken to the expectations af3's confidenceHead() returns - against
//      that head on a family's bundle, a real featurised input's target_feat (buildTargetFeat) and random trunk outputs
//      and pseudo-beta positions;
//   2. -DGRAD_F64: the backward against central differences on the same head and input (and --self-test on every
//      synthetic dialect branch at unaligned odd dimensions);
//   3. --self-test / --deterministic (or GRAD_DETERMINISTIC=1): BF16 against FP32 across unaligned N={73,129,256,384},
//      bitwise repeatability under DETERMINISTIC, and selective frozen-parameter zero-grad safety.
//
//   bash grad/port_archive.sh af3 grad/af3-gate.a 80 16
//   nvcc -O1 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/test-af3conf grad/test_af3conf.cu grad/af3-gate.a -lcublas -lcublasLt -ldl -lcurand
//   grad/test-af3conf [--bundle=model-af3-full-f32] [--family=af3] [--input=grad/data/af3-in-af3] [--deterministic] [--self-test]
//   nvcc -O2 -std=c++17 -arch=sm_80 -DGRAD_F64 --default-stream per-thread -o grad/test-af3conf-f64 grad/test_af3conf.cu -lcublas -lcublasLt -ldl -lcurand
#include "../af3/src/trunk.cuh"
#include "../af3/src/diffusion.cuh"
#ifndef GRAD_F64
#include "../af3/src/sampler.cuh"
#include "../cpp/af3/src/scores.cuh"
#include "../af3/src/confidence.cuh"
#endif
#include "../cpp/featurise/af3_weights.h"
#include "af3conf.cuh"
#include "gradcheck.cuh"

namespace g = grad;

static g::real* devReal(const std::vector<double>& h) {
  std::vector<g::real> r(h.begin(), h.end());
  g::real* d; GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(g::real)));
  GK(cudaMemcpy(d, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}
static g::real* devReal(const float* dev, size_t n) {
  std::vector<float> h(n); GK(cudaMemcpy(h.data(), dev, n * 4, cudaMemcpyDeviceToHost));
  return devReal(std::vector<double>(h.begin(), h.end()));
}
static int* devInt(const std::vector<int>& h) {
  int* d; GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(int)));
  GK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}
#ifndef GRAD_F64
static float* devF(const std::vector<double>& h) {
  std::vector<float> r(h.begin(), h.end());
  float* d; GK(cudaMalloc(&d, r.size() * 4)); GK(cudaMemcpy(d, r.data(), r.size() * 4, cudaMemcpyHostToDevice));
  return d;
}
#endif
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
// softmax(row) . centres
static std::vector<double> expect(const std::vector<double>& lg, size_t rows, int bins, const std::vector<double>& centres, double scale) {
  std::vector<double> o(rows);
  for (size_t r = 0; r < rows; ++r) {
    double mx = -1e300, s = 0, w = 0;
    for (int b = 0; b < bins; ++b) mx = std::max(mx, lg[r * bins + b]);
    for (int b = 0; b < bins; ++b) { double e = std::exp(lg[r * bins + b] - mx); s += e; w += e * centres[b]; }
    o[r] = scale * w / s;
  }
  return o;
}
#endif

enum SynthDialect { SD_AF3 = 0, SD_PROTENIX2 = 1, SD_BOLTZ2 = 2, SD_RF3 = 3, SD_CHAI1 = 4 };
static const char* dialectName(int sd) {
  return sd == SD_AF3 ? "af3" : sd == SD_PROTENIX2 ? "protenix2" : sd == SD_BOLTZ2 ? "boltz2" : sd == SD_RF3 ? "rf3" : "chai1";
}

static int runSelfTest() {
  int failed = 0;
#ifdef GRAD_F64
  // Finite-difference gradcheck across all 5 dialect forms at unaligned n=19 (>16: multi-tile pair reductions) and odd F=19
  for (int sd = 0; sd < 5; ++sd) {
    const int n = 19, C = 32, Cs = 32, F = 19, nb = 1;
    const size_t nn = (size_t)n * n;
    g::af3::ConfidenceHead h;
    h.C = C; h.Cs = Cs; h.F = F;
    h.bins = sd == SD_CHAI1 ? 16 : sd == SD_BOLTZ2 ? 64 : 11;
    h.dense = sd == SD_CHAI1 ? 5 : 4;
    h.NB = 16; h.PB = 8;
    h.reembed = sd == SD_BOLTZ2;
    h.globalNorm = sd == SD_RF3;
    h.binMode = sd == SD_CHAI1 ? g::af3::BIN_CHAI : sd == SD_RF3 ? g::af3::BIN_CA : g::af3::BIN_AF3;
    h.unmasked = sd == SD_CHAI1;
    h.preSym = sd == SD_PROTENIX2 || sd == SD_BOLTZ2;
    h.d = g::af3::Dialect{sd == SD_BOLTZ2 || sd == SD_PROTENIX2, sd == SD_RF3};
    const bool parallel = sd == SD_CHAI1;
    auto has = [&](const std::string& k) {
      if (k.find("Offset") != std::string::npos) return true;
      if (k == "confidence.distanceFeatProject") return sd == SD_PROTENIX2;
      if (k == "confidence.inputSingleNormScale") return sd == SD_PROTENIX2;
      if (k == "confidence.leftTargetFeatProjectAbsent") return sd == SD_RF3;
      if (k.find("outputProjectionTransposed") != std::string::npos) return sd == SD_CHAI1;
      if (k == "confidence.logitsLnScale" || k == "confidence.paeLogitsLnScale" || k == "confidence.plddtLnScale") return true;
      if (k == "confidence.interHalfDistanceLogits") return sd == SD_BOLTZ2;
      if (k == "confidence.experimentallyResolvedLogits" || k == "confidence.resolvedLnScale") return sd == SD_AF3;
      return false;
    };
    g::Params ps;
    unsigned pseed = 100 + sd * 37;
    g::af3::forEachParam(h, nb, 2, 16, 2, 16, 2, 2, sd == SD_RF3, true, parallel, has, [&](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len); ps.add(p);
      auto v = gauss(len, ++pseed, nm.find("Scale") != std::string::npos ? 0.3 : 0.15);
      if (nm.find("Scale") != std::string::npos) for (auto& x : v) x += 1.0;
      GK(cudaMemcpy(p.w, v.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
    });
    std::vector<int> ri(n), ti(n), asym(n), ent(n), sym(n);
    for (int i = 0; i < n; ++i) { ri[i] = i % 9; ti[i] = i; asym[i] = i / 7; ent[i] = (i / 7) % 2; sym[i] = (i / 7) / 2; }
    std::vector<double> bondsH(nn, 0), ordersH(nn, 0), smH(n, 1), pmH(nn, 1);
    smH[n - 2] = 0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
      if (i == n - 2 || j == n - 2) pmH[(size_t)i * n + j] = 0;
      if (std::abs(i - j) == 1) { bondsH[(size_t)i * n + j] = 1.0; ordersH[(size_t)i * n + j] = (i % 5) + 1; }
    }
    int *dRi = devInt(ri), *dTi = devInt(ti), *dAs = devInt(asym), *dEn = devInt(ent), *dSy = devInt(sym);
    g::real *dBonds = devReal(bondsH), *dOrders = devReal(ordersH), *sm = devReal(smH), *pm = devReal(pmH);
    g::af3::ConfidenceBatch cb{dRi, dTi, dAs, dEn, dSy, sd == SD_BOLTZ2 ? dBonds : nullptr, sd == SD_BOLTZ2 ? dOrders : nullptr};
    auto zH = gauss(nn * C, 11 + sd, 1.0), sH = gauss((size_t)n * Cs, 21 + sd, sd == SD_PROTENIX2 ? 400.0 : 1.0),
         tfH = gauss((size_t)n * F, 31 + sd, 1.0), bH = gauss((size_t)n * 3, 41 + sd, 12.0);
    g::real *z = devReal(zH), *sg = devReal(sH), *tf = devReal(tfH), *beta = devReal(bH);
    auto ctPdeH = gauss(nn * h.NB, 51 + sd, 1), ctPaeH = gauss(nn * h.NB, 61 + sd, 1),
         ctPlH = gauss((size_t)n * h.dense * h.PB, 71 + sd, 1);
    std::vector<double> ctRsH = h.hasResolved ? gauss((size_t)n * h.dense * 2, 81 + sd, 1) : std::vector<double>{};
    // the loss reads real residues only: a padded query's row is masked in EVERY key, so its logits are q.k - 1e9 and
    // even float64 rounds q.k there to 1e-7 - a padded output is defined by nothing, and a difference of it is noise
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) if (smH[i] == 0 || smH[j] == 0) {
      for (int b = 0; b < h.NB; ++b) {
        ctPdeH[((size_t)i * n + j) * h.NB + b] = 0;
        ctPaeH[((size_t)i * n + j) * h.NB + b] = 0;
      }
    }
    for (int i = 0; i < n; ++i) if (smH[i] == 0) {
      for (int c = 0; c < h.dense * h.PB; ++c) ctPlH[(size_t)i * h.dense * h.PB + c] = 0;
      if (h.hasResolved) for (int c = 0; c < h.dense * 2; ++c) ctRsH[(size_t)i * h.dense * 2 + c] = 0;
    }
    g::real *ctPde = devReal(ctPdeH), *ctPae = devReal(ctPaeH), *ctPl = devReal(ctPlH),
            *ctRs = h.hasResolved ? devReal(ctRsH) : nullptr;
    g::real *oPde, *oPae, *oPl, *oRs = nullptr, *dz, *ds, *dtf;
    GK(cudaMalloc(&oPde, nn * h.NB * 8)); GK(cudaMalloc(&oPae, nn * h.NB * 8));
    GK(cudaMalloc(&oPl, (size_t)n * h.dense * h.PB * 8));
    if (h.hasResolved) GK(cudaMalloc(&oRs, (size_t)n * h.dense * 2 * 8));
    GK(cudaMalloc(&dz, nn * C * 8)); GK(cudaMalloc(&ds, (size_t)n * Cs * 8)); GK(cudaMalloc(&dtf, (size_t)n * F * 8));
    GK(cudaMemset(dz, 0, nn * C * 8)); GK(cudaMemset(ds, 0, (size_t)n * Cs * 8)); GK(cudaMemset(dtf, 0, (size_t)n * F * 8));
    auto fwd = [&] {
      g::ARENA.reset();
      g::af3::ConfidenceLogits o{};
      g::af3::confidenceForward(h, z, sg, tf, beta, sm, pm, pm, n, o, cb);
      GK(cudaMemcpyAsync(oPde, o.pde, nn * h.NB * 8, cudaMemcpyDeviceToDevice, g::STREAM));
      GK(cudaMemcpyAsync(oPae, o.pae, nn * h.NB * 8, cudaMemcpyDeviceToDevice, g::STREAM));
      GK(cudaMemcpyAsync(oPl, o.plddt, (size_t)n * h.dense * h.PB * 8, cudaMemcpyDeviceToDevice, g::STREAM));
      if (oRs) GK(cudaMemcpyAsync(oRs, o.resolved, (size_t)n * h.dense * 2 * 8, cudaMemcpyDeviceToDevice, g::STREAM));
    };
    printf("self-test f64 gradcheck [%s] (n=%d, C=%d, Cs=%d, F=%d)\n", dialectName(sd), n, C, Cs, F);
    ps.zeroGrad(); g::ARENA.reset();
    g::af3::ConfidenceLogits o{};
    auto s = g::af3::confidenceForward(h, z, sg, tf, beta, sm, pm, pm, n, o, cb);
    g::af3::confidenceBackward(h, s, z, sg, tf, sm, pm, pm, g::af3::ConfidenceLogits{ctPde, ctPae, ctPl, ctRs}, dz, ds, dtf, cb);
    g::GradCheck gc;
    gc.add("in/trunkPair", z, dz, nn * C);
    gc.add("in/trunkSingle", sg, ds, (size_t)n * Cs);
    gc.add("in/targetFeat", tf, dtf, (size_t)n * F);
    for (auto* p : ps.all) gc.add(*p);
    gc.output(oPde, ctPde, nn * h.NB); gc.output(oPae, ctPae, nn * h.NB); gc.output(oPl, ctPl, (size_t)n * h.dense * h.PB);
    if (oRs) gc.output(oRs, ctRs, (size_t)n * h.dense * 2);
    failed += gc.run(fwd);
    for (auto* p : ps.all) { GK(cudaFree(p->w)); GK(cudaFree(p->g)); }
    for (void* ptr : {(void*)dRi, (void*)dTi, (void*)dAs, (void*)dEn, (void*)dSy, (void*)dBonds, (void*)dOrders,
                      (void*)sm, (void*)pm, (void*)z, (void*)sg, (void*)tf, (void*)beta, (void*)ctPde, (void*)ctPae,
                      (void*)ctPl, (void*)ctRs, (void*)oPde, (void*)oPae, (void*)oPl, (void*)oRs, (void*)dz, (void*)ds, (void*)dtf})
      if (ptr) GK(cudaFree(ptr));
  }
#else
  struct Case { int sd, n, nb; bool checkDet, checkFrz; };
  const std::vector<Case> cases = {
      {SD_AF3, 73, 2, true, true},
      {SD_AF3, 129, 2, false, false},
      {SD_AF3, 256, 2, false, false},
      {SD_AF3, 384, 2, false, false},
      {SD_BOLTZ2, 73, 2, true, true},
      {SD_BOLTZ2, 129, 2, false, false},
      {SD_BOLTZ2, 256, 2, false, false},
      {SD_BOLTZ2, 384, 2, false, false},
      {SD_PROTENIX2, 129, 2, false, false},
      {SD_RF3, 129, 2, true, true},
      {SD_CHAI1, 73, 2, true, true},
  };
  auto rmsVec = [](const std::vector<float>& a, const std::vector<float>& b, double* outE = nullptr, double* outY = nullptr) {
    double e = 0, y = 0;
    for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - b[i]; e += d * d; y += (double)b[i] * b[i]; }
    if (outE) *outE += e;
    if (outY) *outY += y;
    return std::sqrt(e / (y + 1e-30));
  };
  for (const auto& cs : cases) {
    const int sd = cs.sd, n = cs.n, C = 128, Cs = 384, F = 447, nb = cs.nb;
    const size_t nn = (size_t)n * n;
    g::af3::ConfidenceHead h;
    h.C = C; h.Cs = Cs; h.F = F;
    h.bins = sd == SD_CHAI1 ? 16 : sd == SD_BOLTZ2 ? 64 : 39;
    h.dense = sd == SD_CHAI1 ? 37 : 24;
    h.NB = 64; h.PB = 50;
    h.reembed = sd == SD_BOLTZ2;
    h.globalNorm = sd == SD_RF3;
    h.binMode = sd == SD_CHAI1 ? g::af3::BIN_CHAI : sd == SD_RF3 ? g::af3::BIN_CA : g::af3::BIN_AF3;
    h.unmasked = sd == SD_CHAI1;
    h.preSym = sd == SD_PROTENIX2 || sd == SD_BOLTZ2;
    h.d = g::af3::Dialect{sd == SD_BOLTZ2 || sd == SD_PROTENIX2, sd == SD_RF3};
    const bool parallel = sd == SD_CHAI1;
    auto has = [&](const std::string& k) {
      if (k.find("Offset") != std::string::npos) return true;
      if (k == "confidence.distanceFeatProject") return sd == SD_PROTENIX2;
      if (k == "confidence.inputSingleNormScale") return sd == SD_PROTENIX2;
      if (k == "confidence.leftTargetFeatProjectAbsent") return sd == SD_RF3;
      if (k.find("outputProjectionTransposed") != std::string::npos) return sd == SD_CHAI1;
      if (k == "confidence.logitsLnScale" || k == "confidence.paeLogitsLnScale" || k == "confidence.plddtLnScale") return true;
      if (k == "confidence.interHalfDistanceLogits") return sd == SD_BOLTZ2;
      if (k == "confidence.experimentallyResolvedLogits" || k == "confidence.resolvedLnScale") return sd == SD_AF3;
      return false;
    };
    g::Params ps;
    unsigned pseed = 200 + sd * 53 + n;
    g::af3::forEachParam(h, nb, 4, 32, 16, 24, 4, 4, sd == SD_RF3, true, parallel, has, [&](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len); ps.add(p);
      auto v = gauss(len, ++pseed, nm.find("Scale") != std::string::npos ? 0.1 : 0.05);
      std::vector<float> vf(len);
      for (size_t i = 0; i < len; ++i) vf[i] = (float)(nm.find("Scale") != std::string::npos ? 1.0 + v[i] : v[i]);
      GK(cudaMemcpy(p.w, vf.data(), len * 4, cudaMemcpyHostToDevice));
    });
    std::vector<int> ri(n), ti(n), asym(n), ent(n), sym(n);
    for (int i = 0; i < n; ++i) { ri[i] = i % 31; ti[i] = i; asym[i] = i / (n / 3 + 1); ent[i] = asym[i] % 2; sym[i] = asym[i] / 2; }
    std::vector<double> bondsH(nn, 0), ordersH(nn, 0), smH(n, 1), pmH(nn, 1);
    smH[n - 1] = 0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
      if (i == n - 1 || j == n - 1) pmH[(size_t)i * n + j] = 0;
      if (std::abs(i - j) == 1) { bondsH[(size_t)i * n + j] = 1.0; ordersH[(size_t)i * n + j] = (i % 5) + 1; }
    }
    int *dRi = devInt(ri), *dTi = devInt(ti), *dAs = devInt(asym), *dEn = devInt(ent), *dSy = devInt(sym);
    g::real *dBonds = devReal(bondsH), *dOrders = devReal(ordersH), *sm = devReal(smH), *pm = devReal(pmH);
    g::af3::ConfidenceBatch cb{dRi, dTi, dAs, dEn, dSy, sd == SD_BOLTZ2 ? dBonds : nullptr, sd == SD_BOLTZ2 ? dOrders : nullptr};
    g::real *z = devReal(gauss(nn * C, 11 + n, 1.0)), *sg = devReal(gauss((size_t)n * Cs, 21 + n, sd == SD_PROTENIX2 ? 300.0 : 1.0)),
            *tf = devReal(gauss((size_t)n * F, 31 + n, 1.0)), *beta = devReal(gauss((size_t)n * 3, 41 + n, 15.0));
    auto ctPdeH = gauss(nn * h.NB, 51 + n, 1), ctPaeH = gauss(nn * h.NB, 61 + n, 1),
         ctPlH = gauss((size_t)n * h.dense * h.PB, 71 + n, 1);
    std::vector<double> ctRsH = h.hasResolved ? gauss((size_t)n * h.dense * 2, 81 + n, 1) : std::vector<double>{};
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) if (smH[i] == 0 || smH[j] == 0) {
      for (int b = 0; b < h.NB; ++b) {
        ctPdeH[((size_t)i * n + j) * h.NB + b] = 0;
        ctPaeH[((size_t)i * n + j) * h.NB + b] = 0;
      }
    }
    for (int i = 0; i < n; ++i) if (smH[i] == 0) {
      for (int c = 0; c < h.dense * h.PB; ++c) ctPlH[(size_t)i * h.dense * h.PB + c] = 0;
      if (h.hasResolved) for (int c = 0; c < h.dense * 2; ++c) ctRsH[(size_t)i * h.dense * 2 + c] = 0;
    }
    g::real *ctPde = devReal(ctPdeH), *ctPae = devReal(ctPaeH), *ctPl = devReal(ctPlH),
            *ctRs = h.hasResolved ? devReal(ctRsH) : nullptr;
    g::real *dz, *ds, *dtf;
    GK(cudaMalloc(&dz, nn * C * 4)); GK(cudaMalloc(&ds, (size_t)n * Cs * 4)); GK(cudaMalloc(&dtf, (size_t)n * F * 4));

    struct Snap { std::vector<float> pde, pae, pl, rs, dz, ds, dtf; std::vector<std::vector<float>> pg; };
    auto runOnce = [&](bool bf16, bool det) {
      g::setBf16(bf16); g::setDeterministic(det);
      ps.zeroGrad(); g::ARENA.reset();
      GK(cudaMemset(dz, 0, nn * C * 4)); GK(cudaMemset(ds, 0, (size_t)n * Cs * 4)); GK(cudaMemset(dtf, 0, (size_t)n * F * 4));
      g::af3::ConfidenceLogits o{};
      auto s = g::af3::confidenceForward(h, z, sg, tf, beta, sm, pm, pm, n, o, cb);
      g::af3::confidenceBackward(h, s, z, sg, tf, sm, pm, pm, g::af3::ConfidenceLogits{ctPde, ctPae, ctPl, ctRs}, dz, ds, dtf, cb);
      GK(cudaStreamSynchronize(g::STREAM)); GK(cudaGetLastError());
      Snap sn;
      sn.pde = g::host(o.pde, nn * h.NB); sn.pae = g::host(o.pae, nn * h.NB); sn.pl = g::host(o.plddt, (size_t)n * h.dense * h.PB);
      if (h.hasResolved) sn.rs = g::host(o.resolved, (size_t)n * h.dense * 2);
      sn.dz = g::host(dz, nn * C); sn.ds = g::host(ds, (size_t)n * Cs); sn.dtf = g::host(dtf, (size_t)n * F);
      for (auto* p : ps.all) sn.pg.push_back(g::host(p->g, p->n));
      return sn;
    };

    Snap fp = runOnce(false, false), bf = runOnce(true, false);
    double eAll = 0, yAll = 0;
    for (size_t i = 0; i < ps.all.size(); ++i) rmsVec(bf.pg[i], fp.pg[i], &eAll, &yAll);
    const double rPde = rmsVec(bf.pde, fp.pde), rPae = rmsVec(bf.pae, fp.pae), rPl = rmsVec(bf.pl, fp.pl);
    const double rDz = rmsVec(bf.dz, fp.dz), rDs = rmsVec(bf.ds, fp.ds), rDtf = rmsVec(bf.dtf, fp.dtf);
    const double rPg = std::sqrt(eAll / (yAll + 1e-30));
    printf("self-test bf16 vs fp32 [%s n=%d F=%d]: pde=%.2e pae=%.2e plddt=%.2e dz=%.2e ds=%.2e dtf=%.2e params=%.2e\n",
           dialectName(sd), n, F, rPde, rPae, rPl, rDz, rDs, rDtf, rPg);
    if (!(rPde < 2e-2 && rPae < 2e-2 && rPl < 2e-2 && rDz < 3.5e-2 && rDs < 3.5e-2 && rDtf < 3.5e-2 && rPg < 2.5e-2)) {
      printf("  <-- BF16 ABOVE BAR\n"); ++failed;
    }

    if (cs.checkDet) {
      for (bool bf16 : {false, true}) {
        Snap a = runOnce(bf16, true), b = runOnce(bf16, true);
        size_t diff = 0;
        auto cmpB = [&](const std::vector<float>& u, const std::vector<float>& v) {
          for (size_t i = 0; i < u.size(); ++i) diff += memcmp(&u[i], &v[i], 4) != 0;
        };
        cmpB(a.pde, b.pde); cmpB(a.pae, b.pae); cmpB(a.pl, b.pl); cmpB(a.rs, b.rs);
        cmpB(a.dz, b.dz); cmpB(a.ds, b.ds); cmpB(a.dtf, b.dtf);
        for (size_t i = 0; i < a.pg.size(); ++i) cmpB(a.pg[i], b.pg[i]);
        printf("  DETERMINISTIC [%s n=%d %s]: %zu differing values\n", dialectName(sd), n, bf16 ? "bf16" : "fp32", diff);
        if (diff) { printf("  <-- NOT BITWISE DETERMINISTIC\n"); ++failed; }
      }
    }

    if (cs.checkFrz) {
      for (bool bf16 : {false, true}) {
        g::setBf16(bf16); g::setDeterministic(true);
        std::vector<float*> savedG;
        for (auto* p : ps.all) savedG.push_back(p->g);
        Snap ref = runOnce(bf16, true);
        double worst = 0;
        for (int mode = 1; mode <= 3; ++mode) {
          ps.zeroGrad(); g::ARENA.reset();
          auto isFrz = [&](size_t i) { return mode == 3 ? true : (int)(i % 2) == (mode - 1); };
          for (size_t i = 0; i < ps.all.size(); ++i) if (isFrz(i)) ps.all[i]->g = nullptr;
          g::af3::ConfidenceLogits o{};
          auto s = g::af3::confidenceForward(h, z, sg, tf, beta, sm, pm, pm, n, o, cb);
          // mode 3 also verifies detached trunk/tf cotangents (nullptr, nullptr, nullptr)
          if (mode == 3) {
            GK(cudaMemset(dz, 0, nn * C * 4)); GK(cudaMemset(ds, 0, (size_t)n * Cs * 4)); GK(cudaMemset(dtf, 0, (size_t)n * F * 4));
            g::af3::confidenceBackward(h, s, z, sg, tf, sm, pm, pm, g::af3::ConfidenceLogits{ctPde, ctPae, ctPl, ctRs},
                                       nullptr, nullptr, nullptr, cb);
          } else {
            GK(cudaMemset(dz, 0, nn * C * 4)); GK(cudaMemset(ds, 0, (size_t)n * Cs * 4)); GK(cudaMemset(dtf, 0, (size_t)n * F * 4));
            g::af3::confidenceBackward(h, s, z, sg, tf, sm, pm, pm, g::af3::ConfidenceLogits{ctPde, ctPae, ctPl, ctRs}, dz, ds, dtf, cb);
          }
          GK(cudaStreamSynchronize(g::STREAM)); GK(cudaGetLastError());
          for (size_t i = 0; i < ps.all.size(); ++i) {
            ps.all[i]->g = savedG[i];
            auto v = g::host(savedG[i], ps.all[i]->n);
            if (isFrz(i)) {
              for (float x : v) if (x != 0.f) { fprintf(stderr, "wrote frozen %s\n", ps.all[i]->name.c_str()); ++failed; break; }
            } else {
              double e = rmsVec(v, ref.pg[i]);
              worst = std::max(worst, e);
              if (!(e <= 1e-6)) { fprintf(stderr, "retained grad %s moved %.2e\n", ps.all[i]->name.c_str(), e); ++failed; }
            }
          }
        }
        printf("  FROZEN [%s n=%d %s]: worst retained grad diff %.2e\n", dialectName(sd), n, bf16 ? "bf16" : "fp32", worst);
      }
    }

    g::setBf16(false); g::setDeterministic(false);
    for (auto* p : ps.all) { GK(cudaFree(p->w)); GK(cudaFree(p->g)); }
    for (void* ptr : {(void*)dRi, (void*)dTi, (void*)dAs, (void*)dEn, (void*)dSy, (void*)dBonds, (void*)dOrders,
                      (void*)sm, (void*)pm, (void*)z, (void*)sg, (void*)tf, (void*)beta, (void*)ctPde, (void*)ctPae,
                      (void*)ctPl, (void*)ctRs, (void*)dz, (void*)ds, (void*)dtf})
      if (ptr) GK(cudaFree(ptr));
  }
#endif
  printf("%s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}

int main(int argc, char** argv) {
  int failed = 0;
  std::string bundle = "model-af3-full-f32", family = "af3", input = "grad/data/af3-in-af3";
  bool selfTest = false, deterministic = false;
  if (const char* envDet = getenv("GRAD_DETERMINISTIC")) if (atoi(envDet)) deterministic = true;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--bundle=", 9)) bundle = argv[i] + 9;
    else if (!strncmp(argv[i], "--family=", 9)) family = argv[i] + 9;
    else if (!strncmp(argv[i], "--input=", 8)) input = argv[i] + 8;
    else if (!strcmp(argv[i], "--self-test")) selfTest = true;
    else if (!strcmp(argv[i], "--deterministic")) deterministic = true;
  }
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  g::STREAM = STREAM;
  g::init();
  if (deterministic) g::setDeterministic(true);
  if (selfTest) return runSelfTest();

  M.loadBundle(bundle, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
    lf::weights::Shapes S; S.shape = shapes; return lf::weights::af3WeightLines(family, S); });
  M.load(input);
  grad::requireLinearPositions(M, "test_af3conf");
  if (M.flag("trunk.dialect.structuralTokens")) { fprintf(stderr, "%s: OpenDDE's own head is not af3conf.cuh's\n", family.c_str()); return 1; }
  const bool chai = M.flag("trunk.dialect.chaiConfidence");
  const int n = (int)M.meta("batch.tokens"), dense = chai ? 37 : (int)M.meta("batch.dense");   // (chai-1: its ATOM37 slots)
  const size_t nn = (size_t)n * n;
  const std::string P = "confidence";
  g::af3::ConfidenceHead h;
  h.C = (int)M.meta(P + ".pairChannels"); h.Cs = (int)M.meta(P + ".singleChannels"); h.F = (int)M.meta(P + ".targetFeatWidth");
  h.reembed = M.flag("trunk.dialect.reembedConfidencePair"); h.globalNorm = M.flag("trunk.dialect.confidenceGlobalNorm");
  h.binMode = chai ? g::af3::BIN_CHAI : M.flag("trunk.dialect.confidenceCaDgram") ? g::af3::BIN_CA : g::af3::BIN_AF3;
  h.unmasked = chai;
  h.bins = h.reembed ? 64 : (int)(M.at(P + ".distogramFeatProject").length / h.C); h.dense = dense;
  h.preSym = M.flag("trunk.dialect.preSymmetrisedPde");
  h.d = g::af3::Dialect{M.flag("trunk.dialect.swapTransposedBias"), M.flag("trunk.dialect.triangleMulDivideByLength")};
  int nb = 0; while (M.has(P + ".blocks." + std::to_string(nb) + ".singleChannels")) ++nb;
  const std::string B0 = P + ".blocks.0";
  const bool hasGrid = M.has(B0 + ".pairAttention1.heads"), parallel = M.flag("trunk.dialect.parallelPairformer");
  const int Hp = hasGrid ? (int)M.meta(B0 + ".pairAttention1.heads") : 0, Dp = hasGrid ? (int)M.meta(B0 + ".pairAttention1.dimension") : 0;
  const int Hs = (int)M.meta(B0 + ".singleAttention.heads"), Ds = (int)M.meta(B0 + ".singleAttention.dimension");
  const int pf = (int)(M.at(B0 + ".pairTransition.transition1").length / (2 * (size_t)h.C * h.C));
  const int sf = (int)(M.at(B0 + ".singleTransition.transition1").length / (2 * (size_t)h.Cs * h.Cs));
  const bool gridBiases = M.has(B0 + ".pairAttention1.gatingQueryBias");
  auto has = [&](const std::string& k) { return M.has(k); };
  g::Params ps;
  g::af3::forEachParam(h, nb, Hp, Dp, Hs, Ds, pf, sf, gridBiases, hasGrid, parallel, has, [&](const std::string& nm, g::Param& p, size_t len) {
    g::allocParam(p, nm, len); ps.add(p);
    if (M.at(nm).length != len) { fprintf(stderr, "%s: %zu in the bundle, %zu expected\n", nm.c_str(), M.at(nm).length, len); exit(1); }
    std::vector<float> hh(len); GK(cudaMemcpy(hh.data(), W(nm), len * 4, cudaMemcpyDeviceToHost));
    std::vector<g::real> r(hh.begin(), hh.end());
    GK(cudaMemcpy(p.w, r.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
  });
  setAdaMode(M.flag("trunk.dialect.chaiAtomStack"));
  // (chai-1's target_feat reads ESM2 3B, which the head need not: a random one there)
  const float* tfF = chai ? nullptr : buildTargetFeat();
  if (chai) { auto r = gauss((size_t)n * h.F, 4, 1); std::vector<float> f(r.begin(), r.end()); float* d = dalloc(f.size()); CK(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice)); tfF = d; }
  CK(cudaStreamSynchronize(STREAM));
  // what the re-embedding and the split heads read
  g::af3::ConfidenceBatch cb{Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"),
                             Idev("batch.features.entityId"), Idev("batch.features.symId"),
                             M.has("batch.bondMatrix") ? devReal(Fdev("batch.bondMatrix"), nn) : nullptr,
                             M.has("batch.bondOrderMatrix") ? devReal(Fdev("batch.bondOrderMatrix"), nn) : nullptr};
  auto zH = gauss(nn * h.C, 1, 1), sH = gauss((size_t)n * h.Cs, 2, 1), bH = gauss((size_t)n * 3, 3, 10);
  std::vector<double> smH(n, 1), pmH(nn, 1);
  g::real *z = devReal(zH), *sg = devReal(sH), *beta = devReal(bH), *tf = devReal(tfF, (size_t)n * h.F),
          *sm = devReal(smH), *pm = devReal(pmH);
  printf("%s (%s), %d tokens: %d blocks, pair %d, single %d, target_feat %d, %d distance bins%s%s%s%s%s%s\n", family.c_str(), bundle.c_str(),
         n, nb, h.C, h.Cs, h.F, h.bins, h.preSym ? ", pre-symmetrised PDE" : "", h.singleNorm ? ", clamped single norm" : "",
         h.reembed ? ", re-embedded" : "", h.split ? ", split chain heads" : "", h.globalNorm ? (h.absent ? ", global norms (absent columns)" : ", global norms") : "",
         chai ? ", chai-1's distance embedding and ATOM37 pLDDT" : "");
#ifndef GRAD_F64
  g::ARENA.reset();
  g::af3::ConfidenceLogits o{};
  g::af3::confidenceForward(h, z, sg, tf, beta, sm, pm, pm, n, o, cb);
  ConfidenceOut ref = confidenceHead(devF(zH), devF(sH), tfF, devF(bH), devF(smH), devF(pmH), n);
  CK(cudaStreamSynchronize(STREAM));
  const int NB = 64; const double step = 31.0 / (NB - 2);
  std::vector<double> dc(NB), pc(50);
  for (int b = 0; b < NB - 1; ++b) dc[b] = b * step + step / 2;
  dc[NB - 1] = dc[NB - 2] + step;
  for (int b = 0; b < 50; ++b) pc[b] = 0.5 / 50 + (double)b / 50;
  auto hv = [](const g::real* d, size_t len) { auto v = g::host(d, len); return std::vector<double>(v.begin(), v.end()); };
  auto pae = expect(hv(o.pae, nn * NB), nn, NB, dc, 1), pde = expect(hv(o.pde, nn * NB), nn, NB, dc, 1);
  auto pl = expect(hv(o.plddt, (size_t)n * dense * 50), (size_t)n * dense, 50, pc, 100);
  if (chai) {     // each dense slot's from its ATOM37 slot (the port's atom37Index)
    const int D = (int)M.meta("batch.dense");
    std::vector<int> idx((size_t)n * D); CK(cudaMemcpy(idx.data(), atom37Index(n, D), idx.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<double> g((size_t)n * D);
    for (int t = 0; t < n; ++t) for (int k = 0; k < D; ++k) g[(size_t)t * D + k] = pl[(size_t)t * 37 + idx[(size_t)t * D + k]];
    pl.swap(g);
  }
  if (M.flag("trunk.dialect.perAtomHeadsByRank")) {       // each atom's by its rank among the token's real atoms (the port's)
    const int* chars = M.i("batch.refAtomNameChars");
    std::vector<double> ranked(pl.size());
    for (int t = 0; t < n; ++t) {
      int rank = -1;
      for (int s = 0; s < dense; ++s) {
        size_t flat = (size_t)t * dense + s;
        if (chars[flat * 4] || chars[flat * 4 + 1] || chars[flat * 4 + 2] || chars[flat * 4 + 3]) ++rank;
        ranked[flat] = pl[(size_t)t * dense + std::min(std::max(rank, 0), dense - 1)];
      }
    }
    pl.swap(ranked);
  }
  // pLDDT's bar is the port's own conditioning: its single track reads the pair through the single attention's bias,
  // and on random inputs a 3e-7 move of the pair moves intellifold2's pLDDT logits ~6e-4 (openbind0's ~1e-2) - the
  // port against itself, both inputs moved by float32 rounding, measured here every run. (3e-7, not 1e-7: a float32
  // attention that sums in another order differs by that much - the tensor-core flash in flash.cuh is 3-5e-7 from
  // the bmm path, and against float64 it is the closer of the two, 4.1e-7 to 8.1e-7 (test-flash) - and a 1e-7 probe
  // failed intellifold2 on that alone, the head turning 1e-7 into 2e-4.)
  double sens = 0;
  {
    std::vector<float> keep(ref.plddt);
    auto n1 = gauss(zH.size(), 92, 3e-7), n2 = gauss(sH.size(), 91, 3e-7);
    auto z2 = zH, s2 = sH;
    for (size_t i = 0; i < z2.size(); ++i) z2[i] *= 1 + n1[i];
    for (size_t i = 0; i < s2.size(); ++i) s2[i] *= 1 + n2[i];
    ConfidenceOut r2 = confidenceHead(devF(z2), devF(s2), tfF, devF(bH), devF(smH), devF(pmH), n);
    sens = g::relRms(r2.plddt, keep);
  }
  auto cmp = [&](const char* what, const std::vector<double>& mine, const std::vector<float>& port, double bar) {
    double e = g::relRms(mine, port);
    printf("  %-20s %.3e  (bar %.1e)\n", what, e, bar);
    if (!(e < bar)) { printf("  <-- ABOVE ITS BAR\n"); ++failed; }
  };
  cmp("PAE (expected)", pae, ref.pae, 1e-4);
  cmp("PDE (expected)", pde, ref.pde, 1e-4);
  printf("  (the port's pLDDT against itself, its inputs moved 3e-7: %.3e)\n", sens);
  cmp("pLDDT (expected)", pl, ref.plddt, std::max(1e-4, 4 * sens));
  if (deterministic) {
    g::setDeterministic(true);
    g::real *ctPde = devReal(gauss(nn * 64, 81, 1)), *ctPae = devReal(gauss(nn * 64, 82, 1)),
            *ctPl = devReal(gauss((size_t)n * dense * 50, 83, 1)),
            *ctRs = h.hasResolved ? devReal(gauss((size_t)n * dense * 2, 84, 1)) : nullptr;
    g::real *dz, *ds, *dtf;
    GK(cudaMalloc(&dz, nn * h.C * 4)); GK(cudaMalloc(&ds, (size_t)n * h.Cs * 4)); GK(cudaMalloc(&dtf, (size_t)n * h.F * 4));
    auto runDet = [&] {
      ps.zeroGrad(); g::ARENA.reset();
      GK(cudaMemset(dz, 0, nn * h.C * 4)); GK(cudaMemset(ds, 0, (size_t)n * h.Cs * 4)); GK(cudaMemset(dtf, 0, (size_t)n * h.F * 4));
      g::af3::ConfidenceLogits o2{};
      auto s2 = g::af3::confidenceForward(h, z, sg, tf, beta, sm, pm, pm, n, o2, cb);
      g::af3::confidenceBackward(h, s2, z, sg, tf, sm, pm, pm, g::af3::ConfidenceLogits{ctPde, ctPae, ctPl, ctRs}, dz, ds, dtf, cb);
      GK(cudaStreamSynchronize(g::STREAM));
      std::vector<g::real> all;
      auto append = [&](const g::real* d, size_t k) { auto v = g::host(d, k); all.insert(all.end(), v.begin(), v.end()); };
      append(dz, nn * h.C); append(ds, (size_t)n * h.Cs); append(dtf, (size_t)n * h.F);
      for (auto* p : ps.all) if (p->g) append(p->g, p->n);
      return all;
    };
    auto r1 = runDet(), r2 = runDet();
    size_t diff = 0;
    for (size_t i = 0; i < r1.size(); ++i) diff += memcmp(&r1[i], &r2[i], 4) != 0;
    printf("  DETERMINISTIC: %zu of %zu gradient values differ\n", diff, r1.size());
    if (diff) { printf("  <-- NOT BITWISE\n"); ++failed; }
  }
#else
  auto ctD = gauss(nn * 64, 81, 1), ctA = gauss(nn * 64, 82, 1), ctL = gauss((size_t)n * dense * 50, 83, 1);
  g::real *ctPde = devReal(ctD), *ctPae = devReal(ctA), *ctPl = devReal(ctL);
  g::real* ctRs = h.hasResolved ? devReal(gauss((size_t)n * dense * 2, 84, 1)) : nullptr;   // (the resolved head, where it is)
  g::real *oPde, *oPae, *oPl, *oRs = nullptr, *dz, *ds, *dtf;
  if (h.hasResolved) GK(cudaMalloc(&oRs, (size_t)n * dense * 2 * sizeof(g::real)));
  GK(cudaMalloc(&oPde, nn * 64 * sizeof(g::real))); GK(cudaMalloc(&oPae, nn * 64 * sizeof(g::real)));
  GK(cudaMalloc(&oPl, (size_t)n * dense * 50 * sizeof(g::real)));
  GK(cudaMalloc(&dz, nn * h.C * sizeof(g::real))); GK(cudaMalloc(&ds, (size_t)n * h.Cs * sizeof(g::real)));
  GK(cudaMalloc(&dtf, (size_t)n * h.F * sizeof(g::real)));
  GK(cudaMemset(dz, 0, nn * h.C * sizeof(g::real))); GK(cudaMemset(ds, 0, (size_t)n * h.Cs * sizeof(g::real)));
  GK(cudaMemset(dtf, 0, (size_t)n * h.F * sizeof(g::real)));
  auto fwd = [&] {
    g::ARENA.reset();
    g::af3::ConfidenceLogits o{};
    g::af3::confidenceForward(h, z, sg, tf, beta, sm, pm, pm, n, o, cb);
    GK(cudaMemcpyAsync(oPde, o.pde, nn * 64 * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemcpyAsync(oPae, o.pae, nn * 64 * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemcpyAsync(oPl, o.plddt, (size_t)n * dense * 50 * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM));
    if (oRs) GK(cudaMemcpyAsync(oRs, o.resolved, (size_t)n * dense * 2 * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM));
  };
  ps.zeroGrad();
  g::ARENA.reset();
  g::af3::ConfidenceLogits o{};
  auto s = g::af3::confidenceForward(h, z, sg, tf, beta, sm, pm, pm, n, o, cb);
  g::af3::confidenceBackward(h, s, z, sg, tf, sm, pm, pm, g::af3::ConfidenceLogits{ctPde, ctPae, ctPl, ctRs}, dz, ds, dtf, cb);
  g::GradCheck gc;
  gc.add("in/trunkPair", z, dz, nn * h.C);
  gc.add("in/trunkSingle", sg, ds, (size_t)n * h.Cs);
  gc.add("in/targetFeat", tf, dtf, (size_t)n * h.F);
  for (auto* p : ps.all) gc.add(*p);
  gc.output(oPde, ctPde, nn * 64); gc.output(oPae, ctPae, nn * 64); gc.output(oPl, ctPl, (size_t)n * dense * 50);
  if (oRs) gc.output(oRs, ctRs, (size_t)n * dense * 2);
  failed += gc.run(fwd);
#endif
  printf("%s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}
