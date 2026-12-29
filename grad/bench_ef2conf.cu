// Self-contained -DGRAD_F64 gradcheck, FP32/BF16 parity & memory audit, DETERMINISTIC & frozen-weight gate,
// and paired ABBA benchmark for grad/ef2conf.cuh. Compiles cleanly against both base and cand headers.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "ef2conf.cuh"
#include "gradcheck.cuh"

namespace g = grad;

static std::vector<double> makeGauss(size_t n, uint64_t seed, double sd) {
  std::vector<double> v(n);
  uint64_t x = seed * 2654435761ull + 1;
  for (auto& e : v) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const double u1 = ((x >> 11) + 0.5) / 9007199254740992.0;
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const double u2 = ((x >> 11) + 0.5) / 9007199254740992.0;
    e = sd * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  return v;
}

static g::real* devReal(const std::vector<double>& h) {
  std::vector<g::real> r(h.begin(), h.end());
  g::real* d = nullptr;
  GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(g::real)));
  if (!r.empty()) GK(cudaMemcpy(d, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}

static int* devInt(const std::vector<int>& h) {
  int* d = nullptr;
  GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(int)));
  if (!h.empty()) GK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}

struct ConfFixture {
  g::ef2::ZInit zi;
  g::ef2::Ef2Confidence h;
  g::ef2::Tokens tok{};
  g::ef2::ConfInputs in{};
  g::Params ps;
  g::real *sIn = nullptr, *zTrunk = nullptr, *x = nullptr, *mask = nullptr, *bonds = nullptr;
  g::real *ctPlddt = nullptr, *ctPae = nullptr;
  g::real *dsIn = nullptr, *dzTrunk = nullptr;
  int *ri = nullptr, *asym = nullptr, *sym = nullptr, *ent = nullptr, *ti = nullptr;
  int *rep = nullptr, *a2t = nullptr, *slot = nullptr;
  int T = 0, A = 0;

  void build(int T_, int A_, int Si, int C, int Cs, int nb, int pf, int slots, int bins, int pb, int nEdges,
             bool hasPaeLn, uint64_t seed = 42) {
    T = T_; A = A_;
    uint64_t s = seed;
    auto initFn = [&](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len);
      ps.add(p);
      const bool isScale = nm.find("scale") != std::string::npos || nm.find("Scale") != std::string::npos;
      const bool isOffset = nm.find("offset") != std::string::npos || nm.find("Offset") != std::string::npos;
      std::vector<double> hv;
      if (isScale) {
        hv = makeGauss(len, ++s, 0.05);
        for (double& v : hv) v += 1.0;
      } else if (isOffset) {
        hv = makeGauss(len, ++s, 0.02);
      } else {
        const double sd = 0.5 / std::sqrt((double)std::max<size_t>(16, std::min<size_t>(len, (size_t)C)));
        hv = makeGauss(len, ++s, sd);
      }
      std::vector<g::real> hr(hv.begin(), hv.end());
      GK(cudaMemcpy(p.w, hr.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
    };

    g::ef2::forEachParam(zi, Si, C, initFn);
    h.Si = Si; h.C = C; h.Cs = Cs; h.slots = slots; h.bins = bins; h.pb = pb;
    h.edges.resize(nEdges);
    for (int e = 0; e < nEdges; ++e) h.edges[e] = (g::real)(2.5 + 1.25 * e);
    std::vector<double> edD(nEdges);
    for (int e = 0; e < nEdges; ++e) edD[e] = (double)h.edges[e];
    h.dEdges = devReal(edD);
    h.zi = &zi;
    g::ef2::forEachParam(h, nb, pf, [&](const std::string& k) {
      if (k == "confidence/paeNorm/scale") return hasPaeLn;
      return true;
    }, initFn);

    std::vector<int> hRi(T), hAsym(T), hSym(T), hEnt(T), hTi(T), hRep(T);
    for (int t = 0; t < T; ++t) {
      hAsym[t] = t < (2 * T) / 3 ? 0 : 1;
      hRi[t] = hAsym[t] == 0 ? t / 2 : (t - (2 * T) / 3);
      hSym[t] = hAsym[t];
      hEnt[t] = (t % 5 == 0) ? 1 : 0;
      hTi[t] = t;
    }
    std::vector<int> hA2t(A), hSlot(A);
    for (int a = 0; a < A; ++a) {
      // leave token T/2 empty when T >= 6 to cover 0-atom tokens, and vary atoms per token
      int tokId = (int)((uint64_t)a * (uint64_t)std::max(1, T - 1) / (uint64_t)std::max(1, A));
      if (T >= 6 && tokId >= T / 2) tokId = std::min(T - 1, tokId + 1);
      hA2t[a] = tokId;
    }
    for (int a = 0, k = 0; a < A; ++a) {
      if (a > 0 && hA2t[a] != hA2t[a - 1]) k = 0;
      hSlot[a] = std::min(k++, slots - 1);
    }
    for (int t = 0; t < T; ++t) hRep[t] = std::min(std::max(0, A - 1), (t * std::max(1, A)) / std::max(1, T));

    const size_t P = (size_t)T * T;
    std::vector<double> hBonds(P, 0.0);
    for (int t = 0; t + 1 < T; ++t) {
      if (hAsym[t] == hAsym[t + 1]) hBonds[(size_t)t * T + (t + 1)] = hBonds[(size_t)(t + 1) * T + t] = 1.0;
    }
    if (T >= 4) hBonds[1 * T + (T - 1)] = hBonds[(size_t)(T - 1) * T + 1] = 1.0;

    ri = devInt(hRi); asym = devInt(hAsym); sym = devInt(hSym); ent = devInt(hEnt); ti = devInt(hTi);
    bonds = devReal(hBonds);
    tok = g::ef2::Tokens{ri, asym, sym, ent, ti, bonds, T};

    // Place coordinates ~3..25 A apart so distance buckets span the boundary ladder without sitting on a step discontinuity
    auto xH = makeGauss((size_t)std::max(1, A) * 3, ++s, 6.0);
    x = devReal(xH);
    rep = devInt(hRep); a2t = devInt(hA2t); slot = devInt(hSlot);
    in = g::ef2::ConfInputs{&tok, x, rep, a2t, slot, A};

    sIn = devReal(makeGauss((size_t)T * Si, ++s, 1.0));
    zTrunk = devReal(makeGauss(P * C, ++s, 1.0));
    std::vector<double> hMask(P, 1.0);
    if (T >= 8) {
      for (int i = 0; i < T; ++i)
        for (int j = 0; j < T; ++j)
          if (i == T - 1 || j == T - 1) hMask[(size_t)i * T + j] = 0.0;
    }
    mask = devReal(hMask);
    ctPlddt = devReal(makeGauss((size_t)std::max(1, A) * bins, ++s, 0.5));
    ctPae = devReal(makeGauss(P * pb, ++s, 0.5));
    GK(cudaMalloc(&dsIn, std::max<size_t>(1, (size_t)T * Si) * sizeof(g::real)));
    GK(cudaMalloc(&dzTrunk, std::max<size_t>(1, P * C) * sizeof(g::real)));
  }
};

int main(int argc, char** argv) {
  std::string dumpPath, verifyPath;
  bool doGradcheck = false, doTest = false, doBench = false, benchBf16 = false;
  int benchT = 256, iters = 12, warmup = 3;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--dump=", 7)) dumpPath = argv[i] + 7;
    else if (!strncmp(argv[i], "--verify=", 9)) verifyPath = argv[i] + 9;
    else if (!strcmp(argv[i], "--gradcheck")) doGradcheck = true;
    else if (!strcmp(argv[i], "--test")) doTest = true;
    else if (!strcmp(argv[i], "--bench")) doBench = true;
    else if (!strcmp(argv[i], "--bf16")) benchBf16 = true;
    else if (!strcmp(argv[i], "--fp32")) benchBf16 = false;
    else if (!strncmp(argv[i], "--T=", 4)) benchT = std::atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--iters=", 8)) iters = std::atoi(argv[i] + 8);
    else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 1; }
  }
  g::init();

#ifdef GRAD_F64
  if (doGradcheck) {
    int fails = 0;
    // Shape A: 32*N register LayerNorms, 2 pairformer blocks, PAE LayerNorm on, byteBucket
    // Shape B: non-multiple-of-32 C = 24 general fallback, 1 block, PAE LayerNorm off
    struct Case { int T, A, Si, C, Cs, nb, pf, slots, bins, pb, edges; bool paeLn; const char* tag; };
    // Shape C: an odd single width (the last pair of channels fills half a warp)
    const Case cases[3] = {
      {8, 25, 32, 32, 64, 2, 2, 5, 11, 13, 7, true,  "C=32_nb2_paeLn"},
      {7, 19, 21, 24, 36, 1, 2, 4,  9,  8, 5, false, "C=24_nb1_noPaeLn"},
      {6, 17, 20, 32, 65, 1, 2, 4,  9,  8, 5, true,  "Cs=65"}
    };
    for (const auto& cs : cases) {
      printf("ef2conf -DGRAD_F64 gradcheck [%s]:\n", cs.tag);
      ConfFixture fx;
      fx.build(cs.T, cs.A, cs.Si, cs.C, cs.Cs, cs.nb, cs.pf, cs.slots, cs.bins, cs.pb, cs.edges, cs.paeLn);
      const size_t P = (size_t)cs.T * cs.T;
      g::real *oP = nullptr, *oA = nullptr;
      GK(cudaMalloc(&oP, (size_t)cs.A * cs.bins * sizeof(g::real)));
      GK(cudaMalloc(&oA, P * cs.pb * sizeof(g::real)));
      auto fwd = [&] {
        g::ARENA.reset();
        g::ef2::ConfLogits o{};
        g::ef2::confForward(fx.h, fx.in, fx.sIn, fx.zTrunk, fx.mask, o);
        GK(cudaMemcpyAsync(oP, o.plddt, (size_t)cs.A * cs.bins * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM));
        GK(cudaMemcpyAsync(oA, o.pae, P * cs.pb * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM));
      };
      fx.ps.zeroGrad();
      GK(cudaMemset(fx.dsIn, 0, (size_t)cs.T * cs.Si * sizeof(g::real)));
      GK(cudaMemset(fx.dzTrunk, 0, P * cs.C * sizeof(g::real)));
      g::ARENA.reset();
      g::ef2::ConfLogits o{};
      auto sv = g::ef2::confForward(fx.h, fx.in, fx.sIn, fx.zTrunk, fx.mask, o);
      GK(cudaMemcpyAsync(oP, o.plddt, (size_t)cs.A * cs.bins * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM));
      GK(cudaMemcpyAsync(oA, o.pae, P * cs.pb * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM));
      g::ef2::confBackward(fx.h, fx.in, sv, fx.sIn, fx.mask, g::ef2::ConfLogits{fx.ctPlddt, fx.ctPae}, fx.dsIn, fx.dzTrunk);

      g::GradCheck gc;
      gc.add("in/sInputs", fx.sIn, fx.dsIn, (size_t)cs.T * cs.Si);
      gc.add("in/zTrunk", fx.zTrunk, fx.dzTrunk, P * cs.C);
      for (auto* p : fx.ps.all) gc.add(*p);
      gc.output(oP, fx.ctPlddt, (size_t)cs.A * cs.bins);
      gc.output(oA, fx.ctPae, P * cs.pb);
      fails += gc.run(fwd);
      GK(cudaFree(oP)); GK(cudaFree(oA));
    }
    printf("ef2conf -DGRAD_F64 gradcheck: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
  }
#else
  if (!dumpPath.empty() || !verifyPath.empty()) {
    // Synthyra ESMFold2 exact channel widths (Si=451, C=256, Cs=384, nb=4, pf=4, slots=23, bins=50, pb=64, edges=38)
    ConfFixture fx;
    fx.build(64, 512, 451, 256, 384, 4, 4, 23, 50, 64, 38, true, 77);
    const size_t P = (size_t)fx.T * fx.T;
    const size_t nPl = (size_t)fx.A * fx.h.bins, nPa = P * fx.h.pb;
    const size_t nSi = (size_t)fx.T * fx.h.Si, nZt = P * fx.h.C;

    auto runOnce = [&](bool bf16, size_t& savedBytes, size_t& peakBytes,
                       std::vector<float>& outPl, std::vector<float>& outPa,
                       std::vector<float>& outDs, std::vector<float>& outDz,
                       std::vector<std::vector<float>>& outGrads) {
      g::setBf16(bf16);
      g::ARENA.release();
      fx.ps.zeroGrad();
      GK(cudaMemsetAsync(fx.dsIn, 0, nSi * sizeof(float), g::STREAM));
      GK(cudaMemsetAsync(fx.dzTrunk, 0, nZt * sizeof(float), g::STREAM));
      g::ARENA.reset();
      g::ef2::ConfLogits o{};
      auto sv = g::ef2::confForward(fx.h, fx.in, fx.sIn, fx.zTrunk, fx.mask, o);
      savedBytes = g::ARENA.used;
      outPl = g::host(o.plddt, nPl);
      outPa = g::host(o.pae, nPa);
      g::ef2::confBackward(fx.h, fx.in, sv, fx.sIn, fx.mask, g::ef2::ConfLogits{fx.ctPlddt, fx.ctPae}, fx.dsIn, fx.dzTrunk);
      GK(cudaStreamSynchronize(g::STREAM));
      peakBytes = g::ARENA.high;
      outDs = g::host(fx.dsIn, nSi);
      outDz = g::host(fx.dzTrunk, nZt);
      outGrads.clear();
      for (auto* p : fx.ps.all) outGrads.push_back(g::host(p->g, p->n));
      g::setBf16(false);
    };

    if (!dumpPath.empty()) {
      size_t savedB = 0, peakB = 0;
      std::vector<float> pl, pa, ds, dz;
      std::vector<std::vector<float>> grads;
      runOnce(false, savedB, peakB, pl, pa, ds, dz, grads);
      std::ofstream f(dumpPath, std::ios::binary);
      f.write(reinterpret_cast<const char*>(&savedB), sizeof(savedB));
      f.write(reinterpret_cast<const char*>(&peakB), sizeof(peakB));
      auto putVec = [&](const std::vector<float>& v) {
        f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(float)));
      };
      putVec(pl); putVec(pa); putVec(ds); putVec(dz);
      for (const auto& gv : grads) putVec(gv);
      printf("dumped base FP32 ef2conf reference (saved %.2f MB, peak %.2f MB) to %s\n",
             savedB / 1e6, peakB / 1e6, dumpPath.c_str());
    }

    if (!verifyPath.empty()) {
      std::ifstream f(verifyPath, std::ios::binary);
      if (!f) { fprintf(stderr, "cannot open %s\n", verifyPath.c_str()); return 1; }
      size_t refSaved = 0, refPeak = 0;
      f.read(reinterpret_cast<char*>(&refSaved), sizeof(refSaved));
      f.read(reinterpret_cast<char*>(&refPeak), sizeof(refPeak));
      auto getVec = [&](size_t n) {
        std::vector<float> v(n);
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * sizeof(float)));
        return v;
      };
      auto rPl = getVec(nPl), rPa = getVec(nPa), rDs = getVec(nSi), rDz = getVec(nZt);
      std::vector<std::vector<float>> rGrads;
      for (auto* p : fx.ps.all) rGrads.push_back(getVec(p->n));

      int fails = 0;
      for (bool bf16 : {false, true}) {
        size_t svB = 0, pkB = 0;
        std::vector<float> pl, pa, ds, dz;
        std::vector<std::vector<float>> grads;
        runOnce(bf16, svB, pkB, pl, pa, ds, dz, grads);
        const double outBar = bf16 ? 1e-2 : 1e-5;
        const double inBar  = bf16 ? 1.5e-2 : 1e-5;
        const double wBar   = bf16 ? 3e-2 : 1e-5;
        const double ePl = g::relRms(pl, rPl), ePa = g::relRms(pa, rPa);
        const double eDs = g::relRms(ds, rDs), eDz = g::relRms(dz, rDz);
        double worstW = 0; std::string worstName;
        for (size_t i = 0; i < grads.size(); ++i) {
          const double e = g::relRms(grads[i], rGrads[i]);
          if (e > worstW) { worstW = e; worstName = fx.ps.all[i]->name; }
        }
        const bool ok = ePl < outBar && ePa < outBar && eDs < inBar && eDz < inBar && worstW < wBar && svB <= refSaved;
        if (!ok) ++fails;
        printf("ef2conf cand %s vs base FP32: plddt %.2e, pae %.2e, dsIn %.2e, dzTrunk %.2e, worst dW %.2e (%s) | "
               "saved %.2f -> %.2f MB (%+.1f%%), peak %.2f -> %.2f MB (%+.1f%%) [%s]\n",
               bf16 ? "BF16" : "FP32", ePl, ePa, eDs, eDz, worstW, worstName.c_str(),
               refSaved / 1e6, svB / 1e6, 100.0 * ((double)svB - (double)refSaved) / (double)refSaved,
               refPeak / 1e6, pkB / 1e6, 100.0 * ((double)pkB - (double)refPeak) / (double)refPeak,
               ok ? "PASS" : "FAIL");
      }
      if (fails) return 1;
    }
  }

  if (doTest) {
    int fails = 0;
    ConfFixture fx;
    fx.build(32, 256, 128, 128, 192, 2, 2, 12, 50, 64, 38, true, 99);
    const size_t P = (size_t)fx.T * fx.T;
    const size_t nPl = (size_t)fx.A * fx.h.bins, nPa = P * fx.h.pb;
    const size_t nSi = (size_t)fx.T * fx.h.Si, nZt = P * fx.h.C;

    // 1. DETERMINISTIC bitwise repeatability in both FP32 and BF16
    for (bool bf16 : {false, true}) {
      g::setBf16(bf16);
      g::setDeterministic(true);
      auto snap = [&] {
        fx.ps.zeroGrad();
        GK(cudaMemsetAsync(fx.dsIn, 0, nSi * sizeof(float), g::STREAM));
        GK(cudaMemsetAsync(fx.dzTrunk, 0, nZt * sizeof(float), g::STREAM));
        g::ARENA.reset();
        g::ef2::ConfLogits o{};
        auto sv = g::ef2::confForward(fx.h, fx.in, fx.sIn, fx.zTrunk, fx.mask, o);
        auto vPl = g::host(o.plddt, nPl), vPa = g::host(o.pae, nPa);
        g::ef2::confBackward(fx.h, fx.in, sv, fx.sIn, fx.mask, g::ef2::ConfLogits{fx.ctPlddt, fx.ctPae}, fx.dsIn, fx.dzTrunk);
        auto vDs = g::host(fx.dsIn, nSi), vDz = g::host(fx.dzTrunk, nZt);
        std::vector<float> flat;
        for (const auto* vec : {&vPl, &vPa, &vDs, &vDz}) flat.insert(flat.end(), vec->begin(), vec->end());
        for (auto* p : fx.ps.all) {
          auto vg = g::host(p->g, p->n);
          flat.insert(flat.end(), vg.begin(), vg.end());
        }
        return flat;
      };
      const auto ref = snap();
      size_t diffRuns = 0;
      for (int r = 0; r < 2; ++r) {
        const auto cur = snap();
        if (cur.size() != ref.size() || std::memcmp(cur.data(), ref.data(), ref.size() * sizeof(float)) != 0) ++diffRuns;
      }
      if (diffRuns) ++fails;
      printf("  ef2conf DETERMINISTIC %s repeatability (3 runs): %s\n",
             bf16 ? "BF16" : "FP32", diffRuns ? "FAIL" : "PASS (0-bit diff)");
    }

    // 2. checkFrozen selective freezing across all packed & custom projections (both FP32 and BF16)
    std::vector<g::Param*> weights = {
      &fx.h.sToZ.w, &fx.h.sToZT.w, &fx.h.in1.w, &fx.h.in2.w, &fx.h.prodOut.w,
      &fx.h.distEmb, &fx.zi.rel.w, &fx.zi.bond,
      &fx.h.poolAttn.w, &fx.h.poolOut.w, &fx.h.plddtW, &fx.h.pae.w
    };
    for (bool bf16 : {false, true}) {
      g::setBf16(bf16);
      g::setDeterministic(true);
      std::vector<float*> dst;
      for (auto* p : weights) dst.push_back(p->g);
      std::vector<std::vector<float>> ref(weights.size());
      double worst = 0;
      for (int mode = 0; mode < 4; ++mode) {
        g::ARENA.reset();
        fx.ps.zeroGrad();
        auto frozen = [mode](size_t i) { return mode == 3 ? true : (mode == 1 + (int)(i % 2)); };
        for (size_t i = 0; i < weights.size(); ++i) if (frozen(i)) weights[i]->g = nullptr;
        g::ef2::ConfLogits o{};
        auto sv = g::ef2::confForward(fx.h, fx.in, fx.sIn, fx.zTrunk, fx.mask, o);
        // mode == 3 also exercises null dsIn & null dzTrunk with all weights frozen
        g::ef2::confBackward(fx.h, fx.in, sv, fx.sIn, fx.mask, g::ef2::ConfLogits{fx.ctPlddt, fx.ctPae},
                             mode == 3 ? nullptr : fx.dsIn, mode == 3 ? nullptr : fx.dzTrunk);
        GK(cudaStreamSynchronize(g::STREAM));
        for (size_t i = 0; i < weights.size(); ++i) {
          g::Param& p = *weights[i];
          p.g = dst[i];
          auto v = g::host(p.g, p.n);
          if (!mode) {
            ref[i] = std::move(v);
          } else if (frozen(i)) {
            for (float x : v) if (x != 0.f) { fprintf(stderr, "wrote frozen %s\n", p.name.c_str()); ++fails; break; }
          } else {
            const double e = g::relRms(v, ref[i]);
            worst = std::max(worst, e);
            if (!(e <= 1e-6)) { fprintf(stderr, "retained %s changed %.3e\n", p.name.c_str(), e); ++fails; }
          }
        }
      }
      printf("  ef2conf selectively frozen projections (%s): worst retained %.2e (%s)\n",
             bf16 ? "BF16" : "FP32", worst, fails ? "FAIL" : "PASS");
    }
    // 3. single widths off the 384 path: BF16 against FP32 (65: an odd tail; 288: a compact LayerNorm save, the generic backward)
    for (int cs : {65, 288}) {
      ConfFixture w;
      w.build(32, 256, 128, 128, cs, 1, 2, 12, 50, 64, 38, true, 7);
      std::vector<std::vector<float>> ref;
      double worst = 0; std::string name;
      const size_t wP = (size_t)w.T * w.T;
      for (bool bf16 : {false, true}) {
        g::setBf16(bf16);
        g::setDeterministic(true);
        w.ps.zeroGrad();
        GK(cudaMemsetAsync(w.dsIn, 0, (size_t)w.T * w.h.Si * sizeof(float), g::STREAM));
        GK(cudaMemsetAsync(w.dzTrunk, 0, wP * w.h.C * sizeof(float), g::STREAM));
        g::ARENA.reset();
        g::ef2::ConfLogits o{};
        auto sv = g::ef2::confForward(w.h, w.in, w.sIn, w.zTrunk, w.mask, o);
        std::vector<std::vector<float>> cur;
        cur.push_back(g::host(o.plddt, (size_t)w.A * w.h.bins));
        cur.push_back(g::host(o.pae, wP * w.h.pb));
        g::ef2::confBackward(w.h, w.in, sv, w.sIn, w.mask, g::ef2::ConfLogits{w.ctPlddt, w.ctPae}, w.dsIn, w.dzTrunk);
        cur.push_back(g::host(w.dsIn, (size_t)w.T * w.h.Si));
        cur.push_back(g::host(w.dzTrunk, wP * w.h.C));
        for (auto* p : w.ps.all) cur.push_back(g::host(p->g, p->n));
        if (!bf16) { ref = std::move(cur); continue; }
        for (size_t i = 0; i < cur.size(); ++i) {
          const double e = g::relRms(cur[i], ref[i]);
          if (!(e <= worst)) { worst = e; name = i < 4 ? "output" : w.ps.all[i - 4]->name; }
        }
      }
      const bool ok = worst < 3e-2;
      if (!ok) ++fails;
      printf("  ef2conf Cs=%d BF16 against FP32: worst %.2e (%s) %s\n", cs, worst, name.c_str(), ok ? "PASS" : "FAIL");
    }
    g::setDeterministic(false);
    g::setBf16(false);
    if (fails) return 1;
  }

  if (doBench) {
    // Full Synthyra ESMFold2 confidence head configuration
    const int A = benchT * 8;
    ConfFixture fx;
    fx.build(benchT, A, 451, 256, 384, 4, 4, 23, 50, 64, 38, true, 123);
    const size_t P = (size_t)benchT * benchT;
    g::setBf16(benchBf16);
    g::ARENA.release();

    cudaEvent_t e0, e1, e2;
    GK(cudaEventCreate(&e0)); GK(cudaEventCreate(&e1)); GK(cudaEventCreate(&e2));
    size_t savedB = 0, peakB = 0;

    for (int w = 0; w < warmup; ++w) {
      g::ARENA.reset();
      g::ef2::ConfLogits o{};
      auto sv = g::ef2::confForward(fx.h, fx.in, fx.sIn, fx.zTrunk, fx.mask, o);
      savedB = g::ARENA.used;
      g::ef2::confBackward(fx.h, fx.in, sv, fx.sIn, fx.mask, g::ef2::ConfLogits{fx.ctPlddt, fx.ctPae}, fx.dsIn, fx.dzTrunk);
      peakB = std::max(peakB, g::ARENA.high);
    }
    GK(cudaStreamSynchronize(g::STREAM));

    std::vector<float> tFwd(iters), tBwd(iters), tTot(iters);
    for (int it = 0; it < iters; ++it) {
      g::ARENA.reset();
      GK(cudaEventRecord(e0, g::STREAM));
      g::ef2::ConfLogits o{};
      auto sv = g::ef2::confForward(fx.h, fx.in, fx.sIn, fx.zTrunk, fx.mask, o);
      GK(cudaEventRecord(e1, g::STREAM));
      g::ef2::confBackward(fx.h, fx.in, sv, fx.sIn, fx.mask, g::ef2::ConfLogits{fx.ctPlddt, fx.ctPae}, fx.dsIn, fx.dzTrunk);
      GK(cudaEventRecord(e2, g::STREAM));
      GK(cudaEventSynchronize(e2));
      GK(cudaEventElapsedTime(&tFwd[it], e0, e1));
      GK(cudaEventElapsedTime(&tBwd[it], e1, e2));
      GK(cudaEventElapsedTime(&tTot[it], e0, e2));
    }
    auto med = [](std::vector<float>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    printf("BENCH ef2conf T=%d A=%d %-4s | fwd %.3f ms | bwd %.3f ms | total %.3f ms | saved %.2f MB | peak %.2f MB\n",
           benchT, A, benchBf16 ? "BF16" : "FP32", med(tFwd), med(tBwd), med(tTot), savedB / 1e6, peakB / 1e6);
    GK(cudaEventDestroy(e0)); GK(cudaEventDestroy(e1)); GK(cudaEventDestroy(e2));
    g::setBf16(false);
    (void)P;
  }
#endif
  return 0;
}
