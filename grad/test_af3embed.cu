// The AF3 lineage's input embedder and distogram head for training (grad/af3embed.cuh), two ways:
//   1. float32: target_feat against af3's buildTargetFeat(); z_init (before the template term), the single and
//      the MSA against its embed<float>() on pass 0, on the same MSA rows; the distogram against its distogramHalf +
//      symmetrise - on a family's bundle and a real featurised input;
//   2. -DGRAD_F64: the backward against central differences, the same input and bundle, random recycled pair and
//      single (so their LayerNorms are not at the zero input pass 0 has).
//
//   nvcc -O1 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/test-af3embed grad/test_af3embed.cu -lcublas -lcublasLt -ldl -lcurand
//   grad/test-af3embed [--bundle=model-af3-full-f32] [--family=af3] [--input=grad/data/af3-in-af3]
//   nvcc -O2 -std=c++17 -arch=sm_80 -DGRAD_F64 --default-stream per-thread -o grad/test-af3embed-f64 grad/test_af3embed.cu -lcublas -lcublasLt -ldl -lcurand
#include "../af3/src/trunk.cuh"
#include "../af3/src/diffusion.cuh"
#include "../cpp/featurise/af3_weights.h"
#include "af3embed.cuh"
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
static std::vector<float> hostF(const float* d, size_t n) {
  std::vector<float> h(n); GK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); return h;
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
static g::af3::Gather gatherG(const ::Gather& q) { return g::af3::Gather{q.idx, devReal(q.mask, q.count), q.count}; }
static int* devInt(const std::vector<int>& h) {
  int* d; GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(int)));
  GK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}
static unsigned char* devU8(const std::vector<unsigned char>& h) {
  unsigned char* d; GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1)));
  GK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
  return d;
}

#ifndef GRAD_F64
template <class RunFn>
static int checkFrozen(const char* label, g::Params& ps, RunFn run) {
  int bad = 0;
  const bool prevDet = g::DETERMINISTIC;
  g::setDeterministic(true);
  std::vector<g::real*> dst;
  for (g::Param* p : ps.all) dst.push_back(p->g);
  std::vector<std::vector<g::real>> ref(ps.all.size());
  double worst = 0;
  for (int mode = 0; mode < 3; ++mode) {
    g::ARENA.reset(); ps.zeroGrad();
    auto frozen = [mode](size_t i) { return mode == 1 + (int)(i % 2); };
    for (size_t i = 0; i < ps.all.size(); ++i) if (frozen(i)) ps.all[i]->g = nullptr;
    run();
    GK(cudaStreamSynchronize(g::STREAM)); GK(cudaGetLastError());
    for (size_t i = 0; i < ps.all.size(); ++i) {
      g::Param& p = *ps.all[i];
      p.g = dst[i];
      auto v = g::host(p.g, p.n);
      if (!mode) ref[i] = std::move(v);
      else if (frozen(i)) {
        for (float x : v) if (x != 0.f) { fprintf(stderr, "  [%s] wrote frozen %s\n", label, p.name.c_str()); ++bad; break; }
      } else {
        const double e = g::relRms(v, ref[i]);
        if (!(e <= 1e-6)) { fprintf(stderr, "  [%s] retained %s changed %.2e\n", label, p.name.c_str(), e); ++bad; }
        worst = std::max(worst, e);
      }
    }
  }
  printf("  %-36s worst retained %.2e%s\n", label, worst, bad ? "  <-- FAIL" : "");
  g::setDeterministic(prevDet);
  return bad;
}
#endif

// Synthetic coverage of every TrunkEmbedder + DistogramHead switch without needing an external bundle:
// AF3, Boltz-2 (bond types, per-cell pairedRow, dnMsa), OpenDDE (fromSingle), Chai-1 pass 0 & recycle + MLP distogram.
static int runSynthetic() {
  int failed = 0;
#ifndef GRAD_F64
  g::ARENA.growable();
#endif
  struct Case {
    const char* name;
    bool fromSingle, hasBond, hasBondType, pairedQuery, usePairedRow, useDn, chai, firstPass, mlp;
  };
  const Case cases[] = {
    {"af3", false, true, false, true, false, false, false, true, false},
    {"boltz2", false, true, true, false, true, true, false, true, false},
    {"opendde-fromSingle", true, true, true, false, false, false, false, true, false},
    {"chai-pass0-mlp", false, true, true, false, false, false, true, true, true},
    {"chai-recycle-mlp", false, false, false, false, false, false, true, false, true},
  };
#ifdef GRAD_F64
  const int n = 6, S = 4, C = 16, Cs = 24, Cm = 16, F = 20, bins = 12, Hd = 16;
#else
  const int n = 24, S = 16, C = 64, Cs = 96, Cm = 64, F = 80, bins = 32, Hd = 64;
#endif
  const size_t nn = (size_t)n * n, rows = (size_t)S * n;
  std::vector<int> riH(n), tiH(n), asymH(n), entH(n), symH(n), isDnaH(n), msaRowsH(rows);
  std::vector<unsigned char> pairedH(rows);
  for (int i = 0; i < n; ++i) {
    riH[i] = i / 2; tiH[i] = i; asymH[i] = i / (n / 3 + 1);
    entH[i] = i < (2 * n) / 3 ? 0 : 1; symH[i] = (i / (n / 3 + 1)) % 2; isDnaH[i] = (i % 3 == 0) ? 1 : 0;
  }
  for (size_t r = 0; r < rows; ++r) { msaRowsH[r] = (r % 5 == 0) ? 30 : (int)((r * 7 + 3) % 32); pairedH[r] = (r % 3 == 0) ? 1 : 0; }
  std::vector<double> bondsH(nn, 0), ordersH(nn, 0), declH(nn, 0);
  const int ordVals[7] = {0, 1, 2, 3, 12, 16, 99};
  for (size_t ij = 0; ij < nn; ++ij) {
    bondsH[ij] = (ij % 5 == 0) ? 1.0 : 0.0;
    ordersH[ij] = (double)ordVals[ij % 7];
    declH[ij] = (ij % 7 == 0) ? 1.0 : 0.0;
  }
  int *ri = devInt(riH), *ti = devInt(tiH), *asym = devInt(asymH), *ent = devInt(entH), *sym = devInt(symH),
      *isDna = devInt(isDnaH), *msaRows = devInt(msaRowsH);
  unsigned char* pairedRow = devU8(pairedH);
  g::real *bonds = devReal(bondsH), *orders = devReal(ordersH), *decl = devReal(declH),
          *del = devReal(gauss(rows, 11, 1.5)), *chaiMsa = devReal(gauss(rows * 41, 12, 0.5));
  std::vector<float> dnH(Cm); for (int c = 0; c < Cm; ++c) dnH[c] = 0.05f * (c + 1);
  float* dnDev; GK(cudaMalloc(&dnDev, Cm * sizeof(float))); GK(cudaMemcpy(dnDev, dnH.data(), Cm * sizeof(float), cudaMemcpyHostToDevice));

  for (int ci = 0; ci < 5; ++ci) {
    const Case& tc = cases[ci];
    g::af3::TrunkEmbedder te;
    te.C = C; te.Cs = Cs; te.Cm = Cm; te.F = F;
    te.fromSingle = tc.fromSingle; te.pairedQuery = tc.pairedQuery;
    te.msaWidth = (tc.pairedQuery || tc.usePairedRow) ? 35 : 34;
    te.chai = tc.chai;
    if (tc.useDn) te.dnMsa = dnDev;
    auto has = [&](const std::string& k) {
      if (k == "trunk.embedder.bondEmbedding") return tc.hasBond;
      if (k == "trunk.embedder.tokenBondsTypeEmbed") return tc.hasBondType;
      if (k == "trunk.embedder.chaiChainEntity" || k == "trunk.embedder.chaiBondTrunk") return tc.chai;
      if (k == "trunk.distogram.hidden") return tc.mlp;
      if (k == "trunk.distogram.halfLogitsBias") return true;
      return k.size() >= 6 && k.substr(k.size() - 6) == "Offset";
    };
    g::Params ps;
    unsigned pseed = 100 + ci * 37;
    auto load = [&](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len); ps.add(p);
      auto v = gauss(len, ++pseed, 0.2);
      std::vector<g::real> r(v.begin(), v.end());
      GK(cudaMemcpy(p.w, r.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
    };
    g::af3::forEachParam(te, has, load);
    g::af3::DistogramHead dh; dh.C = C; dh.bins = bins; dh.Hd = Hd; dh.scale = tc.mlp ? (g::real)0.5 : (g::real)1;
    g::af3::forEachParam(dh, has, load);

    g::af3::EmbedBatch eb{ri, ti, asym, ent, sym, tc.hasBond ? bonds : nullptr, tc.hasBondType ? orders : nullptr,
                          msaRows, del, n, S};
    eb.declaredBonds = tc.chai ? decl : nullptr;
    eb.chaiMsa = tc.chai ? chaiMsa : nullptr;
    eb.firstPass = tc.firstPass;
    eb.pairedRow = tc.usePairedRow ? pairedRow : nullptr;
    eb.isDna = tc.useDn ? isDna : nullptr;

    g::real *tf = devReal(gauss((size_t)n * F, 201 + ci, 1.0)),
            *pp = devReal(gauss(nn * C, 211 + ci, 1.0)),
            *pss = devReal(gauss((size_t)n * Cs, 221 + ci, 1.0));
    g::real *ctP = devReal(gauss(nn * C, 231 + ci, 1.0)),
            *ctS = devReal(gauss((size_t)n * Cs, 241 + ci, 1.0)),
            *ctM = devReal(gauss(rows * Cm, 251 + ci, 1.0)),
            *ctD = devReal(gauss(nn * bins, 261 + ci, 1.0));
    g::real *pair, *single, *msa, *logits, *dtf, *dpp, *dps;
    GK(cudaMalloc(&pair, nn * C * sizeof(g::real)));
    GK(cudaMalloc(&single, (size_t)n * Cs * sizeof(g::real)));
    GK(cudaMalloc(&msa, rows * Cm * sizeof(g::real)));
    GK(cudaMalloc(&logits, nn * bins * sizeof(g::real)));
    GK(cudaMalloc(&dtf, (size_t)n * F * sizeof(g::real)));
    GK(cudaMalloc(&dpp, nn * C * sizeof(g::real)));
    GK(cudaMalloc(&dps, (size_t)n * Cs * sizeof(g::real)));

    auto step = [&] {
      GK(cudaMemsetAsync(dtf, 0, (size_t)n * F * sizeof(g::real), g::STREAM));
      GK(cudaMemsetAsync(dpp, 0, nn * C * sizeof(g::real), g::STREAM));
      GK(cudaMemsetAsync(dps, 0, (size_t)n * Cs * sizeof(g::real), g::STREAM));
      auto es = g::af3::trunkEmbedForward(te, eb, tf, pp, pss, pair, single, msa);
      g::af3::distogramForward(dh, pair, n, logits);
      g::real* dp = g::cloneR(ctP, nn * C);
      g::af3::distogramBackward(dh, pair, n, ctD, dp);
      g::af3::trunkEmbedBackward(te, eb, es, tf, dp, ctS, ctM, dtf, dpp, dps);
    };

#ifdef GRAD_F64
    printf("synthetic f64 [%s]\n", tc.name);
    ps.zeroGrad(); g::ARENA.reset();
    step();
    auto fwd = [&] {
      g::ARENA.reset();
      g::af3::trunkEmbedForward(te, eb, tf, pp, pss, pair, single, msa);
      g::af3::distogramForward(dh, pair, n, logits);
    };
    g::GradCheck gc;
    gc.rel = 1e-8;
    gc.add("in/tf", tf, dtf, (size_t)n * F);
    if (!(tc.chai && tc.firstPass)) {
      gc.add("in/prevPair", pp, dpp, nn * C);
      gc.add("in/prevSingle", pss, dps, (size_t)n * Cs);
    }
    for (auto* p : ps.all) gc.add(*p);
    gc.output(pair, ctP, nn * C);
    gc.output(single, ctS, (size_t)n * Cs);
    gc.output(msa, ctM, rows * Cm);
    gc.output(logits, ctD, nn * bins);
    failed += gc.run(fwd);
#else
    printf("synthetic bf16/fp32 [%s]\n", tc.name);
    struct Snap {
      std::vector<float> pair, single, msa, logits, dtf, dpp, dps;
      std::vector<std::vector<float>> pg;
    };
    auto capture = [&](bool bf16) {
      g::setBf16(bf16);
      ps.zeroGrad(); g::ARENA.reset();
      step();
      Snap s;
      s.pair = g::host(pair, nn * C); s.single = g::host(single, (size_t)n * Cs);
      s.msa = g::host(msa, rows * Cm); s.logits = g::host(logits, nn * bins);
      s.dtf = g::host(dtf, (size_t)n * F); s.dpp = g::host(dpp, nn * C); s.dps = g::host(dps, (size_t)n * Cs);
      for (auto* p : ps.all) s.pg.push_back(g::host(p->g, p->n));
      g::setBf16(false);
      return s;
    };
    const Snap ref = capture(false), cand = capture(true);
    auto chk = [&](const char* what, const std::vector<float>& a, const std::vector<float>& b, double bar) {
      if (b.empty()) return;
      double nb = 0; for (float x : b) nb += (double)x * x;
      if (nb == 0) return;
      const double e = g::relRms(a, b);
      if (!(e < bar)) { fprintf(stderr, "  [%s] %s relRms %.3e >= %.1e\n", tc.name, what, e, bar); ++failed; }
    };
    chk("pair", cand.pair, ref.pair, 1e-2);
    chk("single", cand.single, ref.single, 1e-2);
    chk("msa", cand.msa, ref.msa, 1e-2);
    chk("logits", cand.logits, ref.logits, 1e-2);
    chk("dtf", cand.dtf, ref.dtf, 1e-2);
    chk("dprevPair", cand.dpp, ref.dpp, 1e-2);
    chk("dprevSingle", cand.dps, ref.dps, 1e-2);
    double worstP = 0;
    for (size_t i = 0; i < ps.all.size(); ++i) {
      double nb = 0; for (float x : ref.pg[i]) nb += (double)x * x;
      if (nb == 0) continue;
      const double e = g::relRms(cand.pg[i], ref.pg[i]);
      worstP = std::max(worstP, e);
      if (!(e < 1.5e-2)) { fprintf(stderr, "  [%s] param %s relRms %.3e\n", tc.name, ps.all[i]->name.c_str(), e); ++failed; }
    }
    printf("  bf16 vs fp32: pair %.2e, single %.2e, msa %.2e, logits %.2e, dtf %.2e, worst param %.2e\n",
           g::relRms(cand.pair, ref.pair), g::relRms(cand.single, ref.single), g::relRms(cand.msa, ref.msa),
           g::relRms(cand.logits, ref.logits), g::relRms(cand.dtf, ref.dtf), worstP);

    for (bool bf16 : {false, true}) {
      g::setBf16(bf16);
      failed += checkFrozen(bf16 ? "frozen (bf16)" : "frozen (fp32)", ps, step);
      // DETERMINISTIC bitwise repeatability
      g::setDeterministic(true);
      const Snap d0 = capture(bf16);
      g::setDeterministic(true);
      const Snap d1 = capture(bf16);
      g::setDeterministic(false);
      auto bitEq = [&](const std::vector<float>& u, const std::vector<float>& v, const char* nm) {
        if (u.size() != v.size() || memcmp(u.data(), v.data(), u.size() * sizeof(float)) != 0) {
          fprintf(stderr, "  [%s] non-deterministic %s (bf16=%d)\n", tc.name, nm, (int)bf16); ++failed;
        }
      };
      bitEq(d0.pair, d1.pair, "pair"); bitEq(d0.msa, d1.msa, "msa");
      bitEq(d0.dtf, d1.dtf, "dtf"); bitEq(d0.dpp, d1.dpp, "dpp");
      for (size_t i = 0; i < ps.all.size(); ++i) bitEq(d0.pg[i], d1.pg[i], ps.all[i]->name.c_str());

      // Null optional cotangents / input grads safety
      g::setBf16(bf16);
      g::ARENA.reset(); ps.zeroGrad();
      auto es = g::af3::trunkEmbedForward(te, eb, tf, pp, pss, pair, single, msa);
      g::af3::distogramBackward(dh, pair, n, ctD, nullptr);
      g::af3::trunkEmbedBackward(te, eb, es, tf, ctP, nullptr, nullptr, nullptr, nullptr, nullptr);
      g::af3::trunkEmbedBackward(te, eb, es, tf, nullptr, ctS, ctM, nullptr, nullptr, nullptr);
      GK(cudaStreamSynchronize(g::STREAM)); GK(cudaGetLastError());
    }
    g::setBf16(false);

    // CUDA Graph capture & replay check on the full AF3/Boltz/Chai path
    if (ci == 1) {
      for (bool bf16 : {false, true}) {
        g::setBf16(bf16); g::setDeterministic(true);
        g::ARENA.reset(); ps.zeroGrad();
        step();   // warm cuBLASLt plans and arena mapping before capture
        GK(cudaStreamSynchronize(g::STREAM));
        const auto eagerDtf = g::host(dtf, (size_t)n * F);
        const auto eagerMsaW = g::host(te.msaW.g, te.msaW.n);
        const auto eagerRelW = g::host(te.relpos.w.g, te.relpos.w.n);

        g::ARENA.reset(); ps.zeroGrad();
        GK(cudaStreamSynchronize(g::STREAM));
        cudaGraph_t gr; cudaGraphExec_t ex;
        GK(cudaStreamBeginCapture(g::STREAM, cudaStreamCaptureModeGlobal));
        step();
        GK(cudaStreamEndCapture(g::STREAM, &gr));
        GK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        ps.zeroGrad();
        GK(cudaGraphLaunch(ex, g::STREAM));
        GK(cudaStreamSynchronize(g::STREAM));
        const auto graphDtf = g::host(dtf, (size_t)n * F);
        const auto graphMsaW = g::host(te.msaW.g, te.msaW.n);
        const auto graphRelW = g::host(te.relpos.w.g, te.relpos.w.n);
        if (memcmp(eagerDtf.data(), graphDtf.data(), eagerDtf.size() * 4) ||
            memcmp(eagerMsaW.data(), graphMsaW.data(), eagerMsaW.size() * 4) ||
            memcmp(eagerRelW.data(), graphRelW.data(), eagerRelW.size() * 4)) {
          fprintf(stderr, "  CUDA graph replay mismatch (bf16=%d)\n", (int)bf16); ++failed;
        }
        GK(cudaGraphExecDestroy(ex)); GK(cudaGraphDestroy(gr));
      }
      g::setBf16(false); g::setDeterministic(false);
    }
#endif
  }
  return failed;
}

int main(int argc, char** argv) {
  int failed = 0;
  bool synthetic = false, testBf16 = false;
  std::string bundle = "model-af3-full-f32", family = "af3", input = "grad/data/af3-in-af3", esmBundle = "af3am-esm2";
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--synthetic")) synthetic = true;
    else if (!strcmp(argv[i], "--bf16")) testBf16 = true;
    else if (!strncmp(argv[i], "--esm-bundle=", 13)) esmBundle = argv[i] + 13;     // (chai-1's ESM2 3B)
    else if (!strncmp(argv[i], "--bundle=", 9)) bundle = argv[i] + 9;
    else if (!strncmp(argv[i], "--family=", 9)) family = argv[i] + 9;
    else if (!strncmp(argv[i], "--input=", 8)) input = argv[i] + 8;
  }
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  g::STREAM = STREAM;
  g::init();
  if (synthetic) {
    failed += runSynthetic();
    printf("%s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
  }
  M.loadBundle(bundle, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
    lf::weights::Shapes S; S.shape = shapes; return lf::weights::af3WeightLines(family, S); });
  M.load(input);
  grad::requireLinearPositions(M, "test_af3embed");
  const bool chai = M.flag("trunk.dialect.chaiTokenEmbedding");
  if (chai) {     // its target_feat reads ESM2 3B's embeddings (af3.cu's --esm-bundle)
    const int seg = (int)M.segs.size();
    M.loadBundle(esmBundle, "e", nullptr, "esm2/blocks/");
    M.upload(seg);
  }
  setAdaMode(M.flag("trunk.dialect.chaiAtomStack"));
  AtomShape sh = atomShape();
  const int n = sh.tokens; const size_t nn = (size_t)n * n, atoms = (size_t)n * sh.dense;
  auto has = [&](const std::string& k) { return M.has(k); };
  // target_feat
  const std::string E = "targetFeat.encoder";
  g::af3::TargetFeat tfm;
  g::af3::DiffEncoder& e = tfm.enc;
  e.C = (int)M.meta(E + ".channels"); e.Cp = (int)M.meta(E + ".pairChannels"); e.H = (int)M.meta(E + ".heads");
  e.D = (int)M.meta(E + ".dimension"); e.perToken = (int)M.meta(E + ".perTokenChannels");
  // (the bundle may carry trunk-conditioning weights this encoder never reads - no trunk input: they load and stay at zero
  // gradient)
  e.Cst = has(E + ".embedTrunkSingleCond") ? (int)(M.at(E + ".embedTrunkSingleCond").length / e.C) : 0;
  e.Cz = has(E + ".embedTrunkPairCond") ? (int)(M.at(E + ".embedTrunkPairCond").length / e.Cp) : 0;
  e.chai = M.flag("trunk.dialect.chaiAtomStack");
  e.rawCharge = M.flag("trunk.dialect.rawRefCharge"); e.preTrunkQuery = M.flag("trunk.dialect.preTrunkQuery");
  e.keysUidFromQueries = M.flag("trunk.dialect.keysUidFromQueriesLayout"); e.maskPaddedKeys = M.flag("trunk.dialect.maskPaddedKeys");
  int nbE = 0; while (M.has(E + ".blocks." + std::to_string(nbE) + ".qProjection")) ++nbE;
  const bool perBlock = M.flag(E + ".pairNormPerBlock"), up = M.has(E + ".blocks.0.ffwAToB"),
             kq = M.has(E + ".blocks.0.queryLayerNormScale"), noTr2 = !M.has(E + ".blocks.0.Transition2");
  g::Params ps;
  auto load = [&](const std::string& nm, g::Param& p, size_t len) {
    g::allocParam(p, nm, len); ps.add(p);
    if (M.at(nm).length != len) { fprintf(stderr, "%s: %zu in the bundle, %zu expected\n", nm.c_str(), M.at(nm).length, len); exit(1); }
    std::vector<float> h(len); GK(cudaMemcpy(h.data(), W(nm), len * 4, cudaMemcpyDeviceToHost));
    std::vector<g::real> r(h.begin(), h.end());
    GK(cudaMemcpy(p.w, r.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
  };
  g::af3::forEachParam(e, E, "targetFeat.reference", nbE, perBlock, up, kq, noTr2, has, load);
  tfm.chai = chai;
  if (chai) {
    const std::string S = E + ".chaiToken.";
    const int Ct = (int)M.at(S + "tokenFeatureBias").length, P = e.perToken;
    g::af3::forEachParam(tfm.ct, P, Ct, (int)(M.at(S + "esmWeights").length / Ct), (int)(M.at(S + "singleProjInTrunk").length / (P + Ct)),
                         (int)(M.at(S + "singleProjInStructure").length / (P + Ct)), has(S + "dx"), load);
    tfm.flags.isDna = M.has("batch.isDna") ? Idev("batch.isDna") : nullptr;
  }
  tfm.dnCols = M.flag("trunk.dialect.targetDnClass");
  if (tfm.dnCols) tfm.flags.isDna = M.has("batch.isDna") ? Idev("batch.isDna") : nullptr;
  tfm.atomOnly = M.flag("trunk.dialect.targetFeatAtomOnly");       // (boltz2: the encoder's columns plus six token terms)
  if (tfm.atomOnly) {
    const std::string S = E + ".targetFeatSum.";
    g::af3::forEachParam(tfm.sum, e.perToken, (int)(M.at(S + "method").length / e.perToken), has(S + "dnResType"), load);
    auto flag = [&](const char* k) { return M.has(k) ? Idev(k) : nullptr; };
    tfm.flags = g::af3::TokenFlags{flag("batch.isDna"), flag("batch.isRna"), flag("batch.isLigand"), flag("batch.isModified")};
  }
  for (auto& b : e.stack.blocks) {
    const std::string B0 = E + ".blocks.0";
    b.keyMasked = M.flag(B0 + ".keyMaskedAtomAttention"); b.chained = M.flag(B0 + ".chainedAtomLayerNorm");
    b.noResidual = M.flag(B0 + ".diffusionNoResidual"); b.maskActPerBlock = M.flag(B0 + ".maskAtomActPerBlock");
  }
  // the trunk embedder and the distogram
  const std::string TE = "trunk.embedder.";
  g::af3::TrunkEmbedder te;
  te.C = (int)M.meta(TE + "pairChannels"); te.Cs = (int)M.meta(TE + "singleChannels"); te.Cm = (int)M.meta(TE + "msaChannels");
  te.F = (int)M.meta(TE + "targetFeatWidth"); te.fromSingle = M.flag("trunk.dialect.pairInitFromSingle");
  te.msaWidth = (int)(M.at(TE + "msaActivations").length / te.Cm);
  te.pairedQuery = M.flag("trunk.dialect.msaPairedQueryRow");
  te.chai = M.flag("trunk.dialect.recycleFromInit");
  g::af3::forEachParam(te, has, load);
  if (has(TE + "boltz2DnMsa")) te.dnMsa = W(TE + "boltz2DnMsa");
  g::af3::DistogramHead dh; dh.C = te.C; dh.bins = (int)M.meta("trunk.distogram.bins");
  dh.scale = M.flag("trunk.dialect.mlpDistogram") ? 0.5f : 1.f;
  if (M.has("trunk.distogram.hidden")) dh.Hd = (int)M.at("trunk.distogram.hiddenBias").length;
  g::af3::forEachParam(dh, has, load);
  // the batch
  g::af3::AtomBatch b;
  b.tokens = n; b.dense = sh.dense; b.subsets = sh.subsets; b.Q = sh.queries; b.K = sh.keys;
  b.t2q = gatherG(gatherOf("batch.tokenAtomsToQueries")); b.q2k = gatherG(gatherOf("batch.queriesToKeys"));
  b.q2t = gatherG(gatherOf("batch.queriesToTokenAtoms")); b.tq = gatherG(gatherOf("batch.tokensToQueries"));
  b.tk = gatherG(gatherOf("batch.tokensToKeys"));
  b.refPos = devReal(Fdev("batch.refPos"), atoms * 3); b.refMask = devReal(Fdev("batch.refMask"), atoms);
  b.refCharge = devReal(Fdev("batch.refCharge"), atoms); b.atomMask = devReal(Fdev("batch.predDenseAtomMask"), atoms);
  {
    std::vector<int> u(M.len("batch.refSpaceUid")); GK(cudaMemcpy(u.data(), Idev("batch.refSpaceUid"), u.size() * 4, cudaMemcpyDeviceToHost));
    b.uid = devReal(std::vector<double>(u.begin(), u.end()));
  }
  b.refElement = Idev("batch.refElement"); b.nameChars = Idev("batch.refAtomNameChars");
  // the port's trunk (pass 0), whose MSA rows both sides embed
  MSA_DRAW = "prefix";
  const float* refTf = buildTargetFeat();
  Trunk t = makeTrunk(nullptr, 64, false, refTf);
  te.pairedQuery = M.flag("trunk.dialect.msaPairedQueryRow") || (M.flag("trunk.dialect.msaPairedQueryRowAligned") && t.S > 1);
  float* zInit; CK(cudaMalloc(&zInit, nn * te.C * 4));
  embed<float>(t, [&](const char* seam, const float* p, size_t len) {
    if (!strcmp(seam, "z_init_generic")) CK(cudaMemcpyAsync(zInit, p, len * 4, cudaMemcpyDeviceToDevice, STREAM));
  });
  CK(cudaStreamSynchronize(STREAM));
  g::af3::EmbedBatch eb{Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"),
                        Idev("batch.features.entityId"), Idev("batch.features.symId"),
                        M.has("batch.bondMatrix") ? devReal(Fdev("batch.bondMatrix"), nn) : nullptr,
                        M.has("batch.bondOrderMatrix") ? devReal(Fdev("batch.bondOrderMatrix"), nn) : nullptr,
                        t.msaRows, devReal(t.deletion, (size_t)t.S * n), n, t.S};
  eb.isDna = tfm.flags.isDna;
  // chai-1's: its ESM2 rows, its declared bonds, its MSA's 41 columns (the port's chain hits)
  g::real *esm = nullptr, *tfS = nullptr; int esmE = 0, outS = 0;
  if (chai) {
    const float* ef = esmEmbeddings(n, esmE, "");   // (no language-model output file)
    esm = devReal(ef, (size_t)n * esmE);
    outS = tfm.ct.structure.N; GK(cudaMalloc(&tfS, (size_t)n * outS * sizeof(g::real)));
    if (M.has("batch.declaredBondMatrix")) eb.declaredBonds = devReal(Fdev("batch.declaredBondMatrix"), nn);
    int chains = 1; { const int* asym = M.i("batch.features.asymId"); for (int k = 0; k < n; ++k) chains = std::max(chains, asym[k] + 1); }
    const size_t rows = (size_t)t.S * n;
    int* chainHit; CK(cudaMalloc(&chainHit, (size_t)t.S * chains * sizeof(int))); CK(cudaMemset(chainHit, 0, (size_t)t.S * chains * sizeof(int)));
    chaiChainHitK<<<blocks(rows), 256, 0, STREAM>>>(t.msaRows, t.msaMask, Idev("batch.features.asymId"), chainHit, rows, n, chains);
    g::real* F; GK(cudaMalloc(&F, rows * 41 * sizeof(g::real)));
    g::af3::chaiMsaFeatK<<<g::blocks(rows), 256, 0, STREAM>>>(t.msaRows, t.deletion, t.msaMask, Idev("batch.features.asymId"), chainHit,
      chains, M.has("batch.pairedRows") ? (int)M.meta("batch.pairedRows") : 0, M.has("batch.isLigand") ? Idev("batch.isLigand") : nullptr,
      M.has("batch.msaSource") ? Idev("batch.msaSource") : nullptr, F, rows, n);
    eb.chaiMsa = F;
  }
  const int* aatype = Idev("batch.aatype");
  g::real *profile = devReal(Fdev("batch.profile"), (size_t)n * 31), *delMean = devReal(Fdev("batch.deletionMean"), n);
  g::real *tf, *pair, *single, *msa, *logits;
  GK(cudaMalloc(&tf, (size_t)n * te.F * sizeof(g::real))); GK(cudaMalloc(&pair, nn * te.C * sizeof(g::real)));
  GK(cudaMalloc(&single, (size_t)n * te.Cs * sizeof(g::real))); GK(cudaMalloc(&msa, (size_t)t.S * n * te.Cm * sizeof(g::real)));
  GK(cudaMalloc(&logits, nn * dh.bins * sizeof(g::real)));
  printf("%s (%s), %d tokens, %d MSA rows: target_feat %d wide (encoder %d blocks), pair %d, single %d, msa %d x %d%s\n",
         family.c_str(), bundle.c_str(), n, t.S, te.F, nbE, te.C, te.Cs, te.Cm, te.msaWidth, te.fromSingle ? ", pair from s_init" : "");
#ifndef GRAD_F64
  {
    g::real *pp = devReal(std::vector<double>(nn * te.C, 0)), *pss = devReal(std::vector<double>((size_t)n * te.Cs, 0));
    g::ARENA.reset();
    if (!chai && te.F != (tfm.atomOnly ? 0 : 63) + e.perToken + (tfm.dnCols ? 2 : 0)) { fprintf(stderr, "target_feat %d wide, 63 + %d expected\n", te.F, e.perToken); return 1; }
    g::af3::targetFeatForward(tfm, b, aatype, profile, delMean, tf, esm, tfS);
    g::af3::trunkEmbedForward(te, eb, tf, pp, pss, pair, single, msa);
    // the distogram on the port's z_init (a pair any head could read)
    float* half_ = scratch<float>("test.half", nn * dh.bins); float* ref = scratch<float>("test.logits", nn * dh.bins);
    distogramHalf(zInit, half_, nn, te.C, dh.bins);
    symmetriseK<<<blocks(nn * dh.bins), 256, 0, STREAM>>>(half_, ref, n, dh.bins);
    if (dh.scale != 1) scaleK<<<blocks(nn * dh.bins), 256, 0, STREAM>>>(ref, dh.scale, nn * dh.bins);
    g::af3::distogramForward(dh, zInit, n, logits);
    CK(cudaStreamSynchronize(STREAM));
    auto cmp = [&](const char* what, const g::real* mine, const float* port, size_t len) {
      double er = g::relRms(g::host(mine, len), hostF(port, len));
      printf("  %-30s %.3e\n", what, er);
      if (!(er < 1e-4)) { printf("  <-- ABOVE 1e-4\n"); ++failed; }
    };
    cmp("target_feat", tf, refTf, (size_t)n * te.F);
    if (chai) cmp("target_feat (the structure's)", tfS, TARGET_FEAT_STRUCTURE, (size_t)n * outS);
    cmp("z_init (before templates)", pair, zInit, nn * te.C);
    cmp("single", single, t.single, (size_t)n * te.Cs);
    cmp("msa", msa, t.msa, (size_t)t.S * n * te.Cm);
    cmp("distogram logits", logits, ref, nn * dh.bins);
    if (testBf16) {
      g::real *ppR = devReal(gauss(nn * te.C, 71, 1)), *psR = devReal(gauss((size_t)n * te.Cs, 72, 1));
      g::real *ctP = devReal(gauss(nn * te.C, 81, 1)), *ctS = devReal(gauss((size_t)n * te.Cs, 82, 1)),
              *ctM = devReal(gauss((size_t)t.S * n * te.Cm, 83, 1)), *ctD = devReal(gauss(nn * dh.bins, 84, 1));
      g::real *dtf, *dpp, *dps;
      GK(cudaMalloc(&dtf, (size_t)n * te.F * sizeof(g::real)));
      GK(cudaMalloc(&dpp, nn * te.C * sizeof(g::real)));
      GK(cudaMalloc(&dps, (size_t)n * te.Cs * sizeof(g::real)));
      struct BSnap {
        std::vector<float> pair, single, msa, logits, dtf, dpp, dps;
      };
      auto runB = [&](bool bf16) {
        g::setBf16(bf16);
        ps.zeroGrad(); g::ARENA.reset();
        GK(cudaMemsetAsync(dtf, 0, (size_t)n * te.F * 4, g::STREAM));
        GK(cudaMemsetAsync(dpp, 0, nn * te.C * 4, g::STREAM));
        GK(cudaMemsetAsync(dps, 0, (size_t)n * te.Cs * 4, g::STREAM));
        auto es = g::af3::trunkEmbedForward(te, eb, tf, ppR, psR, pair, single, msa);
        g::af3::distogramForward(dh, pair, n, logits);
        g::real* dp = g::cloneR(ctP, nn * te.C);
        g::af3::distogramBackward(dh, pair, n, ctD, dp);
        g::af3::trunkEmbedBackward(te, eb, es, tf, dp, ctS, ctM, dtf, dpp, dps);
        g::setBf16(false);
        return BSnap{g::host(pair, nn * te.C), g::host(single, (size_t)n * te.Cs),
                     g::host(msa, (size_t)t.S * n * te.Cm), g::host(logits, nn * dh.bins),
                     g::host(dtf, (size_t)n * te.F), g::host(dpp, nn * te.C), g::host(dps, (size_t)n * te.Cs)};
      };
      const BSnap f32 = runB(false), b16 = runB(true);
      auto chkB = [&](const char* what, const std::vector<float>& u, const std::vector<float>& v) {
        double nb = 0; for (float x : v) nb += (double)x * x;
        if (nb == 0) return;
        const double er = g::relRms(u, v);
        printf("  bf16 %-25s %.3e\n", what, er);
        if (!(er < 1.5e-2)) { printf("  <-- ABOVE 1.5e-2\n"); ++failed; }
      };
      chkB("z_init", b16.pair, f32.pair);
      chkB("single", b16.single, f32.single);
      chkB("msa", b16.msa, f32.msa);
      chkB("distogram", b16.logits, f32.logits);
      chkB("d target_feat", b16.dtf, f32.dtf);
      chkB("d prevPair", b16.dpp, f32.dpp);
      chkB("d prevSingle", b16.dps, f32.dps);
    }
  }
#else
  {
    g::real *pp = devReal(gauss(nn * te.C, 71, 1)), *pss = devReal(gauss((size_t)n * te.Cs, 72, 1));
    g::real *ctP = devReal(gauss(nn * te.C, 81, 1)), *ctS = devReal(gauss((size_t)n * te.Cs, 82, 1)),
            *ctM = devReal(gauss((size_t)t.S * n * te.Cm, 83, 1)), *ctD = devReal(gauss(nn * dh.bins, 84, 1));
    g::real *dpp, *dps;
    GK(cudaMalloc(&dpp, nn * te.C * sizeof(g::real))); GK(cudaMalloc(&dps, (size_t)n * te.Cs * sizeof(g::real)));
    GK(cudaMemset(dpp, 0, nn * te.C * sizeof(g::real))); GK(cudaMemset(dps, 0, (size_t)n * te.Cs * sizeof(g::real)));
    auto fwd = [&] {
      g::ARENA.reset();
      g::af3::targetFeatForward(tfm, b, aatype, profile, delMean, tf, esm, tfS);
      g::af3::trunkEmbedForward(te, eb, tf, pp, pss, pair, single, msa);
      g::af3::distogramForward(dh, pair, n, logits);
    };
    ps.zeroGrad();
    g::ARENA.reset();
    auto ts = g::af3::targetFeatForward(tfm, b, aatype, profile, delMean, tf, esm, tfS);
    auto es = g::af3::trunkEmbedForward(te, eb, tf, pp, pss, pair, single, msa);
    g::af3::distogramForward(dh, pair, n, logits);
    g::real* dpair = g::cloneR(ctP, nn * te.C);
    g::af3::distogramBackward(dh, pair, n, ctD, dpair);
    g::real* dtf = g::ARENA.zeros((size_t)n * te.F);
    g::af3::trunkEmbedBackward(te, eb, es, tf, dpair, ctS, ctM, dtf, dpp, dps);
    g::real *ctT = chai ? devReal(gauss((size_t)n * outS, 85, 1)) : nullptr, *desm = nullptr;
    if (chai) { GK(cudaMalloc(&desm, (size_t)n * esmE * sizeof(g::real))); GK(cudaMemset(desm, 0, (size_t)n * esmE * sizeof(g::real))); }
    g::af3::targetFeatBackward(tfm, b, ts, dtf, ctT, desm);
    g::GradCheck gc;
    gc.rel = 1e-8;      // (the target_feat encoder's pair MLP: ReLU inputs near their kink at 1e-7, as the denoiser's)
    gc.add("in/prevPair", pp, dpp, nn * te.C);
    gc.add("in/prevSingle", pss, dps, (size_t)n * te.Cs);
    for (auto* p : ps.all) gc.add(*p);
    gc.output(pair, ctP, nn * te.C); gc.output(single, ctS, (size_t)n * te.Cs);
    gc.output(msa, ctM, (size_t)t.S * n * te.Cm); gc.output(logits, ctD, nn * dh.bins);
    if (chai) { gc.add("in/esm", esm, desm, (size_t)n * esmE); gc.output(tfS, ctT, (size_t)n * outS); }
    failed += gc.run(fwd);
    // some weights frozen (no gradient buffer): the backward skips them and the others' gradients stay the same
    std::vector<std::vector<g::real>> full;
    for (auto* p : ps.all) full.push_back(g::host(p->g, p->n));
    for (int odd = 0; odd < 2; ++odd) {
      std::vector<g::real*> kept;
      for (size_t i = 0; i < ps.all.size(); ++i) { kept.push_back(ps.all[i]->g); if ((int)(i & 1) == odd) ps.all[i]->g = nullptr; }
      ps.zeroGrad();
      g::ARENA.reset();
      auto fts = g::af3::targetFeatForward(tfm, b, aatype, profile, delMean, tf, esm, tfS);
      auto fes = g::af3::trunkEmbedForward(te, eb, tf, pp, pss, pair, single, msa);
      g::real* fpair = g::cloneR(ctP, nn * te.C);
      g::af3::distogramForward(dh, pair, n, logits);
      g::af3::distogramBackward(dh, pair, n, ctD, fpair);
      g::real* ftf = g::ARENA.zeros((size_t)n * te.F);
      g::af3::trunkEmbedBackward(te, eb, fes, tf, fpair, ctS, ctM, ftf, dpp, dps);
      g::af3::targetFeatBackward(tfm, b, fts, ftf, ctT, desm);
      CK(cudaDeviceSynchronize());
      double worst = 0;
      for (size_t i = 0; i < ps.all.size(); ++i) {
        if (!ps.all[i]->g) { ps.all[i]->g = kept[i]; continue; }
        const double er = g::relRms(g::host(ps.all[i]->g, ps.all[i]->n), full[i]);
        if (!(er < 1e-10)) printf("    %s: %.1e\n", ps.all[i]->name.c_str(), er);
        if (er > worst) worst = er;
      }
      printf("  every second weight frozen (%s): the others' gradients differ by at most %.1e\n", odd ? "odd" : "even", worst);
      if (!(worst < 1e-10)) { printf("  <-- ABOVE 1e-10\n"); ++failed; }
    }
  }
#endif
  printf("%s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}
