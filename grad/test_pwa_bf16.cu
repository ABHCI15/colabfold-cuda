// BF16 mode on AF3's MSA pair-weighted averaging (Pwa) and MsaBlock against float32 on the same weights, masks and
// inputs: AF3, Boltz-2 (updateFirst, biasAfterNorm), RoseTTAFold3 (1/n, OPM/grid/PWA projection biases), Chai-1
// (grouped OPM, parallel pair stages, chaiMask), and BioEmu2-style transposed weights with noKeyMask; plus DETERMINISTIC
// run-to-run and frozen-weights bitwise checks, and an MsaBlock / Pwa benchmark (--bench [--pwa-only]).
//   grad/test-pwa-bf16
//   grad/test-pwa-bf16 --bench [--n=384] [--S=128] [--bf16] [--tf32] [--pwa-only]
#include <algorithm>
#include <cstring>
#include <curand.h>
#include "af3.cuh"
using namespace grad;

static curandGenerator_t gen;
static std::vector<void*> allocs;
static float* dalloc(size_t n) {
  float* p; GK(cudaMalloc(&p, std::max<size_t>(n, 1) * 4)); allocs.push_back(p); return p;
}
static void freeAll() {
  for (void* p : allocs) GK(cudaFree(p));
  allocs.clear();
}
static float* randn(size_t n, float sd) {
  size_t m = (n + 1) & ~(size_t)1;
  float* p = dalloc(m); curandGenerateNormal(gen, p, m, 0.f, sd); return p;
}
static std::vector<float> hostv(const float* d, size_t n) {
  std::vector<float> h(n); GK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); return h;
}
static float* mask(size_t rows, size_t cols, unsigned seed, std::vector<float>* outH = nullptr) {
  std::vector<float> h(rows * cols);
  for (size_t i = 0; i < h.size(); ++i) h[i] = ((i * 2654435761u + seed) % 9) && i / cols != 1 && i % cols != 2 ? 1.f : 0.f;
  if (outH) *outH = h;
  float* p = dalloc(h.size()); GK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p;
}
static float* transposeHost(const std::vector<float>& h, int n) {
  std::vector<float> t((size_t)n * n);
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) t[(size_t)j * n + i] = h[(size_t)i * n + j];
  float* p = dalloc(t.size()); GK(cudaMemcpy(p, t.data(), t.size() * 4, cudaMemcpyHostToDevice)); return p;
}
struct Acc { double e = 0, y = 0; };
static double rms(const std::vector<float>& a, const std::vector<float>& b, Acc* acc = nullptr) {
  double e = 0, y = 0;
  for (size_t i = 0; i < a.size(); ++i) { e += (double)(a[i] - b[i]) * (a[i] - b[i]); y += (double)b[i] * b[i]; }
  if (acc) { acc->e += e; acc->y += y; }
  return sqrt(e / (y + 1e-30));
}
static size_t differing(const std::vector<float>& a, const std::vector<float>& b) {
  size_t k = 0;
  for (size_t i = 0; i < a.size(); ++i) k += memcmp(&a[i], &b[i], 4) != 0;
  return k;
}
static int fails = 0;
static void report(const char* what, double r, double bar) {
  printf("  %-62s %.2e%s\n", what, r, r > bar ? "  <-- ABOVE" : "");
  fails += !(r <= bar);
}
static void checkBitwise(const char* what, size_t diff, size_t total) {
  printf("  %-62s %zu of %zu differ%s\n", what, diff, total, diff ? "  <-- NOT BITWISE" : "");
  fails += diff != 0;
}
struct Run { std::vector<std::vector<float>> out, grads; };
static void compare(const char* name, Run& f, Run& b, const std::vector<Param*>& ps, const char* const* outNames,
                    double outBar, double inBar, double tensorBar) {
  printf("%s\n", name);
  const size_t nOut = f.out.size() / 2;
  for (size_t i = 0; i < f.out.size(); ++i) report(outNames[i], rms(b.out[i], f.out[i]), i < nOut ? outBar : inBar);
  Acc all; size_t count = 0;
  std::vector<Acc> per(ps.size());
  for (size_t i = 0; i < ps.size(); ++i) { rms(b.grads[i], f.grads[i], &per[i]); all.e += per[i].e; all.y += per[i].y; count += ps[i]->n; }
  report("every parameter gradient", sqrt(all.e / all.y), 1e-2);
  double worst = 0; std::string wn;
  for (size_t i = 0; i < ps.size(); ++i) {
    double r = sqrt(per[i].e / std::max(per[i].y, 1e-2 * ps[i]->n * all.y / count));
    if (r > worst) { worst = r; wn = ps[i]->name; }
  }
  char what[180]; snprintf(what, sizeof what, "worst tensor (%s)", wn.c_str());
  report(what, worst, tensorBar);
}

static int runBench(int n, int S, float drop, bool pwaOnly) {
  curandSetPseudoRandomGeneratorSeed(gen, 7);
  const int Cz = 128, Cm = 64, Hp = 4, Dp = 32, Ha = 8, Da = 8, O = 32;
  af3::MsaBlock b; af3::Dialect d; Params ps;
  af3::forEachParam(b, "msa", Cz, Cm, Hp, Dp, Ha, Da, O, 1, false, false, [&](const std::string& nm, Param& p, size_t len) {
    p.name = nm; p.n = len; p.w = randn(len, 0.05f); p.g = dalloc(len); ps.add(p); });
  b.dropRate = drop * 0.6f; b.dropSeed = 11; b.pairHalf.dropRate = drop; b.pairHalf.dropSeed = 12;
  for (auto* p : ps.all)
    if (p->name.find("Scale") != std::string::npos) { std::vector<float> one(p->n, 1.f); GK(cudaMemcpy(p->w, one.data(), p->n * 4, cudaMemcpyHostToDevice)); }
  const size_t rows = (size_t)S * n, nn = (size_t)n * n;
  float *msa = randn(rows * Cm, 1.f), *pair = randn(nn * Cz, 1.f), *ctm = randn(rows * Cm, 1.f), *ctp = randn(nn * Cz, 1.f);
  std::vector<float> ones(std::max(rows, nn), 1.f);
  float *mm = dalloc(rows), *pm = dalloc(nn), *seq = dalloc(n);
  GK(cudaMemcpy(mm, ones.data(), rows * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(pm, ones.data(), nn * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(seq, ones.data(), n * 4, cudaMemcpyHostToDevice));
  float *mo = dalloc(rows * Cm), *po = dalloc(nn * Cz), *dm = dalloc(rows * Cm), *dp = dalloc(nn * Cz);
  cudaEvent_t e0, e1, e2, e3; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
  std::vector<float> fv, rv, bv;
  double saveMib = 0, peakMib = 0;
  for (int r = 0; r < 7; ++r) {
    ps.zeroGrad(); ARENA.reset(); ARENA.high = 0;
    cudaEventRecord(e0, STREAM);
    if (pwaOnly) {
      GK(cudaMemcpyAsync(mo, msa, rows * Cm * 4, cudaMemcpyDeviceToDevice, STREAM));
      af3::pwaForward(b.att, msa, mm, seq, pair, mo, S, n);
    } else af3::msaForward(b, d, msa, pair, mm, pm, pm, seq, mo, po, S, n);
    cudaEventRecord(e1, STREAM);
    ARENA.reset(); ARENA.high = 0;
    if (pwaOnly) {
      GK(cudaMemcpyAsync(mo, msa, rows * Cm * 4, cudaMemcpyDeviceToDevice, STREAM));
      auto s = af3::pwaForward(b.att, msa, mm, seq, pair, mo, S, n);
      saveMib = ARENA.used / 1048576.0;
      cudaEventRecord(e2, STREAM);
      GK(cudaMemsetAsync(dm, 0, rows * Cm * 4, STREAM));
      GK(cudaMemsetAsync(dp, 0, nn * Cz * 4, STREAM));
      af3::pwaBackward(b.att, s, mm, ctm, dm, dp);
    } else {
      auto s = af3::msaForward(b, d, msa, pair, mm, pm, pm, seq, mo, po, S, n);
      saveMib = ARENA.used / 1048576.0;
      cudaEventRecord(e2, STREAM);
      af3::msaBackward(b, d, s, mm, pm, pm, seq, ctm, ctp, dm, dp);
    }
    cudaEventRecord(e3, STREAM);
    GK(cudaStreamSynchronize(STREAM));
    peakMib = ARENA.high / 1048576.0;
    float f, fs, bw; cudaEventElapsedTime(&f, e0, e1); cudaEventElapsedTime(&fs, e1, e2); cudaEventElapsedTime(&bw, e2, e3);
    if (r >= 2) { fv.push_back(f); rv.push_back(fs); bv.push_back(bw); }
  }
  GK(cudaGetLastError());
  auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  const float fm = med(fv), rm = med(rv), bm = med(bv);
  printf("n %d, S %d (%s%s%s): forward %.2f ms, replay %.2f ms, backward %.2f ms, replay+bwd %.2f ms; saves %.1f MiB, arena high %.1f MiB\n",
         n, S, pwaOnly ? "AF3 Pwa only" : "AF3 MSA block", BF16 ? ", bf16" : TF32 ? ", tf32" : "",
         drop > 0 ? ", dropout" : "", fm, rm, bm, rm + bm, saveMib, peakMib);
  cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
  freeAll();
  return 0;
}

int main(int argc, char** argv) {
  bool bench = false, pwaOnly = false;
  int benchN = 384, benchS = 128;
  float drop = 0;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--bench")) bench = true;
    else if (!strcmp(argv[i], "--pwa-only")) pwaOnly = true;
    else if (!strncmp(argv[i], "--n=", 4)) benchN = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--S=", 4)) benchS = atoi(argv[i] + 4);
    else if (!strcmp(argv[i], "--tf32")) TF32 = true;
    else if (!strcmp(argv[i], "--bf16")) BF16 = true;
    else if (!strncmp(argv[i], "--drop=", 7)) drop = atof(argv[i] + 7);
    else if (!strcmp(argv[i], "--no-flash")) FLASH = false;
  }
  init();
  curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
  if (bench) return runBench(benchN, benchS, drop, pwaOnly);

  // 1. MsaBlock arms at (n = 64, S = 64): AF3, Boltz-2, RoseTTAFold3 (with PWA biases too), and Chai-1
  struct ArmCfg {
    const char* title;
    af3::Dialect d;
    bool updateFirst, afterNorm, opmBiases, gridBiases, pwaBiases, chai;
    unsigned seed;
  };
  const ArmCfg arms[] = {
    {"AF3 MSA block (n 64, S 64)", {false, false}, false, false, false, false, false, false, 11},
    {"Boltz-2 MSA block (n 64, S 64, updateFirst, biasAfterNorm)", {true, false}, true, true, false, false, false, false, 12},
    {"RoseTTAFold3 MSA block (n 64, S 64, projection biases, 1/n)", {false, true}, false, false, true, true, true, false, 13},
    {"Chai-1 MSA block (n 64, S 64, grouped OPM, chaiMask)", {false, false}, false, false, false, false, false, true, 14},
  };
  for (int ai = 0; ai < 4; ++ai) {
    const auto& cfg = arms[ai];
    curandSetPseudoRandomGeneratorSeed(gen, cfg.seed);
    curandSetGeneratorOffset(gen, 0);
    const int n = 64, S = 64, Cz = 128, Cm = 64, Hp = 4, Dp = 32, Ha = 8, Da = 8, O = 32, G = cfg.chai ? 4 : 1;
    af3::MsaBlock b; b.updateFirst = cfg.updateFirst; b.chai = cfg.chai;
    Params ps;
    auto addP = [&](const std::string& nm, Param& p, size_t len) {
      p.name = nm; p.n = len; p.w = randn(len, 0.05f); p.g = dalloc(len); ps.add(p);
    };
    af3::forEachParam(b, "msa", Cz, Cm, Hp, Dp, Ha, Da, O, G, cfg.opmBiases, cfg.gridBiases, addP);
    b.opm.biasAfterNorm = cfg.afterNorm;
    if (cfg.pwaBiases) {
      b.att.logits.hasBias = true; addP("msa.msaAttention1.pairLogitsBias", b.att.logits.b, Ha);
      b.att.v.hasBias = true; addP("msa.msaAttention1.vProjectionBias", b.att.v.b, Ha * Da);
      b.att.gate.hasBias = true; addP("msa.msaAttention1.gatingQueryBias", b.att.gate.b, Ha * Da);
      b.att.out.hasBias = true; addP("msa.msaAttention1.outputProjectionBias", b.att.out.b, Cm);
    }
    for (auto* p : ps.all)
      if (p->name.find("Scale") != std::string::npos) { std::vector<float> one(p->n, 1.f); GK(cudaMemcpy(p->w, one.data(), p->n * 4, cudaMemcpyHostToDevice)); }
    const size_t rows = (size_t)S * n, nn = (size_t)n * n;
    float *msa = randn(rows * Cm, 1.f), *pair = randn(nn * Cz, 1.f), *ctm = randn(rows * Cm, 1.f), *ctp = randn(nn * Cz, 1.f);
    std::vector<float> pmH;
    float *mm = mask(S, n, 1), *pm = mask(n, n, 7, &pmH), *pmT = transposeHost(pmH, n), *seq = mask(1, n, 9);
    float *mo = dalloc(rows * Cm), *po = dalloc(nn * Cz), *dm = dalloc(rows * Cm), *dp = dalloc(nn * Cz);
    Run r[3];
    for (int run = 0; run < 3; ++run) {
      setBf16(run >= 1);
      ps.zeroGrad(); ARENA.reset();
      auto s = af3::msaForward(b, cfg.d, msa, pair, mm, pm, pmT, seq, mo, po, S, n);
      af3::msaBackward(b, cfg.d, s, mm, pm, pmT, seq, ctm, ctp, dm, dp);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      r[run].out = {hostv(mo, rows * Cm), hostv(po, nn * Cz), hostv(dm, rows * Cm), hostv(dp, nn * Cz)};
      for (auto* p : ps.all) r[run].grads.push_back(hostv(p->g, p->n));
    }
    const char* names[] = {"msa out", "pair out", "d msa", "d pair"};
    compare(cfg.title, r[0], r[1], ps.all, names, 1e-2, 3.5e-2, 5e-2);
    printf("%s, bf16 twice\n", cfg.title);
    for (int i = 0; i < 4; ++i) printf("  %-62s %.2e\n", names[i], rms(r[2].out[i], r[1].out[i]));
    double worst = 0; std::string wn; Acc all;
    for (size_t i = 0; i < ps.all.size(); ++i) {
      Acc a; rms(r[2].grads[i], r[1].grads[i], &a); all.e += a.e; all.y += a.y;
      const double t = sqrt(a.e / std::max(a.y, 1e-30));
      if (t > worst) { worst = t; wn = ps.all[i]->name; }
    }
    printf("  %-62s %.2e\n  worst tensor (%s) %.2e\n", "every parameter gradient", sqrt(all.e / (all.y + 1e-30)), wn.c_str(), worst);

    // DETERMINISTIC in BF16: run-to-run bitwise exact on outputs, input gradients and every parameter gradient;
    // frozen weights' input gradients bitwise the full backward's
    setBf16(true);
    setDeterministic(true);
    auto detOnce = [&]() {
      ps.zeroGrad(); ARENA.reset();
      auto s = af3::msaForward(b, cfg.d, msa, pair, mm, pm, pmT, seq, mo, po, S, n);
      af3::msaBackward(b, cfg.d, s, mm, pm, pmT, seq, ctm, ctp, dm, dp);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      Run x;
      x.out = {hostv(mo, rows * Cm), hostv(po, nn * Cz), hostv(dm, rows * Cm), hostv(dp, nn * Cz)};
      for (auto* p : ps.all) if (p->g) x.grads.push_back(hostv(p->g, p->n));
      return x;
    };
    Run d1 = detOnce(), d2 = detOnce();
    size_t outDiff = 0, outTot = 0, pgDiff = 0, pgTot = 0;
    for (int i = 0; i < 4; ++i) { outDiff += differing(d1.out[i], d2.out[i]); outTot += d1.out[i].size(); }
    for (size_t i = 0; i < d1.grads.size(); ++i) { pgDiff += differing(d1.grads[i], d2.grads[i]); pgTot += d1.grads[i].size(); }
    checkBitwise("DETERMINISTIC BF16 run to run, outputs + input grads", outDiff, outTot);
    checkBitwise("DETERMINISTIC BF16 run to run, every parameter grad", pgDiff, pgTot);
    for (auto* p : ps.all) p->g = nullptr;   // (allocated via allocs: freeAll() releases them)
    Run df = detOnce();
    size_t frzDiff = 0, frzTot = 0;
    for (int i = 0; i < 4; ++i) { frzDiff += differing(d1.out[i], df.out[i]); frzTot += d1.out[i].size(); }
    checkBitwise("DETERMINISTIC BF16 frozen weights vs full, outputs + input grads", frzDiff, frzTot);
    setDeterministic(false);
    setBf16(false);
    freeAll();
  }

  // 2. Standalone Pwa coverage: BioEmu2-style transposed weights + noKeyMask + Cm != HD + odd n (D = 32), and scalar D = 6 fallback
  for (int sub = 0; sub < 2; ++sub) {
    curandSetPseudoRandomGeneratorSeed(gen, 31 + sub);
    curandSetGeneratorOffset(gen, 0);
    const int n = sub == 0 ? 65 : 48, S = 37, Cm = sub == 0 ? 128 : 64, Cz = sub == 0 ? 256 : 128, H = 8, D = sub == 0 ? 32 : 6;
    af3::Pwa a; a.Cm = Cm; a.Cz = Cz; a.H = H; a.D = D; a.noKeyMask = sub == 0; a.chaiMask = sub == 1;
    Params ps;
    auto addP = [&](const std::string& nm, Param& p, size_t len, float val = 0.f) {
      p.name = nm; p.n = len;
      if (val != 0.f) { p.w = dalloc(len); std::vector<float> one(len, val); GK(cudaMemcpy(p.w, one.data(), len * 4, cudaMemcpyHostToDevice)); }
      else p.w = randn(len, 0.05f);
      p.g = dalloc(len); ps.add(p);
    };
    a.ln.C = Cm; addP("lnScale", a.ln.g, Cm, 1.f); addP("lnOffset", a.ln.b, Cm);
    a.pn.C = Cz; addP("pnScale", a.pn.g, Cz, 1.f); addP("pnOffset", a.pn.b, Cz);
    auto addLin = [&](const char* nm, Linear& l, int K, int N, bool tr, bool bias) {
      l.K = K; l.N = N; l.trans = tr; l.hasBias = bias; addP(nm, l.w, (size_t)K * N);
      if (bias) addP(std::string(nm) + "Bias", l.b, N);
    };
    addLin("logits", a.logits, Cz, H, sub == 0, sub == 1);
    addLin("v", a.v, Cm, H * D, sub == 0, sub == 1);
    addLin("gate", a.gate, Cm, H * D, sub == 0, sub == 1);
    addLin("out", a.out, H * D, Cm, sub == 0, sub == 1);
    const size_t rows = (size_t)S * n, nn = (size_t)n * n;
    float *msa = randn(rows * Cm, 1.f), *pair = randn(nn * Cz, 1.f), *ctm = randn(rows * Cm, 1.f);
    float *mm = sub == 1 ? mask(S, n, 3) : nullptr, *seq = sub == 1 ? mask(1, n, 5) : nullptr;
    float *mo = dalloc(rows * Cm), *dm = dalloc(rows * Cm), *dp = dalloc(nn * Cz);
    Run r[2];
    for (int bf = 0; bf < 2; ++bf) {
      setBf16(bf == 1);
      ps.zeroGrad(); ARENA.reset();
      GK(cudaMemcpyAsync(mo, msa, rows * Cm * 4, cudaMemcpyDeviceToDevice, STREAM));
      auto s = af3::pwaForward(a, msa, mm, seq, pair, mo, S, n);
      GK(cudaMemcpyAsync(dm, ctm, rows * Cm * 4, cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemsetAsync(dp, 0, nn * Cz * 4, STREAM));
      af3::pwaBackward(a, s, mm, ctm, dm, dp);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      r[bf].out = {hostv(mo, rows * Cm), hostv(dm, rows * Cm), hostv(dp, nn * Cz)};
      for (auto* p : ps.all) r[bf].grads.push_back(hostv(p->g, p->n));
    }
    printf("%s\n", sub == 0 ? "Standalone Pwa (BioEmu2 transposed, noKeyMask, n 65, S 37, D 32)"
                            : "Standalone Pwa (scalar fallback D 6, chaiMask, biases, n 48, S 37)");
    report("msa out", rms(r[1].out[0], r[0].out[0]), 1e-2);
    report("d msa", rms(r[1].out[1], r[0].out[1]), 1e-2);
    report("d pair", rms(r[1].out[2], r[0].out[2]), 1e-2);
    Acc all;
    for (size_t i = 0; i < ps.all.size(); ++i) rms(r[1].grads[i], r[0].grads[i], &all);
    report("every parameter gradient", sqrt(all.e / all.y), 1e-2);
    setBf16(false);
    freeAll();
  }

  printf(fails ? "FAIL\n" : "PASS\n");
  return fails ? 1 : 0;
}
