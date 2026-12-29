// ESMFold2's diffusion module training benchmark and self-contained accuracy / BF16 / DETERMINISTIC gate.
//   nvcc -O2 -std=c++17 -arch=sm_100a -o bench_ef2diff grad/bench_ef2diff.cu -lcublas -lcublasLt -ldl -lcurand
//   ./bench_ef2diff --check [--bf16] [--dump=f32.bin] [--compare-f32=f32.bin]
//   ./bench_ef2diff --check --bf16 --seed=0 --seeds=3  (seed 0 reproduces the original case)
//   ./bench_ef2diff --T=256 --A=2048 --bf16 [--warmup=3] [--iters=7] [--label=cand]
//   nvcc -O2 -std=c++17 -arch=sm_100a -DGRAD_F64 -o test_ef2diff_f64 grad/bench_ef2diff.cu -lcublas -lcublasLt -ldl -lcurand
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "ef2diff.cuh"
#include "gradcheck.cuh"

using namespace grad;

static std::vector<double> gauss(size_t n, unsigned seed, double sd) {
  std::vector<double> v(n);
  unsigned long long x = seed * 2654435761ull + 1;
  for (auto& e : v) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    double u1 = ((x >> 11) + 0.5) / 9007199254740992.0;
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    double u2 = ((x >> 11) + 0.5) / 9007199254740992.0;
    e = sd * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  return v;
}
static real* devReal(const std::vector<double>& h) {
  std::vector<real> r(h.begin(), h.end());
  real* d; GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(real)));
  GK(cudaMemcpy(d, r.data(), r.size() * sizeof(real), cudaMemcpyHostToDevice));
  return d;
}
static int* devInt(const std::vector<int>& h) {
  int* d; GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(int)));
  GK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}

struct SynthCase {
  ef2::Ef2Denoiser m;
  ef2::Ef2Batch b;
  Params ps;
  std::vector<double> maskH, xH, ctH;
  real *zTrunk = nullptr, *sInputs = nullptr, *x = nullptr, *ct = nullptr, *out = nullptr;
  real *dz = nullptr, *ds = nullptr, *dx = nullptr;
  real t = (real)5.0;
};

static void buildCase(SynthCase& c, int T, int A, int Cz, int pairHd, int Ct, int H, int Hd, int singleHd,
                      int Si, int nf, int Ca, int atomHd, int nb, int ab, bool maskSome, unsigned sample = 0) {
  c.m.T = T; c.m.A = A; c.m.Cz = Cz; c.m.Ct = Ct; c.m.H = H; c.m.Si = Si; c.m.nf = nf; c.m.Hd = Hd; c.m.Ca = Ca;
  c.m.sigma = (real)16.0;
  const unsigned offset = sample * 2654435761u;
  unsigned seed = 101 + offset;
  ef2::forEachParam(c.m, nb, ab, atomHd, pairHd, singleHd, [&](const std::string& nm, Param& p, size_t len) {
    allocParam(p, nm, len);
    c.ps.add(p);
    bool isScale = nm.find("Scale") != std::string::npos || nm.find("/scale") != std::string::npos;
    bool isBias = nm.find("Bias") != std::string::npos || nm.find("/offset") != std::string::npos ||
                  nm.find("/offsets") != std::string::npos;
    auto v = gauss(len, ++seed, isScale ? 0.08 : isBias ? 0.05 : 0.7 / std::sqrt((double)std::max<size_t>(16, len / std::max(Ct, 1))));
    if (isScale) for (auto& x : v) x += 1.0;
    std::vector<real> r(v.begin(), v.end());
    GK(cudaMemcpy(p.w, r.data(), len * sizeof(real), cudaMemcpyHostToDevice));
  });

  // deterministic multi-chain tokens and valid/masked atoms
  c.maskH.assign(A, 1.0);
  std::vector<int> a2t(A), valid, tokStart(T + 1, 0), tokAtoms;
  for (int a = 0; a < A; ++a) {
    a2t[a] = std::min(T - 1, (int)((size_t)a * T / A));
    if (maskSome && ((a * 2654435761u + 3u) % 9u == 0u)) c.maskH[a] = 0.0;
  }
  for (int tok = 0; tok < T; ++tok) {
    tokStart[tok] = (int)tokAtoms.size();
    for (int a = 0; a < A; ++a)
      if (a2t[a] == tok && c.maskH[a] != 0.0) tokAtoms.push_back(a);
  }
  tokStart[T] = (int)tokAtoms.size();
  for (int a = 0; a < A; ++a) if (c.maskH[a] != 0.0) valid.push_back(a);

  auto ang = gauss((size_t)A * 16, 701 + offset, 1.0);
  std::vector<double> cosH((size_t)A * 16), sinH((size_t)A * 16);
  for (size_t i = 0; i < ang.size(); ++i) { cosH[i] = std::cos(ang[i]); sinH[i] = std::sin(ang[i]); }

  std::vector<int> ri(T), asym(T), sym(T), ent(T), ti(T);
  int split = T / 2;
  for (int i = 0; i < T; ++i) {
    bool ch1 = i >= split;
    asym[i] = ch1 ? 1 : 0;
    sym[i] = asym[i];
    ent[i] = (i % 7 == 0 && ch1) ? 1 : 0;
    ri[i] = ch1 ? (i - split) : i;
    ti[i] = i;
  }

  c.b.L = ef2::AtomLayout{A, (int)valid.size(), devInt(valid), devReal(c.maskH), devReal(cosH), devReal(sinH)};
  auto featH = gauss((size_t)A * 389, 702 + offset, 0.5);
  for (int a = 0; a < A; ++a) if (c.maskH[a] == 0.0) for (int f = 0; f < 389; ++f) featH[(size_t)a * 389 + f] = 0.0;
  c.b.feat = devReal(featH);
  c.b.tokStart = devInt(tokStart);
  c.b.tokAtoms = devInt(tokAtoms);
  c.b.atomToTok = devInt(a2t);
  c.b.ri = devInt(ri); c.b.asym = devInt(asym); c.b.sym = devInt(sym); c.b.ent = devInt(ent); c.b.ti = devInt(ti);
  c.b.T = T;

  const size_t P = (size_t)T * T;
  c.xH = gauss((size_t)A * 3, 705 + offset, (double)c.t);
  c.ctH = gauss((size_t)A * 3, 709 + offset, 1.0);
  for (int a = 0; a < A; ++a)
    if (c.maskH[a] == 0.0)
      for (int k = 0; k < 3; ++k) c.ctH[a * 3 + k] = 0.0;

  c.zTrunk = devReal(gauss(P * Cz, 703 + offset, 1.0));
  c.sInputs = devReal(gauss((size_t)T * Si, 704 + offset, 1.0));
  c.x = devReal(c.xH);
  c.ct = devReal(c.ctH);
  GK(cudaMalloc(&c.out, (size_t)A * 3 * sizeof(real)));
  GK(cudaMalloc(&c.dz, P * Cz * sizeof(real)));
  GK(cudaMalloc(&c.ds, (size_t)T * Si * sizeof(real)));
  GK(cudaMalloc(&c.dx, (size_t)A * 3 * sizeof(real)));
}

#ifndef GRAD_F64
static void freeCase(SynthCase& c) {
  // All copies in runSnap have completed, including the frozen run that frees p->g.
  auto drop = [](const void* p) { if (p) GK(cudaFree(const_cast<void*>(p))); };
  for (auto* p : c.ps.all) { drop(p->w); drop(p->g); }
  const auto& b = c.b;
  drop(b.L.valid); drop(b.L.mask); drop(b.L.cosT); drop(b.L.sinT);
  drop(b.feat); drop(b.tokStart); drop(b.tokAtoms); drop(b.atomToTok);
  drop(b.ri); drop(b.asym); drop(b.sym); drop(b.ent); drop(b.ti);
  drop(c.zTrunk); drop(c.sInputs); drop(c.x); drop(c.ct);
  drop(c.out); drop(c.dz); drop(c.ds); drop(c.dx);
}

struct Snap {
  std::vector<float> out, dz, ds, dx;
  std::vector<std::vector<float>> grads;
};

static Snap runSnap(SynthCase& c, bool bf16) {
  const size_t P = (size_t)c.b.T * c.b.T;
  setBf16(bf16);
  c.ps.zeroGrad();
  GK(cudaMemsetAsync(c.dz, 0, P * c.m.Cz * 4, STREAM));
  GK(cudaMemsetAsync(c.ds, 0, (size_t)c.b.T * c.m.Si * 4, STREAM));
  GK(cudaMemsetAsync(c.dx, 0, (size_t)c.b.L.A * 3 * 4, STREAM));
  ARENA.reset();
  auto sv = ef2::ef2Forward(c.m, c.b, c.zTrunk, c.sInputs, c.x, c.t, c.out);
  if (sv.bfMode != bf16) { fprintf(stderr, "unexpected EF2 precision fallback\n"); exit(1); }
  ef2::ef2Backward(c.m, c.b, sv, c.zTrunk, c.sInputs, c.ct, c.dz, c.ds, c.dx);
  GK(cudaStreamSynchronize(STREAM));
  GK(cudaGetLastError());
  Snap s;
  s.out = host(c.out, (size_t)c.b.L.A * 3);
  s.dz = host(c.dz, P * c.m.Cz);
  s.ds = host(c.ds, (size_t)c.b.T * c.m.Si);
  s.dx = host(c.dx, (size_t)c.b.L.A * 3);
  for (auto* p : c.ps.all) s.grads.push_back(p->g ? host(p->g, p->n) : std::vector<float>());
  return s;
}

static void saveSnap(const std::string& path, const Snap& s) {
  FILE* fp = fopen(path.c_str(), "wb");
  if (!fp) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  auto wr = [&](const std::vector<float>& v) {
    uint64_t n = v.size();
    fwrite(&n, sizeof(n), 1, fp);
    if (n) fwrite(v.data(), sizeof(float), n, fp);
  };
  wr(s.out); wr(s.dz); wr(s.ds); wr(s.dx);
  uint64_t ng = s.grads.size();
  fwrite(&ng, sizeof(ng), 1, fp);
  for (const auto& g : s.grads) wr(g);
  fclose(fp);
}

static Snap loadSnap(const std::string& path) {
  FILE* fp = fopen(path.c_str(), "rb");
  if (!fp) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  auto rd = [&]() {
    uint64_t n = 0;
    if (fread(&n, sizeof(n), 1, fp) != 1) { fprintf(stderr, "short read %s\n", path.c_str()); exit(1); }
    std::vector<float> v(n);
    if (n && fread(v.data(), sizeof(float), n, fp) != n) { fprintf(stderr, "short read %s\n", path.c_str()); exit(1); }
    return v;
  };
  Snap s;
  s.out = rd(); s.dz = rd(); s.ds = rd(); s.dx = rd();
  uint64_t ng = 0;
  if (fread(&ng, sizeof(ng), 1, fp) != 1) { fprintf(stderr, "short read %s\n", path.c_str()); exit(1); }
  s.grads.resize(ng);
  for (uint64_t i = 0; i < ng; ++i) s.grads[i] = rd();
  fclose(fp);
  return s;
}

static size_t diffBytes(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return std::max(a.size(), b.size()) + 1;
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i) d += memcmp(&a[i], &b[i], 4) != 0;
  return d;
}

static int compareSnaps(const SynthCase& c, const Snap& got, const Snap& ref, bool exactBits) {
  auto valid = [&](const Snap& s) {
    if (s.out.size() != (size_t)c.b.L.A * 3 || s.dx.size() != s.out.size() ||
        s.dz.size() != (size_t)c.b.T * c.b.T * c.m.Cz || s.ds.size() != (size_t)c.b.T * c.m.Si ||
        s.grads.size() != c.ps.all.size()) return false;
    for (size_t i = 0; i < s.grads.size(); ++i)
      if (s.grads[i].size() != c.ps.all[i]->n) return false;
    return true;
  };
  if (!valid(got) || !valid(ref)) { fprintf(stderr, "EF2 snapshot shape mismatch\n"); return 1; }
  int fails = 0;
  auto check = [&](const char* name, double r, double bar) {
    printf("  %-56s %.3e%s\n", name, r, r <= bar ? "" : "  <-- ABOVE");
    if (!(r <= bar)) ++fails;
  };
  if (exactBits) {
    size_t db = diffBytes(got.out, ref.out) + diffBytes(got.dz, ref.dz) + diffBytes(got.ds, ref.ds) + diffBytes(got.dx, ref.dx);
    for (size_t i = 0; i < got.grads.size(); ++i) db += diffBytes(got.grads[i], ref.grads[i]);
    printf("  FP32 bit-exactness against reference: %zu differing float32 values%s\n", db, db == 0 ? "" : "  <-- DIFFER");
    return db == 0 ? 0 : 1;
  }
  const double s2 = (double)c.m.sigma * c.m.sigma, keep = s2 / (s2 + (double)c.t * c.t);
  std::vector<double> uGot, uRef, dxGot, dxRef;
  for (int a = 0; a < c.b.L.A; ++a) {
    if (c.maskH[a] == 0.0) continue;
    for (int k = 0; k < 3; ++k) {
      uGot.push_back(got.out[a * 3 + k] - keep * c.xH[a * 3 + k]);
      uRef.push_back(ref.out[a * 3 + k] - keep * c.xH[a * 3 + k]);
      dxGot.push_back(got.dx[a * 3 + k] - keep * c.ctH[a * 3 + k]);
      dxRef.push_back(ref.dx[a * 3 + k] - keep * c.ctH[a * 3 + k]);
    }
  }
  check("denoiser update D(x,t) - keep*x (valid atoms)", relRms(uGot, uRef), 1e-2);
  check("d zTrunk", relRms(got.dz, ref.dz), 2e-2);
  check("d sInputs", relRms(got.ds, ref.ds), 2e-2);
  // (six seeds on an A100: up to 2.9e-2 here, 1.25e-2 over all parameters, 6.3e-2 in the worst tensor)
  check("d x (network part)", relRms(dxGot, dxRef), 3.5e-2);

  double allE = 0, allY = 0;
  size_t count = 0;
  std::vector<double> perE(c.ps.all.size(), 0), perY(c.ps.all.size(), 0);
  for (size_t i = 0; i < c.ps.all.size(); ++i) {
    for (size_t j = 0; j < c.ps.all[i]->n; ++j) {
      double d = (double)got.grads[i][j] - ref.grads[i][j];
      double y = (double)ref.grads[i][j];
      perE[i] += d * d; perY[i] += y * y;
    }
    allE += perE[i]; allY += perY[i]; count += c.ps.all[i]->n;
  }
  check("every parameter gradient (combined)", std::sqrt(allE / (allY + 1e-30)), 1.5e-2);
  double worst = 0; std::string wn;
  for (size_t i = 0; i < c.ps.all.size(); ++i) {
    double r = std::sqrt(perE[i] / std::max(perY[i], 1e-2 * c.ps.all[i]->n * allY / count));
    if (r > worst) { worst = r; wn = c.ps.all[i]->name; }
  }
  char buf[192]; snprintf(buf, sizeof(buf), "worst parameter tensor (%s)", wn.c_str());
  check(buf, worst, 7.5e-2);
  return fails;
}
#endif

int main(int argc, char** argv) {
  init();
#ifdef GRAD_F64
  (void)argc; (void)argv;
  SynthCase c;
  buildCase(c, 10, 32, 32, 64, 32, 4, 64, 64, 27, 16, 32, 64, 2, 2, true);
  printf("ESMFold2 diffusion module float64 GradCheck (T=%d, A=%d, nb=%d, ab=%d):\n",
         c.b.T, c.b.L.A, (int)c.m.blocks.size(), (int)c.m.enc.blocks.size());
  const size_t P = (size_t)c.b.T * c.b.T;
  auto fwd = [&] {
    ARENA.reset();
    ef2::ef2Forward(c.m, c.b, c.zTrunk, c.sInputs, c.x, c.t, c.out);
  };
  c.ps.zeroGrad();
  GK(cudaMemset(c.dz, 0, P * c.m.Cz * sizeof(real)));
  GK(cudaMemset(c.ds, 0, (size_t)c.b.T * c.m.Si * sizeof(real)));
  GK(cudaMemset(c.dx, 0, (size_t)c.b.L.A * 3 * sizeof(real)));
  ARENA.reset();
  auto sv = ef2::ef2Forward(c.m, c.b, c.zTrunk, c.sInputs, c.x, c.t, c.out);
  ef2::ef2Backward(c.m, c.b, sv, c.zTrunk, c.sInputs, c.ct, c.dz, c.ds, c.dx);
  GradCheck gc;
  gc.add("in/zTrunk", c.zTrunk, c.dz, P * c.m.Cz);
  gc.add("in/sInputs", c.sInputs, c.ds, (size_t)c.b.T * c.m.Si);
  gc.add("in/x", c.x, c.dx, (size_t)c.b.L.A * 3);
  for (auto* p : c.ps.all) gc.add(*p);
  gc.output(c.out, c.ct, (size_t)c.b.L.A * 3);
  int failed = gc.run(fwd);
  printf("%s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
#else
  bool checkMode = false, bf16 = false;
  int T = 256, A = 0, warmup = 3, iters = 7;
  int firstSeed = 0, seeds = 1;
  std::string dumpPath, cmpF32Path, label = "ef2diff";
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--check")) checkMode = true;
    else if (!strcmp(argv[i], "--bf16")) bf16 = true;
    else if (!strcmp(argv[i], "--fp32")) bf16 = false;
    else if (!strcmp(argv[i], "--tf32")) setTf32(true);
    else if (!strncmp(argv[i], "--seed=", 7) || !strncmp(argv[i], "--seeds=", 8)) {
      const bool count = argv[i][6] == 's';
      const char* arg = argv[i] + (count ? 8 : 7);
      char* end = nullptr;
      const long long value = std::strtoll(arg, &end, 10);
      if (arg == end || *end || value < (count ? 1 : 0) || value > INT_MAX) {
        fprintf(stderr, "invalid seed option %s\n", argv[i]); return 1;
      }
      (count ? seeds : firstSeed) = (int)value;
    }
    else if (!strncmp(argv[i], "--T=", 4)) T = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--A=", 4)) A = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--warmup=", 9)) warmup = atoi(argv[i] + 9);
    else if (!strncmp(argv[i], "--iters=", 8)) iters = atoi(argv[i] + 8);
    else if (!strncmp(argv[i], "--dump=", 7)) dumpPath = argv[i] + 7;
    else if (!strncmp(argv[i], "--compare-f32=", 14)) cmpF32Path = argv[i] + 14;
    else if (!strncmp(argv[i], "--label=", 8)) label = argv[i] + 8;
    else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 1; }
  }
  if (!checkMode && (T < 1 || T > 46340 || A < 0 || iters < 1 || warmup < 0 || warmup > INT_MAX - iters)) {
    fprintf(stderr, "invalid benchmark shape or iteration count\n"); return 1;
  }
  if (firstSeed > INT_MAX - (seeds - 1) ||
      (seeds > 1 && (!checkMode || !dumpPath.empty() || !cmpF32Path.empty()))) {
    fprintf(stderr, "use a valid seed range and --check without snapshot files for multiple seeds\n");
    return 1;
  }
  if (!A) A = 8 * T;

  auto checkSeed = [&](int sample) {
    SynthCase c;
    buildCase(c, 64, 512, 256, 512, 768, 16, 1536, 1536, 451, 256, 128, 256, 4, 3, true, sample);
    printf("ESMFold2 diffusion accuracy gate (T=64, A=512, Cz=256, Ct=768, nb=4, ab=3, mode=%s):\n",
           (dumpPath.empty() && cmpF32Path.empty()) ? "paired" : (bf16 ? "BF16" : "FP32"));
    fflush(stdout);
    int fails = 0;
    if (dumpPath.empty() && cmpF32Path.empty()) {
      setDeterministic(false);
      Snap ref = runSnap(c, false);
      Snap bfSnap = runSnap(c, true);
      fails += compareSnaps(c, bfSnap, ref, false);
    } else {
      if (!bf16) setDeterministic(true);
      Snap got = runSnap(c, bf16);
      if (!bf16) setDeterministic(false);
      if (!dumpPath.empty()) {
        saveSnap(dumpPath, got);
        printf("  wrote reference snapshot to %s\n", dumpPath.c_str());
      }
      if (!cmpF32Path.empty()) {
        Snap ref = loadSnap(cmpF32Path);
        fails += compareSnaps(c, got, ref, !bf16);
      }
    }
    if (bf16 || (dumpPath.empty() && cmpF32Path.empty())) {
      setDeterministic(true);
      Snap d1 = runSnap(c, true);
      Snap d2 = runSnap(c, true);
      size_t pd = 0;
      for (size_t i = 0; i < d1.grads.size(); ++i) pd += diffBytes(d1.grads[i], d2.grads[i]);
      size_t id = diffBytes(d1.out, d2.out) + diffBytes(d1.dz, d2.dz) + diffBytes(d1.ds, d2.ds) + diffBytes(d1.dx, d2.dx);
      printf("  DETERMINISTIC BF16 run-to-run: %zu param-grad diffs, %zu out/in-grad diffs%s\n",
             pd, id, (pd == 0 && id == 0) ? "" : "  <-- NOT BITWISE");
      if (pd || id) ++fails;
      d2 = Snap{};
      freezeParams(c.ps);
      Snap d3 = runSnap(c, true);
      size_t fd = diffBytes(d1.dz, d3.dz) + diffBytes(d1.ds, d3.ds) + diffBytes(d1.dx, d3.dx);
      printf("  DETERMINISTIC BF16 frozen vs full input-grad diffs: %zu%s\n",
             fd, fd == 0 ? "" : "  <-- NOT BITWISE");
      if (fd) ++fails;
      setDeterministic(false);
    }
    freeCase(c);
    return fails;
  };
  if (checkMode) {
    int missed = 0;
    for (int i = 0; i < seeds; ++i) {
      const int sample = firstSeed + i;
      printf("seed %d\n", sample);
      const int failures = checkSeed(sample);
      missed += failures != 0;
      printf("seed %d %s (%d failed checks)\n", sample, failures ? "FAIL" : "PASS", failures);
    }
    if (seeds > 1) printf("matched seeds passed %d/%d\n", seeds - missed, seeds);
    printf("%s\n", missed ? "FAIL" : "PASS");
    return missed ? 1 : 0;
  }

  // Production ESMFold2 Denoiser shape: 12 token blocks (Ct=768, H=16, Hd=1536), 3 enc + 3 dec SWA blocks (Ca=128, Hd=256), Cz=256
  SynthCase c;
  buildCase(c, T, A, 256, 512, 768, 16, 1536, 1536, 451, 256, 128, 256, 12, 3, false, firstSeed);
  setBf16(bf16);
  const size_t P = (size_t)T * T;
  cudaEvent_t e0, e1, e2;
  GK(cudaEventCreate(&e0)); GK(cudaEventCreate(&e1)); GK(cudaEventCreate(&e2));
  std::vector<float> fv, bv, tv;
  for (int r = 0; r < warmup + iters; ++r) {
    c.ps.zeroGrad();
    GK(cudaMemsetAsync(c.dz, 0, P * c.m.Cz * 4, STREAM));
    GK(cudaMemsetAsync(c.ds, 0, (size_t)T * c.m.Si * 4, STREAM));
    GK(cudaMemsetAsync(c.dx, 0, (size_t)A * 3 * 4, STREAM));
    ARENA.reset();
    ARENA.high = 0;
    GK(cudaEventRecord(e0, STREAM));
    auto sv = ef2::ef2Forward(c.m, c.b, c.zTrunk, c.sInputs, c.x, c.t, c.out);
    GK(cudaEventRecord(e1, STREAM));
    ef2::ef2Backward(c.m, c.b, sv, c.zTrunk, c.sInputs, c.ct, c.dz, c.ds, c.dx);
    GK(cudaEventRecord(e2, STREAM));
    GK(cudaStreamSynchronize(STREAM));
    float fm = 0, bm = 0, tm = 0;
    GK(cudaEventElapsedTime(&fm, e0, e1));
    GK(cudaEventElapsedTime(&bm, e1, e2));
    GK(cudaEventElapsedTime(&tm, e0, e2));
    if (r >= warmup) { fv.push_back(fm); bv.push_back(bm); tv.push_back(tm); }
  }
  GK(cudaGetLastError());
  auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  printf("[%s] T=%d A=%d (%s): forward %.2f ms, backward %.2f ms, step %.2f ms; arena_high %.1f MiB\n",
         label.c_str(), T, A, BF16 ? "bf16" : TF32 ? "tf32" : "fp32",
         med(fv), med(bv), med(tv), ARENA.high / 1048576.0);
  return 0;
#endif
}
