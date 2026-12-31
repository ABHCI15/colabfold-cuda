// Benchmark for the AF3-lineage training confidence head (grad/af3conf.cuh): forward, backward and total step latency
// plus arena high-water mark across AF3, Boltz-2, Protenix-2, RF3 and Chai-1 dialects in FP32 and BF16.
//   grad/bench-af3conf [--n=384] [--blocks=4] [--dialect=af3|boltz2|protenix2|rf3|chai1] [--bf16] [--tf32] [--detached]
#include <algorithm>
#include <cstring>
#include <charconv>
#include <curand.h>
#include "af3conf.cuh"

using namespace grad;

int main(int argc, char** argv) {
  int n = 384, nb = 4, warmup = 2, reps = 7;
  std::string dialect = "af3";
  bool detached = false;
  auto count = [](const char* s) {
    int value = 0;
    const char* end = s + strlen(s);
    const auto r = std::from_chars(s, end, value);
    return r.ec == std::errc{} && r.ptr == end ? value : -1;
  };
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--n=", 4)) n = count(argv[i] + 4);
    else if (!strncmp(argv[i], "--blocks=", 9)) nb = count(argv[i] + 9);
    else if (!strncmp(argv[i], "--dialect=", 10)) dialect = argv[i] + 10;
    else if (!strncmp(argv[i], "--warmup=", 9)) warmup = count(argv[i] + 9);
    else if (!strncmp(argv[i], "--reps=", 7)) reps = count(argv[i] + 7);
    else if (!strcmp(argv[i], "--bf16")) BF16 = true;
    else if (!strcmp(argv[i], "--tf32")) TF32 = true;
    else if (!strcmp(argv[i], "--detached")) detached = true;
    else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
  }
  if (n <= 0 || n > INT_MAX / n || nb < 0 || reps <= 0 || warmup < 0 || warmup > INT_MAX - reps ||
      (dialect != "af3" && dialect != "boltz2" && dialect != "protenix2" && dialect != "rf3" && dialect != "chai1")) {
    fprintf(stderr, "invalid dimensions, iteration count or dialect\n");
    return 2;
  }
  init();
  auto checkRand = [](curandStatus_t status) {
    if (status != CURAND_STATUS_SUCCESS) {
      fprintf(stderr, "cuRAND error %d\n", (int)status);
      exit(1);
    }
  };
  curandGenerator_t gen;
  checkRand(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));
  checkRand(curandSetStream(gen, STREAM));
  checkRand(curandSetPseudoRandomGeneratorSeed(gen, 7));
  auto randn = [&](size_t m, float sd) {
    size_t alloc = ((m + 3) & ~(size_t)3);
    if (!alloc) alloc = 4;
    float* p; GK(cudaMalloc(&p, alloc * 4));
    checkRand(curandGenerateNormal(gen, p, alloc, 0.f, sd));
    return p;
  };
  auto devInt = [&](const std::vector<int>& v) {
    int* p; GK(cudaMalloc(&p, std::max<size_t>(v.size(), 1) * sizeof(int)));
    GK(cudaMemcpy(p, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice));
    return p;
  };

  const bool isBoltz = dialect == "boltz2", isProt = dialect == "protenix2",
             isRf3 = dialect == "rf3", isChai = dialect == "chai1";
  const int Cz = 128, Cs = 384, F = 447, Hp = 4, Dp = 32, Hs = 16, Ds = 24;
  af3::ConfidenceHead h;
  h.C = Cz; h.Cs = Cs; h.F = F;
  h.bins = isChai ? 16 : isBoltz ? 64 : 39;
  h.dense = isChai ? 37 : 24;
  h.NB = 64; h.PB = 50;
  h.reembed = isBoltz;
  h.globalNorm = isRf3;
  h.binMode = isChai ? af3::BIN_CHAI : isRf3 ? af3::BIN_CA : af3::BIN_AF3;
  h.unmasked = isChai;
  h.preSym = isProt || isBoltz;
  h.d = af3::Dialect{isBoltz || isProt, isRf3};
  auto has = [&](const std::string& k) {
    if (k.find("Offset") != std::string::npos) return true;
    if (k == "confidence.distanceFeatProject") return isProt;
    if (k == "confidence.inputSingleNormScale") return isProt;
    if (k == "confidence.leftTargetFeatProjectAbsent") return isRf3;
    if (k.find("outputProjectionTransposed") != std::string::npos) return isChai;
    if (k == "confidence.logitsLnScale" || k == "confidence.paeLogitsLnScale" || k == "confidence.plddtLnScale") return true;
    if (k == "confidence.interHalfDistanceLogits") return isBoltz;
    if (k == "confidence.experimentallyResolvedLogits" || k == "confidence.resolvedLnScale") return !isChai;
    return false;
  };
  Params ps;
  af3::forEachParam(h, nb, Hp, Dp, Hs, Ds, 4, 4, isRf3, true, isChai, has, [&](const std::string& nm, Param& p, size_t len) {
    p.name = nm; p.n = len; p.w = randn(len, 0.05f);
    GK(cudaMalloc(&p.g, len * 4)); ps.add(p);
  });
  GK(cudaStreamSynchronize(STREAM));  // finish random initialization before overwriting scales
  for (auto* p : ps.all)
    if (p->name.find("Scale") != std::string::npos) {
      std::vector<float> one(p->n, 1.f);
      GK(cudaMemcpy(p->w, one.data(), p->n * 4, cudaMemcpyHostToDevice));
    }

  const size_t nn = (size_t)n * n;
  std::vector<int> ri(n), ti(n), asym(n), ent(n), sym(n);
  for (int i = 0; i < n; ++i) { ri[i] = i % 64; ti[i] = i; asym[i] = i / (n / 2 + 1); ent[i] = asym[i]; sym[i] = 0; }
  std::vector<float> smH(n, 1.f), pmH(nn, 1.f), bondsH(nn, 0.f), ordersH(nn, 0.f);
  for (int i = 0; i + 1 < n; ++i) {
    bondsH[(size_t)i * n + i + 1] = bondsH[(size_t)(i + 1) * n + i] = 1.f;
    ordersH[(size_t)i * n + i + 1] = ordersH[(size_t)(i + 1) * n + i] = 1.f;
  }
  auto devFlt = [&](const std::vector<float>& v) {
    float* p; GK(cudaMalloc(&p, v.size() * 4));
    GK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
  };
  float *sm = devFlt(smH), *pm = devFlt(pmH);
  float *bonds = isBoltz ? devFlt(bondsH) : nullptr, *orders = isBoltz ? devFlt(ordersH) : nullptr;
  af3::ConfidenceBatch cb{devInt(ri), devInt(ti), devInt(asym), devInt(ent), devInt(sym), bonds, orders};

  float *pair = randn(nn * Cz, 1.f), *sing = randn((size_t)n * Cs, 1.f),
        *tf = randn((size_t)n * F, 1.f), *beta = randn((size_t)n * 3, 15.f);
  float *ctPde = randn(nn * h.NB, 1.f), *ctPae = randn(nn * h.NB, 1.f),
        *ctPl = randn((size_t)n * h.dense * h.PB, 1.f),
        *ctRs = h.hasResolved ? randn((size_t)n * h.dense * 2, 1.f) : nullptr;
  float *dp = nullptr, *ds = nullptr, *dtf = nullptr;
  if (!detached) {
    GK(cudaMalloc(&dp, nn * Cz * 4));
    GK(cudaMalloc(&ds, (size_t)n * Cs * 4));
    GK(cudaMalloc(&dtf, (size_t)n * F * 4));
  }

  cudaEvent_t e0, e1, e2;
  GK(cudaEventCreate(&e0)); GK(cudaEventCreate(&e1)); GK(cudaEventCreate(&e2));
  std::vector<float> fv, bv, tv;
  for (int r = 0; r < warmup + reps; ++r) {
    ps.zeroGrad(); ARENA.reset(); ARENA.high = 0;
    if (!detached) {
      GK(cudaMemsetAsync(dp, 0, nn * Cz * 4, STREAM));
      GK(cudaMemsetAsync(ds, 0, (size_t)n * Cs * 4, STREAM));
      GK(cudaMemsetAsync(dtf, 0, (size_t)n * F * 4, STREAM));
    }
    GK(cudaEventRecord(e0, STREAM));
    af3::ConfidenceLogits o{};
    auto s = af3::confidenceForward(h, pair, sing, tf, beta, sm, pm, pm, n, o, cb);
    GK(cudaEventRecord(e1, STREAM));
    af3::confidenceBackward(h, s, pair, sing, tf, sm, pm, pm, af3::ConfidenceLogits{ctPde, ctPae, ctPl, ctRs},
                            dp, ds, dtf, cb);
    GK(cudaEventRecord(e2, STREAM));
    GK(cudaStreamSynchronize(STREAM));
    float f, bw, tot;
    GK(cudaEventElapsedTime(&f, e0, e1));
    GK(cudaEventElapsedTime(&bw, e1, e2));
    GK(cudaEventElapsedTime(&tot, e0, e2));
    if (r >= warmup) { fv.push_back(f); bv.push_back(bw); tv.push_back(tot); }
  }
  GK(cudaGetLastError());
  auto med = [](std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return 0.5f * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
  };
  printf("RESULT dialect=%s mode=%s n=%d blocks=%d detached=%d fwd_ms=%.3f bwd_ms=%.3f total_ms=%.3f arena_mib=%.1f\n",
         dialect.c_str(), BF16 ? "bf16" : TF32 ? "tf32" : "fp32", n, nb, (int)detached,
         med(fv), med(bv), med(tv), ARENA.high / 1048576.0);
  GK(cudaEventDestroy(e0)); GK(cudaEventDestroy(e1)); GK(cudaEventDestroy(e2));
  checkRand(curandDestroyGenerator(gen));
  return 0;
}
