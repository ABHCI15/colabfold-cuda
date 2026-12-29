// Paired ABBA benchmark harness for AlphaFold 2 Embedder & Output Heads (grad/af2io.cuh).
// Compiles cleanly against both unmodified baseline grad/af2io.cuh and optimized grad/af2io.cuh.
//
//   nvcc -O2 -std=c++17 -arch=sm_90a grad/bench_af2io.cu -lcublas -lcublasLt -ldl -lcurand -o bench_af2io
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include "af2io.cuh"
#include "cli.h"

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
static float* devF(const std::vector<double>& h) {
  std::vector<float> r(h.begin(), h.end());
  float* d = nullptr;
  GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(float)));
  if (!r.empty()) GK(cudaMemcpy(d, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}
static int* devI(const std::vector<int>& h) {
  int* d = nullptr;
  GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(int)));
  if (!h.empty()) GK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  bool bf = false, multimer = true;
  int L = 384, N = 512, E = 5120;
  std::string mode = "both";
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--bf16")) bf = true;
    else if (!strcmp(argv[i], "--monomer")) multimer = false;
    else if (!strcmp(argv[i], "--multimer")) multimer = true;
    else if (auto v = g::cli::value(argv[i], "--L")) L = g::cli::count(argv[i], v);
    else if (auto v = g::cli::value(argv[i], "--N")) N = g::cli::count(argv[i], v);
    else if (auto v = g::cli::value(argv[i], "--E")) E = g::cli::count(argv[i], v);
    else if (auto v = g::cli::value(argv[i], "--mode")) mode = g::cli::path(argv[i], v);
    else g::cli::unknown(argv[i]);
  }
  if (mode != "embed" && mode != "heads" && mode != "both") {
    fprintf(stderr, "--mode expects embed, heads or both (got %s)\n", mode.c_str());
    return 2;
  }

  g::init();
  g::ARENA.growable();
  g::setBf16(bf);
  g::setDeterministic(false);

  g::af2::Embedder e;
  e.multimer = multimer;
  g::af2::Heads h;
  g::Params ps;
  unsigned seed = 17;
  auto initFn = [&](const std::string& nm, g::Param& p, size_t len) {
    g::allocParam(p, nm, len);
    ps.add(p);
    const bool scale = nm.find("/scale") != std::string::npos;
    auto v = gaussH(len, ++seed, scale ? 0.05 : 0.03);
    if (scale) for (auto& x : v) x += 1.0;
    std::vector<float> f(v.begin(), v.end());
    GK(cudaMemcpy(p.w, f.data(), len * sizeof(float), cudaMemcpyHostToDevice));
  };
  g::af2::forEachParam(e, initFn);
  g::af2::forEachParam(h, initFn);

  const size_t rows = (size_t)N * L, pairs = (size_t)L * L, er = (size_t)E * L;
  std::vector<int> aaH(L), riH(L), asymH(L), entH(L), symH(L), exH(std::max<size_t>(er, 1));
  for (int i = 0; i < L; ++i) {
    aaH[i] = (i * 7 + 3) % 21;
    riH[i] = i + (i >= L / 2 ? 50 : 0);
    asymH[i] = (i >= L / 2) ? 2 : 1;
    entH[i] = 1;
    symH[i] = (i >= L / 2) ? 2 : 1;
  }
  for (size_t r = 0; r < er; ++r) exH[r] = (int)((r * 13 + 1) % 24);

  g::af2::EmbedInputs in{};
  in.L = L; in.N = N; in.E = E;
  in.msaFeat = devF(gaussH(rows * e.F, 101, 0.5));
  in.aatype = devI(aaH); in.ri = devI(riH); in.asym = devI(asymH); in.entity = devI(entH); in.sym = devI(symH);
  in.extraMsa = devI(exH);
  in.hasDel = devF(gaussH(std::max<size_t>(er, 1), 102, 0.3));
  in.delVal = devF(gaussH(std::max<size_t>(er, 1), 103, 0.3));
  in.prevRow = devF(gaussH((size_t)L * e.C, 104, 1.0));
  in.prevPair = devF(gaussH(pairs * e.Cz, 105, 1.0));
  in.prevPos = devF(gaussH((size_t)L * 111, 106, 6.0));

  float *msa = nullptr, *pair = nullptr, *extra = nullptr;
  GK(cudaMalloc(&msa, rows * e.C * sizeof(float)));
  GK(cudaMalloc(&pair, pairs * e.Cz * sizeof(float)));
  GK(cudaMalloc(&extra, std::max<size_t>(er, 1) * e.Ce * sizeof(float)));

  float *act = devF(gaussH((size_t)L * h.Cs, 107, 1.0));
  float *ctMsa = devF(gaussH(rows * e.C, 111, 1.0));
  float *ctPair = devF(gaussH(pairs * e.Cz, 112, 1.0));
  float *ctExtra = devF(gaussH(std::max<size_t>(er, 1) * e.Ce, 113, 1.0));
  float *ctSingle = devF(gaussH((size_t)L * h.Cs, 114, 1.0));
  float *ctPlddt = devF(gaussH((size_t)L * h.plddtBins, 115, 1.0));
  float *ctPae = devF(gaussH(pairs * h.paeBins, 116, 1.0));
  float *ctDg = devF(gaussH(pairs * h.dgBins, 117, 1.0));
  float *ctMm = devF(gaussH(rows * h.msaClasses, 118, 1.0));
  float *ctRes = devF(gaussH((size_t)L * 37, 119, 1.0));

  float *dmsa = nullptr, *dpair = nullptr, *dact = nullptr;
  GK(cudaMalloc(&dmsa, rows * e.C * sizeof(float)));
  GK(cudaMalloc(&dpair, pairs * e.Cz * sizeof(float)));
  GK(cudaMalloc(&dact, (size_t)L * h.Cs * sizeof(float)));

  const bool doEmbed = (mode == "embed" || mode == "both");
  const bool doHeads = (mode == "heads" || mode == "both");
  const int warmup = 2, timed = 5;
  std::vector<double> fwds, bwds, tots;
  size_t savedBytes = 0, stepHigh = 0;

  for (int r = 0; r < warmup + timed; ++r) {
    ps.zeroGrad();
    g::ARENA.reset();
    g::ARENA.high = 0;
    GK(cudaMemcpyAsync(dmsa, ctMsa, rows * e.C * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemcpyAsync(dpair, ctPair, pairs * e.Cz * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemsetAsync(dact, 0, (size_t)L * h.Cs * sizeof(float), g::STREAM));
    GK(cudaStreamSynchronize(g::STREAM));

    auto t0 = std::chrono::steady_clock::now();
    g::af2::EmbedSave es{};
    g::af2::HeadSave hs{};
    g::af2::HeadOut ho{};
    if (doEmbed) es = g::af2::embedForward(e, in, msa, pair, E > 0 ? extra : nullptr);
    if (doHeads) hs = g::af2::headsForward(h, doEmbed ? msa : ctMsa, doEmbed ? pair : ctPair, act, L, N, ho);
    GK(cudaStreamSynchronize(g::STREAM));
    auto t1 = std::chrono::steady_clock::now();
    const size_t sb = g::ARENA.used;

    if (doHeads) {
      g::af2::HeadOut hd{nullptr, ctPlddt, ctPae, ctDg, ctMm, ctRes};
      g::af2::headsBackward(h, hs, doEmbed ? msa : ctMsa, doEmbed ? pair : ctPair, act, L, N, hd, ctSingle, dmsa, dpair, dact);
    }
    if (doEmbed) {
      g::af2::embedBackward(e, in, es, dmsa, dpair, E > 0 ? ctExtra : nullptr);
    }
    GK(cudaStreamSynchronize(g::STREAM));
    auto t2 = std::chrono::steady_clock::now();

    if (r >= warmup) {
      const double fm = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double bm = std::chrono::duration<double, std::milli>(t2 - t1).count();
      fwds.push_back(fm);
      bwds.push_back(bm);
      tots.push_back(fm + bm);
      savedBytes = sb;
      stepHigh = g::ARENA.high;
    }
  }

  printf("BENCH mode=%s L=%d N=%d E=%d precision=%s forward=%.2f ms backward=%.2f ms total=%.2f ms saved=%.1f MiB arena_high=%.1f MiB\n",
         mode.c_str(), L, N, E, bf ? "bf16" : "fp32", median(fwds), median(bwds), median(tots),
         (double)savedBytes / (1024.0 * 1024.0), (double)stepHigh / (1024.0 * 1024.0));
  return 0;
}
