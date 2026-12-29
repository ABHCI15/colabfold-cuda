// Paired ABBA benchmark for AF3 TrunkEmbedder + DistogramHead training forward + backward (grad/af3embed.cuh).
// Uses only the public API of af3embed.cuh so both unmodified base and candidate compile identical benchmark source.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "af3embed.cuh"

namespace g = grad;

static std::vector<float> gaussF(size_t n, unsigned seed, float sd) {
  std::vector<float> v(n);
  unsigned long long x = seed * 2654435761ull + 1;
  for (auto& e : v) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const double u1 = ((x >> 11) + 0.5) / 9007199254740992.0;
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const double u2 = ((x >> 11) + 0.5) / 9007199254740992.0;
    e = (float)(sd * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
  }
  return v;
}
#ifdef GRAD_F64
#error "bench_af3embed.cu fills its buffers with float32: build it without -DGRAD_F64"
#endif
static g::real* devF(const std::vector<float>& h) {
  g::real* d; GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(g::real)));
  GK(cudaMemcpy(d, h.data(), h.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}
static int* devI(const std::vector<int>& h) {
  int* d; GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(int)));
  GK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}
static unsigned char* devB(const std::vector<unsigned char>& h) {
  unsigned char* d; GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1)));
  GK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
  return d;
}
static float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  int n = 384, S = 1024, warmup = 8, iters = 25;
  int C = 128, Cs = 384, Cm = 64, F = 447, bins = 64, Hd = 128;
  bool bf16 = false, tf32 = false, bonds = false, fromSingle = false, chai = false, det = false;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--n=", 4)) n = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--msa=", 6)) S = atoi(argv[i] + 6);
    else if (!strncmp(argv[i], "--warmup=", 9)) warmup = atoi(argv[i] + 9);
    else if (!strncmp(argv[i], "--iters=", 8)) iters = atoi(argv[i] + 8);
    else if (!strcmp(argv[i], "--bf16")) bf16 = true;
    else if (!strcmp(argv[i], "--tf32")) tf32 = true;
    else if (!strcmp(argv[i], "--fp32")) { bf16 = false; tf32 = false; }
    else if (!strcmp(argv[i], "--bonds")) bonds = true;
    else if (!strcmp(argv[i], "--from-single")) fromSingle = true;
    else if (!strcmp(argv[i], "--chai")) chai = true;
    else if (!strcmp(argv[i], "--deterministic")) det = true;
  }
  g::init();
  g::ARENA.growable();
  g::setTf32(tf32);
  g::setBf16(bf16);
  g::setDeterministic(det);

  const size_t nn = (size_t)n * n, rows = (size_t)S * n;
  g::af3::TrunkEmbedder te;
  te.C = C; te.Cs = Cs; te.Cm = Cm; te.F = F;
  te.fromSingle = fromSingle;
  te.pairedQuery = !bonds;
  te.msaWidth = 35;
  te.chai = chai;
  auto has = [&](const std::string& k) {
    if (k == "trunk.embedder.bondEmbedding") return bonds;
    if (k == "trunk.embedder.tokenBondsTypeEmbed") return bonds;
    if (k == "trunk.embedder.chaiChainEntity" || k == "trunk.embedder.chaiBondTrunk") return chai;
    if (k == "trunk.distogram.hidden") return chai;
    if (k == "trunk.distogram.halfLogitsBias") return true;
    return k.size() >= 6 && k.substr(k.size() - 6) == "Offset";
  };
  g::Params ps;
  unsigned seed = 17;
  auto load = [&](const std::string& nm, g::Param& p, size_t len) {
    g::allocParam(p, nm, len); ps.add(p);
    auto h = gaussF(len, ++seed, 0.05f);
    GK(cudaMemcpy(p.w, h.data(), len * sizeof(g::real), cudaMemcpyHostToDevice));
  };
  g::af3::forEachParam(te, has, load);
  g::af3::DistogramHead dh; dh.C = C; dh.bins = bins; dh.Hd = Hd; dh.scale = chai ? 0.5f : 1.f;
  g::af3::forEachParam(dh, has, load);

  std::vector<int> riH(n), tiH(n), asymH(n), entH(n), symH(n), msaRowsH(rows);
  std::vector<unsigned char> pairedH(rows);
  for (int i = 0; i < n; ++i) {
    riH[i] = i; tiH[i] = i; asymH[i] = i / 128; entH[i] = i < (2 * n) / 3 ? 0 : 1; symH[i] = (i / 128) % 2;
  }
  for (size_t r = 0; r < rows; ++r) { msaRowsH[r] = (int)((r * 13 + 5) % 32); pairedH[r] = (r < (size_t)128 * n) ? 1 : 0; }
  std::vector<float> bondsH(nn, 0.f), ordersH(nn, 0.f);
  if (bonds || chai) {
    const int ordVals[7] = {0, 1, 2, 3, 12, 16, 0};
    for (size_t ij = 0; ij < nn; ++ij) { bondsH[ij] = (ij % 29 == 0) ? 1.f : 0.f; ordersH[ij] = (float)ordVals[ij % 7]; }
  }
  g::af3::EmbedBatch eb{
    devI(riH), devI(tiH), devI(asymH), devI(entH), devI(symH),
    bonds ? devF(bondsH) : nullptr, bonds ? devF(ordersH) : nullptr,
    devI(msaRowsH), devF(gaussF(rows, 31, 1.f)), n, S
  };
  if (bonds && !chai) eb.pairedRow = devB(pairedH);
  if (chai) {
    eb.declaredBonds = devF(bondsH);
    eb.chaiMsa = devF(gaussF(rows * 41, 32, 0.5f));
    eb.firstPass = false;
  }

  g::real *tf = devF(gaussF((size_t)n * F, 41, 1.f)),
          *pp = devF(gaussF(nn * C, 42, 1.f)),
          *pss = devF(gaussF((size_t)n * Cs, 43, 1.f)),
          *ctP = devF(gaussF(nn * C, 44, 1.f)),
          *ctS = devF(gaussF((size_t)n * Cs, 45, 1.f)),
          *ctM = devF(gaussF(rows * Cm, 46, 1.f)),
          *ctD = devF(gaussF(nn * bins, 47, 1.f));
  g::real *pair, *single, *msa, *logits, *dtf, *dpp, *dps;
  GK(cudaMalloc(&pair, nn * C * sizeof(g::real)));
  GK(cudaMalloc(&single, (size_t)n * Cs * sizeof(g::real)));
  GK(cudaMalloc(&msa, rows * Cm * sizeof(g::real)));
  GK(cudaMalloc(&logits, nn * bins * sizeof(g::real)));
  GK(cudaMalloc(&dtf, (size_t)n * F * sizeof(g::real)));
  GK(cudaMalloc(&dpp, nn * C * sizeof(g::real)));
  GK(cudaMalloc(&dps, (size_t)n * Cs * sizeof(g::real)));

  cudaEvent_t e0, e1, e2;
  GK(cudaEventCreate(&e0)); GK(cudaEventCreate(&e1)); GK(cudaEventCreate(&e2));
  std::vector<float> tFwd, tBwd, tStep;
  size_t embedSavedBytes = 0;

  for (int it = 0; it < warmup + iters; ++it) {
    g::ARENA.reset();
    ps.zeroGrad();
    GK(cudaMemsetAsync(dtf, 0, (size_t)n * F * sizeof(g::real), g::STREAM));
    GK(cudaMemsetAsync(dpp, 0, nn * C * sizeof(g::real), g::STREAM));
    GK(cudaMemsetAsync(dps, 0, (size_t)n * Cs * sizeof(g::real), g::STREAM));

    GK(cudaEventRecord(e0, g::STREAM));
    auto es = g::af3::trunkEmbedForward(te, eb, tf, pp, pss, pair, single, msa);
    embedSavedBytes = g::ARENA.used;
    g::af3::distogramForward(dh, pair, n, logits);
    GK(cudaEventRecord(e1, g::STREAM));
    g::real* dp = g::cloneR(ctP, nn * C);
    g::af3::distogramBackward(dh, pair, n, ctD, dp);
    g::af3::trunkEmbedBackward(te, eb, es, tf, dp, ctS, ctM, dtf, dpp, dps);
    GK(cudaEventRecord(e2, g::STREAM));
    GK(cudaEventSynchronize(e2));

    if (it >= warmup) {
      float mf = 0, mb = 0, ms = 0;
      GK(cudaEventElapsedTime(&mf, e0, e1));
      GK(cudaEventElapsedTime(&mb, e1, e2));
      GK(cudaEventElapsedTime(&ms, e0, e2));
      tFwd.push_back(mf); tBwd.push_back(mb); tStep.push_back(ms);
    }
  }
  printf("mode=%s%s%s%s%s n=%d S=%d | median fwd=%.3f ms bwd=%.3f ms step=%.3f ms | saved=%.2f MiB\n",
         bf16 ? "bf16" : (tf32 ? "tf32" : "fp32"),
         bonds ? "+bonds" : "", fromSingle ? "+fromSingle" : "", chai ? "+chai" : "", det ? "+det" : "",
         n, S, median(tFwd), median(tBwd), median(tStep), (double)embedSavedBytes / (1024.0 * 1024.0));
  return 0;
}
