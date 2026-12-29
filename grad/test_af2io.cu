// AlphaFold 2's embedder and heads for training (grad/af2io.cuh), three ways:
//   1. float32 against af3-any-model's JAX dump (when af2/weights-model_1_ptm and af2/data-test59/oracle are on disk);
//   2. self-contained float32 exactness (against simple reference formulas and af2's extraEmbedK), BF16-vs-FP32 accuracy,
//      DETERMINISTIC bitwise repeatability, selective/full frozen-parameter invariance, and saved-arena verification;
//   3. -DGRAD_F64: backward against central differences across monomer & multimer relative encodings and edge cases.
//
//   nvcc -O2 -std=c++17 -arch=sm_90a -o grad/test-af2io grad/test_af2io.cu -lcublas -lcublasLt -ldl -lcurand
//   nvcc -O2 -std=c++17 -arch=sm_90a -DGRAD_F64 -o grad/test-af2io-f64 grad/test_af2io.cu -lcublas -lcublasLt -ldl -lcurand
#include <sys/stat.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifndef GRAD_F64
#include "../af3/src/common.cuh"
static inline const float* P(const std::string& name) { return W("w/" + name); }
__global__ void extraEmbedK(const int* __restrict__ codes, const float* __restrict__ hasDel,
                            const float* __restrict__ delVal, const float* __restrict__ w,
                            const float* __restrict__ b, float* __restrict__ out, size_t rows) {
  __shared__ float sw[25 * 64], sb[64];
  for (int i = threadIdx.x; i < 25 * 64; i += blockDim.x) sw[i] = w[i];
  if (threadIdx.x < 64) sb[threadIdx.x] = b[threadIdx.x];
  __syncthreads();
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * 64) return;
  const size_t r = t >> 6; const int c = (int)(t & 63);
  const int code = codes[r];
  float v = (code >= 0 && code < 23) ? sw[code * 64 + c] : 0.f;
  v += hasDel[r] * sw[23 * 64 + c] + delVal[r] * sw[24 * 64 + c];
  out[t] = v + sb[c];
}
#endif
#include "af2io.cuh"
#include "gradcheck.cuh"

namespace g = grad;

static bool pathExists(const std::string& p) {
  struct stat st {};
  return stat(p.c_str(), &st) == 0;
}
static g::real* devReal(const std::vector<double>& h) {
  std::vector<g::real> r(h.begin(), h.end());
  g::real* d;
  GK(cudaMalloc(&d, std::max<size_t>(r.size(), 1) * sizeof(g::real)));
  if (!r.empty()) GK(cudaMemcpy(d, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}
static g::real* devReal(const float* dev, size_t n) {
  std::vector<float> h(n);
  GK(cudaMemcpy(h.data(), dev, n * 4, cudaMemcpyDeviceToHost));
  return devReal(std::vector<double>(h.begin(), h.end()));
}
static std::vector<float> hostF(const float* d, size_t n) {
  std::vector<float> h(n);
  if (n) GK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
  return h;
}
static std::vector<double> gauss(size_t n, unsigned seed, double sd) {
  std::vector<double> v(n);
  unsigned long long x = seed * 2654435761ull + 1;
  for (auto& e : v) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const double u1 = ((x >> 11) + 0.5) / 9007199254740992.0;
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const double u2 = ((x >> 11) + 0.5) / 9007199254740992.0;
    e = sd * std::sqrt(-2 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  return v;
}
static int* devInt(const std::vector<int>& h) {
  int* d;
  GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * 4));
  if (!h.empty()) GK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
  return d;
}

#ifndef GRAD_F64
struct Acc { double e = 0, y = 0; };
static double rmsF(const std::vector<float>& a, const std::vector<float>& b, Acc* acc = nullptr) {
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

// Standalone baseline reference kernels to verify 0-defect FP32 forward & backward parity without external weights
__global__ void refPairRowsEmbedK(g::af2::EmbedInputs in, const float* left, const float* leftB, const float* right,
                                  const float* rightB, const float* dg, const float* dgB, const float* relW,
                                  const float* relB, const float* prevLn, float* pair, int Cz, bool multimer) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int L = in.L;
  if (t >= (size_t)L * L * Cz) return;
  const int c = (int)(t % Cz);
  const size_t ij = t / Cz;
  const int i = (int)(ij / L), j = (int)(ij % L);
  auto pb = [&](int r, int k) { int a = in.aatype[r] == 7 ? 1 : 3; return in.prevPos[((size_t)r * 37 + a) * 3 + k]; };
  float d2 = 0.f;
  for (int k = 0; k < 3; ++k) { const float d = pb(i, k) - pb(j, k); d2 += d * d; }
  int bin = -1;
  for (int b = 0; b < 15; ++b) {
    const float lo = 3.25f + (20.75f - 3.25f) * b / 14.f;
    const float hi = b + 1 < 15 ? (3.25f + (20.75f - 3.25f) * (b + 1) / 14.f) : 0.f;
    if (d2 > lo * lo && d2 < (b + 1 < 15 ? hi * hi : 1e8f)) bin = b;
  }
  const int off = in.ri[i] - in.ri[j], clipped = min(max(off + 32, 0), 64);
  const int r0 = in.asym[i] == in.asym[j] ? clipped : multimer ? 65 : in.asym[i] > in.asym[j] ? 64 : 0;
  int r1 = -1, r2 = -1;
  if (multimer) {
    const bool same = in.entity[i] == in.entity[j];
    if (same) r1 = 66;
    r2 = 67 + (same ? min(max(in.sym[i] - in.sym[j] + 2, 0), 4) : 5);
  }
  const int ai = g::af2::clipAa(in.aatype[i]), aj = g::af2::clipAa(in.aatype[j]);
  float v = left[ai * Cz + c] + leftB[c] + right[aj * Cz + c] + rightB[c];
  v += (bin >= 0 ? dg[bin * Cz + c] : 0.f) + dgB[c] + prevLn[t];
  v += relW[r0 * Cz + c] + (r1 >= 0 ? relW[r1 * Cz + c] : 0.f) + (r2 >= 0 ? relW[r2 * Cz + c] : 0.f) + relB[c];
  pair[t] = v;
}

struct StepSnap {
  std::vector<std::vector<float>> outs, grads;
};

static int runSyntheticCase(const char* title, int L, int N, int E, bool multimer, bool hasPae,
                            int C = 256, int Cz = 128, int Ce = 64, int F = 49, int Cs = 384,
                            int plddtH = 128, int plddtB = 50, int paeB = 64, int dgB = 64, int msaCl = 22) {
  int bad = 0;
  printf("%s\n", title);
  fflush(stdout);
  auto rep = [&](const char* what, double r, double bar) {
    printf("  %-62s %.2e%s\n", what, r, r > bar ? "  <-- ABOVE" : "");
    bad += !(r <= bar);
  };
  auto repBits = [&](const char* what, size_t nDiff) {
    printf("  %-62s %zu differing elements%s\n", what, nDiff, nDiff ? "  <-- MISMATCH" : "");
    bad += (nDiff != 0);
  };

  g::af2::Embedder e;
  e.C = C; e.Cz = Cz; e.Ce = Ce; e.F = F; e.multimer = multimer;
  g::af2::Heads h;
  h.Cm = C; h.Cz = Cz; h.Cs = Cs; h.plddtHidden = plddtH; h.plddtBins = plddtB;
  h.paeBins = paeB; h.dgBins = dgB; h.msaClasses = msaCl; h.hasPae = hasPae;
  g::Params ps;
  unsigned seed = 100 + L * 7 + (multimer ? 3 : 0) + (hasPae ? 1 : 0);
  auto initFn = [&](const std::string& nm, g::Param& p, size_t len) {
    g::allocParam(p, nm, len);
    ps.add(p);
    const bool scale = nm.find("/scale") != std::string::npos;
    const bool bias = nm.find("/bias") != std::string::npos || nm.find("/offset") != std::string::npos;
    auto v = gauss(len, ++seed, scale ? 0.05 : (bias ? 0.02 : 0.04));
    if (scale) for (auto& x : v) x += 1.0;
    std::vector<float> f(v.begin(), v.end());
    GK(cudaMemcpy(p.w, f.data(), len * 4, cudaMemcpyHostToDevice));
  };
  g::af2::forEachParam(e, initFn);
  g::af2::forEachParam(h, initFn);

  const size_t rows = (size_t)N * L, pairs = (size_t)L * L, er = (size_t)E * L;
  std::vector<int> aaH(L), riH(L), asymH(L), entH(L), symH(L), exH(er);
  for (int i = 0; i < L; ++i) {
    aaH[i] = (i == 1) ? -2 : (i == 2 ? 25 : (i % 7 == 0 ? 7 : (i * 11 + 3) % 21));
    riH[i] = i + (i >= L / 2 ? 20 : 0);
    asymH[i] = (i >= L / 2) ? 2 : 1;
    entH[i] = (i >= (3 * L) / 4) ? 2 : 1;
    symH[i] = (i >= L / 2 && i < (3 * L) / 4) ? 2 : 1;
  }
  for (size_t r = 0; r < er; ++r) {
    exH[r] = (r % 29 == 0) ? -1 : (r % 31 == 0 ? 23 : (r % 37 == 0 ? 99 : (int)(r * 13 + 5) % 23));
  }
  // Include exact boundary 4.50 A between residues 0 and 1, < 3.25 A, and broad 3.25-25 A distances
  auto posV = gauss((size_t)L * 111, 211 + L, 6.0);
  if (L >= 2) {
    const int a0 = aaH[0] == 7 ? 1 : 3, a1 = aaH[1] == 7 ? 1 : 3;
    posV[(0 * 37 + a0) * 3 + 0] = 0.0; posV[(0 * 37 + a0) * 3 + 1] = 0.0; posV[(0 * 37 + a0) * 3 + 2] = 0.0;
    posV[(1 * 37 + a1) * 3 + 0] = 4.5; posV[(1 * 37 + a1) * 3 + 1] = 0.0; posV[(1 * 37 + a1) * 3 + 2] = 0.0;
  }

  g::af2::EmbedInputs in{};
  in.L = L; in.N = N; in.E = E;
  in.msaFeat = devReal(gauss(rows * F, 201 + L, 1.0));
  in.aatype = devInt(aaH); in.ri = devInt(riH); in.asym = devInt(asymH); in.entity = devInt(entH); in.sym = devInt(symH);
  in.extraMsa = devInt(exH);
  in.hasDel = devReal(gauss(er, 202 + L, 0.5));
  in.delVal = devReal(gauss(er, 203 + L, 0.5));
  in.prevRow = devReal(gauss((size_t)L * C, 204 + L, 1.0));
  in.prevPair = devReal(gauss(pairs * Cz, 205 + L, 1.0));
  in.prevPos = devReal(posV);

  float *msa, *pair, *extra, *dmsa, *dpair, *dact;
  GK(cudaMalloc(&msa, rows * C * 4));
  GK(cudaMalloc(&pair, pairs * Cz * 4));
  GK(cudaMalloc(&extra, er * Ce * 4));
  GK(cudaMalloc(&dmsa, rows * C * 4));
  GK(cudaMalloc(&dpair, pairs * Cz * 4));
  GK(cudaMalloc(&dact, (size_t)L * Cs * 4));

  float *hMsaIn = devReal(gauss(rows * C, 220 + L, 1.0));
  float *hPairIn = devReal(gauss(pairs * Cz, 221 + L, 1.0));
  float *act = devReal(gauss((size_t)L * Cs, 222 + L, 1.0));

  float *ctMsa = devReal(gauss(rows * C, 230 + L, 1.0));
  float *ctPair = devReal(gauss(pairs * Cz, 231 + L, 1.0));
  float *ctExtra = devReal(gauss(er * Ce, 232 + L, 1.0));
  float *ctSingle = devReal(gauss((size_t)L * Cs, 233 + L, 1.0));
  float *ctPlddt = devReal(gauss((size_t)L * plddtB, 234 + L, 1.0));
  float *ctPae = hasPae ? devReal(gauss(pairs * paeB, 235 + L, 1.0)) : nullptr;
  float *ctDg = devReal(gauss(pairs * dgB, 236 + L, 1.0));
  float *ctMm = devReal(gauss(rows * msaCl, 237 + L, 1.0));
  float *ctRes = devReal(gauss((size_t)L * 37, 238 + L, 1.0));

  auto runOnce = [&](bool bf, bool det, bool collectGrads = true) {
    g::setBf16(bf);
    g::setDeterministic(det);
    ps.zeroGrad();
    g::ARENA.reset();
    GK(cudaMemcpyAsync(dmsa, ctMsa, rows * C * 4, cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemcpyAsync(dpair, ctPair, pairs * Cz * 4, cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaMemsetAsync(dact, 0, (size_t)L * Cs * 4, g::STREAM));

    auto es = g::af2::embedForward(e, in, msa, pair, extra);
    g::af2::HeadOut ho{};
    auto hs = g::af2::headsForward(h, hMsaIn, hPairIn, act, L, N, ho);
    if (es.prevRowLn || es.prevPairLn || es.extraFeat || hs.dgh) {
      fprintf(stderr, "persistent scratch leak in EmbedSave/HeadSave!\n");
      ++bad;
    }

    StepSnap sn;
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaGetLastError());
    sn.outs.push_back(hostF(msa, rows * C));
    sn.outs.push_back(hostF(pair, pairs * Cz));
    sn.outs.push_back(hostF(extra, er * Ce));
    sn.outs.push_back(hostF(ho.single, (size_t)L * Cs));
    sn.outs.push_back(hostF(ho.plddt, (size_t)L * plddtB));
    if (hasPae) sn.outs.push_back(hostF(ho.pae, pairs * paeB));
    sn.outs.push_back(hostF(ho.distogram, pairs * dgB));
    sn.outs.push_back(hostF(ho.maskedMsa, rows * msaCl));
    sn.outs.push_back(hostF(ho.resolved, (size_t)L * 37));

    g::af2::HeadOut hd{nullptr, ctPlddt, ctPae, ctDg, ctMm, ctRes};
    g::af2::headsBackward(h, hs, hMsaIn, hPairIn, act, L, N, hd, ctSingle, dmsa, dpair, dact);
    g::af2::embedBackward(e, in, es, dmsa, dpair, ctExtra);
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaGetLastError());

    sn.outs.push_back(hostF(dmsa, rows * C));
    sn.outs.push_back(hostF(dpair, pairs * Cz));
    sn.outs.push_back(hostF(dact, (size_t)L * Cs));
    if (collectGrads) for (auto* p : ps.all) sn.grads.push_back(hostF(p->g, p->n));
    return sn;
  };

  StepSnap fp = runOnce(false, false);

  // Verify FP32 pair + extra against standalone reference kernels when Ce == 64
  if (Ce == 64) {
    float *refEx = nullptr, *refPr = nullptr, *refPln = nullptr;
    GK(cudaMalloc(&refEx, er * 64 * 4));
    GK(cudaMalloc(&refPr, pairs * Cz * 4));
    GK(cudaMalloc(&refPln, pairs * Cz * 4));
    g::setBf16(false);
    g::ARENA.reset();
    g::lnForward(e.prevPair, in.prevPair, refPln, pairs);
    refPairRowsEmbedK<<<g::blocks(pairs * Cz), 256, 0, g::STREAM>>>(
        in, e.left.w, e.leftB.w, e.right.w, e.rightB.w, e.dg.w, e.dgB.w, e.relW.w, e.relB.w, refPln, refPr, Cz, multimer);
    extraEmbedK<<<g::blocks(er * 64), 256, 0, g::STREAM>>>(
        in.extraMsa, in.hasDel, in.delVal, e.extra.w.w, e.extra.b.w, refEx, er);
    GK(cudaStreamSynchronize(g::STREAM));
    rep("FP32 pair vs 15-loop reference kernel", rmsF(fp.outs[1], hostF(refPr, pairs * Cz)), 1e-6);
    rep("FP32 extra vs af2 port extraEmbedK", rmsF(fp.outs[2], hostF(refEx, er * 64)), 1e-6);
    cudaFree(refEx); cudaFree(refPr); cudaFree(refPln);
  }

  StepSnap bf1 = runOnce(true, false);
  const size_t nFwd = hasPae ? 9 : 8;
  std::vector<const char*> names = {"msa", "pair", "extra", "single", "pLDDT"};
  if (hasPae) names.push_back("PAE");
  names.push_back("distogram"); names.push_back("maskedMsa"); names.push_back("resolved");
  names.push_back("d msa"); names.push_back("d pair"); names.push_back("d act");
  for (size_t i = 0; i < fp.outs.size(); ++i) {
    const double bar = i < nFwd ? 1e-2 : (std::strcmp(names[i], "d act") == 0 ? 1e-1 : 3.5e-2);
    rep(names[i], rmsF(bf1.outs[i], fp.outs[i]), bar);
  }

  Acc all; size_t totalParams = 0;
  std::vector<Acc> per(ps.all.size());
  for (size_t i = 0; i < ps.all.size(); ++i) {
    rmsF(bf1.grads[i], fp.grads[i], &per[i]);
    all.e += per[i].e; all.y += per[i].y; totalParams += ps.all[i]->n;
  }
  rep("every parameter gradient", std::sqrt(all.e / (all.y + 1e-30)), 1e-2);
  double worst = 0; std::string wn;
  for (size_t i = 0; i < ps.all.size(); ++i) {
    const double r = std::sqrt(per[i].e / std::max(per[i].y, 1e-2 * ps.all[i]->n * all.y / std::max<size_t>(totalParams, 1)));
    if (r > worst) { worst = r; wn = ps.all[i]->name; }
  }
  char wbuf[192];
  snprintf(wbuf, sizeof wbuf, "worst tensor (%s)", wn.c_str());
  rep(wbuf, worst, 2.5e-2);

  // DETERMINISTIC bitwise repeatability in both FP32 and BF16
  for (bool bfMode : {false, true}) {
    StepSnap d1 = runOnce(bfMode, true);
    StepSnap d2 = runOnce(bfMode, true);
    size_t diff = 0;
    for (size_t i = 0; i < d1.outs.size(); ++i) diff += diffBits(d1.outs[i], d2.outs[i]);
    for (size_t i = 0; i < d1.grads.size(); ++i) diff += diffBits(d1.grads[i], d2.grads[i]);
    repBits(bfMode ? "BF16 DETERMINISTIC bitwise repeatability (all outs + grads)"
                   : "FP32 DETERMINISTIC bitwise repeatability (all outs + grads)", diff);

    if (bfMode) {
      // Selective partial freeze: freeze even-indexed then odd-indexed parameters across Embedder + Heads
      std::vector<float*> savedG;
      for (auto* p : ps.all) savedG.push_back(p->g);
      size_t pfDiff = 0;
      for (int parity = 0; parity < 2; ++parity) {
        for (size_t i = 0; i < ps.all.size(); ++i) ps.all[i]->g = savedG[i];
        ps.zeroGrad();
        for (size_t i = 0; i < ps.all.size(); ++i) if ((int)(i % 2) == parity) ps.all[i]->g = nullptr;
        g::setBf16(true); g::setDeterministic(true); g::ARENA.reset();
        GK(cudaMemcpyAsync(dmsa, ctMsa, rows * C * 4, cudaMemcpyDeviceToDevice, g::STREAM));
        GK(cudaMemcpyAsync(dpair, ctPair, pairs * Cz * 4, cudaMemcpyDeviceToDevice, g::STREAM));
        GK(cudaMemsetAsync(dact, 0, (size_t)L * Cs * 4, g::STREAM));
        auto esP = g::af2::embedForward(e, in, msa, pair, extra);
        g::af2::HeadOut hoP{};
        auto hsP = g::af2::headsForward(h, hMsaIn, hPairIn, act, L, N, hoP);
        g::af2::HeadOut hdP{nullptr, ctPlddt, ctPae, ctDg, ctMm, ctRes};
        g::af2::headsBackward(h, hsP, hMsaIn, hPairIn, act, L, N, hdP, ctSingle, dmsa, dpair, dact);
        g::af2::embedBackward(e, in, esP, dmsa, dpair, ctExtra);
        GK(cudaStreamSynchronize(g::STREAM));
        GK(cudaGetLastError());
        for (size_t i = 0; i < ps.all.size(); ++i) {
          ps.all[i]->g = savedG[i];
          auto gv = hostF(ps.all[i]->g, ps.all[i]->n);
          if ((int)(i % 2) == parity) {
            for (float x : gv) pfDiff += (x != 0.f);
          } else {
            pfDiff += diffBits(gv, d1.grads[i]);
          }
        }
      }
      repBits("BF16 partial-freeze (even/odd subsets) 0 writes & bitwise match", pfDiff);

      // Full freezeParams (frees every p->g and sets p->g = nullptr)
      g::freezeParams(ps);
      StepSnap fz = runOnce(true, true, false);
      size_t fzDiff = 0;
      for (size_t i = 0; i < d1.outs.size(); ++i) fzDiff += diffBits(fz.outs[i], d1.outs[i]);
      repBits("BF16 freezeParams (all outputs + input grads bitwise match)", fzDiff);
    }
  }
  g::setDeterministic(false);
  g::setBf16(false);

  for (const float* p : {in.msaFeat, in.hasDel, in.delVal, in.prevRow, in.prevPair, in.prevPos})
    GK(cudaFree(const_cast<float*>(p)));
  for (const int* p : {in.aatype, in.ri, in.asym, in.entity, in.sym, in.extraMsa})
    GK(cudaFree(const_cast<int*>(p)));
  for (float* p : {msa, pair, extra, dmsa, dpair, dact, hMsaIn, hPairIn, act, ctMsa, ctPair, ctExtra, ctSingle, ctPlddt, ctDg, ctMm, ctRes})
    GK(cudaFree(p));
  if (ctPae) GK(cudaFree(ctPae));
  for (auto* p : ps.all) { GK(cudaFree(p->w)); if (p->g) GK(cudaFree(p->g)); }
  return bad;
}

static int checkArenaReduction() {
  int bad = 0;
  const int L = 384, N = 64, E = 1024;
  const size_t rows = (size_t)N * L, pairs = (size_t)L * L, er = (size_t)E * L;
  g::af2::Embedder e;
  g::af2::Heads h;
  g::Params ps;
  auto initFn = [&](const std::string& nm, g::Param& p, size_t len) {
    g::allocParam(p, nm, len); ps.add(p);
    GK(cudaMemset(p.w, 0, len * 4));
  };
  g::af2::forEachParam(e, initFn);
  g::af2::forEachParam(h, initFn);
  g::af2::EmbedInputs in{};
  in.L = L; in.N = N; in.E = E;
  float *msaF, *hdF, *dvF, *prF, *ppF, *posF, *msa, *pair, *extra, *act;
  int *aaI, *exI;
  GK(cudaMalloc(&msaF, rows * e.F * 4)); GK(cudaMemset(msaF, 0, rows * e.F * 4));
  GK(cudaMalloc(&hdF, er * 4)); GK(cudaMemset(hdF, 0, er * 4));
  GK(cudaMalloc(&dvF, er * 4)); GK(cudaMemset(dvF, 0, er * 4));
  GK(cudaMalloc(&prF, (size_t)L * e.C * 4)); GK(cudaMemset(prF, 0, (size_t)L * e.C * 4));
  GK(cudaMalloc(&ppF, pairs * e.Cz * 4)); GK(cudaMemset(ppF, 0, pairs * e.Cz * 4));
  GK(cudaMalloc(&posF, (size_t)L * 111 * 4)); GK(cudaMemset(posF, 0, (size_t)L * 111 * 4));
  GK(cudaMalloc(&aaI, L * 4)); GK(cudaMemset(aaI, 0, L * 4));
  GK(cudaMalloc(&exI, er * 4)); GK(cudaMemset(exI, 0, er * 4));
  GK(cudaMalloc(&msa, rows * e.C * 4));
  GK(cudaMalloc(&pair, pairs * e.Cz * 4));
  GK(cudaMalloc(&extra, er * e.Ce * 4));
  GK(cudaMalloc(&act, (size_t)L * h.Cs * 4)); GK(cudaMemset(act, 0, (size_t)L * h.Cs * 4));
  in.msaFeat = msaF; in.aatype = aaI; in.ri = aaI; in.asym = aaI; in.entity = aaI; in.sym = aaI;
  in.extraMsa = exI; in.hasDel = hdF; in.delVal = dvF; in.prevRow = prF; in.prevPair = ppF; in.prevPos = posF;

  g::setBf16(true);
  g::ARENA.reset();
  auto es = g::af2::embedForward(e, in, msa, pair, extra);
  GK(cudaStreamSynchronize(g::STREAM));
  GK(cudaGetLastError());
  const size_t embedPersistentBytes = g::ARENA.used;
  const double embedMiB = (double)embedPersistentBytes / (1024.0 * 1024.0);
  printf("AF2 EmbedSave persistent arena at L=384, E=1024: %.2f MiB (baseline was ~110.2 MiB; ~268 MiB at E=5120)\n", embedMiB);
  if (!(embedMiB < 2.0) || es.extraFeat || es.prevPairLn || es.prevRowLn) {
    printf("  <-- UNEXPECTED PERSISTENT EMBED ARENA\n");
    ++bad;
  }
  g::setBf16(false);
  for (float* p : {msaF, hdF, dvF, prF, ppF, posF, msa, pair, extra, act}) GK(cudaFree(p));
  GK(cudaFree(aaI)); GK(cudaFree(exI));
  for (auto* p : ps.all) { GK(cudaFree(p->w)); if (p->g) GK(cudaFree(p->g)); }
  return bad;
}

// Check gradient values too. Fixed-point overflow and underflow both repeat bit-for-bit.
static int checkEmbedEdgeCases() {
  int bad = 0;
  auto check = [&](const char* name, const float* p, float want, float tol = 0.f) {
    const float got = hostF(p, 1)[0];
    if (!(std::fabs(got - want) <= tol)) {
      printf("FAIL %s got %.9g expected %.9g\n", name, got, want);
      ++bad;
    }
  };
  g::af2::Embedder e;
  e.C = e.Cz = 128; e.Ce = 64; e.F = 8;
  g::Params ps;
  g::af2::forEachParam(e, [&](const std::string& name, g::Param& p, size_t n) {
    g::allocParam(p, name, n);
    GK(cudaMemset(p.w, 0, n * sizeof(float)));
    ps.add(p);
  });
  e.oneD.trans = e.extra.trans = true;
  e.prevRow.saveBf = e.prevPair.saveBf = true;
  const float one = 1.f, sentinel = 26.f;
  GK(cudaMemcpy(e.extra.w.w + 26, &sentinel, sizeof(float), cudaMemcpyHostToDevice));
  GK(cudaMemcpy(e.oneD.w.w + 22, &sentinel, sizeof(float), cudaMemcpyHostToDevice));
  constexpr int E = 7680;
  int* codes = devInt(std::vector<int>(E, 1));
  std::vector<float> grad((size_t)E * e.Ce, 0.f);
  for (int r = 0; r < E; ++r) {
    grad[r * e.Ce] = 1280.f;
    grad[r * e.Ce + 1] = -0x1p-42f;
  }
  g::ARENA.reset();
  g::setBf16(true);
  g::setDeterministic(true);
  g::af2::EmbedInputs in{};
  in.L = in.N = 1; in.E = E;
  in.aatype = in.ri = in.asym = in.entity = in.sym = in.extraMsa = codes;
  in.prevPos = g::ARENA.zeros(111);
  in.msaFeat = g::ARENA.zeros(e.F);
  in.hasDel = g::ARENA.zeros(E);
  in.delVal = g::ARENA.zeros(E);
  float *prevRow = g::ARENA.get(128), *prevPair = g::ARENA.get(128);
  in.prevRow = prevRow; in.prevPair = prevPair;
  float *msa = g::ARENA.get(128), *pair = g::ARENA.get(128);
  float *extra = g::ARENA.get(grad.size()), *dextra = g::ARENA.get(grad.size());
  float *dmsa = g::ARENA.zeros(128), *dpair = g::ARENA.zeros(128);
  std::vector<float> input(128);
  for (int i = 0; i < 128; ++i) input[i] = i % 2 ? -1.f : 1.f;
  auto copy = [](float* d, const float* h, size_t n) {
    GK(cudaMemcpyAsync(d, h, n * sizeof(float), cudaMemcpyHostToDevice, g::STREAM));
  };
  copy(prevPair, input.data(), 128); copy(prevRow, input.data(), 128);
  copy(dmsa, &one, 1); copy(dpair, &one, 1); copy(dextra, grad.data(), grad.size());
  auto s = g::af2::embedForward(e, in, msa, pair, extra);
  GK(cudaMemsetAsync(prevRow, 0, 128 * sizeof(float), g::STREAM));
  GK(cudaMemsetAsync(prevPair, 0, 128 * sizeof(float), g::STREAM));
  g::af2::embedBackward(e, in, s, dmsa, dpair, dextra);
  GK(cudaStreamSynchronize(g::STREAM));
  check("saved row dscale", e.prevRow.g.g, 0.999995f, 2e-6f);
  check("saved pair dscale", e.prevPair.g.g, 0.999995f, 2e-6f);
  check("oneD transposed forward", msa + 1, sentinel);
  check("oneD transposed dW", e.oneD.w.g + 1, 1.f);
  check("extra transposed forward", extra + 1, sentinel);
  check("extra transposed dW large", e.extra.w.g + 1, 9830400.f);
  check("extra transposed dW tiny", e.extra.w.g + 26, -0x1p-42f * E);
  check("extra db large", e.extra.b.g, 9830400.f);
  check("extra db tiny", e.extra.b.g + 1, -0x1p-42f * E);

  // Normalize first. Multiplying 2^72 by 2^58 before applying rstd overflows float.
  g::setBf16(false);
  g::setDeterministic(false);
  ps.zeroGrad();
  for (float& x : input) x *= 0x1p58f;
  const float large = 0x1p72f;
  copy(prevPair, input.data(), 128);
  copy(dpair, &large, 1);
  in.E = 0;
  auto f = g::af2::embedForward(e, in, msa, pair, nullptr);
  g::af2::embedBackward(e, in, f, nullptr, dpair, nullptr);
  GK(cudaStreamSynchronize(g::STREAM));
  check("finite normalized dscale", e.prevPair.g.g, large, 2e-6f * large);
  GK(cudaGetLastError());
  for (auto* p : ps.all) { GK(cudaFree(p->w)); GK(cudaFree(p->g)); }
  GK(cudaFree(codes));
  g::ARENA.reset();
  return bad;
}
#endif

int main(int argc, char** argv) {
  int failed = 0;
  std::string weights = "af2/weights-model_1_ptm", input = "af2/data-test59";
  bool requireOracle = false;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--weights=", 10)) weights = argv[i] + 10;
    else if (!strncmp(argv[i], "--input=", 8)) input = argv[i] + 8;
    else if (!strcmp(argv[i], "--require-oracle")) requireOracle = true;
  }
#ifndef GRAD_F64
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  g::STREAM = STREAM;
#endif
  g::init();
#ifndef GRAD_F64
  if (pathExists(weights) && pathExists(input) && pathExists(input + "/oracle")) {
    M.load(weights);
    M.load(input);
    grad::requireLinearPositions(M, "test_af2io");
    M.load(input + "/oracle");
    const int L = (int)M.len("aatype"), N = (int)(M.len("f0/msa_mask") / L), E = (int)(M.len("f0/extra_msa_mask") / L);
    g::af2::Embedder e; e.multimer = M.flag("meta/multimer");
    g::af2::Heads h;
    g::Params ps;
    auto load = [&](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len); ps.add(p);
      if (M.len("w/" + nm) != len) { fprintf(stderr, "%s: %zu, %zu expected\n", nm.c_str(), M.len("w/" + nm), len); exit(1); }
      GK(cudaMemcpy(p.w, P(nm), len * 4, cudaMemcpyDeviceToDevice));
    };
    g::af2::forEachParam(e, load);
    g::af2::forEachParam(h, load);
    const size_t pairs = (size_t)L * L;
    g::af2::EmbedInputs in{};
    in.L = L; in.N = N; in.E = E;
    in.msaFeat = devReal(W("f0/msa_feat"), M.len("f0/msa_feat")); in.aatype = Idev("aatype");
    in.ri = Idev("residue_index"); in.asym = Idev("asym_id"); in.entity = Idev("entity_id"); in.sym = Idev("sym_id");
    in.extraMsa = Idev("f0/extra_msa"); in.hasDel = devReal(W("f0/extra_has_deletion"), (size_t)E * L);
    in.delVal = devReal(W("f0/extra_deletion_value"), (size_t)E * L);
    in.prevRow = devReal(std::vector<double>((size_t)L * 256, 0)); in.prevPair = devReal(std::vector<double>(pairs * 128, 0));
    in.prevPos = devReal(std::vector<double>((size_t)L * 111, 0));
    g::real *msa, *pair, *extra;
    GK(cudaMalloc(&msa, (size_t)N * L * 256 * 4)); GK(cudaMalloc(&pair, pairs * 128 * 4)); GK(cudaMalloc(&extra, (size_t)E * L * 64 * 4));
    g::ARENA.reset();
    g::af2::embedForward(e, in, msa, pair, extra);
    float* refExtra; GK(cudaMalloc(&refExtra, (size_t)E * L * 64 * 4));
    extraEmbedK<<<blocks((size_t)E * L * 64), 256, 0, STREAM>>>(Idev("f0/extra_msa"), W("f0/extra_has_deletion"), W("f0/extra_deletion_value"),
        P("evoformer/extra_msa_activations/weights"), P("evoformer/extra_msa_activations/bias"), refExtra, (size_t)E * L);
    g::real *fMsa = devReal(W("o/full/msa"), (size_t)N * L * 256), *fPair = devReal(W("o/full/pair"), pairs * 128),
            *fAct = devReal(W("o/full/structure_act"), (size_t)L * 384);
    g::af2::HeadOut o{};
    g::af2::headsForward(h, fMsa, fPair, fAct, L, N, o);
    CK(cudaStreamSynchronize(STREAM));
    auto cmp = [&](const char* what, const g::real* mine, const float* ref, size_t n) {
      auto a = g::host(mine, n); auto b = hostF(ref, n);
      double er = g::relRms(a, b), rms = 0, diff = 0;
      for (size_t i = 0; i < n; ++i) { rms += (double)b[i] * b[i]; diff = std::max(diff, std::fabs((double)a[i] - b[i])); }
      printf("  %-34s %.3e  (rms %.3e over %zu, max |diff| %.2e)\n", what, er, std::sqrt(rms / n), n, diff);
      if (!(rms > 0)) { printf("  <-- THE REFERENCE IS ZERO\n"); ++failed; }
      if (!(er < 1e-4)) { printf("  <-- ABOVE 1e-4\n"); ++failed; }
    };
    printf("AF2 embedder and heads (%s), %d residues, %d MSA rows, %d extra; against af3-any-model's JAX (%s/oracle)\n",
           weights.c_str(), L, N, E, input.c_str());
    cmp("embedded msa", msa, W("o/embed/msa"), (size_t)N * L * 256);
    cmp("embedded pair", pair, W("o/embed/pair"), pairs * 128);
    cmp("extra msa (the port's kernel)", extra, refExtra, (size_t)E * L * 64);
    cmp("single (msa row 0)", o.single, W("o/full/single"), (size_t)L * 384);
    cmp("pLDDT logits", o.plddt, W("o/full/plddt_logits"), (size_t)L * 50);
    cmp("PAE logits", o.pae, W("o/full/pae_logits"), pairs * 64);
    cmp("distogram logits", o.distogram, W("o/full/distogram_logits"), pairs * 64);
    cmp("masked MSA logits", o.maskedMsa, W("o/full/masked_msa_logits"), (size_t)N * L * 22);
  } else if (requireOracle) {
    fprintf(stderr, "FAIL missing oracle dumps: %s / %s\n", weights.c_str(), input.c_str());
    return 1;
  } else {
    printf("(Optional JAX oracle dump %s not on disk; running self-contained FP32/BF16/Determinism/Frozen/Arena suite)\n",
           weights.c_str());
  }

  failed += runSyntheticCase("AF2 Embedder + Heads Monomer (L=64, N=64, E=256, C=256, Cz=128, Ce=64)", 64, 64, 256, false, true);
  failed += runSyntheticCase("AF2 Embedder + Heads Multimer (L=64, N=64, E=256, C=256, Cz=128, Ce=64)", 64, 64, 256, true, true);
  failed += runSyntheticCase("AF2 Embedder + Heads No-PAE Odd/Unaligned (L=37, N=19, E=53, C=44, Cz=28, Ce=20)",
                             37, 19, 53, false, false, 44, 28, 20, 49, 52, 28, 17, 16, 18, 13);
  failed += checkEmbedEdgeCases();
  failed += checkArenaReduction();
#else
  for (bool multimer : {false, true}) {
    for (bool hasPae : {true, false}) {
      if (!multimer && !hasPae) {
        // Test monomer without PAE as well; skip duplicate multimer without PAE to keep runtime brisk
      } else if (multimer && !hasPae) continue;
      const int L = 6, N = 3, E = 4;
      g::af2::Embedder e; e.C = 8; e.Cz = 6; e.Ce = 4; e.F = 5; e.multimer = multimer;
      g::af2::Heads h; h.Cm = 8; h.Cz = 6; h.Cs = 10; h.msaClasses = 5; h.dgBins = 7; h.paeBins = 4; h.plddtBins = 5; h.plddtHidden = 6;
      h.hasPae = hasPae;
      g::Params ps;
      auto alloc = [&](const std::string& nm, g::Param& p, size_t len) { g::allocParam(p, nm, len); ps.add(p); };
      g::af2::forEachParam(e, alloc);
      g::af2::forEachParam(h, alloc);
      unsigned k = 3;
      for (auto* p : ps.all) {
        bool scale = p->name.find("/scale") != std::string::npos;
        auto v = gauss(p->n, ++k, scale ? 0.1 : 0.3);
        if (scale) for (auto& x : v) x += 1;
        std::vector<g::real> r(v.begin(), v.end());
        GK(cudaMemcpy(p->w, r.data(), p->n * sizeof(g::real), cudaMemcpyHostToDevice));
      }
      const size_t pairs = (size_t)L * L;
      g::af2::EmbedInputs in{};
      in.L = L; in.N = N; in.E = E;
      in.msaFeat = devReal(gauss((size_t)N * L * e.F, 41, 1));
      in.aatype = devInt({-1, 7, 3, 25, 7, 12});
      in.ri = devInt({0, 1, 2, 10, 11, 12}); in.asym = devInt({1, 1, 1, 2, 2, 2});
      in.entity = devInt({1, 1, 1, 1, 1, 1}); in.sym = devInt({1, 1, 1, 2, 2, 2});
      in.extraMsa = devInt({0, -1, 22, 5, 23, 7, 2, 2, 9, 21, 4, 99, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
      in.hasDel = devReal(gauss((size_t)E * L, 42, 1)); in.delVal = devReal(gauss((size_t)E * L, 43, 1));
      in.prevRow = devReal(gauss((size_t)L * e.C, 44, 1)); in.prevPair = devReal(gauss(pairs * e.Cz, 45, 1));
      in.prevPos = devReal(gauss((size_t)L * 111, 46, 6));
      g::real *msa, *pair, *extra, *act;
      GK(cudaMalloc(&msa, (size_t)N * L * e.C * sizeof(g::real))); GK(cudaMalloc(&pair, pairs * e.Cz * sizeof(g::real)));
      GK(cudaMalloc(&extra, (size_t)E * L * e.Ce * sizeof(g::real)));
      act = devReal(gauss((size_t)L * h.Cs, 47, 1));
      g::real *ctMsa = devReal(gauss((size_t)N * L * e.C, 51, 1)), *ctPair = devReal(gauss(pairs * e.Cz, 52, 1)),
              *ctExtra = devReal(gauss((size_t)E * L * e.Ce, 53, 1));
      g::real *ctS = devReal(gauss((size_t)L * h.Cs, 61, 1)), *ctPl = devReal(gauss((size_t)L * h.plddtBins, 62, 1)),
              *ctPae = hasPae ? devReal(gauss(pairs * h.paeBins, 63, 1)) : nullptr, *ctDg = devReal(gauss(pairs * h.dgBins, 64, 1)),
              *ctMm = devReal(gauss((size_t)N * L * h.msaClasses, 65, 1)), *ctRes = devReal(gauss((size_t)L * 37, 66, 1));
      g::real *oS, *oPl, *oPae = nullptr, *oDg, *oMm, *oRes;
      for (auto pp : {std::make_pair(&oS, (size_t)L * h.Cs), std::make_pair(&oPl, (size_t)L * h.plddtBins),
                      std::make_pair(&oDg, pairs * h.dgBins), std::make_pair(&oMm, (size_t)N * L * h.msaClasses),
                      std::make_pair(&oRes, (size_t)L * 37)})
        GK(cudaMalloc(pp.first, pp.second * sizeof(g::real)));
      if (hasPae) GK(cudaMalloc(&oPae, pairs * h.paeBins * sizeof(g::real)));
      auto fwd = [&] {
        g::ARENA.reset();
        g::af2::embedForward(e, in, msa, pair, extra);
        g::af2::HeadOut o{};
        g::af2::headsForward(h, msa, pair, act, L, N, o);
        auto cp = [&](g::real* d, const g::real* s, size_t n) { GK(cudaMemcpyAsync(d, s, n * sizeof(g::real), cudaMemcpyDeviceToDevice, g::STREAM)); };
        cp(oS, o.single, (size_t)L * h.Cs); cp(oPl, o.plddt, (size_t)L * h.plddtBins);
        if (hasPae) cp(oPae, o.pae, pairs * h.paeBins);
        cp(oDg, o.distogram, pairs * h.dgBins); cp(oMm, o.maskedMsa, (size_t)N * L * h.msaClasses); cp(oRes, o.resolved, (size_t)L * 37);
      };
      ps.zeroGrad();
      g::ARENA.reset();
      auto es = g::af2::embedForward(e, in, msa, pair, extra);
      g::af2::HeadOut o{};
      auto hs = g::af2::headsForward(h, msa, pair, act, L, N, o);
      g::real *dmsa = g::cloneR(ctMsa, (size_t)N * L * e.C), *dpair = g::cloneR(ctPair, pairs * e.Cz), *dact = g::ARENA.zeros((size_t)L * h.Cs);
      g::af2::HeadOut d{nullptr, ctPl, ctPae, ctDg, ctMm, ctRes};
      g::af2::headsBackward(h, hs, msa, pair, act, L, N, d, ctS, dmsa, dpair, dact);
      g::af2::embedBackward(e, in, es, dmsa, dpair, ctExtra);
      g::GradCheck gc;
      gc.add("in/act", act, dact, (size_t)L * h.Cs);
      for (auto* p : ps.all) gc.add(*p);
      gc.output(msa, ctMsa, (size_t)N * L * e.C);
      gc.output(pair, ctPair, pairs * e.Cz);
      gc.output(extra, ctExtra, (size_t)E * L * e.Ce);
      gc.output(oS, ctS, (size_t)L * h.Cs);
      gc.output(oPl, ctPl, (size_t)L * h.plddtBins);
      if (hasPae) gc.output(oPae, ctPae, pairs * h.paeBins);
      gc.output(oDg, ctDg, pairs * h.dgBins);
      gc.output(oMm, ctMm, (size_t)N * L * h.msaClasses);
      gc.output(oRes, ctRes, (size_t)L * 37);
      printf("AF2 embedder and heads (small, random; %s relative encoding, hasPae=%d):\n",
             multimer ? "multimer" : "monomer", (int)hasPae);
      failed += gc.run(fwd);
    }
  }
#endif
  printf("%s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}
