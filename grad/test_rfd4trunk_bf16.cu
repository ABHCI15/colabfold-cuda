// BF16 accuracy, bitwise determinism, frozen-weight invariance, and benchmark harness for RFD4-Proteina's
// autoencoder (grad/rfd4ae.cuh) and trunk (grad/rfd4trunk.cuh).
//
//   nvcc -O2 -std=c++17 -arch=sm_90a grad/test_rfd4trunk_bf16.cu -lcublas -lcublasLt -ldl -lcurand -o test_rfd4trunk_bf16
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "cli.h"
#include "rfd4ae.cuh"
#include "rfd4trunk.cuh"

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
static std::vector<float> hostv(const float* d, size_t n) {
  std::vector<float> h(n);
  if (n) GK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
  return h;
}

struct Init {
  g::Params ps;
  unsigned seed = 29;
  std::function<void(const std::string&, g::Param&, size_t)> fn(double wSd = 0.04) {
    return [this, wSd](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len);
      ps.add(p);
      const bool isNormW = (nm.find("norm") != std::string::npos || nm.find("ln_out") != std::string::npos ||
                            nm.find(".0.weight") != std::string::npos) &&
                           nm.find("to_gamma") == std::string::npos &&
                           nm.find("to_adaln_zero_gamma") == std::string::npos &&
                           nm.find("swish_linear") == std::string::npos &&
                           nm.find(".bias") == std::string::npos;
      std::vector<double> h;
      if (isNormW) {
        h = gaussH(len, ++seed, 0.05);
        for (auto& v : h) v += 1.0;
      } else if (nm.find(".bias") != std::string::npos) {
        h = gaussH(len, ++seed, 0.02);
      } else {
        h = gaussH(len, ++seed, wSd);
      }
      std::vector<float> r(h.begin(), h.end());
      GK(cudaMemcpy(p.w, r.data(), len * sizeof(float), cudaMemcpyHostToDevice));
    };
  }
};

struct Acc { double e = 0, y = 0; };
static double rms(const std::vector<float>& a, const std::vector<float>& b, Acc* acc = nullptr) {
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

static int fails = 0;
static void report(const char* what, double r, double bar) {
  printf("  %-64s %.2e%s\n", what, r, r > bar ? "  <-- ABOVE" : "");
  fails += !(r <= bar);
}
static void reportBits(const char* what, size_t bad) {
  printf("  %-64s %zu differing elements%s\n", what, bad, bad ? "  <-- MISMATCH" : "");
  fails += (bad != 0);
}

struct Run { std::vector<std::vector<float>> out, grads; };
static void compareRuns(const Run& fp, const Run& bf1, const Run& bf2,
                        const std::vector<g::Param*>& ps, const std::vector<const char*>& outNames,
                        size_t nFwdOuts, double outBar, double inBar, double allGradBar, double tensorBar) {
  for (size_t i = 0; i < fp.out.size(); ++i)
    report(outNames[i], rms(bf1.out[i], fp.out[i]), i < nFwdOuts ? outBar : inBar);
  Acc all; size_t count = 0;
  std::vector<Acc> per(ps.size());
  for (size_t i = 0; i < ps.size(); ++i) {
    rms(bf1.grads[i], fp.grads[i], &per[i]);
    all.e += per[i].e; all.y += per[i].y; count += ps[i]->n;
  }
  report("every parameter gradient", std::sqrt(all.e / (all.y + 1e-30)), allGradBar);
  double worst = 0; std::string wn;
  for (size_t i = 0; i < ps.size(); ++i) {
    const double r = std::sqrt(per[i].e / std::max(per[i].y, 1e-2 * ps[i]->n * all.y / std::max<size_t>(count, 1)));
    if (r > worst) { worst = r; wn = ps[i]->name; }
  }
  char buf[192];
  snprintf(buf, sizeof buf, "worst tensor (%s)", wn.c_str());
  report(buf, worst, tensorBar);
  double selfOut = 0, selfGrad = 0;
  for (size_t i = 0; i < bf1.out.size(); ++i) selfOut = std::max(selfOut, rms(bf1.out[i], bf2.out[i]));
  for (size_t i = 0; i < bf1.grads.size(); ++i) selfGrad = std::max(selfGrad, rms(bf1.grads[i], bf2.grads[i]));
  printf("  bf16 twice (non-det): max out/d_in %.2e, max param grad %.2e\n", selfOut, selfGrad);
}

static void checkAeDecoder(int n, int D, int C, int H, int nlayers, const char* title) {
  printf("%s\n", title);
  fflush(stdout);
  const int pad = 4, latent = 32, nTypes = 147, types = 7;
  g::rfd4p::AeStack a;
  a.D = D; a.C = C; a.H = H; a.nlayers = nlayers; a.fdim = 3 + latent + 32 + nTypes;
  Init in; in.seed = 31 + D;
  auto fn = in.fn(0.04);
  g::rfd4p::aeStackParams(a, "autoencoder.decoder",
                          {{"logit_linear", nTypes}, {"struct_linear", 111}, {"atom_presence_linear", 37}}, fn);
  g::Param typeEmb, seqEmb;
  fn("typeEmb", typeEmb, (size_t)types * 32);
  fn("seqEmb", seqEmb, (size_t)nTypes * nTypes);

  std::vector<double> mH(n, 1.0);
  for (int i = n - pad; i < n; ++i) mH[i] = 0.0;
  std::vector<int> ttH(n), seqH(n);
  for (int i = 0; i < n; ++i) { ttH[i] = (i * 5 + 1) % types; seqH[i] = i % 9 == 0 ? 0 : ((i * 13 + 3) % nTypes); }
  float *ca = devF(gaussH((size_t)n * 3, 101, 1.0)), *z = devF(gaussH((size_t)n * latent, 102, 1.0)), *mk = devF(mH);
  int *tt = devI(ttH), *seq = devI(seqH);
  auto maskCot = [&](std::vector<double> v, int per) {
    for (int i = n - pad; i < n; ++i) for (int c = 0; c < per; ++c) v[(size_t)i * per + c] = 0.0;
    return v;
  };
  float *ct0 = devF(maskCot(gaussH((size_t)n * nTypes, 103, 1.0), nTypes));
  float *ct1 = devF(maskCot(gaussH((size_t)n * 111, 104, 1.0), 111));
  float *ct2 = devF(maskCot(gaussH((size_t)n * 37, 105, 1.0), 37));
  float* dz = nullptr;
  GK(cudaMalloc(&dz, (size_t)n * latent * sizeof(float)));

  auto runOnce = [&](bool bf, bool det, bool collectGrads = true) {
    g::setBf16(bf);
    g::setDeterministic(det);
    in.ps.zeroGrad();
    g::ARENA.reset();
    GK(cudaMemsetAsync(dz, 0, (size_t)n * latent * sizeof(float), g::STREAM));
    float* feats = g::ARENA.get((size_t)n * a.fdim);
    g::rfd4p::decFeatsK<<<g::blocks((size_t)n * a.fdim), 256, 0, g::STREAM>>>(
        ca, z, tt, seq, typeEmb.w, seqEmb.w, mk, feats, n, latent, nTypes, a.fdim);
    auto r = g::rfd4p::aeStackForward(a, feats, mk, n);
    float* df = g::ARENA.get((size_t)n * a.fdim);
    g::rfd4p::aeStackBackward(a, r, feats, mk, n, {ct0, ct1, ct2}, df);
    {
      g::Scratch sc;
      g::FxScope fx({{typeEmb.g, typeEmb.n}, {seqEmb.g, seqEmb.n}});
      g::rfd4p::decFeatsBwdK<<<g::blocks((size_t)n * a.fdim), 256, 0, g::STREAM>>>(
          df, tt, seq, mk, dz, typeEmb.g, seqEmb.g, n, latent, nTypes, a.fdim);
    }
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaGetLastError());
    Run res;
    res.out = {hostv(r.out[0], (size_t)n * nTypes), hostv(r.out[1], (size_t)n * 111),
               hostv(r.out[2], (size_t)n * 37), hostv(dz, (size_t)n * latent)};
    if (collectGrads) for (auto* p : in.ps.all) res.grads.push_back(hostv(p->g, p->n));
    return res;
  };

  Run fp = runOnce(false, false);
  Run bf1 = runOnce(true, false);
  Run bf2 = runOnce(true, false);
  compareRuns(fp, bf1, bf2, in.ps.all, {"logits (147)", "coords (111)", "presence (37)", "d latent"},
              3, 1e-2, 3.5e-2, 1e-2, 2.5e-2);

  Run det1 = runOnce(true, true);
  Run det2 = runOnce(true, true);
  size_t badDet = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badDet += diffBits(det1.out[i], det2.out[i]);
  for (size_t i = 0; i < det1.grads.size(); ++i) badDet += diffBits(det1.grads[i], det2.grads[i]);
  reportBits("BF16 deterministic run-to-run (outputs + d_latent + all grads)", badDet);

  // Partial freeze (qkv + typeEmb frozen, g + seqEmb active)
  float *sqkv = a.layers[0].qkv.w.g, *styp = typeEmb.g;
  a.layers[0].qkv.w.g = nullptr; typeEmb.g = nullptr;
  Run pf = runOnce(true, true, false);
  auto gGrad = hostv(a.layers[0].g.w.g, a.layers[0].g.w.n);
  a.layers[0].qkv.w.g = sqkv; typeEmb.g = styp;
  size_t gIdx = 0;
  for (size_t i = 0; i < in.ps.all.size(); ++i) if (in.ps.all[i] == &a.layers[0].g.w) gIdx = i;
  size_t badPf = diffBits(gGrad, det1.grads[gIdx]);
  for (size_t i = 0; i < det1.out.size(); ++i) badPf += diffBits(pf.out[i], det1.out[i]);
  reportBits("BF16 partial-freeze (qkv & typeEmb frozen) bitwise match", badPf);

  g::freezeParams(in.ps);
  Run fz = runOnce(true, true, false);
  size_t badFz = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badFz += diffBits(fz.out[i], det1.out[i]);
  reportBits("BF16 freezeParams (outputs + d_latent bitwise match)", badFz);
  g::setDeterministic(false);
}

static void checkAeEncoder() {
  printf("RFD4-Proteina Autoencoder Encoder (n 48, D 256, nlayers 3, fdim 1587)\n");
  fflush(stdout);
  const int n = 48, pad = 3, D = 256, C = 128, H = 4, nlayers = 3;
  const int ttDim = 32, chargeDim = 16, sd = 8 + chargeDim;
  g::rfd4p::EncLayout EL{ttDim, chargeDim, ttDim, ttDim + 148, ttDim + 296, ttDim + 297, ttDim + 297 + 370};
  const int fdim = ttDim + 297 + 370 + 37 * sd;   // 1,587 columns (odd)
  g::rfd4p::AeStack e;
  e.D = D; e.C = C; e.H = H; e.nlayers = nlayers; e.fdim = fdim;
  Init in; in.seed = 77;
  auto fn = in.fn(0.04);
  g::rfd4p::aeStackParams(e, "autoencoder.encoder", {{"latent_decoder_mean_n_log_scale", 64}}, fn);
  g::Param ttE, elE, chE;
  fn("ttEmb", ttE, (size_t)7 * ttDim);
  fn("elEmb", elE, (size_t)12 * 8);
  fn("chEmb", chE, (size_t)11 * chargeDim);

  std::vector<double> pdH(n, 1.0), amH((size_t)n * 37, 0.0);
  for (int i = n - pad; i < n; ++i) pdH[i] = 0.0;
  for (size_t s = 0; s < amH.size(); ++s) amH[s] = ((s % 37 < 14 || s % 5 == 0) && !(s / 37 == 2 && s % 37 == 1)) ? 1.0 : 0.0;
  std::vector<int> ttH(n), elH((size_t)n * 37), chH((size_t)n * 37);
  for (int i = 0; i < n; ++i) ttH[i] = i % 7;
  for (size_t s = 0; s < elH.size(); ++s) { elH[s] = (int)(s % 12); chH[s] = (int)(s % 7) - 3; }

  float *co = devF(gaussH((size_t)n * 111, 201, 1.0)), *amD = devF(amH), *chn = devF(gaussH(n, 202, 1.0));
  float *bd = devF(gaussH((size_t)n * 370, 203, 1.0)), *pd = devF(pdH);
  int *ttD = devI(ttH), *elD = devI(elH), *chD = devI(chH);
  std::vector<double> ctH = gaussH((size_t)n * 64, 204, 1.0);
  for (int i = n - pad; i < n; ++i) for (int c = 0; c < 64; ++c) ctH[(size_t)i * 64 + c] = 0.0;
  float* ct = devF(ctH);

  auto runOnce = [&](bool bf, bool det, bool collectGrads = true) {
    g::setBf16(bf);
    g::setDeterministic(det);
    in.ps.zeroGrad();
    g::ARENA.reset();
    float* ef = g::ARENA.get((size_t)n * fdim);
    g::rfd4p::encFeatsK<<<g::blocks((size_t)n * fdim), 256, 0, g::STREAM>>>(
        co, amD, ttD, chn, bd, elD, chD, pd, ttE.w, elE.w, chE.w, EL, ef, n, fdim);
    auto er = g::rfd4p::aeStackForward(e, ef, pd, n);
    float* df = g::ARENA.get((size_t)n * fdim);
    g::rfd4p::aeStackBackward(e, er, ef, pd, n, {ct}, df);
    {
      g::Scratch sc;
      g::FxScope fx({{ttE.g, ttE.n}, {elE.g, elE.n}, {chE.g, chE.n}});
      g::rfd4p::encFeatsBwdK<<<g::blocks((size_t)n * fdim), 256, 0, g::STREAM>>>(
          df, co, amD, ttD, chn, bd, elD, chD, pd, ttE.w, elE.w, chE.w, EL, ttE.g, elE.g, chE.g, n, fdim);
    }
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaGetLastError());
    Run res;
    res.out = {hostv(er.out[0], (size_t)n * 64), hostv(df, (size_t)n * fdim)};
    if (collectGrads) for (auto* p : in.ps.all) res.grads.push_back(hostv(p->g, p->n));
    return res;
  };

  Run fp = runOnce(false, false);
  Run bf1 = runOnce(true, false);
  Run bf2 = runOnce(true, false);
  compareRuns(fp, bf1, bf2, in.ps.all, {"mean|log_scale (64)", "d enc_feats (1587)"}, 1, 1e-2, 3.5e-2, 1e-2, 2.5e-2);

  Run det1 = runOnce(true, true);
  Run det2 = runOnce(true, true);
  size_t badDet = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badDet += diffBits(det1.out[i], det2.out[i]);
  for (size_t i = 0; i < det1.grads.size(); ++i) badDet += diffBits(det1.grads[i], det2.grads[i]);
  reportBits("BF16 deterministic run-to-run (outputs + d_feats + 3 emb tables)", badDet);

  g::freezeParams(in.ps);
  Run fz = runOnce(true, true, false);
  reportBits("BF16 freezeParams (outputs + d_feats bitwise match)",
             diffBits(fz.out[0], det1.out[0]) + diffBits(fz.out[1], det1.out[1]));
  g::setDeterministic(false);
}

static void checkTrunk(int n, const char* title) {
  printf("%s\n", title);
  fflush(stdout);
  const int pad = 3;
  const size_t nn = (size_t)n * n;
  g::rfd4p::Trunk t;
  t.D = 256; t.P = 64; t.C = 128; t.PC = 64; t.TRI = 64; t.H = 4; t.Hd = 128; t.nlayers = 3; t.everyN = 2;
  t.seqF = 69; t.condF = 45; t.pairF = 37; t.pairCondF = 19; t.classes = 147; t.latent = 32; t.insertion = true;
  Init in; in.seed = 131 + n;
  g::rfd4p::forEachParam(t, in.fn(0.04));

  std::vector<double> mH(n, 1.0), pmH(nn, 0.0);
  for (int i = n - pad; i < n; ++i) mH[i] = 0.0;
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) pmH[(size_t)i * n + j] = mH[i] * mH[j];

  float *seq = devF(gaussH((size_t)n * t.seqF, 301, 1.0)), *cond = devF(gaussH((size_t)n * t.condF, 302, 1.0));
  float *pf = devF(gaussH(nn * t.pairF, 303, 1.0)), *pcf = devF(gaussH(t.pairCondF, 304, 1.0));
  float *mk = devF(mH), *pm = devF(pmH);
  auto zp = [&](std::vector<double> v, int per) {
    for (int i = n - pad; i < n; ++i) for (int c = 0; c < per; ++c) v[(size_t)i * per + c] = 0.0;
    return v;
  };
  auto zpp = [&](std::vector<double> v) {
    for (size_t r = 0; r < nn; ++r) if (pmH[r] == 0.0) v[r] = 0.0;
    return v;
  };
  float *ctCa = devF(zp(gaussH((size_t)n * 3, 305, 1.0), 3));
  float *ctLa = devF(zp(gaussH((size_t)n * t.latent, 306, 1.0), t.latent));
  float *ctLo = devF(zp(gaussH((size_t)n * t.classes, 307, 1.0), t.classes));
  float *ctIn = devF(zpp(gaussH(nn, 308, 1.0)));

  auto runOnce = [&](bool bf, bool det, bool collectGrads = true) {
    g::setBf16(bf);
    g::setDeterministic(det);
    in.ps.zeroGrad();
    g::ARENA.reset();
    g::rfd4p::TrunkOut o{};
    auto s = g::rfd4p::trunkForward(t, seq, cond, pf, pcf, mk, pm, n, o);
    Run res;
    res.out = {hostv(o.ca, (size_t)n * 3), hostv(o.latents, (size_t)n * t.latent),
               hostv(o.logits, (size_t)n * t.classes), hostv(o.insertion, nn)};
    g::rfd4p::trunkBackward(t, s, seq, cond, pf, pcf, mk, pm, g::rfd4p::TrunkOut{ctCa, ctLa, ctLo, ctIn});
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaGetLastError());
    if (collectGrads) for (auto* p : in.ps.all) res.grads.push_back(hostv(p->g, p->n));
    return res;
  };

  Run fp = runOnce(false, false);
  Run bf1 = runOnce(true, false);
  Run bf2 = runOnce(true, false);
  compareRuns(fp, bf1, bf2, in.ps.all, {"CA (3)", "local latents (32)", "seq logits (147)", "insertion (n x n)"},
              4, 1e-2, 3.5e-2, 1e-2, 5e-2);

  // Bitwise determinism on all 4 outputs + all rfd4trunk.cuh-owned parameter tensors
  Run det1 = runOnce(true, true);
  Run det2 = runOnce(true, true);
  size_t badOutBits = 0, badTrunkParamBits = 0;
  double maxAllParamRel = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badOutBits += diffBits(det1.out[i], det2.out[i]);
  for (size_t i = 0; i < in.ps.all.size(); ++i) {
    const std::string& nm = in.ps.all[i]->name;
    const bool inSubmodule = nm.find("transformer_layers.") != std::string::npos ||
                             nm.find("pair_update_layers.") != std::string::npos;
    if (!inSubmodule) badTrunkParamBits += diffBits(det1.grads[i], det2.grads[i]);
    maxAllParamRel = std::max(maxAllParamRel, rms(det1.grads[i], det2.grads[i]));
  }
  reportBits("BF16 deterministic run-to-run (4 outputs + all trunk-glue grads)", badOutBits + badTrunkParamBits);
  report("BF16 deterministic run-to-run max relRms across all params", maxAllParamRel, 1e-6);

  // Partial freeze (insQ + pairInN frozen, insK active)
  float *sInsQ = t.insQ.w.g, *sPinN = t.pairInN.w.g;
  t.insQ.w.g = nullptr; t.pairInN.w.g = nullptr;
  Run pfRun = runOnce(true, true, false);
  auto insKGrad = hostv(t.insK.w.g, t.insK.w.n);
  t.insQ.w.g = sInsQ; t.pairInN.w.g = sPinN;
  size_t insKIdx = 0;
  for (size_t i = 0; i < in.ps.all.size(); ++i) if (in.ps.all[i] == &t.insK.w) insKIdx = i;
  size_t badPf = diffBits(insKGrad, det1.grads[insKIdx]);
  for (size_t i = 0; i < det1.out.size(); ++i) badPf += diffBits(pfRun.out[i], det1.out[i]);
  reportBits("BF16 partial-freeze (insQ & pairInN frozen) bitwise match", badPf);

  g::freezeParams(in.ps);
  Run fz = runOnce(true, true, false);
  size_t badFz = 0;
  for (size_t i = 0; i < det1.out.size(); ++i) badFz += diffBits(fz.out[i], det1.out[i]);
  reportBits("BF16 freezeParams (all 4 outputs bitwise match)", badFz);
  g::setDeterministic(false);
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static int runBench(int n, bool bf, const std::string& mode) {
  g::ARENA.growable();
  g::setBf16(bf);
  g::setDeterministic(false);
  const int warmup = 2, timed = 5;
  std::vector<double> fwds, bwds, tots;
  size_t fwdHigh = 0, stepHigh = 0;

  if (mode == "ae_dec") {
    const int latent = 32, nTypes = 147, types = 7;
    g::rfd4p::AeStack a;
    a.D = 512; a.C = 256; a.H = 8; a.nlayers = 8; a.fdim = 3 + latent + 32 + nTypes;
    Init in; in.seed = 401;
    auto fn = in.fn(0.03);
    g::rfd4p::aeStackParams(a, "autoencoder.decoder",
                            {{"logit_linear", nTypes}, {"struct_linear", 111}, {"atom_presence_linear", 37}}, fn);
    g::Param typeEmb, seqEmb;
    fn("typeEmb", typeEmb, (size_t)types * 32);
    fn("seqEmb", seqEmb, (size_t)nTypes * nTypes);

    std::vector<double> mH(n, 1.0); mH[n - 1] = mH[n - 2] = 0.0;
    std::vector<int> ttH(n), seqH(n);
    for (int i = 0; i < n; ++i) { ttH[i] = i % types; seqH[i] = (i * 7 + 1) % nTypes; }
    float *ca = devF(gaussH((size_t)n * 3, 501, 1.0)), *z = devF(gaussH((size_t)n * latent, 502, 1.0)), *mk = devF(mH);
    int *tt = devI(ttH), *seq = devI(seqH);
    float *ct0 = devF(gaussH((size_t)n * nTypes, 503, 1.0)), *ct1 = devF(gaussH((size_t)n * 111, 504, 1.0));
    float *ct2 = devF(gaussH((size_t)n * 37, 505, 1.0)), *dz = nullptr;
    GK(cudaMalloc(&dz, (size_t)n * latent * sizeof(float)));

    for (int r = 0; r < warmup + timed; ++r) {
      in.ps.zeroGrad();
      g::ARENA.reset(); g::ARENA.high = 0;
      GK(cudaMemsetAsync(dz, 0, (size_t)n * latent * sizeof(float), g::STREAM));
      GK(cudaStreamSynchronize(g::STREAM));
      auto t0 = std::chrono::steady_clock::now();
      float* feats = g::ARENA.get((size_t)n * a.fdim);
      g::rfd4p::decFeatsK<<<g::blocks((size_t)n * a.fdim), 256, 0, g::STREAM>>>(
          ca, z, tt, seq, typeEmb.w, seqEmb.w, mk, feats, n, latent, nTypes, a.fdim);
      auto run = g::rfd4p::aeStackForward(a, feats, mk, n);
      GK(cudaStreamSynchronize(g::STREAM));
      auto t1 = std::chrono::steady_clock::now();
      const size_t fh = g::ARENA.high;
      float* df = g::ARENA.get((size_t)n * a.fdim);
      g::rfd4p::aeStackBackward(a, run, feats, mk, n, {ct0, ct1, ct2}, df);
      g::rfd4p::decFeatsBwdK<<<g::blocks((size_t)n * a.fdim), 256, 0, g::STREAM>>>(
          df, tt, seq, mk, dz, typeEmb.g, seqEmb.g, n, latent, nTypes, a.fdim);
      GK(cudaStreamSynchronize(g::STREAM));
      auto t2 = std::chrono::steady_clock::now();
      if (r >= warmup) {
        const double fm = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double bm = std::chrono::duration<double, std::milli>(t2 - t1).count();
        fwds.push_back(fm); bwds.push_back(bm); tots.push_back(fm + bm);
        fwdHigh = fh; stepHigh = g::ARENA.high;
      }
    }
  } else if (mode == "ae_enc") {
    const int ttDim = 32, chargeDim = 16, sd = 8 + chargeDim;
    g::rfd4p::EncLayout EL{ttDim, chargeDim, ttDim, ttDim + 148, ttDim + 296, ttDim + 297, ttDim + 297 + 370};
    const int fdim = ttDim + 297 + 370 + 37 * sd;
    g::rfd4p::AeStack e;
    e.D = 512; e.C = 256; e.H = 8; e.nlayers = 8; e.fdim = fdim;
    Init in; in.seed = 409;
    auto fn = in.fn(0.03);
    g::rfd4p::aeStackParams(e, "autoencoder.encoder", {{"latent_decoder_mean_n_log_scale", 64}}, fn);
    g::Param ttE, elE, chE;
    fn("ttEmb", ttE, (size_t)7 * ttDim);
    fn("elEmb", elE, (size_t)12 * 8);
    fn("chEmb", chE, (size_t)11 * chargeDim);

    std::vector<double> pdH(n, 1.0), amH((size_t)n * 37, 1.0); pdH[n - 1] = 0.0;
    std::vector<int> ttH(n, 1), elH((size_t)n * 37, 2), chH((size_t)n * 37, 0);
    float *co = devF(gaussH((size_t)n * 111, 601, 1.0)), *amD = devF(amH), *chn = devF(gaussH(n, 602, 1.0));
    float *bd = devF(gaussH((size_t)n * 370, 603, 1.0)), *pd = devF(pdH), *ct = devF(gaussH((size_t)n * 64, 604, 1.0));
    int *ttD = devI(ttH), *elD = devI(elH), *chD = devI(chH);

    for (int r = 0; r < warmup + timed; ++r) {
      in.ps.zeroGrad();
      g::ARENA.reset(); g::ARENA.high = 0;
      GK(cudaStreamSynchronize(g::STREAM));
      auto t0 = std::chrono::steady_clock::now();
      float* ef = g::ARENA.get((size_t)n * fdim);
      g::rfd4p::encFeatsK<<<g::blocks((size_t)n * fdim), 256, 0, g::STREAM>>>(
          co, amD, ttD, chn, bd, elD, chD, pd, ttE.w, elE.w, chE.w, EL, ef, n, fdim);
      auto er = g::rfd4p::aeStackForward(e, ef, pd, n);
      GK(cudaStreamSynchronize(g::STREAM));
      auto t1 = std::chrono::steady_clock::now();
      const size_t fh = g::ARENA.high;
      float* df = g::ARENA.get((size_t)n * fdim);
      g::rfd4p::aeStackBackward(e, er, ef, pd, n, {ct}, df);
      g::rfd4p::encFeatsBwdK<<<g::blocks((size_t)n * fdim), 256, 0, g::STREAM>>>(
          df, co, amD, ttD, chn, bd, elD, chD, pd, ttE.w, elE.w, chE.w, EL, ttE.g, elE.g, chE.g, n, fdim);
      GK(cudaStreamSynchronize(g::STREAM));
      auto t2 = std::chrono::steady_clock::now();
      if (r >= warmup) {
        const double fm = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double bm = std::chrono::duration<double, std::milli>(t2 - t1).count();
        fwds.push_back(fm); bwds.push_back(bm); tots.push_back(fm + bm);
        fwdHigh = fh; stepHigh = g::ARENA.high;
      }
    }
  } else {
    const size_t nn = (size_t)n * n;
    g::rfd4p::Trunk t;
    t.D = 512; t.P = 128; t.C = 256; t.PC = 128; t.TRI = 128; t.H = 8; t.Hd = 256; t.nlayers = 6; t.everyN = 2;
    t.seqF = 185; t.condF = 129; t.pairF = 73; t.pairCondF = 33; t.classes = 147; t.latent = 32; t.insertion = true;
    Init in; in.seed = 419;
    g::rfd4p::forEachParam(t, in.fn(0.03));

    std::vector<double> mH(n, 1.0), pmH(nn, 1.0);
    mH[n - 1] = mH[n - 2] = 0.0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) pmH[(size_t)i * n + j] = mH[i] * mH[j];
    float *seq = devF(gaussH((size_t)n * t.seqF, 701, 1.0)), *cond = devF(gaussH((size_t)n * t.condF, 702, 1.0));
    float *pf = devF(gaussH(nn * t.pairF, 703, 1.0)), *pcf = devF(gaussH(t.pairCondF, 704, 1.0));
    float *mk = devF(mH), *pm = devF(pmH);
    float *ctCa = devF(gaussH((size_t)n * 3, 705, 1.0)), *ctLa = devF(gaussH((size_t)n * t.latent, 706, 1.0));
    float *ctLo = devF(gaussH((size_t)n * t.classes, 707, 1.0)), *ctIn = devF(gaussH(nn, 708, 1.0));

    for (int r = 0; r < warmup + timed; ++r) {
      in.ps.zeroGrad();
      g::ARENA.reset(); g::ARENA.high = 0;
      GK(cudaStreamSynchronize(g::STREAM));
      auto t0 = std::chrono::steady_clock::now();
      g::rfd4p::TrunkOut o{};
      auto s = g::rfd4p::trunkForward(t, seq, cond, pf, pcf, mk, pm, n, o);
      GK(cudaStreamSynchronize(g::STREAM));
      auto t1 = std::chrono::steady_clock::now();
      const size_t fh = g::ARENA.high;
      g::rfd4p::trunkBackward(t, s, seq, cond, pf, pcf, mk, pm, g::rfd4p::TrunkOut{ctCa, ctLa, ctLo, ctIn});
      GK(cudaStreamSynchronize(g::STREAM));
      auto t2 = std::chrono::steady_clock::now();
      if (r >= warmup) {
        const double fm = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double bm = std::chrono::duration<double, std::milli>(t2 - t1).count();
        fwds.push_back(fm); bwds.push_back(bm); tots.push_back(fm + bm);
        fwdHigh = fh; stepHigh = g::ARENA.high;
      }
    }
  }

  printf("BENCH mode=%s n=%d precision=%s forward=%.2f ms backward=%.2f ms total=%.2f ms fwd_high=%.1f MiB arena_high=%.1f MiB\n",
         mode.c_str(), n, bf ? "bf16" : "fp32", median(fwds), median(bwds), median(tots),
         (double)fwdHigh / (1024.0 * 1024.0), (double)stepHigh / (1024.0 * 1024.0));
  return 0;
}

int main(int argc, char** argv) {
  bool bench = false, bf = false;
  int n = 256;
  std::string mode = "ae_dec";
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--bench")) bench = true;
    else if (!strcmp(argv[i], "--bf16")) bf = true;
    else if (auto v = g::cli::value(argv[i], "--n")) n = g::cli::count(argv[i], v);
    else if (auto v = g::cli::value(argv[i], "--mode")) mode = g::cli::path(argv[i], v);
    else g::cli::unknown(argv[i]);
  }
  g::init();
  if (bench) return runBench(n, bf, mode);

  checkAeDecoder(64, 256, 128, 4, 3, "RFD4-Proteina Autoencoder Decoder (n 64, D 256, nlayers 3, fdim 214)");
  checkAeDecoder(32, 52, 28, 2, 2, "RFD4-Proteina Autoencoder Decoder unaligned D%8!=0 (n 32, D 52, C 28)");
  checkAeEncoder();
  checkTrunk(48, "RFD4-Proteina Whole Trunk (n 48, D 256, P 64, nlayers 3, updatePair + insertion)");
  checkTrunk(37, "RFD4-Proteina Whole Trunk odd-n path (n 37, D 256, P 64, nlayers 3)");
  printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
