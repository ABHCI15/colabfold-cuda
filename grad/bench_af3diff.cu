// The AF3 training diffusion transformer (24 blocks, C 768, Cc 384, Cz 128, 16 x 48 heads, transition x2) and atom
// transformer stack (3 encoder + 3 decoder blocks, C 128, Cp 16, 4 x 32 heads, Q 32 x K 128 windows, G samples
// stacked over StackPre) at a training crop: forward, backward and arena / kept-saves memory.
//   grad/bench-af3diff [--n=384] [--s=8] [--iters=7] [--warmup=2] [--bf16] [--tf32] [--keep] [--up] [--kq] [--atom]
#include <algorithm>
#include <cstring>
#include <curand.h>
#include "af3diff.cuh"
using namespace grad;

int main(int argc, char** argv) {
  int n = 384, S = 8, iters = 7, warmup = 2;
  bool keep = false, up = false, kq = false, atomOnly = false;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--n=", 4)) n = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--s=", 4)) S = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--iters=", 8)) iters = atoi(argv[i] + 8);
    else if (!strncmp(argv[i], "--warmup=", 9)) warmup = atoi(argv[i] + 9);
    else if (!strcmp(argv[i], "--bf16")) BF16 = true;
    else if (!strcmp(argv[i], "--tf32")) TF32 = true;
    else if (!strcmp(argv[i], "--keep")) keep = true;
    else if (!strcmp(argv[i], "--up")) up = true;
    else if (!strcmp(argv[i], "--kq")) kq = true;
    else if (!strcmp(argv[i], "--atom")) atomOnly = true;
  }
  init();
  ARENA.growable();
  curandGenerator_t gen;
  curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
  curandSetPseudoRandomGeneratorSeed(gen, 7);
  auto randn = [&](size_t m, float sd) {
    float* p; GK(cudaMalloc(&p, ((m + 1) & ~1) * 4));
    curandGenerateNormal(gen, p, (m + 1) & ~1, 0.f, sd);
    return p;
  };
  auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };

  if (atomOnly) {
    // 3 encoder + 3 decoder atom blocks, ~9 atoms/token -> subsets = (9 n + 31) / 32, S samples stacked over StackPre
    const int sub1 = (9 * n + 31) / 32, subsets = sub1 * S, Q = 32, K = 128, C = 128, Cp = 16, H = 4, D = 32;
    const size_t Rq1 = (size_t)sub1 * Q, Rk1 = (size_t)sub1 * K, Rq = (size_t)subsets * Q, Rk = (size_t)subsets * K;
    af3::AtomStack enc, dec;
    enc.C = dec.C = C; enc.Cp = dec.Cp = Cp; enc.H = dec.H = H; enc.D = dec.D = D;
    Params ps;
    auto addP = [&](const std::string& nm, Param& p, size_t len) {
      p.name = nm; p.n = len; p.w = randn(len, 0.05f); GK(cudaMalloc(&p.g, len * 4)); ps.add(p);
    };
    af3::forEachParam(enc, "enc", 3, false, false, up, addP, kq, false);
    af3::forEachParam(dec, "dec", 3, false, false, up, addP, kq, false);
    for (auto* p : ps.all)
      if (p->name.find("LayerNormScale") != std::string::npos) {
        std::vector<float> one(p->n, 1.f); GK(cudaMemcpy(p->w, one.data(), p->n * 4, cudaMemcpyHostToDevice));
      }
    std::vector<int> idx(Rk); std::vector<float> gm(Rk, 1.f), qm(Rq, 1.f), km(Rk, 1.f);
    for (int s = 0; s < S; ++s)
      for (int w = 0; w < sub1; ++w)
        for (int kk = 0; kk < K; ++kk) {
          int qi = w * Q - 48 + kk;
          bool ok = qi >= 0 && qi < (int)Rq1;
          size_t at = ((size_t)s * sub1 + w) * K + kk;
          idx[at] = ok ? (int)(s * Rq1) + qi : (int)(s * Rq1);
          gm[at] = km[at] = ok ? 1.f : 0.f;
        }
    int *dIdx, *dIdx1;
    GK(cudaMalloc(&dIdx, Rk * 4)); GK(cudaMemcpy(dIdx, idx.data(), Rk * 4, cudaMemcpyHostToDevice));
    GK(cudaMalloc(&dIdx1, Rk1 * 4)); GK(cudaMemcpy(dIdx1, idx.data(), Rk1 * 4, cudaMemcpyHostToDevice));
    float *gmd, *qmd, *kmd, *gmd1, *qmd1, *kmd1;
    GK(cudaMalloc(&gmd, Rk * 4)); GK(cudaMemcpy(gmd, gm.data(), Rk * 4, cudaMemcpyHostToDevice));
    GK(cudaMalloc(&qmd, Rq * 4)); GK(cudaMemcpy(qmd, qm.data(), Rq * 4, cudaMemcpyHostToDevice));
    GK(cudaMalloc(&kmd, Rk * 4)); GK(cudaMemcpy(kmd, km.data(), Rk * 4, cudaMemcpyHostToDevice));
    GK(cudaMalloc(&gmd1, Rk1 * 4)); GK(cudaMemcpy(gmd1, gm.data(), Rk1 * 4, cudaMemcpyHostToDevice));
    GK(cudaMalloc(&qmd1, Rq1 * 4)); GK(cudaMemcpy(qmd1, qm.data(), Rq1 * 4, cudaMemcpyHostToDevice));
    GK(cudaMalloc(&kmd1, Rk1 * 4)); GK(cudaMemcpy(kmd1, km.data(), Rk1 * 4, cudaMemcpyHostToDevice));
    float *act = randn(Rq * C, 1.f), *qc = randn(Rq1 * C, 1.f), *pair = randn(Rq1 * K * Cp, 1.f), *ct = randn(Rq * C, 1.f);
    float *kc, *mb, *mid, *out, *dact, *dqc, *dkc, *dpair;
    GK(cudaMalloc(&kc, Rk1 * C * 4)); GK(cudaMalloc(&mb, Rq1 * K * 4));
    GK(cudaMalloc(&mid, Rq * C * 4)); GK(cudaMalloc(&out, Rq * C * 4)); GK(cudaMalloc(&dact, Rq * C * 4));
    GK(cudaMalloc(&dqc, Rq1 * C * 4)); GK(cudaMalloc(&dkc, Rk1 * C * 4)); GK(cudaMalloc(&dpair, Rq1 * K * Cp * 4));
    af3::gather(af3::Gather{dIdx1, gmd1, (int)Rk1}, qc, kc, C);
    af3::atomMaskBiasK<<<blocks(Rq1 * K), 256, 0, STREAM>>>(qmd1, kmd1, mb, sub1, Q, K, false);
    af3::AtomCtx c1{{dIdx1, gmd1, (int)Rk1}, qmd1, kmd1, qc, kc, mb, sub1, Q, K, 0};
    af3::AtomCtx cS{{dIdx, gmd, (int)Rk}, qmd, kmd, qc, kc, mb, subsets, Q, K, sub1};
    cudaEvent_t e0, e1, e2; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    std::vector<float> fv, bv, tv;
    for (int r = 0; r < warmup + iters; ++r) {
      ps.zeroGrad(); ARENA.reset(); ARENA.high = 0;
      GK(cudaMemsetAsync(dqc, 0, Rq1 * C * 4, STREAM));
      GK(cudaMemsetAsync(dkc, 0, Rk1 * C * 4, STREAM));
      GK(cudaMemsetAsync(dpair, 0, Rq1 * K * Cp * 4, STREAM));
      cudaEventRecord(e0, STREAM);
      af3::StackPre ep = af3::stackPre(enc, c1, pair), dp = af3::stackPre(dec, c1, pair);
      af3::StackRun er, dr;
      af3::stackForward(enc, cS, pair, act, mid, er, &ep);
      af3::stackForward(dec, cS, pair, mid, out, dr, &dp);
      cudaEventRecord(e1, STREAM);
      af3::StackGrads eg = af3::stackGrads(enc, c1), dg = af3::stackGrads(dec, c1);
      af3::stackBackward(dec, cS, pair, dr, ct, dact, nullptr, nullptr, nullptr, &dp, &dg);
      af3::stackBackward(enc, cS, pair, er, dact, dact, nullptr, nullptr, nullptr, &ep, &eg);
      af3::stackPreBackward(dec, c1, pair, dp, dg, dqc, dkc, dpair);
      af3::stackPreBackward(enc, c1, pair, ep, eg, dqc, dkc, dpair);
      cudaEventRecord(e2, STREAM);
      GK(cudaStreamSynchronize(STREAM));
      float f, b; cudaEventElapsedTime(&f, e0, e1); cudaEventElapsedTime(&b, e1, e2);
      if (r >= warmup) { fv.push_back(f); bv.push_back(b); tv.push_back(f + b); }
    }
    GK(cudaGetLastError());
    printf("atom_stack n=%d S=%d (%s%s%s): fwd %.2f ms  bwd %.2f ms  total %.2f ms  arena %.1f MiB\n",
           n, S, BF16 ? "bf16" : TF32 ? "tf32" : "fp32", up ? ",up" : "", kq ? ",kq" : "",
           med(fv), med(bv), med(tv), ARENA.high / 1048576.0);
    return 0;
  }

  const size_t nn = (size_t)n * n, rows = (size_t)n * S;
  af3::DiffTransformer t;
  t.C = 768; t.Cc = 384; t.Cz = 128; t.H = 16; t.D = 48; t.perSuper = 4; t.factor = 2;
  Params ps;
  af3::forEachParam(t, "dt", 6, up, kq, [&](const std::string& nm, Param& p, size_t len) {
    p.name = nm; p.n = len; p.w = randn(len, 0.05f); GK(cudaMalloc(&p.g, len * 4)); ps.add(p);
  });
  for (auto* p : ps.all)
    if (p->name.find("Scale") != std::string::npos && p->name.find("ScaleWeights") == std::string::npos &&
        p->name.find("ScaleBias") == std::string::npos) {
      std::vector<float> one(p->n, 1.f); GK(cudaMemcpy(p->w, one.data(), p->n * 4, cudaMemcpyHostToDevice));
    }
  float *act = randn(rows * t.C, 1.f), *cond = randn(rows * t.Cc, 1.f), *pc = randn(nn * t.Cz, 1.f),
        *ct = randn(rows * t.C, 1.f);
  std::vector<float> ones(rows, 1.f);
  float* mask; GK(cudaMalloc(&mask, rows * 4)); GK(cudaMemcpy(mask, ones.data(), rows * 4, cudaMemcpyHostToDevice));
  float *out, *dact, *dcond, *dpc;
  GK(cudaMalloc(&out, rows * t.C * 4)); GK(cudaMalloc(&dact, rows * t.C * 4));
  GK(cudaMalloc(&dcond, rows * t.Cc * 4)); GK(cudaMalloc(&dpc, nn * t.Cz * 4));
  af3::DiffRun run;
  run.keep = keep;
  cudaEvent_t e0, e1, e2; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
  std::vector<float> fv, bv, tv;
  size_t kept = 0;
  for (int r = 0; r < warmup + iters; ++r) {
    ps.zeroGrad(); ARENA.reset(); ARENA.high = 0;
    GK(cudaMemsetAsync(dcond, 0, rows * t.Cc * 4, STREAM));
    GK(cudaMemsetAsync(dpc, 0, nn * t.Cz * 4, STREAM));
    cudaEventRecord(e0, STREAM);
    af3::transformerForward(t, run, act, cond, mask, pc, out, n, S);
    kept = run.keptBytes;
    cudaEventRecord(e1, STREAM);
    af3::transformerBackward(t, run, cond, mask, pc, ct, dact, dcond, dpc);
    cudaEventRecord(e2, STREAM);
    GK(cudaStreamSynchronize(STREAM));
    float f, b; cudaEventElapsedTime(&f, e0, e1); cudaEventElapsedTime(&b, e1, e2);
    if (r >= warmup) { fv.push_back(f); bv.push_back(b); tv.push_back(f + b); }
  }
  GK(cudaGetLastError());
  printf("diff_transformer n=%d S=%d (%s%s%s%s): fwd %.2f ms  bwd %.2f ms  total %.2f ms  arena %.1f MiB  kept %.1f MiB\n",
         n, S, BF16 ? "bf16" : TF32 ? "tf32" : "fp32", keep ? ",keep" : ",recompute", up ? ",up" : "", kq ? ",kq" : "",
         med(fv), med(bv), med(tv), ARENA.high / 1048576.0, kept / 1048576.0);
  af3::releaseRun(run);
  return 0;
}
