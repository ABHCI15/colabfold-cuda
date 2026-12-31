// The language-model tower training graph (grad/plm.cuh), three ways
//   1. its float32 forward against plm's own esmcTower on the same bundle (the inference port the page and
//      ESMFold2 run), every layer: the conventions - norms, RoPE, the chain mask, the residual scale - are the port's;
//   2. (-DGRAD_F64) its backward against central differences of its own forward (gradcheck.cuh): ESM-C's blocks
//      and a randomly initialised sequence head with the masked-LM cross entropy, and an ESM2-shaped tower (biases,
//      GELU, no q/k norms, embedding scale, tied embedding and decoder).
//   3. --bf16 compares random towers against the same weights in FP32, with no bundle.
//
//   nvcc -O2 -std=c++17 -arch=sm_80 -o grad/test-plm grad/test_plm.cu -lcublas -lcublasLt -ldl -lcurand
//   nvcc ... -DGRAD_F64 -o grad/test-plm-f64 ...
//   grad/test-plm [--bundle=model-esmc-600m-f32] [--rows=67]
//   grad/test-plm --bf16 [--seeds=3] [--rows=67]
#include "../plm/esmc.cuh"
#include "cli.h"
#include "gradcheck.cuh"
#include "plm.cuh"

namespace g = grad;

__global__ void toRealK(const float* x, g::real* y, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = (g::real)x[t];
}
static int* upInts(const std::vector<int>& v) {
  int* d; CK(cudaMalloc(&d, v.size() * 4)); CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); return d;
}
static void randomise(g::Params& ps, unsigned long long seed, double sd) {
  curandGenerator_t gen; curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT); curandSetPseudoRandomGeneratorSeed(gen, seed);
  for (auto* p : ps.all) {
    size_t n2 = (p->n + 1) & ~(size_t)1;
    g::real* t; CK(cudaMalloc(&t, n2 * sizeof(g::real)));
    g::randn(gen, t, n2);
    bool scale = p->name.find("scale") != std::string::npos;
    std::vector<g::real> h(p->n);
    CK(cudaMemcpy(h.data(), t, p->n * sizeof(g::real), cudaMemcpyDeviceToHost));
    for (auto& x : h) x = scale ? 1 + 0.1 * x : sd * x;
    CK(cudaMemcpy(p->w, h.data(), p->n * sizeof(g::real), cudaMemcpyHostToDevice));
    CK(cudaFree(t));
  }
  curandDestroyGenerator(gen);
}

// the tower and its head over R rows into a loss: sum(out * ct) + the head's cross entropy; gradcheck over everything
static int gradcheckTower(g::plm::Tower& t, int R, const std::vector<int>& ids, const std::vector<int>& seq, const char* what) {
  int* dIds = upInts(ids); int* dSeq = upInts(seq);
  std::vector<int> target(R, -1);
  int count = 0;
  for (int r = 0; r < R; r += 3) { target[r] = (ids[r] * 7 + 3) % t.cfg.vocab; ++count; }
  int* dTarget = upInts(target);
  g::plm::Run run;
  size_t n = (size_t)R * t.cfg.C;
  g::real *ct, *dout, *dhead;
  CK(cudaMalloc(&ct, n * sizeof(g::real))); CK(cudaMalloc(&dout, n * sizeof(g::real))); CK(cudaMalloc(&dhead, n * sizeof(g::real)));
  { curandGenerator_t gen; curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT); curandSetPseudoRandomGeneratorSeed(gen, 5);
    g::randn(gen, ct, (n + 1) & ~(size_t)1); curandDestroyGenerator(gen); }
  // the loss's output tensors for the difference: the tower's output (weighted by ct) and the head's logits
  // (weighted by dlogits is not linear in them), so the head is checked through its own scalar loss: one extra
  // "output" of one element holding the cross entropy
  g::real* ce; CK(cudaMalloc(&ce, sizeof(g::real)));
  g::real one = 1; g::real* dOne; CK(cudaMalloc(&dOne, sizeof(g::real))); CK(cudaMemcpy(dOne, &one, sizeof(g::real), cudaMemcpyHostToDevice));
  auto forward = [&] {
    g::ARENA.reset();
    g::plm::towerForward(t, run, dIds, dSeq, nullptr, R);
    double l = g::plm::headLoss(t, run.out, dTarget, count, dhead, R, false);
    g::real lr = (g::real)l;
    CK(cudaMemcpyAsync(ce, &lr, sizeof(g::real), cudaMemcpyHostToDevice, g::STREAM));
    CK(cudaStreamSynchronize(g::STREAM));
  };
  // and every block input a cotangent of its own, through towerBackward's dstate (ESMFold2's shim reads them all)
  std::vector<g::real*> cs(t.cfg.layers);
  for (int l = 0; l < t.cfg.layers; ++l) {
    CK(cudaMalloc(&cs[l], n * sizeof(g::real)));
    curandGenerator_t gen; curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT); curandSetPseudoRandomGeneratorSeed(gen, 11 + l);
    g::randn(gen, cs[l], (n + 1) & ~(size_t)1); curandDestroyGenerator(gen);
  }
  t.params.zeroGrad();
  g::ARENA.reset();
  g::plm::towerForward(t, run, dIds, dSeq, nullptr, R);
  g::plm::headLoss(t, run.out, dTarget, count, dhead, R);
  g::add(dhead, ct, n);                                      // d(sum(out ct) + ce)/d out
  g::plm::towerBackward(t, run, dhead, dIds, dSeq, nullptr, -1, [&](int l, g::real* dx) { g::add(dx, cs[l], n); });
  g::GradCheck gc;
  for (auto* p : t.params.all) gc.add(*p);
  gc.output(run.out, ct, n);
  gc.output(ce, dOne, 1);
  for (int l = 0; l < t.cfg.layers; ++l) gc.output(run.xs[l], cs[l], n);
  printf("%s: %d layers, C %d, %d rows, %zu tensors, %zu parameters\n", what, t.cfg.layers, t.cfg.C, R,
         t.params.all.size(), t.params.count());
  return gc.run(forward);
}

#ifdef GRAD_F64
// Differentiate nonzero factors on both sides of the attention and MLP backward.
// Keep the dropout draws fixed across the numerical differences and the replay.
static void adapters(g::plm::Tower& t) {
  g::freezeParams(t.params);
  t.params.all.clear();
  if (t.cfg.tied) t.head.out.w = t.embed;
  t.cfg.loraSeed = 17;
  for (int i = 0; i < t.cfg.layers; ++i) {
    auto& b = t.blocks[i];
    auto& qv = b.qkv.lora;
    qv.rank = 3; qv.scale = 2; qv.id = 8 * i;
    qv.add("q", 0, t.cfg.C, t.cfg.C);
    qv.add("v", 2 * t.cfg.C, t.cfg.C, t.cfg.C);
    auto& up = b.fc1.lora;
    up.rank = 4; up.dropout = 0.2f; up.id = 8 * i + 3;
    if (t.cfg.swiglu) up.add("gate", 0, t.cfg.F, t.cfg.C);
    up.add("up", b.fc1.N - t.cfg.F, t.cfg.F, t.cfg.C);
    for (auto* linear : {&b.out, &b.fc2}) {
      auto& l = linear->lora;
      l.rank = 3; l.id = 8 * i + (linear == &b.out ? 5 : 6);
      l.add(linear == &b.out ? "out" : "down", 0, linear->N, linear->K);
    }
  }
  g::plm::forEachLora(t, [&](auto&, auto& l) {
    std::string prefix = "blocks/" + std::to_string(l.id / 8) + "/" + l.names.front();
    g::allocParam(l.a, prefix + "/A", l.a.n); t.params.add(l.a);
    g::allocParam(l.b, prefix + "/B", l.b.n); t.params.add(l.b);
  });
  randomise(t.params, 3, 0.05);
}
#endif

#ifndef GRAD_F64
static int checkLoraMask() {
  g::Scratch scratch;
  const auto check = [](int rows, int K, int offset, int maskOffset) {
    const int n = rows * K;
    std::vector<g::bf> x(n), y(n);
    std::vector<unsigned char> keep(n);
    for (int i = 0; i < n; ++i) { x[i] = __float2bfloat16(i + 1.f); keep[i] = i % 3 != 0; }
    auto* src = g::bfGet(n + offset) + offset;
    auto* mask = reinterpret_cast<unsigned char*>(g::ARENA.get((n + maskOffset + 3) / 4)) + maskOffset;
    CK(cudaMemcpy(src, x.data(), n * sizeof(g::bf), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mask, keep.data(), n, cudaMemcpyHostToDevice));
    const auto* dst = g::plm::LoraSave{}.masked(src, mask, rows, K, 0.5f);
    CK(cudaMemcpy(y.data(), dst, n * sizeof(g::bf), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
      if (__bfloat162float(y[i]) != (keep[i] ? 2.f * (i + 1) : 0.f)) return false;
    return true;
  };
  bool ok = check(1, 3, 0, 0) && check(2, 9, 0, 0) && check(2, 8, 1, 0) &&
            check(2, 8, 0, 1) && check(2, 8, 0, 0);
  printf("LoRA BF16 dropout, short rows, tails and alignment %s\n", ok ? "PASS" : "FAIL");
  return !ok;
}

// Alternating signs give unit variance and dy orthogonal to both 1 and x, so dx = dy.
static int checkWideNorm() {
  g::Scratch scratch;
  constexpr int C = 5120, R = 9, n = R * C;
  g::LayerNorm ln;
  ln.C = C; ln.eps = 0;
  std::vector<float> x(n), dy(n), dg(C), db(C);
  for (int i = 0; i < n; ++i) {
    x[i] = i & 1 ? -1 : 1;
    dy[i] = (i & 2 ? -1 : 1) * (1 + i / C);
    dg[i % C] += dy[i] * x[i]; db[i % C] += dy[i];
  }
  float *src = g::ARENA.get(n), *d = g::ARENA.get(n), *dx = g::ARENA.get(n);
  CK(cudaMemcpy(src, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d, dy.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  auto save = g::lnForward(ln, src, g::ARENA.get(n), R);
  const bool fixed = g::DETERMINISTIC;
  bool ok = true;
  for (bool deterministic : {false, true}) for (bool frozen : {false, true}) {
    g::setDeterministic(deterministic);
    ln.g.g = frozen ? nullptr : g::ARENA.get(C);
    ln.b.g = frozen ? nullptr : g::ARENA.get(C);
    if (!frozen) {
      CK(cudaMemsetAsync(ln.g.g, 0, C * sizeof(float), g::STREAM));
      CK(cudaMemsetAsync(ln.b.g, 0, C * sizeof(float), g::STREAM));
    }
    g::lnBackward(ln, save, d, dx, R, false);
    ok &= g::host(dx, n) == dy;
    if (!frozen) ok &= g::host(ln.g.g, C) == dg && g::host(ln.b.g, C) == db;
  }
  g::setDeterministic(fixed);
  printf("LayerNorm C=%d, frozen and trainable, float and fixed sums %s\n", C, ok ? "PASS" : "FAIL");
  return !ok;
}

// Use the same random parameters and inputs in both arms. The 480-wide Q/K case
// deliberately misses the fused head shape and requests compact norm saves.
static int compareBfTower(int R, const std::vector<int>& ids, const std::vector<int>& seq,
                          bool esm2, int width, int seeds) {
  g::plm::Tower t;
  auto& c = t.cfg;
  c.C = width; c.D = width == 480 ? 24 : 64; c.H = width / c.D;
  c.F = 2 * width; c.layers = 2; c.vocab = 33;
  c.swiglu = c.qkNorm = !esm2; c.bias = c.finalOffset = esm2;
  c.embedScale = esm2 ? 0.88f : 1.f; c.residual = esm2 ? 1.f : 0.9f;
  t.head.present = true;
  g::plm::allocTower(t);
  const bool compact = !esm2 && width == 480;
  t.head.ln.saveBf = t.final.saveBf = compact;
  for (auto& b : t.blocks) b.qn.saveBf = b.kn.saveBf = compact;

  std::vector<int> target(R, -1);
  int count = 0;
  for (int r = 0; r < R; r += 3) { target[r] = (ids[r] * 7 + 3) % c.vocab; ++count; }
  int *dIds = upInts(ids), *dSeq = upInts(seq), *dTarget = upInts(target);
  const size_t n = (size_t)R * width;
  float* dout;
  CK(cudaMalloc(&dout, n * sizeof(float)));
  g::plm::Run run;
  const bool flash = g::FLASH, fixed = g::DETERMINISTIC, bf = g::BF16, tf = g::TF32;
  g::setTf32(false);
  g::setDeterministic(compact);
  struct Result {
    double loss;
    std::vector<float> out, dhead, gradients;
  };
  int failed = 0;
  auto evaluate = [&](bool useBf) {
    g::setBf16(useBf);
    g::FLASH = useBf && flash;
    g::ARENA.reset();
    t.params.zeroGrad();
    g::plm::towerForward(t, run, dIds, dSeq, nullptr, R);
    if (run.finalSave.x != run.xs.back() || run.finalSave.mean != run.finalMean || run.finalSave.rstd != run.finalRstd) {
      fprintf(stderr, "Final norm lost the caller's saved statistics\n");
      ++failed;
    }
    Result result;
    result.out = g::host(run.out, n);
    result.loss = g::plm::headLoss(t, run.out, dTarget, count, dout, R);
    result.dhead = g::host(dout, n);
    g::plm::towerBackward(t, run, dout, dIds, dSeq, nullptr);
    result.gradients.reserve(t.params.count());
    for (const auto* p : t.params.all) {
      auto grad = g::host(p->g, p->n);
      result.gradients.insert(result.gradients.end(), grad.begin(), grad.end());
    }
    return result;
  };
  for (int i = 0; i < seeds; ++i) {
    const unsigned seed = 1u + (unsigned)i;
    randomise(t.params, seed, 0.55 / std::sqrt((double)width));
    const auto ref = evaluate(false);
    const auto got = evaluate(true);
    const double errY = g::relRms(got.out, ref.out), errD = g::relRms(got.dhead, ref.dhead);
    const double errG = g::relRms(got.gradients, ref.gradients);
    const double errL = std::abs(got.loss - ref.loss) / std::max(1.0, std::abs(ref.loss));
    const bool ok = errY <= 0.03 && errL <= 0.03 && errD <= 0.03 && errG <= 0.04;
    printf("%s C=%d D=%d seed=%u BF16 vs FP32 loss %.6g/%.6g relRMS out %.3g head-grad %.3g params %.3g %s\n",
           esm2 ? "ESM2" : "ESM-C", width, c.D, seed, got.loss, ref.loss, errY, errD, errG, ok ? "PASS" : "FAIL");
    if (!ok) ++failed;
  }
  if (esm2 && width == 128) {
    // The trainer uses (out, in) matrices. Freezing just fc1.weight must leave its bias gradient intact.
    auto b = t.blocks.back();
    b.qkv.trans = b.out.trans = b.fc1.trans = b.fc2.trans = true;
    auto biasGrad = [&]() {
      g::ARENA.reset();
      t.params.zeroGrad();
      auto sd = g::plm::towerSdpa(c, R, dSeq);
      auto* cs = g::plm::ropeTable(R, c.D, nullptr, c.ropeBase);
      auto s = g::plm::blockForward(c, b, run.xs.front(), nullptr, R, sd, cs);
      g::plm::blockBackward(c, b, s, dout, g::ARENA.get(n), R, sd);
      return g::host(b.fc1.b.g, b.fc1.N);
    };
    g::setDeterministic(true);
    const auto ref = biasGrad();
    b.fc1.w.g = nullptr;
    const auto got = biasGrad();
    bool ok = ref == got && std::any_of(ref.begin(), ref.end(), [](float v) { return v != 0; });
    printf("ESM2 BF16 fc1 bias gradient with frozen weight %s\n", ok ? "PASS" : "FAIL");
    if (!ok) ++failed;
  }
  g::FLASH = flash;
  g::setTf32(tf); g::setBf16(bf); g::setDeterministic(fixed);
  g::ARENA.reset();
  for (auto* p : t.params.all) { CK(cudaFree(p->w)); CK(cudaFree(p->g)); }
  for (float* p : run.xs) CK(cudaFree(p));
  CK(cudaFree(run.out)); CK(cudaFree(run.finalMean)); CK(cudaFree(run.finalRstd));
  CK(cudaFree(dout)); CK(cudaFree(dIds)); CK(cudaFree(dSeq)); CK(cudaFree(dTarget));
  return failed;
}
#endif

int main(int argc, char** argv) {
  std::string bundle = "model-esmc-600m-f32";
  int R = 67;
#ifndef GRAD_F64
  bool bfTest = false;
  int seeds = 3;
#endif
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (auto v = g::cli::value(a, "--bundle")) bundle = g::cli::path(a, v);
    else if (auto v = g::cli::value(a, "--rows")) R = g::cli::count(a, v);
#ifndef GRAD_F64
    else if (!strcmp(a, "--bf16")) bfTest = true;
    else if (auto v = g::cli::value(a, "--seeds")) seeds = g::cli::count(a, v);
#endif
    else g::cli::unknown(a);
  }
  if (R < 4) g::cli::refuse("--rows", "need a start and end token for each of two chains");
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  g::STREAM = STREAM;
  g::init();
  int failed = 0;
  // Keep the original split for the default input and a valid pair of chains for shorter ones.
  const int split = R >= 42 ? 40 : R / 2;
  std::vector<int> ids(R), seq(R);
  for (int r = 0; r < R; ++r) { ids[r] = 4 + (r % 20 * 13 + 5) % 20; seq[r] = r < split ? 0 : 1; }
  ids[0] = 0; ids[split - 1] = 2; ids[split] = 0; ids[R - 1] = 2;

#ifndef GRAD_F64
  if (bfTest) {
    if (seeds < 1) { fprintf(stderr, "Need at least one seed\n"); return 2; }
    failed += checkLoraMask();
    failed += checkWideNorm();
    for (int width : {128, 480}) for (bool esm2 : {false, true})
      failed += compareBfTower(R, ids, seq, esm2, width, seeds);
    printf("BF16 paired comparisons failed %d checks\n", failed);
    return failed ? 1 : 0;
  }
  // ---- 1. the forward against plm's esmcTower
  M.loadBundle(bundle, "c");
  int layers = 0;
  while (M.has("c/blocks/" + std::to_string(layers) + "/qkv/weights")) ++layers;
  g::plm::Tower t;
  t.cfg.C = (int)dimOf("c/final_norm/scale", 0);
  t.cfg.F = (int)dimOf("c/blocks/0/fc2/weights", 0);
  t.cfg.layers = layers;
  t.cfg.H = t.cfg.C / 64;
  t.cfg.vocab = (int)dimOf("c/embed/weights", 0);
  t.cfg.residual = 1 / sqrt(layers / 36.0);
  g::plm::allocTower(t);
  for (auto* p : t.params.all) toRealK<<<g::blocks(p->n), 256, 0, STREAM>>>(W("c/" + p->name), p->w, p->n);
  int *dIds = upInts(ids), *dSeq = upInts(seq);
  Esmc e{R, t.cfg.C, t.cfg.H, t.cfg.F, layers, 0, (float)sqrt(layers / 36.0)};
  std::vector<float> ref((size_t)R * t.cfg.C);
  esmcTower(e, dIds, dSeq, [&](int k, const float* x) {
    if (k == layers) CK(cudaMemcpyAsync(ref.data(), x, ref.size() * 4, cudaMemcpyDeviceToHost, STREAM));
  });
  CK(cudaStreamSynchronize(STREAM));
  g::plm::Run run;
  g::plm::towerForward(t, run, dIds, dSeq, nullptr, R);
  auto ours = g::host(run.out, ref.size());
  double e1 = g::relRms(ours, ref);
  printf("ESM-C (%s, %d layers, %d rows, 2 chains): training forward against plm's esmcTower %.3e\n",
         bundle.c_str(), layers, R, e1);
  if (!(e1 < 1e-4)) { printf("  <-- ABOVE 1e-4\n"); ++failed; }
#else
  // ---- 2. the backward, in float64, against differences of the same forward
  {
    g::plm::Tower t;
    t.cfg = g::plm::Config{};
    t.cfg.C = 128; t.cfg.H = 2; t.cfg.F = 192; t.cfg.layers = 2; t.cfg.vocab = 33; t.cfg.residual = 0.9;
    t.head.present = true;
    g::plm::allocTower(t);
    randomise(t.params, 1, 0.08);
    for (auto& x : ids) x %= t.cfg.vocab;
    failed += gradcheckTower(t, R, ids, seq, "ESM-C-shaped (swiglu, q/k norms, no biases)");
    adapters(t);
    failed += gradcheckTower(t, R, ids, seq, "ESM-C LoRA (Q/V and MLP, dropout)");
  }
  {
    g::plm::Tower t;
    t.cfg.C = 128; t.cfg.H = 2; t.cfg.F = 256; t.cfg.layers = 2; t.cfg.vocab = 33;
    t.cfg.swiglu = false; t.cfg.qkNorm = false; t.cfg.bias = true; t.cfg.finalOffset = true; t.cfg.embedScale = 0.88;
    t.cfg.trans = t.cfg.tied = true;
    t.head.present = true;
    g::plm::allocTower(t);
    randomise(t.params, 2, 0.08);
    failed += gradcheckTower(t, R, ids, seq, "ESM2-shaped (gelu, biases, tied decoder)");
    adapters(t);
    failed += gradcheckTower(t, R, ids, seq, "ESM2 LoRA (Q/V and MLP, dropout)");
  }
#endif
  printf("%s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}
