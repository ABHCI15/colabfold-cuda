// BF16 mode (bf16 storage and bf16 tensor cores where a module takes them, float accumulation) against float32 on
// the same block, weights and inputs: the AF2 Evoformer block (main and extra stacks) and the AF3 pairformer block,
// with masks that zero some rows and columns. Held by relative rms - the output, the input gradients, and every
// parameter gradient (all of them as one vector, and the worst single tensor) - because bf16's rounding is ~0.4% of
// an element and a 1% defect anywhere is 1% of something.
//   grad/test-bf16
#include <cstring>
#include <curand.h>
#define LF_TEST_TRI_CM 1
#define LF_TEST_GRID_BIAS 1
#include "af2.cuh"
#include "af3.cuh"
using namespace grad;

static curandGenerator_t gen;
static float* randn(size_t n, float sd) {
  float* p; GK(cudaMalloc(&p, ((n + 1) & ~1) * 4)); curandGenerateNormal(gen, p, (n + 1) & ~1, 0.f, sd); return p;
}
static std::vector<float> hostv(const float* d, size_t n) {
  std::vector<float> h(n); GK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); return h;
}
static float* mask(size_t rows, size_t cols, unsigned seed) {   // ~1 in 9 zero, a whole row and column zero
  std::vector<float> h(rows * cols);
  for (size_t i = 0; i < h.size(); ++i) h[i] = ((i * 2654435761u + seed) % 9) && i / cols != 1 && i % cols != 2 ? 1.f : 0.f;
  float* p; GK(cudaMalloc(&p, h.size() * 4)); GK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); return p;
}
struct Acc { double e = 0, y = 0; };
static double rms(const std::vector<float>& a, const std::vector<float>& b, Acc* acc = nullptr) {
  double e = 0, y = 0;
  for (size_t i = 0; i < a.size(); ++i) { e += (double)(a[i] - b[i]) * (a[i] - b[i]); y += (double)b[i] * b[i]; }
  if (acc) { acc->e += e; acc->y += y; }
  return sqrt(e / (y + 1e-30));
}
static int fails = 0;
static void report(const char* what, double r, double bar) {
  printf("  %-60s %.2e%s\n", what, r, r > bar ? "  <-- ABOVE" : "");
  fails += !(r <= bar);
}
// the arms' outputs and gradients, float then bf16, compared. Bars: PyTorch's own bf16 autocast against float32 on
// the same blocks (bench_torch_*_block.py, these shapes) is 2.7e-2 / 1.9e-2 on AF2's input gradients and 2.7e-2 on
// its parameters', 4.3e-3 / 4.9e-3 and 7.4e-3 on AF3's - that much is bf16, not a defect.
// Every packed role must keep its gradient when another one is frozen. Alternate which roles
// have null destinations, including the first, and check the original storage after each pass.
template <class RunBlock>
static void checkFrozen(const char* name, Params& ps, const std::vector<Param*>& weights, RunBlock run) {
  const bool fixed = DETERMINISTIC;
  setDeterministic(true);
  printf("%s selectively frozen projections\n", name);
  std::vector<float*> dst;
  for (Param* p : weights) dst.push_back(p->g);
  std::vector<std::vector<float>> ref(weights.size());
  double worst = 0;
  for (int mode = 0; mode < 3; ++mode) {
    ARENA.reset(); ps.zeroGrad();
    auto frozen = [mode](size_t i) { return mode == 1 + (int)(i % 2); };
    for (size_t i = 0; i < weights.size(); ++i) if (frozen(i)) weights[i]->g = nullptr;
    run();
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    for (size_t i = 0; i < weights.size(); ++i) {
      Param& p = *weights[i];
      p.g = dst[i];
      auto v = hostv(p.g, p.n);
      if (!mode) {
        Acc a; rms(v, v, &a);
        if (!(a.y > 0)) { fprintf(stderr, "empty reference gradient for %s\n", p.name.c_str()); ++fails; }
        ref[i] = std::move(v);
      } else if (frozen(i)) {
        for (float x : v) if (x != 0.f) { fprintf(stderr, "wrote frozen %s\n", p.name.c_str()); ++fails; break; }
      } else {
        const double e = rms(v, ref[i]);
        if (!(e <= 1e-6)) { fprintf(stderr, "retained gradient %s changed %.2e\n", p.name.c_str(), e); ++fails; }
        worst = std::max(worst, e);
      }
    }
  }
  printf("  worst retained gradient %.2e\n", worst);
  setDeterministic(fixed);
}

struct Run { std::vector<std::vector<float>> out, grads; };
static void compare(const char* name, Run& f, Run& b, const std::vector<Param*>& ps, const char* const* outNames,
                    double outBar, double inBar, double tensorBar) {
  printf("%s\n", name);
  for (size_t i = 0; i < f.out.size(); ++i) report(outNames[i], rms(b.out[i], f.out[i]), i < 2 ? outBar : inBar);
  Acc all; size_t count = 0;
  std::vector<Acc> per(ps.size());
  for (size_t i = 0; i < ps.size(); ++i) { rms(b.grads[i], f.grads[i], &per[i]); all.e += per[i].e; all.y += per[i].y; count += ps[i]->n; }
  report("every parameter gradient", sqrt(all.e / all.y), 1e-2);
  // a tensor's own: floored at 10% of the average gradient element, since some are exactly zero in exact arithmetic
  // (a LayerNorm offset feeding a softmax's logits only through a per-row constant) and rounding is all they hold.
  // AF2's transitions read ~5% here: bf16's rounding moves ReLU inputs across the kink (autocast's do the same)
  double worst = 0; std::string wn;
  for (size_t i = 0; i < ps.size(); ++i) {
    double r = sqrt(per[i].e / std::max(per[i].y, 1e-2 * ps[i]->n * all.y / count));
    if (r > worst) { worst = r; wn = ps[i]->name; }
  }
  char what[160]; snprintf(what, sizeof what, "worst tensor (%s)", wn.c_str());
  report(what, worst, tensorBar);
}

// Exercise the channel-major centre against the actual two-pass BF16 implementation.
// The legacy gradient partials span eight rows, the fused ones 32. Only dg and db may regroup sums.
static void checkTriCenter(int C, size_t rows, bool fixed) {
  Scratch scratch;
  const size_t n = rows * C;
  auto input = [&](size_t count, unsigned seed, bool cancel = false) {
    std::vector<float> a(count);
    for (float& v : a) {
      seed = 1664525u * seed + 1013904223u;
      v = ((int)(seed >> 24) - 128) * (1.f / 64);
    }
    // Two legacy blocks retain 2^-25 in db[0]. In one block it can round away before cancellation.
    if (cancel && rows == 9) {
      for (size_t r = 0; r < rows; ++r) a[r * C] = 0.f;
      a[0] = 1.f; a[C] = -1.f; a[8 * C] = 0x1p-25f;
    }
    float* p = ARENA.get(count);
    GK(cudaMemcpyAsync(p, a.data(), count * sizeof(float), cudaMemcpyHostToDevice, STREAM));
    GK(cudaStreamSynchronize(STREAM));
    return p;
  };
  setBf16(true);
  setDeterministic(fixed);
  LayerNorm ref;
  ref.C = C;
  ref.g.w = input(C, 17); ref.b.w = input(C, 33);
  ref.g.g = ARENA.zeros(C); ref.b.g = ARENA.zeros(C);
  LayerNorm got = ref;
  got.g.g = ARENA.zeros(C); got.b.g = ARENA.zeros(C);
  const bf* x = toBf(input(n, 57), n);
  const bf* dy = toBf(input(n, 73, true), n);
  const dim3 grid((unsigned)((rows + 31) / 32), C / 32), block(32, 8);
  float* row = ARENA.get(n);
  bf* y0 = bfGet(n); bf* dx0 = bfGet(n);
  channelsTBf<<<grid, block, 0, STREAM>>>(x, nullptr, row, rows, C, false, 1);
  LnSave s0 = lnForward(ref, row, y0, rows, true);
  float* dr = ARENA.get(n);
  lnBackward(ref, s0, dy, dr, rows, false);
  channelsTBf<<<grid, block, 0, STREAM>>>(dr, nullptr, dx0, rows, C, false, 0);

  bf* y = bfGet(n); bf* dx = bfGet(n);
  LnSave s{nullptr, ARENA.get(rows), ARENA.get(rows), bfGet(n)};
  const unsigned f = triCenterFwdRuns, b = triCenterBwdRuns;
  lnCenterFwdCmBf(got, x, y, s, rows);
  lnCenterBwdCmBf(got, s, dy, dx, rows);
  GK(cudaGetLastError()); GK(cudaStreamSynchronize(STREAM));
  printf("TriMul centre C=%d rows=%zu fixed=%d\n", C, rows, (int)fixed);
  if (triCenterFwdRuns != f + 1 || triCenterBwdRuns != b + 1) {
    fprintf(stderr, "Missing fused centre launch\n"); ++fails;
  }
  auto bytes = [&](const char* what, const void* a, const void* b0, size_t len) {
    std::vector<unsigned char> ha(len), hb(len);
    GK(cudaMemcpy(ha.data(), a, len, cudaMemcpyDeviceToHost));
    GK(cudaMemcpy(hb.data(), b0, len, cudaMemcpyDeviceToHost));
    if (ha != hb) { fprintf(stderr, "  %s differs from two-pass BF16\n", what); ++fails; }
  };
  bytes("mean", s.mean, s0.mean, rows * sizeof(float));
  bytes("rstd", s.rstd, s0.rstd, rows * sizeof(float));
  bytes("centred input", s.xb, s0.xb, n * sizeof(bf));
  bytes("output", y, y0, n * sizeof(bf));
  bytes("channel-major dx", dx, dx0, n * sizeof(bf));
  report("centre dg vs two-pass BF16", rms(hostv(got.g.g, C), hostv(ref.g.g, C)), 5e-5);
  const auto db = hostv(got.b.g, C), db0 = hostv(ref.b.g, C);
  report("centre db vs two-pass BF16", rms(db, db0), 5e-5);
  if (rows == 9) printf("  cancellation db[0] reference %.9g fused %.9g\n", db0[0], db[0]);
}

// Grid attention consumes a BF16 activation but projects the unrounded affine LN result in float.
// Use separate FP32 GEMMs and the old gridBiasK and swap01 as an independent layout and adjoint check.
static void checkGridBias(int n, int H, bool col, bool swap) {
  Scratch scratch;
  setBf16(false);   // (the reference's GEMMs in FP32: under BF16 cuBLAS rounds their operands)
  const int C = 128;
  const size_t rows = (size_t)n * n, count = rows * C, nh = rows * H;
  printf("grid bias n=%d H=%d column=%d swapBias=%d\n", n, H, col, swap);
  auto input = [&](size_t len, float sd) {
    float* p = ARENA.get(len);   // all lengths even
    if (curandGenerateNormal(gen, p, len, 0.f, sd) != CURAND_STATUS_SUCCESS) {
      fprintf(stderr, "grid bias input generation failed\n"); exit(1);
    }
    return p;
  };
  LayerNorm ref;
  ref.C = C;
  ref.g.w = input(C, 1.f); ref.b.w = input(C, .3f);
  ref.g.g = input(C, .5f); ref.b.g = input(C, .5f);
  LayerNorm got = ref;
  got.g.g = grad::cloneR(ref.g.g, C); got.b.g = grad::cloneR(ref.b.g, C);
  Linear proj;
  proj.K = C; proj.N = H; proj.hasBias = false;
  proj.w.w = input(C * H, .1f); proj.w.g = input(C * H, .5f);
  Param w = proj.w;
  w.g = grad::cloneR(proj.w.g, C * H);
  float *x = input(count, 1.f), *dnb = input(nh, 1.f);
  float *dx0 = input(count, .5f), *dx = grad::cloneR(dx0, count);
  const bf* dy = toBf(input(count, 1.f), count);

  float *row = ARENA.get(count), *raw = ARENA.get(nh), *nb0 = ARENA.get(nh);
  LnSave s0 = lnForward(ref, x, row, rows);
  proj.forward(row, raw, rows);
  af3::gridBiasK<<<blocks(nh), 256, 0, STREAM>>>(raw, nb0, n, H, swap, false);
  bf* y0 = toBf(row, count);
  const bf* dr = dy;
  if (col) {
    bf *t = bfGet(count), *u = bfGet(count);
    swap01(y0, t, n, n, C); y0 = t;
    swap01(dy, u, n, n, C); dr = u;
  }
  float *draw = ARENA.zeros(nh), *drow = ARENA.get(count);
  af3::gridBiasK<<<blocks(nh), 256, 0, STREAM>>>(draw, dnb, n, H, swap, true);
  bfToFK<<<blocks(count), 256, 0, STREAM>>>(dr, drow, count);
  proj.backward(row, draw, drow, rows, true);
  lnBackward(ref, s0, drow, dx0, rows, true);

  setBf16(true);
  bf* y = bfGet(count);
  float* nb = ARENA.get(nh);
  LnSave s = lnForwardPairBias(got, x, y, rows, w, nb, H, nullptr, swap ? n : 0, false, col ? n : 0);
  lnBackwardPairBias(got, s, dy, dx, rows, true, dnb, w, H, swap ? n : 0, col ? n : 0);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  std::vector<unsigned short> a(count), b(count);
  GK(cudaMemcpy(a.data(), y0, count * sizeof(bf), cudaMemcpyDeviceToHost));
  GK(cudaMemcpy(b.data(), y, count * sizeof(bf), cudaMemcpyDeviceToHost));
  if (a != b) { fprintf(stderr, "grid BF16 activation differs from LN plus swap01\n"); ++fails; }
  report("grid nb", rms(hostv(nb, nh), hostv(nb0, nh)), 5e-5);
  report("grid accumulated dx", rms(hostv(dx, count), hostv(dx0, count)), 5e-5);
  report("grid accumulated dg", rms(hostv(got.g.g, C), hostv(ref.g.g, C)), 5e-5);
  report("grid accumulated db", rms(hostv(got.b.g, C), hostv(ref.b.g, C)), 5e-5);
  report("grid accumulated dw", rms(hostv(w.g, C * H), hostv(proj.w.g, C * H)), 5e-5);
}

// Verify lnBackward with BF16 saveBf=true (s.xb != nullptr, s.x == nullptr) on widths outside LNREGB
// (e.g. 48, 288, 512, 768) for both float* and bf* dy, deterministic and non-deterministic, accumulate false/true.
static void checkLnSaveBfFallback() {
  const bool oldBf = BF16, oldFixed = DETERMINISTIC;
  const size_t rows = 33;
  for (int C : {48, 288, 512, 768}) {
    for (bool fixed : {false, true}) {
      for (bool accum : {false, true}) {
        Scratch sc;
        setDeterministic(fixed);
        const size_t n = rows * (size_t)C;
        std::vector<float> hX(n), hDy(n), hG(C), hB(C), hDx0(n);
        unsigned seed = (unsigned)(C * 131 + (fixed ? 17 : 3) + (accum ? 59 : 11));
        auto nextF = [&]() {
          seed = 1664525u * seed + 1013904223u;
          return ((int)(seed >> 24) - 128) * (1.f / 64.f);
        };
        // Add a non-zero row mean (+5.0) so double-subtracting mean would fail loudly.
        for (size_t i = 0; i < n; ++i) {
          hX[i] = 5.f + nextF();
          hDy[i] = nextF();
          hDx0[i] = accum ? (0.5f + 0.25f * nextF()) : 0.f;
        }
        for (int c = 0; c < C; ++c) { hG[c] = 1.f + 0.2f * nextF(); hB[c] = 0.3f * nextF(); }
        float *x = ARENA.get(n), *dy = ARENA.get(n), *g = ARENA.get(C), *b = ARENA.get(C);
        GK(cudaMemcpy(x, hX.data(), n * 4, cudaMemcpyHostToDevice));
        GK(cudaMemcpy(dy, hDy.data(), n * 4, cudaMemcpyHostToDevice));
        GK(cudaMemcpy(g, hG.data(), C * 4, cudaMemcpyHostToDevice));
        GK(cudaMemcpy(b, hB.data(), C * 4, cudaMemcpyHostToDevice));
        const bf* dyBf = toBf(dy, n);

        // Float reference (saveBf = false)
        setBf16(false);
        LayerNorm ref; ref.C = C; ref.saveBf = false;
        ref.g.w = g; ref.b.w = b;
        ref.g.g = ARENA.zeros(C); ref.b.g = ARENA.zeros(C);
        float *yRef = ARENA.get(n), *dxRef = ARENA.get(n);
        GK(cudaMemcpy(dxRef, hDx0.data(), n * 4, cudaMemcpyHostToDevice));
        LnSave sRef = lnForward(ref, x, yRef, rows);
        lnBackward(ref, sRef, dy, dxRef, rows, accum);
        GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
        const auto refDx = hostv(dxRef, n), refDg = hostv(ref.g.g, C), refDb = hostv(ref.b.g, C);

        // BF16 saveBf = true -> s.xb != nullptr, s.x == nullptr; test both float* dy and bf* dy overloads.
        setBf16(true);
        for (bool bfDy : {false, true}) {
          LayerNorm got; got.C = C; got.saveBf = true;
          got.g.w = g; got.b.w = b;
          got.g.g = ARENA.zeros(C); got.b.g = ARENA.zeros(C);
          float *yGot = ARENA.get(n), *dxGot = ARENA.get(n);
          GK(cudaMemcpy(dxGot, hDx0.data(), n * 4, cudaMemcpyHostToDevice));
          LnSave sGot = lnForward(got, x, yGot, rows);
          if (!sGot.xb || sGot.x) {
            fprintf(stderr, "lnForward(saveBf=true) did not save centred xb (C=%d)\n", C);
            ++fails;
          }
          if (bfDy) lnBackward(got, sGot, dyBf, dxGot, rows, accum);
          else lnBackward(got, sGot, dy, dxGot, rows, accum);
          GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
          char lbl[128];
          snprintf(lbl, sizeof lbl, "lnSaveBf C=%d fixed=%d acc=%d bfDy=%d dx", C, (int)fixed, (int)accum, (int)bfDy);
          report(lbl, rms(hostv(dxGot, n), refDx), 1.5e-2);
          snprintf(lbl, sizeof lbl, "lnSaveBf C=%d fixed=%d acc=%d bfDy=%d dg", C, (int)fixed, (int)accum, (int)bfDy);
          report(lbl, rms(hostv(got.g.g, C), refDg), 1.5e-2);
          snprintf(lbl, sizeof lbl, "lnSaveBf C=%d fixed=%d acc=%d bfDy=%d db", C, (int)fixed, (int)accum, (int)bfDy);
          report(lbl, rms(hostv(got.b.g, C), refDb), 1.5e-2);
        }
      }
    }
  }
  setDeterministic(oldFixed); setBf16(oldBf);
}

int main(int argc, char** argv) {
  init();
  if (argc > 1 && !strcmp(argv[1], "--no-flash")) FLASH = false;   // (which half of BF16 a difference comes from)
  curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
  // main, extra, main with training dropout (the same masks both arms), and main with its residual states in bf16
  // (Block::bf16Res, opt-in: held to twice the bars - bindcraft2 measured its bf16 chain at twice the error)
  for (int arm = 0; arm < 4; ++arm) {
    const bool extra = arm == 1;
    curandSetPseudoRandomGeneratorSeed(gen, 3);
    const int L = 72, S = 40;
    af2::Block b; b.extra = extra; b.Cm = extra ? 64 : 256;
    b.dropout = arm == 2; b.dropSeed = 9; b.bf16Res = arm == 3;
    af2::forEachParam(b, [&](const std::string& n, Param& p, size_t len) {
      p.name = n; p.n = len; p.w = randn(len, 0.05f); GK(cudaMalloc(&p.g, len * 4)); b.params.add(p); });
    for (auto* p : b.params.all)
      if (p->name.find("/scale") != std::string::npos) { std::vector<float> one(p->n, 1.f); GK(cudaMemcpy(p->w, one.data(), p->n * 4, cudaMemcpyHostToDevice)); }
    size_t mr = (size_t)S * L * b.Cm, pr = (size_t)L * L * 128;
    float *msa = randn(mr, 1.f), *pair = randn(pr, 1.f), *ctm = randn(mr, 1.f), *ctp = randn(pr, 1.f);
    float *mm = mask(S, L, 1), *pm = mask(L, L, 5);
    float *mo, *po, *dm, *dp;
    GK(cudaMalloc(&mo, mr * 4)); GK(cudaMalloc(&po, pr * 4)); GK(cudaMalloc(&dm, mr * 4)); GK(cudaMalloc(&dp, pr * 4));
    Run r[2];
    for (int bfa = 0; bfa < 2; ++bfa) {
      setBf16(bfa == 1);
      b.params.zeroGrad(); ARENA.reset();
      af2::BlockSave s = af2::blockForward(b, msa, pair, mm, pm, mo, po, S, L);
      af2::blockBackward(b, s, mm, pm, ctm, ctp, dm, dp);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      r[bfa].out = {hostv(mo, mr), hostv(po, pr), hostv(dm, mr), hostv(dp, pr)};
      for (auto* p : b.params.all) r[bfa].grads.push_back(hostv(p->g, p->n));
    }
    const char* names[] = {"msa out", "pair out", "d msa", "d pair"};
    const double k = arm == 3 ? 2 : 1;
    compare(arm == 1 ? "AF2 extra block (L 72, S 40, Cm 64)" : arm == 2 ? "AF2 block with dropout"
            : arm == 3 ? "AF2 block, bf16 residual states (2x the bars)" : "AF2 block (L 72, S 40, Cm 256)",
            r[0], r[1], b.params.all, names,
            k * 1e-2, k * 3.5e-2, k * 8e-2);
    if (arm == 0) for (bool bf16 : {false, true}) {
      setBf16(bf16);
      auto& a = b.row.at;
      checkFrozen(bf16 ? "AF2 BF16" : "AF2 FP32", b.params, {&a.wq, &a.wk, &a.wv, &a.wg}, [&] {
        auto s = af2::blockForward(b, msa, pair, mm, pm, mo, po, S, L);
        af2::blockBackward(b, s, mm, pm, ctm, ctp, dm, dp);
      });
    }
  }
  {
    // A STACK (af2::Stack, 3 blocks). Its BF16 backward keeps the running gradients bf16 from block to block, which a
    // block's own blockBackward would round them to on entry anyway; its keep tiers run the last blocks' backward on
    // their forward's saves, with no replay; and its bf16 carry rounds the residual stream to bf16 between blocks.
    // The first two compute what they replace - not bitwise, the attention's dQ and the LayerNorms' parameter
    // gradients being float atomics, so they are held to the stack's own run-to-run difference - and the carry is
    // held to float32 at the bars the blocks above are.
    curandSetPseudoRandomGeneratorSeed(gen, 5);
    const int L = 40, S = 24, nb = 3;
    af2::Stack st; st.blocks.resize(nb);
    std::vector<Param*> all;
    for (int i = 0; i < nb; ++i) {
      af2::Block& b = st.blocks[i];
      af2::forEachParam(b, [&](const std::string& n, Param& p, size_t len) {
        p.name = n; p.n = len; p.w = randn(len, 0.05f); GK(cudaMalloc(&p.g, len * 4)); b.params.add(p); all.push_back(&p); });
    }
    size_t mr = (size_t)S * L * 256, pr = (size_t)L * L * 128;
    float *msa = randn(mr, 1.f), *pair = randn(pr, 1.f), *ctm = randn(mr, 1.f), *ctp = randn(pr, 1.f);
    float *mm = mask(S, L, 1), *pm = mask(L, L, 5);
    float *dm, *dp, *mo, *po;
    GK(cudaMalloc(&dm, mr * 4)); GK(cudaMalloc(&dp, pr * 4)); GK(cudaMalloc(&mo, mr * 4)); GK(cudaMalloc(&po, pr * 4));
    // arms: 0 1 2 no carry, no keep: the stack, blockBackward chained by hand, the stack again; 3 no carry, keep;
    // 4 5 carry, no keep and keep; 6 float32; 7 on a stream of its own, so the blocks' backwards are CUDA graphs;
    // 8 9 a budget that buys no whole block, only the graded keep (blocks 1 and 2's attention outputs), launched and
    // as graphs
    struct Arm { bool bf, carry, manual; size_t keep; bool stream = false; };
    const Arm arms[10] = {{true, false, false, 0}, {true, false, true, 0}, {true, false, false, 0}, {true, false, false, SIZE_MAX},
                          {true, true, false, 0}, {true, true, false, SIZE_MAX}, {false, false, false, 0},
                          {true, false, false, 0, true}, {true, false, false, 16u << 20}, {true, false, false, 16u << 20, true}};
    Run got[10];
    for (int a = 0; a < 10; ++a) {
      if (arms[a].stream) { GK(cudaStreamCreateWithFlags(&STREAM, cudaStreamNonBlocking)); GB(cublasSetStream(BLAS, STREAM)); }
      setBf16(arms[a].bf);
      st.bf16Carry = arms[a].carry; st.keepBytes = arms[a].keep;
      for (auto& b : st.blocks) b.params.zeroGrad();
      ARENA.reset();
      st.forward(msa, pair, mm, pm, S, L);
      if (arms[a].keep == SIZE_MAX && st.keptBlocks() != nb - 1) { printf("  keep tiers kept %zu of %d blocks\n", st.keptBlocks(), nb - 1); fails++; }
      if (arms[a].keep && arms[a].keep != SIZE_MAX && (st.keptBlocks() != 0 || st.graded != (size_t)nb - 1)) {
        printf("  graded keep: %zu whole, %zu graded (want 0, %d)\n", st.keptBlocks(), st.graded, nb - 1); fails++;
      }
      GK(cudaStreamSynchronize(STREAM));   // (hostv copies on the legacy stream, which does not wait for a non-blocking one)
      got[a].out = {hostv(st.msaIn.back(), mr), hostv(st.pairIn.back(), pr)};
      // (on STREAM: a device-to-device cudaMemcpy returns before it completes, on the legacy stream, which a
      // non-blocking STREAM does not wait for - the backward read the previous arm's gradients one run in four)
      GK(cudaMemcpyAsync(dm, ctm, mr * 4, cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(dp, ctp, pr * 4, cudaMemcpyDeviceToDevice, STREAM));
      if (!arms[a].manual) st.backward(mm, pm, dm, dp);
      else
        for (int i = nb; i-- > 0;) {
          Scratch sc;
          af2::BlockSave s = af2::blockForward(st.blocks[i], st.msaIn[i], st.pairIn[i], mm, pm, mo, po, S, L);
          af2::blockBackward(st.blocks[i], s, mm, pm, dm, dp, dm, dp);
        }
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      got[a].out.push_back(hostv(dm, mr)); got[a].out.push_back(hostv(dp, pr));
      for (auto* p : all) got[a].grads.push_back(hostv(p->g, p->n));
      if (arms[a].stream) { GK(cudaStreamSynchronize(STREAM)); STREAM = 0; GB(cublasSetStream(BLAS, STREAM)); }
    }
    auto worstRel = [&](const Run& x, const Run& y) {   // the worst output's or tensor's relative rms
      double w = 0;
      for (size_t t = 0; t < x.out.size(); ++t) w = std::max(w, rms(x.out[t], y.out[t]));
      for (size_t t = 0; t < x.grads.size(); ++t) w = std::max(w, rms(x.grads[t], y.grads[t]));
      return w;
    };
    const double self = worstRel(got[0], got[2]);
    printf("AF2 BF16 stack (3 blocks), run to run %.2e; against it, by the same bar (2x + 1e-6):\n", self);
    report("bf16 between blocks, against blockBackward's float", worstRel(got[0], got[1]), 2 * self + 1e-6);
    report("keep tiers, against replaying every block", worstRel(got[0], got[3]), 2 * self + 1e-6);
    report("keep tiers with the bf16 carry, against replaying", worstRel(got[4], got[5]), 2 * self + 1e-6);
    report("each block's backward a CUDA graph, against launched", worstRel(got[0], got[7]), 2 * self + 1e-6);
    report("graded keep (attention outputs only), against replaying", worstRel(got[0], got[8]), 2 * self + 1e-6);
    report("graded keep, each backward a CUDA graph", worstRel(got[0], got[9]), 2 * self + 1e-6);
    const char* names[] = {"msa out", "pair out", "d msa", "d pair"};
    compare("AF2 stack (3 blocks, L 40, S 24) with the bf16 carry", got[6], got[4], all, names, 1e-2, 3.5e-2, 8e-2);
  }
  {
    curandSetPseudoRandomGeneratorSeed(gen, 4);
    const int n = 80, Cz = 128, Cs = 384, Hp = 4, Dp = 32, Hs = 16, Ds = 24;
    af3::Pairformer b; af3::Dialect d; Params ps;
    af3::forEachParam(b, "blk", Cz, Cs, Hp, Dp, Hs, Ds, 4, 4, false, true, [&](const std::string& nm, Param& p, size_t len) {
      p.name = nm; p.n = len; p.w = randn(len, 0.05f); GK(cudaMalloc(&p.g, len * 4)); ps.add(p); });
    for (auto* p : ps.all)
      if (p->name.find("Scale") != std::string::npos) { std::vector<float> one(p->n, 1.f); GK(cudaMemcpy(p->w, one.data(), p->n * 4, cudaMemcpyHostToDevice)); }
    size_t nn = (size_t)n * n;
    float *pair = randn(nn * Cz, 1.f), *sing = randn((size_t)n * Cs, 1.f), *ctp = randn(nn * Cz, 1.f), *cts = randn((size_t)n * Cs, 1.f);
    float *pm = mask(n, n, 7), *seq = mask(1, n, 9);
    float *po, *so, *dp, *ds;
    GK(cudaMalloc(&po, nn * Cz * 4)); GK(cudaMalloc(&so, (size_t)n * Cs * 4)); GK(cudaMalloc(&dp, nn * Cz * 4)); GK(cudaMalloc(&ds, (size_t)n * Cs * 4));
    Run r[3];
    for (int arm = 0; arm < 3; ++arm) {
      setBf16(arm >= 1);
      ps.zeroGrad(); ARENA.reset();
      auto s = af3::pairformerForward(b, d, pair, sing, pm, pm, seq, nullptr, po, so, n);
      if (s.sa.bf != (arm != 0) || (s.sa.bf && (!s.sa.W || !s.sa.og))) {
        fprintf(stderr, "pairformer missed single attention precision arm %d\n", arm); ++fails;
      }
      af3::pairformerBackward(b, d, s, pm, pm, seq, ctp, cts, dp, ds, nullptr);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      r[arm].out = {hostv(po, nn * Cz), hostv(so, (size_t)n * Cs), hostv(dp, nn * Cz), hostv(ds, (size_t)n * Cs)};
      for (auto* p : ps.all) r[arm].grads.push_back(hostv(p->g, p->n));
    }
    const char* names[] = {"pair out", "single out", "d pair", "d single"};
    compare("AF3 pairformer block (n 80)", r[0], r[1], ps.all, names, 1e-2, 1e-2, 3e-2);
    auto& grid = b.grid2;
    auto& att = b.single;
    auto& tri = b.triOut;
    checkFrozen("AF3 BF16", ps, {&grid.q.w, &grid.k.w, &grid.v.w, &grid.gate.w,
                &att.q.w, &att.k.w, &att.v.w, &att.gate.w, &tri.proj.w, &tri.gate.w, &tri.gating.w}, [&] {
      auto s = af3::pairformerForward(b, d, pair, sing, pm, pm, seq, nullptr, po, so, n);
      af3::pairformerBackward(b, d, s, pm, pm, seq, ctp, cts, dp, ds, nullptr);
    });
    // ...and bf16 against itself, the same block twice - reported, not held: the forward repeats to the bit, the
    // backward to the float atomics' last bits (the flash backward's dq, the LayerNorm reductions) as bf16 rounds them -
    // 0 or ~1e-3 in d pair as the atomics happen to land, which a 48-block trunk carries to bf16's own resolution
    printf("AF3 pairformer block (n 80), bf16 twice\n");
    for (int i = 0; i < 4; ++i) printf("  %-60s %.2e\n", names[i], rms(r[2].out[i], r[1].out[i]));
    double worst = 0; std::string wn; Acc all;
    for (size_t i = 0; i < ps.all.size(); ++i) { Acc a; rms(r[2].grads[i], r[1].grads[i], &a); all.e += a.e; all.y += a.y;
      const double t = sqrt(a.e / std::max(a.y, 1e-30)); if (t > worst) { worst = t; wn = ps.all[i]->name; } }
    printf("  %-60s %.2e\n  worst tensor (%s) %.2e\n", "every parameter gradient", sqrt(all.e / all.y), wn.c_str(), worst);

    // Isolate the parallel single track (constant gate offset, float pair gradient), an odd tail,
    // and a separate additive bias and its head-summed gradient. Reuse prefixes of the n=80 inputs.
    const int m = 37;
    const size_t mm = (size_t)m * m, sc = (size_t)m * Cs, pc = mm * Cz;
    b.single.gateConst = 1;
    Run one[2];
    const bool oldDet = DETERMINISTIC;
    setDeterministic(true);
    for (int arm = 0; arm < 2; ++arm) {
      setBf16(arm != 0);
      ARENA.reset(); ps.zeroGrad();
      float *out = ARENA.zeros(sc), *dx = ARENA.zeros(sc), *dz = ARENA.zeros(pc), *de = ARENA.zeros(mm);
      auto s = af3::singleForward(b.single, sing, pair, seq, ctp, out, m);
      if (s.bf != (arm != 0)) { fprintf(stderr, "single attention missed requested precision\n"); ++fails; }
      af3::singleBackward(b.single, s, seq, cts, dx, dz, de);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      one[arm].out = {hostv(out, sc), hostv(dx, sc), hostv(dz, pc), hostv(de, mm),
                      hostv(b.single.q.b.g, Hs * Ds), hostv(b.single.pairProj.w.g, Cz * Hs)};
    }
    setDeterministic(oldDet);
    const char* what[] = {"update", "d single", "d pair", "d extra", "d query bias", "d pair projection"};
    printf("AF3 single attention (n 37, gate +1, extra, fixed reductions)\n");
    for (int i = 0; i < 6; ++i) report(what[i], rms(one[1].out[i], one[0].out[i]), 3e-2);
  }
  // Count only launches from the existing AF2/AF3 blocks here, before invoking the helpers directly.
  if (!triCenterFwdRuns || !triCenterBwdRuns) {
    fprintf(stderr, "BF16 blocks missed fused centre (forward %u, backward %u)\n", triCenterFwdRuns, triCenterBwdRuns);
    ++fails;
  }
  if (af3::gridBiasFwdSeen != 3 || af3::gridBiasBwdSeen != 3) {
    fprintf(stderr, "BF16 grid missing row or column fusion (forward mask %u, backward %u)\n",
            af3::gridBiasFwdSeen, af3::gridBiasBwdSeen);
    ++fails;
  }
  const bool oldBf = BF16, oldFixed = DETERMINISTIC;
  ARENA.reset();
  setDeterministic(false);
  checkGridBias(17, 4, false, false);
  checkGridBias(17, 4, true, false);
  setDeterministic(true);
  checkGridBias(257, 8, true, true);   // 65 rows per full block, crosses a backward tile
  for (bool fixed : {false, true}) {
    checkTriCenter(32, 32769, fixed);   // one CTA reuses the tile
    checkTriCenter(64, 1, fixed);
    checkTriCenter(96, 9, fixed);
    checkTriCenter(128, 33, fixed);
    checkTriCenter(256, 31, fixed);
  }
  checkLnSaveBfFallback();
  setDeterministic(oldFixed); setBf16(oldBf);
  printf(fails ? "FAIL\n" : "PASS\n");
  return fails ? 1 : 0;
}
