// The grid attention's forward on tcgen05 (flash_tc5.cuh's gridFwdTc and gridFwdTcTma) against gridFwdBf, on the same
// inputs as the pairformer hands them (af3.cuh's gridForwardBf: q, k, v and the raw gate side by side in one
// [n n, 4 H D] bf16 buffer, a pair bias [H, n, n] every row shares, a key mask a row) - every output: o, the gate's
// sigmoid written back over it, o g, and the log-sum-exp pair. B200 only (a binary with sm_100a code):
//
//   Run once with -DLF_GRAD_TC5_OPT=1 (TMA, default) and once with -DLF_GRAD_TC5_OPT=0 (cp.async).
//   nvcc -std=c++17 -arch=sm_100a -O2 grad/test_tc5_attn.cu -o test-tc5-attn -lcublas -lcublasLt -lcurand && ./test-tc5-attn
#include "ops.cuh"
#include <curand.h>
#include <algorithm>
using namespace grad;
static uint16_t toBf(float x) { uint32_t u; memcpy(&u, &x, 4); return (uint16_t)(u >> 16); }   // (truncated: any bf16 input)
static float fromBf(uint16_t x) { uint32_t u = (uint32_t)x << 16; float f; memcpy(&f, &u, 4); return f; }

// Q and K are zero. Two constant groups of keys give a closed-form weighted mean:
// large values at 2^100, a small e^-80 tail weight (-80 * log2(e) - LAZY = -123.4 > -126, above ex2.approx.ftz's
// subnormal flush), a common logit offset (0x1p12 keeps mx / log2(e) sub-millinat in float32) checked through
// backwardBf's separate reads of the saved (lse0, lse1) pair, and a three-query 0 / +0.75 step bias in both key
// orders (constant V = 1, dO = 1: within BF16 weight rounding 1/128 on forward and 3e-3 on shared bias gradient).
static int rangeChecks() {
  struct Case { const char* name; int n, split; float bias0, bias1, v0, v1; int bwdMode; };
  // bwdMode: 0 = forward + lse sum; 1 = uniform dV == 1 check; 2 = constant-V step-bias dbias check
  constexpr float large = 0x1p100f;
  int fails = 0;
  for (Case c : {Case{"control",      256,  64, 0.f,      4.f,     1.f,   1.f,   0},
                 Case{"large128",     128,  64, 0.f,      4.f,     large, large, 0},
                 Case{"large256",     256,  64, 0.f,      4.f,     large, large, 0},
                 Case{"tail80",       256,  64, 0.f,    -80.f,     0.f,   large, 0},
                 Case{"uniform",      256,  64, 0.f,      0.f,     1.f,   1.f,   1},
                 Case{"offset",       256,  64, 0x1p12f,  0x1p12f, 1.f,   1.f,   1},
                 Case{"step075_asc",  256,  64, 0.f,      0.75f,   1.f,   1.f,   2},
                 Case{"step075_desc", 256, 192, 0.75f,    0.f,     1.f,   1.f,   2}}) {
    Scratch scratch;
    constexpr int B = 3, D = 32;
    const int n = c.n, rows = B * n, count = rows * D;
    const double a0 = (double)c.split, a1 = (n - c.split) * std::exp(double(c.bias1) - c.bias0);
    const double expected = (a0 * c.v0 + a1 * c.v1) / (a0 + a1);
    const float expectedLse = float(c.bias0 + std::log(a0 + a1));
    std::vector<float> bias((size_t)n * n);
    std::vector<uint16_t> values(count);
    for (int r = 0; r < n; ++r)
      for (int k = 0; k < n; ++k) bias[(size_t)r * n + k] = k < c.split ? c.bias0 : c.bias1;
    for (int i = 0; i < count; ++i) values[i] = toBf((i / D) % n < c.split ? c.v0 : c.v1);
    float* db = ARENA.get(bias.size());
    bf *q = bfZeros(count), *k = bfZeros(count), *v = bfGet(count), *out = bfGet(count);
    float* lse = ARENA.get(2 * rows);
    GK(cudaMemcpy(db, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    GK(cudaMemcpy(v, values.data(), count * sizeof(bf), cudaMemcpyHostToDevice));
    Sdpa a;
    a.B = B; a.Q = a.K = n; a.H = 1; a.D = D; a.scale = 1.f / sqrtf(float(D));
    a.bias[0] = Bias{db, 0, 0, n, nullptr};
    for (bool tc : {false, true}) {
      GK(cudaMemsetAsync(out, 0xff, count * sizeof(bf), STREAM));
      GK(cudaMemsetAsync(lse, 0xff, 2 * rows * sizeof(float), STREAM));
      if (!flash::gridForwardBf(a, q, D, k, D, v, D, out, D, lse, nullptr, D, nullptr, D, tc)) {
        std::fprintf(stderr, "declined %s tc=%d\n", c.name, tc);
        return 1;
      }
      GK(cudaStreamSynchronize(STREAM));
      GK(cudaGetLastError());
      std::vector<uint16_t> got(count);
      std::vector<float> ls(2 * rows);
      GK(cudaMemcpy(got.data(), out, count * sizeof(bf), cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(ls.data(), lse, 2 * rows * sizeof(float), cudaMemcpyDeviceToHost));
      const float first = fromBf(got[0]);
      double eo = 0, el = 0, ebwd = 0;
      for (auto bits : got) {
        const double error = std::fabs(fromBf(bits) / expected - 1.);
        eo = std::isfinite(error) ? std::max(eo, error) : INFINITY;
      }
      for (int i = 0; i < rows; ++i) {
        const double error = std::fabs(double(ls[i] + ls[rows + i]) - expectedLse);
        el = std::isfinite(error) ? std::max(el, error) : INFINITY;
      }
      if (c.bwdMode > 0) {
        bf* dout = bfGet(count);
        std::vector<uint16_t> ones(count, toBf(1.f));
        GK(cudaMemcpy(dout, ones.data(), count * sizeof(bf), cudaMemcpyHostToDevice));
        std::vector<float> dot(rows, 0.f);
        for (int r = 0; r < rows; ++r) {
          double s = 0;
          for (int d = 0; d < D; ++d) s += (double)fromBf(got[(size_t)r * D + d]);
          dot[r] = (float)s;
        }
        float *di = ARENA.get(rows), *dq = ARENA.get(count), *dk = ARENA.get(count), *dv = ARENA.get(count);
        float* dnb = c.bwdMode == 2 ? ARENA.zeros((size_t)n * n) : nullptr;
        GK(cudaMemcpy(di, dot.data(), rows * sizeof(float), cudaMemcpyHostToDevice));
        GK(cudaMemsetAsync(dq, 0, count * sizeof(float), STREAM));
        GK(cudaMemsetAsync(dv, 0xff, count * sizeof(float), STREAM));
        Sdpa b = a; b.bias[0].grad = dnb;
        flash::backwardBf<D>(b, q, D, k, D, v, D, dout, D, lse, di, dq, D, dk, D, dv, D, false, false);
        GK(cudaStreamSynchronize(STREAM));
        GK(cudaGetLastError());
        // Constant V makes dBias zero even when the reconstructed probabilities
        // have the wrong mass. With unit dO, dV is n copies of the BF16 probability.
        auto expectedDv = [&](float bias) {
          float p = (float)(std::exp(double(bias) - c.bias0) / (a0 + a1));
          uint32_t bits; memcpy(&bits, &p, 4);
          bits += 0x7fffu + ((bits >> 16) & 1u);   // round to nearest, ties to even
          return n * double(fromBf((uint16_t)(bits >> 16)));
        };
        const double dv0 = expectedDv(c.bias0), dv1 = expectedDv(c.bias1);
        std::vector<float> gradV(count);
        GK(cudaMemcpy(gradV.data(), dv, count * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < count; ++i) {
          const double ref = (i / D) % n < c.split ? dv0 : dv1;
          const double error = std::fabs(double(gradV[i]) - ref);
          ebwd = std::isfinite(error) ? std::max(ebwd, error) : INFINITY;
        }
        if (c.bwdMode == 2) {
          std::vector<float> gradB((size_t)n * n);
          GK(cudaMemcpy(gradB.data(), dnb, gradB.size() * sizeof(float), cudaMemcpyDeviceToHost));
          for (float x : gradB) ebwd = std::isfinite(x) ? std::max(ebwd, std::fabs(double(x))) : INFINITY;
        }
      }
      const double eoBar = (c.bwdMode == 2 && tc) ? 0. : 1. / 128;
      const double elBar = 1e-3;
      const double bwdBar = (c.bwdMode == 2 && tc) ? 1e-6 : (c.bwdMode == 2 ? 3e-3 : 1e-3);
      const bool pass = eo <= eoBar && el < elBar && ebwd < bwdBar;
      std::printf("  %-12s tc=%d out=%10.5g rel=%.3e lse_err=%.3e bwd_err=%.3e  %s\n",
                  c.name, tc, first, eo, el, ebwd, pass ? "PASS" : "FAIL");
      fails += !pass;
    }
  }
  return fails;
}

int main() {
  init();
  if (!flash::tc5::ready()) { printf("this device or binary has no tcgen05 (sm_100a): SKIP\n"); return 0; }
  printf("testing %s\n", LF_GRAD_TC5_OPT ? "TMA (LF_GRAD_TC5_OPT=1)" : "TC (LF_GRAD_TC5_OPT=0)");
  curandGenerator_t gen; curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT); curandSetPseudoRandomGeneratorSeed(gen, 5);
  struct Case { int n; float sd; bool holes, deadRow; };
  int fails = rangeChecks();
  for (Case c : {Case{64, 1.f, false, false}, Case{100, 1.f, true, false}, Case{192, 2.f, true, true}, Case{257, 1.f, true, false},
                 Case{384, 3.f, true, true}, Case{512, 1.f, true, false}}) {
    const int n = c.n, H = 4, D = 32, HD = H * D, P = 4 * HD;
    const size_t nn = (size_t)n * n;
    // inputs: qkvg (bf16), the pair bias (float) and the key mask
    float* f; GK(cudaMalloc(&f, nn * P * 4)); curandGenerateNormal(gen, f, nn * P, 0.f, c.sd);
    std::vector<float> hf(nn * P); GK(cudaMemcpy(hf.data(), f, nn * P * 4, cudaMemcpyDeviceToHost));
    std::vector<uint16_t> hq(nn * P); for (size_t i = 0; i < hq.size(); ++i) hq[i] = toBf(hf[i]);
    float* nb; GK(cudaMalloc(&nb, (size_t)H * nn * 4)); curandGenerateNormal(gen, nb, (size_t)H * nn, 0.f, c.sd);
    std::vector<float> hm(nn, 1.f);
    for (int b = 0; b < n; ++b)
      for (int k = 0; k < n; ++k) {
        if (c.holes && (b * 7 + k * 13) % 11 == 0) hm[(size_t)b * n + k] = 0.f;
        if (c.deadRow && b == n / 2) hm[(size_t)b * n + k] = 0.f;
      }
    float* m; GK(cudaMalloc(&m, nn * 4)); GK(cudaMemcpy(m, hm.data(), nn * 4, cudaMemcpyHostToDevice));
    Sdpa a; a.B = n; a.H = H; a.Q = n; a.K = n; a.D = D; a.scale = 1 / sqrtf((float)D); a.keyMask = m;
    a.bias[0] = Bias{nb, 0, (long long)nn, n, nullptr};
    // the two forms, each on its own copy (the gate's sigmoid is written over the raw gate)
    struct Out { std::vector<uint16_t> o, og, g; std::vector<float> lse; };
    auto run = [&](bool tc) {
      uint16_t *qkvg, *o, *og; float* lse;
      GK(cudaMalloc(&qkvg, nn * P * 2)); GK(cudaMalloc(&o, nn * HD * 2)); GK(cudaMalloc(&og, nn * HD * 2));
      GK(cudaMalloc(&lse, 2 * nn * H * 4));
      GK(cudaMemcpy(qkvg, hq.data(), nn * P * 2, cudaMemcpyHostToDevice));
      auto bp = [&](uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); };
      const bool ok = flash::gridForwardBf(a, bp(qkvg), P, bp(qkvg + HD), P, bp(qkvg + 2 * HD), P, bp(o), HD, lse,
                                           bp(qkvg + 3 * HD), P, bp(og), HD, tc);
      GK(cudaDeviceSynchronize());
      if (!ok) { printf("gridForwardBf declined the shape\n"); exit(1); }
      Out r; r.o.resize(nn * HD); r.og.resize(nn * HD); r.g.resize(nn * P); r.lse.resize(2 * nn * H);
      GK(cudaMemcpy(r.o.data(), o, nn * HD * 2, cudaMemcpyDeviceToHost)); GK(cudaMemcpy(r.og.data(), og, nn * HD * 2, cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(r.g.data(), qkvg, nn * P * 2, cudaMemcpyDeviceToHost)); GK(cudaMemcpy(r.lse.data(), lse, 2 * nn * H * 4, cudaMemcpyDeviceToHost));
      GK(cudaFree(qkvg)); GK(cudaFree(o)); GK(cudaFree(og)); GK(cudaFree(lse));
      return r;
    };
    const Out A = run(false), B = run(true);
    auto bfv = fromBf;
    auto worst = [&](const std::vector<uint16_t>& x, const std::vector<uint16_t>& y, size_t stride, size_t off, size_t w) {
      double e = 0, mx = 0;
      for (size_t r = 0; r < x.size() / stride; ++r)
        for (size_t j = 0; j < w; ++j) {
          const size_t i = r * stride + off + j;
          if (!std::isfinite(bfv(x[i])) || !std::isfinite(bfv(y[i]))) return (double)INFINITY;
          e = std::max(e, (double)std::fabs(bfv(x[i]) - bfv(y[i]))); mx = std::max(mx, (double)std::fabs(bfv(x[i])));
        }
      return e / std::max(mx, 1e-30);
    };
    const double eo = worst(A.o, B.o, HD, 0, HD), eog = worst(A.og, B.og, HD, 0, HD), eg = worst(A.g, B.g, P, 3 * HD, HD);
    // (the log-sum-exp as the backward reads it, the pair's sum: gridFwdTc's max is the one O was last rescaled at,
    // within 2^8 of the true one, and its log-sum moves with it)
    double el = 0;
    const size_t half = A.lse.size() / 2;
    for (size_t i = 0; i < half; ++i) {
      const float x = A.lse[i] + A.lse[half + i], y = B.lse[i] + B.lse[half + i];
      // These random inputs are finite, including keyMask=0 (a finite penalty).
      if (!std::isfinite(x) || !std::isfinite(y)) { el = INFINITY; break; }
      el = std::max(el, (double)std::fabs(x - y));
    }
    // (bf16 outputs: the two forms round P to bf16 alike, and sum in a different order - a few bf16 ulps of the max)
    const bool ok = eo < 2e-2 && eog < 2e-2 && eg == 0 && el < 5e-3;   // (lse sums the bf16-rounded weights: <= 2^-8)
    printf("n %4d sd %.0f%s%s: o %.2e, o g %.2e, gate %.1e (relative to the max), lse %.2e  %s\n", n, c.sd,
           c.holes ? " masked keys" : "", c.deadRow ? " + a row masked whole" : "", eo, eog, eg, el, ok ? "PASS" : "FAIL");
    fails += !ok;
    GK(cudaFree(f)); GK(cudaFree(nb)); GK(cudaFree(m));
  }
  // Overflow regression: large V (1e36) with a +7 logit jump on tile 1 (within LAZY=8 slack).
  // Unshifted lazy softmax amplifies P up to 2^8 = 256 and overflows FP32 O to +Inf; with
  // shifted reference mx = peak + LAZY, P <= 1 always and outputs stay finite like gridFwdBf.
  {
    const int n = 256, H = 4, D = 32, HD = H * D, P = 4 * HD;
    const size_t nn = (size_t)n * n;
    std::vector<uint16_t> hq(nn * P, toBf(0.f));
    for (size_t r = 0; r < nn; ++r)
      for (int c = 0; c < HD; ++c) {
        hq[r * P + c]          = toBf(0.25f);
        hq[r * P + HD + c]     = toBf(0.25f);
        hq[r * P + 2 * HD + c] = toBf(1e36f);
        hq[r * P + 3 * HD + c] = toBf(0.5f);
      }
    std::vector<float> hnb((size_t)H * nn, 0.f);
    for (int h = 0; h < H; ++h)
      for (int q = 0; q < n; ++q)
        for (int k = 0; k < n; ++k) {
          float x = k < 64 ? 0.f : 4.8f;           // ~+6.9 in base 2 (< LAZY=8)
          if (q == 1) x = -INFINITY;                // no finite key
          if (q == 2) x = k < 64 ? -INFINITY : 0.f; // first finite key on the second tile
          if (q == 3) x = k < 64 ? 0.f : 8.f;       // force a second rescale
          hnb[((size_t)h * n + q) * n + k] = x;
        }
    float* nb; GK(cudaMalloc(&nb, hnb.size() * 4)); GK(cudaMemcpy(nb, hnb.data(), hnb.size() * 4, cudaMemcpyHostToDevice));
    Sdpa a; a.B = n; a.H = H; a.Q = n; a.K = n; a.D = D; a.scale = 1 / sqrtf((float)D);
    a.bias[0] = Bias{nb, 0, (long long)nn, n, nullptr};
    // All-zero key masks still add a finite penalty. Use the last batch as a control.
    std::vector<float> hm(nn, 1.f);
    std::fill(hm.end() - n, hm.end(), 0.f);
    float* m; GK(cudaMalloc(&m, nn * 4)); GK(cudaMemcpy(m, hm.data(), nn * 4, cudaMemcpyHostToDevice));
    a.keyMask = m;
    const size_t N = nn * H;
    auto runO = [&](bool tc, std::vector<float>& hl) {
      uint16_t *qkvg, *o, *og; float* lse;
      GK(cudaMalloc(&qkvg, nn * P * 2)); GK(cudaMalloc(&o, nn * HD * 2)); GK(cudaMalloc(&og, nn * HD * 2));
      GK(cudaMalloc(&lse, 2 * nn * H * 4));
      GK(cudaMemcpy(qkvg, hq.data(), nn * P * 2, cudaMemcpyHostToDevice));
      auto bp = [&](uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); };
      if (!flash::gridForwardBf(a, bp(qkvg), P, bp(qkvg + HD), P, bp(qkvg + 2 * HD), P, bp(o), HD, lse,
                                bp(qkvg + 3 * HD), P, bp(og), HD, tc)) { printf("gridForwardBf declined bigV\n"); exit(1); }
      GK(cudaDeviceSynchronize());
      std::vector<uint16_t> ho(nn * HD);
      GK(cudaMemcpy(ho.data(), o, nn * HD * 2, cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(hl.data(), lse, 2 * N * 4, cudaMemcpyDeviceToHost));
      GK(cudaFree(qkvg)); GK(cudaFree(o)); GK(cudaFree(og)); GK(cudaFree(lse));
      return ho;
    };
    std::vector<float> la(2 * N), lb(2 * N);
    const auto A = runO(false, la), B = runO(true, lb);
    int badA = 0, badB = 0;
    bool rows = true;
    double err = 0, mx = 0;
    for (size_t i = 0; i < A.size(); ++i) {
      const float fa = fromBf(A[i]), fb = fromBf(B[i]);
      if ((i / HD) % n == 1) rows &= fa == 0.f && fb == 0.f;
      else rows &= std::fabs(fb / 1e36f - 1.f) < 2e-2f;
      if (!std::isfinite(fa)) ++badA;
      if (!std::isfinite(fb)) ++badB;
      if (std::isfinite(fa) && std::isfinite(fb)) {
        err = std::max(err, (double)std::fabs(fa - fb));
        mx = std::max(mx, (double)std::fabs(fa));
      }
    }
    const double rel = err / std::max(mx, 1e-30);
    // A declined TMA launch silently falls back to gridFwdBf. The first component alone
    // distinguishes it from a shifted kernel, even when both produce the right sum.
    const float shifted = 2.f * a.scale + 8.f * std::log(2.f);
    const bool path = std::fabs(lb[0] - shifted) < 1e-4f &&
                      std::fabs(lb[2] - shifted) < 1e-4f &&
                      std::fabs(lb[3] - (shifted + 8.f)) < 1e-4f;
    for (size_t i = 0; i < N; ++i) {
      if (i % n == 1) {
        rows &= la[i] == -INFINITY && lb[i] == -INFINITY && la[N + i] == 0.f && lb[N + i] == 0.f;
      } else {
        rows &= std::fabs((la[i] + la[N + i]) - (lb[i] + lb[N + i])) < 5e-3f;
      }
    }
    const size_t masked = (size_t)(n - 1) * H * n;
    rows &= lb[masked] < -1e8f && std::fabs(lb[N + masked] - std::log((float)n)) < 1e-4f;
    const bool ok = badA == 0 && badB == 0 && rel < 2e-2 && path && rows;
    printf("n %4d bigV 1e36 (+7 log2 jump): badA %d badB %d rel %.2e shifted %d rows %d  %s\n",
           n, badA, badB, rel, (int)path, (int)rows, ok ? "PASS" : "FAIL");
    fails += !ok;
    GK(cudaFree(m)); GK(cudaFree(nb));
  }

  // Sweep all 256 bias steps from 1/64 to 4 in both key orders (B = 3, V = 1, dO = 1):
  // rounded-weight denominator makes constant V exact (out == 1) and shared bias gradient zero in every order.
  {
    int missFwd = 0, missBwd = 0;
    double maxDb = 0;
    constexpr int B = 3, D = 32, n = 256, rows = B * n, count = rows * D;
    for (int ord = 0; ord < 2; ++ord) {
      for (int st = 1; st <= 256; ++st) {
        Scratch scratch;
        const float bstep = st / 64.f;
        const int split = ord == 0 ? 64 : 192;
        const float b0 = ord == 0 ? 0.f : bstep, b1 = ord == 0 ? bstep : 0.f;
        std::vector<float> hbias((size_t)n * n);
        for (int r = 0; r < n; ++r)
          for (int k = 0; k < n; ++k) hbias[(size_t)r * n + k] = k < split ? b0 : b1;
        std::vector<uint16_t> ones(count, toBf(1.f));
        float* db = ARENA.get(hbias.size());
        bf *q = bfZeros(count), *k = bfZeros(count), *v = bfGet(count), *out = bfGet(count), *dout = bfGet(count);
        float* lse = ARENA.get(2 * rows);
        GK(cudaMemcpy(db, hbias.data(), hbias.size() * 4, cudaMemcpyHostToDevice));
        GK(cudaMemcpy(v, ones.data(), count * 2, cudaMemcpyHostToDevice));
        GK(cudaMemcpy(dout, ones.data(), count * 2, cudaMemcpyHostToDevice));
        Sdpa a; a.B = B; a.Q = a.K = n; a.H = 1; a.D = D; a.scale = 1.f / sqrtf((float)D);
        a.bias[0] = Bias{db, 0, 0, n, nullptr};
        if (!flash::gridForwardBf(a, q, D, k, D, v, D, out, D, lse, nullptr, D, nullptr, D, true)) { ++missFwd; continue; }
        std::vector<uint16_t> got(count);
        GK(cudaMemcpy(got.data(), out, count * 2, cudaMemcpyDeviceToHost));
        for (auto u : got) if (fromBf(u) != 1.f) { ++missFwd; break; }
        // Compute di = dot(dO, out) from forward's actual BF16 output (as sdpaBackward's dotBfK does).
        std::vector<float> dot(rows, 0.f);
        for (int r = 0; r < rows; ++r) {
          float acc = 0.f;
          for (int d = 0; d < D; ++d) acc += fromBf(ones[(size_t)r * D + d]) * fromBf(got[(size_t)r * D + d]);
          dot[r] = acc;
        }
        float *di = ARENA.get(rows), *dq = ARENA.get(count), *dk = ARENA.get(count), *dv = ARENA.get(count), *dnb = ARENA.zeros((size_t)n * n);
        GK(cudaMemcpy(di, dot.data(), rows * 4, cudaMemcpyHostToDevice));
        GK(cudaMemsetAsync(dq, 0, count * 4, STREAM));
        Sdpa b = a; b.bias[0].grad = dnb;
        flash::backwardBf<D>(b, q, D, k, D, v, D, dout, D, lse, di, dq, D, dk, D, dv, D, false, false);
        std::vector<float> hdb((size_t)n * n), hdq(count), hdk(count);
        GK(cudaMemcpy(hdb.data(), dnb, hdb.size() * 4, cudaMemcpyDeviceToHost));
        GK(cudaMemcpy(hdq.data(), dq, count * 4, cudaMemcpyDeviceToHost));
        GK(cudaMemcpy(hdk.data(), dk, count * 4, cudaMemcpyDeviceToHost));
        for (float g : hdb) { maxDb = std::max(maxDb, (double)std::fabs(g)); if (!(std::fabs(g) < 1e-6f)) { ++missBwd; break; } }
        for (float g : hdq) if (!(std::fabs(g) < 1e-6f)) { ++missBwd; break; }
        for (float g : hdk) if (!(std::fabs(g) < 1e-6f)) { ++missBwd; break; }
      }
    }
    const bool ok = missFwd == 0 && missBwd == 0;
    printf("256-step constant-V sweep (both orders, 512 runs): missFwd %d missBwd %d max|dbias| %.2e  %s\n",
           missFwd, missBwd, maxDb, ok ? "PASS" : "FAIL");
    fails += !ok;
  }

  // Gradient check against gridFwdBf + backwardBf on random non-constant (Q, K, V, bias) (dq, dk, dv, dbias).
  {
    constexpr int B = 4, H = 4, n = 128, D = 32, HD = H * D;
    const size_t rows = (size_t)B * n, count = rows * HD, bsz = (size_t)H * n * n;
    auto rnd = [&](size_t sz, float sd) {
      float* d; GK(cudaMalloc(&d, sz * 4));
      curandGenerateNormal(gen, d, sz, 0.f, sd);
      std::vector<float> h(sz); GK(cudaMemcpy(h.data(), d, sz * 4, cudaMemcpyDeviceToHost));
      GK(cudaFree(d));
      return h;
    };
    const auto qf = rnd(count, 0.5f), kf = rnd(count, 0.5f), vf = rnd(count, 0.5f), bf0 = rnd(bsz, 0.5f), dof = rnd(count, 0.5f);
    std::vector<uint16_t> hq(count), hk(count), hv(count), hdo(count);
    for (size_t i = 0; i < count; ++i) { hq[i] = toBf(qf[i]); hk[i] = toBf(kf[i]); hv[i] = toBf(vf[i]); hdo[i] = toBf(dof[i]); }
    auto runArm = [&](bool tc, std::vector<float>& gq, std::vector<float>& gk, std::vector<float>& gv, std::vector<float>& gb) {
      Scratch scratch;
      bf *q = bfGet(count), *k = bfGet(count), *v = bfGet(count), *out = bfGet(count), *dout = bfGet(count);
      float *db = ARENA.get(bsz), *dlse = ARENA.get(2 * rows * H), *di = ARENA.get(rows * H);
      float *dq = ARENA.zeros(count), *dk = ARENA.get(count), *dv = ARENA.get(count), *dnb = ARENA.zeros(bsz);
      GK(cudaMemcpy(q, hq.data(), count * 2, cudaMemcpyHostToDevice));
      GK(cudaMemcpy(k, hk.data(), count * 2, cudaMemcpyHostToDevice));
      GK(cudaMemcpy(v, hv.data(), count * 2, cudaMemcpyHostToDevice));
      GK(cudaMemcpy(dout, hdo.data(), count * 2, cudaMemcpyHostToDevice));
      GK(cudaMemcpy(db, bf0.data(), bsz * 4, cudaMemcpyHostToDevice));
      Sdpa a; a.B = B; a.H = H; a.Q = a.K = n; a.D = D; a.scale = 1.f / sqrtf((float)D);
      a.bias[0] = Bias{db, 0, (long long)n * n, n, dnb};
      if (!flash::gridForwardBf(a, q, HD, k, HD, v, HD, out, HD, dlse, nullptr, HD, nullptr, HD, tc)) exit(1);
      std::vector<uint16_t> ho(count); GK(cudaMemcpy(ho.data(), out, count * 2, cudaMemcpyDeviceToHost));
      std::vector<float> hdi(rows * H, 0.f);
      for (size_t r = 0; r < rows; ++r)
        for (int h = 0; h < H; ++h) {
          float acc = 0.f;
          for (int d = 0; d < D; ++d) { const size_t i = r * HD + h * D + d; acc += fromBf(hdo[i]) * fromBf(ho[i]); }
          hdi[(r / n * H + h) * n + (r % n)] = acc;
        }
      GK(cudaMemcpy(di, hdi.data(), hdi.size() * 4, cudaMemcpyHostToDevice));
      flash::backwardBf<D>(a, q, HD, k, HD, v, HD, dout, HD, dlse, di, dq, HD, dk, HD, dv, HD, false, false);
      gq.resize(count); gk.resize(count); gv.resize(count); gb.resize(bsz);
      GK(cudaMemcpy(gq.data(), dq, count * 4, cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(gk.data(), dk, count * 4, cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(gv.data(), dv, count * 4, cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(gb.data(), dnb, bsz * 4, cudaMemcpyDeviceToHost));
    };
    std::vector<float> aq, ak, av, ab, bq, bk, bv, bb;
    runArm(false, aq, ak, av, ab);
    runArm(true, bq, bk, bv, bb);
    auto rrms = [](const std::vector<float>& x, const std::vector<float>& y) {
      double e = 0, d = 0;
      for (size_t i = 0; i < x.size(); ++i) { e += (double)(x[i] - y[i]) * (x[i] - y[i]); d += (double)x[i] * x[i]; }
      return std::sqrt(e / std::max(d, 1e-30));
    };
    const double eq = rrms(aq, bq), ek = rrms(ak, bk), ev = rrms(av, bv), eb = rrms(ab, bb);
    const bool ok = eq < 5e-3 && ek < 5e-3 && ev < 5e-3 && eb < 5e-3;
    printf("non-constant gradcheck (tc5 vs ref): dq %.2e dk %.2e dv %.2e dbias %.2e  %s\n",
           eq, ek, ev, eb, ok ? "PASS" : "FAIL");
    fails += !ok;
  }
  printf(fails ? "FAIL\n" : "PASS\n");
  return fails ? 1 : 0;
}
