// Dedicated gate for LF_GRAD_GEMM80 (sm_80 fused 128x128 epilogue GEMM, cuBLASLt autotuner / stream-capture safety,
// vectorized BF16 LayerNorm+pair-bias backward, packLin80K/packQkvgK edge cases, dropout/gridBiases, hasSingle=false).
//
// Build & run:
//   nvcc -std=c++17 -arch=sm_80 -O2 -DLF_GRAD_GEMM80=1 --default-stream per-thread grad/test_gemm80.cu -o grad/test-gemm80 -lcublas -lcublasLt -lcurand && ./grad/test-gemm80
//   nvcc -std=c++17 -arch=sm_80 -O2 -DLF_GRAD_GEMM80=0 --default-stream per-thread grad/test_gemm80.cu -o grad/test-gemm80-off -lcublas -lcublasLt -lcurand && ./grad/test-gemm80-off
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curand.h>
#include <vector>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif
#include "af2.cuh"
#include "af3.cuh"

using namespace grad;

static int fails = 0;

static std::vector<float> hostv(const float* d, size_t n) {
  std::vector<float> h(n);
  GK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
  return h;
}
static std::vector<uint16_t> hostbf(const bf* d, size_t n) {
  std::vector<uint16_t> h(n);
  GK(cudaMemcpy(h.data(), d, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  return h;
}
static double rms(const std::vector<float>& a, const std::vector<float>& b) {
  double e = 0, y = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = (double)a[i] - (double)b[i];
    e += d * d;
    y += (double)b[i] * (double)b[i];
  }
  return sqrt(e / (y + 1e-30));
}

static bool isSm80WithPtx() {
#if LF_GRAD_GEMM80
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  if (gemm80DeviceCc(dev) != 80) return false;
  return gemm80CanRunSm80Slot<0>(reinterpret_cast<const void*>(mm128x128Epi80K<true, 0, false>));
#else
  return false;
#endif
}

// 1. BF16 lnForward(inner && !xb) refusal check (run before CUDA init so fork() inherits no CUDA context).
static void checkLnInnerRefusal() {
#if !defined(_WIN32)
  printf("lnForward(inner && !xb) refusal\n");
  for (int mode = 0; mode < 2; ++mode) {
    const pid_t pid = fork();
    if (pid < 0) { fprintf(stderr, "  FAIL: fork() failed\n"); ++fails; return; }
    if (pid == 0) {
      // Child: redirect stderr to /dev/null and trigger refusal before any CUDA call.
      FILE* dn = fopen("/dev/null", "w");
      if (dn) { dup2(fileno(dn), STDERR_FILENO); fclose(dn); }
      LayerNorm ln;
      ln.C = 128;
      ln.saveBf = false;
      setBf16(mode == 1);
      (void)lnForward(ln, (const real*)nullptr, (bf*)nullptr, 16, false, 4);
      _exit(0);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) == 0) {
      fprintf(stderr, "  FAIL: lnForward(inner && !xb, BF16=%d) did not refuse\n", mode);
      ++fails;
    }
  }
#endif
}

// 2. MODE 0 triangle projection BF16 bias rounding: dot = -1.0, bias = 1.0 + 2^-8, gate = 0.5 -> exact 0.0.
static void checkTriMode0BiasRounding() {
  printf("MODE 0 TriOut BF16 bias rounding (dot=-1, bias=1+2^-8, gate=0.5)\n");
  Scratch sc;
  setBf16(true);
  const int L = 128, C = 128;
  const size_t rows = (size_t)L * L, n = rows * C;
  std::vector<float> hA(n, -1.f / 128.f);
  std::vector<float> hW((size_t)C * C, 1.f);
  std::vector<float> hBias(C, 1.f + 0x1p-8f);   // 1.00390625 -> rounds-to-even to 1.0 in BF16
  std::vector<float> hGs(n, 0.5f);
  std::vector<float> hBase(n, 0.f);

  float* dAf = ARENA.get(n);
  float* dWf = ARENA.get((size_t)C * C);
  float* dBf = ARENA.get(C);
  float* dGsf = ARENA.get(n);
  float* dBase = ARENA.get(n);
  GK(cudaMemcpy(dAf, hA.data(), n * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(dWf, hW.data(), (size_t)C * C * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(dBf, hBias.data(), C * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(dGsf, hGs.data(), n * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(dBase, hBase.data(), n * 4, cudaMemcpyHostToDevice));

  const bf* cn = toBf(dAf, n);
  const bf* gs = toBf(dGsf, n);
  bf* po = bfGet(n);
  float* out = ARENA.get(n);

  for (bool trans : {false, true}) {
    Linear l;
    l.K = C; l.N = C; l.hasBias = true; l.trans = trans;
    l.w.w = dWf; l.b.w = dBf;

    GK(cudaMemsetAsync(po, 0x55, n * sizeof(bf), STREAM));
    GK(cudaMemsetAsync(out, 0x55, n * sizeof(float), STREAM));

#if LF_GRAD_GEMM80
    GEMM80_LAST_MM128 = 0;
    const bool ran = mm128TriOutGateResid80(l, cn, gs, C, po, dBase, out, nullptr, L, L, true, 0.f);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    const bool expectSm80 = isSm80WithPtx();
    if (expectSm80 && (!ran || GEMM80_LAST_MM128 != 1)) {
      fprintf(stderr, "  FAIL: mm128TriOutGateResid80 did not dispatch on sm_80 (trans=%d)\n", (int)trans);
      ++fails;
    }
    if (!expectSm80 && ran) {
      fprintf(stderr, "  FAIL: mm128TriOutGateResid80 dispatched on non-sm_80 device (trans=%d)\n", (int)trans);
      ++fails;
    }
    if (!ran) {
      linearFwdBf(l, cn, po, rows);
      gateResid4K<<<blocks(n / 4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(out),
          reinterpret_cast<const float4*>(dBase), reinterpret_cast<const uint2*>(po), gs,
          nullptr, L, L, C, C, true, 0.f);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    }
#else
    linearFwdBf(l, cn, po, rows);
    gateResid4K<<<blocks(n / 4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(out),
        reinterpret_cast<const float4*>(dBase), reinterpret_cast<const uint2*>(po), gs,
        nullptr, L, L, C, C, true, 0.f);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
#endif
    const auto hPo = hostbf(po, n);
    const auto hOut = hostv(out, n);
    int badPo = 0, badOut = 0;
    for (size_t i = 0; i < n; ++i) {
      if ((hPo[i] & 0x7fffu) != 0) ++badPo;
      if (hOut[i] != 0.f) ++badOut;
    }
    if (badPo || badOut) {
      fprintf(stderr, "  FAIL: trans=%d badPo=%d badOut=%d (out[0]=%.9g)\n", (int)trans, badPo, badOut, hOut[0]);
      ++fails;
    }
  }
}

// 3. lnBwdVec128_80K overflow & 0*Inf=NaN edge cases (dnb=2^127, beta=0.25 -> 2^126; beta=0 & nullptr -> 0, no NaN).
static void checkLnBwdPairBiasOverflow() {
  printf("lnBwdVec128_80K finite beta overflow & beta=0/nullptr NaN checks\n");
  Scratch sc;
  setBf16(true);
  const int C = 128;
  const size_t rows = 16384;
  float* x = ARENA.zeros(rows * C);
  float* mean = ARENA.zeros(rows);
  std::vector<float> hOnes(rows, 1.f);
  float* rstd = ARENA.get(rows);
  GK(cudaMemcpy(rstd, hOnes.data(), rows * 4, cudaMemcpyHostToDevice));
  bf* xb = bfZeros(rows * C);
  float* g = ARENA.get(C);
  std::vector<float> hG(C, 1.f);
  GK(cudaMemcpy(g, hG.data(), C * 4, cudaMemcpyHostToDevice));

  for (int H : {4, 8}) {
    std::vector<float> hW((size_t)C * H, 0.f);
    float* wW = ARENA.get((size_t)C * H);
    GK(cudaMemcpy(wW, hW.data(), (size_t)C * H * 4, cudaMemcpyHostToDevice));
    std::vector<float> hDnb((size_t)H * rows, 0.f);
    hDnb[0] = 0x1p127f;
    hDnb[1] = 0x1p127f;
    float* dnb = ARENA.get((size_t)H * rows);
    GK(cudaMemcpy(dnb, hDnb.data(), (size_t)H * rows * 4, cudaMemcpyHostToDevice));

    for (int bcase = 0; bcase < 3; ++bcase) {   // 0: beta=0.25, 1: beta=0.0, 2: beta=nullptr
      for (bool useXb : {true, false}) {
        Scratch sc2;
        LayerNorm ln;
        ln.C = C;
        ln.g.w = g;
        ln.g.g = ARENA.zeros(C);
        ln.b.g = ARENA.zeros(C);
        if (bcase < 2) {
          std::vector<float> hB(C, bcase == 0 ? 0.25f : 0.f);
          ln.b.w = ARENA.get(C);
          GK(cudaMemcpy(ln.b.w, hB.data(), C * 4, cudaMemcpyHostToDevice));
        } else {
          ln.b.w = nullptr;
        }
        Param w;
        w.w = wW;
        w.g = ARENA.zeros((size_t)C * H);
        LnSave s{useXb ? nullptr : x, mean, rstd, useXb ? (const void*)xb : nullptr};
        float* dx = ARENA.zeros(rows * C);
        lnBackwardPairBias(ln, s, (const bf*)nullptr, dx, rows, false, dnb, w, H, 0, 0);
        GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());

        const auto hWg = hostv(w.g, (size_t)C * H);
        const float expected = (bcase == 0) ? 0x1p126f : 0.f;
        int bad = 0;
        for (int c = 0; c < C; ++c) {
          const float v0 = hWg[c * H + 0];
          if (!std::isfinite(v0) || v0 != expected) ++bad;
          for (int h = 1; h < H; ++h) {
            const float vh = hWg[c * H + h];
            if (!std::isfinite(vh) || vh != 0.f) ++bad;
          }
        }
        if (bad) {
          fprintf(stderr, "  FAIL: H=%d bcase=%d useXb=%d bad=%d (wg[0]=%.9g expected=%.9g)\n",
                  H, bcase, (int)useXb, bad, hWg[0], expected);
          ++fails;
        }
      }
    }
  }
}

// 4. packLinears / unpackLinearGrads K > 65535 fallback.
static void checkPackLinLargeK() {
  printf("packLinears / unpackLinearGrads K > 65535 fallback\n");
  Scratch sc;
  const int K = 65540, N0 = 2, N1 = 2, Nt = N0 + N1;
  std::vector<float> hW0((size_t)K * N0), hW1((size_t)K * N1), hDw((size_t)K * Nt);
  for (int k = 0; k < K; ++k) {
    for (int j = 0; j < N0; ++j) hW0[(size_t)k * N0 + j] = (float)((k % 17) - 8) + 0.25f * j;
    for (int j = 0; j < N1; ++j) hW1[(size_t)j * K + k] = (float)((k % 13) - 6) + 0.5f * j;   // trans=true
    for (int c = 0; c < Nt; ++c) hDw[(size_t)k * Nt + c] = (float)(1 + (k % 7) + c);
  }
  Linear l0, l1;
  l0.K = K; l0.N = N0; l0.hasBias = false; l0.trans = false;
  l1.K = K; l1.N = N1; l1.hasBias = false; l1.trans = true;
  l0.w.w = ARENA.get((size_t)K * N0); l0.w.g = ARENA.zeros((size_t)K * N0);
  l1.w.w = ARENA.get((size_t)K * N1); l1.w.g = ARENA.zeros((size_t)K * N1);
  float* dDw = ARENA.get((size_t)K * Nt);
  GK(cudaMemcpy(l0.w.w, hW0.data(), (size_t)K * N0 * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(l1.w.w, hW1.data(), (size_t)K * N1 * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(dDw, hDw.data(), (size_t)K * Nt * 4, cudaMemcpyHostToDevice));

  const Linear* L[2] = {&l0, &l1};
  bf* W = packLinears(L, 2, nullptr);
  unpackLinearGrads(L, 2, dDw);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());

  const auto gotW = hostbf(W, (size_t)K * Nt);
  const auto gotG0 = hostv(l0.w.g, (size_t)K * N0);
  const auto gotG1 = hostv(l1.w.g, (size_t)K * N1);
  // Spot-check start, 65535 boundary, and tail k = 65539.
  for (int k : {0, 1, 65534, 65535, 65536, 65539}) {
    for (int j = 0; j < N0; ++j) {
      if (gotG0[(size_t)k * N0 + j] != hDw[(size_t)k * Nt + j]) {
        fprintf(stderr, "  FAIL: unpackLinearGrads l0 k=%d j=%d\n", k, j);
        ++fails; return;
      }
    }
    for (int j = 0; j < N1; ++j) {
      if (gotG1[(size_t)j * K + k] != hDw[(size_t)k * Nt + N0 + j]) {
        fprintf(stderr, "  FAIL: unpackLinearGrads l1 k=%d j=%d\n", k, j);
        ++fails; return;
      }
    }
    // Check packed W at tail k = 65539 is non-zero / matches hW0.
    const float w0exp = hW0[(size_t)k * N0];
    uint32_t bits = (uint32_t)gotW[(size_t)k * Nt] << 16;
    float w0got = 0.f; memcpy(&w0got, &bits, 4);
    if (w0got != w0exp) {
      fprintf(stderr, "  FAIL: packLinears k=%d got=%g exp=%g\n", k, w0got, w0exp);
      ++fails; return;
    }
  }
}

// 5. packQkvg aliased gradient destinations (g.q.w.g == g.k.w.g falls back cleanly to atomicAdd).
static void checkPackQkvgAliased() {
  printf("packQkvg aliased Q/K gradient destinations\n");
  Scratch sc;
  af3::GridAttn g;
  g.C = 32; g.H = 2; g.D = 16;
  const int HD = g.H * g.D, P = 4 * HD;
  float* sharedG = ARENA.zeros((size_t)g.C * HD);
  float* gv = ARENA.zeros((size_t)g.C * HD);
  float* gg = ARENA.zeros((size_t)g.C * HD);
  g.q.w.g = sharedG; g.q.trans = true;
  g.k.w.g = sharedG; g.k.trans = true;   // aliased with Q!
  g.v.w.g = gv;      g.v.trans = false;
  g.gate.w.g = gg;   g.gate.trans = true;
  std::vector<float> hDw((size_t)g.C * P);
  for (int c = 0; c < g.C; ++c)
    for (int col = 0; col < P; ++col) {
      const int r = col / HD;
      hDw[(size_t)c * P + col] = (float)(r + 1);   // q=1, k=2, v=3, gate=4 -> sharedG must equal 3.0 everywhere
    }
  float* dDw = ARENA.get((size_t)g.C * P);
  GK(cudaMemcpy(dDw, hDw.data(), hDw.size() * 4, cudaMemcpyHostToDevice));
  af3::packQkvg(g, nullptr, dDw, true);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  const auto gotShared = hostv(sharedG, (size_t)g.C * HD);
  const auto gotV = hostv(gv, (size_t)g.C * HD);
  for (size_t i = 0; i < gotShared.size(); ++i) {
    if (gotShared[i] != 3.f || gotV[i] != 3.f) {
      fprintf(stderr, "  FAIL: packQkvg aliased i=%zu shared=%g v=%g (expected 3)\n", i, gotShared[i], gotV[i]);
      ++fails; return;
    }
  }
}

// 6. AF3 Pairformer with dropRate > 0, gridBiases = true, and hasSingle = false (plus pairformerBackwardRunBf).
static void checkAf3DropGridBiasAndNoSingle(curandGenerator_t gen) {
  printf("AF3 Pairformer (dropRate=0.25, gridBiases=true, hasSingle=true & false)\n");
  const int n = 64, Cz = 128, Cs = 384, Hp = 4, Dp = 32, Hs = 16, Ds = 24;
  const size_t nn = (size_t)n * n;
  auto randn = [&](size_t len, float sd) {
    float* p; GK(cudaMalloc(&p, ((len + 1) & ~1) * 4));
    curandGenerateNormal(gen, p, (len + 1) & ~1, 0.f, sd);
    return p;
  };
  std::vector<float> hPm(nn, 1.f), hSeq(n, 1.f);
  for (int i = 0; i < n; ++i) { hPm[i * n + (n - 1)] = 0.f; hPm[(n - 1) * n + i] = 0.f; }
  hSeq[n - 1] = 0.f;
  float *pm, *seq;
  GK(cudaMalloc(&pm, nn * 4)); GK(cudaMalloc(&seq, n * 4));
  GK(cudaMemcpy(pm, hPm.data(), nn * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(seq, hSeq.data(), n * 4, cudaMemcpyHostToDevice));

  for (bool hasSingle : {true, false}) {
    curandSetPseudoRandomGeneratorSeed(gen, hasSingle ? 11 : 13);
    af3::Pairformer b; af3::Dialect d; Params ps;
    b.hasSingle = hasSingle;
    b.dropRate = 0.25f;
    b.dropSeed = 77;
    af3::forEachParam(b, "blk", Cz, Cs, Hp, Dp, Hs, Ds, 4, 4, true /* gridBiases */, hasSingle,
                      [&](const std::string& nm, Param& p, size_t len) {
                        p.name = nm; p.n = len; p.w = randn(len, 0.05f);
                        GK(cudaMalloc(&p.g, len * 4)); ps.add(p);
                      });
    for (auto* p : ps.all) {
      if (p->name.find("Scale") != std::string::npos) {
        std::vector<float> one(p->n, 1.f);
        GK(cudaMemcpy(p->w, one.data(), p->n * 4, cudaMemcpyHostToDevice));
      }
    }
    float *pair = randn(nn * Cz, 1.f), *sing = randn((size_t)n * Cs, 1.f);
    float *ctp = randn(nn * Cz, 1.f), *cts = randn((size_t)n * Cs, 1.f);
    float *po, *so, *dp, *ds;
    GK(cudaMalloc(&po, nn * Cz * 4)); GK(cudaMalloc(&so, (size_t)n * Cs * 4));
    GK(cudaMalloc(&dp, nn * Cz * 4)); GK(cudaMalloc(&ds, (size_t)n * Cs * 4));

    std::vector<float> outF[2], dpF[2], dsF[2];
    for (int arm = 0; arm < 2; ++arm) {
      setBf16(arm == 1);
      ps.zeroGrad(); ARENA.reset();
      GK(cudaMemsetAsync(so, 0, (size_t)n * Cs * 4, STREAM));
      GK(cudaMemsetAsync(ds, 0, (size_t)n * Cs * 4, STREAM));
      auto s = af3::pairformerForward(b, d, pair, sing, pm, pm, seq, nullptr, po, so, n);
      af3::pairformerBackward(b, d, s, pm, pm, seq, ctp, cts, dp, ds, nullptr);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      outF[arm] = hostv(po, nn * Cz);
      dpF[arm] = hostv(dp, nn * Cz);
      dsF[arm] = hostv(ds, (size_t)n * Cs);
    }
    const double rOut = rms(outF[1], outF[0]);
    const double rDp = rms(dpF[1], dpF[0]);
    printf("  hasSingle=%d pair out %.2e d pair %.2e\n", (int)hasSingle, rOut, rDp);
    if (!(rOut <= 1.5e-2) || !(rDp <= 2.5e-2)) {
      fprintf(stderr, "  FAIL: hasSingle=%d rms out=%.2e dp=%.2e\n", (int)hasSingle, rOut, rDp);
      ++fails;
    }
    if (hasSingle) {
      const double rDs = rms(dsF[1], dsF[0]);
      printf("  hasSingle=1 d single %.2e\n", rDs);
      if (!(rDs <= 2.5e-2)) { fprintf(stderr, "  FAIL: d single %.2e\n", rDs); ++fails; }
    } else {
#if LF_GRAD_GEMM80
      // Verify train_core.cuh's ARENA.zeros + pairformerBackwardRunBf contract when hasSingle=false.
      setBf16(true);
      ARENA.reset(); ps.zeroGrad();
      auto s = af3::pairformerForward(b, d, pair, sing, pm, pm, seq, nullptr, po, so, n);
      bf* dpb = toBf(ctp, nn * Cz);
      real* dsi = ARENA.zeros((size_t)n * Cs);
      af3::pairformerBackwardRunBf(b, d, s, pm, pm, seq, dpb, cts, dsi, nullptr);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      const auto hDsi = hostv(dsi, (size_t)n * Cs);
      for (float v : hDsi) if (v != 0.f) {
        fprintf(stderr, "  FAIL: dsi non-zero for hasSingle=false (%g)\n", v); ++fails; break;
      }
#endif
    }
    for (auto* p : ps.all) { cudaFree(p->w); cudaFree(p->g); }
    cudaFree(pair); cudaFree(sing); cudaFree(ctp); cudaFree(cts);
    cudaFree(po); cudaFree(so); cudaFree(dp); cudaFree(ds);
  }
  cudaFree(pm); cudaFree(seq);
}

// 7. Stream-capture safety on STREAM == 0 (--default-stream per-thread) + ltLinear bias alignment.
static void checkCaptureAndLtAlign() {
  printf("ltSelectAlgo stream-capture (STREAM==0, per-thread) & ltLinear bias alignment\n");
  Scratch sc;
  setBf16(true);
  setDeterministic(false);

  // Test ltLinear with 16-byte aligned vs 2-byte aligned bias pointer (offset by 1 bf16 element).
  const int M = 64, K = 64, N = 64;
  std::vector<float> hX((size_t)M * K, 0.25f), hW((size_t)K * N, 0.5f), hB(N + 1, 0.f);
  for (int i = 0; i <= N; ++i) hB[i] = (float)(i % 7);
  float *dXf = ARENA.get((size_t)M * K), *dWf = ARENA.get((size_t)K * N), *dBf = ARENA.get(N + 1);
  GK(cudaMemcpy(dXf, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(dWf, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(dBf, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));
  const bf* x = toBf(dXf, (size_t)M * K);
  const bf* w = toBf(dWf, (size_t)K * N);
  const bf* b = toBf(dBf, N + 1);
  bf* y0 = bfGet((size_t)M * N);
  bf* y1 = bfGet((size_t)M * N);
  // Use the offset bias for selection, then change the pointer on the cached plan.
  ltLinear(x, w, false, b + 1, false, y1, M, K, N, 0.f);
  ltLinear(x, w, false, b, false, y0, M, K, N, 0.f);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  auto checkBias = [&](const bf* y, int offset, const char* phase) {
    const auto got = hostbf(y, (size_t)M * N);
    for (size_t i = 0; i < got.size(); ++i) {
      uint32_t bits = (uint32_t)got[i] << 16;
      float v;
      memcpy(&v, &bits, sizeof(v));
      const float want = K * 0.25f * 0.5f + hB[i % N + offset];
      if (v != want) {
        fprintf(stderr, "  FAIL: ltLinear %s bias+%d at %zu got=%g expected=%g\n", phase, offset, i, v, want);
        ++fails; return;
      }
    }
  };
  checkBias(y0, 0, "eager");
  checkBias(y1, 1, "eager");

  // Cold shapes under CUDA stream capture on STREAM == 0 (--default-stream per-thread) with DETERMINISTIC=false!
  // Uses shapes not seen earlier in this process (72 x 48 x 64) so ltSelectAlgo is guaranteed to miss cache.
  const int cm = 72, cn = 48, ck = 64;
  auto bfOnes = [](size_t n) {
    bf* dst = bfGet(n);
    const std::vector<uint16_t> ones(n, 0x3f80u);  // bf16 1.0
    GK(cudaMemcpy(dst, ones.data(), n * sizeof(bf), cudaMemcpyHostToDevice));
    return dst;
  };
  bf* cA = bfOnes((size_t)cm * ck);
  bf* cB = bfOnes((size_t)ck * cn);
  float* cC = ARENA.zeros((size_t)cm * cn);
  bf* bA = bfOnes((size_t)3 * 32 * 32);
  bf* bB = bfOnes((size_t)3 * 32 * 32);
  bf* bC = bfZeros((size_t)3 * 32 * 32);
  GK(cudaStreamSynchronize(STREAM));

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
  // STREAM is 0; under --default-stream per-thread, cudaStreamBeginCapture(0, ...) captures the per-thread stream!
  GK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeGlobal));
#else
  cudaStream_t capStream = nullptr;
  GK(cudaStreamCreateWithFlags(&capStream, cudaStreamNonBlocking));
  cudaStream_t prevStream = STREAM;
  STREAM = capStream;
  GB(cublasSetStream(BLAS, STREAM));
  GK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeGlobal));
#endif
  mmBf(cA, cB, cC, cm, ck, cn, 0.f);
  bmmBf(false, false, 32, 32, 32, bA, 1024, bB, 1024, bC, 1024, 3, 1.f);
  ltLinear(x, w, false, b + 1, false, y1, M, K, N, 0.f);
  GK(cudaStreamEndCapture(STREAM, &graph));
  GK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  // Poison after capture so a stray eager launch cannot pass as graph work.
  GK(cudaMemsetAsync(cC, 0xff, (size_t)cm * cn * sizeof(float), STREAM));
  GK(cudaMemsetAsync(bC, 0xff, (size_t)3 * 32 * 32 * sizeof(bf), STREAM));
  GK(cudaMemsetAsync(y1, 0, (size_t)M * N * sizeof(bf), STREAM));
  GK(cudaGraphLaunch(exec, STREAM));
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  GK(cudaGraphExecDestroy(exec));
  GK(cudaGraphDestroy(graph));
#ifndef CUDA_API_PER_THREAD_DEFAULT_STREAM
  STREAM = prevStream;
  GB(cublasSetStream(BLAS, STREAM));
  GK(cudaStreamDestroy(capStream));
#endif
  for (float v : hostv(cC, (size_t)cm * cn)) if (v != (float)ck) {
    fprintf(stderr, "  FAIL: mmBf replay got=%g expected=%d\n", v, ck);
    ++fails; break;
  }
  for (uint16_t bits : hostbf(bC, (size_t)3 * 32 * 32)) if (bits != 0x4200u) {  // bf16 32.0
    fprintf(stderr, "  FAIL: bmmBf replay got=0x%04x expected=0x4200\n", (unsigned)bits);
    ++fails; break;
  }
  checkBias(y1, 1, "replay");
}

// 8. gemmEx / mmBf / ltLinear zero-dimension (M=0, N=0, K=0) and misaligned operand (y+1, x+1, w+1) regression checks.
static void checkGemmExAndLtZeroDimAndAlign() {
  printf("gemmEx / mmBf / ltLinear zero-dim & misaligned operand checks\n");
  Scratch sc;
  setBf16(true);
  setDeterministic(false);

  auto bfFromF32 = [](float v) {
    bf b = __float2bfloat16(v);
    uint16_t u = 0;
    memcpy(&u, &b, sizeof(u));
    return u;
  };
  auto f32FromBf = [](uint16_t u) {
    uint32_t w = (uint32_t)u << 16;
    float v = 0.f;
    memcpy(&v, &w, sizeof(v));
    return v;
  };

  const int M = 32, K = 32, N = 32;
  const size_t mn = (size_t)M * N;
  bf* x = bfZeros((size_t)M * K + 8);
  bf* w = bfZeros((size_t)K * N + 8);
  bf* yBf = bfZeros(mn + 8);
  float* yF32 = ARENA.zeros(mn + 8);

  // mmBf with M=0, N=0 must be silent no-ops (no SIGFPE, no cublas 7, must not touch sentinel).
  std::vector<float> sentinelF(mn, 3.25f);
  std::vector<uint16_t> sentinelB(mn, bfFromF32(3.25f));
  GK(cudaMemcpy(yF32, sentinelF.data(), mn * sizeof(float), cudaMemcpyHostToDevice));
  GK(cudaMemcpy(yBf, sentinelB.data(), mn * sizeof(bf), cudaMemcpyHostToDevice));
  mmBf(x, w, yF32, 0, K, N, 0.f);
  mmBf(x, w, yF32, M, K, 0, 0.f);
  mmBf(x, w, yBf, 0, K, N, 0.f);
  mmBf(x, w, yBf, M, K, 0, 1.f);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  if (hostv(yF32, mn) != sentinelF || hostbf(yBf, mn) != sentinelB) {
    fprintf(stderr, "  FAIL: mmBf with M=0 or N=0 modified output buffer\n"); ++fails;
  }

  // mmBf with K=0: beta=0 zeroes even NaN output; beta=1 preserves C; beta=2 scales C.
  std::vector<float> nanF(mn, NAN);
  std::vector<uint16_t> nanB(mn, 0x7fc0u);
  GK(cudaMemcpy(yF32, nanF.data(), mn * sizeof(float), cudaMemcpyHostToDevice));
  GK(cudaMemcpy(yBf, nanB.data(), mn * sizeof(bf), cudaMemcpyHostToDevice));
  mmBf(x, w, yF32, M, 0, N, 0.f);
  mmBf(x, w, yBf, M, 0, N, 0.f);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  for (float v : hostv(yF32, mn)) if (v != 0.f) { fprintf(stderr, "  FAIL: mmBf K=0 beta=0 f32 got %g\n", v); ++fails; break; }
  for (uint16_t u : hostbf(yBf, mn)) if (u != 0u) { fprintf(stderr, "  FAIL: mmBf K=0 beta=0 bf16 got 0x%04x\n", (unsigned)u); ++fails; break; }

  GK(cudaMemcpy(yF32, sentinelF.data(), mn * sizeof(float), cudaMemcpyHostToDevice));
  GK(cudaMemcpy(yBf, sentinelB.data(), mn * sizeof(bf), cudaMemcpyHostToDevice));
  mmBf(x, w, yF32, M, 0, N, 1.f);
  mmBf(x, w, yBf, M, 0, N, 1.f);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  if (hostv(yF32, mn) != sentinelF || hostbf(yBf, mn) != sentinelB) {
    fprintf(stderr, "  FAIL: mmBf K=0 beta=1 modified output buffer\n"); ++fails;
  }

  mmBf(x, w, yF32, M, 0, N, 2.f);
  mmBf(x, w, yBf, M, 0, N, 2.f);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  for (float v : hostv(yF32, mn)) if (v != 6.5f) { fprintf(stderr, "  FAIL: mmBf K=0 beta=2 f32 got %g\n", v); ++fails; break; }
  for (uint16_t u : hostbf(yBf, mn)) if (f32FromBf(u) != 6.5f) { fprintf(stderr, "  FAIL: mmBf K=0 beta=2 bf16 got %g\n", f32FromBf(u)); ++fails; break; }

  // Strided gemmEx (lc > m) with k=0 (beta=0, beta=1 with C_in!=C, beta=2 with C_in!=C) and CUDA_R_16F.
  {
    const int sm = 4, sn = 3, slc = 6;
    std::vector<float> hStr(slc * sn, 9.f);
    std::vector<float> hSrc(slc * sn, 0.f);
    for (int col = 0; col < sn; ++col)
      for (int row = 0; row < sm; ++row)
        hSrc[col * slc + row] = (float)(col * 10 + row + 1);
    float* dStr = ARENA.get(slc * sn);
    float* dSrc = ARENA.get(slc * sn);
    GK(cudaMemcpy(dStr, hStr.data(), hStr.size() * sizeof(float), cudaMemcpyHostToDevice));
    GK(cudaMemcpy(dSrc, hSrc.data(), hSrc.size() * sizeof(float), cudaMemcpyHostToDevice));
    gemmEx(CUBLAS_OP_N, CUBLAS_OP_N, sm, sn, 0, w, CUDA_R_16BF, sm, x, CUDA_R_16BF, 1, 0.f, dStr, CUDA_R_32F, slc);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    auto got = hostv(dStr, slc * sn);
    for (int col = 0; col < sn; ++col)
      for (int row = 0; row < slc; ++row) {
        const float exp = row < sm ? 0.f : 9.f;
        if (got[col * slc + row] != exp) {
          fprintf(stderr, "  FAIL: strided gemmEx k=0 beta=0 [%d,%d]=%g expected %g\n", row, col, got[col * slc + row], exp);
          ++fails;
        }
      }
    gemmEx(CUBLAS_OP_N, CUBLAS_OP_N, sm, sn, 0, w, CUDA_R_16BF, sm, x, CUDA_R_16BF, 1, 1.f, dStr, CUDA_R_32F, slc, dSrc);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    got = hostv(dStr, slc * sn);
    for (int col = 0; col < sn; ++col)
      for (int row = 0; row < slc; ++row) {
        const float exp = row < sm ? hSrc[col * slc + row] : 9.f;
        if (got[col * slc + row] != exp) {
          fprintf(stderr, "  FAIL: strided gemmEx k=0 beta=1 C_in!=C [%d,%d]=%g expected %g\n", row, col, got[col * slc + row], exp);
          ++fails;
        }
      }
    GK(cudaMemcpy(dStr, hStr.data(), hStr.size() * sizeof(float), cudaMemcpyHostToDevice));
    gemmEx(CUBLAS_OP_N, CUBLAS_OP_N, sm, sn, 0, w, CUDA_R_16BF, sm, x, CUDA_R_16BF, 1, 2.f, dStr, CUDA_R_32F, slc, dSrc);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    got = hostv(dStr, slc * sn);
    for (int col = 0; col < sn; ++col)
      for (int row = 0; row < slc; ++row) {
        const float exp = row < sm ? 2.f * hSrc[col * slc + row] : 9.f;
        if (got[col * slc + row] != exp) {
          fprintf(stderr, "  FAIL: strided gemmEx k=0 beta=2 C_in!=C [%d,%d]=%g expected %g\n", row, col, got[col * slc + row], exp);
          ++fails;
        }
      }
    // CUDA_R_16F k=0 beta=0 and beta=2
    __half* dHalf = reinterpret_cast<__half*>(bfGet(sm * sn));
    std::vector<__half> hHalf(sm * sn, __float2half(1.5f));
    GK(cudaMemcpy(dHalf, hHalf.data(), hHalf.size() * sizeof(__half), cudaMemcpyHostToDevice));
    gemmEx(CUBLAS_OP_N, CUBLAS_OP_N, sm, sn, 0, w, CUDA_R_16F, sm, x, CUDA_R_16F, 1, 2.f, dHalf, CUDA_R_16F, sm);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    GK(cudaMemcpy(hHalf.data(), dHalf, hHalf.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < hHalf.size(); ++i)
      if (__half2float(hHalf[i]) != 3.f) {
        fprintf(stderr, "  FAIL: gemmEx k=0 fp16 beta=2 [%zu]=%g expected 3\n", i, __half2float(hHalf[i]));
        ++fails; break;
      }
    gemmEx(CUBLAS_OP_N, CUBLAS_OP_N, sm, sn, 0, w, CUDA_R_16F, sm, x, CUDA_R_16F, 1, 0.f, dHalf, CUDA_R_16F, sm);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    GK(cudaMemcpy(hHalf.data(), dHalf, hHalf.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < hHalf.size(); ++i)
      if (__half2float(hHalf[i]) != 0.f) {
        fprintf(stderr, "  FAIL: gemmEx k=0 fp16 beta=0 [%zu]=%g expected 0\n", i, __half2float(hHalf[i]));
        ++fails; break;
      }
  }

  // A distinct C input must be honored with either backend, even if K
  // crosses zero. X and W are still zero. Give the two views different padding.
  {
    constexpr int ld = N + 8;
    const size_t len = (size_t)ld * M;
    std::vector<float> src(len, -7.f), dst(len, 9.f);
    for (int col = 0; col < M; ++col)
      for (int row = 0; row < N; ++row)
        src[col * ld + row] = (float)(col - row);
    float* cin = ARENA.get(len);
    float* cout = ARENA.get(len);
    GK(cudaMemcpy(cin, src.data(), len * sizeof(float), cudaMemcpyHostToDevice));
    for (int k : {0, K}) for (float beta : {1.f, 2.f}) {
      GK(cudaMemcpy(cout, dst.data(), len * sizeof(float), cudaMemcpyHostToDevice));
      gemmEx(CUBLAS_OP_N, CUBLAS_OP_N, N, M, k, w, CUDA_R_16BF, N, x, CUDA_R_16BF, K,
             beta, cout, CUDA_R_32F, ld, cin);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      const auto got = hostv(cout, len);
      for (size_t i = 0; i < len; ++i) {
        const float exp = i % ld < N ? beta * src[i] : dst[i];
        if (got[i] != exp) {
          fprintf(stderr, "  FAIL: gemmEx C_in k=%d beta=%g at %zu got %g expected %g\n", k, beta, i, got[i], exp);
          ++fails;
          break;
        }
      }
    }
  }
  // FP16 bit patterns for 2, 4 and -1. Distinct source and destination.
  {
    constexpr int sm = 3, sn = 5, ld = 7;
    std::vector<uint16_t> src(ld * sn, 0x4000u), dst(ld * sn, 0xbc00u);
    bf* cin = bfGet(src.size());
    bf* cout = bfGet(dst.size());
    GK(cudaMemcpy(cin, src.data(), src.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    GK(cudaMemcpy(cout, dst.data(), dst.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    gemmEx(CUBLAS_OP_N, CUBLAS_OP_N, sm, sn, 0, nullptr, CUDA_R_16F, sm, nullptr, CUDA_R_16F, 1,
           2.f, cout, CUDA_R_16F, ld, cin);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    const auto got = hostbf(cout, dst.size());
    for (size_t i = 0; i < got.size(); ++i) {
      if (got[i] != (i % ld < sm ? 0x4400u : 0xbc00u)) {
        fprintf(stderr, "  FAIL: gemmEx fp16 C_in at %zu got 0x%04x\n", i, (unsigned)got[i]);
        ++fails;
        break;
      }
    }
  }

  // ltLinear with M=0, N=0, and K=0 (bias + optional relu + optional beta*y)
  std::vector<float> hBiasF(N);
  std::vector<uint16_t> hBiasB(N);
  for (int i = 0; i < N; ++i) {
    hBiasF[i] = (float)(i - N / 2);
    hBiasB[i] = bfFromF32(hBiasF[i]);
  }
  float* dBiasF = ARENA.get(N);
  bf* dBiasB = bfGet(N);
  GK(cudaMemcpy(dBiasF, hBiasF.data(), N * sizeof(float), cudaMemcpyHostToDevice));
  GK(cudaMemcpy(dBiasB, hBiasB.data(), N * sizeof(bf), cudaMemcpyHostToDevice));

  GK(cudaMemcpy(yBf, sentinelB.data(), mn * sizeof(bf), cudaMemcpyHostToDevice));
  ltLinear(x, w, false, dBiasB, true, yBf, 0, K, N, 0.f);
  ltLinear(x, w, false, dBiasB, true, yBf, M, K, 0, 0.f);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  if (hostbf(yBf, mn) != sentinelB) {
    fprintf(stderr, "  FAIL: ltLinear M=0 or N=0 modified output\n"); ++fails;
  }

  for (bool relu : {false, true}) {
    GK(cudaMemcpy(yBf, nanB.data(), mn * sizeof(bf), cudaMemcpyHostToDevice));
    ltLinear(x, w, false, dBiasB, relu, yBf, M, 0, N, 0.f);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    const auto gotB = hostbf(yBf, mn);
    for (size_t i = 0; i < mn; ++i) {
      const float exp = (relu && hBiasF[i % N] < 0.f) ? 0.f : hBiasF[i % N];
      if (f32FromBf(gotB[i]) != exp) {
        fprintf(stderr, "  FAIL: ltLinear K=0 bf16 relu=%d at %zu got %g expected %g\n", (int)relu, i, f32FromBf(gotB[i]), exp);
        ++fails; break;
      }
    }

    GK(cudaMemcpy(yF32, sentinelF.data(), mn * sizeof(float), cudaMemcpyHostToDevice));
    ltLinear(x, w, false, dBiasF, relu, yF32, M, 0, N, 1.f);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    const auto gotF = hostv(yF32, mn);
    for (size_t i = 0; i < mn; ++i) {
      float exp = 3.25f + hBiasF[i % N];
      if (relu && exp < 0.f) exp = 0.f;
      if (gotF[i] != exp) {
        fprintf(stderr, "  FAIL: ltLinear K=0 f32 beta=1 relu=%d at %zu got %g expected %g\n", (int)relu, i, gotF[i], exp);
        ++fails; break;
      }
    }
  }

  // ltLinear misaligned y+1 (2-byte aligned bf*) after warming the aligned plan for the same shape!
  {
    const int LM = 64, LK = 64, LN = 64;
    const float wVals[5] = {0.25f, 0.5f, 0.0f, 0.25f, 0.5f};
    std::vector<uint16_t> hX((size_t)LM * LK + 2);
    std::vector<uint16_t> hW((size_t)LK * LN + 2);
    for (size_t i = 0; i < hX.size(); ++i) hX[i] = bfFromF32(0.25f * (float)(i % 3));
    for (size_t i = 0; i < hW.size(); ++i) hW[i] = bfFromF32(wVals[i % 5]);
    std::vector<uint16_t> hB(LN, 0);
    for (int i = 0; i < LN; ++i) hB[i] = bfFromF32(0.25f * (float)(i % 5));
    const uint16_t ySent = bfFromF32(-99.f);
    const std::vector<uint16_t> hYSent((size_t)LM * LN + 2, ySent);
    auto refAt = [&](int xOff, int wOff, int m, int n) -> float {
      float acc = f32FromBf(hB[n]);
      for (int k = 0; k < LK; ++k)
        acc += f32FromBf(hX[(size_t)m * LK + k + xOff]) * f32FromBf(hW[(size_t)k * LN + n + wOff]);
      return acc;
    };
    bf* dx = bfGet((size_t)LM * LK + 2);
    bf* dw = bfGet((size_t)LK * LN + 2);
    bf* db = bfGet(LN);
    bf* dy = bfGet((size_t)LM * LN + 2);
    GK(cudaMemcpy(dx, hX.data(), hX.size() * sizeof(bf), cudaMemcpyHostToDevice));
    GK(cudaMemcpy(dw, hW.data(), hW.size() * sizeof(bf), cudaMemcpyHostToDevice));
    GK(cudaMemcpy(db, hB.data(), hB.size() * sizeof(bf), cudaMemcpyHostToDevice));
    // Warm aligned plan first, then call with 2-byte-aligned y+1 (and x+1, w+1).
    ltLinear(dx, dw, false, db, false, dy, LM, LK, LN, 0.f);
    GK(cudaMemcpy(dy, hYSent.data(), hYSent.size() * sizeof(bf), cudaMemcpyHostToDevice));
    ltLinear(dx, dw, false, db, false, dy + 1, LM, LK, LN, 0.f);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    const auto gotY1 = hostbf(dy, (size_t)LM * LN + 2);
    if (gotY1[0] != ySent || gotY1[(size_t)LM * LN + 1] != ySent) {
      fprintf(stderr, "  FAIL: ltLinear misaligned y+1 clobbered guard sentinels (%g, %g)\n",
              f32FromBf(gotY1[0]), f32FromBf(gotY1[(size_t)LM * LN + 1]));
      ++fails;
    }
    for (int m = 0; m < LM; ++m) {
      bool bad = false;
      for (int n = 0; n < LN; ++n) {
        const float exp = refAt(0, 0, m, n);
        const float got = f32FromBf(gotY1[(size_t)m * LN + n + 1]);
        if (got != exp) {
          fprintf(stderr, "  FAIL: ltLinear misaligned y+1 at [%d,%d] got %g expected %g\n", m, n, got, exp);
          ++fails; bad = true; break;
        }
      }
      if (bad) break;
    }
    GK(cudaMemcpy(dy, hYSent.data(), hYSent.size() * sizeof(bf), cudaMemcpyHostToDevice));
    ltLinear(dx + 1, dw + 1, false, db, false, dy + 1, LM, LK, LN, 0.f);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    const auto gotAll1 = hostbf(dy, (size_t)LM * LN + 2);
    if (gotAll1[0] != ySent || gotAll1[(size_t)LM * LN + 1] != ySent) {
      fprintf(stderr, "  FAIL: ltLinear misaligned x+1,w+1,y+1 clobbered guard sentinels (%g, %g)\n",
              f32FromBf(gotAll1[0]), f32FromBf(gotAll1[(size_t)LM * LN + 1]));
      ++fails;
    }
    int shiftedDiffs = 0;
    for (int m = 0; m < LM; ++m) {
      bool bad = false;
      for (int n = 0; n < LN; ++n) {
        const float exp = refAt(1, 1, m, n);
        if (exp != refAt(0, 0, m, n)) ++shiftedDiffs;
        const float got = f32FromBf(gotAll1[(size_t)m * LN + n + 1]);
        if (got != exp) {
          fprintf(stderr, "  FAIL: ltLinear misaligned x+1,w+1,y+1 at [%d,%d] got %g expected %g\n", m, n, got, exp);
          ++fails; bad = true; break;
        }
      }
      if (bad) break;
    }
    if (shiftedDiffs == 0) {
      fprintf(stderr, "  FAIL: misaligned x+1,w+1 test inputs did not change expected output\n");
      ++fails;
    }
  }
}

int main() {
  checkLnInnerRefusal();
  init();
  curandGenerator_t gen;
  curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
  curandSetPseudoRandomGeneratorSeed(gen, 19);

  checkTriMode0BiasRounding();
  checkLnBwdPairBiasOverflow();
  checkPackLinLargeK();
  checkPackQkvgAliased();
  checkAf3DropGridBiasAndNoSingle(gen);
  checkCaptureAndLtAlign();
  checkGemmExAndLtZeroDimAndAlign();

  curandDestroyGenerator(gen);
  printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
  return fails ? 1 : 0;
}
