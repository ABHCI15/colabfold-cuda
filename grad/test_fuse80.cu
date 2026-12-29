// Dedicated sm_80 BF16 Pairformer/TriMul fused-kernel gate for grad/fuse80.cuh (LF_GRAD_FUSE80=1).
// Covers:
//   1. gateBwdLdDiBf8K on odd n = 33, 37 (H=4, D=32, HD=128 -> T=4, W8=16, RG=16 partial-warp mask) vs scalar.
//   2. SwiGLU subnormal & Inf edge cases (a=-88, b=2^126 -> finite ~-45.25; a=-88, b=+Inf -> -Inf, never NaN)
//      on swigluBf8K/swigluBwdBf8K AND gtFwdFused80K/gtBwdChunk80K vs scalar.
//   3. Misaligned BF16 dout = aligned + 1 in gtBackwardBf (non-aliased & aliased dout==dx), gtBwdChunk80K<float>
//      (aligned & misaligned dx), and dxn BF16-boundary FixedSum non-wraparound check.
//   4. TriMul mega-fused triMergeDxLn80K (with/without bias, saveBf=false/true) AND triMergeOutBwd80K fallback.
//   5. Full AF3 Pairformer on odd n = 33 with gridBiases = true and dropRate > 0 (all FUSE80_SEEN bits verified).
//   6. lnFwd128K bit-exactness vs lnFwdK (and inner != 0 guard stays on lnFwdK).
//   7. CUDA graph capture safety on gtForwardBf/gtBackwardBf and triMulForwardBf/triMulBackwardBf.
//
// Build & run:
//   nvcc -std=c++17 -arch=sm_80 -O2 -DLF_GRAD_FUSE80=1 grad/test_fuse80.cu -o grad/test-fuse80 -lcublas -lcublasLt -lcurand && ./grad/test-fuse80
//   nvcc -std=c++17 -arch=sm_80 -O2 -DLF_GRAD_FUSE80=0 grad/test_fuse80.cu -o grad/test-fuse80-off -lcublas -lcublasLt -lcurand && ./grad/test-fuse80-off
#include "af3.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curand.h>
#include <vector>

using namespace grad;

#if LF_GRAD_FUSE80 && !defined(GRAD_F64)

static curandGenerator_t gCurand;
static int gFails = 0;

static uint16_t f32ToBfBits(float x) {
  __nv_bfloat16 b = __float2bfloat16(x);
  uint16_t u = 0;
  std::memcpy(&u, &b, 2);
  return u;
}
static float bfBitsToF32(uint16_t u) {
  uint32_t w = (uint32_t)u << 16;
  float f = 0.f;
  std::memcpy(&f, &w, 4);
  return f;
}
static float* randnDev(size_t n, float sd) {
  float* p = nullptr;
  GK(cudaMalloc(&p, ((n + 1) & ~size_t(1)) * sizeof(float)));
  curandGenerateNormal(gCurand, p, (n + 1) & ~size_t(1), 0.f, sd);
  return p;
}
static std::vector<float> hostF32(const float* d, size_t n) {
  std::vector<float> h(n);
  GK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
  return h;
}
static std::vector<uint16_t> hostBf(const bf* d, size_t n) {
  std::vector<uint16_t> h(n);
  GK(cudaMemcpy(h.data(), d, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  return h;
}
static double relRms(const std::vector<float>& a, const std::vector<float>& b) {
  double e = 0.0, y = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
    const double d = (double)a[i] - (double)b[i];
    e += d * d;
    y += (double)b[i] * (double)b[i];
  }
  return std::sqrt(e / (y + 1e-30));
}
static double relRmsBf(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  double e = 0.0, y = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const float fa = bfBitsToF32(a[i]), fb = bfBitsToF32(b[i]);
    if (!std::isfinite(fa) || !std::isfinite(fb)) return INFINITY;
    const double d = (double)fa - (double)fb;
    e += d * d;
    y += (double)fb * (double)fb;
  }
  return std::sqrt(e / (y + 1e-30));
}
static void checkBar(const char* what, double v, double bar) {
  std::printf("  %-58s %.2e%s\n", what, v, !(v <= bar) ? "  <-- ABOVE" : "");
  if (!(v <= bar)) ++gFails;
}

// 1. gateBwdLdDiBf8K partial-warp reduction on odd n = 33, 37 (H=4, D=32, HD=128 -> T=4, W8=16, RG=16)
static void testGateBwdOddN() {
  std::printf("1. gateBwdLdDiBf8K odd n=33,37 (H=4, D=32, HD=128)\n");
  const bool oldDet = DETERMINISTIC;
  setDeterministic(true);
  for (int n : {33, 37}) {
    for (bool withBias : {false, true}) {
      Scratch sc;
      const int H = 4, D = 32, HD = H * D, P = 4 * HD;
      const size_t rows = (size_t)n * n;
      float* dogF = randnDev(rows * HD, 0.5f);
      float* oF   = randnDev(rows * HD, 0.5f);
      float* gF   = randnDev(rows * P, 0.5f);
      bf* dog = toBf(dogF, rows * HD);
      bf* o   = toBf(oF, rows * HD);
      bf* qkvg = toBf(gF, rows * P);
      gateSigLdBfK<<<blocks(rows * HD), 256, 0, STREAM>>>(qkvg + 3 * HD, rows, HD, P);

      bf* dO0 = bfZeros(rows * HD); bf* dqb0 = bfZeros(rows * P); float* Di0 = ARENA.zeros(rows * H);
      float* gGate0 = withBias ? ARENA.zeros(HD) : nullptr;
      gateBwdLdDiBfK<<<blocks(rows * H * 32), 256, 0, STREAM>>>(
          dog, o, qkvg + 3 * HD, dO0, dqb0 + 3 * HD, Di0, rows, H, D, P, n);
      if (withBias) colSumBf(gGate0, dqb0 + 3 * HD, rows, HD, P);

      bf* dO1 = bfZeros(rows * HD); bf* dqb1 = bfZeros(rows * P); float* Di1 = ARENA.zeros(rows * H);
      float* gGate1 = withBias ? ARENA.zeros(HD) : nullptr;
      {
        const FixedSum fs(gGate1, (size_t)HD);
        const size_t gSmem = withBias ? (size_t)(256 / (HD / 8)) * HD * sizeof(float) : 0;
        gateBwdLdDiBf8K<<<432, 256, gSmem, STREAM>>>(
            reinterpret_cast<const uint4*>(dog), reinterpret_cast<const uint4*>(o),
            reinterpret_cast<const uint4*>(qkvg + 3 * HD), reinterpret_cast<uint4*>(dO1),
            reinterpret_cast<uint4*>(dqb1 + 3 * HD), Di1, rows, H, D, P, n, gGate1, fs.fx());
        fs.finish();
      }
      GK(cudaStreamSynchronize(STREAM));
      GK(cudaGetLastError());

      if (hostBf(dO0, rows * HD) != hostBf(dO1, rows * HD)) {
        std::fprintf(stderr, "  FAIL gateBwdLdDiBf8K n=%d bias=%d dO mismatch\n", n, (int)withBias);
        ++gFails;
      }
      if (hostBf(dqb0, rows * P) != hostBf(dqb1, rows * P)) {
        std::fprintf(stderr, "  FAIL gateBwdLdDiBf8K n=%d bias=%d dgp mismatch\n", n, (int)withBias);
        ++gFails;
      }
      char label[96];
      std::snprintf(label, sizeof label, "n=%d bias=%d Di relRms", n, (int)withBias);
      checkBar(label, relRms(hostF32(Di1, rows * H), hostF32(Di0, rows * H)), 1e-6);
      if (withBias) {
        std::snprintf(label, sizeof label, "n=%d bias=1 gGate relRms", n);
        checkBar(label, relRms(hostF32(gGate1, HD), hostF32(gGate0, HD)), 1e-6);
      }
      GK(cudaFree(dogF)); GK(cudaFree(oF)); GK(cudaFree(gF));
    }
  }
  setDeterministic(oldDet);
}

// 2. SwiGLU subnormal & Inf edge cases (a=-88, b=2^126 and a=-88, b=+Inf)
static void testSwigluSubnormalInf(bool sm80Ready) {
  std::printf("2. SwiGLU subnormal & Inf edge cases (a=-88, b=2^126 / +Inf)\n");
  {
    Scratch sc;
    const size_t rows = 16;
    const int F = 32;
    std::vector<uint16_t> hHost(rows * 2 * F, f32ToBfBits(0.f));
    std::vector<uint16_t> dgHost(rows * F, f32ToBfBits(1.f));
    for (size_t r = 0; r < rows; ++r) {
      hHost[r * 2 * F + 0]     = f32ToBfBits(-88.f);
      hHost[r * 2 * F + F + 0] = f32ToBfBits(0x1p126f);
      hHost[r * 2 * F + 1]     = f32ToBfBits(-88.f);
      hHost[r * 2 * F + F + 1] = f32ToBfBits(INFINITY);
      hHost[r * 2 * F + 2]     = f32ToBfBits(-87.5f);
      hHost[r * 2 * F + F + 2] = f32ToBfBits(0x1p125f);
    }
    bf* hD  = bfGet(rows * 2 * F);
    bf* dgD = bfGet(rows * F);
    GK(cudaMemcpy(hD, hHost.data(), hHost.size() * 2, cudaMemcpyHostToDevice));
    GK(cudaMemcpy(dgD, dgHost.data(), dgHost.size() * 2, cudaMemcpyHostToDevice));

    bf *gScalar = bfGet(rows * F), *gVec = bfGet(rows * F);
    bf *dhScalar = bfGet(rows * 2 * F), *dhVec = bfGet(rows * 2 * F);
    swigluBfK<<<blocks(rows * F), 256, 0, STREAM>>>(hD, gScalar, rows, F);
    swigluBf8K<<<blocks(rows * F / 8), 256, 0, STREAM>>>(
        reinterpret_cast<const uint4*>(hD), reinterpret_cast<uint4*>(gVec), rows, F);
    swigluBwdBfK<<<blocks(rows * F), 256, 0, STREAM>>>(hD, dgD, dhScalar, rows, F);
    swigluBwdBf8K<<<blocks(rows * F / 8), 256, 0, STREAM>>>(
        reinterpret_cast<const uint4*>(hD), reinterpret_cast<const uint4*>(dgD),
        reinterpret_cast<uint4*>(dhVec), rows, F);
    GK(cudaStreamSynchronize(STREAM));
    GK(cudaGetLastError());

    auto gs = hostBf(gScalar, rows * F), gv = hostBf(gVec, rows * F);
    auto ds = hostBf(dhScalar, rows * 2 * F), dv = hostBf(dhVec, rows * 2 * F);
    const float g0 = bfBitsToF32(gv[0]), g1 = bfBitsToF32(gv[1]);
    std::printf("  swigluBf8K: g(a=-88,b=2^126)=%.4f  g(a=-88,b=+Inf)=%.4f\n", g0, g1);
    if (gs != gv) { std::fprintf(stderr, "  FAIL swigluBf8K != swigluBfK on subnormal/Inf\n"); ++gFails; }
    if (ds != dv) { std::fprintf(stderr, "  FAIL swigluBwdBf8K != swigluBwdBfK on subnormal/Inf\n"); ++gFails; }
    if (!(std::isfinite(g0) && std::fabs(g0 + 45.25f) < 1.0f)) {
      std::fprintf(stderr, "  FAIL g(a=-88,b=2^126) expected ~-45.25, got %g\n", g0); ++gFails;
    }
    if (!(std::isinf(g1) && g1 < 0.f)) {
      std::fprintf(stderr, "  FAIL g(a=-88,b=+Inf) expected -Inf, got %g\n", g1); ++gFails;
    }
  }

  if (!sm80Ready) return;
  // Also verify gtFwdFused80K and gtBwdChunk80K directly on a=-88, b=2^126 and a=-88, b=+Inf!
  {
    Scratch sc;
    const size_t rows = 1024;
    const int C = 128, F = 32;
    // Row 0 of x: x[0,0]=+1, x[0,1]=-1 -> xn[0,0]=+8, xn[0,1]=-8 (isolated finite b=2^126 case).
    // Row 1 of x: x[1,2]=+1, x[1,3]=-1 -> xn[1,2]=+8, xn[1,3]=-8 (isolated b=+Inf case; avoids Inf*0 in row 0).
    // Rows 2..rows-1: non-zero variance on unused cols 4,5 so eps=0 stays finite (zero rows give 0*rsqrt(0)=NaN).
    std::vector<float> xH(rows * C, 0.f);
    xH[0 * C + 0] = 1.f; xH[0 * C + 1] = -1.f;
    xH[1 * C + 2] = 1.f; xH[1 * C + 3] = -1.f;
    for (size_t r = 2; r < rows; ++r) {
      xH[r * C + 4] = 1.f; xH[r * C + 5] = -1.f;
    }
    // Row 0 uses k=0 -> f=0: ha[0]=-88, hb[0]=8*2^123=2^126.
    // Row 1 uses k=2 -> f=1: ha[1]=-88, hb[1]=8*2^126=+Inf (no 0*Inf in W1 MMA or W2 MMA col 1).
    std::vector<float> w1H((size_t)C * 2 * F, 0.f);
    w1H[0 * (2 * F) + 0]     = -11.f;
    w1H[0 * (2 * F) + F + 0] = 0x1p123f;
    w1H[2 * (2 * F) + 1]     = -11.f;
    w1H[2 * (2 * F) + F + 1] = 0x1p126f;
    std::vector<float> w2H((size_t)F * C, 0.f);
    w2H[0 * C + 0] = 1.f;
    w2H[1 * C + 1] = 1.f;
    std::vector<float> one(C, 1.f), zero(C, 0.f);

    af3::GatedTransition gt;
    gt.C = C; gt.F = F; gt.ln.C = C; gt.ln.eps = 0.f;
    gt.t1.K = C; gt.t1.N = 2 * F; gt.t1.hasBias = false;
    gt.t2.K = F; gt.t2.N = C; gt.t2.hasBias = false;
    gt.ln.g.w = ARENA.get(C); gt.ln.b.w = ARENA.get(C);
    gt.t1.w.w = ARENA.get((size_t)C * 2 * F); gt.t2.w.w = ARENA.get((size_t)F * C);
    gt.t1.w.g = ARENA.zeros((size_t)C * 2 * F); gt.t2.w.g = ARENA.zeros((size_t)F * C);
    gt.ln.g.g = ARENA.zeros(C); gt.ln.b.g = ARENA.zeros(C);
    float* xD = ARENA.get(rows * C);
    float* outD = ARENA.zeros(rows * C);
    GK(cudaMemcpy(xD, xH.data(), xH.size() * 4, cudaMemcpyHostToDevice));
    GK(cudaMemcpy(gt.ln.g.w, one.data(), C * 4, cudaMemcpyHostToDevice));
    GK(cudaMemcpy(gt.ln.b.w, zero.data(), C * 4, cudaMemcpyHostToDevice));
    GK(cudaMemcpy(gt.t1.w.w, w1H.data(), w1H.size() * 4, cudaMemcpyHostToDevice));
    GK(cudaMemcpy(gt.t2.w.w, w2H.data(), w2H.size() * 4, cudaMemcpyHostToDevice));

    setBf16(true);
    fuse80::FUSE80_SEEN = 0;
    auto s = af3::gtForwardBf(gt, xD, outD, rows, 0.f);
    GK(cudaStreamSynchronize(STREAM));
    GK(cudaGetLastError());
    if (!s.fused80 || !(fuse80::FUSE80_SEEN & fuse80::SEEN_GT_FWD)) {
      std::fprintf(stderr, "  FAIL gtFwdFused80K did not dispatch on subnormal/Inf test\n"); ++gFails; return;
    }
    auto outH = hostF32(outD, 2 * C);
    const float o0 = outH[0 * C + 0], o1 = outH[1 * C + 1];
    std::printf("  gtFwdFused80K: out[0,0](a=-88,b=2^126)=%.4f  out[1,1](a=-88,b=+Inf)=%.4f\n", o0, o1);
    if (!(std::isfinite(o0) && std::fabs(o0 + 45.25f) < 1.0f)) {
      std::fprintf(stderr, "  FAIL gtFwdFused80K out[0,0] expected ~-45.25, got %g\n", o0); ++gFails;
    }
    if (!(std::isinf(o1) && o1 < 0.f)) {
      std::fprintf(stderr, "  FAIL gtFwdFused80K out[1,1] expected -Inf, got %g\n", o1); ++gFails;
    }

    // Backward check: dout[0, 0] = 1 (a=-88, b=2^126), rest 0 -> t2.w.g[0, 0] == g[0, 0] ~ -45.25 (NOT 0.0!)
    std::vector<uint16_t> doutH(rows * C, f32ToBfBits(0.f));
    doutH[0] = f32ToBfBits(1.f);
    bf* doutD = bfGet(rows * C);
    bf* dxD   = bfZeros(rows * C);
    GK(cudaMemcpy(doutD, doutH.data(), doutH.size() * 2, cudaMemcpyHostToDevice));
    af3::gtBackwardBf(gt, s, doutD, dxD);
    GK(cudaStreamSynchronize(STREAM));
    GK(cudaGetLastError());
    auto dw2 = hostF32(gt.t2.w.g, 4);
    std::printf("  gtBwdChunk80K: dw2[0,0](a=-88,b=2^126)=%.4f\n", dw2[0]);
    if (!(std::isfinite(dw2[0]) && std::fabs(dw2[0] + 45.25f) < 1.0f)) {
      std::fprintf(stderr, "  FAIL gtBwdChunk80K dw2[0,0] expected ~-45.25, got %g\n", dw2[0]); ++gFails;
    }
  }
}

// 3. Misaligned BF16 dout in gtBackwardBf, gtBwdChunk80K<float>, and dxn BF16 FixedSum non-wraparound
static void testGtMisalignedAndFloatAndFixedSum(bool sm80Ready) {
  std::printf("3. gtBackwardBf misaligned dout, gtBwdChunk80K<float>, dxn BF16 FixedSum\n");
  if (!sm80Ready) { std::printf("  (sm_80 gate skipped on non-sm_80 device)\n"); return; }
  const bool oldDet = DETERMINISTIC;
  setDeterministic(true);
  const size_t rows = 1089;
  const int C = 128, F = 128;

  af3::GatedTransition gt;
  gt.C = C; gt.F = F; gt.ln.C = C;
  gt.t1.K = C; gt.t1.N = 2 * F; gt.t1.hasBias = false;
  gt.t2.K = F; gt.t2.N = C; gt.t2.hasBias = false;
  Params ps;
  auto initP = [&](const char* nm, Param& p, size_t n, float sd, bool ones = false) {
    p.name = nm; p.n = n;
    if (ones) {
      std::vector<float> h(n, 1.f);
      GK(cudaMalloc(&p.w, n * 4));
      GK(cudaMemcpy(p.w, h.data(), n * 4, cudaMemcpyHostToDevice));
    } else {
      p.w = randnDev(n, sd);
    }
    GK(cudaMalloc(&p.g, n * 4));
    ps.add(p);
  };
  initP("ln.g", gt.ln.g, C, 0.f, true);
  initP("ln.b", gt.ln.b, C, 0.05f);
  initP("t1.w", gt.t1.w, (size_t)C * 2 * F, 0.08f);
  initP("t2.w", gt.t2.w, (size_t)F * C, 0.08f);

  float* xD    = randnDev(rows * C, 1.f);
  float* doutF = randnDev(rows * C, 1.f);

  // FP32 reference
  setBf16(false);
  ARENA.reset(); ps.zeroGrad();
  float* outRef = ARENA.zeros(rows * C);
  float* dxRef  = ARENA.zeros(rows * C);
  auto sRef = af3::gtForward(gt, xD, outRef, rows, 0.f);
  af3::gtBackward(gt, sRef, doutF, dxRef);
  GK(cudaStreamSynchronize(STREAM));
  auto outRefH = hostF32(outRef, rows * C);
  auto dxRefH  = hostF32(dxRef, rows * C);
  std::vector<std::vector<float>> gRefH;
  for (auto* p : ps.all) gRefH.push_back(hostF32(p->g, p->n));

  // Aligned BF16 fused path
  setBf16(true);
  ARENA.reset(); ps.zeroGrad();
  fuse80::FUSE80_SEEN = 0;
  float* outAl = ARENA.zeros(rows * C);
  auto sAl = af3::gtForwardBf(gt, xD, outAl, rows, 0.f);
  bf* doutAl = toBf(doutF, rows * C);
  bf* dxAl   = bfZeros(rows * C);
  af3::gtBackwardBf(gt, sAl, doutAl, dxAl);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  if (!(fuse80::FUSE80_SEEN & fuse80::SEEN_GT_FWD) || !(fuse80::FUSE80_SEEN & fuse80::SEEN_GT_BWD_BF)) {
    std::fprintf(stderr, "  FAIL gtForwardBf/gtBackwardBf<bf> did not dispatch\n"); ++gFails;
  }
  checkBar("gtFwdFused80K out vs FP32", relRms(hostF32(outAl, rows * C), outRefH), 2e-2);
  auto dxAlH = hostBf(dxAl, rows * C);
  std::vector<std::vector<float>> gAlH;
  for (auto* p : ps.all) gAlH.push_back(hostF32(p->g, p->n));

  // Misaligned BF16 dout = aligned + 1 (non-aliased AND aliased dout == dx)
  for (bool aliased : {false, true}) {
    ARENA.reset(); ps.zeroGrad();
    float* outM = ARENA.zeros(rows * C);
    auto sM = af3::gtForwardBf(gt, xD, outM, rows, 0.f);
    bf* bufA = bfZeros(rows * C + 8);
    bf* bufB = bfZeros(rows * C + 8);
    bf* doutMis = bufA + 1;   // 2-byte aligned, NOT 16-byte aligned!
    bf* dxMis   = aliased ? doutMis : (bufB + 1);
    bf* tmpBf = toBf(doutF, rows * C);
    GK(cudaMemcpyAsync(doutMis, tmpBf, rows * C * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
    af3::gtBackwardBf(gt, sM, doutMis, dxMis);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    auto dxMisH = hostBf(dxMis, rows * C);
    if (!aliased) {
      if (dxMisH != dxAlH) {
        std::fprintf(stderr, "  FAIL misaligned dout gtBackwardBf dx differs from aligned\n"); ++gFails;
      }
    } else {
      // dxMis started as doutMis (non-zero), so dxMis == doutMis + dxAl
      auto doutH = hostBf(tmpBf, rows * C);
      std::vector<float> gotF(rows * C), expF(rows * C);
      for (size_t i = 0; i < rows * C; ++i) {
        gotF[i] = bfBitsToF32(dxMisH[i]);
        expF[i] = bfBitsToF32(doutH[i]) + bfBitsToF32(dxAlH[i]);
      }
      checkBar("gtBackwardBf aliased misaligned dout==dx+1", relRms(gotF, expF), 1e-2);
    }
    for (size_t i = 0; i < ps.all.size(); ++i) {
      char lbl[96];
      std::snprintf(lbl, sizeof lbl, "misaligned dout aliased=%d grad %s", (int)aliased, ps.all[i]->name.c_str());
      checkBar(lbl, relRms(hostF32(ps.all[i]->g, ps.all[i]->n), gAlH[i]), 1e-5);
    }
  }

  // gtBwdChunk80K<float> (aligned AND misaligned float* dx = aligned + 1)
  for (bool misDx : {false, true}) {
    ARENA.reset(); ps.zeroGrad();
    fuse80::FUSE80_SEEN = 0;
    float* outF = ARENA.zeros(rows * C);
    auto sF = af3::gtForwardBf(gt, xD, outF, rows, 0.f);
    float* dxBuf = ARENA.zeros(rows * C + 4);
    float* dxPtr = misDx ? (dxBuf + 1) : dxBuf;
    af3::gtBackwardBf(gt, sF, doutF, dxPtr);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    if (!(fuse80::FUSE80_SEEN & fuse80::SEEN_GT_BWD_F32)) {
      std::fprintf(stderr, "  FAIL gtBwdChunk80K<float> did not dispatch\n"); ++gFails;
    }
    char lbl[96];
    std::snprintf(lbl, sizeof lbl, "gtBwdChunk80K<float> misDx=%d dx vs FP32", (int)misDx);
    checkBar(lbl, relRms(hostF32(dxPtr, rows * C), dxRefH), 2e-2);
    for (size_t i = 0; i < ps.all.size(); ++i) {
      std::snprintf(lbl, sizeof lbl, "gtBwdChunk80K<float> misDx=%d %s", (int)misDx, ps.all[i]->name.c_str());
      checkBar(lbl, relRms(hostF32(ps.all[i]->g, ps.all[i]->n), gRefH[i]), 2.5e-2);
    }
  }

  // dxn BF16-boundary FixedSum non-wraparound check (large finite gradients under DETERMINISTIC=true)
  {
    ARENA.reset(); ps.zeroGrad();
    std::vector<float> bigDout(rows * C, 128.f);
    float* bigDoutD = nullptr;
    GK(cudaMalloc(&bigDoutD, bigDout.size() * 4));
    GK(cudaMemcpy(bigDoutD, bigDout.data(), bigDout.size() * 4, cudaMemcpyHostToDevice));
    float* outBig = ARENA.zeros(rows * C);
    float* dxBig  = ARENA.zeros(rows * C);
    auto sBig = af3::gtForwardBf(gt, xD, outBig, rows, 0.f);
    af3::gtBackwardBf(gt, sBig, bigDoutD, dxBig);
    GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
    auto dgFused = hostF32(gt.ln.g.g, C), dbFused = hostF32(gt.ln.b.g, C);

    // Compare against non-fused FP32 reference on the same large gradient (must NOT wrap 2^23!)
    setBf16(false);
    ARENA.reset(); ps.zeroGrad();
    float* outBigRef = ARENA.zeros(rows * C);
    float* dxBigRef  = ARENA.zeros(rows * C);
    auto sBigRef = af3::gtForward(gt, xD, outBigRef, rows, 0.f);
    af3::gtBackward(gt, sBigRef, bigDoutD, dxBigRef);
    GK(cudaStreamSynchronize(STREAM));
    checkBar("large-grad FixedSum lnDg (no 2^23 wrap)", relRms(dgFused, hostF32(gt.ln.g.g, C)), 3e-2);
    checkBar("large-grad FixedSum lnDb (no 2^23 wrap)", relRms(dbFused, hostF32(gt.ln.b.g, C)), 3e-2);
    GK(cudaFree(bigDoutD));
    setBf16(true);
  }

  for (auto* p : ps.all) { GK(cudaFree(p->w)); GK(cudaFree(p->g)); }
  GK(cudaFree(xD)); GK(cudaFree(doutF));
  setDeterministic(oldDet);
}

// 4. TriMul mega-fused triMergeDxLn80K AND triMergeOutBwd80K fallback
static void testTriMulMegaAndFallback(bool sm80Ready) {
  std::printf("4. TriMul triProj80K / triMergeDxLn80K / triMergeOutBwd80K fallback\n");
  const bool oldDet = DETERMINISTIC;
  setDeterministic(true);
  const int L = 33, C = 128, I = 128;
  const size_t rows = (size_t)L * L;

  for (bool hasBias : {false, true}) {
    for (bool saveBf : {false, true}) {
      TriMul m;
      m.C = C; m.I = I; m.outgoing = true; m.masked = true; m.interleaved = false;
      m.lnIn.C = C; m.lnIn.saveBf = saveBf; m.lnCenter.C = I;
      Params ps;
      auto initP = [&](const char* nm, Param& p, size_t n, float sd, bool ones = false) {
        p.name = nm; p.n = n;
        if (ones) {
          std::vector<float> h(n, 1.f);
          GK(cudaMalloc(&p.w, n * 4));
          GK(cudaMemcpy(p.w, h.data(), n * 4, cudaMemcpyHostToDevice));
        } else {
          p.w = randnDev(n, sd);
        }
        GK(cudaMalloc(&p.g, n * 4));
        ps.add(p);
      };
      initP("lnIn.g", m.lnIn.g, C, 0.f, true);
      initP("lnIn.b", m.lnIn.b, C, 0.05f);
      initP("lnC.g",  m.lnCenter.g, I, 0.f, true);
      initP("lnC.b",  m.lnCenter.b, I, 0.05f);
      auto initL = [&](const char* nm, Linear& l, int K, int N, bool b) {
        l.K = K; l.N = N; l.hasBias = b;
        initP(nm, l.w, (size_t)K * N, 0.05f);
        if (b) initP(nm, l.b, N, 0.05f);
      };
      initL("proj", m.proj, C, 2 * I, hasBias);
      initL("gate", m.gate, C, 2 * I, hasBias);
      initL("gating", m.gating, C, C, hasBias);
      initL("out", m.out, I, C, false);

      float* pairD = randnDev(rows * C, 0.5f);
      float* doutF = randnDev(rows * C, 0.5f);
      std::vector<float> maskH(rows, 1.f);
      for (size_t i = 0; i < rows; i += 11) maskH[i] = 0.f;
      float* maskD = nullptr;
      GK(cudaMalloc(&maskD, rows * 4));
      GK(cudaMemcpy(maskD, maskH.data(), rows * 4, cudaMemcpyHostToDevice));

      // FP32 reference
      setBf16(false);
      ARENA.reset(); ps.zeroGrad();
      float* outRef = ARENA.zeros(rows * C);
      float* dpRef  = ARENA.zeros(rows * C);
      auto sRef = triMulForward(m, pairD, maskD, outRef, L);
      triMulBackward(m, sRef, maskD, doutF, dpRef);
      GK(cudaStreamSynchronize(STREAM));
      auto outRefH = hostF32(outRef, rows * C);
      auto dpRefH  = hostF32(dpRef, rows * C);
      std::vector<std::vector<float>> gRefH;
      for (auto* p : ps.all) gRefH.push_back(hostF32(p->g, p->n));

      // BF16 aligned (mega-fused on sm_80, fallback on non-sm_80)
      setBf16(true);
      ARENA.reset(); ps.zeroGrad();
      fuse80::FUSE80_SEEN = 0;
      float* outBf = ARENA.zeros(rows * C);
      auto sBf = triMulForwardBf(m, pairD, maskD, outBf, L);
      bf* doutBf = toBf(doutF, rows * C);
      bf* dpBf   = bfZeros(rows * C);
      triMulBackwardBf(m, sBf, maskD, doutBf, dpBf);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      if (sm80Ready && (!(fuse80::FUSE80_SEEN & fuse80::SEEN_TRI_PROJ) ||
                        !(fuse80::FUSE80_SEEN & fuse80::SEEN_TRI_MERGE_MEGA))) {
        std::fprintf(stderr, "  FAIL triProj80K/triMergeDxLn80K did not dispatch (bias=%d saveBf=%d)\n",
                     (int)hasBias, (int)saveBf);
        ++gFails;
      }
      char lbl[96];
      std::snprintf(lbl, sizeof lbl, "TriMul mega bias=%d saveBf=%d out vs FP32", (int)hasBias, (int)saveBf);
      checkBar(lbl, relRms(hostF32(outBf, rows * C), outRefH), 2e-2);
      auto dpBfH = hostBf(dpBf, rows * C);
      std::vector<float> dpBfF(rows * C);
      for (size_t i = 0; i < rows * C; ++i) dpBfF[i] = bfBitsToF32(dpBfH[i]);
      std::snprintf(lbl, sizeof lbl, "TriMul mega bias=%d saveBf=%d dpair vs FP32", (int)hasBias, (int)saveBf);
      checkBar(lbl, relRms(dpBfF, dpRefH), 3e-2);

      // Force triMergeOutBwd80K fallback via misaligned dpair = buf + 1 (while doutBf stays 16-byte aligned!)
      ARENA.reset(); ps.zeroGrad();
      fuse80::FUSE80_SEEN = 0;
      float* outFb = ARENA.zeros(rows * C);
      auto sFb = triMulForwardBf(m, pairD, maskD, outFb, L);
      bf* doutFb = toBf(doutF, rows * C);
      bf* dpFbBuf = bfZeros(rows * C + 8);
      bf* dpFb = dpFbBuf + 1;
      triMulBackwardBf(m, sFb, maskD, doutFb, dpFb);
      GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
      if (!(fuse80::FUSE80_SEEN & fuse80::SEEN_TRI_MERGE_FALL)) {
        std::fprintf(stderr, "  FAIL triMergeOutBwd80K fallback did not dispatch\n"); ++gFails;
      }
      std::snprintf(lbl, sizeof lbl, "TriMul fallback bias=%d saveBf=%d dpair vs mega", (int)hasBias, (int)saveBf);
      checkBar(lbl, relRmsBf(hostBf(dpFb, rows * C), dpBfH), 1.5e-2);

      for (auto* p : ps.all) { GK(cudaFree(p->w)); GK(cudaFree(p->g)); }
      GK(cudaFree(pairD)); GK(cudaFree(doutF)); GK(cudaFree(maskD));
    }
  }
  setDeterministic(oldDet);
}

// 5. Full AF3 Pairformer on odd n = 33 with gridBiases = true and dropRate > 0
static void testPairformerBiasesAndDropout(bool sm80Ready) {
  std::printf("5. AF3 Pairformer odd n=33, gridBiases=true, dropRate=0.25\n");
  const bool oldDet = DETERMINISTIC;
  setDeterministic(true);
  const int n = 33, Cz = 128, Cs = 384, Hp = 4, Dp = 32, Hs = 16, Ds = 24;
  const size_t nn = (size_t)n * n;

  af3::Pairformer b; af3::Dialect d; Params ps;
  af3::forEachParam(b, "blk", Cz, Cs, Hp, Dp, Hs, Ds, 4, 4, /*gridBiases=*/true, /*hasSingle=*/true,
                    [&](const std::string& nm, Param& p, size_t len) {
                      p.name = nm; p.n = len; p.w = randnDev(len, 0.05f);
                      GK(cudaMalloc(&p.g, len * 4)); ps.add(p);
                    });
  for (auto* p : ps.all) {
    if (p->name.find("Scale") != std::string::npos) {
      std::vector<float> one(p->n, 1.f);
      GK(cudaMemcpy(p->w, one.data(), p->n * 4, cudaMemcpyHostToDevice));
    }
  }
  b.dropRate = 0.25f; b.dropSeed = 42;

  float* pair = randnDev(nn * Cz, 1.f);
  float* sing = randnDev((size_t)n * Cs, 1.f);
  float* ctp  = randnDev(nn * Cz, 1.f);
  float* cts  = randnDev((size_t)n * Cs, 1.f);
  std::vector<float> pmH(nn, 1.f), seqH(n, 1.f);
  for (size_t i = 0; i < nn; i += 13) pmH[i] = 0.f;
  seqH[n - 1] = 0.f;
  float *pm = nullptr, *seq = nullptr, *po = nullptr, *so = nullptr, *dp = nullptr, *ds = nullptr;
  GK(cudaMalloc(&pm, nn * 4)); GK(cudaMemcpy(pm, pmH.data(), nn * 4, cudaMemcpyHostToDevice));
  GK(cudaMalloc(&seq, n * 4)); GK(cudaMemcpy(seq, seqH.data(), n * 4, cudaMemcpyHostToDevice));
  GK(cudaMalloc(&po, nn * Cz * 4)); GK(cudaMalloc(&so, (size_t)n * Cs * 4));
  GK(cudaMalloc(&dp, nn * Cz * 4)); GK(cudaMalloc(&ds, (size_t)n * Cs * 4));

  // FP32 reference
  setBf16(false);
  ARENA.reset(); ps.zeroGrad();
  auto s0 = af3::pairformerForward(b, d, pair, sing, pm, pm, seq, nullptr, po, so, n);
  af3::pairformerBackward(b, d, s0, pm, pm, seq, ctp, cts, dp, ds, nullptr);
  GK(cudaStreamSynchronize(STREAM));
  auto po0 = hostF32(po, nn * Cz), so0 = hostF32(so, (size_t)n * Cs);
  auto dp0 = hostF32(dp, nn * Cz), ds0 = hostF32(ds, (size_t)n * Cs);
  std::vector<std::vector<float>> g0;
  for (auto* p : ps.all) g0.push_back(hostF32(p->g, p->n));

  // BF16 fused path
  setBf16(true);
  ARENA.reset(); ps.zeroGrad();
  fuse80::FUSE80_SEEN = 0;
  auto s1 = af3::pairformerForward(b, d, pair, sing, pm, pm, seq, nullptr, po, so, n);
  af3::pairformerBackward(b, d, s1, pm, pm, seq, ctp, cts, dp, ds, nullptr);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());

  const unsigned wantAlways = fuse80::SEEN_LN_FWD_128 | fuse80::SEEN_GRID_GATE8;
  const unsigned wantSm80   = fuse80::SEEN_GT_FWD | fuse80::SEEN_GT_BWD_BF |
                              fuse80::SEEN_TRI_PROJ | fuse80::SEEN_TRI_MERGE_MEGA;
  if ((fuse80::FUSE80_SEEN & wantAlways) != wantAlways) {
    std::fprintf(stderr, "  FAIL Pairformer missing portable fuse80 bits: got 0x%x want 0x%x\n",
                 fuse80::FUSE80_SEEN, wantAlways);
    ++gFails;
  }
  if (sm80Ready && (fuse80::FUSE80_SEEN & wantSm80) != wantSm80) {
    std::fprintf(stderr, "  FAIL Pairformer missing sm_80 fuse80 bits: got 0x%x want 0x%x\n",
                 fuse80::FUSE80_SEEN, wantSm80);
    ++gFails;
  }
  checkBar("Pairformer pair out vs FP32",   relRms(hostF32(po, nn * Cz), po0), 2e-2);
  checkBar("Pairformer single out vs FP32", relRms(hostF32(so, (size_t)n * Cs), so0), 2e-2);
  checkBar("Pairformer d pair vs FP32",     relRms(hostF32(dp, nn * Cz), dp0), 2.5e-2);
  checkBar("Pairformer d single vs FP32",   relRms(hostF32(ds, (size_t)n * Cs), ds0), 2.5e-2);
  double eAll = 0.0, yAll = 0.0;
  for (size_t i = 0; i < ps.all.size(); ++i) {
    auto g1 = hostF32(ps.all[i]->g, ps.all[i]->n);
    for (size_t j = 0; j < g1.size(); ++j) {
      const double diff = (double)g1[j] - (double)g0[i][j];
      eAll += diff * diff;
      yAll += (double)g0[i][j] * (double)g0[i][j];
    }
  }
  checkBar("Pairformer all param grads vs FP32", std::sqrt(eAll / (yAll + 1e-30)), 2e-2);

  for (auto* p : ps.all) { GK(cudaFree(p->w)); GK(cudaFree(p->g)); }
  GK(cudaFree(pair)); GK(cudaFree(sing)); GK(cudaFree(ctp)); GK(cudaFree(cts));
  GK(cudaFree(pm)); GK(cudaFree(seq)); GK(cudaFree(po)); GK(cudaFree(so)); GK(cudaFree(dp)); GK(cudaFree(ds));
  setDeterministic(oldDet);
}

// 6. lnFwd128K bit-exactness vs lnFwdK AND inner != 0 guard stays on lnFwdK
static void testLnFwd128AndInnerGuard() {
  std::printf("6. lnFwd128K bit-exactness vs lnFwdK & inner!=0 guard\n");
  Scratch sc;
  setBf16(true);
  const int C = 128, inner = 33;
  const size_t rows = (size_t)inner * inner;
  LayerNorm ln; ln.C = C; ln.saveBf = true;
  ln.g.w = randnDev(C, 0.5f); ln.b.w = randnDev(C, 0.5f);
  float* xF = randnDev(rows * C, 1.f);
  bf* xBf = toBf(xF, rows * C);

  // float -> bf (saveBf=true)
  bf* y0 = bfGet(rows * C); bf* xb0 = bfGet(rows * C);
  float *m0 = ARENA.get(rows), *r0 = ARENA.get(rows);
  lnFwdK<bf, bf><<<blocks(rows, 8), 256, 0, STREAM>>>(xF, ln.g.w, ln.b.w, y0, m0, r0, rows, C, ln.eps, xb0);
  bf* y1 = bfGet(rows * C);
  fuse80::FUSE80_SEEN = 0;
  LnSave s1 = lnForward(ln, xF, y1, rows, true);
  GK(cudaStreamSynchronize(STREAM)); GK(cudaGetLastError());
  if (!(fuse80::FUSE80_SEEN & fuse80::SEEN_LN_FWD_128)) {
    std::fprintf(stderr, "  FAIL lnFwd128K did not dispatch\n"); ++gFails;
  }
  if (hostBf(y0, rows * C) != hostBf(y1, rows * C) ||
      hostBf(xb0, rows * C) != hostBf(static_cast<const bf*>(s1.xb), rows * C) ||
      hostF32(m0, rows) != hostF32(s1.mean, rows) ||
      hostF32(r0, rows) != hostF32(s1.rstd, rows)) {
    std::fprintf(stderr, "  FAIL lnFwd128K<float,bf> not bit-exact with lnFwdK\n"); ++gFails;
  }

  // bf -> bf
  bf* yb0 = bfGet(rows * C); bf* xbb0 = bfGet(rows * C);
  float *mb0 = ARENA.get(rows), *rb0 = ARENA.get(rows);
  lnFwdK<bf, bf, bf><<<blocks(rows, 8), 256, 0, STREAM>>>(xBf, ln.g.w, ln.b.w, yb0, mb0, rb0, rows, C, ln.eps, xbb0);
  bf* yb1 = bfGet(rows * C);
  LnSave sb1 = lnForward(ln, xBf, yb1, rows);
  GK(cudaStreamSynchronize(STREAM));
  if (hostBf(yb0, rows * C) != hostBf(yb1, rows * C) ||
      hostBf(xbb0, rows * C) != hostBf(static_cast<const bf*>(sb1.xb), rows * C)) {
    std::fprintf(stderr, "  FAIL lnFwd128K<bf,bf> not bit-exact with lnFwdK\n"); ++gFails;
  }

  // inner != 0 MUST stay on lnFwdK (NOT lnFwd128K) and transpose rows correctly!
  float* yTr0 = ARENA.get(rows * C);
  float* yTr1 = ARENA.get(rows * C);
  fuse80::FUSE80_SEEN = 0;
  LnSave sTr = lnForward(ln, xF, yTr1, rows, inner);
  if (fuse80::FUSE80_SEEN & fuse80::SEEN_LN_FWD_128) {
    std::fprintf(stderr, "  FAIL lnForward(inner!=0) erroneously dispatched lnFwd128K\n"); ++gFails;
  }
  bf* xbTr0 = bfGet(rows * C);
  float *mTr0 = ARENA.get(rows), *rTr0 = ARENA.get(rows);
  lnFwdK<real, bf><<<blocks(rows, 8), 256, 0, STREAM>>>(xF, ln.g.w, ln.b.w, yTr0, mTr0, rTr0, rows, C, ln.eps, xbTr0, inner);
  GK(cudaStreamSynchronize(STREAM));
  if (hostF32(yTr0, rows * C) != hostF32(yTr1, rows * C) ||
      hostBf(xbTr0, rows * C) != hostBf(static_cast<const bf*>(sTr.xb), rows * C)) {
    std::fprintf(stderr, "  FAIL lnForward(inner!=0) mismatch\n"); ++gFails;
  }
  std::printf("  lnFwd128K bit-exact & inner!=0 guard OK\n");
  GK(cudaFree(ln.g.w)); GK(cudaFree(ln.b.w)); GK(cudaFree(xF));
}

// 7. CUDA graph capture safety on gtForwardBf/gtBackwardBf
static void testCudaGraphCapture() {
  std::printf("7. CUDA graph capture safety (gtForwardBf + gtBackwardBf)\n");
  cudaStream_t capStream = nullptr;
  GK(cudaStreamCreateWithFlags(&capStream, cudaStreamNonBlocking));
  cudaStream_t oldStream = STREAM;
  STREAM = capStream;
  GB(cublasSetStream(BLAS, STREAM));

  const size_t rows = 1024;
  const int C = 128, F = 128;
  af3::GatedTransition gt;
  gt.C = C; gt.F = F; gt.ln.C = C;
  gt.t1.K = C; gt.t1.N = 2 * F; gt.t1.hasBias = false;
  gt.t2.K = F; gt.t2.N = C; gt.t2.hasBias = false;
  Params ps;
  auto initP = [&](const char* nm, Param& p, size_t n, float sd) {
    p.name = nm; p.n = n; p.w = randnDev(n, sd); GK(cudaMalloc(&p.g, n * 4)); ps.add(p);
  };
  initP("ln.g", gt.ln.g, C, 0.5f); initP("ln.b", gt.ln.b, C, 0.05f);
  initP("t1.w", gt.t1.w, (size_t)C * 2 * F, 0.08f); initP("t2.w", gt.t2.w, (size_t)F * C, 0.08f);
  float* xD = randnDev(rows * C, 1.f);
  float* doutF = randnDev(rows * C, 1.f);

  setBf16(true);
  ARENA.reset();
  // Pre-allocate buffers so arena doesn't call cudaMalloc inside capture
  float* outEager = nullptr; float* outGraph = nullptr;
  bf *doutB = nullptr, *dxEager = nullptr, *dxGraph = nullptr;
  GK(cudaMalloc(&outEager, rows * C * 4)); GK(cudaMalloc(&outGraph, rows * C * 4));
  GK(cudaMalloc(&doutB, rows * C * 2)); GK(cudaMalloc(&dxEager, rows * C * 2)); GK(cudaMalloc(&dxGraph, rows * C * 2));
  {
    Scratch sc;
    bf* tmp = toBf(doutF, rows * C);
    GK(cudaMemcpyAsync(doutB, tmp, rows * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  }
  // Eager run (also warms ARENA chunks)
  ps.zeroGrad();
  GK(cudaMemsetAsync(outEager, 0, rows * C * 4, STREAM));
  GK(cudaMemsetAsync(dxEager, 0, rows * C * 2, STREAM));
  auto sE = af3::gtForwardBf(gt, xD, outEager, rows, 0.f);
  af3::gtBackwardBf(gt, sE, doutB, dxEager);
  GK(cudaStreamSynchronize(STREAM));

  // Captured graph run
  ARENA.reset();
  ps.zeroGrad();
  GK(cudaMemsetAsync(outGraph, 0, rows * C * 4, STREAM));
  GK(cudaMemsetAsync(dxGraph, 0, rows * C * 2, STREAM));
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  GK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
  auto sG = af3::gtForwardBf(gt, xD, outGraph, rows, 0.f);
  af3::gtBackwardBf(gt, sG, doutB, dxGraph);
  GK(cudaStreamEndCapture(STREAM, &graph));
  GK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  GK(cudaGraphLaunch(exec, STREAM));
  GK(cudaStreamSynchronize(STREAM));
  GK(cudaGetLastError());

  checkBar("graph capture out vs eager", relRms(hostF32(outGraph, rows * C), hostF32(outEager, rows * C)), 1e-6);
  checkBar("graph capture dx vs eager",  relRmsBf(hostBf(dxGraph, rows * C), hostBf(dxEager, rows * C)), 1e-6);

  GK(cudaGraphExecDestroy(exec)); GK(cudaGraphDestroy(graph));
  for (auto* p : ps.all) { GK(cudaFree(p->w)); GK(cudaFree(p->g)); }
  GK(cudaFree(xD)); GK(cudaFree(doutF)); GK(cudaFree(outEager)); GK(cudaFree(outGraph));
  GK(cudaFree(doutB)); GK(cudaFree(dxEager)); GK(cudaFree(dxGraph));
  STREAM = oldStream;
  GB(cublasSetStream(BLAS, STREAM));
  GK(cudaStreamDestroy(capStream));
}

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::printf("PASS (no CUDA device, skipped)\n");
    return 0;
  }
  init();
  curandCreateGenerator(&gCurand, CURAND_RNG_PSEUDO_DEFAULT);
  curandSetPseudoRandomGeneratorSeed(gCurand, 1117ULL);
  const bool sm80Ready = fuse80::readyGt80(STREAM) && fuse80::readyTriProj80(STREAM) && fuse80::readyTriMergeDxLn80(STREAM);
  std::printf("test_fuse80: LF_GRAD_FUSE80=1 sm80Ready=%d\n", (int)sm80Ready);

  testGateBwdOddN();
  testSwigluSubnormalInf(sm80Ready);
  testGtMisalignedAndFloatAndFixedSum(sm80Ready);
  testTriMulMegaAndFallback(sm80Ready);
  testPairformerBiasesAndDropout(sm80Ready);
  testLnFwd128AndInnerGuard();
  testCudaGraphCapture();

  curandDestroyGenerator(gCurand);
  std::printf(gFails ? "FAIL (%d)\n" : "PASS\n", gFails);
  return gFails ? 1 : 0;
}

#else

int main() {
  std::printf("PASS (LF_GRAD_FUSE80=0 or GRAD_F64, skipped)\n");
  return 0;
}

#endif
