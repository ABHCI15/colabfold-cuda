// test_tc5_d32_gate.cu - B200 (sm_100a, tcgen05) verification & crossover benchmark for D=32 direct pair attention:
//   nvcc -std=c++17 -gencode arch=compute_100a,code=sm_100a -O2 --default-stream per-thread \
//        af3/test_tc5_d32_gate.cu af3/src/tc5attn2_tu.cu -Iaf3 -o test-tc5-d32-gate -lcublas -lcublasLt -ldl
//   ./test-tc5-d32-gate
// Verifies:
//   1. Forced BF16 kernel split parity for strided trOut=1 (720+8 at n=728, H=8).
//   2. Gate + A16 fallback, FP16/BF16 orientation and sampled error at 8, 31, 32, 33 and 65 rows.
//   3. Interleaved median timings for flashGrid2R(A16) vs flashTc32F16R3K across n in [192, 512], H in {4, 8, 10, 12}.
#include "bench_timing.h"
#include "src/common.cuh"
#include "src/flash.cuh"
#include "src/tc5attn2host.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

template <class OT>
static float toF32(OT v) {
  if constexpr (std::is_same_v<OT, half>) return __half2float(v);
  else return __bfloat162float(v);
}

template <class OT>
static void launchTc32Force(const half* qkvg, const half* bias, int stride, OT* out,
                            int n, int heads, size_t rows, float scale, const float* qBias,
                            size_t ors, size_t ops, int sms) {
  const int W = heads * 32;
  const CUtensorMap mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                                    { (uint64_t)n, (uint64_t)n, (uint64_t)heads },
                                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap mkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                                     { (uint64_t)(4 * W), (uint64_t)n, (uint64_t)rows },
                                     { (uint64_t)(4 * W) * 2, (uint64_t)n * (4 * W) * 2 },
                                     { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  if constexpr (std::is_same_v<OT, half>)
    tc5attn2::launchD32F16Half(mb, mkv, qkvg, out, n, heads, (int)rows, scale, qBias, ors, ops, sms, STREAM);
  else
    tc5attn2::launchD32F16Bf16(mb, mkv, qkvg, out, n, heads, (int)rows, scale, qBias, ors, ops, sms, STREAM);
}

template <class OT>
static double sampleRelRms(const std::vector<half>& hq, const std::vector<half>& hb, const std::vector<float>& hqb,
                           const std::vector<OT>& out, int n, int heads, size_t rows, int stride, float scale,
                           size_t ors, size_t ops, const char* label, bool checkTail = false) {
  const auto bad = std::find_if(out.begin(), out.end(), [](OT value) { return !std::isfinite(toF32(value)); });
  if (bad != out.end()) {
    std::fprintf(stderr, "FAIL: %s n=%d rows=%zu nonfinite output at word %zu\n",
                 label, n, rows, static_cast<size_t>(bad - out.begin()));
    return std::numeric_limits<double>::infinity();
  }
  constexpr double LOG2E_D = 1.4426950408889634;
  const int D = 32, W = heads * D;
  double num = 0, den = 0;
  for (int t = 0; t < (checkTail ? 257 : 256); ++t) {
    const size_t r = t == 256 ? rows - 1 : (size_t)(t * 2654435761u) % rows;
    const int i = t == 256 ? n - 1 : (t * 40503) % n, h = t == 256 ? heads - 1 : t % heads;
    std::vector<double> sc(n);
    double mx = -1e30;
    for (int j = 0; j < n; ++j) {
      double acc = 0;
      for (int d = 0; d < D; ++d) {
        const double qv = (double)__half2float(hq[(r * n + i) * 4 * W + h * D + d]) + (hqb.empty() ? 0.0 : (double)hqb[h * D + d]);
        const double kv = (double)__half2float(hq[(r * n + j) * 4 * W + W + h * D + d]);
        acc += qv * kv;
      }
      sc[j] = acc * (double)scale + (double)__half2float(hb[((size_t)h * n + i) * stride + j]) / LOG2E_D;
      mx = std::max(mx, sc[j]);
    }
    double sum = 0;
    for (int j = 0; j < n; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
    for (int d = 0; d < D; ++d) {
      double o = 0;
      for (int j = 0; j < n; ++j) o += sc[j] * (double)__half2float(hq[(r * n + j) * 4 * W + 2 * W + h * D + d]);
      o /= sum * (1.0 + std::exp(-(double)__half2float(hq[(r * n + i) * 4 * W + 3 * W + h * D + d])));
      const double y = (double)toF32(out[r * ors + (size_t)i * ops + (size_t)(h * D + d)]);
      num += (y - o) * (y - o);
      den += o * o;
    }
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

// View the beginning of the 728-token fixture as a compact QKVG input at
// each smaller n. Keep the original padded bias stride. Both workspaces
// are raw cudaMalloc storage for at least capN * capN * heads * 32 words.
template <class OT>
static bool checkGateRows(const half* qkvg, const half* bias, const float* qb, void* raw0, void* raw1,
                          const std::vector<half>& hq, const std::vector<half>& hb, const std::vector<float>& hqb,
                          int capN, int heads, int stride, float scale) {
  static_assert(sizeof(OT) == 2);
  OT *o0 = static_cast<OT*>(raw0), *o1 = static_cast<OT*>(raw1);
  const char* type = std::is_same_v<OT, half> ? "half" : "bf16";
  const size_t W = (size_t)heads * 32;
  const int cut = LF_TC5_D32_MIN_N;
  std::vector<int> lengths{192, 193};
  if (cut > 1) lengths.push_back(cut - 1);
  lengths.push_back(cut);
  std::sort(lengths.begin(), lengths.end());
  lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());
  for (int n : lengths) {
    if (n <= 0 || n > capN) continue;
    for (int rows : {8, 31, 32, 33, 65}) {
      if (rows > n) continue;
      const size_t words = (size_t)rows * n * W, bytes = words * sizeof(OT);
      const bool expect = n >= cut && rows >= 32;
      CK(cudaMemsetAsync(o0, 0xff, bytes, STREAM));
      CK(cudaMemsetAsync(o1, 0x5a, bytes, STREAM));
      for (int tr : {0, 1}) {
        const size_t rs = tr ? W : n * W, ps = tr ? rows * W : W;
        OT* out = tr ? o1 : o0;
        const bool took = tc5attn2::flashTc32DirectRun(qkvg, bias, stride, out, n, heads, rows, scale, qb, rs, ps);
        if (took != expect) {
          std::fprintf(stderr, "FAIL: %s n=%d rows=%d tr=%d gate=%d expected=%d\n", type, n, rows, tr, took, expect);
          return false;
        }
        // A declined chunk must be handled separately. Use the benchmark's
        // A16 comparator without pulling the entire AF3 dispatcher into this TU.
        if (!took)
          flashGrid2RRun<32, 2, 48, 2, 2, false, false, OT, true, true>(
              qkvg, bias, stride, out, n, heads, rows, scale, qb, n * 4 * W, 4 * W, rs, ps);
      }
      CK(cudaStreamSynchronize(STREAM));
      std::vector<OT> normal(words), transposed(words);
      CK(cudaMemcpy(normal.data(), o0, bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(transposed.data(), o1, bytes, cudaMemcpyDeviceToHost));
      for (int r = 0; r < rows; ++r)
        for (int i = 0; i < n; ++i)
          if (std::memcmp(&normal[((size_t)r * n + i) * W], &transposed[((size_t)i * rows + r) * W], W * sizeof(OT))) {
            std::fprintf(stderr, "FAIL: %s n=%d rows=%d transpose mismatch at (%d,%d)\n", type, n, rows, r, i);
            return false;
          }
      const double rms = sampleRelRms(hq, hb, hqb, normal, n, heads, rows, stride, scale, n * W, W, type, true);
      if (!(rms < (expect ? 3e-3 : 4e-3))) {
        std::fprintf(stderr, "FAIL: %s n=%d rows=%d gate=%d relRMS=%.3e\n", type, n, rows, expect, rms);
        return false;
      }
    }
  }
  std::printf("PASS %s D32 gate, orientation and numerical checks\n", type);
  return true;
}

int main() {
  if (!tc5attn2::ready()) {
    std::fprintf(stderr, "No sm_100a tcgen05 on this device.\n");
    return 1;
  }
  CK(cudaStreamCreate(&STREAM));
  const int sms = tc5attn2::devSms();
  std::printf("sm_100a tcgen05 ready (SMs=%d, LF_TC5_D32_MIN_N=%d)\n",
              sms, (int)LF_TC5_D32_MIN_N);

  // 1. Gate boundary & strided trOut=1 720+8 split + odd-row tail verification
  {
    const int n = 728, heads = 8, D = 32, W = heads * D, stride = (n + 7) / 8 * 8;
    const size_t rows = n, nq = rows * n * 4 * W, nb = (size_t)heads * n * stride;
    const float scale = 1.f / std::sqrt(32.f);
    std::vector<half> hq(nq), hb(nb);
    std::vector<float> hqb(W);
    uint64_t s = 17;
    auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (float)(s >> 40) / 16777216.f - 0.5f; };
    for (auto& v : hq) v = __float2half(2.f * rnd());
    for (auto& v : hqb) v = 0.25f * rnd();
    for (int h = 0; h < heads; ++h)
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < stride; ++j) hb[((size_t)h * n + i) * stride + j] = __float2half(j < n ? 2.5f * rnd() : 0.f);

    half *qkvg, *bias; float *qb;
    __nv_bfloat16 *oWhole, *oSplit, *oTr0;
    CK(cudaMalloc(&qkvg, nq * 2)); CK(cudaMalloc(&bias, nb * 2)); CK(cudaMalloc(&qb, W * 4));
    CK(cudaMalloc(&oWhole, rows * n * W * 2)); CK(cudaMalloc(&oSplit, rows * n * W * 2)); CK(cudaMalloc(&oTr0, rows * n * W * 2));
    CK(cudaMemcpy(qkvg, hq.data(), nq * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(bias, hb.data(), nb * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(qb, hqb.data(), W * 4, cudaMemcpyHostToDevice));

    if (!checkGateRows<half>(qkvg, bias, qb, oWhole, oSplit, hq, hb, hqb, n, heads, stride, scale) ||
        !checkGateRows<__nv_bfloat16>(qkvg, bias, qb, oWhole, oSplit, hq, hb, hqb, n, heads, stride, scale))
      return 1;

    const size_t ors = W, ops = (size_t)n * W;
    CK(cudaMemsetAsync(oWhole, 0x5A, rows * n * W * 2, STREAM));
    CK(cudaMemsetAsync(oSplit, 0xA5, rows * n * W * 2, STREAM));
    launchTc32Force(qkvg, bias, stride, oWhole, n, heads, n, scale, qb, ors, ops, sms);
    launchTc32Force(qkvg, bias, stride, oSplit, n, heads, 720, scale, qb, ors, ops, sms);
    launchTc32Force(qkvg + (size_t)720 * n * 4 * W, bias, stride, oSplit + (size_t)720 * W, n, heads, 8, scale, qb, ors, ops, sms);
    launchTc32Force(qkvg, bias, stride, oTr0, n, heads, n, scale, qb, (size_t)n * W, (size_t)W, sms);
    CK(cudaStreamSynchronize(STREAM));

    std::vector<__nv_bfloat16> hw(rows * n * W), hs(rows * n * W), ht0(rows * n * W);
    CK(cudaMemcpy(hw.data(), oWhole, hw.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs.data(), oSplit, hs.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ht0.data(), oTr0, ht0.size() * 2, cudaMemcpyDeviceToHost));
    if (std::memcmp(hw.data(), hs.data(), hw.size() * 2) != 0) {
      std::fprintf(stderr, "FAIL: n=728 (720+8) strided trOut split mismatch\n");
      return 1;
    }
    for (int r = 0; r < n; ++r)
      for (int i = 0; i < n; ++i)
        if (std::memcmp(&ht0[((size_t)r * n + i) * W], &hw[((size_t)i * n + r) * W], W * 2) != 0) {
          std::fprintf(stderr, "FAIL: trOut=0 vs trOut=1 transpose parity mismatch at (%d, %d)\n", r, i);
          return 1;
        }
    const double rms = sampleRelRms(hq, hb, hqb, hw, n, heads, rows, stride, scale, ors, ops, "forced bf16");
    if (!(rms < 3e-3)) {
      std::fprintf(stderr, "FAIL: forced bf16 n=728 relRMS=%.3e\n", rms);
      return 1;
    }
    std::printf("PASS forced bf16 n=728 (720+8) trOut=1 split & trOut=0/1 bit-parity (relRMS=%.3e)\n", rms);
    CK(cudaFree(qkvg)); CK(cudaFree(bias)); CK(cudaFree(qb));
    CK(cudaFree(oWhole)); CK(cudaFree(oSplit)); CK(cudaFree(oTr0));
  }

  // 2. Crossover timing sweep
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::printf("\n%-4s | %-5s | %-5s | %10s | %10s | %8s | %10s | %10s\n",
              "H", "n", "trOut", "fg2r (ms)", "tc32 (ms)", "Speedup", "fg2r RMS", "tc32 RMS");
  std::printf("-----+-------+-------+------------+------------+----------+------------+-----------\n");
  for (int heads : {8, 10, 12, 4}) {
    for (int n : {192, 193, 200, 256, 320, 384, 392, 400, 448, 456, 504, 512}) {
      const int D = 32, W = heads * D, stride = (n + 7) / 8 * 8;
      const size_t rows = n, nq = rows * n * 4 * W, nb = (size_t)heads * n * stride;
      const float scale = 1.f / std::sqrt(32.f);
      std::vector<half> hq(nq), hb(nb);
      uint64_t s = 101 + (uint64_t)(heads * 1000 + n);
      auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (float)(s >> 40) / 16777216.f - 0.5f; };
      for (auto& v : hq) v = __float2half(2.f * rnd());
      for (int h = 0; h < heads; ++h)
        for (int i = 0; i < n; ++i)
          for (int j = 0; j < stride; ++j) hb[((size_t)h * n + i) * stride + j] = __float2half(j < n ? 2.5f * rnd() : 0.f);
      half *qkvg, *bias; __nv_bfloat16 *oFg, *oTc;
      CK(cudaMalloc(&qkvg, nq * 2)); CK(cudaMalloc(&bias, nb * 2));
      CK(cudaMalloc(&oFg, rows * n * W * 2)); CK(cudaMalloc(&oTc, rows * n * W * 2));
      CK(cudaMemcpy(qkvg, hq.data(), nq * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(bias, hb.data(), nb * 2, cudaMemcpyHostToDevice));
      for (int trOut : {0, 1}) {
        if (heads != 8 && trOut == 1 && n != 400) continue;
        const size_t rs = (size_t)n * 4 * W, ps = 4 * W;
        const size_t ors = trOut ? (size_t)W : (size_t)n * W, ops = trOut ? rows * (size_t)W : (size_t)W;
        auto runFg = [&] { flashGrid2RRun<32, 2, 48, 2, 2, false, false, __nv_bfloat16, true, true>(qkvg, bias, stride, oFg, n, heads, rows, scale, nullptr, rs, ps, ors, ops); };
        auto runTc = [&] { launchTc32Force(qkvg, bias, stride, oTc, n, heads, rows, scale, nullptr, ors, ops, sms); };
        // Poison both preflight outputs for each layout so an omitted store stays nonfinite.
        CK(cudaMemsetAsync(oFg, 0xff, rows * n * W * sizeof(*oFg), STREAM));
        CK(cudaMemsetAsync(oTc, 0xff, rows * n * W * sizeof(*oTc), STREAM));
        runFg(); runTc(); CK(cudaStreamSynchronize(STREAM));
        std::vector<__nv_bfloat16> hFg(rows * n * W), hTc(rows * n * W);
        CK(cudaMemcpy(hFg.data(), oFg, hFg.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hTc.data(), oTc, hTc.size() * 2, cudaMemcpyDeviceToHost));
        const double rmsFg = sampleRelRms(hq, hb, {}, hFg, n, heads, rows, stride, scale, ors, ops, "fg2r");
        const double rmsTc = sampleRelRms(hq, hb, {}, hTc, n, heads, rows, stride, scale, ors, ops, "tc32");
        if (!(rmsFg < 4e-3) || !(rmsTc < 3e-3)) return 1;
        const int reps = 16;
        std::vector<float> tFg, tTc;
        for (int k = 0; k < reps; ++k) {
          for (int arm = 0; arm < 2; ++arm) {
            const bool doTc = ((k + arm) & 1) == 1;
            CK(cudaEventRecord(e0, STREAM)); if (doTc) runTc(); else runFg(); CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1)); (doTc ? tTc : tFg).push_back(ms);
          }
        }
        const double fgMs = bench::medianTime(tFg);
        const double tcMs = bench::medianTime(tTc);
        std::printf("%-4d | %5d | %5d | %10.4f | %10.4f | %7.3fx | %10.3e | %10.3e\n",
                    heads, n, trOut, fgMs, tcMs, fgMs / tcMs, rmsFg, rmsTc);
      }
      CK(cudaFree(qkvg)); CK(cudaFree(bias)); CK(cudaFree(oFg)); CK(cudaFree(oTc));
    }
  }
  return 0;
}
