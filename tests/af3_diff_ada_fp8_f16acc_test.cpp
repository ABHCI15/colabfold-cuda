// Host unit test for Consumer Ada (sm_89, fmla32=1) row-scaled K_acc=64 FP8->FP16 (56.0f, 14.0f) policy & math.
// Build & run (default LF_DIFF_ADA_F16ACC=0):
//   g++ -std=c++17 -O2 -DLF_DIFF_ADA_FP8=0 tests/af3_diff_ada_fp8_f16acc_test.cpp -o /tmp/t0 && /tmp/t0
// Build & run (opt-in LF_DIFF_ADA_F16ACC=1):
//   g++ -std=c++17 -O2 -DLF_DIFF_ADA_FP8=0 -DLF_DIFF_ADA_F16ACC=1 -DEXPECT_F16ACC=1 tests/af3_diff_ada_fp8_f16acc_test.cpp -o /tmp/t1 && /tmp/t1
#include "../af3/src/diff_ada_fp8.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef EXPECT_F16ACC
#define EXPECT_F16ACC 0
#endif

static_assert(LF_DIFF_ADA_F16ACC == EXPECT_F16ACC, "LF_DIFF_ADA_F16ACC compile-time default/override mismatch");
static_assert(diff_ada_fp8::kF16AccKAcc == 64);
static_assert(diff_ada_fp8::kF16AccActMax == 56.0f);
static_assert(diff_ada_fp8::kF16AccWeightMax == 14.0f);
static_assert(diff_ada_fp8::kFp16MaxFinite == 65504.0f);
static_assert(diff_ada_fp8::kF16AccKAcc * diff_ada_fp8::kF16AccActMax * diff_ada_fp8::kF16AccWeightMax == 50176.0f);
static_assert(diff_ada_fp8::kF16AccKAcc * diff_ada_fp8::kF16AccActMax * diff_ada_fp8::kF16AccWeightMax <= diff_ada_fp8::kFp16MaxFinite);

namespace {

int gFail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFail;
  }
}

// Exact IEEE/OCP FP8 E4M3FN decode (non-negative 7-bit magnitude code 0..126; 127 = NaN).
float decodeE4M3Mag(int code) {
  const int exp = (code >> 3) & 0xF;
  const int mant = code & 0x7;
  if (exp == 0) return std::ldexp((float)mant, -9);
  if (exp == 15 && mant == 7) return NAN;
  return std::ldexp(1.0f + (float)mant / 8.0f, exp - 7);
}

// Exact IEEE/OCP FP8 E4M3FN round-to-nearest-even (RNE) with __NV_SATFINITE (448.0f).
int encodeE4M3MagRNE(float x) {
  if (!(x >= 0.0f)) return 127;
  if (x >= 448.0f) return 126;
  int best = 0;
  float bestDiff = 1e30f;
  for (int c = 0; c <= 126; ++c) {
    const float v = decodeE4M3Mag(c);
    const float d = std::fabs(x - v);
    if (d < bestDiff || (d == bestDiff && (c & 1) == 0)) {
      bestDiff = d;
      best = c;
    }
  }
  return best;
}

void testE4M3AndOverflowBounds() {
  // Verify 56.0f (0x66=102), 14.0f (0x56=86), 448.0f (0x7E=126) are exact E4M3FN values.
  const int c56 = encodeE4M3MagRNE(56.0f);
  const int c14 = encodeE4M3MagRNE(14.0f);
  const int c448 = encodeE4M3MagRNE(448.0f);
  check(c56 == 0x66 && decodeE4M3Mag(c56) == 56.0f, "56.0f must be exact E4M3FN code 0x66");
  check(c14 == 0x56 && decodeE4M3Mag(c14) == 14.0f, "14.0f must be exact E4M3FN code 0x56");
  check(c448 == 0x7E && decodeE4M3Mag(c448) == 448.0f, "448.0f must be exact E4M3FN code 0x7E");
  // Exact power-of-2 divisors of 448 -> identical mantissa bits (6/8) -> zero mantissa re-phasing.
  check((c56 & 7) == (c448 & 7) && (c14 & 7) == (c448 & 7), "56 and 14 share E4M3FN mantissa 6/8 with 448");

  // Regression guard: naive 31.0f rounds RNE tie-to-even -> 32.0f -> 64 * 32^2 = 65536 > 65504 (Inf!).
  const int c31 = encodeE4M3MagRNE(31.0f);
  check(c31 == 0x60 && decodeE4M3Mag(c31) == 32.0f, "31.0f RNE trap must round to 32.0f (0x60)");
  check(64.0f * decodeE4M3Mag(c31) * decodeE4M3Mag(c31) > diff_ada_fp8::kFp16MaxFinite,
        "31.0f naive cap overflows FP16 on 64 aligned terms");

  // Aligned-sign worst-case 64-term accumulation under (56.0f, 14.0f) stays strictly finite in FP16,
  // even with +4 ULP fast-math division perturbation on (cap / amax).
  const float epsFastDiv = 1.0f + 1e-5f;
  const float qActMax = decodeE4M3Mag(encodeE4M3MagRNE(diff_ada_fp8::kF16AccActMax * epsFastDiv));
  const float qWtMax = decodeE4M3Mag(encodeE4M3MagRNE(diff_ada_fp8::kF16AccWeightMax * epsFastDiv));
  check(qActMax == 56.0f, "56.0f * (1 + 1e-5) must still quantize to <= 56.0f");
  check(qWtMax == 14.0f, "14.0f * (1 + 1e-5) must still quantize to <= 14.0f");
  float hSum = 0.0f;
  for (int k = 0; k < diff_ada_fp8::kF16AccKAcc; ++k) hSum += qActMax * qWtMax;
  check(std::isfinite(hSum) && hSum == 50176.0f && hSum <= diff_ada_fp8::kFp16MaxFinite,
        "64-term aligned-sign sum must be 50176.0f <= 65504.0f (0 Inf)");
}

void testHostSelectionTruthTable() {
  using diff_ada_fp8::f16AccEligible;

  // Positive controls: Consumer Ada (sm_89, GeForce, CUDA >= 12.8, flag=1, env unset/empty/1).
  check(f16AccEligible(1, 1208, 89, "NVIDIA GeForce RTX 4090", nullptr), "RTX 4090 CUDA 12.8 unset env -> true");
  check(f16AccEligible(1, 1300, 89, "NVIDIA GeForce RTX 4090", ""), "RTX 4090 CUDA 13.0 empty env -> true");
  check(f16AccEligible(1, 1300, 89, "NVIDIA GeForce RTX 4090", "1"), "RTX 4090 CUDA 13.0 env=1 -> true");
  check(f16AccEligible(1, 1208, 89, "NVIDIA GeForce RTX 4090 D", nullptr), "RTX 4090 D -> true");
  check(f16AccEligible(1, 1208, 89, "NVIDIA GeForce RTX 4080 SUPER", nullptr), "RTX 4080 SUPER -> true");
  check(f16AccEligible(1, 1208, 89, "NVIDIA GeForce RTX 4070 Ti", nullptr), "RTX 4070 Ti -> true");

  // Negative controls: Pro / Datacenter Ada (fmla32=0, cc=89) MUST NEVER activate.
  const char* proDcAda[] = {
      "NVIDIA L40S",
      "NVIDIA L40",
      "NVIDIA L4",
      "NVIDIA RTX 4000 Ada Generation",
      "NVIDIA RTX 4500 Ada Generation",
      "NVIDIA RTX 5000 Ada Generation",
      "NVIDIA RTX 6000 Ada Generation",
  };
  for (const char* name : proDcAda) {
    check(!f16AccEligible(1, 1300, 89, name, nullptr), name);
  }

  // Negative controls: Non-Ada GeForce cards MUST NEVER activate.
  check(!f16AccEligible(1, 1300, 86, "NVIDIA GeForce RTX 3090", nullptr), "RTX 3090 (sm_86) -> false");
  check(!f16AccEligible(1, 1300, 120, "NVIDIA GeForce RTX 5090", nullptr), "RTX 5090 (sm_120) -> false");
  check(!f16AccEligible(1, 1300, 75, "NVIDIA GeForce RTX 2080 Ti", nullptr), "RTX 2080 Ti (sm_75) -> false");

  // Negative controls: null/empty name.
  check(!f16AccEligible(1, 1300, 89, nullptr, nullptr), "null device name -> false");
  check(!f16AccEligible(1, 1300, 89, "", nullptr), "empty device name -> false");

  // Negative controls: CUDA < 12.8 fallback.
  check(!f16AccEligible(1, 1204, 89, "NVIDIA GeForce RTX 4090", nullptr), "CUDA 12.4 -> false");
  check(!f16AccEligible(1, 1206, 89, "NVIDIA GeForce RTX 4090", nullptr), "CUDA 12.6 -> false");
  check(!f16AccEligible(1, 1207, 89, "NVIDIA GeForce RTX 4090", nullptr), "CUDA 12.7 -> false");

  // Negative controls: compile-time default=0 isolation.
  check(!f16AccEligible(0, 1300, 89, "NVIDIA GeForce RTX 4090", nullptr), "compileFlag=0 -> false");
  check(!f16AccEligible(0, 1300, 89, "NVIDIA GeForce RTX 4090", "1"), "compileFlag=0 even with env=1 -> false");

  // Negative controls: runtime AF3_DIFF_ADA_F16ACC off-switch even in =1 build.
  const char* offVals[] = {"0", "false", "FALSE", "off", "OFF", "no", "NO"};
  for (const char* v : offVals) {
    check(!f16AccEligible(1, 1300, 89, "NVIDIA GeForce RTX 4090", v), v);
  }
}

}  // namespace

int main() {
  testE4M3AndOverflowBounds();
  testHostSelectionTruthTable();
  if (gFail != 0) {
    std::fprintf(stderr, "af3_diff_ada_fp8_f16acc_test: %d failure(s)\n", gFail);
    return 1;
  }
  std::printf("af3_diff_ada_fp8_f16acc_test (LF_DIFF_ADA_F16ACC=%d): PASS\n", LF_DIFF_ADA_F16ACC);
  return 0;
}
