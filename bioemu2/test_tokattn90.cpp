// Standalone host unit tests for BioEmu-2 exact dense Hopper (sm_90a) token attention policy,
// swizzle bijections, SMEM/register budgets, LONG_TBIAS sizing, and exact-dense edge-case math.
//
// Build & run on macOS or Linux (no GPU required):
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror bioemu2/test_tokattn90.cpp -o /tmp/test_tokattn90 && /tmp/test_tokattn90
#undef NDEBUG
#include "src/tokattn90_policy.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr float kLog2e = 1.44269504088896340736f;

float clampHalfHost(float a) {
  return a < -65504.f ? -65504.f : (a > 65504.f ? 65504.f : a);
}

// IEEE-754 binary16 round-to-nearest-even conversion (host reference for FP16 storage).
uint16_t floatToHalfBits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  const uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (mant == 0u) return (uint16_t)(sign | 0x7C00u);  // +-Inf
    return (uint16_t)(sign | 0x7E00u | (mant >> 13));   // NaN
  }
  const int e = (int)exp - 127 + 15;
  if (e >= 31) return (uint16_t)(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t halfBit = 1u << (shift - 1);
    uint32_t q = m >> shift;
    if (rem > halfBit || (rem == halfBit && (q & 1u))) ++q;
    return (uint16_t)(sign | q);
  }
  const uint32_t rem = mant & 0x1FFFu;
  uint32_t h = sign | ((uint32_t)e << 10) | (mant >> 13);
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
  return (uint16_t)h;
}

float halfBitsToFloat(uint16_t h) {
  const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      u = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x400u) == 0u) { m <<= 1; --e; }
      m &= 0x3FFu;
      u = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float quantHalf(float f) { return halfBitsToFloat(floatToHalfBits(f)); }

float fastSigmHost(float x) {
  return 0.5f * std::tanh(0.5f * x) + 0.5f;
}

// Host simulation of the exact tokAttn90 tiled online-softmax algorithm (verifying partial tiles,
// empty-tile skip, post-QK masking, masked-V zeroing, all-masked output, and live NaN propagation).
void runDense90Sim(const std::vector<float>& qkvg, const std::vector<float>* qBias,
                   const std::vector<float>* biasF32, const std::vector<int>* keyMask,
                   std::vector<float>& out, int T, int H, int S) {
  constexpr int D = be2_tok90::HD;
  constexpr int BK = be2_tok90::BK;
  const int Wd = H * D;
  const int stride = be2_tok90::bias16Stride(T);
  const float qs = (1.f / std::sqrt(48.f)) * kLog2e;

  // Prepare FP16*LOG2E bias with zeroed padding [T, stride) just like tokenBiasToHalf16K.
  std::vector<float> bias16;
  if (biasF32) {
    bias16.assign((size_t)H * T * stride, 0.f);
    for (int h = 0; h < H; ++h) {
      for (int i = 0; i < T; ++i) {
        for (int j = 0; j < T; ++j) {
          const float v = (*biasF32)[((size_t)h * T + i) * T + j];
          bias16[((size_t)h * T + i) * stride + j] = quantHalf(clampHalfHost(v * kLog2e));
        }
        for (int p = T; p < stride; ++p) {
          bias16[((size_t)h * T + i) * stride + p] = 0.f;
        }
      }
    }
  }

  out.assign((size_t)S * T * Wd, 0.f);
  const int tiles = (T + BK - 1) / BK;

  for (int smp = 0; smp < S; ++smp) {
    for (int h = 0; h < H; ++h) {
      for (int i = 0; i < T; ++i) {
        float q[D];
        for (int d = 0; d < D; ++d) {
          const float qRaw = quantHalf(qkvg[((size_t)(smp * T + i) * 4 * Wd) + h * D + d]);
          const float qb = qBias ? (*qBias)[h * D + d] : 0.f;
          q[d] = quantHalf(clampHalfHost((qRaw + qb) * qs));
        }
        float o[D] = {};
        float l = 0.f;
        float mx = -INFINITY;
        bool firstTile = true;

        for (int t = 0; t < tiles; ++t) {
          const int k0 = t * BK;
          uint64_t liveMask = 0ull;
          for (int jj = 0; jj < BK; ++jj) {
            const int jg = k0 + jj;
            if (jg < T && (!keyMask || (*keyMask)[jg] != 0)) {
              liveMask |= (1ull << jj);
            }
          }
          if (liveMask == 0ull) continue;  // Empty-tile skip.

          // FP32 QK accumulation seeded from FP16 bias16.
          float sTile[BK];
          for (int jj = 0; jj < BK; ++jj) {
            const int jg = k0 + jj;
            float acc = (biasF32 && jg < T) ? bias16[((size_t)h * T + i) * stride + jg] : 0.f;
            if (jg < T) {
              for (int d = 0; d < D; ++d) {
                const float kv = quantHalf(qkvg[((size_t)(smp * T + jg) * 4 * Wd) + Wd + h * D + d]);
                acc += q[d] * kv;
              }
            }
            sTile[jj] = acc;
          }
          // Post-QK masking (obliterates NaN/Inf in masked K or masked bias).
          if (liveMask != ~0ull) {
            for (int jj = 0; jj < BK; ++jj) {
              if (!((liveMask >> jj) & 1ull)) sTile[jj] = -INFINITY;
            }
          }

          float tm = -INFINITY;
          for (int jj = 0; jj < BK; ++jj) tm = std::fmax(tm, sTile[jj]);
          if (firstTile) {
            mx = tm;
            firstTile = false;
          } else {
            const float nm = std::fmax(mx, tm);
            if (nm > mx) {
              const float c = (nm == -INFINITY || mx == -INFINITY) ? 0.f : std::exp2(mx - nm);
              mx = nm;
              for (int d = 0; d < D; ++d) o[d] *= c;
              l *= c;
            }
          }
          const float sub = (mx == -INFINITY) ? 0.f : mx;
          float pTile[BK];
          for (int jj = 0; jj < BK; ++jj) {
            const float diff = quantHalf(sTile[jj] - sub);
            pTile[jj] = (diff == -INFINITY) ? 0.f : quantHalf(std::exp2(diff));
            l += pTile[jj];
          }
          // Masked-V zeroing in SMEM + FP32 PV accumulation.
          for (int jj = 0; jj < BK; ++jj) {
            if (!((liveMask >> jj) & 1ull)) continue;  // zeroed in SMEM
            const int jg = k0 + jj;
            for (int d = 0; d < D; ++d) {
              const float vv = quantHalf(qkvg[((size_t)(smp * T + jg) * 4 * Wd) + 2 * Wd + h * D + d]);
              o[d] += pTile[jj] * vv;
            }
          }
        }

        const float inv = !(l <= 0.f) ? (1.f / l) : 0.f;
        for (int d = 0; d < D; ++d) {
          const float gv = quantHalf(qkvg[((size_t)(smp * T + i) * 4 * Wd) + 3 * Wd + h * D + d]);
          out[((size_t)(smp * T + i) * Wd) + h * D + d] =
              quantHalf(clampHalfHost((o[d] * inv) * fastSigmHost(gv)));
        }
      }
    }
  }
}

// Direct exact FP64 dense reference visiting every live key individually.
void runDirectRef64(const std::vector<float>& qkvg, const std::vector<float>* qBias,
                    const std::vector<float>* biasF32, const std::vector<int>* keyMask,
                    std::vector<double>& out, int T, int H, int S) {
  constexpr int D = be2_tok90::HD;
  const int Wd = H * D;
  const double invSqrtD = 1.0 / std::sqrt(48.0);
  out.assign((size_t)S * T * Wd, 0.0);

  for (int smp = 0; smp < S; ++smp) {
    for (int h = 0; h < H; ++h) {
      for (int i = 0; i < T; ++i) {
        std::vector<double> scores(T, -INFINITY);
        double mx = -INFINITY;
        for (int j = 0; j < T; ++j) {
          if (keyMask && (*keyMask)[j] == 0) continue;
          double dot = 0.0;
          for (int d = 0; d < D; ++d) {
            const double qv = (double)quantHalf(qkvg[((size_t)(smp * T + i) * 4 * Wd) + h * D + d]) +
                              (qBias ? (double)(*qBias)[h * D + d] : 0.0);
            const double kv = (double)quantHalf(qkvg[((size_t)(smp * T + j) * 4 * Wd) + Wd + h * D + d]);
            dot += qv * kv;
          }
          const double b = biasF32 ? (double)(*biasF32)[((size_t)h * T + i) * T + j] : 0.0;
          scores[j] = dot * invSqrtD + b;
          mx = std::fmax(mx, scores[j]);
        }
        double sum = 0.0;
        std::vector<double> p(T, 0.0);
        for (int j = 0; j < T; ++j) {
          if (keyMask && (*keyMask)[j] == 0) continue;
          p[j] = (mx == -INFINITY) ? 0.0 : std::exp(scores[j] - mx);
          sum += p[j];
        }
        const double inv = !(sum <= 0.0) ? (1.0 / sum) : 0.0;
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int j = 0; j < T; ++j) {
            if (keyMask && (*keyMask)[j] == 0) continue;
            const double vv = (double)quantHalf(qkvg[((size_t)(smp * T + j) * 4 * Wd) + 2 * Wd + h * D + d]);
            acc += p[j] * vv;
          }
          const double gv = (double)quantHalf(qkvg[((size_t)(smp * T + i) * 4 * Wd) + 3 * Wd + h * D + d]);
          const double sg = 1.0 / (1.0 + std::exp(-gv));
          out[((size_t)(smp * T + i) * Wd) + h * D + d] = (acc * inv) * sg;
        }
      }
    }
  }
}

void testStrideAndLongTbias() {
  assert(be2_tok90::bias16Stride(0) == 0);
  assert(be2_tok90::bias16Stride(-5) == 0);
  for (int T = 1; T <= 4096; ++T) {
    const int st = be2_tok90::bias16Stride(T);
    assert(st >= T && st <= T + 7);
    assert((st & 7) == 0);
    assert(((st * 2) & 15) == 0);  // 16B aligned row stride for TMA SW128
  }
  // Verify LF_BE2_LONG_TBIAS: [16, 16, T, stride] FP16 always fits inside [T*T, 256] FP32 for T >= 7.
  for (int T = 7; T <= 4096; ++T) {
    assert(be2_tok90::fitsLongTbias16(T, 16, 16, 256));
  }
  assert(be2_tok90::fitsLongTbias16(1025, 16, 16, 256));
  assert(be2_tok90::fitsLongTbias16(2048, 16, 16, 256));
}

void testFormSelection() {
  // Single-tile sequences ALWAYS use R=1.
  for (int T : {1, 7, 17, 31, 33, 63, 64}) {
    assert(be2_tok90::selectForm(T, 16, 1, 132) == 1);
    assert(be2_tok90::selectForm(T, 16, 5, 132) == 1);
    assert(be2_tok90::selectForm(T, 16, 16, 132) == 1);
  }
  // Low CTA count picks R=1; high CTA count picks R=2.
  assert(be2_tok90::selectForm(128, 16, 1, 132) == 1);   // R2 CTAs = 16 < 132
  assert(be2_tok90::selectForm(128, 16, 5, 132) == 1);   // R2 CTAs = 80 < 132
  assert(be2_tok90::selectForm(494, 16, 1, 132) == 1);   // R2 CTAs = 64 < 132
  assert(be2_tok90::selectForm(256, 16, 5, 132) == 2);   // R2 CTAs = 160 >= 132
  assert(be2_tok90::selectForm(494, 16, 5, 132) == 2);   // R2 CTAs = 320 >= 132
  assert(be2_tok90::selectForm(1025, 16, 1, 132) == 2);  // R2 CTAs = 144 >= 132
  assert(be2_tok90::selectForm(1025, 16, 5, 132) == 2);  // R2 CTAs = 720 >= 132
  assert(be2_tok90::selectForm(129, 16, 5, 132) == 2);  // two query groups yield 160 CTAs
  assert(be2_tok90::selectForm(1024, 16, 1, 132) == 1); // eight query groups yield 128 CTAs
}

void testSmemAndSwizzleBijections() {
  using R1 = be2_tok90::LayR1;
  using R2 = be2_tok90::LayR2;
  // Verify exact non-overlapping SMEM regions and 1024B alignment of every SW128 tile.
  for (int s = 0; s < R1::NST; ++s) {
    const int base = s * R1::STAGE;
    assert((base & 1023) == 0);
    assert(((base + be2_tok90::BIAS_B) & 1023) == 0);
    assert(((base + be2_tok90::BIAS_B + be2_tok90::KV_B128) & 1023) == 0);
    assert(base + R1::STAGE <= R1::QGS);
  }
  assert(R1::QGS + be2_tok90::KV_B == R1::BARS);
  assert(R1::BYTES * R1::MB <= be2_tok90::HOPPER_MAX_SMEM);

  for (int s = 0; s < R2::NST; ++s) {
    const int base = s * R2::STAGE;
    assert((base & 1023) == 0);
    assert(((base + be2_tok90::BIAS_B) & 1023) == 0);
    assert(((base + 2 * be2_tok90::BIAS_B) & 1023) == 0);
    assert(((base + 2 * be2_tok90::BIAS_B + be2_tok90::KV_B128) & 1023) == 0);
    assert(base + R2::STAGE <= R2::QGS);
  }
  assert(R2::QGS + 2 * be2_tok90::KV_B == R2::BARS);
  assert(R2::BYTES * R2::MB <= be2_tok90::HOPPER_MAX_SMEM);

  // Verify epilogue Ys[16, 48] XOR swizzle is an exact involution across all rows and cols.
  for (int r = 0; r < 16; ++r) {
    std::array<int, 48> seen{};
    for (int e = 0; e < 48; e += 2) {
      const int ex = be2_tok90::epilogueSwizzleCol(e, r);
      assert(ex >= 0 && ex + 1 < 48);
      assert(be2_tok90::epilogueSwizzleCol(ex, r) == e);
      seen[ex] += 1;
      seen[ex + 1] += 1;
    }
    for (int c = 0; c < 48; ++c) assert(seen[c] == 1);
    // Also check g and g+8 map with identical swizzle offset.
    if (r < 8) {
      for (int c = 0; c < 48; c += 8) {
        assert(be2_tok90::epilogueSwizzleCol(c, r) == be2_tok90::epilogueSwizzleCol(c, r + 8));
      }
    }
  }

  // Verify SW128 bias ldmatrix byte offsets visit every 16-byte chunk of the 64x64 f16 tile exactly once.
  std::array<int, 64 * 8> chunks{};
  for (int warp = 0; warp < 4; ++warp) {
    for (int lane = 0; lane < 32; ++lane) {
      const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
      const int bkb = lane >> 4;
      for (int nb = 0; nb < 8; nb += 2) {
        const uint32_t off = be2_tok90::biasSwizzleByteOffset(brow, nb, bkb);
        assert((off & 15u) == 0u);
        assert(off < (uint32_t)be2_tok90::BIAS_B);
        chunks[off >> 4] += 1;
      }
    }
  }
  for (int cnt : chunks) assert(cnt == 1);
}

void testExactDenseEdgeCases() {
  constexpr int D = be2_tok90::HD;
  constexpr int H = 2;
  constexpr int S = 2;
  const int Wd = H * D;

  auto fillDeterministic = [&](std::vector<float>& qkvg, std::vector<float>& qBias,
                               std::vector<float>& bias, int T, float logitScale) {
    qkvg.resize((size_t)S * T * 4 * Wd);
    qBias.resize(Wd);
    bias.resize((size_t)H * T * T);
    uint64_t rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)T;
    auto nextF = [&]() -> float {
      rng ^= rng >> 12;
      rng ^= rng << 25;
      rng ^= rng >> 27;
      const uint32_t u = (uint32_t)((rng * 0x2545F4914F6CDD1Dull) >> 40);
      return ((float)u / (float)(1u << 24)) * 2.f - 1.f;
    };
    for (float& v : qkvg) v = quantHalf(nextF() * logitScale);
    for (float& v : qBias) v = nextF() * 0.5f;
    for (float& v : bias) v = nextF() * 2.0f;
  };

  auto checkRelRms = [](const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    assert(got.size() == ref.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      assert(std::isfinite(got[i]));
      const double d = (double)got[i] - ref[i];
      num += d * d;
      den += ref[i] * ref[i];
    }
    const double r = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    assert(r < tol);
  };

  // 1. Partial last tiles, small T, T=64, T=65, T=129 with and without keyMask/bias/qBias.
  for (int T : {1, 7, 17, 63, 64, 65, 129}) {
    std::vector<float> qkvg, qBias, bias, got;
    std::vector<double> ref;
    fillDeterministic(qkvg, qBias, bias, T, 1.0f);

    // 1a. All live (nullptr keyMask) + bias + qBias
    runDense90Sim(qkvg, &qBias, &bias, nullptr, got, T, H, S);
    runDirectRef64(qkvg, &qBias, &bias, nullptr, ref, T, H, S);
    checkRelRms(got, ref, 2.5e-3);

    // 1b. nullptr bias + nullptr qBias
    runDense90Sim(qkvg, nullptr, nullptr, nullptr, got, T, H, S);
    runDirectRef64(qkvg, nullptr, nullptr, nullptr, ref, T, H, S);
    checkRelRms(got, ref, 2.5e-3);

    // 1c. Adversarial NaN/Inf in masked K, V, and bias + empty middle tile when T >= 129!
    std::vector<int> mask(T, 1);
    for (int j = 0; j < T; ++j) {
      if (T >= 129 && j >= 64 && j < 128) mask[j] = 0;  // Whole 64-key tile masked!
      else if ((j % 3) == 1) mask[j] = 0;
    }
    if (T > 1) mask[0] = 1;  // Ensure at least one live key.
    std::vector<float> qkvgAdv = qkvg;
    std::vector<float> biasAdv = bias;
    for (int j = 0; j < T; ++j) {
      if (mask[j] != 0) continue;
      const float poison = (j & 1) ? std::numeric_limits<float>::quiet_NaN()
                                   : std::numeric_limits<float>::infinity();
      for (int smp = 0; smp < S; ++smp) {
        for (int c = 0; c < Wd; ++c) {
          qkvgAdv[((size_t)(smp * T + j) * 4 * Wd) + Wd + c] = poison;      // K masked
          qkvgAdv[((size_t)(smp * T + j) * 4 * Wd) + 2 * Wd + c] = poison;  // V masked
        }
      }
      for (int h = 0; h < H; ++h) {
        for (int i = 0; i < T; ++i) {
          biasAdv[((size_t)h * T + i) * T + j] = poison;
        }
      }
    }
    runDense90Sim(qkvgAdv, &qBias, &biasAdv, &mask, got, T, H, S);
    runDirectRef64(qkvg, &qBias, &bias, &mask, ref, T, H, S);
    checkRelRms(got, ref, 2.5e-3);

    // 1d. All-masked keyMask -> exact 0.0 everywhere (even with NaN/Inf in masked K/V/bias!).
    std::vector<int> allZero(T, 0);
    runDense90Sim(qkvgAdv, &qBias, &biasAdv, &allZero, got, T, H, S);
    for (float v : got) assert(v == 0.f);
  }

  // 2. Live NaN propagation: a NaN in a LIVE key's K must NOT be swallowed.
  {
    const int T = 17;
    std::vector<float> qkvg, qBias, bias, got;
    fillDeterministic(qkvg, qBias, bias, T, 1.0f);
    std::vector<int> mask(T, 0);
    mask[5] = 1;
    qkvg[((size_t)(0 * T + 5) * 4 * Wd) + Wd + 0] = std::numeric_limits<float>::quiet_NaN();
    runDense90Sim(qkvg, &qBias, &bias, &mask, got, T, H, S);
    for (int i = 0; i < T; ++i) {
      for (int d = 0; d < D; ++d) {
        assert(std::isnan(got[((size_t)(0 * T + i) * Wd) + 0 * D + d]));
      }
    }
  }

  // 3. Large logits test (tests FP32 QK + FP32 max subtraction precision).
  {
    const int T = 65;
    std::vector<float> qkvg, qBias, bias, got;
    std::vector<double> ref;
    fillDeterministic(qkvg, qBias, bias, T, 4.0f);
    runDense90Sim(qkvg, &qBias, &bias, nullptr, got, T, H, S);
    runDirectRef64(qkvg, &qBias, &bias, nullptr, ref, T, H, S);
    checkRelRms(got, ref, 3.0e-3);
  }
}

}  // namespace

int main() {
  testStrideAndLongTbias();
  testFormSelection();
  testSmemAndSwizzleBijections();
  testExactDenseEdgeCases();
  std::printf("PASS: test_tokattn90 (stride, LONG_TBIAS, R1/R2 form selection, SMEM/swizzle bijections, exact-dense edge cases)\n");
  return 0;
}
