// Standalone C++17 host unit tests for OFold Hopper Flash90 policy & math contracts
// (af3/src/ofold_flash90.h).
// Build & run:
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror af3/test_ofold_flash90.cpp -o /tmp/test_ofold_flash90 && /tmp/test_ofold_flash90
#undef NDEBUG
#define LF_OFOLD_FLASH90 1
#define LF_OFOLD_FLASH90_HOST_TEST 1
#include "src/ofold_flash90.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace fp = ofo::flash90_policy;

static fp::AttnQuery makeValidTri32(int T, int B, bool hasMask = true, bool hasQBias = false) {
  const int Tpad = fp::expectedBiasStride(T);
  fp::AttnQuery q{};
  q.B = B;
  q.Lq = T;
  q.Lk = T;
  q.H = 4;
  q.D = 32;
  q.bP = 1;
  q.bB = 0;
  q.bQ = Tpad;
  q.bH = static_cast<long long>(T) * Tpad;
  q.hasBias = true;
  q.hasMask = hasMask;
  q.allTokLive = true;
  q.hasGate = true;
  q.hasQBias = hasQBias;
  q.qkvgAddr = 0x10000u;
  q.biasAddr = 0x20000u;
  q.outAddr = 0x30000u;
  q.qBiasAddr = hasQBias ? 0x40000u : 0u;
  return q;
}

static fp::AttnQuery makeValidTok48(int T, int B, bool hasQBias = true) {
  const int Tpad = fp::expectedBiasStride(T);
  fp::AttnQuery q{};
  q.B = B;
  q.Lq = T;
  q.Lk = T;
  q.H = 16;
  q.D = 48;
  q.bP = 1;
  q.bB = 0;
  q.bQ = Tpad;
  q.bH = static_cast<long long>(T) * Tpad;
  q.hasBias = true;
  q.hasMask = false;
  q.allTokLive = true;
  q.hasGate = true;
  q.hasQBias = hasQBias;
  q.qkvgAddr = 0x10000u;
  q.biasAddr = 0x20000u;
  q.outAddr = 0x30000u;
  q.qBiasAddr = hasQBias ? 0x40000u : 0u;
  return q;
}

static void testEnvParsing() {
  assert(fp::parseModeEnv(nullptr) == fp::MODE_BOTH);
  assert(fp::parseModeEnv("") == fp::MODE_BOTH);
  assert(fp::parseModeEnv("1") == fp::MODE_BOTH);
  assert(fp::parseModeEnv("on") == fp::MODE_BOTH);
  assert(fp::parseModeEnv("ON") == fp::MODE_BOTH);
  assert(fp::parseModeEnv("true") == fp::MODE_BOTH);
  assert(fp::parseModeEnv("yes") == fp::MODE_BOTH);
  assert(fp::parseModeEnv("both") == fp::MODE_BOTH);
  assert(fp::parseModeEnv("BOTH") == fp::MODE_BOTH);
  assert(fp::parseModeEnv("3") == fp::MODE_BOTH);

  assert(fp::parseModeEnv("0") == fp::MODE_OFF);
  assert(fp::parseModeEnv("off") == fp::MODE_OFF);
  assert(fp::parseModeEnv("OFF") == fp::MODE_OFF);
  assert(fp::parseModeEnv("false") == fp::MODE_OFF);
  assert(fp::parseModeEnv("FALSE") == fp::MODE_OFF);
  assert(fp::parseModeEnv("no") == fp::MODE_OFF);
  assert(fp::parseModeEnv("invalid") == fp::MODE_OFF);

  assert(fp::parseModeEnv("tri") == fp::MODE_TRI);
  assert(fp::parseModeEnv("TRI") == fp::MODE_TRI);
  assert(fp::parseModeEnv("tri32") == fp::MODE_TRI);

  assert(fp::parseModeEnv("tok") == fp::MODE_TOK);
  assert(fp::parseModeEnv("TOK") == fp::MODE_TOK);
  assert(fp::parseModeEnv("tok48") == fp::MODE_TOK);
  assert(fp::parseModeEnv("2") == fp::MODE_TOK);

  assert(!fp::parseTraceEnv(nullptr));
  assert(!fp::parseTraceEnv(""));
  assert(!fp::parseTraceEnv("0"));
  assert(!fp::parseTraceEnv("false"));
  assert(!fp::parseTraceEnv("off"));
  assert(!fp::parseTraceEnv("no"));
  assert(fp::parseTraceEnv("1"));
  assert(fp::parseTraceEnv("true"));
  assert(fp::parseTraceEnv("TRUE"));
  assert(fp::parseTraceEnv("on"));
  assert(fp::parseTraceEnv("yes"));
}

static void testAllTokLive() {
  assert(!fp::computeAllTokLive(nullptr, 10));
  int one = 1;
  assert(!fp::computeAllTokLive(&one, 0));
  assert(!fp::computeAllTokLive(&one, -5));
  assert(fp::computeAllTokLive(&one, 1));

  std::vector<int> m(261, 1);
  assert(fp::computeAllTokLive(m.data(), static_cast<int>(m.size())));

  // Non-1 nonzero values are live (matches h.tokMask[t] ? 1.f : 0.f in buildCtx).
  m[17] = 2;
  m[200] = -1;
  assert(fp::computeAllTokLive(m.data(), static_cast<int>(m.size())));

  // Masked leading, middle, or trailing token must disable Flash90 cleanly.
  m[0] = 0;
  assert(!fp::computeAllTokLive(m.data(), static_cast<int>(m.size())));
  m[0] = 1;
  m[130] = 0;
  assert(!fp::computeAllTokLive(m.data(), static_cast<int>(m.size())));
  m[130] = 1;
  m[260] = 0;
  assert(!fp::computeAllTokLive(m.data(), static_cast<int>(m.size())));
}

static void testTri32Policy() {
  // Valid real OFold lengths (64 min, 6mrr=68, 6mrr-gol=74, 1brs=199, 5caj=261, 600, 1000, 2000).
  const int validTs[] = {64, 68, 74, 128, 129, 199, 256, 257, 261, 384, 512, 513, 600, 1000, 2000};
  for (int T : validTs) {
    assert(fp::canDispatchTri32(makeValidTri32(T, T, true, false)));
    assert(fp::canDispatchTri32(makeValidTri32(T, 64, true, false)));
    assert(fp::canDispatchTri32(makeValidTri32(T, T, false, true)));
  }

  // Shape-only check accepts null qkvg/out pointers; full check rejects null or misaligned pointers.
  {
    auto q = makeValidTri32(261, 261);
    q.qkvgAddr = 0;
    q.outAddr = 0;
    assert(fp::canDispatchTri32Shape(q));
    assert(!fp::canDispatchTri32(q));
  }

  // Boundary rejections: T < 64, T > 65535, nb < 64, B > (1<<20).
  assert(!fp::canDispatchTri32(makeValidTri32(24, 64)));
  assert(!fp::canDispatchTri32(makeValidTri32(63, 64)));
  assert(!fp::canDispatchTri32(makeValidTri32(65536, 64)));
  assert(!fp::canDispatchTri32(makeValidTri32(261, 1)));
  assert(!fp::canDispatchTri32(makeValidTri32(261, 5)));
  assert(!fp::canDispatchTri32(makeValidTri32(261, 63)));
  assert(!fp::canDispatchTri32(makeValidTri32(261, (1 << 20) + 1)));

  // Masking safety: !allTokLive ALWAYS falls back to ofoldFlash80.
  {
    auto q = makeValidTri32(261, 261, true);
    q.allTokLive = false;
    assert(!fp::canDispatchTri32Shape(q));
    assert(!fp::canDispatchTri32(q));
    q.hasMask = false;
    assert(!fp::canDispatchTri32(q));
  }

  // Head dim, cross-attention, heads, gate, bias layout, alignment rejections.
  {
    auto q = makeValidTri32(261, 261);
    q.D = 48; assert(!fp::canDispatchTri32(q));
    q.D = 64; assert(!fp::canDispatchTri32(q));
    q.D = 32; q.Lq = 32; q.Lk = 128; assert(!fp::canDispatchTri32(q));  // localAtomAttention
  }
  {
    auto q = makeValidTri32(261, 261);
    q.H = 0; assert(!fp::canDispatchTri32(q));
    q.H = 33; assert(!fp::canDispatchTri32(q));
    q.H = 4; q.hasGate = false; assert(!fp::canDispatchTri32(q));
  }
  {
    auto q = makeValidTri32(261, 261);
    q.hasBias = false; assert(!fp::canDispatchTri32(q));
    q.hasBias = true; q.biasAddr = 0; assert(!fp::canDispatchTri32(q));
    q.biasAddr = 0x20008u; assert(!fp::canDispatchTri32(q));  // 8B not 16B
    q.biasAddr = 0x20000u; q.bP = 2; assert(!fp::canDispatchTri32(q));
    q.bP = 1; q.bB = 1; assert(!fp::canDispatchTri32(q));
    q.bB = 0; q.bQ = 260; q.bH = 261LL * 260LL; assert(!fp::canDispatchTri32(q));  // bQ < Lk
    q.bQ = 262; q.bH = 261LL * 262LL; assert(!fp::canDispatchTri32(q));            // bQ % 8 != 0
    q.bQ = 264; q.bH = 261LL * 272LL; assert(!fp::canDispatchTri32(q));            // bH != Lq * bQ
    q.bQ = 272; q.bH = 261LL * 272LL; assert(fp::canDispatchTri32(q));             // extra 8-aligned pad ok
  }
  {
    auto q = makeValidTri32(261, 261, true, true);
    assert(fp::canDispatchTri32(q));
    q.qBiasAddr = 0x40008u; assert(fp::canDispatchTri32(q));   // 8B aligned float2 OK
    q.qBiasAddr = 0x40004u; assert(!fp::canDispatchTri32(q));  // 4B misaligned rejected
    q.qBiasAddr = 0u; assert(!fp::canDispatchTri32(q));
  }
  {
    auto q = makeValidTri32(261, 261);
    q.qkvgAddr = 0x10008u; assert(!fp::canDispatchTri32(q));
    q.qkvgAddr = 0x10000u; q.outAddr = 0x30004u; assert(!fp::canDispatchTri32(q));
  }
  {
    // int32 items overflow check: qt=1024, rg4=262144, H=32 -> 8.5e9 > INT_MAX.
    auto q = makeValidTri32(65535, 1 << 20);
    q.H = 32;
    assert(!fp::canDispatchTri32(q));
  }
}

static void testTok48PolicyAndDynamicBatching() {
  const int validTs[] = {64, 68, 74, 199, 200, 261, 385, 400, 512, 600, 1000, 2000};
  const int sampleBatches[] = {1, 2, 3, 4, 5, 8, 16};
  for (int T : validTs) {
    for (int S : sampleBatches) {
      assert(fp::canDispatchTok48(makeValidTok48(T, S, true)));
      assert(fp::canDispatchTok48(makeValidTok48(T, S, false)));
    }
  }

  // Simulate --samples=5 --max-parallel-samples=2 -> [2, 2, 1] and max=3 -> [3, 2].
  for (int maxPar : {1, 2, 3, 4, 5}) {
    int rem = 5;
    while (rem > 0) {
      const int ns = std::min(rem, maxPar);
      assert(fp::canDispatchTok48(makeValidTok48(261, ns, true)));
      assert(fp::canDispatchTok48(makeValidTok48(1000, ns, true)));
      assert(!fp::canDispatchTok48(makeValidTok48(24, ns, true)));
      rem -= ns;
    }
  }

  // Exact rows * n < (1 << 24) domain bound (matches tk90::use).
  {
    // 65535 * 256 = 16,776,960 < 16,777,216 (accepted); 65535 * 257 = 16,842,495 >= 16,777,216 (rejected).
    assert(fp::canDispatchTok48(makeValidTok48(65535, 256)));
    assert(!fp::canDispatchTok48(makeValidTok48(65535, 257)));
  }

  // Rejections: T < 64, B <= 0, hasMask, !allTokLive, wrong D, Lq != Lk, bad alignment/bias.
  assert(!fp::canDispatchTok48(makeValidTok48(63, 5)));
  assert(!fp::canDispatchTok48(makeValidTok48(65536, 5)));
  assert(!fp::canDispatchTok48(makeValidTok48(261, 0)));
  assert(!fp::canDispatchTok48(makeValidTok48(261, -1)));
  {
    auto q = makeValidTok48(261, 5);
    q.hasMask = true; assert(!fp::canDispatchTok48(q));
    q.hasMask = false; q.allTokLive = false; assert(!fp::canDispatchTok48(q));
  }
  {
    auto q = makeValidTok48(261, 5);
    q.D = 32; assert(!fp::canDispatchTok48(q));
    q.D = 64; assert(!fp::canDispatchTok48(q));
    q.D = 48; q.Lq = 32; q.Lk = 128; assert(!fp::canDispatchTok48(q));
  }
  {
    auto q = makeValidTok48(261, 5);
    q.qkvgAddr = 0; q.outAddr = 0;
    assert(fp::canDispatchTok48Shape(q));
    assert(!fp::canDispatchTok48(q));
  }
  {
    auto q = makeValidTok48(261, 5, true);
    q.qBiasAddr = 0x40004u; assert(!fp::canDispatchTok48(q));
    q.qBiasAddr = 0x40008u; assert(fp::canDispatchTok48(q));
    q.biasAddr = 0x20008u; assert(!fp::canDispatchTok48(q));
  }
}

static void testPairUpdateSliceCoverage() {
  // Mirror pairUpdateCore80's chunking math across T = 16..2048 to verify full coverage and clean tail fallback.
  constexpr int C = 512;
  const int testTs[] = {24, 63, 64, 68, 74, 199, 261, 314, 512, 600, 650, 1000, 1050, 1500, 2000};
  for (int T : testTs) {
    const int rowsAt = static_cast<int>(
        std::max<size_t>(1, std::min<size_t>(T, (static_cast<size_t>(64) << 20) / (static_cast<size_t>(T) * C))));
    int covered = 0;
    int fl90Slices = 0;
    int fbSlices = 0;
    for (int b0 = 0; b0 < T; b0 += rowsAt) {
      const int nb = std::min(rowsAt, T - b0);
      const bool take = fp::canDispatchTri32(makeValidTri32(T, nb, true));
      if (T < 64 || nb < 64) assert(!take);
      else assert(take);
      if (take) ++fl90Slices;
      else ++fbSlices;
      covered += nb;
    }
    assert(covered == T);
    if (T == 261 || T == 600 || T == 1000) {
      assert(fl90Slices > 0 && fbSlices == 0);
    }
    if (T < 64) {
      assert(fl90Slices == 0 && fbSlices > 0);
    }
  }
}

static void testLog2eBiasAndScaleMathContract() {
  // Verify exact mathematical equivalence between OFold's natural-exp softmax with unscaled bias
  // and fl90/tk90's base-2 exp2 softmax with LOG2E-prescaled padded [H, T, Tpad] bias + sigmoid(G).
  for (const int D : {32, 48}) {
    const int H = (D == 32) ? 4 : 16;
    const int T = 13;  // non-multiple of 8 to exercise Tpad = 16 zero/garbage padding isolation
    const int Tpad = fp::expectedBiasStride(T);
    assert(Tpad == 16);
    const float scale = fp::attnScale(D);
    assert(std::fabs(scale - 1.0f / std::sqrt(static_cast<float>(D))) < 1e-7f);

    std::vector<float> Q(H * T * D), K(H * T * D), V(H * T * D), G(H * T * D);
    std::vector<float> qBias(H * D);
    std::vector<float> biasRaw(H * T * T);
    std::vector<float> biasPreLog2e(H * T * Tpad, 9999.0f);  // poison pad columns [T..Tpad)

    auto val = [](int idx) -> float {
      return 0.13f * std::sin(static_cast<float>(idx) * 0.73f) - 0.07f * std::cos(static_cast<float>(idx) * 1.19f);
    };
    for (int i = 0; i < H * T * D; ++i) {
      Q[i] = val(i + 1);
      K[i] = val(i + 1009);
      V[i] = val(i + 2027);
      G[i] = val(i + 3049) * 3.0f;
    }
    for (int i = 0; i < H * D; ++i) qBias[i] = val(i + 4099) * 0.5f;
    for (int h = 0; h < H; ++h) {
      for (int i = 0; i < T; ++i) {
        for (int j = 0; j < T; ++j) {
          const float b = val((h * T + i) * T + j + 5003) * 2.0f;
          biasRaw[(h * T + i) * T + j] = b;
          biasPreLog2e[(h * T + i) * Tpad + j] = b * fp::kLog2e;
        }
      }
    }

    float maxAbsDiff = 0.0f;
    for (int h = 0; h < H; ++h) {
      for (int i = 0; i < T; ++i) {
        std::vector<float> sRef(T), sBase2(T);
        float mRef = -1e30f, mBase2 = -1e30f;
        for (int j = 0; j < T; ++j) {
          float dot = 0.0f;
          for (int d = 0; d < D; ++d) {
            const float qv = Q[(h * T + i) * D + d] + qBias[h * D + d];
            dot += qv * K[(h * T + j) * D + d];
          }
          sRef[j] = dot * scale + biasRaw[(h * T + i) * T + j];
          sBase2[j] = dot * (scale * fp::kLog2e) + biasPreLog2e[(h * T + i) * Tpad + j];
          mRef = std::max(mRef, sRef[j]);
          mBase2 = std::max(mBase2, sBase2[j]);
        }
        float lRef = 0.0f, lBase2 = 0.0f;
        for (int j = 0; j < T; ++j) {
          sRef[j] = std::exp(sRef[j] - mRef);
          sBase2[j] = std::exp2(sBase2[j] - mBase2);
          lRef += sRef[j];
          lBase2 += sBase2[j];
        }
        for (int d = 0; d < D; ++d) {
          float oRef = 0.0f, oBase2 = 0.0f;
          for (int j = 0; j < T; ++j) {
            const float vv = V[(h * T + j) * D + d];
            oRef += (sRef[j] / lRef) * vv;
            oBase2 += (sBase2[j] / lBase2) * vv;
          }
          const float sig = 1.0f / (1.0f + std::exp(-G[(h * T + i) * D + d]));
          maxAbsDiff = std::max(maxAbsDiff, std::fabs(oRef * sig - oBase2 * sig));
        }
      }
    }
    assert(maxAbsDiff < 1e-6f);
  }
}

int main() {
  testEnvParsing();
  testAllTokLive();
  testTri32Policy();
  testTok48PolicyAndDynamicBatching();
  testPairUpdateSliceCoverage();
  testLog2eBiasAndScaleMathContract();
  std::printf("PASS: test_ofold_flash90 (env, allTokLive, Tri32, Tok48, dynamic-S, slice-coverage, log2e-math)\n");
  return 0;
}
