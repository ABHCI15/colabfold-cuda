// Keep these fixture assertions active with release compiler flags.
#undef NDEBUG

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

constexpr int KeysPerTile = 64;

int __ffsll(long long value) { return __builtin_ffsll(value); }
int __popcll(uint64_t value) { return __builtin_popcountll(value); }

struct Counts {
  int publications = 0;
  int stages = 0;
};

template <int LAST, bool Quad, bool USE_4P>
void checkConsumer(int tiles, int nAct, Counts& checks) {
  constexpr int expectedWidth = LAST == 0 ? KeysPerTile : LAST;
  int u = 0;
  const auto step = [&](int tile, bool first, int width, bool terminal, bool hasNext,
                        int nextWidth, bool nextTerminal) {
    assert(u < nAct);
    assert(first == (u == 0));
    const bool last = u + 1 == nAct;
    assert(terminal == last && hasNext == !last);
    assert(width == (last && !USE_4P ? expectedWidth : KeysPerTile));
    if (last) assert(tile == tiles - 1);
    if (hasNext) {
      const bool lastPrefetch = u + 2 == nAct;
      assert(nextTerminal == lastPrefetch);
      assert(nextWidth == (lastPrefetch ? expectedWidth : KeysPerTile));
      if (lastPrefetch) assert(tile + 1 == tiles - 1);
    }
    ++checks.stages;
  };
  if constexpr (Quad) {
#define STEP4_16_QWG(...) step(__VA_ARGS__)
#include "quad.inc"
  } else {
#define STEP3_16_BS(...) step(__VA_ARGS__)
#include "triplet.inc"
  }
  assert(u == nAct);
}

template <int LAST, int LF_FL16_SEER_EARLY, bool EarlyKey>
void checkHandoff(int tiles, int live, uint64_t raw, Counts& checks) {
  constexpr bool SPARSE = true;
  const struct { int n; } p{(tiles - 1) * KeysPerTile + live};
  const struct { bool kvFirst; } st{EarlyKey};
  constexpr int q0 = 0, row0 = 0, h = 0, qEmpty = 0;
  const int k = live % 3;
  constexpr bool isTrip = false, isPair = false;
  const auto getItemMask = [&](int, int, int, bool, bool) { return raw; };
  uint32_t published = 0;
  uint32_t* const spMeta = &published;
  int earlyTile = -1, waits = 0;
  const auto barWait = [&](int barrier, uint32_t phase) {
    assert(k > 0 && barrier == qEmpty && phase == (uint32_t)((k - 1) & 1));
    assert(published == 0);
    ++waits;
  };
  const auto issueKV = [&](int tile) {
    assert(earlyTile == -1 && waits == 0);
    earlyTile = tile;
  };
#include "producer.inc"

  std::array<int, KeysPerTile> expected{};
  int size = 0;
  for (int tile = 0; tile < tiles; ++tile) {
    if (((raw >> tile) & 1u) || (live < KeysPerTile && tile == tiles - 1)) expected[size++] = tile;
  }
  const int prefix = LF_FL16_SEER_EARLY >= 2 && EarlyKey && k > 0;
  assert(waits == (k > 0) && size >= 3 && published == unsigned(size));
  assert(earlyTile == (prefix ? expected[0] : -1));
  for (int i = prefix; i < size; ++i) {
    assert(spRem && __builtin_ctzll(spRem) == expected[i]);
    spRem &= spRem - 1;
  }
  assert(spRem == 0);
  ++checks.publications;
  checkConsumer<LAST, false, false>(tiles, published, checks);
  checkConsumer<LAST, true, false>(tiles, published, checks);
  checkConsumer<LAST, true, true>(tiles, published, checks);
}

template <int LAST>
void checkBucket(Counts& checks) {
  for (int tiles : {3, 7, 16, 17, 32, 33, 63, 64}) {
    const uint64_t all = tiles == 64 ? ~uint64_t{0} : (uint64_t{1} << tiles) - 1;
    const uint64_t three = tiles > 3 ? 0x7u : all;
    for (int live = LAST ? LAST - 15 : 1; live <= (LAST ? LAST : KeysPerTile); ++live) {
      const std::array<uint64_t, 4> masks{all, (all >> 1) | three, (0x8421200842120084ull & all) | three, three};
      for (uint64_t mask : masks) {
        checkHandoff<LAST, 0, false>(tiles, live, mask, checks);
        checkHandoff<LAST, 1, false>(tiles, live, mask, checks);
        checkHandoff<LAST, 2, false>(tiles, live, mask, checks);
        checkHandoff<LAST, 2, true>(tiles, live, mask, checks);
      }
    }
  }
}

int main() {
  Counts checks;
  checkBucket<16>(checks);
  checkBucket<32>(checks);
  checkBucket<48>(checks);
  checkBucket<64>(checks);
  checkBucket<0>(checks);  // One full-width specialization for every partial tile.
  // This partial item begins at key 2 rather than key 0.
  checkHandoff<64, 2, true>(22, 56, 0x154ull, checks);
  std::printf("Hopper16 sparse terminal: %d count handoffs and %d consumer stages checked\n",
              checks.publications, checks.stages);
}
