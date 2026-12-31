// Host trace of the three independent Hopper16 producers, sparse D32 and dense D16.
#undef NDEBUG
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
#define LF_FL16_SP_SEER 1
#define LF_FL16_SEER_WIDE 1
#define LF_FL16_PAIR8_LUT 0
#define LF_FLASH90_GATED_LUT 1
#define LF_Q16_BYTES 1
#define LF_AF2_ONLY_ON 0
#define LF_FL_SP_128TILE 0
#include "smem_layout.inc"
static_assert(BQ == 64 && BK == 64 && BIAS_B == 2 * BQ * BK, "update the modeled tile geometry");

enum Op { Init, InitFence, ReadMask, Wait, Fence, Expect, Copy };
enum Tensor { Bias, KeyValue, Query, Key, Value };
enum Barrier { Full0, Full1, Empty0, Empty1, QueryFull, QueryEmpty };
enum Issuer { BiasWarp = 0, KeyValueWarp = 32, QueryWarp = 64 };
struct Item { int q, row, head; bool trip, pair; uint64_t rawMask; };
struct Params {
  int n;
  bool qBytes;
  int qHp = 0;
  bool pv8tPack = true;
  Tensor mb = Bias, mk8 = KeyValue, mq8 = Query, mg = Value;
};

struct Trace {
  std::vector<std::array<uint32_t, 7>> events;
  void operator()(Op op, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0,
                  uint32_t e = 0, uint32_t f = 0) {
    events.push_back({uint32_t(op), a, b, c, d, e, f});
  }
};

int __ffsll(long long mask) { return __builtin_ffsll(mask); }
int __popcll(uint64_t mask) { return __builtin_popcountll(mask); }
uint32_t su(const void* address) {
  // Only the model's shared-storage base uses the null sentinel.
  assert(address == nullptr);
  return 0;
}

template <int Pair, int Width>
#if LF_BILINEAR_QK_D16
using Storage = Fl16SmemCfg<(Pair != 0), true, false, Width>;
#else
using Storage = Fl16SmemCfg<(Pair != 0), true, false>;
#endif

template <int PAIR8, int LF_FL16_SEER_EARLY, bool BIAS_T, int DQK>
Trace traceProducer(const Params& p, const std::vector<Item>& items, Issuer pTid) {
  constexpr bool APPROX = true, SPARSE = DQK == 32, LF_FL16_4X4_OPT = true;
  using Sm = Storage<PAIR8, DQK>;
  static_assert(DQK == 32 || (LF_BILINEAR_QK_D16 && DQK == 16));
#include "kv_offsets.inc"
  static_assert(Sm::Q_TILE == 4 * BQ * DQK * 2 && Sm::KV_ROW == BK * (DQK + 32) * 2);
  constexpr int D = Sm::D, NST = Sm::NST, STG = Sm::STG, Q_TILE = Sm::Q_TILE, O_Q = Sm::O_Q;
  constexpr int KV_ROW = Sm::KV_ROW, KV0_OFF = Sm::KV0_OFF, KV1_OFF = Sm::KV1_OFF;
  static_assert(NST == 2 && Sm::QSLOTS == 1, "update the modeled barrier layout");
  static_assert(KV0_OFF >= 4 * BIAS_B && KV0_OFF + 4 * KV_ROW <= STG, "ordinary bias and K/V ranges overlap");
  static_assert(PAIR8 == 0 || (KV1_OFF >= 2 * BIAS_B && KV1_OFF + 4 * KV_ROW <= KV0_OFF),
                "paired bias and K/V ranges overlap");
  const bool use3w = true;
  const int tiles = (p.n + BK - 1) / BK;
  uint64_t bars[6]{};
  uint64_t* full = bars + Full0;
  uint64_t* empty = bars + Empty0;
  uint64_t* qFull = bars + QueryFull;
  uint64_t* qEmpty = bars + QueryEmpty;
  uint32_t sharedCount = 0, *spMeta = &sharedCount;
  void* smem = nullptr;
  Trace trace;
  auto slot = [&](const uint64_t* bar) { return unsigned(bar - bars); };
  if (pTid == BiasWarp) {
    const int tid = 0;
    auto barInit = [&](const uint64_t* bar, unsigned participants) { trace(Init, slot(bar), participants); };
#include "barrier_init.inc"
  }
  auto barWait = [&](const uint64_t* bar, unsigned phase) { trace(Wait, slot(bar), phase); };
  auto barExpect = [&](const uint64_t* bar, unsigned bytes) { trace(Expect, slot(bar), bytes); };
  auto __threadfence_block = [&] { trace(Fence, QueryFull, sharedCount); };
  auto tma3 = [&](uint32_t dst, const Tensor* tensor, const uint64_t* bar, int x, int y, int z) {
    trace(Copy, slot(bar), *tensor, dst, x, y, z);
  };
  const auto& tma3B = tma3;
  const Item* active = nullptr;
  auto itemAt = [&](int k, int& q, int& row, int& head, bool& trip, bool& pair) {
    if (size_t(k) >= items.size()) return false;
    active = &items[k];
    q = active->q; row = active->row; head = active->head;
    trip = active->trip; pair = active->pair;
    return true;
  };
  auto getItemMask = [&](int q, int row, int head, bool trip, bool pair) {
    assert(active && q == active->q && row == active->row && head == active->head);
    assert(trip == active->trip && pair == active->pair);
    trace(ReadMask);
    return active->rawMask;
  };
#include "three_issuer.inc"
  return trace;
}

bool selected(const Params& p, const Item& item, int key) {
  const int last = (p.n - 1) / BK;
  return ((item.rawMask >> key) & 1) || (p.n % BK != 0 && key == last);
}

template <int Pair, bool Transposed, int Width>
Trace expectedTrace(const Params& p, const std::vector<Item>& items, Issuer issuer, bool early) {
  using Sm = Storage<Pair, Width>;
  constexpr bool sparse = Width == 32;
  Trace trace;
  if (issuer == BiasWarp) {
    trace(Init, Full0, 2);
    trace(Init, Empty0, 16);
    trace(Init, Full1, 2);
    trace(Init, Empty1, 16);
    trace(Init, QueryFull, 1);
    trace(Init, QueryEmpty, 16);
    trace(InitFence);
  }
  int stage = 0;
  for (size_t k = 0; k < items.size(); ++k) {
    const Item& item = items[k];
    const int last = (p.n - 1) / BK, queryTiles = item.trip ? 3 : 4;
    if (issuer == QueryWarp) {
      if (sparse && early) trace(ReadMask);
      if (k != 0) trace(Wait, QueryEmpty, (k - 1) % 2);
      if (sparse && !early) trace(ReadMask);
      int count = 0;
      for (int key = 0; key <= last; ++key) count += selected(p, item, key);
      if (sparse) trace(Fence, QueryFull, count);
      const int bytes = Sm::Q_TILE / (p.qBytes ? 2 : 1);
      const int destination = Sm::O_Q + Sm::Q_TILE - bytes;
      const int channel = p.qHp ? 0 : item.head * Width;
      const int row = item.row + item.head * p.qHp;
      trace(Expect, QueryFull, queryTiles * bytes);
      for (int tile = 0; tile < queryTiles; ++tile) {
        const int q = item.q + (item.pair ? tile % 2 : tile) * BQ;
        trace(Copy, QueryFull, Query, destination + tile * Sm::Q_TILE, channel, q,
              row + (item.pair && tile >= 2 ? 4 : 0));
      }
      continue;
    }
    if (sparse) trace(ReadMask);
    for (int key = 0; key <= last; ++key) {
      if (sparse && !selected(p, item, key)) continue;
      const int buffer = stage % Sm::NST;
      const int destination = buffer * Sm::STG;
      if (stage >= Sm::NST) {
        trace(Wait, Empty0 + buffer, (stage / Sm::NST - 1) % 2);
        trace(Fence, Empty0 + buffer);
      }
      if (issuer == BiasWarp) {
        const int biasTiles = item.pair ? 2 : queryTiles;
        trace(Expect, Full0 + buffer, biasTiles * BIAS_B);
        for (int tile = 0; tile < biasTiles; ++tile) {
          const int q = item.q + tile * BQ, t = key * BK;
          trace(Copy, Full0 + buffer, Bias, destination + tile * BIAS_B,
                Transposed ? q : t, Transposed ? t : q, item.head);
        }
      } else {
        const int rows = item.pair ? 8 : 4;
        trace(Expect, Full0 + buffer, rows * Sm::KV_ROW);
        const auto expectRows = [&](int offset, int row) {
          if constexpr (Width == 16) {
            // Four K rows, then four V rows. Compute the boundary from
            // the element counts independently of the producer's V_OFF_B.
            constexpr int keyBytes = 4 * BK * 16 * 2;
            trace(Copy, Full0 + buffer, Key, destination + offset, item.head * 16, key * BK, row);
            trace(Copy, Full0 + buffer, Value, destination + offset + keyBytes, item.head * 32, key * BK, row);
          } else {
            const int packedKey = (key * 4 + item.head) * 256;
            trace(Copy, Full0 + buffer, KeyValue, destination + offset, 0, packedKey, row / 4);
          }
        };
        expectRows(Sm::KV0_OFF, item.row);
        if (item.pair) expectRows(Sm::KV1_OFF, item.row + 4);
      }
      ++stage;
    }
  }
  return trace;
}

template <int Pair, int Early, bool Transposed, int Width = 32>
size_t check(int n, bool packedQuery) {
  const int tiles = (n + BK - 1) / BK, qItems = (tiles + 3) / 4;
  const int quad = Pair == 2 ? (tiles - 5) / 4 : tiles - 3 * qItems;
  const bool trip = Pair != 1 && (tiles % 4 != 0);
  const int q = Pair == 1 ? (tiles - 2) * BQ : (trip ? 4 * quad : 4) * BQ;
  const uint64_t someKeys = (uint64_t{1} << 2) | (uint64_t{1} << 5) | (uint64_t{1} << (tiles - 2));
  const uint64_t endKeys = (uint64_t{1} << (tiles - 1)) | (uint64_t{1} << (tiles - 4)) | (uint64_t{1} << (tiles - 6));
  const uint64_t all = ~uint64_t{0} >> (64 - tiles);
  std::vector<Item> items{{0, 0, 2, false, false, someKeys},
                          {q, 8, 1, trip, Pair == 1, endKeys},
                          {0, 12, 3, false, false, all}};
  if (Pair == 2) items.push_back({(tiles - 2) * BQ, 16, 0, false, true, someKeys});
  Params p{n, packedQuery, packedQuery ? 32 : 0};
  if constexpr (Width == 16) {
    p.pv8tPack = false;
    p.mk8 = Key;
  }
  size_t total = 0;
  for (const Issuer issuer : {BiasWarp, KeyValueWarp, QueryWarp}) {
    const auto actual = traceProducer<Pair, Early, Transposed, Width>(p, items, issuer);
    const auto expected = expectedTrace<Pair, Transposed, Width>(p, items, issuer, Early != 0);
    if (actual.events != expected.events) {
      size_t i = 0;
      while (i < actual.events.size() && i < expected.events.size() && actual.events[i] == expected.events[i])
        ++i;
      std::fprintf(stderr, "n=%d DQK=%d PAIR8=%d EARLY=%d issuer=%d: first mismatch at event %zu\n",
                   n, Width, Pair, Early, issuer, i);
      assert(actual.events == expected.events);
    }
    total += actual.events.size();
  }
  return total;
}

template <int Early>
size_t checkModes() {
  size_t total = 0;
  for (const int n : {1024, 1025, 1400, 2049, 4095, 4096})
    total += check<0, Early, true>(n, false);
  total += check<1, Early, true>(1400, false);
  total += check<2, Early, false>(2065, true);
  return total;
}
}  // namespace

int main() {
  size_t events = checkModes<0>() + checkModes<1>() + checkModes<2>();
  int cases = 24;
#if LF_BILINEAR_QK_D16
  events += check<0, 0, true, 16>(1025, false);
  events += check<1, 0, false, 16>(1400, false);
  events += check<2, 0, true, 16>(2065, false);
  cases += 3;
#endif
  std::printf("%d Hopper16 three-issuer cases (LF_BILINEAR_QK_D16=%d), %zu exact producer events\n",
              cases, LF_BILINEAR_QK_D16, events);
}
