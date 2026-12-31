// Host replay of Hopper16 consumer epilogue call coordinates.
#undef NDEBUG
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace {
constexpr int BQ = 64, RowBase = 8, QueryBase = 128, QueryArea = 4 * BQ;
constexpr bool LF_FL16_4X4_OPT = true;
constexpr int TestWidth = LF_BILINEAR_QK_D16 ? 16 : 32;
struct GPre4x4 {
  int row, head, query, warp, group, lane;
};
struct Accumulator { int slot; };
struct Write { GPre4x4 coordinates; int slot; bool pinned; };
struct Trace {
  std::array<Write, 4> calls{};
  size_t count = 0;
};
struct Params { Trace& writes; bool gated; };

template <bool Approx, int Gated>
GPre4x4 gatePre4x4(const Params& p, int row0, int wg, int h, int qOff, int warp, int g, int tig) {
  assert(Gated == (p.gated ? 2 : 0));
  return {row0 + wg, h, qOff, warp, g, tig};
}

template <bool Approx, bool VSub, bool Gather, int Gated, bool Pin, bool GateLut, int Width = 32>
void writeOut4x4(const Params& p, int row0, int wg, int h, int qOff, int warp, int g, int tig,
                 Accumulator acc, uint32_t ovfMask, uint32_t ovfBitLo, const float*, const GPre4x4* gate) {
  static_assert(Width == TestWidth, "writeOut4x4 must receive the producer query width");
  assert(Approx == VSub && !Gather && GateLut == (Approx && p.gated));
  assert(Gated == (p.gated ? 2 : 0));
  assert(ovfMask == 0x1020u && ovfBitLo == (1u << (2 * acc.slot)));
  assert(gate->row == row0 + wg && gate->head == h && gate->query == qOff);
  assert(gate->warp == warp && gate->group == g && gate->lane == tig);
  assert(p.writes.count < p.writes.calls.size());
  p.writes.calls[p.writes.count++] = {{row0 + wg, h, qOff, warp, g, tig}, acc.slot, Pin};
}

template <bool APPROX, bool QWG, bool BS3, int PAIR8, bool GATED>
void replay(const Params& p, int physicalThread, int h, bool isTrip, bool isPair) {
#if LF_BILINEAR_QK_D16
  constexpr int DQK = TestWidth;
#endif
  const int row0 = RowBase, q0 = QueryBase;
  const struct { int x; } threadIdx{physicalThread};
  constexpr Accumulator a0{0}, a1{1}, a2{2}, a3{3};
  constexpr uint32_t ovfMask = 0x1020;
  const float* gateLut = nullptr;
  constexpr bool HAS_GATE_LUT = GATED && APPROX;
  constexpr int qEmpty = 0, full = 0, empty = 0, nAct = 2;
  uint32_t u = 0;
  auto __shfl_sync = [](uint32_t mask, int value, int source) {
    assert(mask == ~0u && source == 0);
    return value;
  };
  auto __syncwarp = [] {};
  auto barArrive = [](int) {};
  auto barWait = [](int, uint32_t) {};
  do {
#include "epilogue.inc"
  } while (false);
}

struct Expected { int row, tile; bool pinned; };

template <bool Qwg, bool BiasReuse, bool FourP>
Expected reference(int wg, int slot, bool triplet, bool pair) {
  if (pair) {
    if (Qwg) return {slot + 4 * (wg / 2), wg % 2, slot == 3};
    return {wg + 4 * (slot / 2), slot % 2, false};
  }
  if (Qwg && (!triplet || FourP)) return {slot, wg, slot == 3};
  if (Qwg && BiasReuse) {
    if (slot == 2) return {wg, 1, true};
    return {2 * (wg % 2) + slot, wg - wg % 2, false};
  }
  return {wg, slot, false};
}

struct Counts { size_t layouts = 0, calls = 0, liveGroups = 0; };

template <bool Approx, bool Qwg, bool BiasReuse, int Pair8, bool Gated>
void check(Counts& totals, bool triplet, bool pair, int rows, int queries) {
  constexpr bool FourP = LF_FL16_4X4_4P && Qwg && BiasReuse && Approx;
  std::array<uint8_t, 8 * QueryArea * 4> stores{};
  const int head = Gated ? 11 : 3;
  for (int tid = 0; tid < 512; ++tid) {
    Trace trace;
    replay<Approx, Qwg, BiasReuse, Pair8, Gated>({trace, Gated}, tid, head, triplet, pair);
    const int wg = tid / 128, warp = (tid % 128) / 32, group = (tid % 32) / 4, lane = tid % 4;
    const size_t expectedCalls = triplet ? (FourP ? (wg == 3 ? 0 : 4) : 3) : 4;
    assert(trace.count == expectedCalls);
    for (size_t slot = 0; slot < expectedCalls; ++slot) {
      const auto& got = trace.calls[slot];
      const auto expected = reference<Qwg, BiasReuse, FourP>(wg, int(slot), triplet, pair);
      const auto c = got.coordinates;
      assert(got.slot == int(slot) && got.pinned == expected.pinned);
      assert(c.row == RowBase + expected.row && c.query == QueryBase + expected.tile * BQ && c.head == head);
      assert(c.warp == warp && c.group == group && c.lane == lane);
      for (int side = 0; side < 2; ++side) {
        const int query = c.query - QueryBase + 16 * c.warp + 8 * side + c.group;
        const int row = c.row - RowBase;
        if (row < rows && query < queries) {
          assert(stores[(row * QueryArea + query) * 4 + c.lane]++ == 0);
          ++totals.liveGroups;
        }
      }
      ++totals.calls;
    }
  }
  for (int row = 0; row < 8; ++row) {
    for (int query = 0; query < QueryArea; ++query) {
      for (int lane = 0; lane < 4; ++lane)
        assert(stores[(row * QueryArea + query) * 4 + lane] == (row < rows && query < queries));
    }
  }
  ++totals.layouts;
}

template <bool Approx, bool Qwg, bool BiasReuse, int Pair8, bool Gated>
void checkItem(Counts& totals, bool triplet, bool pair) {
  const int rows = pair ? 8 : 4, tiles = pair ? 2 : triplet ? 3 : 4;
  constexpr std::array<int, 15> finalWidths{0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 55, 56, 63, 64};
  for (int liveRows = 0; liveRows <= rows; ++liveRows) {
    for (int final : finalWidths)
      check<Approx, Qwg, BiasReuse, Pair8, Gated>(totals, triplet, pair, liveRows, (tiles - 1) * BQ + final);
  }
}
}  // namespace

template <bool Gated>
void checkLayouts(Counts& counts) {
  // PAIR8=0 emits a full group or a triplet. PAIR8=1 replaces
  // the final tail with a pair. PAIR8=2 can encounter all three.
  for (bool trip : {false, true}) {
    checkItem<true, true, true, 0, Gated>(counts, trip, false);
    checkItem<true, false, false, 0, Gated>(counts, trip, false);
    checkItem<false, true, true, 0, Gated>(counts, trip, false);
    checkItem<false, false, false, 0, Gated>(counts, trip, false);
    checkItem<true, true, true, 2, Gated>(counts, trip, false);
    checkItem<false, true, true, 2, Gated>(counts, trip, false);
  }
  for (bool pair : {false, true}) {
    checkItem<true, true, true, 1, Gated>(counts, false, pair);
    checkItem<false, true, true, 1, Gated>(counts, false, pair);
    // Also keep the non-QWG fallback for LF_FL16_4X4_OPT=0.
    checkItem<false, false, false, 1, Gated>(counts, false, pair);
  }
  checkItem<true, true, true, 2, Gated>(counts, false, true);
  checkItem<false, true, true, 2, Gated>(counts, false, true);
}

int main() {
  Counts counts;
  checkLayouts<true>(counts);
  checkLayouts<false>(counts);
  std::printf("DQK=%d four_p=%d: %zu epilogue layouts, %zu call coordinates, %zu live vector groups\n",
              TestWidth, LF_FL16_4X4_4P, counts.layouts, counts.calls, counts.liveGroups);
}
