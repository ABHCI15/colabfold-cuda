#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using std::min;
#define __device__
#define __forceinline__ inline
#include "mask_groups.inc"

int __popcll(uint64_t value) { return __builtin_popcountll(value); }
struct Params { const uint32_t* spBuf; int rows; };
struct Shape { int n, rows, heads; };

constexpr uint64_t bit(int key) { return uint64_t{1} << key; }

template<class... Keys>
constexpr uint64_t keys(Keys... ids) {
  return (uint64_t{0} | ... | bit(ids));
}

struct Metadata {
  alignas(64) uint32_t header[16]{};
  std::array<uint64_t, 20 * 16 * 64> masks{};
  int heads;

  Metadata(Shape shape, uint32_t tag, uint32_t diag = 0, uint32_t offset = 0) : heads(shape.heads) {
    header[0] = tag;
    header[1] = diag;
    header[2] = (shape.n + 63) / 64;
    header[3] = shape.heads;
    header[4] = offset;
    header[5] = shape.rows;
  }

  uint64_t& slot(int group, int head, int query) {
    return masks.at((group * heads + head) * 64 + query);
  }
};

static_assert(offsetof(Metadata, masks) == 16 * sizeof(uint32_t));

template<bool GATED, int PAIR8 = 0, bool SPARSE = true>
uint64_t mask(const Metadata* data, Shape shape, int qt, int row, int head, bool trip = false, bool pair = false) {
  const Params p{data ? data->header : nullptr, shape.rows};
  const int n = shape.n, heads = shape.heads;
  const int tiles = (n + 63) / 64, qt1 = tiles;
#include "mask_reader.inc"
  return getItemMask(qt * 64, row, head, trip, pair);
}

int checks = 0;
void expect(const char* label, uint64_t actual, uint64_t expected) {
  ++checks;
  if (actual != expected) {
    std::fprintf(stderr, "%s: got %016llx, expected %016llx\n",
                 label, (unsigned long long)actual, (unsigned long long)expected);
    std::exit(1);
  }
}

constexpr uint64_t full22 = bit(22) - 1;
void legacy() {
  const Shape shape{1400, 1400, 4};
  Metadata data(shape, 3);
  data.header[5] = 0;  // Unchunked mode 3 also accepts the legacy zero row count.
  data.slot(15, 3, 18) = bit(2);
  data.slot(15, 3, 19) = bit(4);
  data.slot(15, 3, 20) = bit(6);
  data.slot(15, 3, 21) = bit(8);
  data.slot(15, 3, 22) = bit(10);  // Padded query must not enter the union.
  data.slot(16, 3, 20) = bit(12);
  data.slot(16, 3, 21) = bit(14);
  expect("quad union", mask<false>(&data, shape, 18, 60, 3), keys(2, 4, 6, 8));
  expect("clipped quad", mask<false>(&data, shape, 19, 60, 3), keys(4, 6, 8));
  expect("triple union", mask<false>(&data, shape, 18, 60, 3, true), keys(2, 4, 6));
  for (uint32_t diag : {2u, 10u}) {
    data.header[1] = diag;
    const auto expected = keys(0, 1, 6, 8, 12, 14) | (diag == 10 ? bit(2) : 0);
    expect("paired row union and diagonal", mask<false, 1>(&data, shape, 20, 60, 3, false, true), expected);
  }
  data.header[1] = 8;
  expect("neighbor flag requires the diagonal flag", mask<false, 1>(&data, shape, 20, 60, 3, false, true),
         keys(6, 8, 12, 14));
  data.header[1] = 0;
  expect("empty selection floor", mask<false>(&data, shape, 0, 0, 0), keys(0, 1, 2));
  data.slot(0, 0, 0) = keys(11, 12, 63);
  expect("clamp before floor", mask<false>(&data, shape, 0, 0, 0), keys(0, 1, 2, 11, 12));
  expect("missing header", mask<false>(nullptr, shape, 0, 0, 0), full22);
  expect("out-of-range row", mask<false>(&data, shape, 0, shape.rows, 0), full22);
  expect("negative row", mask<false>(&data, shape, 0, -4, 0), full22);
  expect("out-of-range head", mask<false>(&data, shape, 0, 0, 4), full22);
  expect("negative head", mask<false>(&data, shape, 0, 0, -1), full22);
  expect("out-of-range query", mask<false>(&data, shape, 22, 0, 0), full22);
  expect("negative query", mask<false>(&data, shape, -1, 0, 0), full22);
  for (int field : {0, 2, 3}) {
    ++data.header[field];
    expect("malformed tag or dimensions", mask<false>(&data, shape, 0, 0, 0), full22);
    --data.header[field];
  }
  expect("non-sparse bypass", mask<false, 0, false>(nullptr, shape, 0, 0, 0), ~0ull);

  const Shape remainder{1312, 1312, 4};
  Metadata rem(remainder, 3);
  rem.slot(0, 0, 16) = bit(2);
  rem.slot(0, 0, 17) = bit(4);
  rem.slot(0, 0, 18) = bit(6);
  rem.slot(0, 0, 19) = bit(8);
  rem.slot(0, 0, 20) = bit(10);
  rem.slot(1, 0, 19) = bit(12);
  rem.slot(1, 0, 20) = bit(14);
  expect("remainder-one extra triple", mask<false, 2>(&rem, remainder, 16, 0, 0, true), keys(2, 4, 6));
  expect("remainder-one final pair", mask<false, 2>(&rem, remainder, 19, 0, 0, false, true), keys(8, 10, 12, 14));

  const Shape edge{4096, 4096, 4};
  Metadata last(edge, 3);
  last.slot(0, 0, 63) = bit(63);
  last.slot(0, 1, 0) = keys(55, 56, 57);
  expect("64th key and final query record", mask<false>(&last, edge, 63, 0, 0), keys(0, 1, 2, 63));
  expect("65 tiles fall back", mask<false>(&last, {4097, 4097, 4}, 0, 0, 0), ~0ull);
}

void wideLegacy() {
  const Shape chunk{1400, 5, 16};
  Metadata data(chunk, 3, 2, 63);
  data.slot(0, 15, 4) = keys(5, 7, 9, 11);
  data.slot(0, 15, 20) = keys(6, 8);
  data.slot(1, 15, 20) = keys(10, 12);
  expect("unaligned chunk covers two row tiles", mask<true>(&data, chunk, 4, 0, 15), keys(0, 1, 5, 7, 9, 11));
  expect("paired five-row chunk", mask<true, 1>(&data, chunk, 20, 0, 15, false, true), keys(0, 1, 6, 8, 10, 12));
  data.header[1] = 10;
  expect("neighbors at both row-tile edges", mask<true>(&data, chunk, 4, 0, 15), keys(0, 1, 2, 5, 7, 9, 11));
  data.header[5] = 0;
  expect("chunk without a row count", mask<true>(&data, chunk, 4, 0, 15), full22);
  data.header[5] = 6;
  expect("chunk with wrong row count", mask<true>(&data, chunk, 4, 0, 15), full22);
  expect("wide head count above the supported maximum", mask<true>(&data, {1400, 5, 17}, 4, 0, 15), full22);
}

template<class Group>
void groupStarts() {
  expect("quad writer start", Group::start(22, 4), 16);
  expect("split triple writer start", Group::start(22, 25), 10);
  expect("remainder-one triple writer start", Group::start(21, 18), 16);
  expect("remainder-one pair writer start", Group::start(21, 26), 19);
}

template<bool gated>
void preassembled(Shape shape, uint32_t tag) {
  Metadata data(shape, tag, 10, 63);
  const int h = shape.heads - 1;
  data.slot(0, h, 4) = keys(3, 5, 7);
  data.slot(0, h, 16) = keys(4, 8, 12);
  data.slot(0, h, 25) = keys(9, 13, 17);
  data.slot(0, h, 26) = keys(8, 10, 12);
  data.slot(1, h, 26) = keys(11, 13, 15);
  expect("grouped quad slot", mask<gated>(&data, shape, 16, 0, h), keys(3, 5, 7));
  expect("grouped terminal triple slot", mask<gated>(&data, shape, 19, 0, h, true), keys(4, 8, 12));
  expect("grouped split triple slot", mask<gated>(&data, shape, 10, 0, h, true), keys(9, 13, 17));
  const uint64_t paired = tag == 4 ? keys(8, 10, 11, 12, 13, 15) : keys(8, 10, 12);
  expect("preassembled paired slot", mask<gated, 1>(&data, shape, 20, 0, h, false, true), paired);
  const Shape remainder{1312, gated ? shape.rows : 1312, shape.heads};
  Metadata rem(remainder, tag);
  rem.slot(0, h, 18) = keys(1, 6, 13);
  rem.slot(0, h, 26) = keys(8, 10, 12);
  rem.slot(1, h, 26) = keys(11, 13, 15);
  expect("preassembled remainder-one extra triple",
         mask<gated, 2>(&rem, remainder, 16, 0, h, true), keys(1, 6, 13));
  expect("preassembled remainder-one final pair",
         mask<gated, 2>(&rem, remainder, 19, 0, h, false, true), paired);
  if (tag == 5) {
    data.slot(0, h, 4) = keys(11, 63);
    expect("joint clamp and floor", mask<gated>(&data, shape, 16, 0, h), keys(0, 1, 2, 11));
    const Shape edge{4096, gated ? 5 : 4096, shape.heads};
    Metadata high(edge, tag);
    expect("joint index outside its 64-word stride",
           mask<gated>(&high, edge, 0, 0, h, true), ~0ull);
  }
  if (gated) {
    ++data.header[5];
    expect("preassembled chunk with wrong row count", mask<gated>(&data, shape, 16, 0, h), full22);
  }
}

int main() {
  legacy();
#if LF_FL16_SEER_WIDE
#if LF_FL16_SEER_GROUPS
  groupStarts<Wide16Groups>();
  preassembled<true>({1400, 5, 16}, 4);
  const Shape last{1400, 4, 8};
  Metadata group(last, 4);
  group.slot(0, 7, 26) = keys(8, 10, 12);
  group.slot(1, 7, 26) = keys(11, 13, 15);
  expect("grouped pair skips nonexistent second row group",
         mask<true, 1>(&group, last, 20, 0, 7, false, true), keys(8, 10, 12));
#else
  wideLegacy();
#endif
#endif
#if LF_FL_SEER_JOINT
  groupStarts<JointGroups>();
  preassembled<false>({1400, 1400, 4}, 5);
#endif
#if LF_FL_SEER_WIDE_JOINT
  groupStarts<JointGroups>();
  preassembled<true>({1400, 5, 16}, 5);
#endif
  std::printf("%d live mask assertions passed\n", checks);
}
