// Host replay of the ungated Hopper16 FP16 vector store.
#undef NDEBUG
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using half = uint16_t;
struct uint4 { uint32_t x, y, z, w; };
uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

constexpr int Heads = 4, Channels = 32, RowBase = 4, QueryBase = 64;
constexpr half Poison = 0xdead;
struct Params {
  half* out;
  int rows, n;
  size_t outRowStride, outPosStride;
};

half tag(int row, int query, int head, int channel) {
  return half(1 + (6553 * row + 541 * query + 83 * head + channel) % 16383);
}

uint32_t pairWord(int row, int query, int head, int channel) {
  return uint32_t(tag(row, query, head, channel)) | (uint32_t(tag(row, query, head, channel + 1)) << 16);
}

struct Buffer {
  std::vector<half> words;
  std::vector<uint8_t> stores;
  size_t count = 0;

  explicit Buffer(size_t size) : words(size, Poison), stores(size / 8) {}

  void write(const uint4* address, uint4 value) {
    const auto begin = reinterpret_cast<uintptr_t>(words.data());
    const auto destination = reinterpret_cast<uintptr_t>(address);
    assert(destination >= begin);
    const auto byteOffset = destination - begin;
    assert(byteOffset % sizeof(uint4) == 0 && byteOffset + sizeof(uint4) <= words.size() * sizeof(half));
    const size_t offset = byteOffset / sizeof(half);
    assert(stores[offset / 8]++ == 0);
    const std::array<uint32_t, 4> packed{value.x, value.y, value.z, value.w};
    for (size_t i = 0; i < packed.size(); ++i) {
      words[offset + 2 * i] = half(packed[i]);
      words[offset + 2 * i + 1] = half(packed[i] >> 16);
    }
    ++count;
  }
};

void replay(const Params& p, Buffer& output, int wg, int h, int warpIndex, int group, int side) {
  const int row0 = RowBase, qOff = QueryBase;
  const int expectedQ = QueryBase + 16 * warpIndex + 8 * side + group;
  std::array<std::array<uint32_t, 4>, 4> operands{};
  // Record each shuffle's operands for all four lanes before replaying
  // the dependent shuffle. Only the final pass can write output.
  for (size_t pass = 0; pass <= operands.size(); ++pass) {
    for (int laneIndex = 0; laneIndex < 4; ++laneIndex) {
      const int tid = 128 * wg + 32 * warpIndex + 4 * group + laneIndex, lane = tid & 31;
#include "output_lanes.inc"
      uint32_t r[4];
      for (int et = 0; et < 4; ++et)
        r[et] = pairWord(RowBase + wg, expectedQ, h, 8 * et + 2 * laneIndex);
      size_t call = 0;
      auto __shfl_xor_sync = [&](uint32_t mask, uint32_t value, int x) {
        assert(mask == 0xffffffffu && (x == 1 || x == 2) && call < operands.size());
        const size_t step = call++;
        if (step == pass) operands[step][laneIndex] = value;
        return step < pass ? operands[step][laneIndex ^ x] : 0u;
      };
      auto recordStore = [&](const uint4* address, uint4 value) {
        if (pass == operands.size()) output.write(address, value);
      };
#include "output_store.inc"
      assert(call == operands.size());
    }
  }
}

struct Layout { size_t padding; bool transposed; };

size_t check(int rows, int queries, Layout layout) {
  constexpr size_t packed = Heads * Channels;
  const size_t positionStride = layout.transposed ? (RowBase + rows) * packed : packed + layout.padding;
  const size_t rowStride = layout.transposed ? packed : (QueryBase + 64) * positionStride + layout.padding;
  // Reserve the full four-row tile area so compact-stride mistakes have
  // guard words to land in even when the live row pitch is shorter.
  const size_t words = layout.transposed ? (QueryBase + 65) * (RowBase + 4) * packed : (RowBase + 5) * rowStride;
  Buffer output(words);
  const Params p{output.words.data(), RowBase + rows, QueryBase + queries, rowStride, positionStride};
  for (int row = 0; row < 4; ++row)
    for (int head = 0; head < Heads; ++head)
      for (int warp = 0; warp < 4; ++warp)
        for (int group = 0; group < 8; ++group)
          for (int side = 0; side < 2; ++side)
            replay(p, output, row, head, warp, group, side);

  std::vector<half> expected(output.words.size(), Poison);
  for (int row = RowBase; row < p.rows; ++row) {
    for (int query = QueryBase; query < p.n; ++query) {
      for (int head = 0; head < Heads; ++head) {
        for (int channel = 0; channel < Channels; ++channel) {
          const size_t word = row * rowStride + query * positionStride + head * Channels + channel;
          expected[word] = tag(row, query, head, channel);
        }
      }
    }
  }
  if (output.words != expected) {
    std::fprintf(stderr, "FP16 output or guard mismatch with %d live rows, %d live queries, "
                         "and %zu stride padding (%s)\n", rows, queries, layout.padding,
                 layout.transposed ? "transposed" : "row-contiguous");
    assert(output.words == expected);
  }
  assert(output.count == size_t(rows * queries * Heads * Channels) / 8);
  return output.count;
}
}  // namespace

int main() {
  size_t stores = 0;
  for (const Layout layout : {Layout{0, false}, Layout{16, false}, Layout{0, true}})
    for (int rows = 0; rows <= 4; ++rows)
      for (int queries = 0; queries <= 64; ++queries)
        stores += check(rows, queries, layout);
  std::printf("975 FP16 tail layouts, %zu exact vector stores, %zu exact output words\n", stores, stores * 8);
}
