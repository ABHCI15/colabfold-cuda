// Host model of the packed gate reads in the Hopper16 gated epilogue.
#undef NDEBUG
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
#define FL90_DEVI inline
#define LF_FL8_GPRE 1
using half = uint16_t;
using Words = std::array<uint32_t, 4>;
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
Words words(uint2 value) { return {value.x, value.y, 0, 0}; }

constexpr int RowBase = 4, QueryBase = 64, Channels = 32, WarpWidth = 32;
struct Request {
  size_t offset = 0, bytes = 0;
  bool operator==(const Request& other) const { return offset == other.offset && bytes == other.bytes; }
};
struct Trace {
  std::array<Request, 2> requests{};
  size_t size = 0;
  size_t total = 0;

  void add(size_t offset, size_t bytes) {
    assert(size < requests.size());
    requests[size++] = {offset, bytes};
    ++total;
  }

  void expect(const Request* expected, size_t count) {
    assert(size == count);
    for (size_t index = 0; index < count; ++index) {
      if (!(requests[index] == expected[index])) {
        std::fprintf(stderr, "gate read %zu: got %zu bytes at %zu, expected %zu at %zu\n", index,
                     requests[index].bytes, requests[index].offset, expected[index].bytes, expected[index].offset);
        assert(requests[index] == expected[index]);
      }
    }
    size = 0;
  }
};
struct Params {
  const uint8_t* gate8;
  size_t capacity;
  int n, rows, heads;
  bool qBytes;
  Trace& trace;
};

template <class V, class T>
V load(const Params& p, const T* address) {
  const auto base = reinterpret_cast<uintptr_t>(p.gate8);
  const auto pointer = reinterpret_cast<uintptr_t>(address);
  assert(pointer >= base);
  const size_t offset = pointer - base;
  assert(offset % sizeof(V) == 0 && offset + sizeof(V) <= p.capacity);
  p.trace.add(offset, sizeof(V));
  V result;
  std::memcpy(&result, p.gate8 + offset, sizeof(V));
  return result;
}

#include "gate_fetch.inc"

template <int QK>
Request gateAddress(const Params& p, int row, int query, int head, int lane) {
  const size_t pair = size_t(row) * p.n + query;
  const size_t width = p.heads * Channels;
  const size_t elementSize = p.qBytes ? 1 : 2;
  const size_t sector = 8 * lane;
  // Q and K may be 16 channels each. V and gate keep their full width.
  // Packed gate bytes start at the same offset as the half gate plane.
  const size_t beforeGate = (2 * QK + Channels) * p.heads * sizeof(half);
  const size_t record = beforeGate + width * sizeof(half);
  return {pair * record + beforeGate + (head * Channels + sector) * elementSize, 8 * elementSize};
}

Words expectedWords(const Params& p, Request request) {
  Words result{};
  if (request.bytes != 0)
    std::memcpy(result.data(), p.gate8 + request.offset, request.bytes);
  return result;
}

template <bool Approx, int QK = 32>
size_t check(const Params& p) {
  const bool usesPrefetch = Approx && LF_Q16_BYTES && LF_FL16_GPRE && p.qBytes;
  size_t cases = 0;
  for (int wg = 0; wg < 4; ++wg) {
    for (int h = 0; h < p.heads; ++h) {
      for (int warp = 0; warp < 4; ++warp) {
        for (int lane = 0; lane < WarpWidth; ++lane) {
          const int g = lane / 4, tig = lane % 4;
          std::array<Request, 2> expected{}, prefetchReads{};
          size_t count = 0;
          for (int side = 0; side < 2; ++side) {
            const int query = QueryBase + (2 * warp + side) * 8 + lane / 4;
            if (RowBase + wg < p.rows && query < p.n) {
              expected[side] = gateAddress<QK>(p, RowBase + wg, query, h, lane % 4);
              if (usesPrefetch) prefetchReads[count++] = expected[side];
            }
          }
          const auto prefetched = gatePre4x4<Approx, 2>(p, RowBase, wg, h, QueryBase, warp, g, tig);
          p.trace.expect(prefetchReads.data(), count);
          for (int side = 0; side < 2; ++side) {
            assert(words(prefetched.w[side]) == (usesPrefetch ? expectedWords(p, expected[side]) : Words{}));
            for (const GPre4x4* gate : std::array<const GPre4x4*, 2>{nullptr, &prefetched}) {
              const auto got = demand<Approx, QK>(p, RowBase, wg, h, QueryBase, warp, g, tig, side, gate);
              const bool reads = expected[side].bytes != 0 && !(usesPrefetch && gate);
              p.trace.expect(&expected[side], size_t(reads));
              assert(got == expectedWords(p, expected[side]));
              ++cases;
            }
          }
        }
      }
    }
  }
  return cases;
}
}  // namespace

int main() {
  size_t cases = 0;
  Trace trace;
  for (int heads : {8, 10, 12, 14}) {
    const size_t bytes = 8 * (QueryBase + 64) * (RowBase + 4) * heads * Channels;
    std::vector<half> gateStorage(bytes / sizeof(half));
    auto* gate = reinterpret_cast<uint8_t*>(gateStorage.data());
    for (size_t offset = 0; offset < bytes; ++offset)
      gate[offset] = uint8_t((offset * 133 + (offset / 127) * 29) % 251);
    for (int rows = RowBase; rows <= RowBase + 4; ++rows) {
      for (int n = QueryBase; n <= QueryBase + 64; ++n) {
        cases += check<false>({gate, bytes, n, rows, heads, false, trace});
        cases += check<true>({gate, bytes, n, rows, heads, false, trace});
        if (LF_Q16_BYTES)
          cases += check<true>({gate, bytes, n, rows, heads, true, trace});
#if LF_BILINEAR_QK_D16
        const size_t compact = 6 * size_t(n) * rows * heads * Channels;
        cases += check<false, 16>({gate, compact, n, rows, heads, false, trace});
        cases += check<true, 16>({gate, compact, n, rows, heads, false, trace});
#endif
      }
    }
  }
  std::printf("d16=%d byte_mode=%d prefetch=%d: %zu gate checks and %zu vector reads\n",
              LF_BILINEAR_QK_D16, LF_Q16_BYTES, LF_FL16_GPRE, cases, trace.total);
}
