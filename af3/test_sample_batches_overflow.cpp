// Regression test for size_t multiplication overflow in af3/src/sample_batches.h.
#include "af3/src/sample_batches.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

void require(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    std::exit(1);
  }
}
#define REQ(cond, msg) require((cond), (msg), __LINE__)

void testOverflowWrapToSmallCountRejected() {
  // Choose coordinatesPerSample so that:
  //   seeds.size() * coordinatesPerSample == 4 * ((SIZE_MAX / 2) + 2) == 4 (wraps around!)
  //   count * coordinatesPerSample        == 2 * ((SIZE_MAX / 2) + 2) == 2 (wraps around!)
  // Without overflow guarding, reserve(4) succeeds and returning 2 bogus floats per batch
  // bypasses the `next.size() != count * coordinatesPerSample` check.
  const size_t halfPlusTwo = (std::numeric_limits<size_t>::max() / 2u) + 2u;
  const std::vector<uint64_t> seeds = {1, 2, 3, 4};
  int calls = 0;
  auto out = sampleBatches(seeds, 2, halfPlusTwo, [&](const std::vector<uint64_t>&, size_t) {
    ++calls;
    return std::vector<float>{1.0f, 2.0f};
  });
  REQ(out.empty(), "overflowing coordinatesPerSample must return empty");
  REQ(calls == 0, "overflowing coordinatesPerSample must reject before invoking sampler");
}

void testOverflowWrapToZeroRejected() {
  // 4 * ((SIZE_MAX / 2) + 1) wraps to 0; 2 * ((SIZE_MAX / 2) + 1) wraps to 0.
  // Without guarding, an empty (failed) slice satisfies `0 == 0` and invokes all batches.
  const size_t halfPlusOne = (std::numeric_limits<size_t>::max() / 2u) + 1u;
  const std::vector<uint64_t> seeds = {10, 20, 30, 40};
  int calls = 0;
  auto out = sampleBatches(seeds, 2, halfPlusOne, [&](const std::vector<uint64_t>&, size_t) {
    ++calls;
    return std::vector<float>{};
  });
  REQ(out.empty(), "wrap-to-zero coordinatesPerSample must return empty");
  REQ(calls == 0, "wrap-to-zero coordinatesPerSample must not invoke sampler");
}

void testDirectPathOverflowRejected() {
  // Even when limit <= 0 or seeds.size() <= limit, an overflowing total size must be rejected.
  const size_t halfPlusTwo = (std::numeric_limits<size_t>::max() / 2u) + 2u;
  const std::vector<uint64_t> seeds = {1, 2, 3, 4};
  int calls = 0;
  auto out0 = sampleBatches(seeds, 0, halfPlusTwo, [&](const std::vector<uint64_t>&, size_t) {
    ++calls;
    return std::vector<float>{1.0f};
  });
  REQ(out0.empty() && calls == 0, "direct path (limit=0) must reject size_t overflow");

  auto outBigLimit = sampleBatches(seeds, 8, halfPlusTwo, [&](const std::vector<uint64_t>&, size_t) {
    ++calls;
    return std::vector<float>{1.0f};
  });
  REQ(outBigLimit.empty() && calls == 0, "direct path (seeds <= limit) must reject size_t overflow");
}

void testExceedsVectorMaxSizeRejected() {
  // Total floats fits in size_t but exceeds std::vector<float>::max_size().
  const size_t maxFloats = std::vector<float>().max_size();
  const size_t perSample = (maxFloats / 2u) + 1u;
  const std::vector<uint64_t> seeds = {1, 2, 3, 4};
  int calls = 0;
  auto out = sampleBatches(seeds, 2, perSample, [&](const std::vector<uint64_t>&, size_t) {
    ++calls;
    return std::vector<float>{};
  });
  REQ(out.empty() && calls == 0, "total size exceeding vector::max_size() must return empty without throwing");
}

void testZeroCoordsAndNormalBatchesPreserved() {
  // coordinatesPerSample == 0 must not divide by zero.
  {
    const std::vector<uint64_t> seeds = {1, 2, 3};
    int calls = 0;
    auto out = sampleBatches(seeds, 2, 0u, [&](const std::vector<uint64_t>&, size_t) {
      ++calls;
      return std::vector<float>{};
    });
    REQ(out.empty() && calls == 2, "coordinatesPerSample == 0 should run normal batching cleanly");
  }
  // Normal valid batching remains intact.
  {
    const std::vector<uint64_t> seeds = {100, 200, 300, 400, 500};
    auto out = sampleBatches(seeds, 2, 3u, [](const std::vector<uint64_t>& batch, size_t offset) {
      std::vector<float> res;
      for (size_t i = 0; i < batch.size(); ++i) {
        res.insert(res.end(), 3u, static_cast<float>(offset + i));
      }
      return res;
    });
    REQ(out.size() == 15u, "normal batching size mismatch");
    for (size_t i = 0; i < 5u; ++i) {
      REQ(out[i * 3u] == static_cast<float>(i), "normal batching value mismatch");
    }
  }
}

}  // namespace

int main() {
  testOverflowWrapToSmallCountRejected();
  testOverflowWrapToZeroRejected();
  testDirectPathOverflowRejected();
  testExceedsVectorMaxSizeRejected();
  testZeroCoordsAndNormalBatchesPreserved();
  std::printf("test_sample_batches_overflow: PASS\n");
  return 0;
}
