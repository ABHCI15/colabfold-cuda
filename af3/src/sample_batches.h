#pragma once
// Shared host-side batching for the AF3-lineage and OFold sampler entry points.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

inline size_t sampleBatchWidth(size_t count, int limit) {
  return limit > 0 ? std::min(count, (size_t)limit) : count;
}

template<class Sample>
inline std::vector<float> sampleBatches(const std::vector<uint64_t>& seeds, int limit,
                                        size_t coordinatesPerSample, Sample sample) {
  if (seeds.empty()) return {};
  std::vector<float> positions;
  // positions.max_size() is a size_t (at most SIZE_MAX / sizeof(float)), so
  // checking against positions.max_size() / coordinatesPerSample prevents both
  // size_t multiplication wraparound and std::vector::reserve() length_error.
  if (coordinatesPerSample != 0 &&
      seeds.size() > positions.max_size() / coordinatesPerSample) {
    return {};
  }
  const size_t width = sampleBatchWidth(seeds.size(), limit);
  if (width == seeds.size()) {
    if (limit > 0) printf("  diffusion batch 0: %zu samples (limit %d)\n", seeds.size(), limit);
    return sample(seeds, 0);  // preserve the direct return and original seed vector
  }
  positions.reserve(seeds.size() * coordinatesPerSample);
  for (size_t offset = 0; offset < seeds.size();) {
    const size_t count = std::min(width, seeds.size() - offset);
    std::vector<uint64_t> batch(seeds.begin() + offset, seeds.begin() + offset + count);
    printf("  diffusion batch %zu: %zu samples (limit %d)\n", offset / width, count, limit);
    auto next = sample(batch, offset);
    // A failed or incomplete slice must never turn into a partially published ensemble.
    if (next.size() != count * coordinatesPerSample) return {};
    positions.insert(positions.end(), next.begin(), next.end());
    offset += count;
  }
  return positions;
}
