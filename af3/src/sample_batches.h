#pragma once
// Shared host-side batching for the AF3-lineage and OFold sampler entry points.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

template<class Sample>
inline std::vector<float> sampleBatches(const std::vector<uint64_t>& seeds, int limit,
                                        size_t coordinatesPerSample, Sample sample) {
  if (seeds.empty()) return {};
  if (limit <= 0 || seeds.size() <= (size_t)limit) {
    if (limit > 0) printf("  diffusion batch 0: %zu samples (limit %d)\n", seeds.size(), limit);
    return sample(seeds, 0);  // preserve the direct return and original seed vector
  }
  std::vector<float> positions;
  positions.reserve(seeds.size() * coordinatesPerSample);
  for (size_t offset = 0; offset < seeds.size(); offset += (size_t)limit) {
    const size_t count = std::min((size_t)limit, seeds.size() - offset);
    std::vector<uint64_t> batch(seeds.begin() + offset, seeds.begin() + offset + count);
    printf("  diffusion batch %zu: %zu samples (limit %d)\n", offset / (size_t)limit, count, limit);
    auto next = sample(batch, offset);
    // A failed or incomplete slice must never turn into a partially published ensemble.
    if (next.size() != count * coordinatesPerSample) return {};
    positions.insert(positions.end(), next.begin(), next.end());
  }
  return positions;
}
