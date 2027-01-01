// Exercise the exact slicing helper used by both GPU samplers, without weights or a GPU.
#include "src/sample_batches.h"
#include <cassert>
#include <utility>

static void check(size_t count, int cap, const std::vector<size_t>& expected) {
  std::vector<uint64_t> seeds;
  for (size_t k = 0; k < count; ++k) seeds.push_back(42 + ((uint64_t)k << 32));
  std::vector<size_t> widths;
  size_t seen = 0;
  auto positions = sampleBatches(seeds, cap, 3,
      [&](const std::vector<uint64_t>& batch, size_t offset) {
    assert(offset == seen);
    if (cap == 0 || count <= (size_t)cap) assert(&batch == &seeds);
    widths.push_back(batch.size());
    std::vector<float> out;
    for (size_t k = 0; k < batch.size(); ++k) {
      assert(batch[k] == seeds.at(offset + k));
      out.insert(out.end(), 3, (float)(offset + k));
    }
    seen += batch.size();
    return out;
  });
  assert(sampleBatchWidth(count, cap) == (widths.empty() ? 0 : widths.front()));
  assert(widths == expected && seen == count && positions.size() == count * 3);
  for (size_t k = 0; k < count; ++k)
    for (int d = 0; d < 3; ++d) assert(positions[k * 3 + d] == (float)k);
}

int main() {
  check(17, 5, {5, 5, 5, 2});
  check(5, 2, {2, 2, 1});  // OFold's reported non-divisible allocation/denoiser case
  check(5, 1, {1, 1, 1, 1, 1});
  check(5, 4, {4, 1});
  check(5, 5, {5});
  check(7, 5, {5, 2});
  check(5, 0, {5});
  check(5, 32, {5});
  check(0, 2, {});
  for (bool partial : {false, true}) {
    int calls = 0;
    auto out = sampleBatches(std::vector<uint64_t>{1, 2, 3, 4, 5}, 2, 3,
        [&](const std::vector<uint64_t>& batch, size_t) {
      if (++calls == 2) return std::vector<float>(partial ? 1 : 0);
      return std::vector<float>(batch.size() * 3);
    });
    assert(out.empty() && calls == 2);
  }
  puts("Sample widths, all seed identities, tail ordering, direct paths and failed slices passed");
}
