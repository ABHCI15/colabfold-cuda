// Masked-LM examples. Keep one byte per residue, and pad only within a batch. Each
// record's crop and corruption are keyed by its index and epoch, including after a restart.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace grad::plm {
struct Fasta {
  std::vector<std::string> tokens;
  uint64_t fingerprint = 14695981039346656037ULL;

  Fasta() = default;   // merging an adapter needs no examples
  explicit Fasta(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    const std::string alphabet = "LAGVSERTIDPKQNFYMHWCXBUZO";
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      if (line[0] == '>') {
        if (line.size() == 1 || line[1] == ' ' || line[1] == '\t')
          throw std::runtime_error(path + ": expected a FASTA name");
        tokens.emplace_back();
        fingerprint *= 1099511628211ULL;
        continue;
      }
      if (tokens.empty()) throw std::runtime_error(path + ": sequence before first FASTA header");
      for (char a : line) {
        if (a == ' ' || a == '\t') continue;
        size_t pos = alphabet.find(a);
        if (pos == std::string::npos)
          throw std::runtime_error(path + ": expected an uppercase protein sequence at record " + std::to_string(tokens.size()));
        tokens.back() += char(4 + pos);
        fingerprint = (fingerprint ^ (4 + pos)) * 1099511628211ULL;
      }
    }
    if (!in.eof() || tokens.empty()) throw std::runtime_error(path + ": cannot read FASTA records");
    for (const auto& seq : tokens)
      if (seq.empty()) throw std::runtime_error(path + ": empty FASTA sequence");
  }
};

// Shuffle first so equal lengths mix, then put similar lengths together. Shuffle
// the batches too, including the short batch when the set doesn't divide evenly.
struct Batches {
  std::vector<size_t> records, starts;
  Batches(const Fasta& data, size_t batch, size_t limit, uint64_t seed) {
    if (batch == 0 || limit == 0)
      throw std::invalid_argument("plm::Batches: batch and limit must be positive");
    std::mt19937_64 rng(seed);
    records.resize(data.tokens.size());
    std::iota(records.begin(), records.end(), size_t(0));
    std::shuffle(records.begin(), records.end(), rng);
    const size_t bucket =
        batch > std::numeric_limits<size_t>::max() / 64 ? records.size() : batch * 64;
    for (size_t i = 0; i < records.size(); ) {
      const size_t step = std::min(records.size() - i, bucket);
      std::stable_sort(records.begin() + i, records.begin() + i + step,
                       [&](size_t a, size_t b) { return std::min(data.tokens[a].size(), limit) < std::min(data.tokens[b].size(), limit); });
      i += step;
    }
    for (size_t i = 0; i < records.size(); ) {
      starts.push_back(i);
      if (batch >= records.size() - i) break;
      i += batch;
    }
    std::shuffle(starts.begin(), starts.end(), rng);
  }
};

struct Batch {
  std::vector<int> ids, pos, selected, target;
  std::vector<float> valid, scale;
  int count, length, residues = 0;

  Batch(const Fasta& data, const Batches& order, size_t at, size_t batch, size_t limit,
        uint64_t seed, float rate, bool esm2) {
    if (batch == 0 || limit == 0)
      throw std::invalid_argument("plm::Batch: batch and limit must be positive");
    if (at > order.records.size())
      throw std::out_of_range("plm::Batch: batch offset out of range");
    if (!std::isfinite(rate) || rate < 0.0f || rate > 1.0f)
      throw std::invalid_argument("plm::Batch: mask rate must be finite in [0, 1]");
    const size_t take = std::min(batch, order.records.size() - at);
    if (take > size_t(std::numeric_limits<int>::max()))
      throw std::overflow_error("plm::Batch: batch size exceeds int range");
    const size_t end = at + take;
    count = int(take);
    size_t maxLen = 0;
    for (size_t i = at; i < end; ++i) {
      const size_t index = order.records[i];
      if (index >= data.tokens.size())
        throw std::out_of_range("plm::Batch: record index out of range");
      const auto& seq = data.tokens[index];
      if (seq.empty())
        throw std::invalid_argument("plm::Batch: empty sequence");
      const size_t n = std::min(limit, seq.size());
      if (n > size_t(std::numeric_limits<int>::max() - 9))
        throw std::overflow_error("plm::Batch: sequence length exceeds int range");
      maxLen = std::max(maxLen, n + 2);
    }
    const size_t paddedLen = ((maxLen + 7) / 8) * 8;
    if (paddedLen > size_t(std::numeric_limits<int>::max()))
      throw std::overflow_error("plm::Batch: padded length exceeds int range");
    length = int(paddedLen);
    if (count > 0 && length > std::numeric_limits<int>::max() / count)
      throw std::overflow_error("plm::Batch: batch elements exceed int range");
    const size_t total = size_t(count) * size_t(length);
    ids.assign(total, 1);   // PAD
    pos.resize(total);
    valid.resize(total);
    scale.resize(total);
    std::vector<int> perm;
    for (size_t i = at; i < end; ++i) {
      size_t index = order.records[i];
      const auto& seq = data.tokens[index];
      uint64_t key = seed + index;
      std::mt19937 rng(uint32_t(key ^ (key >> 32)));
      int base = int(i - at) * length, n = int(std::min(seq.size(), limit));
      size_t crop = seq.size() > limit ? rng() % (seq.size() - limit + 1) : 0;
      ids[base] = 0; ids[base + n + 1] = 2;    // BOS, EOS
      std::copy_n(seq.data() + crop, n, ids.data() + base + 1);
      residues += n;
      perm.resize(n);
      std::iota(perm.begin(), perm.end(), base + 1);
      // Sample positions without replacement. Score all selected positions, including
      // random substitutions and unchanged residues. The 20 standard residues are 4..23.
      int masks = 0;
      const int k = std::min(n, std::max(1, int(std::round(double(rate) * double(n)))));
      for (int j = 0; j < k; ++j) {
        std::swap(perm[j], perm[j + rng() % (n - j)]);
        int r = perm[j];
        selected.push_back(r);
        target.push_back(ids[r]);
        unsigned which = rng() % 10;
        if (which < 8) { ids[r] = 32; ++masks; }
        else if (which == 8) ids[r] = 4 + rng() % 20;
      }
      // ESM2 token dropout counts actual mask tokens. BOS and EOS are in the denominator.
      float factor = esm2 ? 0.88f / (1.f - float(masks) / (n + 2)) : 1.f;
      for (int j = 0; j < n + 2; ++j) {
        int r = base + j;
        pos[r] = j;
        valid[r] = 1;
        scale[r] = esm2 && ids[r] == 32 ? 0 : factor;
      }
    }
  }
};
}  // namespace grad::plm
