#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

// The training templates: for each chain, the recipe's draw of the l templates it has - `draw(l, tokens, rng)`,
// which of them (indices, in slot order) for a chain of `tokens` tokens in the crop; OpenFold3's k = min(U{0..l}, 4) at
// random - here over the slots the input carries. Each new slot is assembled a chain at a time from the slot that chain
// drew (its intra-chain block; pairs across chains masked, as the features are), the rest padding (the gap restype, no
// geometry); all-padding slots folded into one pass.
// Kept in a standalone host header (like sb_plan.h) so pure-CPU tests exercise the exact code that runs in train_core.cuh.
using TemplateDraw = std::function<std::vector<int>(int, int, std::mt19937_64&)>;

inline int checkedRepeatCount(double r) {
  if (!std::isfinite(r) || r < 0.0 || r > (double)INT_MAX) {
    throw std::invalid_argument("sampleTemplates: invalid slot repeat count");
  }
  const long long rounded = std::llround(r);
  if (rounded < 0 || rounded > INT_MAX) {
    throw std::invalid_argument("sampleTemplates: slot repeat count out of range");
  }
  return (int)rounded;
}

template <class ExampleT>
inline void sampleTemplates(ExampleT& e, std::mt19937_64& rng, const TemplateDraw& draw) {
  using Slot = typename ExampleT::Slot;
  const int n = e.n;
  if (n < 0) throw std::invalid_argument("sampleTemplates: negative token count");
  const size_t un = (size_t)n;
  if (un > 0 && un > std::numeric_limits<size_t>::max() / un) {
    throw std::invalid_argument("sampleTemplates: token count squared overflows size_t");
  }
  const size_t nn = un * un;
  if (nn > std::numeric_limits<size_t>::max() / 3) {
    throw std::invalid_argument("sampleTemplates: template pair buffer size overflows size_t");
  }
  if (e.featureWidth) {
    // fused features (boltz2, protenix2): a pair's columns carry both residues' restypes and masks together, so a slot
    // cannot be re-assembled a chain at a time from the rows alone - the draw over the l real slots, the chosen kept
    // whole, the rest weighed zero (the padding these families give an empty slot) and out of the divisor
    for (const auto& s : e.slots) (void)checkedRepeatCount(s.repeat);
    std::vector<int> real; for (size_t k = 0; k < e.slots.size(); ++k) if (e.slots[k].geo) real.push_back((int)k);
    if (real.empty()) return;
    const std::vector<int> pick = draw((int)real.size(), n, rng);
    std::vector<char> kept(real.size(), 0);
    for (int i : pick) {
      if (i < 0 || (size_t)i >= real.size()) {
        throw std::invalid_argument("sampleTemplates: draw() returned out-of-range slot index");
      }
      kept[(size_t)i] = 1;
    }
    for (size_t j = 0; j < real.size(); ++j) if (!kept[j]) e.slots[real[j]].repeat = 0;
    long long tmplTotal = 0;
    for (const auto& s : e.slots) {
      tmplTotal += checkedRepeatCount(s.repeat);   // (with the padding that weighs)
      if (tmplTotal > INT_MAX) throw std::invalid_argument("sampleTemplates: total templates overflow int");
    }
    e.templates = (int)tmplTotal;
    return;
  }
  std::vector<int> concrete;                 // each of the e.templates slots -> its pass
  for (size_t k = 0; k < e.slots.size(); ++k) {
    const int rep = checkedRepeatCount(e.slots[k].repeat);
    if (rep > 0 && e.slots[k].geo) {
      const auto& sl = e.slots[k];
      if (sl.aatype.size() < un || sl.bin.size() < nn || sl.pb.size() < nn ||
          sl.bb.size() < nn || sl.uv.size() < nn * 3) {
        throw std::invalid_argument("sampleTemplates: geometry slot buffers shorter than required for e.n");
      }
    }
    if ((size_t)rep > (size_t)INT_MAX - concrete.size()) {
      throw std::invalid_argument("sampleTemplates: concrete slot count overflows int");
    }
    for (int r = 0; r < rep; ++r) concrete.push_back((int)k);
  }
  const int total = (int)concrete.size();
  if (total == 0) return;
  if (e.asym.size() < un) throw std::invalid_argument("sampleTemplates: asym shorter than e.n");
  // Group tokens by chain in first-seen order in O(n).
  std::vector<int> chains;
  std::vector<std::vector<int>> chainToks;
  std::unordered_map<int, size_t> chainIdx;
  for (int t = 0; t < n; ++t) {
    const int c = e.asym[t];
    auto [it, ins] = chainIdx.emplace(c, chains.size());
    if (ins) { chains.push_back(c); chainToks.emplace_back(); }
    chainToks[it->second].push_back(t);
  }
  const size_t nChains = chains.size();
  const int GAP = 21;
  // per chain: the concrete slots that carry it (a pass with geometry for a residue of it)
  std::vector<std::vector<int>> drawn(nChains);
  bool any = false;
  for (size_t ci = 0; ci < nChains; ++ci) {
    const auto& toks = chainToks[ci];
    std::vector<int> avail;
    avail.reserve((size_t)total);
    for (int j = 0; j < total; ++j) {
      const auto& sl = e.slots[concrete[j]];
      if (!sl.geo) continue;
      bool has = false;
      for (int t : toks) {
        if (sl.pb[(size_t)t * n + t] + sl.bb[(size_t)t * n + t] > 0) { has = true; break; }
      }
      if (has) avail.push_back(j);
    }
    const int l = (int)avail.size();
    const int tokens = (int)toks.size();
    std::vector<int> chosen;
    const std::vector<int> picked = draw(l, tokens, rng);
    chosen.reserve(picked.size());
    for (int i : picked) {
      if (i < 0 || (size_t)i >= avail.size()) {
        throw std::invalid_argument("sampleTemplates: draw() returned out-of-range chain slot index");
      }
      chosen.push_back(avail[(size_t)i]);
    }
    if ((int)chosen.size() > total) chosen.resize(total);
    drawn[ci] = std::move(chosen);
    any |= l > 0;
  }
  if (!any) {                                // (no chain has a template: the input's padding stands - cut to the four a
    if (total > 4) {                         // fold reads where the entry carries more)
      Slot pad; pad.aatype.assign(n, GAP); pad.repeat = 4;
      e.slots.assign(1, std::move(pad));
      e.templates = 4;
    }
    return;
  }
  // (the slots out: the four a fold reads - n_templates - however many hits the entry carries, --template-slots)
  const int outSlots = std::min(total, 4);
  std::vector<Slot> real; int padding = 0;
  for (int j = 0; j < outSlots; ++j) {
    Slot o; o.aatype.assign(n, GAP);
    bool filled = false;
    for (size_t ci = 0; ci < nChains; ++ci) filled |= (int)drawn[ci].size() > j;
    if (!filled) { ++padding; continue; }
    o.geo = true; o.repeat = 1;
    o.bin.assign(nn, -1); o.pb.assign(nn, 0); o.uv.assign(nn * 3, 0); o.bb.assign(nn, 0);
    for (size_t ci = 0; ci < nChains; ++ci) {
      if ((int)drawn[ci].size() <= j) continue;
      const auto& src = e.slots[concrete[drawn[ci][j]]];
      const auto& toks = chainToks[ci];
      for (int a : toks) {
        o.aatype[a] = src.aatype[a];
        const size_t row = (size_t)a * (size_t)n;
        for (int b : toks) {
          const size_t ab = row + (size_t)b;
          o.bin[ab] = src.bin[ab]; o.pb[ab] = src.pb[ab]; o.bb[ab] = src.bb[ab];
          o.uv[ab * 3 + 0] = src.uv[ab * 3 + 0];
          o.uv[ab * 3 + 1] = src.uv[ab * 3 + 1];
          o.uv[ab * 3 + 2] = src.uv[ab * 3 + 2];
        }
      }
    }
    real.push_back(std::move(o));
  }
  if (padding) { Slot pad; pad.aatype.assign(n, GAP); pad.repeat = padding; real.push_back(std::move(pad)); }
  e.slots = std::move(real);
  e.templates = outSlots;
}

// an entry carrying more template slots than a fold reads (--template-slots), and the draw a measurement takes of them:
// a chain's first four, as inference takes the top four
template <class ExampleT>
inline bool moreThanFourSlots(const ExampleT& e) {
  double k = 0; for (const auto& s : e.slots) k += s.repeat;
  return k > 4;
}

inline std::vector<int> firstFour(int l, int, std::mt19937_64&) {
  std::vector<int> p; for (int i = 0; i < std::min(l, 4); ++i) p.push_back(i); return p;
}
