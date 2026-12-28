// Differential 0-ULP parity, extreme-scale/adversarial boundary, and performance benchmark suite for grad/boltz2crop.h.
#include "boltz2crop.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Verbatim baseline b2crop::{interfaces, entry, dist, crop} from origin/faster (87a8f991) for exact differential verification.
namespace ref_b2crop {

using b2crop::Entry;
using b2crop::Token;

namespace detail {
inline int distanceExponent(double length) {
  if (length >= std::sqrt(std::numeric_limits<double>::min()) &&
      length <= std::sqrt(std::numeric_limits<double>::max()) / 2) return 0;
  int e = 0;
  if (length > 0 && std::isfinite(length)) std::frexp(length, &e);
  return e;
}
inline double squaredDistance(const std::array<double, 3>& p, const std::array<double, 3>& q, int e) {
  double d2 = 0;
  for (int k = 0; k < 3; ++k) {
    double d = p[k] - q[k];
    if (e) d = std::ldexp(d, -e);
    d2 += d * d;
  }
  return d2;
}
}  // namespace detail

inline std::vector<std::pair<int, int>> interfaces(const std::vector<std::array<double, 3>>& x, const std::vector<int>& chain,
                                                   double cutoff = 5.0) {
  if (!(cutoff > 0.0) || !std::isfinite(cutoff)) return {};
  const int e = detail::distanceExponent(cutoff);
  const double radius = e ? std::ldexp(cutoff, -e) : cutoff;
  auto finitePt = [&](const std::array<double, 3>& p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
           std::fabs(p[0] / cutoff) < 1e15 && std::fabs(p[1] / cutoff) < 1e15 && std::fabs(p[2] / cutoff) < 1e15;
  };
  auto cell = [&](double v) { return (int64_t)std::floor(v / cutoff); };
  auto key = [](int64_t a, int64_t b, int64_t c) { return (a & 0x1fffff) | (b & 0x1fffff) << 21 | (c & 0x1fffff) << 42; };
  std::unordered_map<int64_t, std::vector<int>> grid;
  const size_t n = std::min(x.size(), chain.size());
  for (size_t i = 0; i < n; ++i) if (finitePt(x[i])) grid[key(cell(x[i][0]), cell(x[i][1]), cell(x[i][2]))].push_back((int)i);
  std::set<std::pair<int, int>> out;
  for (size_t i = 0; i < n; ++i) {
    if (!finitePt(x[i])) continue;
    const int64_t a = cell(x[i][0]), b = cell(x[i][1]), c = cell(x[i][2]);
    for (int64_t da = -1; da <= 1; ++da) for (int64_t db = -1; db <= 1; ++db) for (int64_t dc = -1; dc <= 1; ++dc) {
      auto it = grid.find(key(a + da, b + db, c + dc));
      if (it == grid.end()) continue;
      for (int j : it->second) {
        if (chain[j] == chain[i]) continue;
        const double d2 = detail::squaredDistance(x[i], x[j], e);
        if (d2 <= radius * radius) out.insert({std::min(chain[i], chain[j]), std::max(chain[i], chain[j])});
      }
    }
  }
  return std::vector<std::pair<int, int>>(out.begin(), out.end());
}

inline Entry entry(int n, int dense, const int* asym, const int* res, const std::vector<int>& center, const std::vector<char>& exists,
                   const std::vector<double>& xt, const std::vector<double>& gm) {
  Entry E;
  std::vector<std::array<double, 3>> x; std::vector<int> ch;
  for (int t = 0; t < n; ++t) {
    Token k{asym[t], res[t], {0, 0, 0}, false, 0};
    const int c = center[t];
    if (c >= 0) { k.c = {xt[c * 3], xt[c * 3 + 1], xt[c * 3 + 2]}; k.resolved = gm[c] > 0; }
    for (int s = 0; s < dense; ++s) {
      const size_t i = (size_t)t * dense + s;
      if (!exists[i]) continue;
      ++k.atoms;
      if (gm[i] > 0) { x.push_back({xt[i * 3], xt[i * 3 + 1], xt[i * 3 + 2]}); ch.push_back(asym[t]); }
    }
    E.tok.push_back(k);
    if (E.chains.empty() || std::find(E.chains.begin(), E.chains.end(), asym[t]) == E.chains.end()) E.chains.push_back(asym[t]);
  }
  E.ifaces = interfaces(x, ch);
  return E;
}

inline double dist(const std::array<double, 3>& p, const std::array<double, 3>& q) {
  double largest = 0;
  for (int k = 0; k < 3; ++k) largest = std::max(largest, std::fabs(p[k] - q[k]));
  const int e = detail::distanceExponent(largest);
  const double d = std::sqrt(detail::squaredDistance(p, q, e));
  return e ? std::ldexp(d, e) : d;
}

inline std::vector<int> crop(const Entry& E,
                             int maxTokens, int maxAtoms, const std::function<int(int)>& draw, int chain = -1,
                             std::pair<int, int> iface = {-1, -1}, int minNeighbourhood = 0, int maxNeighbourhood = 40) {
  const auto& tok = E.tok; const auto& chains = E.chains; const auto& ifaces = E.ifaces;
  std::vector<int> sizes; for (int s = minNeighbourhood; s <= maxNeighbourhood; s += 2) sizes.push_back(s);
  if (sizes.empty()) throw std::invalid_argument("Empty neighbourhood size range");
  const int neighbourhood = sizes[draw((int)sizes.size())];
  std::vector<int> valid; for (int t = 0; t < (int)tok.size(); ++t) if (tok[t].resolved) valid.push_back(t);
  if (valid.empty()) throw std::runtime_error("No valid tokens in structure");
  auto pickFrom = [&](const std::vector<int>& from) { return from[draw((int)from.size())]; };
  auto ofChain = [&](int c) { std::vector<int> o; for (int t : valid) if (tok[t].asym == c) o.push_back(t); return o; };
  auto pickChain = [&](int c) { auto o = ofChain(c); return pickFrom(o.empty() ? valid : o); };
  auto pickInterface = [&](std::pair<int, int> f) {
    auto a = ofChain(f.first), b = ofChain(f.second);
    if (!a.empty() && b.empty()) return pickFrom(a);
    if (a.empty() && !b.empty()) return pickFrom(b);
    if (a.empty() && b.empty()) return pickFrom(valid);
    double cut = 15.0;
    bool any = false; for (int s : a) for (int t : b) any = any || dist(tok[s].c, tok[t].c) < cut;
    if (!any) cut = 20.0;
    std::vector<int> cand;
    for (int s : a) { bool hit = false; for (int t : b) hit = hit || dist(tok[s].c, tok[t].c) < cut; if (hit) cand.push_back(s); }
    for (int t : b) { bool hit = false; for (int s : a) hit = hit || dist(tok[s].c, tok[t].c) < cut; if (hit) cand.push_back(t); }
    if (cand.empty()) {
      double nearest = dist(tok[a.front()].c, tok[b.front()].c);
      for (int s : a) for (int t : b) nearest = std::min(nearest, dist(tok[s].c, tok[t].c));
      throw std::runtime_error("No centre pair < 20 A for interface " + std::to_string(f.first) + "-" + std::to_string(f.second)
                               + " (resolved centres " + std::to_string(a.size()) + "/" + std::to_string(b.size())
                               + ", nearest " + std::to_string(nearest) + " A)");
    }
    return pickFrom(cand);
  };
  int query;
  if (chain >= 0) query = pickChain(chain);
  else if (iface.first >= 0) query = pickInterface(iface);
  else if (!ifaces.empty()) query = pickInterface(ifaces[draw((int)ifaces.size())]);
  else if (!chains.empty()) query = pickChain(chains[draw((int)chains.size())]);
  else query = pickFrom(valid);
  std::vector<std::pair<double, int>> order;
  for (int t : valid) {
    const double d = dist(tok[t].c, tok[query].c);
    if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
    order.push_back({d, t});
  }
  std::stable_sort(order.begin(), order.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
  std::map<int, std::vector<int>> byChain; for (int t = 0; t < (int)tok.size(); ++t) byChain[tok[t].asym].push_back(t);
  std::set<int> cropped; long atoms = 0;
  for (const auto& [d, t] : order) {
    (void)d;
    const std::vector<int>& ct = byChain[tok[t].asym];
    std::vector<int> fresh;
    if ((int)ct.size() <= neighbourhood) fresh = ct;
    else {
      const int r = tok[t].res;
      std::vector<int> window; for (int u : ct) if (tok[u].res >= r - neighbourhood && tok[u].res <= r + neighbourhood) window.push_back(u);
      const int target = std::min(neighbourhood, (int)window.size());
      int lo = r, hi = r;
      auto within = [&] { std::vector<int> o; for (int u : window) if (tok[u].res >= lo && tok[u].res <= hi) o.push_back(u); return o; };
      fresh = within();
      while ((int)fresh.size() < target) { --lo; ++hi; fresh = within(); }
    }
    std::vector<int> add; for (int u : fresh) if (!cropped.count(u)) add.push_back(u);
    long more = 0; for (int u : add) more += tok[u].atoms;
    if ((int)add.size() > maxTokens - (int)cropped.size() || (maxAtoms > 0 && atoms + more > maxAtoms)) break;
    cropped.insert(add.begin(), add.end()); atoms += more;
  }
  return std::vector<int>(cropped.begin(), cropped.end());
}

}  // namespace ref_b2crop

struct LoggedDraw {
  std::mt19937_64 rng;
  std::vector<int> args;
  explicit LoggedDraw(uint64_t seed) : rng(seed) {}
  std::function<int(int)> fn() {
    return [this](int n) -> int {
      args.push_back(n);
      if (n <= 1) return 0;
      std::uniform_int_distribution<int> d(0, n - 1);
      return d(rng);
    };
  }
};

static void assertB2CropParity(const char* label, const b2crop::Entry& E, int maxTokens, int maxAtoms, uint64_t seed,
                               int chain = -1, std::pair<int, int> iface = {-1, -1},
                               int minN = 0, int maxN = 40) {
  LoggedDraw dRef(seed), dNew(seed);
  bool threwRef = false, threwNew = false;
  std::string errRef, errNew;
  std::vector<int> kRef, kNew;

  try {
    kRef = ref_b2crop::crop(E, maxTokens, maxAtoms, dRef.fn(), chain, iface, minN, maxN);
  } catch (const std::exception& ex) {
    threwRef = true;
    errRef = ex.what();
  }
  try {
    kNew = b2crop::crop(E, maxTokens, maxAtoms, dNew.fn(), chain, iface, minN, maxN);
  } catch (const std::exception& ex) {
    threwNew = true;
    errNew = ex.what();
  }

  if (threwRef != threwNew) {
    std::fprintf(stderr, "FAIL %s: throw mismatch ref=%d (%s) vs new=%d (%s)\n",
                 label, (int)threwRef, errRef.c_str(), (int)threwNew, errNew.c_str());
    std::exit(1);
  }
  if (dRef.args != dNew.args) {
    std::fprintf(stderr, "FAIL %s: RNG draw call sequence mismatch (sizes %zu vs %zu)\n",
                 label, dRef.args.size(), dNew.args.size());
    std::exit(1);
  }
  if (!threwRef && kRef != kNew) {
    std::fprintf(stderr, "FAIL %s: kept tokens mismatch (sizes %zu vs %zu)\n",
                 label, kRef.size(), kNew.size());
    std::exit(1);
  }
}

static b2crop::Entry buildSyntheticB2Entry(uint64_t seed, int nChains, int resPerChain, int nLigands, int ligAtoms,
                                           bool nonMonotonicRes = false) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  const int dense = 8;
  std::vector<int> asym, res, center;
  std::vector<char> exists;
  std::vector<double> xt, gm;

  auto appendTok = [&](int ch, int ri, double x, double y, double z, bool resCenter, int nAt) {
    const int t = (int)asym.size();
    asym.push_back(ch);
    res.push_back(ri);
    center.push_back(nAt > 0 ? t * dense : -1);
    exists.resize((size_t)(t + 1) * dense, 0);
    xt.resize((size_t)(t + 1) * dense * 3, 0.0);
    gm.resize((size_t)(t + 1) * dense, 0.0);
    for (int s = 0; s < std::min(nAt, dense); ++s) {
      const size_t sl = (size_t)t * dense + (size_t)s;
      exists[sl] = 1;
      xt[sl * 3 + 0] = x + 1.1 * std::cos(s * 0.9);
      xt[sl * 3 + 1] = y + 1.1 * std::sin(s * 0.9);
      xt[sl * 3 + 2] = z + 0.35 * s;
      gm[sl] = (s == 0) ? (resCenter ? 1.0 : 0.0) : ((U(rng) > 0.08) ? 1.0 : 0.0);
    }
  };

  for (int c = 0; c < nChains; ++c) {
    const double cx = (c % 3) * 11.5;
    const double cy = ((c / 3) % 3) * 11.5;
    const double cz = (c / 9) * 11.5;
    const int chId = c * 7 + 2;
    std::vector<int> rOrder((size_t)resPerChain);
    for (int r = 0; r < resPerChain; ++r) {
      // Include occasional residue numbering gaps (insertion/deletion segments).
      rOrder[(size_t)r] = r + (r / 17) * 5;
    }
    if (nonMonotonicRes) std::shuffle(rOrder.begin(), rOrder.end(), rng);
    for (int r = 0; r < resPerChain; ++r) {
      const double ang = 0.38 * r;
      const double px = cx + 8.5 * std::cos(ang) + 0.4 * N(rng);
      const double py = cy + 8.5 * std::sin(ang) + 0.4 * N(rng);
      const double pz = cz + 0.42 * r + 0.4 * N(rng);
      appendTok(chId, rOrder[(size_t)r], px, py, pz, U(rng) > 0.06, 5 + (r % 4));
    }
  }
  for (int l = 0; l < nLigands; ++l) {
    const int chId = 500 + l;
    const double lx = (l % 3) * 10.5 + 2.0, ly = ((l / 3) % 3) * 10.5 + 2.0, lz = 5.0;
    // All atoms of a ligand residue share res_idx == 0 in Boltz-2's tokenizer!
    for (int a = 0; a < ligAtoms; ++a) {
      appendTok(chId, 0, lx + 1.4 * std::cos(a), ly + 1.4 * std::sin(a), lz + 0.25 * a, U(rng) > 0.05, 1);
    }
  }

  const auto eRef = ref_b2crop::entry((int)asym.size(), dense, asym.data(), res.data(), center, exists, xt, gm);
  const auto eNew = b2crop::entry((int)asym.size(), dense, asym.data(), res.data(), center, exists, xt, gm);
  assert(eRef.chains == eNew.chains);
  if (eRef.ifaces != eNew.ifaces) {
    std::fprintf(stderr, "FAIL b2crop::entry interfaces mismatch (sizes %zu vs %zu)\n",
                 eRef.ifaces.size(), eNew.ifaces.size());
    std::exit(1);
  }
  assert(eRef.tok.size() == eNew.tok.size());
  for (size_t i = 0; i < eRef.tok.size(); ++i) {
    if (eRef.tok[i].asym != eNew.tok[i].asym || eRef.tok[i].res != eNew.tok[i].res ||
        eRef.tok[i].c != eNew.tok[i].c || eRef.tok[i].resolved != eNew.tok[i].resolved ||
        eRef.tok[i].atoms != eNew.tok[i].atoms) {
      std::fprintf(stderr, "FAIL b2crop::entry token %zu mismatch\n", i);
      std::exit(1);
    }
  }
  return eNew;
}

int main(int argc, char** argv) {
  {
    b2crop::Entry e;
    assertB2CropParity("empty_entry", e, 2, 0, 9);
    e.tok = {{7, 0, {0., 0., 0.}, true, 1}};
    e.chains = {7};
    assertB2CropParity("one_token_chain", e, 1, 0, 10);
    assertB2CropParity("missing_interface_side", e, 1, 0, 11, -1, {2, 7});
    e.tok.push_back({9, 0, {1., 0., 0.}, true, 1});
    e.tok.push_back({3, 0, {-1., 0., 0.}, true, 1});
    e.tok.push_back({1, 0, {0., 1., 0.}, true, 1});
    e.chains = {7, 9, 3, 1};
    assertB2CropParity("no_interface_draws", e, 2, 0, 12);
    assertB2CropParity("distance_tie_at_limit", e, 2, 0, 13, 7, {-1, -1}, 0, 0);
  }
  {
    // Exercise sparse indexing and two growths with 49 groups of 41 and one of 40.
    std::vector<std::array<double, 3>> points;
    std::vector<int> chains;
    for (int i = 0; i < 2049; ++i) {
      points.push_back({16.0 * (i / 41), 0.0, 0.0});
      chains.push_back(2048 - i);
    }
    const auto expected = ref_b2crop::interfaces(points, chains, 5.0);
    const auto actual = b2crop::interfaces(points, chains, 5.0);
    if (expected.size() != 40960 || actual != expected) {
      std::fprintf(stderr, "FAIL sparse chain pair growth or ordering\n");
      return 1;
    }
  }
  std::printf("Running adversarial, extreme-scale, and boundary tests for boltz2crop.h...\n");

  // 1. 15 A -> 20 A fallback and > 20 A interface error parity, including large (> 2048 pair) voxel path.
  {
    b2crop::Entry E18;
    for (int i = 0; i < 60; ++i) {
      E18.tok.push_back({0, i, {(double)i * 3.8, 0.0, 0.0}, true, 5});
      E18.tok.push_back({1, i, {(double)i * 3.8, 17.5, 0.0}, true, 5});  // 15 < 17.5 < 20 A
    }
    E18.chains = {0, 1};
    E18.ifaces = {{0, 1}};
    for (int seed = 0; seed < 20; ++seed) {
      assertB2CropParity("iface_15_to_20_fallback_large", E18, 48, 400, 100 + (uint64_t)seed, -1, {0, 1});
    }

    b2crop::Entry E25 = E18;
    for (auto& t : E25.tok) if (t.asym == 1) t.c[1] = 25.0;  // > 20 A -> must throw exact error
    assertB2CropParity("iface_gt_20_throws", E25, 48, 400, 200, -1, {0, 1});
  }

  // 2. INT_MAX / INT_MIN asym & res values, neighbourhood == 0 (multi-atom ligand sharing res), negative neighbourhood, exact distance ties.
  {
    b2crop::Entry E;
    E.tok = {
        {INT_MIN, INT_MIN + 10, {2.0, 0.0, 0.0}, true, 2},
        {INT_MIN, INT_MIN + 10, {2.5, 0.0, 0.0}, false, 1},
        {INT_MAX, INT_MAX - 10, {0.0, 2.0, 0.0}, true, 3},
        {INT_MAX, INT_MAX - 9,  {0.0, 0.0, 0.0}, true, 2},
    };
    E.chains = {INT_MIN, INT_MAX};
    E.ifaces = {{INT_MIN, INT_MAX}};
    assertB2CropParity("intmin_intmax_n0", E, 3, 20, 333, -1, {INT_MIN, INT_MAX}, 0, 0);
    assertB2CropParity("intmin_intmax_n4", E, 4, 20, 334, -1, {INT_MIN, INT_MAX}, 2, 6);
    assertB2CropParity("negative_neighbourhood", E, 4, 20, 335, -1, {-1, -1}, -6, -2);
  }

  std::printf("Running 400 randomized multi-chain + multi-atom ligand differential tests (monotonic & shuffled res)...\n");
  for (int i = 0; i < 200; ++i) {
    const int nCh = 1 + (i % 8);
    const int resPerCh = 16 + ((i * 17) % 120);
    const int nLig = i % 5;
    const int ligAt = 8 + (i % 16);
    const bool shuf = (i % 4 == 1);
    auto E = buildSyntheticB2Entry(20000 + (uint64_t)i, nCh, resPerCh, nLig, ligAt, shuf);
    const int maxTok = 64 + (i % 5) * 64;
    const int maxAt = (i % 3 == 0) ? 0 : maxTok * 7;
    assertB2CropParity("fuzz_auto", E, maxTok, maxAt, 70000 + (uint64_t)i);
    const int pickCh = E.chains[(size_t)(i % E.chains.size())];
    assertB2CropParity("fuzz_chain", E, maxTok, maxAt, 80000 + (uint64_t)i, pickCh, {-1, -1}, 0, (i % 2 == 0) ? 0 : 40);
  }

  std::printf("\nAll 0-ULP differential parity tests PASSED!\n\n");
  if (argc > 1 && std::strcmp(argv[1], "--skip-bench") == 0) return 0;

  struct BenchCfg {
    const char* label;
    int nChains;
    int resPerChain;
    int nLig;
    int cropTok;
    int cropReps;
  };
  const BenchCfg benches[] = {
      {"Tetramer 4x384t + 4 ligands (1592t, ~12.6k atoms -> 384t)", 4, 384, 4, 384, 100},
      {"Octamer 8x512t + 6 ligands (4180t, ~33.1k atoms -> 512t)", 8, 512, 6, 512, 40},
      {"12-mer 12x640t + 8 ligands (7792t, ~61.7k atoms -> 768t)", 12, 640, 8, 768, 20},
  };

  std::printf("=== Boltz-2 Entry + Interfaces + Crop Benchmark (b2crop::entry & b2crop::crop) ===\n");
  std::printf("%-64s | %10s | %10s | %8s\n", "Stage & Workload", "Ref (ms)", "Opt (ms)", "Speedup");
  std::printf("-----------------------------------------------------------------+------------+------------+---------\n");

  for (const auto& b : benches) {
    // Prepare raw atom arrays to benchmark b2crop::interfaces() and b2crop::crop() separately.
    std::mt19937_64 rng(4242);
    std::normal_distribution<double> N(0.0, 1.0);
    const int dense = 8;
    std::vector<int> asym, res, center;
    std::vector<char> exists;
    std::vector<double> xt, gm;
    for (int c = 0; c < b.nChains; ++c) {
      const double cx = (c % 3) * 11.5, cy = ((c / 3) % 3) * 11.5, cz = (c / 9) * 11.5;
      for (int r = 0; r < b.resPerChain; ++r) {
        const int t = (int)asym.size();
        asym.push_back(c);
        res.push_back(r);
        center.push_back(t * dense);
        exists.resize((size_t)(t + 1) * dense, 0);
        xt.resize((size_t)(t + 1) * dense * 3, 0.0);
        gm.resize((size_t)(t + 1) * dense, 0.0);
        const double px = cx + 8.5 * std::cos(0.38 * r) + 0.3 * N(rng);
        const double py = cy + 8.5 * std::sin(0.38 * r) + 0.3 * N(rng);
        const double pz = cz + 0.42 * r + 0.3 * N(rng);
        for (int s = 0; s < 7; ++s) {
          const size_t sl = (size_t)t * dense + (size_t)s;
          exists[sl] = 1;
          xt[sl * 3 + 0] = px + 1.1 * std::cos(s);
          xt[sl * 3 + 1] = py + 1.1 * std::sin(s);
          xt[sl * 3 + 2] = pz + 0.3 * s;
          gm[sl] = 1.0;
        }
      }
    }
    for (int l = 0; l < b.nLig; ++l) {
      for (int a = 0; a < 14; ++a) {
        const int t = (int)asym.size();
        asym.push_back(100 + l);
        res.push_back(0);
        center.push_back(t * dense);
        exists.resize((size_t)(t + 1) * dense, 0);
        xt.resize((size_t)(t + 1) * dense * 3, 0.0);
        gm.resize((size_t)(t + 1) * dense, 0.0);
        const size_t sl = (size_t)t * dense;
        exists[sl] = 1;
        xt[sl * 3 + 0] = (l % 3) * 10.5 + 1.3 * std::cos(a);
        xt[sl * 3 + 1] = ((l / 3) % 3) * 10.5 + 1.3 * std::sin(a);
        xt[sl * 3 + 2] = 5.0 + 0.25 * a;
        gm[sl] = 1.0;
      }
    }

    double bestEntryRef = 1e18, bestEntryOpt = 1e18;
    b2crop::Entry E;
    size_t sink = 0;
    const int entryReps = std::max(5, b.cropReps / 5);
    for (int tr = 0; tr < 3; ++tr) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < entryReps; ++r) {
        auto er = ref_b2crop::entry((int)asym.size(), dense, asym.data(), res.data(), center, exists, xt, gm);
        sink += er.ifaces.size();
      }
      bestEntryRef = std::min(bestEntryRef, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / entryReps);

      const auto t1 = std::chrono::steady_clock::now();
      for (int r = 0; r < entryReps; ++r) {
        E = b2crop::entry((int)asym.size(), dense, asym.data(), res.data(), center, exists, xt, gm);
        sink += E.ifaces.size();
      }
      bestEntryOpt = std::min(bestEntryOpt, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / entryReps);
    }
    std::string eLbl = std::string("entry+interfaces: ") + b.label;
    std::printf("%-64.64s | %10.3f | %10.3f | %7.2fx\n", eLbl.c_str(), bestEntryRef, bestEntryOpt, bestEntryRef / bestEntryOpt);

    assertB2CropParity(b.label, E, b.cropTok, b.cropTok * 8, 999);
    double bestCropRef = 1e18, bestCropOpt = 1e18;
    for (int tr = 0; tr < 3; ++tr) {
      {
        LoggedDraw ld(54321);
        auto fn = ld.fn();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < b.cropReps; ++r) {
          auto k = ref_b2crop::crop(E, b.cropTok, b.cropTok * 8, fn);
          sink += k.size();
        }
        bestCropRef = std::min(bestCropRef, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / b.cropReps);
      }
      {
        LoggedDraw ld(54321);
        auto fn = ld.fn();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < b.cropReps; ++r) {
          auto k = b2crop::crop(E, b.cropTok, b.cropTok * 8, fn);
          sink += k.size();
        }
        bestCropOpt = std::min(bestCropOpt, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / b.cropReps);
      }
    }
    if (sink == 987654321ull) std::puts("");
    std::string cLbl = std::string("crop: ") + b.label;
    std::printf("%-64.64s | %10.3f | %10.3f | %7.2fx\n", cLbl.c_str(), bestCropRef, bestCropOpt, bestCropRef / bestCropOpt);
  }
  return 0;
}
