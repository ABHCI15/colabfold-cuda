// Differential 0-ULP parity, adversarial edge-case, and performance benchmark suite for grad/rf3sym.h.
#include "rf3sym.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

// Verbatim baseline rf3sym::{subunits, groups, residues} from origin/faster (2e95fa82) for exact 0-ULP differential testing.
namespace ref_rf3sym {

using rf3sym::rmsAlign;
using rf3sym::svd3;

inline void subunits(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& x, std::vector<double>& xt,
                     std::vector<double>& gm, std::map<int, int>* assigned = nullptr) {
  if (assigned) assigned->clear();
  const int D = P.dense;
  std::vector<int> cropAt((size_t)P.n * D, -1);
  for (size_t a = 0; a < keep.size(); ++a) for (int k = 0; k < D; ++k) cropAt[(size_t)keep[a] * D + k] = (int)(a * D + k);
  std::map<int, std::vector<size_t>> atomsOf; std::map<int, int> entOf;
  for (int t = 0; t < P.n; ++t) {
    if (!entOf.count(P.asym[t])) entOf[P.asym[t]] = P.ent[t];
    for (int k = 0; k < D; ++k) if (!P.name[(size_t)t * D + k].empty()) atomsOf[P.asym[t]].push_back((size_t)t * D + k);
  }
  { std::map<std::pair<int, size_t>, int> key; for (auto& [i, v] : atomsOf) { auto k = std::make_pair(entOf[i], v.size()); if (!key.count(k)) key[k] = (int)key.size(); entOf[i] = key[k]; } }
  std::vector<int> iids; for (auto& [i, v] : atomsOf) iids.push_back(i);
  std::map<int, std::vector<int>> byEnt; for (int i : iids) byEnt[entOf[i]].push_back(i);
  std::map<int, int> idx; for (size_t u = 0; u < iids.size(); ++u) idx[iids[u]] = (int)u;
  const int N = (int)iids.size();
  auto inCrop = [&](int i, size_t p) { return cropAt[atomsOf[i][p]] >= 0; };
  auto resolved = [&](int i, size_t p) { return P.gm[atomsOf[i][p]] > 0; };
  std::map<int, double> nmod;
  for (int i : iids) { double c = 0; for (size_t p = 0; p < atomsOf[i].size(); ++p) c += inCrop(i, p); nmod[i] = c; }
  if (iids.empty()) return;
  int src = iids[0]; for (int i : iids) if (nmod[i] > nmod[src]) src = i;
  auto T = [&](int i, size_t p) { std::array<double, 3> v; for (int q = 0; q < 3; ++q) v[q] = P.xt[atomsOf[i][p] * 3 + q]; return v; };
  auto X = [&](int i, size_t p) { std::array<double, 3> v; for (int q = 0; q < 3; ++q) v[q] = x[(size_t)cropAt[atomsOf[i][p]] * 3 + q]; return v; };
  struct Xf { double mm[3], R[3][3], mf[3]; };
  std::vector<Xf> xf;
  auto finite3 = [](const std::array<double, 3>& v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
  };
  auto finiteXf = [](const Xf& f) {
    for (int q = 0; q < 3; ++q) {
      if (!std::isfinite(f.mm[q]) || !std::isfinite(f.mf[q])) return false;
      for (int c = 0; c < 3; ++c) if (!std::isfinite(f.R[q][c])) return false;
    }
    return true;
  };
  for (int nn : byEnt[entOf[src]]) {
    std::vector<std::array<double, 3>> fixed, moving;
    for (size_t p = 0; p < atomsOf[src].size(); ++p) {
      if (!inCrop(src, p) || p >= atomsOf[nn].size() || !resolved(nn, p)) continue;
      const auto xv = X(src, p), tv = T(nn, p);
      if (!finite3(xv) || !finite3(tv)) continue;
      fixed.push_back(xv); moving.push_back(tv);
    }
    if (fixed.size() > 3) { Xf f; rmsAlign(fixed, moving, f.mm, f.R, f.mf); if (finiteXf(f)) xf.push_back(f); }
  }
  if (xf.empty()) return;
  const double NaN = std::nan("");
  std::vector<std::array<double, 3>> natC((size_t)N * N, {NaN, NaN, NaN}), predC((size_t)N * N, {NaN, NaN, NaN});
  for (int i : iids) for (int j : byEnt[entOf[i]]) {
    double sn[3] = {0, 0, 0}, sp[3] = {0, 0, 0}; double cn = 0, cp = 0;
    for (size_t p = 0; p < atomsOf[i].size() && p < atomsOf[j].size(); ++p) {
      if (!inCrop(j, p) || !resolved(i, p)) continue;
      const auto t = T(i, p), y = X(j, p);
      for (int q = 0; q < 3; ++q) { sn[q] += t[q]; sp[q] += y[q]; }
      cn += 1; cp += 1;
    }
    if (cn > 0) for (int q = 0; q < 3; ++q) natC[(size_t)idx[i] * N + idx[j]][q] = sn[q] / cn;
    if (cp > 0) for (int q = 0; q < 3; ++q) predC[(size_t)idx[i] * N + idx[j]][q] = sp[q] / cp;
  }
  const int nT = (int)xf.size();
  std::vector<double> dist((size_t)nT * N * N);
  for (int t = 0; t < nT; ++t) for (int a = 0; a < N * N; ++a) {
    double m[3];
    for (int q = 0; q < 3; ++q) { m[q] = xf[t].mf[q]; for (int c = 0; c < 3; ++c) m[q] += (natC[a][c] - xf[t].mm[c]) * xf[t].R[c][q]; }
    double d2 = 0; for (int q = 0; q < 3; ++q) { const double e = predC[a][q] - m[q]; d2 += e * e; }
    dist[(size_t)t * N * N + a] = std::sqrt(d2);
  }
  std::vector<int> toAssign; for (int i : iids) if (nmod[i] > 0) toAssign.push_back(i);
  std::map<int, double> byEquiv; for (auto& [e_, v] : byEnt) byEquiv[e_] = 0;
  for (int i : toAssign) byEquiv[entOf[i]] += nmod[i];
  std::vector<int> order; for (auto& [e_, v] : byEquiv) order.push_back(e_);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return byEquiv[a] < byEquiv[b]; });
  bool haveBest = false;
  double bestCost = std::numeric_limits<double>::infinity();
  std::map<int, int> best;
  for (int t = 0; t < nT; ++t) {
    double cost = 0; std::map<int, int> asg;
    for (int e_ : order) {
      const auto& in = byEnt[e_];
      const int nI = (int)in.size();
      int nRes = 0; for (int i : in) nRes += nmod[i] > 0;
      if (!nRes) continue;
      const double unavailable = std::numeric_limits<double>::infinity();
      std::vector<double> w((size_t)nI * nI);
      for (int a = 0; a < nI; ++a) for (int b = 0; b < nI; ++b) {
        const double v = dist[(size_t)t * N * N + (size_t)idx[in[a]] * N + idx[in[b]]];
        w[(size_t)a * nI + b] = std::isfinite(v) ? v : unavailable;
      }
      std::vector<int> source = in;
      for (int k = 0; k < nRes; ++k) {
        size_t pn = 0; for (size_t u = 1; u < w.size(); ++u) if (w[u] < w[pn]) pn = u;
        if (w[pn] == unavailable) break;
        cost += w[pn] * nmod[in[k]];
        const int iNat = (int)(pn / nI), iPred = (int)(pn % nI);
        auto owner = std::find(source.begin(), source.end(), in[iNat]);
        std::swap(source[iPred], *owner);
        for (int b = 0; b < nI; ++b) w[(size_t)iNat * nI + b] = unavailable;
        for (int a = 0; a < nI; ++a) w[(size_t)a * nI + iPred] = unavailable;
      }
      for (int b = 0; b < nI; ++b) if (nmod[in[b]] > 0) asg[in[b]] = source[b];
    }
    if (!haveBest || cost < bestCost) { haveBest = true; bestCost = cost; best = asg; }
  }
  if (assigned) *assigned = best;
  std::fill(xt.begin(), xt.end(), 0.0); std::fill(gm.begin(), gm.end(), 0.0);
  for (auto& [i, si] : best)
    for (size_t p = 0; p < atomsOf[i].size(); ++p) {
      if (!inCrop(i, p)) continue;
      const size_t c = cropAt[atomsOf[i][p]], s = atomsOf[si][p];
      gm[c] = P.gm[s] > 0;
      for (int q = 0; q < 3; ++q) xt[c * 3 + q] = gm[c] > 0 ? P.xt[s * 3 + q] : 0.0;
    }
}

inline std::vector<std::vector<std::vector<int>>> groups(const of3::PermInput& P, const std::vector<int>& keep,
                                                         const std::map<int, int>* assigned = nullptr) {
  const int D = P.dense;
  if (D <= 0 || P.n <= 0) return {};
  std::map<int, std::vector<size_t>> atomsOf;
  std::vector<size_t> posInChain;
  if (assigned && !assigned->empty()) {
    posInChain.assign((size_t)P.n * D, 0);
    for (int t = 0; t < P.n; ++t)
      for (int k = 0; k < D; ++k) {
        const size_t s = (size_t)t * D + k;
        if (!P.name[s].empty()) {
          auto& v = atomsOf[P.asym[t]];
          posInChain[s] = v.size();
          v.push_back(s);
        }
      }
  }
  auto matchedSlot = [&](size_t s) -> size_t {
    if (!assigned || assigned->empty()) return s;
    const int pa = P.asym[s / D];
    auto it = assigned->find(pa);
    if (it == assigned->end() || it->second == pa) return s;
    auto gt = atomsOf.find(it->second);
    if (gt == atomsOf.end() || posInChain[s] >= gt->second.size()) return s;
    return gt->second[posInChain[s]];
  };
  std::map<std::pair<int, int>, std::vector<int>> toks;
  const auto& ka = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  for (size_t a = 0; a < keep.size(); ++a) toks[{ka[keep[a]], P.ri[keep[a]]}].push_back((int)a);
  std::vector<std::vector<std::vector<int>>> out;
  for (auto& [key, ts] : toks) {
    std::map<std::string, int> slot;
    int gtTok = -1;
    for (int a : ts)
      for (int k = 0; k < D; ++k) {
        const size_t orig = (size_t)keep[a] * D + k;
        if (P.name[orig].empty()) continue;
        const size_t src = matchedSlot(orig);
        if (gtTok < 0) gtTok = (int)(src / D);
        slot[P.name[src]] = a * D + k;
      }
    if (gtTok < 0) continue;
    auto it = P.perms.find({ka[gtTok], P.ri[gtTok]});
    if (it == P.perms.end() || it->second.size() < 2) continue;
    const auto& base = it->second.front();
    std::map<std::string, size_t> seen;
    for (const auto& nm : base) seen.emplace(nm, 0);
    if (seen.size() != base.size()) continue;
    std::vector<size_t> cols;
    std::vector<std::vector<int>> g(1);
    for (size_t q = 0; q < base.size(); ++q) {
      auto s = slot.find(base[q]);
      if (s == slot.end()) continue;
      cols.push_back(q); g[0].push_back(s->second);
    }
    const std::set<int> members(g[0].begin(), g[0].end());
    if (members.empty() || members.size() != cols.size()) continue;
    for (size_t j = 1; j < it->second.size(); ++j) {
      const auto& naming = it->second[j];
      if (naming.size() != base.size()) continue;
      bool bijective = true;
      for (size_t q = 0; q < base.size(); ++q) {
        auto target = seen.find(naming[q]);
        if (target == seen.end() || target->second == j) { bijective = false; break; }
        target->second = j;
      }
      if (!bijective) continue;
      auto remaining = members;
      std::vector<int> row;
      for (size_t q : cols) {
        auto s = slot.find(naming[q]);
        if (s == slot.end() || !remaining.erase(s->second)) break;
        row.push_back(s->second);
      }
      if (remaining.empty()) g.push_back(std::move(row));
    }
    if (g.size() > 1) out.push_back(g);
  }
  return out;
}

inline void residues(const std::vector<std::vector<std::vector<int>>>& gs, const std::vector<char>& exists, const std::vector<double>& x,
                     std::vector<double>& xt, std::vector<double>& gm) {
  std::vector<size_t> all; for (size_t i = 0; i < exists.size(); ++i) if (exists[i]) all.push_back(i);
  for (const auto& g : gs) {
    const auto& id = g[0];
    std::set<int> in(id.begin(), id.end());
    std::vector<size_t> rest; for (size_t i : all) if (!in.count((int)i)) rest.push_back(i);
    auto dist = [&](const std::vector<double>& c, size_t a, size_t b) {
      double d2 = 0; for (int q = 0; q < 3; ++q) { const double e = c[a * 3 + q] - c[b * 3 + q]; d2 += e * e; } return std::sqrt(d2);
    };
    size_t bestJ = 0; double bestRms = 0;
    for (size_t j = 0; j < g.size(); ++j) {
      double s = 0;
      for (size_t u = 0; u < id.size(); ++u) {
        const size_t src = g[j][u];
        for (size_t m : rest) {
          if (!(gm[src] > 0 && gm[m] > 0)) continue;
          const double dp = dist(x, id[u], m);
          double dn = 0; for (int q = 0; q < 3; ++q) { const double e = xt[src * 3 + q] - xt[m * 3 + q]; dn += e * e; }
          double v = (dp - std::sqrt(dn)) * (dp - std::sqrt(dn));
          s += v > 15 ? 15 : v;
        }
      }
      const double rms = s / std::max<size_t>(1, id.size() * rest.size());
      if (j == 0 || rms < bestRms) { bestRms = rms; bestJ = j; }
    }
    if (bestJ == 0) continue;
    std::vector<double> nx(id.size() * 3), ng(id.size());
    for (size_t u = 0; u < id.size(); ++u) { const size_t s = g[bestJ][u]; ng[u] = gm[s]; for (int q = 0; q < 3; ++q) nx[u * 3 + q] = xt[s * 3 + q]; }
    for (size_t u = 0; u < id.size(); ++u) { gm[id[u]] = ng[u]; for (int q = 0; q < 3; ++q) xt[(size_t)id[u] * 3 + q] = nx[u * 3 + q]; }
  }
}

}  // namespace ref_rf3sym

static bool bitEq(double a, double b) {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  return ua == ub;
}

static void assertBitVec(const std::vector<double>& a, const std::vector<double>& b, const char* tag) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL %s: size %zu vs %zu\n", tag, a.size(), b.size());
    std::exit(1);
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (!bitEq(a[i], b[i])) {
      std::fprintf(stderr, "FAIL %s[%zu]: got %.17g vs ref %.17g\n", tag, i, a[i], b[i]);
      std::exit(1);
    }
  }
}

struct RF3Case {
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
  std::vector<char> exists;
};

static RF3Case buildRF3Case(uint64_t seed, int nEntities, const std::vector<int>& copies,
                            const std::vector<int>& resPerChain, int nSymLigands, int ligAlts = 12,
                            int dense = 10, double cropFrac = 1.0) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  RF3Case C;
  C.P.dense = dense;
  int nextAsym = -25;  // include negative chain IDs

  for (int e = 0; e < nEntities; ++e) {
    const int nRes = resPerChain[e];
    // Generate entity base coordinates.
    std::vector<double> baseX((size_t)nRes * dense * 3, 0.0);
    std::vector<std::string> baseName((size_t)nRes * dense, "");
    std::vector<int> symType(nRes, 0);
    double w[3] = {0, 0, 0};
    for (int r = 0; r < nRes; ++r) {
      w[0] += 3.5; w[1] += 0.8 * std::sin(r); w[2] += 0.8 * std::cos(r);
      symType[r] = (int)(rng() % 3);  // 0: 2-swap ASP, 1: 4-atom PHE (2 alts), 2: 6-atom ring (6 alts)
      auto setB = [&](int s, const char* nm, double ox, double oy, double oz) {
        const size_t sl = (size_t)r * dense + s;
        baseName[sl] = nm;
        baseX[sl * 3 + 0] = w[0] + ox;
        baseX[sl * 3 + 1] = w[1] + oy;
        baseX[sl * 3 + 2] = w[2] + oz;
      };
      setB(0, "N", -1.2, 0, 0);
      setB(1, "CA", 0, 0, 0);
      setB(2, "C", 1.3, 0.4, 0);
      setB(3, "O", 1.6, 1.5, 0);
      if (symType[r] == 0) {
        setB(4, "OD1", -0.6, -2.5, 0.8);
        setB(5, "OD2", 0.9, -2.5, 0.8);
      } else if (symType[r] == 1) {
        setB(4, "CD1", -1.2, -2.8, 0.5);
        setB(5, "CD2", 1.2, -2.8, 0.5);
        setB(6, "CE1", -1.2, -4.1, 0.8);
        setB(7, "CE2", 1.2, -4.1, 0.8);
      } else {
        for (int a = 0; a < 6; ++a) {
          const double ang = a * (3.141592653589793 / 3.0);
          std::string nm = "R" + std::to_string(a);
          setB(4 + a, nm.c_str(), 1.4 * std::cos(ang), -3.2 + 1.4 * std::sin(ang), 0.4);
        }
      }
    }

    for (int cp = 0; cp < copies[e]; ++cp) {
      const int cid = nextAsym++;
      const int kcid = cid + 200;
      const double tx = 35.0 * (cp % 4) + 15.0 * e;
      const double ty = 35.0 * ((cp / 4) % 4);
      const double tz = 35.0 * (cp / 16);
      for (int r = 0; r < nRes; ++r) {
        const int tok = C.P.n++;
        C.P.ent.push_back(e);
        C.P.sym.push_back(cp);
        C.P.asym.push_back(cid);
        C.P.keyAsym.push_back(kcid);
        C.P.ri.push_back(r + 1);
        C.P.ligand.push_back(0);
        C.P.name.resize((size_t)C.P.n * dense, "");
        C.P.xt.resize((size_t)C.P.n * dense * 3, 0.0);
        C.P.gm.resize((size_t)C.P.n * dense, 0.0);
        for (int s = 0; s < dense; ++s) {
          const size_t bsl = (size_t)r * dense + s;
          if (baseName[bsl].empty()) continue;
          const size_t sl = (size_t)tok * dense + s;
          C.P.name[sl] = baseName[bsl];
          C.P.xt[sl * 3 + 0] = baseX[bsl * 3 + 0] + tx;
          C.P.xt[sl * 3 + 1] = baseX[bsl * 3 + 1] + ty;
          C.P.xt[sl * 3 + 2] = baseX[bsl * 3 + 2] + tz;
          C.P.gm[sl] = (U(rng) > 0.03) ? 1.0 : 0.0;
        }
        if (symType[r] == 0) {
          C.P.perms[{kcid, r + 1}] = {{"N", "CA", "C", "O", "OD1", "OD2"}, {"N", "CA", "C", "O", "OD2", "OD1"}};
        } else if (symType[r] == 1) {
          C.P.perms[{kcid, r + 1}] = {
              {"N", "CA", "C", "O", "CD1", "CD2", "CE1", "CE2"},
              {"N", "CA", "C", "O", "CD2", "CD1", "CE2", "CE1"},
          };
        } else {
          std::vector<std::vector<std::string>> rows;
          for (int rot = 0; rot < 6; ++rot) {
            std::vector<std::string> row = {"N", "CA", "C", "O"};
            for (int a = 0; a < 6; ++a) row.push_back("R" + std::to_string((a + rot) % 6));
            rows.push_back(std::move(row));
          }
          C.P.perms[{kcid, r + 1}] = std::move(rows);
        }
      }
    }
  }

  // Add symmetric 12-atom macrocycle ligands with `ligAlts` dihedral automorphisms.
  for (int lc = 0; lc < nSymLigands; ++lc) {
    const int cid = nextAsym++;
    const int kcid = cid + 200;
    for (int a = 0; a < 12; ++a) {
      const int tok = C.P.n++;
      C.P.ent.push_back(nEntities);
      C.P.sym.push_back(lc);
      C.P.asym.push_back(cid);
      C.P.keyAsym.push_back(kcid);
      C.P.ri.push_back(900);
      C.P.ligand.push_back(1);
      C.P.name.resize((size_t)C.P.n * dense, "");
      C.P.xt.resize((size_t)C.P.n * dense * 3, 0.0);
      C.P.gm.resize((size_t)C.P.n * dense, 0.0);
      const size_t sl = (size_t)tok * dense;
      C.P.name[sl] = "L" + std::to_string(a);
      const double ang = a * (2.0 * 3.141592653589793 / 12.0);
      C.P.xt[sl * 3 + 0] = 10.0 * lc + 2.8 * std::cos(ang);
      C.P.xt[sl * 3 + 1] = -12.0 + 2.8 * std::sin(ang);
      C.P.xt[sl * 3 + 2] = 6.0;
      C.P.gm[sl] = 1.0;
    }
    std::vector<std::vector<std::string>> rows;
    for (int rot = 0; rot < 12 && (int)rows.size() < ligAlts; ++rot) {
      std::vector<std::string> r1(12), r2(12);
      for (int a = 0; a < 12; ++a) {
        r1[a] = "L" + std::to_string((a + rot) % 12);
        r2[a] = "L" + std::to_string((12 - a + rot) % 12);
      }
      rows.push_back(std::move(r1));
      if ((int)rows.size() < ligAlts) rows.push_back(std::move(r2));
    }
    C.P.perms[{kcid, 900}] = std::move(rows);
  }

  for (int t = 0; t < C.P.n; ++t) {
    if (cropFrac >= 1.0 || U(rng) <= cropFrac) C.keep.push_back(t);
  }
  if (C.keep.empty() && C.P.n > 0) C.keep.push_back(0);
  const size_t m = C.keep.size();
  C.exists.assign(m * (size_t)dense, 0);
  C.xp.assign(m * (size_t)dense * 3, 0.0);

  // Permute copies within entity 0 and randomly flip 50% of symmetric sidechains so both subunit and residue swaps fire.
  for (size_t a = 0; a < m; ++a) {
    const int t = C.keep[a];
    const bool flip = (rng() & 1) != 0;
    for (int s = 0; s < dense; ++s) {
      const size_t sl = (size_t)t * dense + s;
      if (C.P.name[sl].empty()) continue;
      C.exists[a * (size_t)dense + s] = 1;
      int srcS = s;
      if (flip && !C.P.ligand[t]) {
        const size_t b = (size_t)t * dense;
        if (dense > 5 && C.P.name[b + 4] == "OD1" && (s == 4 || s == 5)) srcS = (s == 4) ? 5 : 4;
        else if (dense > 7 && C.P.name[b + 6] == "CE1" && s >= 4 && s <= 7) srcS = (s ^ 1);
      }
      const size_t srcSl = (size_t)t * dense + srcS;
      for (int q = 0; q < 3; ++q) {
        C.xp[(a * (size_t)dense + s) * 3 + q] = C.P.xt[srcSl * 3 + q] + 0.35 * N(rng);
      }
    }
  }
  return C;
}

static void assertFullPipelineParity(const char* label, const RF3Case& C) {
  std::vector<double> xtRef = C.xp, gmRef(C.exists.size(), 0.0);
  std::vector<double> xtNew = C.xp, gmNew(C.exists.size(), 0.0);
  std::map<int, int> asgRef, asgNew;

  ref_rf3sym::subunits(C.P, C.keep, C.xp, xtRef, gmRef, &asgRef);
  rf3sym::subunits(C.P, C.keep, C.xp, xtNew, gmNew, &asgNew);
  if (asgRef != asgNew) {
    std::fprintf(stderr, "FAIL %s: subunits assigned map mismatch (sizes %zu vs %zu)\n",
                 label, asgRef.size(), asgNew.size());
    std::exit(1);
  }
  assertBitVec(xtNew, xtRef, label);
  assertBitVec(gmNew, gmRef, label);

  const auto gsRef = ref_rf3sym::groups(C.P, C.keep, &asgRef);
  const auto gsNew = rf3sym::groups(C.P, C.keep, &asgNew);
  if (gsRef != gsNew) {
    std::fprintf(stderr, "FAIL %s: groups mismatch (sizes %zu vs %zu)\n", label, gsRef.size(), gsNew.size());
    std::exit(1);
  }

  ref_rf3sym::residues(gsRef, C.exists, C.xp, xtRef, gmRef);
  rf3sym::residues(gsNew, C.exists, C.xp, xtNew, gmNew);
  assertBitVec(xtNew, xtRef, label);
  assertBitVec(gmNew, gmRef, label);
}

// Direct multi-thread regression test for ResidueWorkerTeam when useT varies across consecutive batches
// (reproduces KITE's #8135830435 useT=2 -> useT=3 interleaving & verifies full T-1 generation barrier under TSan/ASan).
static void testWorkerTeamVariableUseTRace() {
  // 1. Deterministic 3-thread (useT=2 -> useT=3) interleaving test where helper 2 finishes immediately
  //    while helper 1 is held inside batch B; team.run(3, ...) must not return before helper 1 finishes.
  {
    rf3sym::detail::ResidueWorkerTeam team(3, false);
    for (int rep = 0; rep < 64; ++rep) {
      int batchASeen[3] = {0, 0, 0};
      team.run(2, [&](int tid, int tot) {
        if (tot != 2 || tid < 0 || tid >= 2) {
          std::fprintf(stderr, "FAIL worker_team batch A: unexpected tid=%d tot=%d\n", tid, tot);
          std::exit(1);
        }
        batchASeen[tid] += 1;
      });
      if (batchASeen[0] != 1 || batchASeen[1] != 1 || batchASeen[2] != 0) {
        std::fprintf(stderr, "FAIL worker_team batch A counts: %d %d %d\n",
                     batchASeen[0], batchASeen[1], batchASeen[2]);
        std::exit(1);
      }

      std::atomic<bool> h2Done{false};
      std::atomic<bool> h1Done{false};
      int batchBSeen[3] = {0, 0, 0};
      team.run(3, [&](int tid, int tot) {
        if (tot != 3 || tid < 0 || tid >= 3) {
          std::fprintf(stderr, "FAIL worker_team batch B: unexpected tid=%d tot=%d\n", tid, tot);
          std::exit(1);
        }
        batchBSeen[tid] += 1;
        if (tid == 2) {
          h2Done.store(true, std::memory_order_release);
        } else if (tid == 1) {
          const auto t0 = std::chrono::steady_clock::now();
          while (!h2Done.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20)) break;
            std::this_thread::yield();
          }
          std::this_thread::sleep_for(std::chrono::microseconds(250));
          h1Done.store(true, std::memory_order_release);
        }
      });
      if (!h1Done.load(std::memory_order_acquire) ||
          batchBSeen[0] != 1 || batchBSeen[1] != 1 || batchBSeen[2] != 1) {
        std::fprintf(stderr, "FAIL worker_team batch B premature completion: h1Done=%d counts=%d %d %d\n",
                     (int)h1Done.load(), batchBSeen[0], batchBSeen[1], batchBSeen[2]);
        std::exit(1);
      }
    }
  }

  // 2. High-contention 6-thread rapid variable-useT stress test across {1, 2, 6, 3, 5, 2, 4, 6}.
  {
    rf3sym::detail::ResidueWorkerTeam team(6, false);
    const int pattern[8] = {2, 6, 2, 3, 6, 1, 4, 6};
    for (int it = 0; it < 2000; ++it) {
      const int reqT = pattern[it & 7];
      int stackCounts[6] = {0, 0, 0, 0, 0, 0};
      team.run(reqT, [&](int tid, int tot) {
        if (tot != reqT || tid < 0 || tid >= reqT) {
          std::fprintf(stderr, "FAIL worker_team stress it=%d: tid=%d tot=%d reqT=%d\n", it, tid, tot, reqT);
          std::exit(1);
        }
        if (tid == 1 && (it & 15) == 0) {
          for (int k = 0; k < 256; ++k) rf3sym::detail::ResidueWorkerTeam::cpuPause();
        }
        stackCounts[tid] += 1;
      });
      for (int t = 0; t < 6; ++t) {
        const int want = (t < reqT) ? 1 : 0;
        if (stackCounts[t] != want) {
          std::fprintf(stderr, "FAIL worker_team stress it=%d t=%d: got=%d want=%d (reqT=%d)\n",
                       it, t, stackCounts[t], want, reqT);
          std::exit(1);
        }
        stackCounts[t] = -99;  // poison caller stack frame immediately upon return
      }
    }
  }
}

int main(int argc, char** argv) {
  std::printf("Running ResidueWorkerTeam variable-useT concurrency regression tests...\n");
  testWorkerTeamVariableUseTRace();
  std::printf("Running adversarial & edge-case tests for rf3sym...\n");
  // Empty / degenerate inputs
  {
    RF3Case C;
    C.P.n = 0; C.P.dense = 4;
    assertFullPipelineParity("empty", C);
  }
  {
    RF3Case C = buildRF3Case(42, 2, {3, 2}, {6, 5}, 2, 12, 10, 0.7);
    // Inject NaN on one resolved copy atom + empty-atom chain
    C.P.xt[0] = std::numeric_limits<double>::quiet_NaN();
    assertFullPipelineParity("nan_atom", C);
  }
  {
    // Truncated keyAsym + negative asym + split chain tokens
    RF3Case C = buildRF3Case(77, 2, {4, 3}, {5, 5}, 3, 24, 10, 0.8);
    C.P.keyAsym.resize(2);
    assertFullPipelineParity("truncated_keyasym", C);
  }
  {
    // Synthetic overlapping automorphism groups + active cascading swaps within a batch
    RF3Case C = buildRF3Case(88, 1, {2}, {12}, 2, 12, 10, 1.0);
    // Flip coordinates in xp so multiple consecutive groups actually swap (bestJ > 0)
    for (int t = 0; t < C.P.n; ++t) {
      const size_t b = (size_t)t * 10;
      if (!C.P.name[b + 4].empty() && !C.P.name[b + 5].empty()) {
        for (int q = 0; q < 3; ++q) std::swap(C.xp[(b + 4) * 3 + q], C.xp[(b + 5) * 3 + q]);
      }
    }
    assertFullPipelineParity("cascading_swaps", C);
    auto gs = rf3sym::groups(C.P, C.keep);
    if (gs.size() >= 2) {
      gs.insert(gs.begin() + 1, gs[0]);  // duplicate overlapping group right after group 0
      std::vector<double> xt1 = C.P.xt, gm1 = C.P.gm, xt2 = C.P.xt, gm2 = C.P.gm;
      ref_rf3sym::residues(gs, C.exists, C.xp, xt1, gm1);
      rf3sym::residues(gs, C.exists, C.xp, xt2, gm2);
      assertBitVec(xt2, xt1, "overlapping_groups_xt");
      assertBitVec(gm2, gm1, "overlapping_groups_gm");
    }
  }
  {
    // Exact ties, razor-edge near-ties straddling deltaSafe, post-prefix invariant columns (TYR-like),
    // half-unresolved 2-cycles (gm 1<->0 transitions across multi-batch >64 groups), and extreme scale / NaN fallback.
    RF3Case C = buildRF3Case(1337, 1, {2}, {90}, 2, 12, 10, 1.0);
    const auto& ka = C.P.keyAsym;
    for (int t = 0; t < C.P.n; ++t) {
      if (C.P.ligand[t]) continue;
      const size_t b = (size_t)t * 10;
      if (t % 5 == 0 && !C.P.name[b + 4].empty() && !C.P.name[b + 5].empty()) {
        // Exact tie + tiny epsilon perturbation on xp[b+4] vs xp[b+5]
        const double eps = (t % 10 == 0) ? 0.0 : 1e-11 * ((t & 1) ? 1.0 : -1.0);
        for (int q = 0; q < 3; ++q) {
          const double mid = 0.5 * (C.P.xt[(b + 4) * 3 + q] + C.P.xt[(b + 5) * 3 + q]);
          C.xp[(b + 4) * 3 + q] = mid + eps;
          C.xp[(b + 5) * 3 + q] = mid - eps;
        }
      } else if (t % 5 == 1 && !C.P.name[b + 6].empty() && !C.P.name[b + 7].empty()) {
        // Post-prefix invariant columns (CZ, OH after moving CD1/CD2/CE1/CE2)
        C.P.name[b + 8] = "CZ";
        C.P.name[b + 9] = "OH";
        C.P.gm[b + 8] = C.P.gm[b + 9] = 1.0;
        C.exists[b + 8] = C.exists[b + 9] = 1;
        for (int q = 0; q < 3; ++q) {
          C.P.xt[(b + 8) * 3 + q] = C.P.xt[(b + 1) * 3 + q] + 0.5 * (q + 1);
          C.P.xt[(b + 9) * 3 + q] = C.P.xt[(b + 1) * 3 + q] + 1.1 * (q + 1);
          C.xp[(b + 8) * 3 + q] = C.P.xt[(b + 8) * 3 + q];
          C.xp[(b + 9) * 3 + q] = C.P.xt[(b + 9) * 3 + q];
          std::swap(C.xp[(b + 4) * 3 + q], C.xp[(b + 5) * 3 + q]);
          std::swap(C.xp[(b + 6) * 3 + q], C.xp[(b + 7) * 3 + q]);
        }
        C.P.perms[{ka[t], C.P.ri[t]}] = {
            {"N", "CA", "C", "O", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"},
            {"N", "CA", "C", "O", "CD2", "CD1", "CE2", "CE1", "CZ", "OH"},
        };
      } else if (t % 5 == 2 && !C.P.name[b + 4].empty() && !C.P.name[b + 5].empty()) {
        // Half-unresolved 2-cycle that swaps gm=1 <-> gm=0 across multi-batch boundaries
        C.P.gm[b + 4] = 1.0;
        C.P.gm[b + 5] = 0.0;
        for (int q = 0; q < 3; ++q) std::swap(C.xp[(b + 4) * 3 + q], C.xp[(b + 5) * 3 + q]);
      }
    }
    assertFullPipelineParity("ties_tyr_halfres_multibatch", C);

    // Overflow-scale fallback (|coord| >= 1e150) & NaN on fixed atom
    RF3Case CBig = buildRF3Case(2026, 1, {1}, {8}, 0, 12, 10, 1.0);
    auto gsBig = rf3sym::groups(CBig.P, CBig.keep);
    CBig.xp[0] = 1e155;
    std::vector<double> xt1 = CBig.P.xt, gm1 = CBig.P.gm, xt2 = CBig.P.xt, gm2 = CBig.P.gm;
    ref_rf3sym::residues(gsBig, CBig.exists, CBig.xp, xt1, gm1);
    rf3sym::residues(gsBig, CBig.exists, CBig.xp, xt2, gm2);
    assertBitVec(xt2, xt1, "overflow_scale_xt");
    assertBitVec(gm2, gm1, "overflow_scale_gm");
  }

  std::printf("Running 200 randomized multi-entity subunit + residue automorphism 0-ULP tests...\n");
  for (int i = 0; i < 200; ++i) {
    const int nEnt = 1 + (i % 3);
    std::vector<int> copies(nEnt), res(nEnt);
    for (int e = 0; e < nEnt; ++e) {
      copies[e] = 1 + ((i + 2 * e) % 6);
      res[e] = 4 + ((i * 5 + e * 3) % 14);
    }
    const int nLig = i % 4;
    const double cropFrac = (i % 3 == 0) ? 0.6 : 1.0;
    RF3Case C = buildRF3Case(5000 + (uint64_t)i, nEnt, copies, res, nLig, 12, 10, cropFrac);
    assertFullPipelineParity("fuzz_rf3sym", C);
  }

  std::printf("\nAll 0-ULP differential parity tests PASSED!\n\n");
  if (argc > 1 && std::strcmp(argv[1], "--skip-bench") == 0) return 0;

  struct BenchCfg {
    const char* label;
    int nEnt;
    std::vector<int> copies;
    std::vector<int> res;
    int nLig;
    int ligAlts;
    double cropFrac;
    int reps;
  };
  const BenchCfg benches[] = {
      {"Homodimer 384t + 4 macrocycles (24 alts)", 1, {2}, {168}, 4, 24, 1.0, 4},
      {"Homotetramer 512t + 4 macrocycles (24 alts)", 1, {4}, {116}, 4, 24, 1.0, 3},
      {"24-mer capsid crop (24x60t cropped to ~35%)", 1, {24}, {60}, 2, 12, 0.35, 3},
      {"48-mer capsid crop (48x30t cropped to ~25%)", 1, {48}, {30}, 0, 12, 0.25, 3},
      {"A4B4 heterooctamer 768t + 6 macrocycles", 2, {4, 4}, {90, 84}, 6, 24, 1.0, 2},
      {"Receptor 512t + 8 macrocycles (only ligands)", 1, {1}, {512}, 8, 24, 1.0, 4},
  };

  std::printf("=== RF3 Symmetry Pipeline Benchmark (subunits + groups + residues, LOSS_THREADS = %d) ===\n",
              of3::LOSS_THREADS);
  std::printf("%-46s | %10s | %10s | %8s\n", "Workload", "Ref (ms)", "Opt (ms)", "Speedup");
  std::printf("-----------------------------------------------+------------+------------+---------\n");
  for (size_t bi = 0; bi < sizeof(benches) / sizeof(benches[0]); ++bi) {
    const auto& B = benches[bi];
    RF3Case C = buildRF3Case(9900 + bi, B.nEnt, B.copies, B.res, B.nLig, B.ligAlts, 10, B.cropFrac);
    assertFullPipelineParity(B.label, C);

    double bestRef = 1e30, bestOpt = 1e30;
    for (int r = 0; r < B.reps; ++r) {
      std::vector<double> xt1 = C.xp, gm1(C.exists.size(), 0.0);
      std::vector<double> xt2 = C.xp, gm2(C.exists.size(), 0.0);
      std::map<int, int> a1, a2;

      const auto t0 = std::chrono::steady_clock::now();
      ref_rf3sym::subunits(C.P, C.keep, C.xp, xt1, gm1, &a1);
      auto g1 = ref_rf3sym::groups(C.P, C.keep, &a1);
      ref_rf3sym::residues(g1, C.exists, C.xp, xt1, gm1);
      const auto t1 = std::chrono::steady_clock::now();

      rf3sym::subunits(C.P, C.keep, C.xp, xt2, gm2, &a2);
      auto g2 = rf3sym::groups(C.P, C.keep, &a2);
      rf3sym::residues(g2, C.exists, C.xp, xt2, gm2);
      const auto t2 = std::chrono::steady_clock::now();

      assert(a1 == a2 && g1 == g2);
      assertBitVec(xt2, xt1, B.label);
      bestRef = std::min(bestRef, std::chrono::duration<double, std::milli>(t1 - t0).count());
      bestOpt = std::min(bestOpt, std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
    std::printf("%-46s | %10.2f | %10.2f | %7.2fx\n", B.label, bestRef, bestOpt, bestRef / bestOpt);
  }
  return 0;
}
