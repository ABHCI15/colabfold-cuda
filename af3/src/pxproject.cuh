// Protenix constraint projection and pairwise distance refinement.
// The preset projects both chirality and distance bounds. During refinement
// the chirality weight is zero and the distance weight is 0.5.
// See protenix/tfg/potentials.py (_solve_constraint_projection,
// PairwiseDistancePotential, ChiralAtomPotential) and engine.py (_project).
//
//     dx = -J^T (J J^T + eps I)^-1 v        eps 1e-8
//
// v is each violated constraint's signed violation, J = dv/dx its Jacobian. Protenix builds J
// densely as [m, N*3] and calls torch.linalg.solve. Each row touches only two or four atoms, so J J^T is
// assembled here from the shared atoms instead: entry (a,b) is the dot of the two rows over the
// atoms they have in common. Same matrix, without the N*3 columns of zeros.
//
// For the same quadruple both angle conventions agree in sign away from zero.
// Protenix uses atan2, an explicit zero sign on a flat triple product, and
// regularised derivatives. The Protenix stereo and projection terms share this code.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstddef>
#include <vector>

namespace lf {
namespace pxproject {

struct Dihedral {
  double phi;
  double g[4][3];  // d phi / d x, for atoms i, j, k, l
};

// potentials.py _dihedral_value_and_grad, for one quadruple.
inline Dihedral dihedralPx(const double* xi, const double* xj, const double* xk, const double* xl) {
  auto cross = [](const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
  };
  auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };

  double r_ij[3], r_kj[3], r_kl[3];
  for (int c = 0; c < 3; ++c) {
    r_ij[c] = xj[c] - xi[c];   // NOT x_i - x_j: see the note above
    r_kj[c] = xj[c] - xk[c];
    r_kl[c] = xl[c] - xk[c];
  }

  double m[3], n[3], w[3];
  cross(r_ij, r_kj, m);
  cross(r_kj, r_kl, n);
  cross(m, n, w);

  const double wlen = std::sqrt(dot(w, w));
  const double s = dot(m, n) + 1e-8;
  double phi = std::atan2(wlen, s);
  const double ipr = dot(r_ij, n);
  // torch.sign gives 0 at 0, which zeroes phi; keep that rather than branching to +1.
  const double sgn = (ipr > 0.0) - (ipr < 0.0);
  phi = -phi * sgn;

  Dihedral out{};
  out.phi = phi;

  const double iprm = dot(m, m) + 1e-8;
  const double iprn = dot(n, n) + 1e-8;
  const double nrkj2 = dot(r_kj, r_kj);
  const double nrkj_1 = 1.0 / std::sqrt(nrkj2 + 1e-8);
  const double nrkj_2 = nrkj_1 * nrkj_1;
  const double nrkj = nrkj2 * nrkj_1;

  const double a = -nrkj / iprm;
  const double b = nrkj / iprn;
  double f_i[3], f_l[3];
  for (int c = 0; c < 3; ++c) {
    f_i[c] = -a * m[c];
    f_l[c] = -b * n[c];
  }

  const double p = dot(r_ij, r_kj) * nrkj_2;
  const double q = dot(r_kl, r_kj) * nrkj_2;
  double f_j[3], f_k[3];
  for (int c = 0; c < 3; ++c) {
    const double svec = p * f_i[c] - q * f_l[c];
    f_j[c] = f_i[c] - svec;
    f_k[c] = f_l[c] + svec;
  }

  for (int c = 0; c < 3; ++c) {
    out.g[0][c] = f_i[c];
    out.g[1][c] = -f_j[c];   // the stack is (f_i, -f_j, -f_k, f_l)
    out.g[2][c] = -f_k[c];
    out.g[3][c] = f_l[c];
  }
  return out;
}

// (J J^T + eps I) lam = v, solved by Gaussian elimination with partial pivoting. Protenix calls
// torch.linalg.solve. The matrix uses m squared doubles for m active constraints.
inline bool solveDense(std::vector<double>& A, std::vector<double>& v, int m) {
  for (double x : A) if (!std::isfinite(x)) return false;
  for (double x : v) if (!std::isfinite(x)) return false;
  for (int col = 0; col < m; ++col) {
    int piv = col;
    double best = std::fabs(A[(size_t)col * m + col]);
    for (int r = col + 1; r < m; ++r) {
      const double cand = std::fabs(A[(size_t)r * m + col]);
      if (cand > best) { best = cand; piv = r; }
    }
    if (!std::isfinite(best) || best < 1e-300) return false;
    if (piv != col) {
      for (int c = 0; c < m; ++c) std::swap(A[(size_t)col * m + c], A[(size_t)piv * m + c]);
      std::swap(v[(size_t)col], v[(size_t)piv]);
    }
    const double d = A[(size_t)col * m + col];
    for (int r = col + 1; r < m; ++r) {
      const double f = A[(size_t)r * m + col] / d;
      if (f == 0.0) continue;
      for (int c = col; c < m; ++c) A[(size_t)r * m + c] -= f * A[(size_t)col * m + c];
      v[(size_t)r] -= f * v[(size_t)col];
    }
  }
  for (int r = m - 1; r >= 0; --r) {
    double acc = v[(size_t)r];
    for (int c = r + 1; c < m; ++c) acc -= A[(size_t)r * m + c] * v[(size_t)c];
    v[(size_t)r] = acc / A[(size_t)r * m + r];
    if (!std::isfinite(v[(size_t)r])) return false;
  }
  return true;
}

// One projection pass over the violated chiral centres. `quad` is 4 atom indices per centre,
// `orient` its reference handedness, `buffer` the model's tolerance (0.6155 for protenix2).
// Adds the step into `delta`, which is 3 doubles an atom, as Protenix's _project returns delta_x.
// Return the active count or -1 on failure. The caller discards a failed step.
inline int projectChirality(const double* coords, size_t atoms,
                            const int* quad, const double* orient, size_t centres,
                            double buffer, double* delta, double eps = 1e-8) {
  std::vector<Dihedral> d(centres);
  std::vector<int> live;
  live.reserve(centres);
  for (size_t c = 0; c < centres; ++c) {
    const int* q = quad + c * 4;
    for (int a = 0; a < 4; ++a) if ((size_t)q[a] >= atoms) return -1;
    d[c] = dihedralPx(coords + (size_t)q[0] * 3, coords + (size_t)q[1] * 3,
                      coords + (size_t)q[2] * 3, coords + (size_t)q[3] * 3);
    // value = phi * orientation - buffer, active where it is negative
    const double value = d[c].phi * orient[c] - buffer;
    if (!std::isfinite(value)) return -1;
    if (value < 0.0) live.push_back((int)c);
  }
  const int m = (int)live.size();
  if (m == 0) return 0;

  // J J^T over shared atoms, and v
  std::vector<double> A((size_t)m * m, 0.0), v((size_t)m, 0.0);
  for (int a = 0; a < m; ++a) {
    const int ca = live[(size_t)a];
    v[(size_t)a] = d[ca].phi * orient[ca] - buffer;
    // the gradient carries the orientation, as grad_value = grad * orient
    for (int b = 0; b < m; ++b) {
      const int cb = live[(size_t)b];
      double acc = 0.0;
      for (int ia = 0; ia < 4; ++ia)
        for (int ib = 0; ib < 4; ++ib)
          if (quad[(size_t)ca * 4 + ia] == quad[(size_t)cb * 4 + ib])
            for (int c = 0; c < 3; ++c)
              acc += d[ca].g[ia][c] * orient[ca] * d[cb].g[ib][c] * orient[cb];
      A[(size_t)a * m + b] = acc;
    }
    A[(size_t)a * m + a] += eps;
  }

  if (!solveDense(A, v, m)) return -1;           // v now holds lambda

  // dx = -J^T lambda, scattered back onto the atoms
  for (int a = 0; a < m; ++a) {
    const int ca = live[(size_t)a];
    const double lam = v[(size_t)a];
    for (int ia = 0; ia < 4; ++ia) {
      const int atom = quad[(size_t)ca * 4 + ia];
      for (int c = 0; c < 3; ++c)
        delta[(size_t)atom * 3 + c] -= d[ca].g[ia][c] * orient[ca] * lam;
    }
  }
  return m;
}


// ChiralAtomPotential._project's tail (scale_x, default true): after the solve, each chain's
// affected atoms are put back on their ORIGINAL centre and radius of gyration, so a correction
// cannot quietly inflate or shrink a chain. It runs inside every pass, not once at the end, and it
// covers every centre's atoms - including centres that were not violated, which therefore move.
inline void rescaleChains(const double* coords, size_t atoms, const int* quad, size_t centres,
                          const int* chainOf, double* delta) {
  std::vector<char> touched(atoms, 0);
  int chains = 0;
  for (size_t c = 0; c < centres * 4; ++c) {
    const int a = quad[c];
    if (a < 0 || (size_t)a >= atoms) continue;
    touched[(size_t)a] = 1;
    chains = std::max(chains, chainOf[(size_t)a] + 1);
  }
  if (chains <= 0) return;

  std::vector<double> count((size_t)chains, 0.0);
  std::vector<double> csum((size_t)chains * 3, 0.0), nsum((size_t)chains * 3, 0.0);
  for (size_t a = 0; a < atoms; ++a) {
    if (!touched[a]) continue;
    const size_t ch = (size_t)chainOf[a];
    count[ch] += 1.0;
    for (int c = 0; c < 3; ++c) {
      csum[ch * 3 + c] += coords[a * 3 + c];
      nsum[ch * 3 + c] += coords[a * 3 + c] + delta[a * 3 + c];
    }
  }
  std::vector<double> centre((size_t)chains * 3), nCentre((size_t)chains * 3);
  for (int ch = 0; ch < chains; ++ch) {
    const double n = std::max(count[(size_t)ch], 1.0);
    for (int c = 0; c < 3; ++c) {
      centre[(size_t)ch * 3 + c] = csum[(size_t)ch * 3 + c] / n;
      nCentre[(size_t)ch * 3 + c] = nsum[(size_t)ch * 3 + c] / n;
    }
  }

  std::vector<double> rg((size_t)chains, 0.0), nRg((size_t)chains, 0.0);
  for (size_t a = 0; a < atoms; ++a) {
    if (!touched[a]) continue;
    const size_t ch = (size_t)chainOf[a];
    double d0 = 0.0, d1 = 0.0;
    for (int c = 0; c < 3; ++c) {
      const double u = coords[a * 3 + c] - centre[ch * 3 + c];
      const double v = coords[a * 3 + c] + delta[a * 3 + c] - nCentre[ch * 3 + c];
      d0 += u * u;
      d1 += v * v;
    }
    rg[ch] += d0;
    nRg[ch] += d1;
  }
  for (int ch = 0; ch < chains; ++ch) {
    const double n = std::max(count[(size_t)ch], 1.0);
    rg[(size_t)ch] /= n;
    nRg[(size_t)ch] = std::fmax(nRg[(size_t)ch] / n, 1e-12);   // clamp_min(1e-12)
  }

  for (size_t a = 0; a < atoms; ++a) {
    if (!touched[a]) continue;
    const size_t ch = (size_t)chainOf[a];
    const double scale = std::sqrt(rg[ch] / nRg[ch]);
    for (int c = 0; c < 3; ++c) {
      const double nx = (coords[a * 3 + c] + delta[a * 3 + c] - nCentre[ch * 3 + c]) * scale
                      + centre[ch * 3 + c];
      delta[a * 3 + c] = nx - coords[a * 3 + c];
    }
  }
}

// How many centres are violated at these coordinates. For reporting only: projectChiralityPasses
// returns the count at the START of its last pass, which is not what is left when it finishes.
inline int countViolated(const double* coords, const int* quad, const double* orient,
                         size_t centres, double buffer) {
  int n = 0;
  for (size_t c = 0; c < centres; ++c) {
    const int* q = quad + c * 4;
    const Dihedral d = dihedralPx(coords + (size_t)q[0] * 3, coords + (size_t)q[1] * 3,
                                  coords + (size_t)q[2] * 3, coords + (size_t)q[3] * 3);
    if (d.phi * orient[c] - buffer < 0.0) ++n;
  }
  return n;
}

// engine.py _project: outer x inner passes, each re-derived at coords + delta, the correction
// accumulated. Protenix ships 2 x 10. The passes are not one step repeated - every call re-reads
// the dihedrals at the moved coordinates, which is why they converge rather than overshoot.
inline int projectChiralityPasses(const double* coords, size_t atoms,
                                  const int* quad, const double* orient, size_t centres,
                                  const int* chainOf, double buffer, double* delta,
                                  int outer = 2, int inner = 10, bool scaleX = true) {
  if (outer <= 0 || inner <= 0 || centres == 0) return 0;
  std::vector<double> at(atoms * 3), step(atoms * 3);
  int lastLive = 0;
  for (int o = 0; o < outer; ++o) {
    for (int i = 0; i < inner; ++i) {
      for (size_t k = 0; k < atoms * 3; ++k) at[k] = coords[k] + delta[k];
      std::fill(step.begin(), step.end(), 0.0);
      lastLive = projectChirality(at.data(), atoms, quad, orient, centres, buffer, step.data());
      // With only this term projected, a zero step leaves the next pass identical.
      if (lastLive <= 0) return lastLive;
      if (scaleX && chainOf) rescaleChains(at.data(), atoms, quad, centres, chainOf, step.data());
      for (size_t k = 0; k < atoms * 3; ++k) {
        delta[k] += step[k];
        if (!std::isfinite(delta[k])) return -1;
      }
    }
  }
  return lastLive;
}

// Protenix tfg/potentials.py. Bit 0 marks a bond, bit 1 marks the ends of an angle.
// Clash pairs (neither bit) participate in refinement only.
struct PairBound {
  int i, j, state;
  double lower, upper;
};

inline PairBound pairBound(int i, int j, double lo, double hi, bool bond, bool angle,
                           double vdwLimit, double bondBuffer = 0, double angleBuffer = 0,
                           double clashBuffer = 0) {
  const int state = (bond ? 1 : 0) | (angle ? 2 : 0);
  const double buffer = bond && angle ? std::min(bondBuffer, angleBuffer) :
                        bond ? bondBuffer : angle ? angleBuffer : clashBuffer;
  lo *= 1.0 - buffer;
  hi = state ? hi * (1.0 + buffer) : std::numeric_limits<double>::infinity();
  if (bond) hi = std::min(hi, vdwLimit);
  else lo = std::max(lo, vdwLimit);
  return {i, j, state, lo, hi};
}

// All pairs, including clashes, enter the preset's weight-0.5 quadratic term. Bounds can
// cross after the VDW clamp, in which case both terms of the derivative contribute.
inline bool pairGradient(const std::vector<PairBound>& pairs, const float* x, const double* update,
                         double* grad, double weight) {
  for (const auto& p : pairs) {
    const size_t a = (size_t)p.i * 3, b = (size_t)p.j * 3;
    double r[3], n2 = 0;
    for (int c = 0; c < 3; ++c) {
      r[c] = (x[a+c] + update[a+c]) - (x[b+c] + update[b+c]);
      n2 += r[c] * r[c];
    }
    const double len = std::max(std::sqrt(n2), 1e-8);
    if (!std::isfinite(len)) return false;
    const double d = std::min(0.0, len - p.lower) + std::max(0.0, len - p.upper);
    if (d == 0.0) continue;
    const double f = weight * d / len;
    for (int c = 0; c < 3; ++c) {
      grad[a+c] += f * r[c];
      grad[b+c] -= f * r[c];
    }
  }
  return true;
}

// The dihedral Boltz's DihedralPotential measures, and its gradient, for one quadruple. Protenix's
// variant is dihedralPx above; this is the plain one, moved here from forceguide.cuh so that a host
// test can reach it. forceguide.cuh's dihedral() calls it.
struct DihedralG { double phi; double g[12]; };

inline DihedralG dihedralBoltz(const double* xi, const double* xj, const double* xk, const double* xl) {
  DihedralG out{};
  double* g = out.g;
  double rij[3], rkj[3], rkl[3];
  for (int c = 0; c < 3; ++c) { rij[c] = xi[c] - xj[c]; rkj[c] = xk[c] - xj[c]; rkl[c] = xk[c] - xl[c]; }
  auto cross = [](const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
  };
  auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  double nijk[3], njkl[3], cr[3];
  cross(rij, rkj, nijk); cross(rkj, rkl, njkl); cross(nijk, njkl, cr);
  const double na2 = dot(nijk, nijk), nb2 = dot(njkl, njkl), nkj = std::sqrt(dot(rkj, rkj));
  if (!(na2 > 0) || !(nb2 > 0) || !(nkj > 0)) { for (int c = 0; c < 12; ++c) g[c] = 0; out.phi = 0.0; return out; }
  double cosine = dot(nijk, njkl) / std::sqrt(na2 * nb2);
  cosine = cosine < -1.0 + 1e-8 ? -1.0 + 1e-8 : (cosine > 1.0 - 1e-8 ? 1.0 - 1e-8 : cosine);
  out.phi = (dot(rkj, cr) < 0 ? -1.0 : 1.0) * std::acos(cosine);

  const double a = dot(rij, rkj) / (nkj * nkj), b = dot(rkl, rkj) / (nkj * nkj);
  double gi[3], gl[3];
  for (int c = 0; c < 3; ++c) { gi[c] = nijk[c] * (nkj / na2); gl[c] = -njkl[c] * (nkj / nb2); }
  for (int c = 0; c < 3; ++c) {
    g[c] = gi[c];                                   // i
    g[3 + c] = (a - 1.0) * gi[c] - b * gl[c];       // j
    g[6 + c] = (b - 1.0) * gl[c] - a * gi[c];       // k
    g[9 + c] = gl[c];                               // l
  }
  return out;
}

// Boltz's PlanarBondPotential over one bond's six atoms, in the constraint's own order. It builds
// two impropers by position - [1,2,3,0] and [4,5,0,3], read back from Boltz's own compute_args -
// and holds each |phi| under the buffer with a flat bottom that has no lower bound. Returns how
// many of the two were outside it, so a caller can tell an inert bond from a corrected one.
//
// This lives here, rather than inline in the refinement loop, because a term buried in that loop
// cannot be unit-tested: an earlier version of it added no gradient at all and still reported
// itself as active on every fold.
inline int planarGradient(const int* six, const float* x, const double* update, double buffer,
                          double weight, double* grad) {
  static constexpr int IMPROPER[2][4] = {{1, 2, 3, 0}, {4, 5, 0, 3}};
  int fired = 0;
  for (const auto& imp : IMPROPER) {
    double xs[4][3];
    const int q[4] = {six[imp[0]], six[imp[1]], six[imp[2]], six[imp[3]]};
    for (int v = 0; v < 4; ++v)
      for (int c = 0; c < 3; ++c)
        xs[v][c] = (double)x[(size_t)q[v] * 3 + c] + update[(size_t)q[v] * 3 + c];
    const DihedralG d = dihedralBoltz(xs[0], xs[1], xs[2], xs[3]);
    const double a = d.phi < 0 ? -d.phi : d.phi;      // (AbsDihedralPotential's variable)
    const double flip = d.phi < 0 ? -1.0 : 1.0;       // (...and its gradient, flipped below zero)
    if (!(a > buffer)) continue;                      // (flat enough: no energy, no gradient)
    ++fired;
    for (int v = 0; v < 4; ++v)
      for (int c = 0; c < 3; ++c) grad[(size_t)q[v] * 3 + c] += weight * flip * d.g[v * 3 + c];
  }
  return fired;
}

// Boltz's PoseBustersPotential over the same pairs. It is a FlatBottomPotential, so the force does
// not grow with the excursion as the quadratic above does: dE/dd is -1 below the interval and +1
// above it, whatever the distance. Where the VDW clamp has crossed a pair's bounds both tests hold
// at once, and Boltz writes the derivative in two statements, the positive one last
// (FlatBottomPotential.compute_function), so +1 is what stands.
inline bool pairGradientFlat(const std::vector<PairBound>& pairs, const float* x, const double* update,
                             double* grad, double weight) {
  for (const auto& p : pairs) {
    const size_t a = (size_t)p.i * 3, b = (size_t)p.j * 3;
    double r[3], n2 = 0;
    for (int c = 0; c < 3; ++c) {
      r[c] = (x[a+c] + update[a+c]) - (x[b+c] + update[b+c]);
      n2 += r[c] * r[c];
    }
    const double len = std::max(std::sqrt(n2), 1e-8);
    if (!std::isfinite(len)) return false;
    double dE = 0.0;
    if (len < p.lower) dE = -1.0;
    if (len > p.upper) dE = 1.0;
    if (dE == 0.0) continue;
    const double f = weight * dE / len;
    for (int c = 0; c < 3; ++c) {
      grad[a+c] += f * r[c];
      grad[b+c] -= f * r[c];
    }
  }
  return true;
}

// Rows in different connected components share no atom, so their J J^T blocks are
// independent. Group once per table and preserve input order within each block.
struct PairGroup {
  std::vector<int> atoms;
  std::vector<PairBound> pairs;
};
using PairGroups = std::vector<PairGroup>;
inline PairGroups pairGroups(size_t atoms, const std::vector<PairBound>& compact, int bit) {
  std::vector<int> parent(atoms), group(atoms, -1);
  for (size_t i = 0; i < atoms; ++i) parent[i] = (int)i;
  auto root = [&](int i) {
    while (i != parent[i]) { parent[i] = parent[parent[i]]; i = parent[i]; }
    return i;
  };
  for (const auto& p : compact) if (p.state & bit) {
    const int i = root(p.i), j = root(p.j);
    parent[j] = i;
  }
  PairGroups groups;
  std::vector<int> local(atoms, -1);
  for (auto p : compact) if (p.state & bit) {
    int& id = group[root(p.i)];
    if (id < 0) { id = (int)groups.size(); groups.emplace_back(); }
    auto& g = groups[id];
    auto mapAtom = [&](int a) {
      if (local[a] < 0) {
        local[a] = (int)g.atoms.size();
        g.atoms.push_back(a);
      }
      return local[a];
    };
    p.i = mapAtom(p.i); p.j = mapAtom(p.j);
    g.pairs.push_back(p);
  }
  return groups;
}

// Only violated pairs contribute a row. Each row has +r/|r| on i and -r/|r| on j.
// Add the correction to step and report the active count, or -1 on a failed solve.
inline int projectPairsMasked(const double* coords, const PairGroups& groups, double* step) {
  struct Row { int i, j; double u[3]; };
  std::vector<Row> rows;
  std::vector<double> rhs, A;
  int active = 0;
  for (const auto& block : groups) {
    const auto& ids = block.atoms;
    rows.clear(); rhs.clear();
    for (const auto& p : block.pairs) {
      Row row{p.i, p.j, {}};
      double n2 = 0;
      for (int c = 0; c < 3; ++c) {
        row.u[c] = coords[3 * (size_t)ids[p.i] + c] - coords[3 * (size_t)ids[p.j] + c];
        n2 += row.u[c] * row.u[c];
      }
      const double len = std::max(std::sqrt(n2), 1e-8);
      if (!std::isfinite(len)) return -1;
      if (len >= p.lower && len <= p.upper) continue;
      rhs.push_back(len - (len < p.lower ? p.lower : p.upper));
      for (double& u : row.u) u /= len;
      rows.push_back(row);
    }
    if (rows.empty()) continue;
    if (rows.size() > (size_t)(std::numeric_limits<int>::max() - active)) return -1;
    const int m = (int)rows.size();
    active += m;
    // If more rows than coordinates are active, use the equivalent coordinate solve
    // (J^T J + eps I) dx = -J^T v. Matrix storage stays below (3*atoms)^2 doubles
    // even when every pair in a connected component is active.
    if (rows.size() > 3 * ids.size()) {
      const int d = (int)(3 * ids.size());
      A.assign((size_t)d * d, 0.0);
      std::vector<double> dx(d, 0.0);
      for (int a = 0; a < m; ++a) {
        const Row& r = rows[a];
        const int i = 3*r.i, j = 3*r.j;
        for (int c = 0; c < 3; ++c) {
          dx[i+c] -= r.u[c] * rhs[a]; dx[j+c] += r.u[c] * rhs[a];
          const size_t u = (size_t)(i+c)*d, v = (size_t)(j+c)*d;
          for (int k = 0; k < 3; ++k) {
            const double t = r.u[c]*r.u[k];
            A[u+i+k] += t; A[v+j+k] += t;
            A[u+j+k] -= t; A[v+i+k] -= t;
          }
        }
      }
      for (int i = 0; i < d; ++i) A[(size_t)i*d+i] += 1e-8;
      if (!solveDense(A, dx, d)) return -1;
      for (size_t a = 0; a < ids.size(); ++a)
        for (int c = 0; c < 3; ++c) step[3*(size_t)ids[a]+c] += dx[3*a+c];
      continue;
    }
    A.resize((size_t)m * m);
    for (int a = 0; a < m; ++a) {
      const Row& r = rows[a];
      for (int b = 0; b <= a; ++b) {
        const Row& s = rows[b];
        const int sign = (r.i == s.i) + (r.j == s.j) - (r.i == s.j) - (r.j == s.i);
        const double val = sign ? sign * (r.u[0]*s.u[0] + r.u[1]*s.u[1] + r.u[2]*s.u[2]) : 0.0;
        A[(size_t)a*m+b] = A[(size_t)b*m+a] = val;
      }
      A[(size_t)a*m+a] += 1e-8;
    }
    if (!solveDense(A, rhs, m)) return -1;
    for (int a = 0; a < m; ++a)
      for (int c = 0; c < 3; ++c) {
        const double v = rows[a].u[c] * rhs[a];
        step[3 * (size_t)ids[rows[a].i] + c] -= v;
        step[3 * (size_t)ids[rows[a].j] + c] += v;
      }
  }
  return active;
}

// One layout per input table. Keep all named atoms, even those in satisfied rows.
// Dense-slot order preserves the original order of the per-chain reductions.
struct Layout {
  std::vector<int> slot, quad, chain;
  PairGroups angles, bonds;

  bool init(const std::vector<int>& keys, int dense, const int* asym, size_t tokens,
            const std::vector<PairBound>& pairs = {}) {
    if (!asym || dense <= 0 || keys.size() % 4) return false;
    slot = keys;
    for (const auto& p : pairs) if (p.state) {
      slot.push_back(p.i); slot.push_back(p.j);
    }
    std::sort(slot.begin(), slot.end());
    slot.erase(std::unique(slot.begin(), slot.end()), slot.end());
    chain.resize(slot.size());
    for (size_t i = 0; i < slot.size(); ++i) {
      const size_t t = (size_t)slot[i] / (size_t)dense;
      if (slot[i] < 0 || t >= tokens || asym[t] < 0) return false;
      chain[i] = asym[t];
    }
    auto at = [&](int i) { return (int)(std::lower_bound(slot.begin(), slot.end(), i) - slot.begin()); };
    quad.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) quad[i] = at(keys[i]);
    std::vector<PairBound> compact;
    for (auto p : pairs) if (p.state) {
      p.i = at(p.i); p.j = at(p.j);
      compact.push_back(p);
    }
    angles.clear(); bonds.clear();
    if (!compact.empty()) {
      angles = pairGroups(slot.size(), compact, 2);
      bonds = pairGroups(slot.size(), compact, 1);
    }
    return true;
  }

  // engine.py _project orders terms inside each outer pass. A satisfied term
  // may skip the rest of its inner loop. The other term can activate it again.
  bool project(const double* coords, const std::vector<double>& sign, double buffer, double* delta,
               int outer = 2, int inner = 10) const {
    if (sign.size() * 4 != quad.size()) return false;
    if (angles.empty() && bonds.empty())
      return projectChiralityPasses(coords, slot.size(), quad.data(), sign.data(),
                                    sign.size(), chain.data(), buffer, delta, outer, inner) >= 0;
    const size_t size = 3 * slot.size();
    std::vector<double> at(size), step(size);
    for (int o = 0; o < outer; ++o) {
      if (projectChiralityPasses(coords, slot.size(), quad.data(), sign.data(),
                                 sign.size(), chain.data(), buffer, delta, 1, inner) < 0) return false;
      for (int i = 0; i < inner; ++i) {
        for (size_t k = 0; k < size; ++k) at[k] = coords[k] + delta[k];
        std::fill(step.begin(), step.end(), 0.0);
        const int a = projectPairsMasked(at.data(), angles, step.data());
        if (a < 0) return false;
        if (a) for (size_t k = 0; k < size; ++k) at[k] += step[k];
        const int b = projectPairsMasked(at.data(), bonds, step.data());
        if (b < 0) return false;
        if (!a && !b) break;
        for (size_t k = 0; k < size; ++k) {
          delta[k] += step[k];
          if (!std::isfinite(delta[k])) return false;
        }
      }
    }
    return true;
  }

  // Reuse the two buffers across samples. Commit only a complete, finite projection.
  bool apply(float* x, const std::vector<double>& sign, double buffer,
             std::vector<double>& coords, std::vector<double>& delta) const {
    if (sign.size() * 4 != quad.size()) return false;
    coords.resize(slot.size() * 3);
    for (size_t i = 0; i < slot.size(); ++i)
      for (size_t c = 0; c < 3; ++c) coords[3 * i + c] = x[3 * (size_t)slot[i] + c];
    delta.assign(coords.size(), 0.0);
    if (!project(coords.data(), sign, buffer, delta.data())) return false;
    for (size_t k = 0; k < coords.size(); ++k) {
      coords[k] += delta[k];
      if (!std::isfinite(coords[k]) || std::fabs(coords[k]) > std::numeric_limits<float>::max()) return false;
    }
    for (size_t i = 0; i < slot.size(); ++i)
      for (size_t c = 0; c < 3; ++c) x[3 * (size_t)slot[i] + c] = (float)coords[3 * i + c];
    return true;
  }
};

}  // namespace pxproject
}  // namespace lf
