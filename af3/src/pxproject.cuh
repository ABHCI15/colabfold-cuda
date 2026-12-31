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
#include <cstddef>
#include <limits>
#include <unordered_map>
#include <utility>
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
// Return the active count or -1 on failure. Leaves `delta` untouched on failure.
inline int projectChirality(const double* coords, size_t atoms,
                            const int* quad, const double* orient, size_t centres,
                            double buffer, double* delta, double eps = 1e-8) {
  if (centres == 0) return 0;
  if (!coords || !quad || !orient || !delta || atoms == 0) return -1;
  if (centres > (size_t)std::numeric_limits<int>::max() ||
      centres > std::numeric_limits<size_t>::max() / 4 ||
      atoms > std::vector<double>{}.max_size() / 3 ||
      !std::isfinite(buffer) || !std::isfinite(eps) || eps < 0.0)
    return -1;
  std::vector<Dihedral> d(centres);
  std::vector<int> live;
  live.reserve(centres);
  for (size_t c = 0; c < centres; ++c) {
    if (!std::isfinite(orient[c])) return -1;
    const int* q = quad + c * 4;
    for (int a = 0; a < 4; ++a) if (q[a] < 0 || (size_t)q[a] >= atoms) return -1;
    d[c] = dihedralPx(coords + (size_t)q[0] * 3, coords + (size_t)q[1] * 3,
                      coords + (size_t)q[2] * 3, coords + (size_t)q[3] * 3);
    // value = phi * orientation - buffer, active where it is negative
    const double value = d[c].phi * orient[c] - buffer;
    if (!std::isfinite(value)) return -1;
    if (value < 0.0) live.push_back((int)c);
  }
  const int m = (int)live.size();
  if (m == 0) return 0;
  if ((size_t)m > std::vector<double>{}.max_size() / (size_t)m) return -1;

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

  // dx = -J^T lambda, staged on touched atoms so `delta` is never partially mutated on overflow/NaN
  std::vector<int> touched;
  touched.reserve((size_t)m * 4);
  for (int a = 0; a < m; ++a) {
    const int ca = live[(size_t)a];
    for (int ia = 0; ia < 4; ++ia) touched.push_back(quad[(size_t)ca * 4 + ia]);
  }
  std::sort(touched.begin(), touched.end());
  touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
  std::vector<double> staged(touched.size() * 3);
  for (size_t k = 0; k < touched.size(); ++k)
    for (int c = 0; c < 3; ++c) staged[k * 3 + c] = delta[(size_t)touched[k] * 3 + c];
  for (int a = 0; a < m; ++a) {
    const int ca = live[(size_t)a];
    const double lam = v[(size_t)a];
    for (int ia = 0; ia < 4; ++ia) {
      const int atom = quad[(size_t)ca * 4 + ia];
      const size_t k = (size_t)(std::lower_bound(touched.begin(), touched.end(), atom) - touched.begin());
      for (int c = 0; c < 3; ++c)
        staged[k * 3 + c] -= d[ca].g[ia][c] * orient[ca] * lam;
    }
  }
  for (double val : staged) if (!std::isfinite(val)) return -1;
  for (size_t k = 0; k < touched.size(); ++k)
    for (int c = 0; c < 3; ++c) delta[(size_t)touched[k] * 3 + c] = staged[k * 3 + c];
  return m;
}


// ChiralAtomPotential._project's tail (scale_x, default true): after the solve, each chain's
// affected atoms are put back on their ORIGINAL centre and radius of gyration, so a correction
// cannot quietly inflate or shrink a chain. It runs inside every pass, not once at the end, and it
// covers every centre's atoms - including centres that were not violated, which therefore move.
// Returns false (leaving `delta` untouched) on invalid counts or non-finite intermediate/output values.
inline bool rescaleChains(const double* coords, size_t atoms, const int* quad, size_t centres,
                          const int* chainOf, double* delta) {
  if (centres == 0) return true;
  if (!coords || !quad || !chainOf || !delta || atoms == 0) return false;
  if (centres > std::numeric_limits<size_t>::max() / 4 ||
      atoms > std::vector<double>{}.max_size() / 3)
    return false;
  constexpr size_t UNSET = std::numeric_limits<size_t>::max();
  std::vector<size_t> localChain(atoms, UNSET);
  std::vector<int> chainIds;
  for (size_t c = 0; c < centres; ++c) {
    const int* q = quad + c * 4;
    for (int v = 0; v < 4; ++v) {
      const int a = q[v];
      if (a < 0 || (size_t)a >= atoms) return false;
      const int raw = chainOf[(size_t)a];
      if (raw < 0) continue;
      if (localChain[(size_t)a] == UNSET) {
        localChain[(size_t)a] = 0;
        chainIds.push_back(raw);
      }
    }
  }
  if (chainIds.empty()) return true;
  std::sort(chainIds.begin(), chainIds.end());
  chainIds.erase(std::unique(chainIds.begin(), chainIds.end()), chainIds.end());
  const size_t chains = chainIds.size();
  for (size_t a = 0; a < atoms; ++a) {
    if (localChain[a] == UNSET) continue;
    localChain[a] = (size_t)(std::lower_bound(chainIds.begin(), chainIds.end(), chainOf[a]) - chainIds.begin());
  }

  // Anchor each chain's original and moved coordinates at its first touched atom so centroids
  // and radii of gyration remain translation-stable under large coordinate or delta offsets.
  std::vector<char> hasRef(chains, 0);
  std::vector<double> ref(chains * 3, 0.0), dRef(chains * 3, 0.0);
  std::vector<double> count(chains, 0.0);
  std::vector<double> csum(chains * 3, 0.0), dsum(chains * 3, 0.0);
  for (size_t a = 0; a < atoms; ++a) {
    if (localChain[a] == UNSET) continue;
    const size_t ch = localChain[a];
    if (!hasRef[ch]) {
      hasRef[ch] = 1;
      for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(coords[a * 3 + c]) || !std::isfinite(delta[a * 3 + c])) return false;
        ref[ch * 3 + c] = coords[a * 3 + c];
        dRef[ch * 3 + c] = delta[a * 3 + c];
      }
    }
    count[ch] += 1.0;
    for (int c = 0; c < 3; ++c) {
      const double x0 = coords[a * 3 + c];
      const double dx = delta[a * 3 + c];
      if (!std::isfinite(x0) || !std::isfinite(dx)) return false;
      csum[ch * 3 + c] += x0 - ref[ch * 3 + c];
      dsum[ch * 3 + c] += dx - dRef[ch * 3 + c];
    }
  }
  std::vector<double> cMean(chains * 3), dMean(chains * 3);
  for (size_t ch = 0; ch < chains; ++ch) {
    const double n = std::max(count[ch], 1.0);
    for (int c = 0; c < 3; ++c) {
      cMean[ch * 3 + c] = csum[ch * 3 + c] / n;
      dMean[ch * 3 + c] = dsum[ch * 3 + c] / n;
      if (!std::isfinite(cMean[ch * 3 + c]) || !std::isfinite(dMean[ch * 3 + c])) return false;
    }
  }

  std::vector<double> rg(chains, 0.0), nRg(chains, 0.0);
  for (size_t a = 0; a < atoms; ++a) {
    if (localChain[a] == UNSET) continue;
    const size_t ch = localChain[a];
    double d0 = 0.0, d1 = 0.0;
    for (int c = 0; c < 3; ++c) {
      const double u = (coords[a * 3 + c] - ref[ch * 3 + c]) - cMean[ch * 3 + c];
      const double v = u + ((delta[a * 3 + c] - dRef[ch * 3 + c]) - dMean[ch * 3 + c]);
      if (!std::isfinite(u) || !std::isfinite(v)) return false;
      d0 += u * u;
      d1 += v * v;
    }
    if (!std::isfinite(d0) || !std::isfinite(d1)) return false;
    rg[ch] += d0;
    nRg[ch] += d1;
  }
  std::vector<double> scale(chains, 1.0);
  for (size_t ch = 0; ch < chains; ++ch) {
    const double n = std::max(count[ch], 1.0);
    rg[ch] /= n;
    nRg[ch] = std::fmax(nRg[ch] / n, 1e-12);   // clamp_min(1e-12)
    scale[ch] = std::sqrt(rg[ch] / nRg[ch]);
    if (!std::isfinite(rg[ch]) || !std::isfinite(nRg[ch]) || !std::isfinite(scale[ch])) return false;
  }

  std::vector<double> nextDelta(atoms * 3);
  for (size_t a = 0; a < atoms; ++a) {
    if (localChain[a] == UNSET) continue;
    const size_t ch = localChain[a];
    for (int c = 0; c < 3; ++c) {
      const double u = (coords[a * 3 + c] - ref[ch * 3 + c]) - cMean[ch * 3 + c];
      const double v = u + ((delta[a * 3 + c] - dRef[ch * 3 + c]) - dMean[ch * 3 + c]);
      const double nd = v * scale[ch] - u;
      if (!std::isfinite(nd)) return false;
      nextDelta[a * 3 + c] = nd;
    }
  }
  for (size_t a = 0; a < atoms; ++a) {
    if (localChain[a] == UNSET) continue;
    for (int c = 0; c < 3; ++c) delta[a * 3 + c] = nextDelta[a * 3 + c];
  }
  return true;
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
// Leaves `delta` untouched on failure.
inline int projectChiralityPasses(const double* coords, size_t atoms,
                                  const int* quad, const double* orient, size_t centres,
                                  const int* chainOf, double buffer, double* delta,
                                  int outer = 2, int inner = 10, bool scaleX = true) {
  if (outer <= 0 || inner <= 0 || centres == 0) return 0;
  if (!coords || !quad || !orient || !delta || !std::isfinite(buffer)) return -1;
  if (atoms == 0 || atoms > std::vector<double>{}.max_size() / 3 ||
      centres > (size_t)std::numeric_limits<int>::max() ||
      centres > std::numeric_limits<size_t>::max() / 4)
    return -1;
  std::vector<int> touched;
  touched.reserve(std::min(centres * 4, atoms));
  for (size_t c = 0; c < centres * 4; ++c) {
    const int a = quad[c];
    if (a < 0 || (size_t)a >= atoms) return -1;
    touched.push_back(a);
  }
  std::sort(touched.begin(), touched.end());
  touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
  const size_t size = atoms * 3;
  std::vector<double> cur(size, 0.0), at(size, 0.0), step(size, 0.0);
  for (int a : touched)
    for (int c = 0; c < 3; ++c) cur[(size_t)a * 3 + c] = delta[(size_t)a * 3 + c];
  int lastLive = 0;
  for (int o = 0; o < outer; ++o) {
    for (int i = 0; i < inner; ++i) {
      for (int a : touched) {
        for (int c = 0; c < 3; ++c) {
          const size_t k = (size_t)a * 3 + c;
          at[k] = coords[k] + cur[k];
          if (!std::isfinite(at[k])) return -1;
          step[k] = 0.0;
        }
      }
      lastLive = projectChirality(at.data(), atoms, quad, orient, centres, buffer, step.data());
      if (lastLive < 0) return -1;
      // With only this term projected, a zero step leaves the next pass identical.
      if (lastLive == 0) {
        for (int a : touched)
          for (int c = 0; c < 3; ++c) delta[(size_t)a * 3 + c] = cur[(size_t)a * 3 + c];
        return 0;
      }
      if (scaleX && chainOf && !rescaleChains(at.data(), atoms, quad, centres, chainOf, step.data()))
        return -1;
      for (int a : touched) {
        for (int c = 0; c < 3; ++c) {
          const size_t k = (size_t)a * 3 + c;
          cur[k] += step[k];
          if (!std::isfinite(cur[k])) return -1;
        }
      }
    }
  }
  for (int a : touched)
    for (int c = 0; c < 3; ++c) delta[(size_t)a * 3 + c] = cur[(size_t)a * 3 + c];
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

inline bool validPairBound(const PairBound& p) {
  return !std::isnan(p.lower) && !std::isnan(p.upper) &&
         !(std::isinf(p.lower) && p.lower > 0.0) &&
         !(std::isinf(p.upper) && p.upper < 0.0);
}

// A single undo record per active pair. First collect all three increments, so even
// overlapping update and grad buffers are read in their original state. Commit in
// pair order, reusing the increment slots for the old values of the first atom.
// The commit loop allocates nothing. Repeated endpoints require reverse undo.
struct PairGradEdit {
  int i, j;
  double stepOrOldI[3], oldJ[3];
};

inline bool applyPairGradEdits(std::vector<PairGradEdit>& edits, double* grad) {
  size_t applied = 0;
  for (auto& e : edits) {
    double* a = grad + (size_t)e.i * 3;
    double* b = grad + (size_t)e.j * 3;
    bool ok = true;
    for (int c = 0; c < 3; ++c) {
      const double step = e.stepOrOldI[c];
      e.stepOrOldI[c] = a[c];
      e.oldJ[c] = b[c];
      a[c] += step;
      b[c] -= step;
      if (!std::isfinite(a[c]) || !std::isfinite(b[c])) ok = false;
    }
    ++applied;
    if (!ok) {
      while (applied) {
        const auto& old = edits[--applied];
        for (int c = 0; c < 3; ++c) {
          grad[(size_t)old.j * 3 + c] = old.oldJ[c];
          grad[(size_t)old.i * 3 + c] = old.stepOrOldI[c];
        }
      }
      return false;
    }
  }
  return true;
}

// All pairs, including clashes, enter the preset's weight-0.5 quadratic term. Bounds can
// cross after the VDW clamp, in which case both terms of the derivative contribute.
// Leaves `grad` untouched on failure.
inline bool pairGradient(const std::vector<PairBound>& pairs, const float* x, const double* update,
                         double* grad, double weight) {
  if (!std::isfinite(weight)) return false;
  if (pairs.empty()) return true;
  if (!x || !update || !grad) return false;
  std::vector<PairGradEdit> edits;
  edits.reserve(pairs.size());
  for (const auto& p : pairs) {
    if (p.i < 0 || p.j < 0 || !validPairBound(p)) return false;
    const size_t a = (size_t)p.i * 3, b = (size_t)p.j * 3;
    double r[3], n2 = 0.0;
    for (int c = 0; c < 3; ++c) {
      r[c] = ((double)x[a + c] + update[a + c]) - ((double)x[b + c] + update[b + c]);
      if (!std::isfinite(r[c])) return false;
      n2 += r[c] * r[c];
    }
    if (!std::isfinite(n2)) return false;
    const double len = std::max(std::sqrt(n2), 1e-8);
    if (!std::isfinite(len)) return false;
    const double d = std::min(0.0, len - p.lower) + std::max(0.0, len - p.upper);
    if (!std::isfinite(d)) return false;
    if (d == 0.0) continue;
    const double f = weight * d / len;
    if (!std::isfinite(f)) return false;
    const double dx = f * r[0], dy = f * r[1], dz = f * r[2];
    if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz)) return false;
    edits.push_back({p.i, p.j, {dx, dy, dz}, {}});
  }
  return applyPairGradEdits(edits, grad);
}

// The dihedral Boltz's DihedralPotential measures, and its gradient, for one quadruple. Protenix's
// variant is dihedralPx above; this is the plain one, moved here from forceguide.cuh so that a host
// test can reach it. forceguide.cuh's dihedral() calls it.
struct DihedralG { double phi; double g[12]; };

// Use a common power of two for extreme magnitudes. Keep final gradients in input units.
inline DihedralG dihedralBoltzScaled(const double* xi, const double* xj, const double* xk, const double* xl) {
  DihedralG out{};
  if (!xi || !xj || !xk || !xl) return out;
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(xi[c]) || !std::isfinite(xj[c]) ||
        !std::isfinite(xk[c]) || !std::isfinite(xl[c])) return out;
  }
  double* g = out.g;
  double rij[3], rkj[3], rkl[3];
  int preShift = 0;
  bool diffOverflow = false;
  for (int c = 0; c < 3; ++c) {
    rij[c] = xi[c] - xj[c];
    rkj[c] = xk[c] - xj[c];
    rkl[c] = xk[c] - xl[c];
    if (!std::isfinite(rij[c]) || !std::isfinite(rkj[c]) || !std::isfinite(rkl[c]))
      diffOverflow = true;
  }
  if (diffOverflow) {
    preShift = 1;
    for (int c = 0; c < 3; ++c) {
      rij[c] = std::ldexp(xi[c], -1) - std::ldexp(xj[c], -1);
      rkj[c] = std::ldexp(xk[c], -1) - std::ldexp(xj[c], -1);
      rkl[c] = std::ldexp(xk[c], -1) - std::ldexp(xl[c], -1);
    }
  }
  double maxAbs = 0.0;
  for (int c = 0; c < 3; ++c) {
    maxAbs = std::fmax(maxAbs, std::fabs(rij[c]));
    maxAbs = std::fmax(maxAbs, std::fabs(rkj[c]));
    maxAbs = std::fmax(maxAbs, std::fabs(rkl[c]));
  }
  if (!(maxAbs > 0.0) || !std::isfinite(maxAbs)) return out;
  int exp = 0;
  (void)std::frexp(maxAbs, &exp);
  for (int c = 0; c < 3; ++c) {
    rij[c] = std::ldexp(rij[c], -exp);
    rkj[c] = std::ldexp(rkj[c], -exp);
    rkl[c] = std::ldexp(rkl[c], -exp);
  }
  const int totalExp = exp + preShift;
  auto cross = [](const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
  };
  auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  double nijk[3], njkl[3];
  cross(rij, rkj, nijk); cross(rkj, rkl, njkl);
  const double na2 = dot(nijk, nijk), nb2 = dot(njkl, njkl), nkj2 = dot(rkj, rkj);
  const double na = std::sqrt(na2), nb = std::sqrt(nb2), nkj = std::sqrt(nkj2);
  if (!(na > 0.0) || !(nb > 0.0) || !(nkj > 0.0) ||
      !std::isfinite(na) || !std::isfinite(nb) || !std::isfinite(nkj)) return out;
  double unijk[3], unjkl[3], cr[3];
  for (int c = 0; c < 3; ++c) {
    unijk[c] = nijk[c] / na;
    unjkl[c] = njkl[c] / nb;
  }
  cross(unijk, unjkl, cr);
  double cosine = dot(unijk, unjkl);
  cosine = cosine < -1.0 + 1e-8 ? -1.0 + 1e-8 : (cosine > 1.0 - 1e-8 ? 1.0 - 1e-8 : cosine);
  const double phi = (dot(rkj, cr) < 0.0 ? -1.0 : 1.0) * std::acos(cosine);

  const double a = dot(rij, rkj) / nkj2, b = dot(rkl, rkj) / nkj2;
  double gi[3], gl[3];
  for (int c = 0; c < 3; ++c) {
    gi[c] = std::ldexp(unijk[c] * (nkj / na), -totalExp);
    gl[c] = std::ldexp(-unjkl[c] * (nkj / nb), -totalExp);
  }
  double gtmp[12];
  for (int c = 0; c < 3; ++c) {
    gtmp[c] = gi[c];                                   // i
    gtmp[3 + c] = (a - 1.0) * gi[c] - b * gl[c];       // j
    gtmp[6 + c] = (b - 1.0) * gl[c] - a * gi[c];       // k
    gtmp[9 + c] = gl[c];                               // l
  }
  if (!std::isfinite(phi)) return out;
  for (int c = 0; c < 12; ++c) if (!std::isfinite(gtmp[c])) return out;
  out.phi = phi;
  for (int c = 0; c < 12; ++c) g[c] = gtmp[c];
  return out;
}

// Keep the original operation order for the common case (FALSIFY, #2069).
// Bound the differences before taking cross products. The two normals alone cannot
// bound the component parallel to rkj, which enters the projections a and b below.
inline DihedralG dihedralBoltz(const double* xi, const double* xj, const double* xk, const double* xl) {
  if (!xi || !xj || !xk || !xl) return DihedralG{};
  double rij[3], rkj[3], rkl[3];
  constexpr double limit = 1e24;
  for (int c = 0; c < 3; ++c) {
    rij[c] = xi[c] - xj[c];
    rkj[c] = xk[c] - xj[c];
    rkl[c] = xk[c] - xl[c];
    if (!(std::fabs(rij[c]) <= limit && std::fabs(rkj[c]) <= limit && std::fabs(rkl[c]) <= limit))
      return dihedralBoltzScaled(xi, xj, xk, xl);
  }
  auto cross = [](const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
  };
  auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  double nijk[3], njkl[3], cr[3];
  cross(rij, rkj, nijk); cross(rkj, rkl, njkl); cross(nijk, njkl, cr);
  const double na2 = dot(nijk, nijk), nb2 = dot(njkl, njkl), kj2 = dot(rkj, rkj);
  // Squared normal lengths are at most 12 * limit^4. The lower bounds keep
  // na2 * nb2 and all three denominators in the normal range.
  if (!(na2 >= 1e-100 && nb2 >= 1e-100 && kj2 >= 1e-100))
    return dihedralBoltzScaled(xi, xj, xk, xl);
  const double nkj = std::sqrt(kj2);
  DihedralG out{};
  double* g = out.g;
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
// many of the two were outside it, or -1 on invalid/non-finite inputs (leaving `grad` untouched).
//
// This lives here, rather than inline in the refinement loop, because a term buried in that loop
// cannot be unit-tested: an earlier version of it added no gradient at all and still reported
// itself as active on every fold.
inline int planarGradient(const int* six, const float* x, const double* update, double buffer,
                          double weight, double* grad) {
  if (!six || !x || !update || !grad || !std::isfinite(buffer) || !std::isfinite(weight)) return -1;
  double coords[6][3];
  for (int i = 0; i < 6; ++i) {
    if (six[i] < 0) return -1;
    const size_t base = (size_t)six[i] * 3;
    for (int c = 0; c < 3; ++c) {
      coords[i][c] = (double)x[base + c] + update[base + c];
      if (!std::isfinite(coords[i][c])) return -1;
    }
  }
  static constexpr int IMPROPER[2][4] = {{1, 2, 3, 0}, {4, 5, 0, 3}};
  int fired = 0;
  bool active[2] = {false, false};
  double dgrad[2][4][3] = {};
  for (int k = 0; k < 2; ++k) {
    const auto& imp = IMPROPER[k];
    const DihedralG d = dihedralBoltz(coords[imp[0]], coords[imp[1]], coords[imp[2]], coords[imp[3]]);
    const double a = d.phi < 0.0 ? -d.phi : d.phi;    // (AbsDihedralPotential's variable)
    const double flip = d.phi < 0.0 ? -1.0 : 1.0;     // (...and its gradient, flipped below zero)
    if (!(a > buffer)) continue;                      // (flat enough: no energy, no gradient)
    active[k] = true;
    ++fired;
    for (int v = 0; v < 4; ++v) {
      for (int c = 0; c < 3; ++c) {
        const double step = weight * flip * d.g[v * 3 + c];
        if (!std::isfinite(step)) return -1;
        dgrad[k][v][c] = step;
      }
    }
  }
  if (fired == 0) return 0;
  int touched[6];
  double staged[6][3];
  int nTouched = 0;
  auto stageAtom = [&](int id) -> int {
    for (int u = 0; u < nTouched; ++u) if (touched[u] == id) return u;
    const int u = nTouched++;
    touched[u] = id;
    for (int c = 0; c < 3; ++c) staged[u][c] = grad[(size_t)id * 3 + c];
    return u;
  };
  for (int k = 0; k < 2; ++k) {
    if (!active[k]) continue;
    for (int v = 0; v < 4; ++v) {
      const int u = stageAtom(six[IMPROPER[k][v]]);
      for (int c = 0; c < 3; ++c) staged[u][c] += dgrad[k][v][c];
    }
  }
  for (int u = 0; u < nTouched; ++u)
    for (int c = 0; c < 3; ++c)
      if (!std::isfinite(staged[u][c])) return -1;
  for (int u = 0; u < nTouched; ++u)
    for (int c = 0; c < 3; ++c) grad[(size_t)touched[u] * 3 + c] = staged[u][c];
  return fired;
}

// Boltz's PoseBustersPotential over the same pairs. It is a FlatBottomPotential, so the force does
// not grow with the excursion as the quadratic above does: dE/dd is -1 below the interval and +1
// above it, whatever the distance. Where the VDW clamp has crossed a pair's bounds both tests hold
// at once, and Boltz writes the derivative in two statements, the positive one last
// (FlatBottomPotential.compute_function), so +1 is what stands.
// Leaves `grad` untouched on failure.
inline bool pairGradientFlat(const std::vector<PairBound>& pairs, const float* x, const double* update,
                             double* grad, double weight) {
  if (!std::isfinite(weight)) return false;
  if (pairs.empty()) return true;
  if (!x || !update || !grad) return false;
  std::vector<PairGradEdit> edits;
  edits.reserve(pairs.size());
  for (const auto& p : pairs) {
    if (p.i < 0 || p.j < 0 || !validPairBound(p)) return false;
    const size_t a = (size_t)p.i * 3, b = (size_t)p.j * 3;
    double r[3], n2 = 0.0;
    for (int c = 0; c < 3; ++c) {
      r[c] = ((double)x[a + c] + update[a + c]) - ((double)x[b + c] + update[b + c]);
      if (!std::isfinite(r[c])) return false;
      n2 += r[c] * r[c];
    }
    if (!std::isfinite(n2)) return false;
    const double len = std::max(std::sqrt(n2), 1e-8);
    if (!std::isfinite(len)) return false;
    double dE = 0.0;
    if (len < p.lower) dE = -1.0;
    if (len > p.upper) dE = 1.0;
    if (dE == 0.0) continue;
    const double f = weight * dE / len;
    if (!std::isfinite(f)) return false;
    const double dx = f * r[0], dy = f * r[1], dz = f * r[2];
    if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz)) return false;
    edits.push_back({p.i, p.j, {dx, dy, dz}, {}});
  }
  return applyPairGradEdits(edits, grad);
}

// Rows in different connected components share no atom, so their J J^T blocks are
// independent. Group once per table and preserve input order within each block.
struct PairGroup {
  std::vector<int> atoms;
  std::vector<PairBound> pairs;
};
using PairGroups = std::vector<PairGroup>;
inline PairGroups pairGroups(size_t atoms, const std::vector<PairBound>& compact, int bit,
                             bool* ok = nullptr) {
  if (ok) *ok = false;
  if (atoms > (size_t)std::numeric_limits<int>::max()) return {};
  bool anyActive = false;
  for (const auto& p : compact) if (p.state & bit) {
    anyActive = true;
    if (p.i < 0 || p.j < 0 || (size_t)p.i >= atoms || (size_t)p.j >= atoms) return {};
  }
  if (!anyActive) {
    if (ok) *ok = true;
    return {};
  }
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
  if (ok) *ok = true;
  return groups;
}

// Only violated pairs contribute a row. Each row has +r/|r| on i and -r/|r| on j.
// Add the correction to step and report the active count, or -1 on a failed solve.
inline int projectPairsMasked(const double* coords, const PairGroups& groups, double* step, size_t atoms) {
  if (atoms > std::vector<double>{}.max_size() / 3) return -1;
  bool anyPairs = false;
  for (const auto& block : groups) {
    const auto& ids = block.atoms;
    if (!block.pairs.empty()) {
      anyPairs = true;
      if (!coords || !step) return -1;
    }
    for (int id : ids) if (id < 0 || (size_t)id >= atoms) return -1;
    for (const auto& p : block.pairs) {
      if (p.i < 0 || p.j < 0 || (size_t)p.i >= ids.size() || (size_t)p.j >= ids.size()) return -1;
      if (!validPairBound(p)) return -1;
    }
  }
  if (!anyPairs) return 0;

  // Stage only atoms touched by violated rows so satisfied blocks allocate nothing and cannot
  // fail on unrelated NaNs in `step`, while keeping full rollback if any later block fails.
  std::vector<int> touched;
  std::vector<double> staged;
  std::unordered_map<int, size_t> stagedIdx;
  auto stageAtom = [&](int id) -> size_t {
    auto it = stagedIdx.find(id);
    if (it != stagedIdx.end()) return it->second;
    const size_t u = touched.size();
    stagedIdx.emplace(id, u);
    touched.push_back(id);
    for (int c = 0; c < 3; ++c) staged.push_back(step[3 * (size_t)id + c]);
    return u;
  };

  struct Row { int i, j; double u[3]; };
  std::vector<Row> rows;
  std::vector<double> rhs, A;
  std::vector<char> used;
  int active = 0;
  for (const auto& block : groups) {
    if (block.pairs.empty()) continue;
    const auto& ids = block.atoms;
    rows.clear(); rhs.clear();
    for (const auto& p : block.pairs) {
      Row row{p.i, p.j, {}};
      double n2 = 0;
      for (int c = 0; c < 3; ++c) {
        row.u[c] = coords[3 * (size_t)ids[(size_t)p.i] + c] - coords[3 * (size_t)ids[(size_t)p.j] + c];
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
      if (ids.size() > (size_t)std::numeric_limits<int>::max() / 3) return -1;
      const int d = (int)(3 * ids.size());
      if ((size_t)d > std::vector<double>{}.max_size() / (size_t)d) return -1;
      A.assign((size_t)d * d, 0.0);
      std::vector<double> dx(d, 0.0);
      used.assign(ids.size(), 0);
      for (int a = 0; a < m; ++a) {
        const Row& r = rows[a];
        used[(size_t)r.i] = used[(size_t)r.j] = 1;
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
      for (size_t a = 0; a < ids.size(); ++a) {
        if (!used[a]) continue;
        const size_t u = stageAtom(ids[a]);
        for (int c = 0; c < 3; ++c) staged[3 * u + c] += dx[3 * a + c];
      }
      continue;
    }
    if ((size_t)m > std::vector<double>{}.max_size() / (size_t)m) return -1;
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
    for (int a = 0; a < m; ++a) {
      const size_t ui = stageAtom(ids[(size_t)rows[a].i]);
      const size_t uj = stageAtom(ids[(size_t)rows[a].j]);
      for (int c = 0; c < 3; ++c) {
        const double v = rows[a].u[c] * rhs[a];
        staged[3 * ui + c] -= v;
        staged[3 * uj + c] += v;
      }
    }
  }
  if (active > 0) {
    for (double val : staged) if (!std::isfinite(val)) return -1;
    for (size_t u = 0; u < touched.size(); ++u)
      for (int c = 0; c < 3; ++c) step[3 * (size_t)touched[u] + c] = staged[u * 3 + c];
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
    if (keys.size() / 4 > (size_t)std::numeric_limits<int>::max()) return false;
    Layout next;
    next.slot = keys;
    for (const auto& p : pairs) {
      if ((p.state & ~3) != 0) return false;
      if (p.state != 0) {
        if (!validPairBound(p)) return false;
        next.slot.push_back(p.i); next.slot.push_back(p.j);
      }
    }
    std::sort(next.slot.begin(), next.slot.end());
    next.slot.erase(std::unique(next.slot.begin(), next.slot.end()), next.slot.end());
    if (next.slot.size() > (size_t)std::numeric_limits<int>::max() ||
        next.slot.size() > std::vector<double>{}.max_size() / 3)
      return false;
    std::vector<int> chainIds;
    chainIds.reserve(next.slot.size());
    next.chain.resize(next.slot.size());
    for (size_t i = 0; i < next.slot.size(); ++i) {
      if (next.slot[i] < 0) return false;
      const size_t t = (size_t)next.slot[i] / (size_t)dense;
      if (t >= tokens || asym[t] < 0) return false;
      next.chain[i] = asym[t];
      chainIds.push_back(asym[t]);
    }
    std::sort(chainIds.begin(), chainIds.end());
    chainIds.erase(std::unique(chainIds.begin(), chainIds.end()), chainIds.end());
    for (int& cid : next.chain)
      cid = (int)(std::lower_bound(chainIds.begin(), chainIds.end(), cid) - chainIds.begin());
    auto at = [&](int i) { return (int)(std::lower_bound(next.slot.begin(), next.slot.end(), i) - next.slot.begin()); };
    next.quad.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) next.quad[i] = at(keys[i]);
    std::vector<PairBound> compact;
    for (auto p : pairs) if (p.state) {
      p.i = at(p.i); p.j = at(p.j);
      compact.push_back(p);
    }
    if (!compact.empty()) {
      bool okAngles = false, okBonds = false;
      next.angles = pairGroups(next.slot.size(), compact, 2, &okAngles);
      next.bonds = pairGroups(next.slot.size(), compact, 1, &okBonds);
      if (!okAngles || !okBonds) return false;
    }
    *this = std::move(next);
    return true;
  }

  // engine.py _project orders terms inside each outer pass. A satisfied term
  // may skip the rest of its inner loop. The other term can activate it again.
  bool project(const double* coords, const std::vector<double>& sign, double buffer, double* delta,
               int outer = 2, int inner = 10) const {
    if (sign.size() * 4 != quad.size()) return false;
    if (outer <= 0 || inner <= 0 || slot.empty()) return true;
    if (!coords || !delta) return false;
    if (!quad.empty() && !std::isfinite(buffer)) return false;
    if (angles.empty() && bonds.empty())
      return projectChiralityPasses(coords, slot.size(), quad.data(), sign.data(),
                                    sign.size(), chain.data(), buffer, delta, outer, inner) >= 0;
    const size_t size = 3 * slot.size();
    std::vector<double> nextDelta(delta, delta + size), at(size), step(size);
    for (int o = 0; o < outer; ++o) {
      if (projectChiralityPasses(coords, slot.size(), quad.data(), sign.data(),
                                 sign.size(), chain.data(), buffer, nextDelta.data(), 1, inner) < 0)
        return false;
      for (int i = 0; i < inner; ++i) {
        for (size_t k = 0; k < size; ++k) {
          at[k] = coords[k] + nextDelta[k];
          if (!std::isfinite(at[k])) return false;
        }
        std::fill(step.begin(), step.end(), 0.0);
        const int a = projectPairsMasked(at.data(), angles, step.data(), slot.size());
        if (a < 0) return false;
        if (a) {
          for (size_t k = 0; k < size; ++k) {
            at[k] += step[k];
            if (!std::isfinite(at[k])) return false;
          }
        }
        const int b = projectPairsMasked(at.data(), bonds, step.data(), slot.size());
        if (b < 0) return false;
        if (!a && !b) break;
        for (size_t k = 0; k < size; ++k) {
          nextDelta[k] += step[k];
          if (!std::isfinite(nextDelta[k])) return false;
        }
      }
    }
    std::copy(nextDelta.begin(), nextDelta.end(), delta);
    return true;
  }

  // Reuse the two buffers across samples. Commit only a complete, finite projection.
  bool apply(float* x, const std::vector<double>& sign, double buffer,
             std::vector<double>& coords, std::vector<double>& delta) const {
    if (&coords == &delta) return false;
    if (sign.size() * 4 != quad.size()) return false;
    if (!slot.empty() && !x) return false;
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
