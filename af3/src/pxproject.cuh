// protenix2's constraint projection: the half of its guidance that is not a gradient step.
//
// Protenix applies ChiralAtomPotential and PairwiseDistancePotential by projection rather than by
// gradient, and the shipped preset gives chirality weight 0 with enable_projection true - so the
// term is enforced here and nowhere else. Transcribed from protenix/tfg/potentials.py
// (_dihedral_value_and_grad, _solve_constraint_projection) and engine.py (_project).
//
//     dx = -J^T (J J^T + eps I)^-1 v        eps 1e-8
//
// v is each violated constraint's signed violation, J = dv/dx its Jacobian. Protenix builds J
// densely as [m, N*3] and calls torch.linalg.solve. Each row touches only its 4 atoms, so J J^T is
// assembled here from the shared atoms instead: entry (a,b) is the dot of the two rows over the
// atoms they have in common. Same matrix, without the N*3 columns of zeros.
//
// 🔴 THE DIHEDRAL IS NOT THE ONE WE USE FOR BOLTZ. Protenix takes r_ij = x_j - x_i where Boltz (and
// our forceguide.cuh dihedral) takes x_i - x_j. That flips sign(ipr) and so the sign of phi. Do not
// reuse one for the other; the orientations are derived under each model's own convention.
#pragma once
#include <cmath>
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
// torch.linalg.solve, which is an LU solve; m is the number of VIOLATED constraints, so for
// chirality it is tens at most and a dense solve costs nothing.
inline bool solveDense(std::vector<double>& A, std::vector<double>& v, int m) {
  for (int col = 0; col < m; ++col) {
    int piv = col;
    double best = std::fabs(A[(size_t)col * m + col]);
    for (int r = col + 1; r < m; ++r) {
      const double cand = std::fabs(A[(size_t)r * m + col]);
      if (cand > best) { best = cand; piv = r; }
    }
    if (best < 1e-300) return false;            // singular even with eps I: leave the step alone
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
  }
  return true;
}

// One projection pass over the violated chiral centres. `quad` is 4 atom indices per centre,
// `orient` its reference handedness, `buffer` the model's tolerance (0.6155 for protenix2).
// Adds the step into `delta`, which is 3 doubles an atom, as Protenix's _project returns delta_x.
inline int projectChirality(const double* coords, size_t atoms,
                            const int* quad, const double* orient, size_t centres,
                            double buffer, double* delta, double eps = 1e-8) {
  std::vector<Dihedral> d(centres);
  std::vector<int> live;
  live.reserve(centres);
  for (size_t c = 0; c < centres; ++c) {
    const int* q = quad + c * 4;
    d[c] = dihedralPx(coords + (size_t)q[0] * 3, coords + (size_t)q[1] * 3,
                      coords + (size_t)q[2] * 3, coords + (size_t)q[3] * 3);
    // value = phi * orientation - buffer, active where it is negative
    if (d[c].phi * orient[c] - buffer < 0.0) live.push_back((int)c);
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

  if (!solveDense(A, v, m)) return 0;           // v now holds lambda

  // dx = -J^T lambda, scattered back onto the atoms
  for (int a = 0; a < m; ++a) {
    const int ca = live[(size_t)a];
    const double lam = v[(size_t)a];
    for (int ia = 0; ia < 4; ++ia) {
      const int atom = quad[(size_t)ca * 4 + ia];
      if (atom < 0 || (size_t)atom >= atoms) continue;
      for (int c = 0; c < 3; ++c)
        delta[(size_t)atom * 3 + c] -= d[ca].g[ia][c] * orient[ca] * lam;
    }
  }
  return m;
}

}  // namespace pxproject
}  // namespace lf
