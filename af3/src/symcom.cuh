// boltz2's SymmetricChainCOMPotential: the centroids of chains that are copies of one entity, held
// apart. boltz/model/potentials/potentials.py SymmetricChainCOMPotential, with Potential.compute
// and compute_gradient doing the centroid reduction and the scatter back around it.
//
// Two details are Boltz's rather than the obvious choice, and both are kept here:
//
//   - a chain of a single atom takes no part (chain_sizes > 1 in compute_args), so a lone ion never
//     pushes anything; the caller applies that test, since it already holds the atom counts;
//   - the gradient is GATHERED back to the atoms, not shared among them. Boltz writes
//     `grad_atom = grad_atom[..., com_index, :]`, so every atom of a chain carries the chain's whole
//     gradient and the force on a chain grows with its atom count. Dividing by the atom count would
//     be the true derivative of a centroid, and would not be Boltz.
//
// Host-only, so the test can include it directly.
#pragma once
#include <cmath>
#include <cstddef>
#include <vector>

namespace lf {
namespace symcom {

// The centroid of every chain, over the slots that hold an atom, at the estimate plus the update so
// far. `count` comes back holding each chain's atom count.
inline void centroids(const std::vector<int>& live, const std::vector<int>& chainOf,
                      const float* x, const double* update, int chains,
                      std::vector<double>& com, std::vector<int>& count) {
  com.assign((size_t)chains * 3, 0.0);
  count.assign((size_t)chains, 0);
  for (int sl : live) {
    const int c = chainOf[(size_t)sl];
    if (c < 0 || c >= chains) continue;
    ++count[(size_t)c];
    for (int q = 0; q < 3; ++q)
      com[(size_t)c*3+q] += (double)x[(size_t)sl*3+q] + update[(size_t)sl*3+q];
  }
  for (int c = 0; c < chains; ++c)
    if (count[(size_t)c])
      for (int q = 0; q < 3; ++q) com[(size_t)c*3+q] /= count[(size_t)c];
}

// A flat bottom on each symmetric pair's centroid distance, with no upper bound: dE/dd is -1 below
// the buffer and 0 at or above it. The weight is applied here, as the other terms apply theirs.
inline bool gradient(const std::vector<int>& a, const std::vector<int>& b,
                     const std::vector<double>& com, int chains, double buffer, double weight,
                     std::vector<double>& gcom) {
  gcom.assign((size_t)chains * 3, 0.0);
  for (size_t k = 0; k < a.size(); ++k) {
    const size_t ca = (size_t)a[k] * 3, cb = (size_t)b[k] * 3;
    double r[3], len = 0;
    for (int q = 0; q < 3; ++q) { r[q] = com[ca+q] - com[cb+q]; len += r[q] * r[q]; }
    len = std::sqrt(len);
    if (!std::isfinite(len)) return false;
    if (!(len < buffer) || !(len > 0)) continue;     // (far enough apart: no energy, no gradient)
    for (int q = 0; q < 3; ++q) {
      const double g = -weight * r[q] / len;          // dE/dd = -1 below the bound
      gcom[ca+q] += g;
      gcom[cb+q] -= g;
    }
  }
  return true;
}

// Back to the atoms, gathered: see the note at the top about why this does not divide.
inline void scatter(const std::vector<int>& live, const std::vector<int>& chainOf,
                    const std::vector<double>& gcom, int chains, double* grad) {
  for (int sl : live) {
    const int c = chainOf[(size_t)sl];
    if (c < 0 || c >= chains) continue;
    for (int q = 0; q < 3; ++q) grad[(size_t)sl*3+q] += gcom[(size_t)c*3+q];
  }
}

}  // namespace symcom
}  // namespace lf
