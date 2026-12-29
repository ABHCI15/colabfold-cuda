// boltz2's SymmetricChainCOMPotential, against genuine Boltz-2 2.2.1.
//
// The case below was run through Boltz's own SymmetricChainCOMPotential.compute_gradient and the
// numbers copied back: four chains of 8, 8, 5 and 1 atoms, where chains 0 and 1 are copies of one
// entity, chain 2 is a copy of nothing and chain 3 is a lone ion. It pins the two details that are
// Boltz's rather than the obvious choice - the lone ion takes no part, and the gradient is gathered
// to the atoms rather than shared among them, so all eight atoms of a chain carry the same force.
#include <cstdio>
#include <cmath>
#include <vector>
#include "../src/symcom.cuh"

static int fail(const char* what, double got, double want) {
  std::printf("symcom_test: %s got %.9f want %.9f\n", what, got, want);
  return 1;
}

int main() {
  const int chains = 4;
  const int size[chains] = {8, 8, 5, 1};
  const double buffer = 3.0;      // a point on ExponentialInterpolation(start=1, end=5, alpha=-2)

  // 22 atoms, chain by chain. Boltz was given these coordinates exactly.
  const double xyz[22][3] = {
    {+0.638, -0.175, +0.428}, {-0.264, -0.651, -1.133}, {+0.277, -0.408, +0.139}, {-0.835, +0.586, -0.566},
    {+0.065, -0.706, +0.603}, {-0.355, -0.185, -0.299}, {+0.783, +0.634, -0.249}, {-0.309, +0.905, +1.077},
    {+2.149, +0.343, -0.361}, {+1.188, -0.600, +0.293}, {+1.805, +0.173, +0.797}, {+1.360, -0.113, -0.690},
    {+2.027, +0.869, +0.126}, {+1.471, -0.772, -0.145}, {+1.897, +0.402, +0.620}, {+1.249, +0.058, -0.428},
    {+3.146, +0.288, +0.451}, {+3.402, -0.519, -0.277}, {+2.918, +0.735, -0.608}, {+3.255, -0.146, +0.812},
    {+3.077, +0.401, -0.195}, {+4.812, -0.273, +0.336}};

  std::vector<int> live, chainOf((size_t)22);
  { int at = 0;
    for (int c = 0; c < chains; ++c)
      for (int k = 0; k < size[c]; ++k) { chainOf[(size_t)at] = c; live.push_back(at); ++at; } }

  std::vector<float> x((size_t)22 * 3);
  for (int i = 0; i < 22; ++i)
    for (int q = 0; q < 3; ++q) x[(size_t)i*3+q] = (float)xyz[i][q];
  std::vector<double> update((size_t)22 * 3, 0.0);

  std::vector<double> com, gcom;
  std::vector<int> count;
  lf::symcom::centroids(live, chainOf, x.data(), update.data(), chains, com, count);
  for (int c = 0; c < chains; ++c)
    if (count[(size_t)c] != size[c]) return fail("chain size", count[(size_t)c], size[c]);

  // chains 0 and 1 are copies; chain 3 is a lone ion, which Boltz excludes before this point, so
  // the caller never offers it - a pair naming it would be dropped by chainBig in the sampler.
  const std::vector<int> a{0}, b{1};
  if (!lf::symcom::gradient(a, b, com, chains, buffer, 1.0, gcom))
    return fail("gradient reported non-finite", 0, 0);

  std::vector<double> grad((size_t)22 * 3, 0.0);
  lf::symcom::scatter(live, chainOf, gcom, chains, grad.data());

  // Every atom of a chain carries the chain's whole gradient: that is the gather, not a share.
  for (int c = 0; c < 2; ++c) {
    const size_t first = (size_t)(c == 0 ? 0 : size[0]);
    for (int k = 1; k < size[c]; ++k) {
      const size_t at = first + (size_t)k;
      for (int q = 0; q < 3; ++q)
        if (std::fabs(grad[at*3+q] - grad[first*3+q]) > 1e-12)
          return fail("atoms of one chain disagree", grad[at*3+q], grad[first*3+q]);
    }
  }
  // ...so the magnitude is the unit vector's, not a fraction of it. Boltz reports 1.000000000136
  // on this case, in float32; an eighth of it would be what dividing by the atom count gives.
  double n2 = 0;
  for (int q = 0; q < 3; ++q) n2 += grad[(size_t)q] * grad[(size_t)q];
  if (std::fabs(std::sqrt(n2) - 1.0) > 1e-9) return fail("force magnitude", std::sqrt(n2), 1.0);

  // Boltz's own gradient on this case, chain 0's atoms (float32, hence the 1e-7 tolerance).
  const double wantG0[3] = {+0.999495387077, +0.027370925993, +0.016118433326};
  for (int q = 0; q < 3; ++q)
    if (std::fabs(grad[(size_t)q] - wantG0[q]) > 1e-7) return fail("boltz gradient", grad[(size_t)q], wantG0[q]);

  // The centroids themselves, so a change to the reduction is caught and not just the force.
  { double d2 = 0;
    for (int q = 0; q < 3; ++q) { const double r = com[(size_t)q] - com[(size_t)3+q]; d2 += r * r; }
    if (std::fabs(std::sqrt(d2) - 1.644079625) > 1e-6)
      return fail("centroid distance", std::sqrt(d2), 1.644079625); }

  // The two chains that are copies take equal and opposite force; the others take none.
  for (int q = 0; q < 3; ++q)
    if (std::fabs(grad[(size_t)q] + grad[(size_t)size[0]*3+q]) > 1e-12)
      return fail("the pair is not equal and opposite", grad[(size_t)q], -grad[(size_t)size[0]*3+q]);
  for (int at = size[0] + size[1]; at < 22; ++at)
    for (int q = 0; q < 3; ++q)
      if (grad[(size_t)at*3+q] != 0.0)
        return fail("a chain with no copy was pushed", grad[(size_t)at*3+q], 0.0);

  // Far enough apart, the term is silent: the flat bottom has no upper bound.
  {
    std::vector<double> quiet;
    if (!lf::symcom::gradient(a, b, com, chains, 0.1, 1.0, quiet)) return fail("wide buffer", 0, 0);
    for (double v : quiet) if (v != 0.0) return fail("pushed past the buffer", v, 0.0);
  }

  // The weight scales it, as the sampler applies the model's 0.5.
  {
    std::vector<double> half;
    lf::symcom::gradient(a, b, com, chains, buffer, 0.5, half);
    for (size_t k = 0; k < half.size(); ++k)
      if (std::fabs(half[k] - 0.5 * gcom[k]) > 1e-15) return fail("weight", half[k], 0.5 * gcom[k]);
  }

  std::printf("symcom_test: ok\n");
  return 0;
}
