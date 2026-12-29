// boltz2's PlanarBondPotential, against genuine Boltz-2 2.2.1.
//
// This test exists because the term shipped once applying NO GRADIENT AT ALL and still announced
// itself on every fold ("planar bonds: 14 bond(s), 28 improper(s)"). Counting what a term finds
// says nothing about whether it moves anything, so the first case below asserts a non-zero force
// before it asserts the right one.
//
// The expected numbers are from Boltz's own PlanarBondPotential.compute_gradient on these exact
// coordinates, and the improper positions from its compute_args, not from re-deriving the formula.
#include <cstdio>
#include <cmath>
#include <vector>
#include "../src/pxproject.cuh"

using lf::pxproject::planarGradient;

static int fail(const char* what, double got, double want) {
  std::printf("planarbond_test: %s got %.9f want %.9f\n", what, got, want);
  return 1;
}

int main() {
  const double BUFFER = 0.26180;      // Boltz's shipped buffer, 15 degrees

  // A deliberately twisted tetrasubstituted alkene. Boltz measures |phi| = 2.403311 on the first
  // improper and 0.439189 on the second, so both are outside the buffer and both must pull.
  const float twisted[18] = {
    +0.918414f, -1.150049f, +0.188144f,    // 0  C1
    -1.015496f, +0.976308f, -0.097019f,    // 1  substituent a
    -1.668994f, -1.284370f, -0.389346f,    // 2  substituent b
    +2.835350f, +0.101604f, -0.158684f,    // 3  C2
    +1.973421f, +0.849379f, -0.474818f,    // 4  substituent c
    +1.924140f, -0.933125f, -0.107349f};   // 5  substituent d
  const int six[6] = {0, 1, 2, 3, 4, 5};

  // Boltz's gradient on this case, atom by atom.
  const double want[6][3] = {
    {+0.580651521683, -1.030568242073, -0.223561286926},
    {+0.006275555119, +0.062920555472, -0.500617623329},
    {-0.128861024976, +0.278307586908, +0.844123899937},
    {+0.226912230253, +0.083765149117, +1.766851663589},
    {-0.136656761169, -0.108532443643, -0.544792294502},
    {-0.548321485519, +0.714107394218, -1.342004418373}};

  std::vector<double> update(18, 0.0), grad(18, 0.0);
  const int fired = planarGradient(six, twisted, update.data(), BUFFER, 1.0, grad.data());
  if (fired != 2) return fail("impropers outside the buffer", fired, 2);

  // The force exists at all. A term that adds nothing passes every count-based check there is.
  double worst = 0;
  for (double v : grad) worst = std::fmax(worst, std::fabs(v));
  if (!(worst > 1e-6)) return fail("a twisted bond produced no force", worst, 1.0);

  // ...and it is Boltz's force. They compute in float32 and this in double, so the agreement is
  // to about 1e-6 on components of order one - the largest gap here is 1.2e-6 on -1.0305682.
  for (int a = 0; a < 6; ++a)
    for (int c = 0; c < 3; ++c)
      if (std::fabs(grad[(size_t)a*3+c] - want[a][c]) > 1e-5)
        return fail("boltz gradient", grad[(size_t)a*3+c], want[a][c]);

  // A planar bond is left alone: the flat bottom has no lower bound.
  {
    const float flat[18] = {
      +0.000f, +0.000f, +0.000f,  -0.760f, +1.180f, +0.000f,  -0.760f, -1.180f, +0.000f,
      +1.340f, +0.000f, +0.000f,  +2.100f, +1.150f, +0.000f,  +2.100f, -1.150f, +0.000f};
    std::vector<double> u(18, 0.0), g(18, 0.0);
    if (planarGradient(six, flat, u.data(), BUFFER, 1.0, g.data()) != 0)
      return fail("a flat bond fired", 1, 0);
    for (double v : g) if (v != 0.0) return fail("a flat bond was pushed", v, 0.0);
  }

  // The weight scales it, as the sampler applies the model's 0.05.
  {
    std::vector<double> u(18, 0.0), g1(18, 0.0), g2(18, 0.0);
    planarGradient(six, twisted, u.data(), BUFFER, 1.0, g1.data());
    planarGradient(six, twisted, u.data(), BUFFER, 0.05, g2.data());
    for (size_t k = 0; k < g1.size(); ++k)
      if (std::fabs(g2[k] - 0.05 * g1[k]) > 1e-12) return fail("weight", g2[k], 0.05 * g1[k]);
  }

  // The update is added to the estimate before the angle is measured, as the loop expects.
  {
    std::vector<double> u(18, 0.0), g(18, 0.0);
    for (int k = 0; k < 18; ++k) u[(size_t)k] = 0.0;
    const float flat[18] = {
      +0.000f, +0.000f, +0.000f,  -0.760f, +1.180f, +0.000f,  -0.760f, -1.180f, +0.000f,
      +1.340f, +0.000f, +0.000f,  +2.100f, +1.150f, +0.000f,  +2.100f, -1.150f, +0.000f};
    u[14] = 1.6;                                   // lift substituent c out of the z = 0 plane
    if (planarGradient(six, flat, u.data(), BUFFER, 1.0, g.data()) == 0)
      return fail("the update was not applied before measuring", 0, 1);
  }

  std::printf("planarbond_test: ok\n");
  return 0;
}
