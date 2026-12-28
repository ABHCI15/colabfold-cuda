// Hold the C++ projection to Protenix's own numbers, on the coordinates projref.py printed.
#include <cstdio>
#include <cmath>
#include <vector>
#include "../src/pxproject.cuh"

int main() {
  // exactly the coordinates projref.py printed
  const double coords[10][3] = {
      {-4.620823600468, -0.746501722516, -2.121633357093},
      {+1.999018709562, -1.768050009167, -2.551093860430},
      {-1.246449159732, -1.732883203825, -2.591254280656},
      {+3.047263246213, +0.647321132997, +4.035452062972},
      {+2.271484680043, -2.453762678002, +1.039997326358},
      {-1.905771279407, -0.183483481816, +1.112645544897},
      {-0.018892555785, -2.435375558214, -2.530930616057},
      {-2.239070366054, -3.492809807456, +2.082024914067},
      {+1.307848993470, +0.296430890976, -2.292218446395},
      {+3.745552753711, -0.619829948483, +0.480360468076}};

  // index was [4, M] column-wise: centre c is (index[0][c], index[1][c], index[2][c], index[3][c])
  const int quad[3][4] = {{0, 1, 2, 3}, {4, 5, 6, 0}, {7, 1, 2, 8}};
  const double orient[3] = {1.0, -1.0, 1.0};
  const double buffer = 0.6155;

  // what Protenix printed
  const double wantPhi[3] = {-0.723176216949, +2.940762202398, +1.802717491322};
  // from projref.py AFTER fixing it to scale the gradient by the orientation, as _project does.
  // The first set I generated omitted that and disagreed on the off-diagonal of J J^T.
  const double wantDelta[7][3] = {
      {-0.981459705669, -2.926432307073, +1.196447091601},
      {+0.003431873658, +0.119862550160, -0.172379987049},
      {-0.005840955125, -0.177374756879, +0.316703076445},
      {-0.000388160161, -0.025198955172, +0.009302556547},
      {-1.598117609997, -2.972806405604, +1.009718175435},
      {+1.258869603695, +3.093513693887, -1.260005143755},
      {+1.323504953599, +2.888436180681, -1.099785769224}};

  std::printf("##### the dihedral, under protenix's convention\n");
  double worstPhi = 0.0;
  for (int c = 0; c < 3; ++c) {
    const lf::pxproject::Dihedral d = lf::pxproject::dihedralPx(
        coords[quad[c][0]], coords[quad[c][1]], coords[quad[c][2]], coords[quad[c][3]]);
    const double e = std::fabs(d.phi - wantPhi[c]);
    if (!std::isfinite(e)) return 1;
    worstPhi = std::fmax(worstPhi, e);
    std::printf("  centre %d: ours %+.12f  theirs %+.12f  |diff| %.3e\n", c, d.phi, wantPhi[c], e);
  }
  std::printf("  worst phi error: %.3e\n\n", worstPhi);

  std::printf("##### one projection pass\n");
  std::vector<double> delta(10 * 3, 0.0);
  const int m = lf::pxproject::projectChirality(&coords[0][0], 10, &quad[0][0], orient, 3,
                                                buffer, delta.data());
  std::printf("  centres projected: %d (protenix: 2)\n", m);

  for (double val : delta) if (!std::isfinite(val)) return 1;
  double worst = 0.0;
  for (int a = 0; a < 7; ++a)
    for (int c = 0; c < 3; ++c)
      worst = std::fmax(worst, std::fabs(delta[(size_t)a * 3 + c] - wantDelta[a][c]));
  for (int a = 0; a < 10; ++a) {
    const double mag = std::fabs(delta[(size_t)a * 3]) + std::fabs(delta[(size_t)a * 3 + 1]) +
                       std::fabs(delta[(size_t)a * 3 + 2]);
    if (mag > 0.0)
      std::printf("  atom %d: %+.12f %+.12f %+.12f\n", a, delta[(size_t)a * 3],
                  delta[(size_t)a * 3 + 1], delta[(size_t)a * 3 + 2]);
  }
  // atoms 7, 8, 9 belong only to the unviolated centre and must not move
  double leak = 0.0;
  for (int a = 7; a < 10; ++a)
    for (int c = 0; c < 3; ++c) leak = std::fmax(leak, std::fabs(delta[(size_t)a * 3 + c]));

  std::printf("\n  worst delta error vs protenix: %.3e\n", worst);
  std::printf("  movement leaked onto unviolated-only atoms 7-9: %.3e (must be 0)\n", leak);
  std::printf("\n  %s\n", (worstPhi < 1e-9 && worst < 1e-9 && leak == 0.0 && m == 2) ? "MATCHES" : "DOES NOT MATCH");
  if (!(worstPhi < 1e-9 && worst < 1e-9 && leak == 0.0 && m == 2)) return 1;
  std::vector<double> singular{1,1,1,1}, rhs{1,2};
  if (lf::pxproject::solveDense(singular, rhs, 2)) return 2;
  std::vector<double> invalid{1,0,0,std::numeric_limits<double>::quiet_NaN()};
  if (lf::pxproject::solveDense(invalid, rhs, 2)) return 3;
  return 0;
}
