#include <cstdio>
#include <cmath>
#include <vector>
#include "../src/pxproject.cuh"
int main(){
  const double coords[12][3]={
    {-0.498063286704,-1.140848442944,-1.166509044633},{-0.478723728071,-0.404637551136,-0.576288002166},
    {+1.502965217049,+1.858273130317,-0.272901505574},{+0.023892741635,-0.076151612153,+0.876819376143},
    {-1.998534105970,+0.511220963292,+0.951121158950},{+1.689957840820,+1.285625120761,+0.598377306682},
    {+0.918241344335,+2.511549543898,-3.308739889105},{-0.310639185487,+0.581933977938,-0.583659738519},
    {-0.676527526793,-0.358503338013,-0.766794941648},{-0.056277744769,+2.192150228571,+1.352215852216},
    {-1.662342135279,+1.205440396707,+0.778120241718},{+1.139554979423,-1.269682677049,+1.732879825020}};
  // index is [2, M]: all i's then all j's
  const int idx[14]={0,1,2,0,3,5,6, 1,2,3,2,4,6,7};
  const int isBond[7] ={1,1,1,0,0,1,0};
  const int isAngle[7]={0,0,1,1,0,1,0};
  const double lb[7]={1.3,1.4,1.5,2.3,2.5,1.45,3.0};
  const double ub[7]={1.6,1.7,1.8,2.9,3.1,1.75,4.0};
  const double rad[12]={1.7,1.55,1.52,1.7,1.55,1.7,1.52,1.7,1.7,1.7,1.7,1.7};
  const double wantLo[7]={1.235,1.330,1.425,2.185,2.375,1.3775,2.850};
  const double wantUp[7]={1.680,1.785,1.890,3.045,INFINITY,1.8375,INFINITY};
  const double wantDelta[12][3]={
    {+0.126916044550,+0.091355475199,-0.024623962547},{+0.261333406201,+0.381262770626,+0.138537581281},
    {-0.478465221011,-0.592437798230,-0.055515218082},{+0.090215770261,+0.119819552406,-0.058398400653},
    {0,0,0},{-0.215708925539,+0.342668377974,-1.092110970928},
    {+0.215708925539,-0.342668377974,+1.092110970928},{0,0,0},
    {0,0,0},{0,0,0},{0,0,0},{0,0,0}};

  using namespace lf::pxproject;
  std::vector<PairBound> bounds;
  for (int k = 0; k < 7; ++k) {
    const int i = idx[k], j = idx[k+7];
    auto p = pairBound(i, j, lb[k], ub[k], isBond[k], isAngle[k], 0.35 + 0.5 * (rad[i] + rad[j]),
                       0.05, 0.05, 0.05);
    if (!(std::fabs(p.lower - wantLo[k]) < 1e-9) || p.state != isBond[k]+2*isAngle[k]) return 1;
    if (std::isfinite(wantUp[k]) ? !(std::fabs(p.upper - wantUp[k]) < 1e-9) : p.upper != INFINITY) return 2;
    bounds.push_back(p);
  }
  const int chain[12] = {};
  Layout layout;
  if (!layout.init({}, 1, chain, 12, bounds)) return 3;
  if (layout.angles.size() != 2 || layout.bonds.size() != 2 ||
      layout.slot != std::vector<int>{0,1,2,3,5,6}) return 4;
  std::vector<double> at, delta;
  for (int i : layout.slot) for (double v : coords[i]) at.push_back(v);
  delta.assign(at.size(), 0.0);
  // The seven-row fixture includes both masks, disconnected blocks and two unprojected clashes.
  if (!layout.project(at.data(), {}, 0.6155, delta.data(), 1, 1)) return 5;
  for (size_t k = 0; k < delta.size(); ++k)
    if (!(std::fabs(delta[k] - wantDelta[layout.slot[k/3]][k%3]) < 1e-9)) return 6;

  // The preset uses zero relative buffers. A clash has just a floor, a bond gets a ceiling.
  auto clash = pairBound(0,1,0.1,1.1,false,false,2.0);
  auto bond = pairBound(0,1,1.0,3.0,true,false,2.0);
  auto angle = pairBound(0,1,1.0,3.0,false,true,2.0);
  if (clash.lower != 2 || clash.upper != INFINITY || bond.upper != 2 || angle.lower != 2 || angle.upper != 3) return 7;
  const float x[6] = {0,0,0,1,0,0};
  double update[6] = {}, grad[6] = {};
  if (!pairGradient({clash}, x, update, grad, 0.5) || grad[0] != 0.5 || grad[3] != -0.5) return 8;

  // A satisfied centre is disturbed in the first pair phase. The second chiral phase must run,
  // then the last bond pass can violate that centre again. Independent dense J J^T calculation.
  if (!layout.init({0,1,2,3}, 1, chain, 4, {{0,3,1,0.2,0.4}})) return 9;
  const double initial[12] = {0,1,0, 0,0,0, 1,0,0, 1,0,1};
  const double want[12] = {0.40542912991444,-0.38455383960862,0.36622196200262,
                           0.00143885088664,0.00071942516204,0.01761245244396,
                          -0.00143885088664,0.01761245244396,0.00071942516204,
                          -0.40542912991444,0.36622196200262,-0.38455383960862};
  delta.assign(12, 0.0);
  if (!layout.project(initial, {1.0}, 0.6155, delta.data())) return 10;
  for (size_t k = 0; k < 12; ++k)
    if (!(std::fabs(delta[k] - want[k]) < 1e-9)) return 11;

  // A failed solve must not publish a partial sample.
  if (!layout.init({}, 2, chain, 2, {{1,3,1,1,2}})) return 12;
  float sample[12] = {9,9,9, 0,0,0, 8,8,8, 5,0,0};
  if (!layout.apply(sample, {}, 0.6155, at, delta) || sample[0] != 9 || sample[6] != 8 ||
      sample[3] != 1.5f || sample[9] != 3.5f) return 13;
  sample[9] = std::numeric_limits<float>::quiet_NaN();
  if (layout.apply(sample, {}, 0.6155, at, delta) || sample[3] != 1.5f) return 14;
  // Eight collinear points, all 28 distances active. Check the coordinate-space
  // branch against the complete graph Laplacian, whose nonzero eigenvalue is 8.
  std::vector<PairBound> dense;
  double line[24] = {}, move[24] = {};
  for (int i = 0; i < 8; ++i) {
    line[3*i] = i;
    for (int j = i + 1; j < 8; ++j) dense.push_back({i,j,2,0.,0.5*(j-i)});
  }
  auto groups = pairGroups(8, dense, 2);
  if (projectPairsMasked(line, groups, move, 8) != 28) return 15;
  for (int i = 0; i < 8; ++i) {
    const double expected = -(i - 3.5) * 4 / (8 + 1e-8);
    if (!(std::fabs(move[3*i] - expected) < 2e-6) || move[3*i+1] || move[3*i+2]) return 16;
  }
  return 0;
}
