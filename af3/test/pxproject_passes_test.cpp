#include <cstdio>
#include <cmath>
#include <vector>
#include "../src/pxproject.cuh"
int main(){
  const double coords[10][3] = {
      {-4.620823600468,-0.746501722516,-2.121633357093},{+1.999018709562,-1.768050009167,-2.551093860430},
      {-1.246449159732,-1.732883203825,-2.591254280656},{+3.047263246213,+0.647321132997,+4.035452062972},
      {+2.271484680043,-2.453762678002,+1.039997326358},{-1.905771279407,-0.183483481816,+1.112645544897},
      {-0.018892555785,-2.435375558214,-2.530930616057},{-2.239070366054,-3.492809807456,+2.082024914067},
      {+1.307848993470,+0.296430890976,-2.292218446395},{+3.745552753711,-0.619829948483,+0.480360468076}};
  const int quad[3][4]={{0,1,2,3},{4,5,6,0},{7,1,2,8}};
  const double orient[3]={1.0,-1.0,1.0};
  const int chainOf[10]={0,0,0,0,1,1,1,1,1,1};
  const double want[10][3]={
      {+1.501909172440,-3.313205179701,+4.488239096400},{-0.607638214950,+0.926802026626,-1.600226259322},
      {-0.162228817655,+1.326481441464,-0.790358060315},{-0.732042139835,+1.059921711610,-2.097654776763},
      {-4.660404175079,-2.496086596569,-2.406410974204},{+1.402351660390,+1.256601183438,-1.908915917907},
      {+2.450545069710,+2.173995617112,+2.482918934359},{+1.260762895046,-0.143519193245,-0.394824857672},
      {-0.453255450067,-0.790991010736,+2.227232815424},{+0.0,+0.0,+0.0}};
  std::vector<double> delta(30,0.0);
  if (lf::pxproject::projectChiralityPasses(&coords[0][0],10,&quad[0][0],orient,3,chainOf,0.6155,delta.data()) < 0) return 1;
  for (double v : delta) if (!std::isfinite(v)) return 1;
  double worst=0.0;
  for(int a=0;a<10;++a) for(int c=0;c<3;++c)
    worst=std::fmax(worst,std::fabs(delta[(size_t)a*3+c]-want[a][c]));
  for(int a=0;a<10;++a)
    std::printf("  atom %d: %+.12f %+.12f %+.12f   (protenix %+.12f %+.12f %+.12f)\n",
                a,delta[(size_t)a*3],delta[(size_t)a*3+1],delta[(size_t)a*3+2],
                want[a][0],want[a][1],want[a][2]);
  std::printf("\n  worst error over 20 passes: %.3e\n", worst);
  std::printf("  %s\n", worst < 1e-9 ? "MATCHES" : "DOES NOT MATCH");
  if (!(worst < 1e-9)) return 1;

  // Two different samples, two slots per token. Only odd slots are named and token 9 is absent.
  std::vector<int> denseQuad;
  for (const auto& q : quad) for (int a : q) denseQuad.push_back(2 * a + 1);
  lf::pxproject::Layout layout;
  if (!layout.init(denseQuad, 2, chainOf, 10) || layout.slot.size() != 9) return 2;
  std::vector<float> batch(2 * 60, -17.f);
  for (int s = 0; s < 2; ++s)
    for (int a = 0; a < 10; ++a)
      for (int c = 0; c < 3; ++c)
        batch[s * 60 + a * 6 + 3 + c] = (float)(coords[a][c] * (s ? -1.25 : 1.0));
  const auto original = batch;
  std::vector<double> input, correction;
  const std::vector<double> sign(orient, orient + 3);
  for (int s = 0; s < 2; ++s) {
    float* x = batch.data() + s * 60;
    const float* ref = original.data() + s * 60;
    std::vector<double> full(30), diff(30, 0.0);
    for (int k = 0; k < 30; ++k) full[k] = ref[6 * (k / 3) + 3 + k % 3];
    if (lf::pxproject::projectChiralityPasses(full.data(), 10, &quad[0][0], orient, 3, chainOf,
                                              0.6155, diff.data()) < 0) return 3;
    if (!layout.apply(x, sign, 0.6155, input, correction)) return 4;
    for (int k = 0; k < 30; ++k) {
      int pad = 6 * (k / 3) + k % 3;
      if (x[pad] != ref[pad] || x[pad + 3] != (float)(full[k] + diff[k])) return 5;
    }
  }
  return 0;
}
