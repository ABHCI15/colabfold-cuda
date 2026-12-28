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

  const lf::pxproject::PairBounds b =
      lf::pxproject::pairBounds(idx,7,lb,ub,isBond,isAngle,rad,0.05,0.05,0.05);
  double worstB=0.0;
  std::printf("  pair state  lower (ours / theirs)        upper\n");
  for(int m=0;m<7;++m){
    worstB=std::fmax(worstB,std::fabs(b.lower[m]-wantLo[m]));
    if(std::isfinite(wantUp[m])) worstB=std::fmax(worstB,std::fabs(b.upper[m]-wantUp[m]));
    else if(!std::isinf(b.upper[m])) worstB=1e9;
    std::printf("  %d    %d      %+.9f / %+.9f   %s\n",m,b.state[m],b.lower[m],wantLo[m],
                std::isinf(b.upper[m])?"inf":"finite");
  }
  std::printf("  worst bound error: %.3e\n\n", worstB);

  std::vector<double> delta(36,0.0);
  lf::pxproject::projectPairs(&coords[0][0],12,idx,7,b,isBond,isAngle,delta.data());
  double worst=0.0;
  for(int a=0;a<12;++a) for(int c=0;c<3;++c)
    worst=std::fmax(worst,std::fabs(delta[(size_t)a*3+c]-wantDelta[a][c]));
  for(int a=0;a<12;++a){
    const double mag=std::fabs(delta[(size_t)a*3])+std::fabs(delta[(size_t)a*3+1])+std::fabs(delta[(size_t)a*3+2]);
    if(mag>1e-14) std::printf("  atom %d: %+.12f %+.12f %+.12f\n",a,delta[(size_t)a*3],delta[(size_t)a*3+1],delta[(size_t)a*3+2]);
  }
  std::printf("\n  worst delta error: %.3e\n", worst);
  std::printf("  %s\n",(worstB<1e-9&&worst<1e-9)?"MATCHES":"DOES NOT MATCH");
  return 0;
}
