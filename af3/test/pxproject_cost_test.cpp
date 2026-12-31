#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include "../src/pxproject.cuh"
// 426 centres on 400 residues, as the fold reports: how big is each pass's solve really?
int main(){
  const int C=426, N=C*3+4;            // a few atoms per centre
  std::vector<double> x((size_t)N*3);
  unsigned s=99; auto rnd=[&](){ s=s*1664525u+1013904223u; return ((double)(s>>8)/8388608.0)-1.0; };
  for(size_t k=0;k<x.size();++k) x[k]=rnd()*8.0;
  std::vector<int> quad((size_t)C*4);
  std::vector<double> orient((size_t)C);
  std::vector<int> chain((size_t)N);
  for(int c=0;c<C;++c){
    for(int a=0;a<4;++a) quad[(size_t)c*4+a]=(c*3+a)%N;   // neighbouring centres share atoms
    orient[(size_t)c]= (c%2)? -1.0 : 1.0;
  }
  for(int a=0;a<N;++a) chain[(size_t)a]=a/(N/2);
  const double buf=0.6155;
  std::printf("  pass  violated at entry\n");
  std::vector<double> delta((size_t)N*3,0.0), at((size_t)N*3);
  int vFirst=-1;
  const auto t0=std::chrono::steady_clock::now();
  for(int p=0;p<20;++p){
    for(size_t k=0;k<at.size();++k) at[k]=x[k]+delta[k];
    const int v=lf::pxproject::countViolated(at.data(),quad.data(),orient.data(),C,buf);
    if(p<6||p==19) std::printf("  %-5d %d\n",p+1,v);
    if(p==0) vFirst=v;
    std::vector<double> step((size_t)N*3,0.0);
    lf::pxproject::projectChirality(at.data(),N,quad.data(),orient.data(),C,buf,step.data());
    lf::pxproject::rescaleChains(at.data(),N,quad.data(),C,chain.data(),step.data());
    for(size_t k=0;k<delta.size();++k) delta[k]+=step[k];
  }
  const double el=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
  std::printf("\n  20 passes took %.4f s (%.2f ms)\n", el, el*1000.0);
  // The last count above is the entry to pass 20. Check its output too,
  // outside the timed loop. Non-finite values can make comparisons false.
  for(size_t k=0;k<at.size();++k){
    at[k]=x[k]+delta[k];
    if(!std::isfinite(at[k])){ std::printf("FAIL non-finite result at %zu\n", k); return 1; }
  }
  const int vLast=lf::pxproject::countViolated(at.data(),quad.data(),orient.data(),C,buf);
  // The probe reported these counts without checking them, so a solve that
  // stopped reducing violations - or a countViolated that returned a constant -
  // printed its numbers and still exited 0. The entry count is pure fixture
  // arithmetic and is identical on x86-64/gcc-11 and arm64/clang; the count
  // after the solve may vary by platform because the passes' double
  // arithmetic diverges once the solve plateaus, so it is bounded, not pinned.
  int bad=0;
  if(vFirst!=295){ std::printf("FAIL entry violations %d, expected 295\n", vFirst); bad=1; }
  if(vLast<0||vLast*4>vFirst){ std::printf("FAIL 20 passes took violations %d -> %d, short of a four-fold cut\n", vFirst, vLast); bad=1; }
  if(vLast>40){ std::printf("FAIL %d violations still open after 20 passes\n", vLast); bad=1; }
  if(bad) return 1;
  std::printf("  cost gate ok (%d -> %d violations)\n", vFirst, vLast);
  return 0;
}
