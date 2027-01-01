// Separate translation unit for Hopper C=128 triangle-input kernels (tin90.cuh).
#include "tu_common.cuh"
#include "tr90_ptx.cuh"
#define LF_GIN90 LF_TR90

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
thread_local bool gPdl = true;
}

#define STREAM gStream

template <class K>
static inline void smemAttrNamed(K fn, size_t bytes, const char* name) {
  bool r = false;
  lf_tu::setSmemOnce(fn, r, bytes, name);
}

template <int BIT, class... KA, class... A>
static inline void trunkPdlLaunch(void (*k)(KA...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  lf_tu::launchPdl(k, grid, block, smem, gStream, gPdl, std::forward<A>(args)...);
}

#define LF_TIN90_TU 1
#include "tin90.cuh"

namespace tin90 {

bool tu_launchThreeP(bool p16, const Params& p, int sms, bool swz, bool fold, bool n64pp, bool hacc64, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (p16) return launchThreeSwzFold<true>(p, sms, swz, fold, n64pp, hacc64);
  return launchThreeSwzFold<false>(p, sms, swz, fold, n64pp, hacc64);
}

bool tu_launchThreeE(bool p16, const EdgeParams& p, int sms, bool swz, bool fold, bool n64pp, bool hacc64, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (p16) return launchThreeSwzFold<true>(p, sms, swz, fold, n64pp, hacc64);
  return launchThreeSwzFold<false>(p, sms, swz, fold, n64pp, hacc64);
}

// Two warpgroups: mode 1, with the gating linear (t2). Without it cf-af3 always takes three; modes 0, 2 and 3 were the
// forms for packed weights, which only cf-af2 has (its own, in tin90.cuh).
void tu_launchTin2Wg(int mode, const Params* p, const EdgeParams*, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (mode != 1) { fprintf(stderr, "tin90: two-warpgroup form %d is cf-af2's alone\n", mode); std::exit(1); }
  static LF_TLS bool a = false;
  constexpr int SM = Lay<true, 2>::SMEM;
  lf_tu::setSmemOnce((tin90K<true, 2>), a, (size_t)SM, "tin90::tin90K");
  tin90K<true, 2><<<(unsigned)std::min((p->tiles + R - 1) / R, sms), NTHR, SM, gStream>>>(*p);
}

}  // namespace tin90
