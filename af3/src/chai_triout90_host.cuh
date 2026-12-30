// Host dispatch glue for Chai-1 shared-weight single-pass triOutDualTrans90{,F16}K.
// Included inside af3/src/pairtrack.cuh after ef2/src/pair90.cuh; active when LF_CHAI_SHARED_TRIOUT=1 (16b) or LF_CHAI_SHARED_TRIOUT8=1 (8b).
#pragma once
#if (LF_CHAI_SHARED_TRIOUT || LF_CHAI_SHARED_TRIOUT8) && defined(LF_AF3_MAIN_TU)

namespace chai_dt90 {

inline bool sharedWeightsOk(const std::string& Tn1, const std::string& Tn2) {
  static LF_TLS std::map<std::pair<std::string, std::string>, bool> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  const auto key = std::make_pair(Tn1, Tn2);
  const auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return false;
  const bool ok = verifySharedDeviceWeights(
      TRI90_F(Tn1 + "leftNormInputScale"),  TRI90_F(Tn2 + "leftNormInputScale"),
      TRI90_F(Tn1 + "leftNormInputOffset"), TRI90_F(Tn2 + "leftNormInputOffset"),
      TRI90_F(Tn1 + "centerNormScale"),     TRI90_F(Tn2 + "centerNormScale"),
      TRI90_F(Tn1 + "centerNormOffset"),    TRI90_F(Tn2 + "centerNormOffset"),
      TRI90_FH(Tn1 + "gatingLinear"),       TRI90_FH(Tn2 + "gatingLinear"),
      TRI90_FH(Tn1 + "outputProjection"),   TRI90_FH(Tn2 + "outputProjection"),
      STREAM);
  cache[key] = ok;
  return ok;
}

#if LF_CHAI_SHARED_TRIOUT
inline bool triOutDualTrans16(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
                              int L, int Lp, const std::string& Tn1, const std::string& Tn2, const std::string& TrN) {
  if (!(LF_TRIOUT_DUAL_TRANS16 && PAIR16 && hopperKernels() && tri90::use(L) && tri90::smCount() >= 114)) return false;
  if (!sharedWeightsOk(Tn1, Tn2)) return false;
  constexpr int TIK = 512;
  const tri90::TriOutW& tw = tri90::getTriOutW(Tn1, false);
  const tri90::TransW& trw = tri90::getTransW(TrN, TIK, false);
  const tri90::Grid gd = tri90::grid(L, Lp);
  launch16(prod1, prod2, pair, output, tw.wp, trw.w1, trw.w2,
           TRI90_F(Tn1 + "leftNormInputScale"), TRI90_F(Tn1 + "leftNormInputOffset"),
           TRI90_F(Tn1 + "centerNormScale"), TRI90_F(Tn1 + "centerNormOffset"),
           TRI90_F(TrN + "inputLayerNormScale"), TRI90_F(TrN + "inputLayerNormOffset"),
           gd.nr, gd.nc, gd.pr, gd.pc, tri90::smCount(), STREAM);
  return true;
}
#endif

#if LF_CHAI_SHARED_TRIOUT8
inline bool triOutDualTrans8(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
                             int L, int Lp, const std::string& Tn1, const std::string& Tn2, const std::string& TrN) {
  if (!(PAIR16 && fp8TriHopper() && tri90::outputMode(L) == 1 && tri90::smCount() >= 114)) return false;
  if (!sharedWeightsOk(Tn1, Tn2)) return false;
  constexpr int TIK = 512;
  const tri90::TriOutW& tw = tri90::getTriOutW(Tn1, true);
  const tri90::TransW& trw = tri90::getTransW(TrN, TIK, true);
  const tri90::Grid gd = tri90::grid(L, Lp);
  launch8(prod1, prod2, pair, output, tw.wp, tw.w8, trw.w1e, trw.w2e, tw.sg, trw.s1, trw.s2,
          TRI90_F(Tn1 + "leftNormInputScale"), TRI90_F(Tn1 + "leftNormInputOffset"),
          TRI90_F(Tn1 + "centerNormScale"), TRI90_F(Tn1 + "centerNormOffset"),
          TRI90_F(TrN + "inputLayerNormScale"), TRI90_F(TrN + "inputLayerNormOffset"),
          gd.nr, gd.nc, gd.pr, gd.pc, tri90::smCount(), STREAM);
  return true;
}
#endif

}  // namespace chai_dt90
#endif
