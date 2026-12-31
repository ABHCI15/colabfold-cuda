#pragma once
// The trunk's host code compiles once, in trunk_driver_tu.cu. The driver (af3.cu) and the confidence and affinity heads call these.
// The parameters as in trunk.cuh and pairtrack.cuh, written out: CUDA 13.2's compiler stops at "extern template decltype(f<T>) f<T>;".
// (another list than theirs matches no template: an error in both files)
#ifndef LF_TRUNK_INST
#define LF_TRUNK_INST extern template
#endif
#if LF_MOL1_NARROW_GRAPH
#define LF_TD_NARROW , Mol1NarrowGraph*
#else
#define LF_TD_NARROW
#endif
#if LF_GT3_TIN8 || LF_ROWCOL8
#define LF_TD_NEXT , const std::string&, const std::function<void(gout90::FuseTin8&)>&
#else
#define LF_TD_NEXT
#endif
#if LF_PAIR_ROW90
#define LF_TD_ROW , PairRow90*
#else
#define LF_TD_ROW
#endif
#if (LF_GOUTW_GLU90 || LF_PAIR_COL_LN90) && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT && !LF_PAIR_FP16
#define LF_TD_COL , glu90::ColumnTransition*
#else
#define LF_TD_COL
#endif
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
#define LF_TD_TG8 , bool
#else
#define LF_TD_TG8
#endif
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
#define LF_TD_MPFA , bool
#else
#define LF_TD_MPFA
#endif
#if LF_GRID_STRIP12 && LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#define LF_TD_STRIP12 , goutgin12::GridStripPlan*
#else
#define LF_TD_STRIP12
#endif
#define LF_TRUNK_ALL(T) \
  LF_TRUNK_INST void runTrunk<T>(Trunk&, const std::function<void(const char*, const float*, size_t)>& LF_TD_NARROW); \
  LF_TRUNK_INST void pairUpdates<T>(float*, const float*, int, int, const std::string&, bool, bool, int, bool LF_TD_NEXT); \
  LF_TRUNK_INST float* singleTrack<T>(float*, const float*, const float*, int, int, int, const std::string&, const float*, int, int, float*); \
  LF_TRUNK_INST void transition<T>(float*, size_t, int, int, const std::string&, T*, size_t); \
  LF_TRUNK_INST void triangle<T>(float*, const float*, int, int, const std::string&, bool, bool); \
  LF_TRUNK_INST void gridAttention<T>(float*, const float*, int, int, int, int, const std::string&, bool, bool, bool LF_TD_ROW LF_TD_COL LF_TD_TG8 LF_TD_MPFA LF_TD_STRIP12);
LF_TRUNK_ALL(half)
LF_TRUNK_ALL(float)
#undef LF_TRUNK_ALL
#undef LF_TD_NARROW
#undef LF_TD_NEXT
#undef LF_TD_ROW
#undef LF_TD_COL
#undef LF_TD_TG8
#undef LF_TD_MPFA
#undef LF_TD_STRIP12
