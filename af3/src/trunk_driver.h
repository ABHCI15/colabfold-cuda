#pragma once
// The two trunk drivers share declarations. The driver (af3.cu) and the confidence and affinity heads call these.
// The parameters as in trunk.cuh and pairtrack.cuh, written out: CUDA 13.2's compiler stops at "extern template decltype(f<T>) f<T>;".
// (another list than theirs matches no template: an error in both files)
#include "pair_driver.h"
#ifndef LF_TRUNK_INST
#define LF_TRUNK_INST extern template
#endif
#if LF_MOL1_NARROW_GRAPH
#define LF_TD_NARROW , Mol1NarrowGraph*
#else
#define LF_TD_NARROW
#endif
#define LF_TRUNK_ALL(T) \
  LF_TRUNK_INST void runTrunk<T>(Trunk&, const std::function<void(const char*, const float*, size_t)>& LF_TD_NARROW); \
  LF_TRUNK_INST float* singleTrack<T>(float*, const float*, const float*, int, int, int, const std::string&, const float*, int, int, float*);
LF_TRUNK_ALL(half)
LF_TRUNK_ALL(float)
#undef LF_TRUNK_ALL
#undef LF_TD_NARROW
