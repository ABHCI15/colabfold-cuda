#pragma once
// The trunk's host code compiles once, in trunk_driver_tu.cu. The driver (af3.cu) and the confidence and affinity heads call these.
// decltype: the parameter lists stand in trunk.cuh and pairtrack.cuh alone.
#ifndef LF_TRUNK_INST
#define LF_TRUNK_INST extern template
#endif
#define LF_TRUNK_BOTH(f) LF_TRUNK_INST decltype(f<half>) f<half>; LF_TRUNK_INST decltype(f<float>) f<float>;
LF_TRUNK_BOTH(runTrunk)
LF_TRUNK_BOTH(pairUpdates)
LF_TRUNK_BOTH(singleTrack)
LF_TRUNK_BOTH(transition)
LF_TRUNK_BOTH(triangle)
LF_TRUNK_BOTH(gridAttention)
#undef LF_TRUNK_BOTH
