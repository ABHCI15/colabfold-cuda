#pragma once
// Compile-time default-OFF switch for 128-unit live granularity on Hopper C=256 pairTransition
// (Protenix-2 trunk/MSA/confidence): keeps TIK=512 & TIK=1024 bit-identical and adds a single
// runtime-ti TIK=0 specialization across transIn90HaccK, goutTrans256SRK, transIn90SRK, transIn90K.
#ifndef LF_LIVE_UNITS_256_GRAN
#define LF_LIVE_UNITS_256_GRAN 0
#endif
