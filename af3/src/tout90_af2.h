// cf-af2 only. The driver, its shards and both Hopper output units need one ParamsTG layout.
// build.sh sets LF_TOUT90_AF2 for the two shared units even in a joint af3 + af2 build.
#pragma once
#ifndef LF_TOUT90_AF2
#define LF_TOUT90_AF2 1
#endif
#ifndef LF_AF2_TIN_PROD8
#define LF_AF2_TIN_PROD8 1  // pass-zero E4M3 incoming product calibration above 528 tokens. Set to 0 to opt out.
#endif
#if LF_AF2_TIN_PROD8 != 0 && LF_AF2_TIN_PROD8 != 1
#error "LF_AF2_TIN_PROD8 must be 0 or 1"
#endif
