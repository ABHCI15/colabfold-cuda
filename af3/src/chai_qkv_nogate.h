// Single-source compile-time switch for Chai-1 132-SM zero-gate QKV (3072->2304) + tok90 noGate elision.
#pragma once
#ifndef LF_CHAI_QKV_NOGATE
#define LF_CHAI_QKV_NOGATE 1
#endif
// Opt-in Ampere (sm_80 / sm_86 / sm_87) 0-byte bit-exact Chai-1 zero-gate QKV (3072->2304) + diffAttn48K noGate elision.
// 0 = off (default, 0-line SASS diff), 1 = sm_80, 2 = sm_86/sm_87, 3 = both.
#ifndef LF_CHAI_QKV_NOGATE_SM80
#define LF_CHAI_QKV_NOGATE_SM80 0
#endif
#if LF_CHAI_QKV_NOGATE_SM80 < 0 || LF_CHAI_QKV_NOGATE_SM80 > 3
#error "LF_CHAI_QKV_NOGATE_SM80 must be in 0..3"
#endif
