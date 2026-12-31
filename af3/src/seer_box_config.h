#pragma once
// Shared by the host, producer shards and the 4x4 selector. Include after
// LF_FL_SP_SEER is defined so that all units agree on the buffer format.
#ifndef LF_FL_SP_SEER_V3
#define LF_FL_SP_SEER_V3 0
#endif
#ifndef LF_FL_SP_SEER_V3_DEFER
#define LF_FL_SP_SEER_V3_DEFER 1
#endif
#ifndef LF_FL_SP_SEER_K
#define LF_FL_SP_SEER_K 8
#endif
#if LF_FL_SP_SEER != 0
#if LF_FL_SP_SEER_V3 < 0 || LF_FL_SP_SEER_V3 > 1
#error "LF_FL_SP_SEER_V3 must be 0 or 1"
#endif
#if LF_FL_SP_SEER_V3 != 0
#ifdef LF_FL_SP_SEER_FB_TAU
#error "LF_FL_SP_SEER_FB_TAU is unused when LF_FL_SP_SEER_V3 != 0; use LF_FL_SP_SEER_{W2,PROM,DR}_X100"
#endif
#ifndef LF_FL_SP_SEER_W2_X100
#define LF_FL_SP_SEER_W2_X100 40
#endif
#ifndef LF_FL_SP_SEER_PROM_X100
#define LF_FL_SP_SEER_PROM_X100 22
#endif
#ifndef LF_FL_SP_SEER_DR_X100
#define LF_FL_SP_SEER_DR_X100 15
#endif
#if LF_FL_SP_SEER_DR_X100 < 0 || LF_FL_SP_SEER_DR_X100 > 100 || LF_FL_SP_SEER_PROM_X100 < 0 || LF_FL_SP_SEER_W2_X100 < 0
#error "v3 requires DR_X100 in 0..100, nonnegative promotion and W2"
#endif
#else
#if defined(LF_FL_SP_SEER_W2_X100) || defined(LF_FL_SP_SEER_PROM_X100) || defined(LF_FL_SP_SEER_DR_X100)
#error "LF_FL_SP_SEER_{W2,PROM,DR}_X100 are unused when LF_FL_SP_SEER_V3 == 0; set LF_FL_SP_SEER_V3=1 or use LF_FL_SP_SEER_FB_TAU"
#endif
#ifndef LF_FL_SP_SEER_FB_TAU
#define LF_FL_SP_SEER_FB_TAU 12
#endif
#endif
#endif
