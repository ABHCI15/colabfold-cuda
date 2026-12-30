#pragma once
// The AF3 driver's heavy kernels compile in several source files at once (kshardN_tu.cu). Each file reads the same
// headers; a kernel's body stands in one of them and the others only declare it. LF_KSHARD is 0 in af3.cu and N in
// kshardN_tu.cu. Where it is not defined (other programs, other units) every body stands.
#ifdef LF_KSHARD
#define LF_OWN(n) (LF_KSHARD == (n))
#else
#define LF_OWN(n) 1
#endif
#if LF_OWN(0)
#define LF_PROBE {}   // (an empty kernel's body)
#else
#define LF_PROBE ;
#endif
#ifdef LF_KSHARD   // defaults that stand inside a kernel's body and are read outside it too
#ifndef LF_SPEC_RISE16
#define LF_SPEC_RISE16 4.f
#endif
#ifndef LF_FL_DIVFREE
#define LF_FL_DIVFREE 1
#endif
#ifndef LF_TC5_NOSPILL
#define LF_TC5_NOSPILL 1
#endif
#ifndef LF_HOPPER_NO_SERIAL_WAITS2
#define LF_HOPPER_NO_SERIAL_WAITS2 0
#endif
#ifndef LF_GOUT_RECIP
#define LF_GOUT_RECIP 1
#endif
#ifndef LF_TOK_5S_B8_PRE
#define LF_TOK_5S_B8_PRE 0
#endif
#ifndef LF_TRI90_UNROLL_WGMMA
#define LF_TRI90_UNROLL_WGMMA 1
#endif
#endif
#if LF_OWN(0)
#define LF_PROBE {}   // (an empty kernel's body)
#else
#define LF_PROBE ;
#endif
