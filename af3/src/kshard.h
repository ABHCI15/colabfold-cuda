#pragma once
// The heavy kernels of the five large drivers (AF3, AF2, ESMFold2, BioEmu-2, RFD4-Proteina) compile in several source
// files at once (kshardN_tu.cu). Each file reads the same headers; a kernel's body stands in one of them and the others
// only declare it. LF_KSHARD is 0 in the driver and N in kshardN_tu.cu. Where it is not defined (other programs, other
// units) every body stands. A kernel that reads a variable on the card set by the driver (LF_DT_OFF) stays in part 0.
#ifdef LF_KSHARD
#define LF_OWN(n) (LF_KSHARD == (n))
#else
#define LF_OWN(n) 1
#endif
#ifdef LF_DIFF_OWNER
#define LF_OWN_DIFF (LF_DIFF_OWNER)
#else
#define LF_OWN_DIFF LF_OWN(0)
#endif
#if LF_OWN(0)
#define LF_PROBE {}   // (an empty kernel's body)
#else
#define LF_PROBE ;
#endif
// A program's first launch from a source file loads that file's code (~10 ms each). The driver asks for the parts' code on
// a thread while the weights are read: lfShardLoad<1>() ... <5>(), one empty kernel in each. LF_KSHARD_PRELOAD=0: at first use
#ifndef LF_KSHARD_PRELOAD
#define LF_KSHARD_PRELOAD 1
#endif
#ifdef LF_KSHARD
template <int N> void lfShardLoad();
template <> void lfShardLoad<1>(); template <> void lfShardLoad<2>(); template <> void lfShardLoad<3>();
template <> void lfShardLoad<4>(); template <> void lfShardLoad<5>();
inline void lfShardLoadAll() { lfShardLoad<1>(); lfShardLoad<2>(); lfShardLoad<3>(); lfShardLoad<4>(); lfShardLoad<5>(); }
#if LF_KSHARD > 0
static __global__ void kshardTouchK() {}
template <> void lfShardLoad<LF_KSHARD>() {
  cudaFuncAttributes a;
  if (cudaFuncGetAttributes(&a, kshardTouchK) != cudaSuccess) (void)cudaGetLastError();   // (the launch itself will report it)
}
#endif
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
