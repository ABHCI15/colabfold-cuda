#pragma once

// A driver without an sm_90 image never passes hopperKernels(). Its
// runtime branches can still refer to host launchers at link time. Keep the
// actual prototypes (including their default arguments) in both builds.
// The 8-bit flash dispatcher and the Blackwell selector remain linked.
#if defined(LF_BUILD_NO_H90_ATTN) && defined(LF_FLASH90_LINKED)
#define LF_H90_LAUNCH(decl) inline decl { \
  fprintf(stderr, "%s requires an sm_90a image\n", __func__); \
  lfExit(1); \
}
#define LF_H90_TRY(decl) inline decl { return false; }
#else
#define LF_H90_LAUNCH(decl) decl
#define LF_H90_TRY(decl) decl
#endif

// Non-sm_120/sm_121 builds omit the sm_120-only MXFP8/MPFA translation units.
// Questions and fallible try-launchers return false/0/fallback; void actions stop loudly.
#if defined(LF_BUILD_NO_SM120)
#include <cstdio>
#include <cstdlib>
#define LF_SM120_ACTION(...) inline __VA_ARGS__ { \
  std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); \
  std::exit(1); \
}
#define LF_SM120_FALSE(...) inline __VA_ARGS__ { return false; }
#define LF_SM120_ZERO(...) inline __VA_ARGS__ { return 0; }
#define LF_SM120_RET(val, ...) inline __VA_ARGS__ { return (val); }
#define LF_SM120_NOOP(...) inline __VA_ARGS__ {}
#else
#define LF_SM120_ACTION(...) __VA_ARGS__
#define LF_SM120_FALSE(...) __VA_ARGS__
#define LF_SM120_ZERO(...) __VA_ARGS__
#define LF_SM120_RET(val, ...) __VA_ARGS__
#define LF_SM120_NOOP(...) __VA_ARGS__
#endif

// Non-sm_100 builds omit the sm_100a tcgen05 translation units.
// Questions and fallible try-launchers return false, error-returning launchers return
// cudaErrorNotSupported, warmups are no-ops, and unreachable void actions stop loudly.
#if defined(LF_BUILD_NO_SM100)
#include <cstdio>
#include <cstdlib>
#define LF_SM100_ACTION(...) inline __VA_ARGS__ { \
  std::fprintf(stderr, "%s requires an sm_100a image\n", __func__); \
  std::exit(1); \
}
#define LF_SM100_FALSE(...) inline __VA_ARGS__ { return false; }
#define LF_SM100_NOOP(...) inline __VA_ARGS__ {}
#define LF_SM100_UNSUP(...) inline __VA_ARGS__ { return cudaErrorNotSupported; }
#else
#define LF_SM100_ACTION(...) __VA_ARGS__
#define LF_SM100_FALSE(...) __VA_ARGS__
#define LF_SM100_NOOP(...) __VA_ARGS__
#define LF_SM100_UNSUP(...) __VA_ARGS__
#endif

// Builds excluding both sm_89 and sm_120/sm_121 omit shared sm_89+sm_120 units.
#if defined(LF_BUILD_NO_SM89_120)
#include <cstdio>
#include <cstdlib>
#define LF_SM89_120_ACTION(...) inline __VA_ARGS__ { \
  std::fprintf(stderr, "%s requires an sm_89 or sm_120a/sm_121a image\n", __func__); \
  std::exit(1); \
}
#define LF_SM89_120_FALSE(...) inline __VA_ARGS__ { return false; }
#else
#define LF_SM89_120_ACTION(...) __VA_ARGS__
#define LF_SM89_120_FALSE(...) __VA_ARGS__
#endif

// Builds targeting only pre-Hopper (< sm_90) omit sm_90+ TMA fused OPM units.
#if defined(LF_BUILD_NO_SM90PLUS)
#include <cstdio>
#include <cstdlib>
#define LF_SM90PLUS_ACTION(...) inline __VA_ARGS__ { \
  std::fprintf(stderr, "%s requires an sm_90a+ image\n", __func__); \
  std::exit(1); \
}
#define LF_SM90PLUS_FALSE(...) inline __VA_ARGS__ { return false; }
#else
#define LF_SM90PLUS_ACTION(...) __VA_ARGS__
#define LF_SM90PLUS_FALSE(...) __VA_ARGS__
#endif

// Non-sm_89 builds omit strictly sm_89 Ada translation units.
#if defined(LF_BUILD_NO_SM89)
#include <cstdio>
#include <cstdlib>
#define LF_SM89_ACTION(...) inline __VA_ARGS__ { \
  std::fprintf(stderr, "%s requires an sm_89 image\n", __func__); \
  std::exit(1); \
}
#define LF_SM89_FALSE(...) inline __VA_ARGS__ { return false; }
#else
#define LF_SM89_ACTION(...) __VA_ARGS__
#define LF_SM89_FALSE(...) __VA_ARGS__
#endif

// Builds without sm_89 (and without explicit LF_FG2R64_ADA_SM8X) omit fg2r64_ada_tu.cu.
#if defined(LF_BUILD_NO_FG2R64_ADA)
#include <cstdio>
#include <cstdlib>
#define LF_FG2R64_ADA_ACTION(...) inline __VA_ARGS__ { \
  std::fprintf(stderr, "%s requires an sm_89 image (or LF_FG2R64_ADA_SM8X)\n", __func__); \
  std::exit(1); \
}
#define LF_FG2R64_ADA_ZERO(...) inline __VA_ARGS__ { return 0; }
#define LF_FG2R64_ADA_NOOP(...) inline __VA_ARGS__ {}
#else
#define LF_FG2R64_ADA_ACTION(...) __VA_ARGS__
#define LF_FG2R64_ADA_ZERO(...) __VA_ARGS__
#define LF_FG2R64_ADA_NOOP(...) __VA_ARGS__
#endif

// Non-sm_86 builds omit strictly sm_86 translation units.
#if defined(LF_BUILD_NO_SM86)
#include <cstdio>
#include <cstdlib>
#define LF_SM86_ACTION(...) inline __VA_ARGS__ { \
  std::fprintf(stderr, "%s requires an sm_86 image\n", __func__); \
  std::exit(1); \
}
#define LF_SM86_FALSE(...) inline __VA_ARGS__ { return false; }
#define LF_SM86_NOOP(...) inline __VA_ARGS__ {}
#else
#define LF_SM86_ACTION(...) __VA_ARGS__
#define LF_SM86_FALSE(...) __VA_ARGS__
#define LF_SM86_NOOP(...) __VA_ARGS__
#endif
