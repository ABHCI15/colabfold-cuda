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
