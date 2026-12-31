// Full ESMFold2 MSA value and gate projection, opt in on native SM100.
#pragma once
#ifndef LF_TC5_EF2_PWA_VG
#define LF_TC5_EF2_PWA_VG 0
#endif
#if LF_TC5_EF2_PWA_VG != 0 && LF_TC5_EF2_PWA_VG != 1
#error "LF_TC5_EF2_PWA_VG must be 0 or 1"
#endif
// An unknown identifier in a preprocessor expression also evaluates to zero.
#define LF_PWA_TEXT_I(x) #x
#define LF_PWA_TEXT(x) LF_PWA_TEXT_I(x)
static_assert(sizeof(LF_PWA_TEXT(LF_TC5_EF2_PWA_VG)) == 2 &&
              (LF_PWA_TEXT(LF_TC5_EF2_PWA_VG)[0] == '0' || LF_PWA_TEXT(LF_TC5_EF2_PWA_VG)[0] == '1'),
              "LF_TC5_EF2_PWA_VG must be 0 or 1");
#undef LF_PWA_TEXT
#undef LF_PWA_TEXT_I

// The host and all device passes see the same virtual target list. Omit
// even the registration on single-target builds for other architectures.
// Keep mixed lists eligible and check the loaded image before dispatch.
#define LF_PWA_ARCH_I(first, second, ...) ((first) == 1000 || ((first) < 1000 && (second) != 0))
#define LF_PWA_ARCH(...) LF_PWA_ARCH_I(__VA_ARGS__, 0, 0)
#if LF_TC5_EF2_PWA_VG && defined(LF_EF2_MAIN_TU) && defined(__CUDA_ARCH_LIST__) && LF_PWA_ARCH(__CUDA_ARCH_LIST__)
#define LF_TC5_EF2_PWA_HERE 1
#else
#define LF_TC5_EF2_PWA_HERE 0
#endif
#undef LF_PWA_ARCH
#undef LF_PWA_ARCH_I

#if LF_TC5_EF2_PWA_HERE
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace tc5ef2pwa {
constexpr int Threads = 512, Box = 64 * 128;  // 64 rows of 64 halves, in bytes
constexpr int X = 4 * Box, Exchange = X + 2 * (2 * Box), Control = Exchange + 8 * 1024;
constexpr int Bytes = Control + 128;
static_assert(Bytes <= 232448 && (Control & 1023) == 0);

struct Buffers {
  const __nv_bfloat16* m;
  const float *scale, *offset;
  const half* W;
  half* vg;
};
}  // namespace tc5ef2pwa
#endif
