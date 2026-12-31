// ESMFold2 atom output projection and FFN, native SM100 only.
#pragma once
#ifndef LF_TC5_EF2_ATOM_FFN
#define LF_TC5_EF2_ATOM_FFN 0
#endif
#if LF_TC5_EF2_ATOM_FFN != 0 && LF_TC5_EF2_ATOM_FFN != 1
#error "LF_TC5_EF2_ATOM_FFN must be 0 or 1"
#endif
// An unknown identifier would otherwise evaluate to zero in the preprocessor.
#define LF_AFFN_TEXT_I(x) #x
#define LF_AFFN_TEXT(x) LF_AFFN_TEXT_I(x)
static_assert(sizeof(LF_AFFN_TEXT(LF_TC5_EF2_ATOM_FFN)) == 2 &&
              (LF_AFFN_TEXT(LF_TC5_EF2_ATOM_FFN)[0] == '0' || LF_AFFN_TEXT(LF_TC5_EF2_ATOM_FFN)[0] == '1'),
              "LF_TC5_EF2_ATOM_FFN must be 0 or 1");
#undef LF_AFFN_TEXT
#undef LF_AFFN_TEXT_I

// Use the same target list in host and device passes. A mixed image still
// needs the runtime cluster check (generic compute_100 has no native body).
#define LF_AFFN_ARCH4(a,b,c,d) ((a) == 1000 || (b) == 1000 || (c) == 1000 || (d) == 1000)
#define LF_AFFN_ARCH_I(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,...) \
  (LF_AFFN_ARCH4(a,b,c,d) || LF_AFFN_ARCH4(e,f,g,h) || LF_AFFN_ARCH4(i,j,k,l) || LF_AFFN_ARCH4(m,n,o,p))
#define LF_AFFN_ARCH(...) LF_AFFN_ARCH_I(__VA_ARGS__,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)
#if LF_TC5_EF2_ATOM_FFN && defined(LF_EF2_MAIN_TU) && defined(__CUDA_ARCH_LIST__) && LF_AFFN_ARCH(__CUDA_ARCH_LIST__)
#define LF_TC5_EF2_ATOM_FFN_HERE 1
#else
#define LF_TC5_EF2_ATOM_FFN_HERE 0
#endif
#undef LF_AFFN_ARCH
#undef LF_AFFN_ARCH_I
#undef LF_AFFN_ARCH4

#if LF_TC5_EF2_ATOM_FFN_HERE
#include <climits>
#include <cstdint>

namespace tc5ef2atomffn {
constexpr int Threads = 256, Box = 64 * 64 * 2;
constexpr int X = 0, G = 2 * Box, Stage = 3 * Box, W = G + Box;
constexpr int Control = W + 2 * Stage, Bytes = Control + 128;
static_assert(2 * Bytes <= 232448 && (Control & 1023) == 0);
struct Params {
  float* x;
  const half *ctx, *mod, *att, *up, *down;
  int rows, period, hidden;
};
}  // namespace tc5ef2atomffn
#endif
