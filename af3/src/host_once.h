#pragma once
// HOST FUNCTIONS THAT SEVERAL DRIVER FILES SHARE. cf-af3's host code compiles in six files at once (af3.cu, pair_, heads_, diffusion_,
// trunk_ and ofold_driver_tu.cu), and an inline function in a shared header was compiled in full in each file that calls it, the linker
// keeping one copy. A large one says who compiles it instead of `inline`:
//   LF_ONCE_O   ofold_driver_tu.cu (for functions that file compiles too)
//   LF_ONCE_H   heads_driver_tu.cu, or af3.cu where the heads are not a file of their own
// with the body inside `#if LF_BODY_O` / `#if LF_BODY_H` and `;` in the #else, as a kernel's stands inside `#if LF_OWN(n)`: the other
// drivers read a declaration. LF_HOST_UNIT names the file: 1 af3.cu, 2 ofold_driver_tu.cu, 3 the heads (with or without af3.cu), 4 the
// rest. Where it is not defined (other programs, kernel parts, tests) every body stands and both are plain `inline`.
// A function marked here must read the same in every driver: no LF_*_TU test inside it. On a template the owner has to use every form the
// others use; one it does not use is an undefined symbol at the link.
#ifndef LF_HOST_UNIT
#define LF_BODY_O 1
#define LF_BODY_H 1
#define LF_ONCE_O inline
#define LF_ONCE_H inline
#else
#define LF_BODY_O (LF_HOST_UNIT == 2)
#define LF_BODY_H (LF_HOST_UNIT == 3)
#if LF_BODY_O
#define LF_ONCE_O inline __attribute__((used))
#else
#define LF_ONCE_O
#endif
#if LF_BODY_H
#define LF_ONCE_H inline __attribute__((used))
#else
#define LF_ONCE_H
#endif
#endif
