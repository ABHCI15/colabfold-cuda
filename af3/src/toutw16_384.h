#pragma once
#ifndef LF_TOUTW16_384
#define LF_TOUTW16_384 0   // Bit 0: toutTinW90F16K<384>; Bit 1: ginw90F16ToutRowK<384> (OpenDDE 16a2, Hopper)
#endif
#if LF_TOUTW16_384 < 0 || LF_TOUTW16_384 > 3
#error "LF_TOUTW16_384 must be in 0..3"
#endif
