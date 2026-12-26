#pragma once
#include "q16bytes.h"
// 16-bit mode, --approx, the wide models' triangle (320, 384 and 448 channels): the output gate's logits STORED as e4m3 (saturating at 448), as the
// 8-bit mode stores them, and read back as f16; every product and sum stays 16-bit. For the models of bytes16::MODEL.
#ifndef LF_T2_BYTES16
#define LF_T2_BYTES16 1
#endif
