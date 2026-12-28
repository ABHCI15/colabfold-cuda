#pragma once
// Shared by the wide producer, its flash attention reader and host dispatch.
#ifndef LF_VSMOOTH_WIDE
#define LF_VSMOOTH_WIDE 3     // 1: with --fp8 --approx; 2: with --fp8 alone as well; 3: with --fp8 alone, for the models that passed their score (Mol-1)
#endif
