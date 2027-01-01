#pragma once
// Build the separate tok90 path for callers that supply transposed 8-bit V.
// In cf-af3 only tokW8 prepares that buffer, and tokw8::launch consumes it.
#ifndef LF_TOK90_PV8T
#define LF_TOK90_PV8T 0
#endif
#if LF_TOK90_PV8T != 0 && LF_TOK90_PV8T != 1
#error "LF_TOK90_PV8T must be 0 or 1"
#endif
