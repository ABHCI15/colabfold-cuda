#pragma once
#ifndef LF_TC5_RFD4P_TRIOUT
#define LF_TC5_RFD4P_TRIOUT 0
#endif
#if LF_TC5_RFD4P_TRIOUT != 0 && LF_TC5_RFD4P_TRIOUT != 1
#error "LF_TC5_RFD4P_TRIOUT must be 0 or 1"
#endif

#if LF_TC5_RFD4P_TRIOUT
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace tc5triout {
struct Device { void* encode; };

#if defined(LF_BUILD_NO_SM100) && LF_BUILD_NO_SM100
inline bool ready(cudaStream_t, Device&) { return false; }
inline bool launch(const Device&, const half*, const float*, const float*,
                   const half*, const float*, const half*, const float*,
                   half*, void*, bool, const float*, const float*,
                   float2*, size_t, size_t, unsigned, unsigned, cudaStream_t) { return false; }
#else
bool ready(cudaStream_t stream, Device& device);

// False means no launch was attempted. The caller checks the launch error
// before returning so a failed update cannot be submitted a second time.
bool launch(const Device& device, const half* xT, const float* cnScale, const float* cnOffset,
            const half* wout, const float* zBias, const half* gate, const float* pairMask,
            half* z, void* nextNorm, bool nextIsF8, const float* nextW, const float* nextB,
            float2* statsOut, size_t rows, size_t ps, unsigned gn, unsigned gnp, cudaStream_t stream);
#endif
}  // namespace tc5triout
#endif
