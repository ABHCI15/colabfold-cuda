#pragma once
#include <stdint.h>

// Included at global scope by the selector and both 4x4 launchers. Keep
// the same inline definitions in each TU without importing selector kernels.
namespace seer {
// The AF2 selector and its ticket share a fold lifetime. A sibling stream
// may already be capturing when the first sparse launch on this one runs.
inline thread_local uint32_t* af2SoftMask = nullptr;
inline thread_local uint32_t* af2SoftTicket = nullptr;
}  // namespace seer
