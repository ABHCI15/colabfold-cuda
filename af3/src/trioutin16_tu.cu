// ESMFold2's fused outgoing-output + incoming-input triangle kernel (triOutIn90F16K), a unit of AF3's own for its
// 256-wide 16-bit path (pairtrack.cuh, LF_AF3_OUTIN16). The kernel body is sm_90a only (LF_TRI90); other cards compile
// the launcher alone, which AF3 never calls there (hopperTriangle16).
#include "../../ef2/src/trioutin16_tu.cu"
