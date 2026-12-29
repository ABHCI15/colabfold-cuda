// flash90_4x4_8_hot.h - the 8-bit 4x4 triangle attention forms that folds launch by default, held by
// flash90_4x4_8_hot_tu.cu (explicit instantiation) and declared for the four 8-bit units (extern template), so a fold
// loads their code without the rest of those units' modules. A form left out only stays where it was.
#pragma once
#define FL8_4X4_HOT_LIST(X) \
  X(16, false, true, true, false, 2, true, true, false, false, 0, true, false) \
  X(16, true, true, true, false, 2, true, true, false, true, 0, false, false) \
  X(16, true, true, true, false, 2, true, true, true, false, 0, false, false) \
  X(16, true, true, true, false, 2, true, true, true, true, 0, false, false) \
  X(32, false, true, true, false, 2, true, true, false, false, 2, true, false) \
  X(32, true, true, true, false, 2, true, true, false, true, 2, false, false) \
  X(32, true, true, true, false, 2, true, true, true, false, 2, false, false) \
  X(32, true, true, true, false, 2, true, true, true, true, 2, false, false) \
  X(48, false, true, true, false, 2, true, true, false, false, 0, true, false) \
  X(48, false, true, true, true, 2, true, true, false, false, 0, true, false) \
  X(48, true, false, true, false, 2, true, true, false, true, 0, false, false) \
  X(48, true, false, true, false, 2, true, true, false, true, 0, false, true) \
  X(48, true, false, true, false, 2, true, true, true, false, 0, false, false) \
  X(48, true, false, true, false, 2, true, true, true, false, 0, false, true) \
  X(48, true, false, true, false, 2, true, true, true, true, 0, false, false) \
  X(48, true, false, true, false, 2, true, true, true, true, 0, false, true) \
  X(48, true, false, true, true, 2, true, true, false, true, 0, false, false) \
  X(48, true, false, true, true, 2, true, true, true, false, 0, false, false) \
  X(48, true, false, true, true, 2, true, true, true, true, 0, false, false) \
  X(64, false, true, true, false, 2, true, true, false, false, 1, true, false) \
  X(64, true, false, true, false, 2, true, true, false, true, 1, false, false) \
  X(64, true, false, true, false, 2, true, true, false, true, 1, false, true) \
  X(64, true, false, true, false, 2, true, true, true, false, 1, false, false) \
  X(64, true, false, true, false, 2, true, true, true, false, 1, false, true) \
  X(64, true, false, true, false, 2, true, true, true, true, 1, false, false) \
  X(64, true, false, true, false, 2, true, true, true, true, 1, false, true)
