// tout90_hot.h - the C = 128 triangle-multiply forms that folds launch by default, held by tout90_hot_tu.cu (explicit
// instantiation) and declared for tout90_tu.cu (extern template), so a fold loads their code without the rest of that
// unit's module. A form left out only stays in tout90_tu.cu.
#pragma once
#define TOUT90_HOT_LIST(X) \
  X(FTG, false, false, 3, false, 0, false, false, false, false, false, 2, false, false, false) \
  X(FTG, false, false, 3, false, 2, false, false, false, false, false, 2, false, false, false) \
  X(FTG, false, false, 3, true, 0, true, false, false, true, false, 2, false, true, false) \
  X(FTG, false, false, 3, true, 2, true, false, false, true, false, 2, false, true, false) \
  X(FTG, true, true, 3, true, 0, true, true, false, false, false, 2, false, false, false) \
  X(FTG, true, true, 3, true, 2, false, true, true, false, false, 2, false, false, false) \
  X(FTG, true, true, 3, true, 2, false, true, true, false, false, 2, false, false, true) \
  X(FTG, true, true, 3, true, 2, false, true, true, false, true, 3, false, false, false) \
  X(FTG, true, true, 3, true, 2, false, true, true, false, true, 3, false, false, true) \
  X(FTT3, false, false) \
  X(FTT3, true, true) \
  X(FTT16, true, true, false, false) \
  X(FTT16, true, true, true, false) \
  X(FTT8H, 0) \
  X(FTT8H, 1) \
  X(FTT8H, 2)
