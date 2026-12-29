// tok90_hot.h - the token attention forms that folds launch by default, held by tok90_hot_tu.cu (explicit instantiation)
// and declared there for tok90_tu.cu (extern template), so a fold loads their ~4 MB instead of tok90_tu.cu's 19 MB.
// Every form of a family its launch site can reach is listed. A form left out only stays in tok90_tu.cu.
#pragma once
#define TOK90_HOT_R400(X) \
  X(tk90::R2TailParams, tk90::KR400<true>) \
  X(tk90::R2TailParams, tk90::KR400<false>)
#define TOK90_HOT_L112(X) \
  X(tk90::R2TailParams, tk90::KL112<true, true, true, true>) \
  X(tk90::R2TailParams, tk90::KL112<true, true, true, false>) \
  X(tk90::R2TailParams, tk90::KL112<true, true, false, true>) \
  X(tk90::R2TailParams, tk90::KL112<true, true, false, false>) \
  X(tk90::R2TailParams, tk90::KL112<true, false, true, true>) \
  X(tk90::R2TailParams, tk90::KL112<true, false, true, false>) \
  X(tk90::R2TailParams, tk90::KL112<true, false, false, true>) \
  X(tk90::R2TailParams, tk90::KL112<true, false, false, false>) \
  X(tk90::R2TailParams, tk90::KL112<false, true, true, true>) \
  X(tk90::R2TailParams, tk90::KL112<false, true, true, false>) \
  X(tk90::R2TailParams, tk90::KL112<false, true, false, true>) \
  X(tk90::R2TailParams, tk90::KL112<false, true, false, false>) \
  X(tk90::R2TailParams, tk90::KL112<false, false, true, true>) \
  X(tk90::R2TailParams, tk90::KL112<false, false, true, false>) \
  X(tk90::R2TailParams, tk90::KL112<false, false, false, true>) \
  X(tk90::R2TailParams, tk90::KL112<false, false, false, false>)
#define TOK90_HOT_RUN2X2(X) \
  X(tk90::M32Params, tk90::KM32<true, 16, true>) \
  X(tk90::M32Params, tk90::KM32<true, 16, false>) \
  X(tk90::M32Params, tk90::KM32<true, 32, true>) \
  X(tk90::M32Params, tk90::KM32<true, 32, false>) \
  X(tk90::M32Params, tk90::KM32<true, 48, true>) \
  X(tk90::M32Params, tk90::KM32<true, 48, false>) \
  X(tk90::M32Params, tk90::KM32<true, 64, true>) \
  X(tk90::M32Params, tk90::KM32<true, 64, false>) \
  X(tk90::M32Params, tk90::KM32<false, 16, true>) \
  X(tk90::M32Params, tk90::KM32<false, 16, false>) \
  X(tk90::M32Params, tk90::KM32<false, 32, true>) \
  X(tk90::M32Params, tk90::KM32<false, 32, false>) \
  X(tk90::M32Params, tk90::KM32<false, 48, true>) \
  X(tk90::M32Params, tk90::KM32<false, 48, false>) \
  X(tk90::M32Params, tk90::KM32<false, 64, true>) \
  X(tk90::M32Params, tk90::KM32<false, 64, false>) \
  X(tk90::Params, tk90::K5s2q<true, 64, true, true>) \
  X(tk90::Params, tk90::K5s2q<true, 32, false, true>) \
  X(tk90::Params, tk90::K5s2q<true, 48, false, true>) \
  X(tk90::Params, tk90::K5s2q<true, 64, false, true>) \
  X(tk90::Params, tk90::K5s2q<true, 64, true, false>) \
  X(tk90::Params, tk90::K5s2q<true, 32, false, false>) \
  X(tk90::Params, tk90::K5s2q<true, 48, false, false>) \
  X(tk90::Params, tk90::K5s2q<true, 64, false, false>) \
  X(tk90::Params, tk90::K5s2q<false, 64, true, true>) \
  X(tk90::Params, tk90::K5s2q<false, 32, false, true>) \
  X(tk90::Params, tk90::K5s2q<false, 48, false, true>) \
  X(tk90::Params, tk90::K5s2q<false, 64, false, true>) \
  X(tk90::Params, tk90::K5s2q<false, 64, true, false>) \
  X(tk90::Params, tk90::K5s2q<false, 32, false, false>) \
  X(tk90::Params, tk90::K5s2q<false, 48, false, false>) \
  X(tk90::Params, tk90::K5s2q<false, 64, false, false>) \
  X(tk90::Params, tk90::K5s3q<true, true, true, true>) \
  X(tk90::Params, tk90::K5s3q<true, true, true, false>) \
  X(tk90::Params, tk90::K5s3q<true, true, false, true>) \
  X(tk90::Params, tk90::K5s3q<true, true, false, false>) \
  X(tk90::Params, tk90::K5s3q<true, false, true, true>) \
  X(tk90::Params, tk90::K5s3q<true, false, true, false>) \
  X(tk90::Params, tk90::K5s3q<true, false, false, true>) \
  X(tk90::Params, tk90::K5s3q<true, false, false, false>) \
  X(tk90::Params, tk90::K5s3q<false, true, true, true>) \
  X(tk90::Params, tk90::K5s3q<false, true, true, false>) \
  X(tk90::Params, tk90::K5s3q<false, true, false, true>) \
  X(tk90::Params, tk90::K5s3q<false, true, false, false>) \
  X(tk90::Params, tk90::K5s3q<false, false, true, true>) \
  X(tk90::Params, tk90::K5s3q<false, false, true, false>) \
  X(tk90::Params, tk90::K5s3q<false, false, false, true>) \
  X(tk90::Params, tk90::K5s3q<false, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 16, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<true, 16, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<true, 16, true, false, true>) \
  X(tk90::Params, tk90::K7wg600<true, 16, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 16, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 32, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<true, 32, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<true, 32, true, false, true>) \
  X(tk90::Params, tk90::K7wg600<true, 32, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 32, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 48, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<true, 48, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<true, 48, true, false, true>) \
  X(tk90::Params, tk90::K7wg600<true, 48, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 48, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 64, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<true, 64, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<true, 64, true, false, true>) \
  X(tk90::Params, tk90::K7wg600<true, 64, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<true, 64, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 16, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<false, 16, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<false, 16, true, false, true>) \
  X(tk90::Params, tk90::K7wg600<false, 16, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 16, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 32, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<false, 32, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<false, 32, true, false, true>) \
  X(tk90::Params, tk90::K7wg600<false, 32, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 32, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 48, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<false, 48, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<false, 48, true, false, true>) \
  X(tk90::Params, tk90::K7wg600<false, 48, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 48, false, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 64, true, true, true>) \
  X(tk90::Params, tk90::K7wg600<false, 64, true, true, false>) \
  X(tk90::Params, tk90::K7wg600<false, 64, true, false, true>) \
  X(tk90::Params, tk90::K7wg600<false, 64, true, false, false>) \
  X(tk90::Params, tk90::K7wg600<false, 64, false, false, false>)
#define TOK90_HOT_EXTERN(P, ...) extern template void tokLaunchForm<__VA_ARGS__, P>(dim3, dim3, size_t, bool, const P&, cudaStream_t, bool);
#define TOK90_HOT_DEFINE(P, ...) template void tokLaunchForm<__VA_ARGS__, P>(dim3, dim3, size_t, bool, const P&, cudaStream_t, bool);
