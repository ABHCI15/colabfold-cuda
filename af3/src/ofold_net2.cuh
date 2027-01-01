// OFold's MSA stack, trunk pass, coordinate denoiser, confidence head and distogram (colabfold-jax network/ofold.py).
#pragma once
#ifndef LF_OFOLD_MSA_ROWCHUNK
#define LF_OFOLD_MSA_ROWCHUNK 0
#endif
#ifndef LF_OFOLD_MSA_ROWCHUNK_MIB
#define LF_OFOLD_MSA_ROWCHUNK_MIB 256
#endif
#include "ofold_net.cuh"
#include "ofold_mx8_lt.cuh"
#include "ofold_pairfuse80.cuh"

namespace ofo {

// ---------------------------------------------------------------- the MSA stack (MsaEncoder, OuterProductFirst blocks)
// m[s,t] = W[:, tok] + W[:, 72] clip(del, 0, 1) + W[:, 73] atan(del/3) 2/pi + query[t]
__global__ void msaEmbedK(float* m, const float* W, const int* tok, const int* del, const float* query, int S, int T, int C, int Wd) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * T * C) return;
  size_t q = t / C; int c = (int)(t % C); int tt = (int)(q % T);
  float d = (float)del[q];
  float f0 = fminf(fmaxf(d, 0.f), 1.f), f1 = atanf(d / 3.f) * (2.f / 3.14159265358979f);
  m[t] = W[(size_t)c * Wd + tok[q]] + (W[(size_t)c * Wd + Wd - 2] * f0 + W[(size_t)c * Wd + Wd - 1] * f1) + query[(size_t)tt * C + c];
}
#else
;
#endif
inline int rowGateWidth(const L& g) {
  const int Hg = g.dim("msa_projection/weight", 0);
  if (Hg > 64) lfFailJob("OpenFold: the MSA row gate has more than 64 channels");      // (rowGateK pools 64)
  return Hg;
}
// MsaRowGate's per-row scores: pooled hidden (H wide) over the scoring columns and the four alignment statistics
__global__ void rowGateK(const float* hid, const int* tok, const int* del, const int* qtok, const float* scoreCol,
                         const float* tokMask, int S, int T, int H, const float* Ws, const float* bs, float* score) 
#if LF_OFOLD_OWN(0)
{
  const int s = blockIdx.x;
  __shared__ float red[4][64];
  __shared__ int4 counts[8];
  __shared__ float dels[8];
  // Both valid and columns count exactly the positions where scoreCol is set.
  int v = 0, cov = 0, cmp = 0, mat = 0; float ds = 0.f;
  for (int t = threadIdx.x; t < T; t += blockDim.x) {
    const bool sc = scoreCol[t] != 0.f;
    if (!sc) continue;
    const int k = tok[(size_t)s * T + t];
    v += 1;
    if (k != GAP) {
      cov += 1;
      const float d = (float)del[(size_t)s * T + t];
      ds += atanf(d / 3.f) * (2.f / 3.14159265358979f);
      if (qtok[t] != GAP) { cmp += 1; mat += k == qtok[t] ? 1 : 0; }
    }
  }
  // All 256 threads participate, including lanes with no scoring columns.
  // Sum deletion features in a fixed order so warp scheduling cannot change a row's score.
  auto count = [](int x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, x);
#else
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
#endif
  };
  v = count(v); cov = count(cov); cmp = count(cmp); mat = count(mat);
  for (int d = 16; d; d >>= 1) ds += __shfl_down_sync(0xffffffffu, ds, d);
  if ((threadIdx.x & 31) == 0) {
    counts[threadIdx.x >> 5] = make_int4(v, cov, cmp, mat);
    dels[threadIdx.x >> 5] = ds;
  }
  // pooled: thread (h, part)
  const int h = threadIdx.x % 64, part = threadIdx.x / 64;     // 256 threads: 4 parts
  float acc = 0.f;
  if (h < H)
    for (int t = part; t < T; t += 4) if (scoreCol[t] != 0.f) acc += hid[((size_t)s * T + t) * H + h];
  red[part][h] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    int4 cnt = counts[0];
    float dsum = dels[0];
    for (int w = 1; w < 8; ++w) {
      const int4 a = counts[w];
      cnt.x += a.x; cnt.y += a.y; cnt.z += a.z; cnt.w += a.w;
      dsum += dels[w];
    }
    const float valid = (float)cnt.x, covered = (float)cnt.y;
    const float columns = fmaxf(valid, 1.f);
    float out = bs[0];
    for (int k = 0; k < H; ++k) {
      float pooled = (red[0][k] + red[1][k] + red[2][k] + red[3][k]) / fmaxf(valid, 1.f);
      out += Ws[k] * pooled;
    }
    const float identity = (float)cnt.w / fmaxf((float)cnt.z, 1.f);
    const float coverage = covered / columns;
    const float gapf = (valid - covered) / fmaxf(valid, 1.f);
    const float dele = dsum / fmaxf(covered, 1.f);
    out += Ws[H] * identity + Ws[H + 1] * coverage + Ws[H + 2] * gapf + Ws[H + 3] * dele;
    score[s] = out;
  }
  (void)tokMask;
}
#else
;
#endif
// the row weights: (floor + (1 - floor) n softmax(score)) over the S (valid) rows, then their square roots
__global__ void rowWeightsK(const float* score, float* root, int S, int anyScoring) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float red[256];
  float mx = -INFINITY;
  for (int s = threadIdx.x; s < S; s += blockDim.x) mx = fmaxf(mx, anyScoring ? score[s] : 0.f);
  red[threadIdx.x] = mx; __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
  mx = red[0]; __syncthreads();
  float sum = 0.f;
  for (int s = threadIdx.x; s < S; s += blockDim.x) sum += expf((anyScoring ? score[s] : 0.f) - mx);
  red[threadIdx.x] = sum; __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
  sum = red[0];
  for (int s = threadIdx.x; s < S; s += blockDim.x) {
    float prob = expf((anyScoring ? score[s] : 0.f) - mx) / sum;
    float w = 0.1f + 0.9f * (float)S * prob;
    root[s] = w > 0.f ? sqrtf(fmaxf(w, 1.17549435e-38f)) : 0.f;
  }
}
#else
;
#endif
// outer[i (chunk), j, h*K + k] = O[(i*K + h), (j*K + k)], times 1 / (count[i, j] + eps) when count is given
__global__ void opmRearrangeK(float* out, const float* O, int ci, int T, int K, const float* count = nullptr, float eps = 0.f) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)ci * T * K * K) return;
  int k = (int)(t % K); size_t r = t / K; int h = (int)(r % K); r /= K; int j = (int)(r % T); int i = (int)(r / T);
  const float v = O[((size_t)i * K + h) * ((size_t)T * K) + (size_t)j * K + k];
  out[t] = count ? v / (count[(size_t)i * T + j] + eps) : v;
}
#else
;
#endif
#ifndef LF_OFOLD_OPM_MX8_FUSE
#define LF_OFOLD_OPM_MX8_FUSE 0
#endif
#if LF_OFOLD_OPM_MX8_FUSE < 0 || LF_OFOLD_OPM_MX8_FUSE > 1
#error "LF_OFOLD_OPM_MX8_FUSE must be 0 or 1"
#endif
#ifndef LF_OFOLD_OPM_MX8_BETA
#define LF_OFOLD_OPM_MX8_BETA 0
#endif
#if LF_OFOLD_OPM_MX8_BETA < 0 || LF_OFOLD_OPM_MX8_BETA > 1
#error "LF_OFOLD_OPM_MX8_BETA must be 0 or 1"
#endif
#ifndef LF_OFOLD_OPM_BF16_OUT
#define LF_OFOLD_OPM_BF16_OUT 0
#endif
#if LF_OFOLD_OPM_BF16_OUT < 0 || LF_OFOLD_OPM_BF16_OUT > 1
#error "LF_OFOLD_OPM_BF16_OUT must be 0 or 1"
#endif
#if LF_OFOLD_OPM_BF16_OUT && !(LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT)
#warning "LF_OFOLD_OPM_BF16_OUT=1 has no effect without LF_OFOLD_OPM_MX8_FUSE=1, LF_OFOLD_DENSE_MX8=1, and LF_OFOLD_MX8_LT=1"
#endif

#ifndef LF_OFOLD_OPM_NV4
#define LF_OFOLD_OPM_NV4 0
#endif
#if LF_OFOLD_OPM_NV4 < 0 || LF_OFOLD_OPM_NV4 > 1
#error "LF_OFOLD_OPM_NV4 must be 0 or 1"
#endif
#if LF_OFOLD_OPM_NV4 == 1 && !(LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && LF_OFOLD_OPM_MX8_BETA)
#warning "LF_OFOLD_OPM_NV4=1 has no effect without LF_OFOLD_OPM_BF16_OUT=1, LF_OFOLD_OPM_MX8_FUSE=1, LF_OFOLD_DENSE_MX8=1, LF_OFOLD_MX8_LT=1, and LF_OFOLD_OPM_MX8_BETA=1"
#elif LF_OFOLD_OPM_NV4 == 1 && (!defined(CUBLAS_VERSION) || CUBLAS_VERSION < 120900)
#warning "LF_OFOLD_OPM_NV4=1 has no effect with CUBLAS_VERSION < 120900"
#endif

#if LF_OFOLD_OPM_NV4 == 1 && LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && LF_OFOLD_OPM_MX8_BETA && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120900
}  // namespace ofo
#include "ofold_nv4_lt.cuh"
namespace ofo {
#endif

#if LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
#if LF_OFOLD_OPM_BF16_OUT
// Half-bandwidth BF16 input variant of opmRearrange32ToMx8K (1 uint4 = 8 BF16s per load).
__global__ void __launch_bounds__(128)
opmRearrangeBf16ToMx8K(uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                       const uint4* __restrict__ O, int nPairs, int T,
                       const float* __restrict__ count, float eps) 
#if LF_OFOLD_OWN(0)
{
  const int pair = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (pair >= nPairs) {
    if (tid < 32) Sc[dmx8::sfOff128x4(pair, tid, 32)] = 0u;
    return;
  }
  const int i = pair / T, j = pair - i * T;
  const int h = tid >> 2;
  const int sub = tid & 3;
  const float d = count[pair] + eps;
  const size_t baseO = ((size_t)(i * 32 + h) * (size_t)T + (size_t)j) * 4u + (size_t)sub;
  const uint4 u = O[baseO];
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
  half2 hp[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 f = __bfloat1622float2(bp[q]);
    hp[q] = __float22half2_rn(make_float2(f.x / d, f.y / d));
  }
  uint32_t m16 = 0u;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(&hp[q]);
    m16 = max(m16, max(w & 0x7fffu, (w >> 16) & 0x7fffu));
  }
  m16 = max(m16, __shfl_xor_sync(0xffffffffu, m16, 1));
  m16 = max(m16, __shfl_xor_sync(0xffffffffu, m16, 2));
  const uint32_t code = (m16 >= 0x7c00u) ? 0xFFu : dmx8::ue8m0Of(__half2float(*reinterpret_cast<const __half*>(&m16)));
  const float inv = dmx8::ue8m0Inv(code);
  uint2 qo;
  if (code >= 1u && code <= 253u) {
    uint32_t ww[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const float2 f0 = __half22float2(hp[2 * q]), f1 = __half22float2(hp[2 * q + 1]);
      __nv_fp8x2_e4m3 p0(make_float2(f0.x * inv, f0.y * inv));
      __nv_fp8x2_e4m3 p1(make_float2(f1.x * inv, f1.y * inv));
      ww[q] = (uint32_t)(*reinterpret_cast<uint16_t*>(&p0)) | ((uint32_t)(*reinterpret_cast<uint16_t*>(&p1)) << 16);
    }
    qo = make_uint2(ww[0], ww[1]);
  } else {
    qo.x = qo.y = (code == 0xFFu) ? 0x7f7f7f7fu : 0u;
  }
  reinterpret_cast<uint2*>(Q + (size_t)pair * 1024u)[tid] = qo;
  if (sub == 0) Sc[dmx8::sfOff128x4(pair, h, 32)] = (uint8_t)code;
}
#else
;
#endif

__global__ void __launch_bounds__(256)
opmRearrangeBf16ToHalfK(half* __restrict__ outerH, const __nv_bfloat16* __restrict__ O,
                        int n, int T, const float* __restrict__ count, float eps) 
#if LF_OFOLD_OWN(0)
{
  const size_t total = (size_t)n * (size_t)T * 1024u;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int pair = (int)(idx >> 10);
  const int kk = (int)(idx & 1023u);
  const int i = pair / T, j = pair - i * T;
  const int h = kk >> 5, k = kk & 31;
  const float d = count[pair] + eps;
  const float v = __bfloat162float(O[((size_t)(i * 32 + h) * (size_t)T + (size_t)j) * 32u + (size_t)k]);
  outerH[idx] = __float2half_rn(v / d);
}
#else
;
#endif
#endif
// Bit-exact match to opmRearrange32K + dmx8::quantRowHalfVec8ToMx8K (K=32, K*K=1024, nKb=32, 128x4 ue8m0).
// One CTA (128 threads = 4 warps) processes one (i, j) pair (32 h-rows x 32 k-cols = 32 MX8 blocks).
__global__ void __launch_bounds__(128)
opmRearrange32ToMx8K(uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                     const float4* __restrict__ O, int nPairs, int T,
                     const float* __restrict__ count, float eps) 
#if LF_OFOLD_OWN(0)
{
  const int pair = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (pair >= nPairs) {
    if (tid < 32) Sc[dmx8::sfOff128x4(pair, tid, 32)] = 0u;
    return;
  }
  const int i = pair / T, j = pair - i * T;
  const int h = tid >> 2;
  const int sub = tid & 3;
  const float d = count[pair] + eps;
  const size_t baseO = ((size_t)(i * 32 + h) * (size_t)T + (size_t)j) * 8u + (size_t)(sub * 2);
  const float4 v0 = O[baseO + 0];
  const float4 v1 = O[baseO + 1];
  half2 hp[4];
  hp[0] = __float22half2_rn(make_float2(v0.x / d, v0.y / d));
  hp[1] = __float22half2_rn(make_float2(v0.z / d, v0.w / d));
  hp[2] = __float22half2_rn(make_float2(v1.x / d, v1.y / d));
  hp[3] = __float22half2_rn(make_float2(v1.z / d, v1.w / d));
  uint32_t m16 = 0u;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(&hp[q]);
    m16 = max(m16, max(u & 0x7fffu, (u >> 16) & 0x7fffu));
  }
  m16 = max(m16, __shfl_xor_sync(0xffffffffu, m16, 1));
  m16 = max(m16, __shfl_xor_sync(0xffffffffu, m16, 2));
  const uint32_t code = (m16 >= 0x7c00u) ? 0xFFu : dmx8::ue8m0Of(__half2float(*reinterpret_cast<const __half*>(&m16)));
  const float inv = dmx8::ue8m0Inv(code);
  uint2 qo;
  if (code >= 1u && code <= 253u) {
    uint32_t ww[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const float2 f0 = __half22float2(hp[2 * q]), f1 = __half22float2(hp[2 * q + 1]);
      __nv_fp8x2_e4m3 p0(make_float2(f0.x * inv, f0.y * inv));
      __nv_fp8x2_e4m3 p1(make_float2(f1.x * inv, f1.y * inv));
      ww[q] = (uint32_t)(*reinterpret_cast<uint16_t*>(&p0)) | ((uint32_t)(*reinterpret_cast<uint16_t*>(&p1)) << 16);
    }
    qo = make_uint2(ww[0], ww[1]);
  } else {
    qo.x = qo.y = (code == 0xFFu) ? 0x7f7f7f7fu : 0u;
  }
  reinterpret_cast<uint2*>(Q + (size_t)pair * 1024u)[tid] = qo;
  if (sub == 0) Sc[dmx8::sfOff128x4(pair, h, 32)] = (uint8_t)code;
}
#else
;
#endif

#if LF_OFOLD_OPM_MX8_BETA
// Adds bias / (count + eps) into BF16 z [P, 512] after in-place beta=1.0f MXFP8 matmul.
__global__ void __launch_bounds__(128)
opmBias512K(__nv_bfloat16* __restrict__ z, const float* __restrict__ bias,
            const float* __restrict__ count, size_t P, float eps) 
#if LF_OFOLD_OWN(0)
{
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= P) return;
  const int lane = (int)(threadIdx.x & 31);
  const float d = count[r] + eps;
  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + r * 512u);
  const float4* __restrict__ br = reinterpret_cast<const float4*>(bias);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    uint4 zu = zr[idx];
    __nv_bfloat162* zb = reinterpret_cast<__nv_bfloat162*>(&zu);
    const float4 b0 = br[idx * 2 + 0], b1 = br[idx * 2 + 1];
    const float2 f0 = __bfloat1622float2(zb[0]), f1 = __bfloat1622float2(zb[1]);
    const float2 f2 = __bfloat1622float2(zb[2]), f3 = __bfloat1622float2(zb[3]);
    zb[0] = __float22bfloat162_rn(make_float2(f0.x + b0.x / d, f0.y + b0.y / d));
    zb[1] = __float22bfloat162_rn(make_float2(f1.x + b0.z / d, f1.y + b0.w / d));
    zb[2] = __float22bfloat162_rn(make_float2(f2.x + b1.x / d, f2.y + b1.y / d));
    zb[3] = __float22bfloat162_rn(make_float2(f3.x + b1.z / d, f3.y + b1.w / d));
    zr[idx] = zu;
  }
}
#else
;
#endif
#endif

// Bit-exact vectorized C=512 BF16 opmFinishMean (1 warp/row, uint4 BF16 z, float4 y/bias, 0 int div/mod).
__global__ void __launch_bounds__(128)
opmFinishMeanVec512K(__nv_bfloat16* __restrict__ z, const float* __restrict__ y,
                     const float* __restrict__ bias, const float* __restrict__ count, size_t P, float eps) 
#if LF_OFOLD_OWN(0)
{
  const size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (r >= P) return;
  const int lane = (int)(threadIdx.x & 31);
  const float d = count[r] + eps;
  uint4* __restrict__ zr = reinterpret_cast<uint4*>(z + r * 512u);
  const float4* __restrict__ yr = reinterpret_cast<const float4*>(y + r * 512u);
  const float4* __restrict__ br = reinterpret_cast<const float4*>(bias);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int idx = k * 32 + lane;
    uint4 zu = zr[idx];
    __nv_bfloat162* zb = reinterpret_cast<__nv_bfloat162*>(&zu);
    const float4 y0 = yr[idx * 2 + 0], y1 = yr[idx * 2 + 1];
    const float4 b0 = br[idx * 2 + 0], b1 = br[idx * 2 + 1];
    const float2 f0 = __bfloat1622float2(zb[0]), f1 = __bfloat1622float2(zb[1]);
    const float2 f2 = __bfloat1622float2(zb[2]), f3 = __bfloat1622float2(zb[3]);
    zb[0] = __float22bfloat162_rn(make_float2(f0.x + y0.x + b0.x / d, f0.y + y0.y + b0.y / d));
    zb[1] = __float22bfloat162_rn(make_float2(f1.x + y0.z + b0.z / d, f1.y + y0.w + b0.w / d));
    zb[2] = __float22bfloat162_rn(make_float2(f2.x + y1.x + b1.x / d, f2.y + y1.y + b1.y / d));
    zb[3] = __float22bfloat162_rn(make_float2(f3.x + y1.z + b1.z / d, f3.y + y1.w + b1.w / d));
    zr[idx] = zu;
  }
}
#else
;
#endif
#endif  // LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8

// z[i, j] += y[i, j] + bias / (count[i, j] + eps): the default path's finish, its sum divided before the projection
template <class PT>
__global__ void opmFinishMeanK(PT* z, const float* y, const float* bias, const float* count, size_t P, int C, float eps) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * (size_t)C) return;
  z[t] = stf<PT>(ldf(z[t]) + y[t] + bias[t % C] / (count[t / C] + eps));
}
#else
;
#endif
// z[i, j] += y[i, j] / (count[i, j] + eps)
template <class PT>
__global__ void opmFinishK(PT* z, const float* y, const float* count, size_t P, int C, float eps) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * (size_t)C) return;
  z[t] = stf<PT>(ldf(z[t]) + y[t] / (count[t / C] + eps));
}
#else
;
#endif
// PostProjectionOuterProductMean: z += out(sum_s l[s,i] (x) r[s,j]) / (count + eps); mm the row-weighted mask [S, T]
template <class PT>
inline void opm(const L& p, const float* m, const float* mm, const float* count, PT* z, int S, int T, int Cm, int Cz) {
  const int K = p.dim("left_projection/weight", 0);
  const size_t R = (size_t)S * T;
#if LF_OFOLD_LIN80
  const Wp wL = p("left_projection/weight"), wR = p("right_projection/weight"), wO = p("output_projection/weight");
  if (!EXACT && wL.h && wR.h && wO.h) {
    if (const half* wLR = lin80::getConcat2Half(wL.h, K, wR.h, K, Cm)) {
#if LF_OFOLD_MSA_ROWCHUNK
      const size_t opmRowBytes = (size_t)T * (size_t)(Cm + 2 * K) * sizeof(half);
      const size_t opmBudget = (size_t)std::max(1, LF_OFOLD_MSA_ROWCHUNK_MIB) << 20;
      const int opmCs = (int)std::max<size_t>(1, std::min<size_t>((size_t)std::max(0, S), opmBudget / std::max<size_t>(1, opmRowBytes)));
      const bool opmSaves = opmCs < S &&
                            R * (size_t)(2 * K) + (size_t)opmCs * (size_t)T * (size_t)(Cm + 2 * K) <
                            R * (size_t)std::max(Cm + 2 * K, 4 * K);
      half *lH = nullptr, *rH = nullptr;
      if (opmSaves) {
        lH = tmp<half>(R * (size_t)K);
        rH = tmp<half>(R * (size_t)K);
        const size_t rSubMax = (size_t)opmCs * (size_t)T;
        half* xH = tmp<half>(rSubMax * (size_t)Cm);
        half* lrH = tmp<half>(rSubMax * (size_t)(2 * K));
        for (int s0 = 0; s0 < S; s0 += opmCs) {
          const int ns = std::min(opmCs, S - s0);
          const size_t rn = (size_t)ns * (size_t)T;
          ln(m + (size_t)s0 * (size_t)T * (size_t)Cm, xH, rn, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
          lin80::gemmHalfOutRaw(xH, wLR, lrH, rn, Cm, 2 * K);
          lin80::scaleSplitToHalfK<<<blocks(rn * (size_t)K), 256, 0, STREAM>>>(
              lH + (size_t)s0 * (size_t)T * (size_t)K, rH + (size_t)s0 * (size_t)T * (size_t)K,
              lrH, mm + (size_t)s0 * (size_t)T, rn, K);
        }
        fr(xH); fr(lrH);
      } else {
        half* xH = tmp<half>(R * (size_t)Cm);
        half* lrH = tmp<half>(R * (size_t)(2 * K));
        ln(m, xH, R, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
        lin80::gemmHalfOutRaw(xH, wLR, lrH, R, Cm, 2 * K);
        fr(xH);
        lH = tmp<half>(R * (size_t)K);
        rH = tmp<half>(R * (size_t)K);
        lin80::scaleSplitToHalfK<<<blocks(R * (size_t)K), 256, 0, STREAM>>>(lH, rH, lrH, mm, R, K);
        fr(lrH);
      }
#else
      half* xH = tmp<half>(R * (size_t)Cm);
      half* lrH = tmp<half>(R * (size_t)(2 * K));
      ln(m, xH, R, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
      lin80::gemmHalfOutRaw(xH, wLR, lrH, R, Cm, 2 * K);
      fr(xH);
      half* lH = tmp<half>(R * (size_t)K);
      half* rH = tmp<half>(R * (size_t)K);
      lin80::scaleSplitToHalfK<<<blocks(R * (size_t)K), 256, 0, STREAM>>>(lH, rH, lrH, mm, R, K);
      fr(lrH);
#endif
      const size_t rowBytes = (size_t)K * (size_t)T * (size_t)K * 4;
      const int ci = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)256 << 20) / rowBytes));
#if LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
      bool useOpmMx8 = !EXACT && !mx8lt::userNoFp8() && S >= 32 && mx8lt::st().ready() && (((T * K) & 15) == 0);
      int Sp = useOpmMx8 ? ((S + 31) & ~31) : 0;
      bool useOpmBf16 = useOpmMx8 && K == 32 && count && !dmx8::skip() && dmx8::st().ready() && (Cz & 15) == 0;
#if LF_OFOLD_OPM_NV4 && LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && LF_OFOLD_OPM_MX8_BETA && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120900
      bool useOpmNv4 = useOpmBf16 && T >= 256 && S >= 64 && nv4lt::st().ready();
      if (useOpmNv4) {
        const int spNv4 = (S + 63) & ~63;
        for (int i0 = 0; i0 < T; i0 += ci) {
          const int nn = std::min(ci, T - i0);
          if (!nv4lt::st().ensurePlan(T * K, nn * K, spNv4, 1, CUDA_R_16BF)) { useOpmNv4 = false; break; }
        }
        if (useOpmNv4) Sp = spNv4;
      }
      if (useOpmBf16 && !useOpmNv4) {
        for (int i0 = 0; i0 < T; i0 += ci) {
          const int nn = std::min(ci, T - i0);
          if (!mx8lt::st().ensurePlan(T * K, nn * K, Sp, 1, CUDA_R_16BF)) { useOpmBf16 = false; break; }
        }
      }
#else
      if (useOpmBf16) {
        for (int i0 = 0; i0 < T; i0 += ci) {
          const int nn = std::min(ci, T - i0);
          if (!mx8lt::st().ensurePlan(T * K, nn * K, Sp, 1, CUDA_R_16BF)) { useOpmBf16 = false; break; }
        }
      }
#endif
      if (useOpmMx8 && !useOpmBf16) {
        for (int i0 = 0; i0 < T; i0 += ci) {
          const int nn = std::min(ci, T - i0);
          if (!mx8lt::st().ensurePlan(T * K, nn * K, Sp, 1, CUDA_R_32F)) { useOpmMx8 = false; break; }
        }
      }
      __nv_bfloat16* oBf16 = useOpmBf16 ? tmp<__nv_bfloat16>((size_t)ci * (size_t)K * (size_t)T * (size_t)K) : nullptr;
      float* O = useOpmBf16 ? nullptr : tmpf((size_t)ci * (size_t)K * (size_t)T * (size_t)K);
      if (useOpmBf16 && (((uintptr_t)oBf16) & 15u) != 0) {
        fr(oBf16); oBf16 = nullptr; useOpmBf16 = false;
#if LF_OFOLD_OPM_NV4 && LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && LF_OFOLD_OPM_MX8_BETA && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120900
        if (useOpmNv4) { useOpmNv4 = false; Sp = (S + 31) & ~31; }
#endif
        O = tmpf((size_t)ci * (size_t)K * (size_t)T * (size_t)K);
        for (int i0 = 0; i0 < T; i0 += ci) {
          const int nn = std::min(ci, T - i0);
          if (!mx8lt::st().ensurePlan(T * K, nn * K, Sp, 1, CUDA_R_32F)) { useOpmMx8 = false; break; }
        }
      }
      half* outerH = tmp<half>((size_t)ci * (size_t)T * (size_t)K * (size_t)K);
      float* y = tmpf((size_t)ci * (size_t)T * (size_t)Cz);
#if LF_OFOLD_OPM_NV4 && LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && LF_OFOLD_OPM_MX8_BETA && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120900
      const size_t srBytes = useOpmNv4 ? nv4lt::sfSize(T * K, Sp) : (useOpmMx8 ? mx8lt::sfSize(T * K, Sp) : 0);
      mx8lt::TmpGuard<uint8_t> rQ(useOpmNv4 ? (size_t)(T * K) * (size_t)(Sp >> 1) : (useOpmMx8 ? (size_t)(T * K) * (size_t)Sp : 0));
      mx8lt::TmpGuard<uint8_t> rSc(srBytes);
      if (useOpmNv4) {
        CK(cudaMemsetAsync(rSc.get(), 0, srBytes, STREAM));
        nv4lt::quantSbyNToNv4128x4K<<<dim3((T * K + 31) / 32, (Sp + 31) / 32), 256, 0, STREAM>>>(
            rH, rQ.get(), rSc.get(), S, T * K, Sp, T * K, 0);
      } else if (useOpmMx8) {
        CK(cudaMemsetAsync(rSc.get(), 0, srBytes, STREAM));
        mx8lt::quantSbyNToMx8128x4K<<<dim3((T * K + 31) / 32, (S + 31) / 32), 256, 0, STREAM>>>(
            rH, rQ.get(), rSc.get(), S, T * K, Sp, T * K, 0);
      }
#else
      const size_t srBytes = useOpmMx8 ? mx8lt::sfSize(T * K, Sp) : 0;
      mx8lt::TmpGuard<uint8_t> rQ(useOpmMx8 ? (size_t)(T * K) * (size_t)Sp : 0);
      mx8lt::TmpGuard<uint8_t> rSc(srBytes);
      if (useOpmMx8) {
        CK(cudaMemsetAsync(rSc.get(), 0, srBytes, STREAM));
        mx8lt::quantSbyNToMx8128x4K<<<dim3((T * K + 31) / 32, (S + 31) / 32), 256, 0, STREAM>>>(
            rH, rQ.get(), rSc.get(), S, T * K, Sp, T * K, 0);
      }
#endif
#else
      float* O = tmpf((size_t)ci * (size_t)K * (size_t)T * (size_t)K);
      half* outerH = tmp<half>((size_t)ci * (size_t)T * (size_t)K * (size_t)K);
      float* y = tmpf((size_t)ci * (size_t)T * (size_t)Cz);
#if LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
      bool useOpmMx8 = !EXACT && !mx8lt::userNoFp8() && S >= 32 && mx8lt::st().ready() && (((T * K) & 15) == 0);
      const int Sp = useOpmMx8 ? ((S + 31) & ~31) : 0;
      if (useOpmMx8) {
        for (int i0 = 0; i0 < T; i0 += ci) {
          const int nn = std::min(ci, T - i0);
          if (!mx8lt::st().ensurePlan(T * K, nn * K, Sp, 1, CUDA_R_32F)) { useOpmMx8 = false; break; }
        }
      }
      const size_t srBytes = useOpmMx8 ? mx8lt::sfSize(T * K, Sp) : 0;
      mx8lt::TmpGuard<uint8_t> rQ(useOpmMx8 ? (size_t)(T * K) * (size_t)Sp : 0);
      mx8lt::TmpGuard<uint8_t> rSc(srBytes);
      if (useOpmMx8) {
        CK(cudaMemsetAsync(rSc.get(), 0, srBytes, STREAM));
        mx8lt::quantSbyNToMx8128x4K<<<dim3((T * K + 31) / 32, (S + 31) / 32), 256, 0, STREAM>>>(
            rH, rQ.get(), rSc.get(), S, T * K, Sp, T * K, 0);
      }
#endif
#endif
      for (int i0 = 0; i0 < T; i0 += ci) {
        const int n = std::min(ci, T - i0);
#if LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
        bool didOpmBf16 = false;
        if (useOpmBf16) {
#if LF_OFOLD_OPM_NV4 && LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && LF_OFOLD_OPM_MX8_BETA && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120900
          if (useOpmNv4) {
            const cublasStatus_t stOpm = nv4lt::opmGemmTNStatus(
                lH, oBf16, n * K, T * K, S, T * K, i0 * K, rQ.get(), rSc.get(), Sp, CUDA_R_16BF);
            if (stOpm != CUBLAS_STATUS_SUCCESS) lfFailJob("ofold: nv4lt opmGemmTN BF16 failed");
          } else {
            const cublasStatus_t stOpm = mx8lt::opmGemmTNStatus(
                lH, oBf16, n * K, T * K, S, T * K, i0 * K, rQ.get(), rSc.get(), Sp, CUDA_R_16BF);
            if (stOpm != CUBLAS_STATUS_SUCCESS) lfFailJob("ofold: opmGemmTN BF16 failed");
          }
#else
          const cublasStatus_t stOpm = mx8lt::opmGemmTNStatus(
              lH, oBf16, n * K, T * K, S, T * K, i0 * K, rQ.get(), rSc.get(), Sp, CUDA_R_16BF);
          if (stOpm != CUBLAS_STATUS_SUCCESS) lfFailJob("ofold: opmGemmTN BF16 failed");
#endif
          didOpmBf16 = true;
        } else if (!(useOpmMx8 && mx8lt::opmGemmTN(lH, O, n * K, T * K, S, T * K, i0 * K, rQ.get(), rSc.get(), Sp))) {
          lin80::gemmTN16(lH + (size_t)i0 * (size_t)K, rH, O, n * K, T * K, S, T * K, T * K, T * K);
        }
#elif LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
        if (!(useOpmMx8 && mx8lt::opmGemmTN(lH, O, n * K, T * K, S, T * K, i0 * K, rQ.get(), rSc.get(), Sp)))
          lin80::gemmTN16(lH + (size_t)i0 * (size_t)K, rH, O, n * K, T * K, S, T * K, T * K, T * K);
#else
        lin80::gemmTN16(lH + (size_t)i0 * (size_t)K, rH, O, n * K, T * K, S, T * K, T * K, T * K);
#endif
#if LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
        bool didOpmFuse = false;
        const size_t nPairs = (size_t)n * (size_t)T;
        if (K == 32 && nPairs >= 256u && nPairs <= (size_t)INT_MAX && (Cz & 15) == 0 &&
            (double)Cz * (double)nPairs * 1024.0 >= 1.0e9 &&
#if LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
            (((uintptr_t)(O ? (const void*)O : (const void*)oBf16) | (uintptr_t)wO.h | (uintptr_t)y) & 15u) == 0 &&
#else
            (((uintptr_t)O | (uintptr_t)wO.h | (uintptr_t)y) & 15u) == 0 &&
#endif
            count && !dmx8::skip() && dmx8::st().ready()) {
          const size_t padPairs = (nPairs + 127u) & ~size_t(127u);
#if LF_OFOLD_OPM_NV4 && LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && LF_OFOLD_OPM_MX8_BETA && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120900
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            const float* opmBiasTry = p("output_projection/bias");
            if (didOpmBf16 && T >= 256 && S >= 64 && Cz == 512 && opmBiasTry &&
                (((uintptr_t)(z + (size_t)i0 * (size_t)T * 512u) | (uintptr_t)opmBiasTry) & 15u) == 0 &&
                nv4lt::st().ensurePlan(512, (int)nPairs, 1024, 1, CUDA_R_16BF) &&
                nv4lt::st().getWeight(wO.h, 512, 1024)) {
              nv4lt::TmpGuard<uint8_t> oQ4(padPairs * 512u, /*allowFail=*/false);
              nv4lt::TmpGuard<uint8_t> oSc4(nv4lt::sfSize((int)nPairs, 1024), /*allowFail=*/false);
              if (!oQ4 || !oSc4) lfFailJob("ofold: nv4lt opmOut buffer alloc failed");
              nv4lt::opmRearrangeBf16ToNv4K<<<(unsigned)padPairs, 128, 0, STREAM>>>(
                  oQ4.get(), oSc4.get(), reinterpret_cast<const uint4*>(oBf16), (int)nPairs, T,
                  count + (size_t)i0 * (size_t)T, 1e-3f, 16.f);
              const cublasStatus_t stOut = nv4lt::gemmPreQuantXStatus(
                  oQ4.get(), oSc4.get(), wO.h, z + (size_t)i0 * (size_t)T * 512u,
                  nPairs, 1024, 512, CUDA_R_16BF, 1.0f, 1.f / 16.f);
              if (stOut == CUBLAS_STATUS_SUCCESS) {
                opmBias512K<<<blocks(nPairs * 32u, 128), 128, 0, STREAM>>>(
                    z + (size_t)i0 * (size_t)T * 512u, opmBiasTry, count + (size_t)i0 * (size_t)T, nPairs, 1e-3f);
                continue;
              }
              if (stOut != CUBLAS_STATUS_NOT_SUPPORTED) lfFailJob("ofold: nv4lt opmOut gemm failed");
            }
          }
#endif
#if LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_MX8_LT
          dmx8::TmpGuard<uint8_t> oQ(padPairs * 1024u, /*allowFail=*/false);
          dmx8::TmpGuard<uint8_t> oSc(dmx8::sfSize((int)nPairs, 1024), /*allowFail=*/false);
          if (!oQ || !oSc) lfFailJob("ofold: opm mx8 buffer alloc failed");
#else
          dmx8::TmpGuard<uint8_t> oQ(padPairs * 1024u);
          dmx8::TmpGuard<uint8_t> oSc(dmx8::sfSize((int)nPairs, 1024));
#endif
          if (oQ && oSc) {
#if LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_MX8_LT
            if (didOpmBf16) {
              opmRearrangeBf16ToMx8K<<<(unsigned)padPairs, 128, 0, STREAM>>>(
                  oQ.get(), oSc.get(), reinterpret_cast<const uint4*>(oBf16), (int)nPairs, T, count + (size_t)i0 * (size_t)T, 1e-3f);
            } else
#endif
            opmRearrange32ToMx8K<<<(unsigned)padPairs, 128, 0, STREAM>>>(
                oQ.get(), oSc.get(), reinterpret_cast<const float4*>(O), (int)nPairs, T, count + (size_t)i0 * (size_t)T, 1e-3f);
#if LF_OFOLD_OPM_MX8_BETA
            if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
              const float* opmBiasTry = p("output_projection/bias");
              if (Cz == 512 && opmBiasTry &&
                  (((uintptr_t)(z + (size_t)i0 * (size_t)T * 512u) | (uintptr_t)opmBiasTry) & 15u) == 0 &&
                  dmx8::gemmPreQuantX(oQ.get(), oSc.get(), wO.h, z + (size_t)i0 * (size_t)T * 512u, nPairs, 1024, 512, CUDA_R_16BF, 1.0f)) {
                opmBias512K<<<blocks(nPairs * 32u, 128), 128, 0, STREAM>>>(
                    z + (size_t)i0 * (size_t)T * 512u, opmBiasTry, count + (size_t)i0 * (size_t)T, nPairs, 1e-3f);
                continue;
              }
            }
#endif
            didOpmFuse = dmx8::gemmPreQuantX(oQ.get(), oSc.get(), wO.h, y, nPairs, 1024, Cz, CUDA_R_32F);
          }
        }
        if (!didOpmFuse)
#endif
        {
#if LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
          if (didOpmBf16) {
            opmRearrangeBf16ToHalfK<<<blocks((size_t)n * (size_t)T * 1024u, 256), 256, 0, STREAM>>>(
                outerH, oBf16, n, T, count + (size_t)i0 * (size_t)T, 1e-3f);
          } else
#endif
          lin80::opmRearrangeToHalf(outerH, O, n, T, K, count + (size_t)i0 * (size_t)T, 1e-3f);
          lin(outerH, wO, y, (size_t)n * (size_t)T, K * K, Cz);
        }
        const float* opmBias = p("output_projection/bias");
#if LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
        if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
          if (Cz == 512 && count && opmBias && (((uintptr_t)(z + (size_t)i0 * (size_t)T * 512u) | (uintptr_t)y | (uintptr_t)opmBias) & 15u) == 0) {
            opmFinishMeanVec512K<<<blocks((size_t)n * (size_t)T * 32u, 128), 128, 0, STREAM>>>(
                z + (size_t)i0 * (size_t)T * 512u, y, opmBias, count + (size_t)i0 * (size_t)T, (size_t)n * (size_t)T, 1e-3f);
            continue;
          }
        }
#endif
        opmFinishMeanK<<<blocks((size_t)n * (size_t)T * (size_t)Cz), 256, 0, STREAM>>>(
            z + (size_t)i0 * (size_t)T * (size_t)Cz, y, opmBias,
            count + (size_t)i0 * (size_t)T, (size_t)n * (size_t)T, Cz, 1e-3f);
      }
#if LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
      rSc.reset(); rQ.reset();
#endif
#if LF_OFOLD_OPM_BF16_OUT && LF_OFOLD_OPM_MX8_FUSE && LF_OFOLD_DENSE_MX8 && LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
      fr(lH); fr(rH); fr(oBf16); fr(O); fr(outerH); fr(y);
#else
      fr(lH); fr(rH); fr(O); fr(outerH); fr(y);
#endif
      return;
    }
  }
#endif
  float* x = tmpf(R * Cm); float* l = tmpf(R * K); float* r = tmpf(R * K);
  ln(m, x, R, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
  lin(x, p("left_projection/weight"), l, R, Cm, K); scaleRows(l, l, mm, R, K);
  lin(x, p("right_projection/weight"), r, R, Cm, K); scaleRows(r, r, mm, R, K);
  fr(x);
  const size_t rowBytes = (size_t)K * T * K * 4;
  const int ci = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)256 << 20) / rowBytes));
  float* O = tmpf((size_t)ci * K * T * K); float* outer = tmpf((size_t)ci * T * K * K); float* y = tmpf((size_t)ci * T * Cz);
  for (int i0 = 0; i0 < T; i0 += ci) {
    const int n = std::min(ci, T - i0);
    gemmTN(l + (size_t)i0 * K, r, O, n * K, T * K, S, T * K, T * K, T * K);
    if (EXACT) {
      opmRearrangeK<<<blocks((size_t)n * T * K * K), 256, 0, STREAM>>>(outer, O, n, T, K);
      lin(outer, p("output_projection/weight"), y, (size_t)n * T, K * K, Cz, p("output_projection/bias"));
      opmFinishK<<<blocks((size_t)n * T * Cz), 256, 0, STREAM>>>(z + (size_t)i0 * T * Cz, y, count + (size_t)i0 * T, (size_t)n * T, Cz, 1e-3f);
    } else {   // the sum over rows divided by its count before the f16 product (a deep alignment's sum passes f16's 65504)
      opmRearrangeK<<<blocks((size_t)n * T * K * K), 256, 0, STREAM>>>(outer, O, n, T, K, count + (size_t)i0 * T, 1e-3f);
      lin(outer, p("output_projection/weight"), y, (size_t)n * T, K * K, Cz);
      opmFinishMeanK<<<blocks((size_t)n * T * Cz), 256, 0, STREAM>>>(z + (size_t)i0 * T * Cz, y, p("output_projection/bias"),
                                                                     count + (size_t)i0 * T, (size_t)n * T, Cz, 1e-3f);
    }
  }
  fr(l); fr(r); fr(O); fr(outer); fr(y);
}
// a generic 4-axis strided copy: dst contiguous (d0, d1, d2, d3)
__global__ void perm4K(float* dst, const float* src, long long d1, long long d2, long long d3, long long s0, long long s1,
                       long long s2, long long s3, size_t n) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  long long i3 = t % d3, r = t / d3, i2 = r % d2; r /= d2; long long i1 = r % d1, i0 = r / d1;
  dst[t] = src[i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3];
}
#else
;
#endif
inline void perm4(float* dst, const float* src, long long d0, long long d1, long long d2, long long d3, long long s0,
                  long long s1, long long s2, long long s3) {
  size_t n = (size_t)(d0 * d1 * d2 * d3);
  if (n) perm4K<<<blocks(n), 256, 0, STREAM>>>(dst, src, d1, d2, d3, s0, s1, s2, s3, n);
}
#ifndef LF_OFOLD_PWA_MODE
#define LF_OFOLD_PWA_MODE 0
#endif
#if LF_OFOLD_PWA_MODE < 0 || LF_OFOLD_PWA_MODE > 2
#error "LF_OFOLD_PWA_MODE must be 0, 1, or 2"
#endif
#if LF_OFOLD_PWA_MODE == 2 && !LF_OFOLD_DENSE_MX8
#warning "LF_OFOLD_PWA_MODE=2 has no effect without LF_OFOLD_DENSE_MX8=1"
#endif

#if LF_OFOLD_PWA_MODE == 1 && LF_OFOLD_LIN80
// Pad [H, T, T] -> [H, Tp, Tp] (zero out padded tail) for align8 s16816 Tensor Core bgemm16.
__global__ void __launch_bounds__(256)
padHalfBatchSqK(half* __restrict__ dst, const half* __restrict__ src, int H, int T, int Tp) 
#if LF_OFOLD_OWN(0)
{
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)H * (size_t)Tp * (size_t)Tp;
  if (idx >= tot) return;
  const int j = (int)(idx % (size_t)Tp);
  const size_t r = idx / (size_t)Tp;
  const int i = (int)(r % (size_t)Tp);
  const int h = (int)(r / (size_t)Tp);
  dst[idx] = (i < T && j < T) ? src[((size_t)h * (size_t)T + (size_t)i) * (size_t)T + (size_t)j] : __float2half_rn(0.f);
}
#else
;
#endif

// [S, T, H, D] -> [H, Tp, S, D] padded in T (zero rows i >= T), groups of 4 channels.
template <bool Gate>
__global__ void __launch_bounds__(256)
pairHead4PadK(half* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ g,
              unsigned n4, unsigned S, unsigned T, unsigned Tp, unsigned inner4, unsigned d4) 
#if LF_OFOLD_OWN(0)
{
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const unsigned row = t / inner4, col = t - row * inner4;
  const unsigned s = row / T, i = row - s * T;
  const unsigned h = col / d4, d = col - h * d4;
  const size_t u = (((size_t)h * (size_t)Tp + (size_t)i) * (size_t)S + (size_t)s) * (size_t)d4 + (size_t)d;
  float4 v = reinterpret_cast<const float4*>(src)[Gate ? u : t];
  if constexpr (Gate) {
    const float4 gate = reinterpret_cast<const float4*>(g)[t];
    v.x = lin80::sigmF(gate.x) * v.x; v.y = lin80::sigmF(gate.y) * v.y;
    v.z = lin80::sigmF(gate.z) * v.z; v.w = lin80::sigmF(gate.w) * v.w;
  }
  reinterpret_cast<uint2*>(dst)[Gate ? t : u] = make_uint2(lin80::packH2(v.x, v.y), lin80::packH2(v.z, v.w));
}
#else
;
#endif

// Zero padded rows T..Tp-1 in [H, Tp, S*d4] uint2 layout (only if Tp > T).
__global__ void __launch_bounds__(256)
zeroPadRowsU2K(uint2* __restrict__ dst, unsigned H, unsigned T, unsigned Tp, unsigned rowU2) 
#if LF_OFOLD_OWN(0)
{
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned padR = Tp - T;
  const size_t tot = (size_t)H * (size_t)padR * (size_t)rowU2;
  if (idx >= tot) return;
  const unsigned c = (unsigned)(idx % (size_t)rowU2);
  const size_t r = idx / (size_t)rowU2;
  const unsigned dr = (unsigned)(r % (size_t)padR);
  const unsigned h = (unsigned)(r / (size_t)padR);
  dst[((size_t)h * (size_t)Tp + (size_t)(T + dr)) * (size_t)rowU2 + (size_t)c] = make_uint2(0u, 0u);
}
#else
;
#endif

// Fused return trip when bgemm16 writes half [H, Tp, S*D] (saves 50% DRAM on oh!): read half2/uint2, apply sigmoid(g), write half.
__global__ void __launch_bounds__(256)
pairHead4HalfInPadK(half* __restrict__ dst, const half* __restrict__ src, const float* __restrict__ g,
                    unsigned n4, unsigned S, unsigned T, unsigned Tp, unsigned Np4, unsigned inner4, unsigned d4) 
#if LF_OFOLD_OWN(0)
{
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const unsigned row = t / inner4, col = t - row * inner4;
  const unsigned s = row / T, i = row - s * T;
  const unsigned h = col / d4, d = col - h * d4;
  const size_t u = ((size_t)h * (size_t)Tp + (size_t)i) * (size_t)Np4 + (size_t)s * (size_t)d4 + (size_t)d;
  const uint2 hu = reinterpret_cast<const uint2*>(src)[u];
  const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
  const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
  const float4 gate = reinterpret_cast<const float4*>(g)[t];
  reinterpret_cast<uint2*>(dst)[t] = make_uint2(
      lin80::packH2(lin80::sigmF(gate.x) * v0.x, lin80::sigmF(gate.y) * v0.y),
      lin80::packH2(lin80::sigmF(gate.z) * v1.x, lin80::sigmF(gate.w) * v1.y));
}
#else
;
#endif

// Pad [H, Tp, Tp] half rows/cols & launch bgemm16 -> half [H, Tp, S*hs] (align8 s16816 Tensor Core!)
inline void bgemm16HalfOut(const half* A, const half* B, half* C, int m, int n, int k, int batch,
                           long long sA, long long sB, long long sC, int lda, int ldb, int ldc) {
  const float one = 1.f, zero = 0.f;
  CB(cublasGemmStridedBatchedEx(
      H, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, B, CUDA_R_16F, ldb, sB,
      A, CUDA_R_16F, lda, sA, &zero, C, CUDA_R_16F, ldc, sC, batch,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
#elif LF_OFOLD_PWA_MODE == 2 && LF_OFOLD_LIN80 && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
// Quantize wH [H, T, T] -> wQ [H, Tp, Tp] + 128x4 ue8m0 wSc (1 warp per 32-col K-block? 1 warp per row).
__global__ void __launch_bounds__(256)
quantPwaWToMx8K(const half* __restrict__ wH, uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                int H, int T, int Tp) 
#if LF_OFOLD_OWN(0)
{
  const int row = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int h = (int)blockIdx.y;
  const int nKb = Tp >> 5, mPad = (Tp + 127) & ~127, kPad = (nKb + 3) & ~3;
  uint8_t* qb = Q + (size_t)h * (size_t)Tp * (size_t)Tp;
  uint8_t* sb = Sc + (size_t)h * (size_t)mPad * (size_t)kPad;
  if (row >= T) {
    if (row < Tp) {
      for (int c = lane; c < Tp; c += 32) qb[(size_t)row * (size_t)Tp + (size_t)c] = 0u;
    }
    if (row < mPad) {
      for (int kb = lane; kb < kPad; kb += 32) sb[dmx8::sfOff128x4(row, kb, nKb)] = 0u;
    }
    return;
  }
  const int g = lane >> 2, sub = lane & 3;
  const half* sr = wH + ((size_t)h * (size_t)T + (size_t)row) * (size_t)T;
  uint8_t* qr = qb + (size_t)row * (size_t)Tp;
  for (int kb0 = 0; kb0 < nKb; kb0 += 8) {
    const int kb = kb0 + g;
    if (kb < nKb) {
      const int c0 = kb * 32 + sub * 8;
      float fv[8]; float m = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float val = (c0 + q < T) ? __half2float(sr[c0 + q]) : 0.f;
        fv[q] = val;
        m = isfinite(val) ? fmaxf(m, fabsf(val)) : __int_as_float(0x7f800000);
      }
      const unsigned smask = 0xfu << (g * 4);
      m = fmaxf(m, __shfl_xor_sync(smask, m, 1));
      m = fmaxf(m, __shfl_xor_sync(smask, m, 2));
      const uint32_t code = dmx8::ue8m0Of(m);
      const float inv = dmx8::ue8m0Inv(code);
      alignas(8) uint8_t outb[8];
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        __nv_fp8_e4m3 p((code >= 1u && code <= 253u) ? (fv[q] * inv) : 0.f);
        outb[q] = (code == 0xFFu) ? 0x7fu : *reinterpret_cast<uint8_t*>(&p);
      }
      *reinterpret_cast<uint2*>(qr + c0) = *reinterpret_cast<const uint2*>(outb);
      if (sub == 0) sb[dmx8::sfOff128x4(row, kb, nKb)] = (uint8_t)code;
    } else if (sub == 0 && kb < kPad) {
      sb[dmx8::sfOff128x4(row, kb, nKb)] = 0u;
    }
  }
}
#else
;
#endif

// Transpose + quantize v [S, T, H, D] (float) -> vhQ [H, Np, Tp] + 128x4 ue8m0 vhSc (Np = S*D rounded to 32).
// Tile: 32 j-rows (K) x 32 d-cols (N) per block, dim3(Tp/32, (S*D+31)/32, H).
// Wait: N = S*D -> d varies fastest in v[s, j, h, d] -> 100% coalesced load along d, SMEM transpose, 100% coalesced MX8 store along j!
__global__ void __launch_bounds__(256)
perm4VToMx8K(const float* __restrict__ v, uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
             int S, int T, int Tp, int H, int hs, int Np) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float sm[32][33];
  const int kb = (int)blockIdx.x, j0 = kb * 32;
  const int nb = (int)blockIdx.y, n0 = nb * 32;
  const int h = (int)blockIdx.z;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int inner = H * hs;
  const int N = S * hs;
  const int nKb = Tp >> 5, mPad = (Np + 127) & ~127, kPad = (nKb + 3) & ~3;
  // Load 32 j x 32 n (n = s*hs + d)
  for (int dj = warp; dj < 32; dj += 8) {
    const int j = j0 + dj;
    const int n = n0 + lane;
    float val = 0.f;
    if (j < T && n < N) {
      const int s = n / hs, d = n - s * hs;
      val = v[((size_t)s * (size_t)T + (size_t)j) * (size_t)inner + (size_t)(h * hs + d)];
    }
    sm[lane][dj] = val;  // transposed: row=dn, col=dj!
  }
  __syncthreads();
  uint8_t* qb = Q + (size_t)h * (size_t)Np * (size_t)Tp;
  uint8_t* sb = Sc + (size_t)h * (size_t)mPad * (size_t)kPad;
  for (int dn = warp; dn < 32; dn += 8) {
    const int n = n0 + dn;
    if (n >= Np) continue;
    const float val = sm[dn][lane];
    float m = isfinite(val) ? fabsf(val) : __int_as_float(0x7f800000);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const uint32_t code = (n < N) ? dmx8::ue8m0Of(m) : 0u;
    uint8_t qv = 0u;
    if (n < N) {
      if (code >= 1u && code <= 253u) { __nv_fp8_e4m3 p(val * dmx8::ue8m0Inv(code)); qv = *reinterpret_cast<uint8_t*>(&p); }
      else if (code == 0xFFu) qv = 0x7fu;
    }
    qb[(size_t)n * (size_t)Tp + (size_t)(j0 + lane)] = qv;
    if (lane == 0) {
      sb[dmx8::sfOff128x4(n, kb, nKb)] = (uint8_t)code;
      if (kb == nKb - 1) {
        for (int kp = nKb; kp < kPad; ++kp) sb[dmx8::sfOff128x4(n, kp, nKb)] = 0u;
      }
    }
  }
}
#else
;
#endif

__global__ void __launch_bounds__(256)
pairHead4HalfInPadK(half* __restrict__ dst, const half* __restrict__ src, const float* __restrict__ g,
                    unsigned n4, unsigned S, unsigned T, unsigned Tp, unsigned Np4, unsigned inner4, unsigned d4) 
#if LF_OFOLD_OWN(0)
{
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const unsigned row = t / inner4, col = t - row * inner4;
  const unsigned s = row / T, i = row - s * T;
  const unsigned h = col / d4, d = col - h * d4;
  const size_t u = ((size_t)h * (size_t)Tp + (size_t)i) * (size_t)Np4 + (size_t)s * (size_t)d4 + (size_t)d;
  const uint2 hu = reinterpret_cast<const uint2*>(src)[u];
  const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
  const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
  const float4 gate = reinterpret_cast<const float4*>(g)[t];
  reinterpret_cast<uint2*>(dst)[t] = make_uint2(
      lin80::packH2(lin80::sigmF(gate.x) * v0.x, lin80::sigmF(gate.y) * v0.y),
      lin80::packH2(lin80::sigmF(gate.z) * v1.x, lin80::sigmF(gate.w) * v1.y));
}
#else
;
#endif
#endif

// MsaPairWeightedAveraging: m += out(gate(x) * sum_j softmax_j(pair logits[h,i,j]) v[s,j,h])
template <class PT>
inline void pairWeightedAverage(const L& p, float* m, const PT* z, const float* mask2, int S, int T, int Cm, int Cz) {
  using XT = typename XOf<PT>::T;
  const int H = p.dim("pair_projection/weight", 0), inner = p.dim("value_projection/weight", 0), hs = inner / H;
  const size_t R = (size_t)S * T, P = (size_t)T * T;
#if LF_OFOLD_LIN80
  const Wp wV = p("value_projection/weight"), wG = p("gate_projection/weight"), wO = p("output_projection/weight");
  if (!EXACT && wV.h && wG.h && wO.h) {
    // Finish the pair projection before allocating the MSA buffers.
    float* lg = nullptr;
#if LF_OFOLD_PWA_LN_BIAS_TC && LF_OFOLD_PAIRFUSE80_V3
    if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
      const Wp ppw = p("pair_projection/weight");
      lg = pairfuse80::tryLnBf16ToBias512(
          z, P, Cz, p("pair_norm/weight"), p("pair_norm/bias"), ppw.h, H);
    }
#endif
    if (!lg) {
      XT* zn = tmp<XT>(P * (size_t)Cz);
      lg = tmpf(P * (size_t)H);
      ln(z, zn, P, Cz, p("pair_norm/weight"), p("pair_norm/bias"));
      lin(zn, p("pair_projection/weight"), lg, P, Cz, H);
      fr(zn);
    }
    float* w = tmpf(P * (size_t)H);
    perm(w, lg, H, T, T, 1, (long long)T * H, H);
    fr(lg);
    softmaxRows(w, (size_t)H * (size_t)T, T, mask2, T, -1e6f);
    half* wH = tmp<half>(P * (size_t)H);
    toHalfRowsK<float><<<blocks(P * (size_t)H), 256, 0, STREAM>>>(w, wH, P, H, H);
    fr(w);
#if LF_OFOLD_MSA_ROWCHUNK
    const size_t pwaRowBytes = (size_t)T * ((size_t)Cm * sizeof(half) + (size_t)inner * (2 * sizeof(float) + sizeof(half)));
    const size_t pwaBudget = (size_t)std::max(1, LF_OFOLD_MSA_ROWCHUNK_MIB) << 20;
    const int pwaCs = (int)std::max<size_t>(1, std::min<size_t>((size_t)std::max(0, S), pwaBudget / std::max<size_t>(1, pwaRowBytes)));
    bool wFreed = false;
    for (int s0 = 0; s0 < S; s0 += pwaCs) {
      const int ns = std::min(pwaCs, S - s0);
      const size_t Rn = (size_t)ns * (size_t)T;
      float* ms = m + (size_t)s0 * (size_t)T * (size_t)Cm;
      half* xH = tmp<half>(Rn * (size_t)Cm);
      float* v = tmpf(Rn * (size_t)inner);
      ln(ms, xH, Rn, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
      lin(xH, wV, v, Rn, Cm, inner);
#if LF_OFOLD_PWA_MODE == 1 && LF_OFOLD_LIN80
      {
        const int Tp = (T + 7) & ~7;
        const size_t n4 = Rn * (size_t)inner / 4;
        const int N = ns * hs;
        const bool vec = hs > 0 && hs * H == inner && !(hs & 3) && !(N & 7) && n4 > 0 && n4 <= 0xffffffffu &&
                         (((uintptr_t)v | (uintptr_t)wH) & 15u) == 0;
        if (vec && T >= 64) {
          half* wPad = (Tp == T) ? wH : tmp<half>((size_t)H * (size_t)Tp * (size_t)Tp);
          if (Tp != T) padHalfBatchSqK<<<blocks((size_t)H * (size_t)Tp * (size_t)Tp), 256, 0, STREAM>>>(wPad, wH, H, T, Tp);
          half* vhH = tmp<half>((size_t)H * (size_t)Tp * (size_t)N);
          pairHead4PadK<false><<<blocks(n4), 256, 0, STREAM>>>(vhH, v, nullptr, (unsigned)n4, ns, T, Tp, inner / 4, hs / 4);
          if (Tp > T) {
            zeroPadRowsU2K<<<blocks((size_t)H * (size_t)(Tp - T) * (size_t)(N / 4)), 256, 0, STREAM>>>(
                reinterpret_cast<uint2*>(vhH), H, T, Tp, (unsigned)(N / 4));
          }
          fr(v);
          half* ohH = tmp<half>((size_t)H * (size_t)Tp * (size_t)N);
          bgemm16HalfOut(wPad, vhH, ohH, Tp, N, Tp, H, (long long)Tp * Tp, (long long)Tp * N, (long long)Tp * N, Tp, N, N);
          if (Tp != T) fr(wPad);
          if (s0 + ns >= S) { fr(wH); wFreed = true; }
          fr(vhH);
          float* g = tmpf(Rn * (size_t)inner);
          lin(xH, wG, g, Rn, Cm, inner);
          fr(xH);
          half* vH = tmp<half>(Rn * (size_t)inner);
          pairHead4HalfInPadK<<<blocks(n4), 256, 0, STREAM>>>(vH, ohH, g, (unsigned)n4, ns, T, Tp, (unsigned)(N / 4), inner / 4, hs / 4);
          fr(ohH); fr(g);
          lin(vH, wO, ms, Rn, inner, Cm, nullptr, 1.f);
          fr(vH);
          continue;
        }
      }
#elif LF_OFOLD_PWA_MODE == 2 && LF_OFOLD_LIN80 && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
      {
        const int Tp = (T + 31) & ~31;
        const int N = ns * hs;
        const int Np = (N + 31) & ~31;
        const size_t n4 = Rn * (size_t)inner / 4;
        const bool vec = hs > 0 && hs * H == inner && !(hs & 3) && !(Np & 31) && n4 > 0 && n4 <= 0xffffffffu &&
                         (((uintptr_t)v | (uintptr_t)wH) & 15u) == 0;
        if (vec && T >= 64 && !dmx8::userNoFp8() && !dmx8::skip() && dmx8::st().ready() &&
            dmx8::st().ensurePlan(Np, Tp, Tp, H, CUDA_R_16F)) {
          const size_t sWs = (size_t)H * dmx8::sfSize(Tp, Tp);
          const size_t sVs = (size_t)H * dmx8::sfSize(Np, Tp);
          dmx8::TmpGuard<uint8_t> wQ((size_t)H * (size_t)Tp * (size_t)Tp, /*allowFail=*/false);
          dmx8::TmpGuard<uint8_t> wSc(sWs, /*allowFail=*/false);
          dmx8::TmpGuard<uint8_t> vQ((size_t)H * (size_t)Np * (size_t)Tp, /*allowFail=*/false);
          dmx8::TmpGuard<uint8_t> vSc(sVs, /*allowFail=*/false);
          dmx8::TmpGuard<half> ohH((size_t)H * (size_t)Tp * (size_t)Np, /*allowFail=*/false);
          if (!wQ || !wSc || !vQ || !vSc || !ohH) lfFailJob("ofold: pwa mx8 buffer alloc failed");
          quantPwaWToMx8K<<<dim3(((Tp + 127) & ~127) / 8, H), 256, 0, STREAM>>>(wH, wQ.get(), wSc.get(), H, T, Tp);
          CK(cudaMemsetAsync(vSc.get(), 0, sVs, STREAM));
          perm4VToMx8K<<<dim3(Tp / 32, (Np + 31) / 32, H), 256, 0, STREAM>>>(v, vQ.get(), vSc.get(), ns, T, Tp, H, hs, Np);
          const cublasStatus_t stPwa = dmx8::runGemmStatus(Np, Tp, Tp, H, vQ.get(), vSc.get(), wQ.get(), wSc.get(), ohH.get(), CUDA_R_16F);
          if (stPwa == CUBLAS_STATUS_NOT_SUPPORTED) {
            // Unsupported config falls through cleanly to FP16 below.
          } else if (stPwa != CUBLAS_STATUS_SUCCESS) {
            lfFailJob("ofold: dmx8 pwa bgemm failed");
          } else {
            fr(v);
            wQ.reset(); wSc.reset(); vQ.reset(); vSc.reset();
            if (s0 + ns >= S) { fr(wH); wFreed = true; }
            float* g = tmpf(Rn * (size_t)inner);
            lin(xH, wG, g, Rn, Cm, inner);
            fr(xH);
            half* vH = tmp<half>(Rn * (size_t)inner);
            pairHead4HalfInPadK<<<blocks(n4), 256, 0, STREAM>>>(vH, ohH.get(), g, (unsigned)n4, ns, T, Tp, (unsigned)(Np / 4), inner / 4, hs / 4);
            ohH.reset(); fr(g);
            lin(vH, wO, ms, Rn, inner, Cm, nullptr, 1.f);
            fr(vH);
            continue;
          }
        }
      }
#endif
      half* vhH = tmp<half>(Rn * (size_t)inner);
#if LF_OFOLD_LIN80_PWA4
      // All operands are arena or cudaMalloc temporaries, aligned to 256 bytes.
      const size_t n4 = Rn * (size_t)inner / 4;
      const bool vec = hs > 0 && hs * H == inner && !(hs & 3) && n4 > 0 && n4 <= 0xffffffffu;
      if (vec) {
        lin80::pairHead4K<false><<<blocks(n4), 256, 0, STREAM>>>(vhH, v, nullptr, (unsigned)n4, ns, T, inner / 4, hs / 4);
        fr(v);
      } else
#endif
      {
        lin80::perm4ToHalfK<<<blocks(Rn * (size_t)inner), 256, 0, STREAM>>>(
            vhH, v, T, ns, hs, hs, inner, (long long)T * inner, 1, Rn * (size_t)inner);
      }
      float* oh = tmpf(Rn * (size_t)inner);
      bgemm16(wH, vhH, oh, T, ns * hs, T, H, (long long)P, (long long)T * ns * hs, (long long)T * ns * hs,
              false, false, T, ns * hs, ns * hs);
      if (s0 + ns >= S) { fr(wH); wFreed = true; }
      fr(vhH);
#if LF_OFOLD_LIN80_PWA4
      if (vec) std::swap(v, oh);  // v was released after packing, keep the batched buffer for the gate
      else
#endif
        perm4(v, oh, ns, T, H, hs, hs, (long long)ns * hs, (long long)T * ns * hs, 1);
      fr(oh);
      float* g = tmpf(Rn * (size_t)inner);
      lin(xH, wG, g, Rn, Cm, inner);
      fr(xH);
      half* vH = tmp<half>(Rn * (size_t)inner);
#if LF_OFOLD_LIN80_PWA4
      if (vec) lin80::pairHead4K<true><<<blocks(n4), 256, 0, STREAM>>>(vH, v, g, (unsigned)n4, ns, T, inner / 4, hs / 4);
      else
#endif
        lin80::gateSigToHalf(vH, g, v, Rn * (size_t)inner);
      fr(g); fr(v);
      lin(vH, wO, ms, Rn, inner, Cm, nullptr, 1.f);
      fr(vH);
    }
    if (!wFreed) fr(wH);
#else
    half* xH = tmp<half>(R * (size_t)Cm);
    float* v = tmpf(R * (size_t)inner);
    ln(m, xH, R, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
    lin(xH, wV, v, R, Cm, inner);
#if LF_OFOLD_PWA_MODE == 1 && LF_OFOLD_LIN80
      {
        const int Tp = (T + 7) & ~7;
        const size_t n4 = R * (size_t)inner / 4;
        const int N = S * hs;
        const bool vec = hs > 0 && hs * H == inner && !(hs & 3) && !(N & 7) && n4 > 0 && n4 <= 0xffffffffu &&
                         (((uintptr_t)v | (uintptr_t)wH) & 15u) == 0;
        if (vec && T >= 64) {
          half* wPad = (Tp == T) ? wH : tmp<half>((size_t)H * (size_t)Tp * (size_t)Tp);
          if (Tp != T) padHalfBatchSqK<<<blocks((size_t)H * (size_t)Tp * (size_t)Tp), 256, 0, STREAM>>>(wPad, wH, H, T, Tp);
          half* vhH = tmp<half>((size_t)H * (size_t)Tp * (size_t)N);
          pairHead4PadK<false><<<blocks(n4), 256, 0, STREAM>>>(vhH, v, nullptr, (unsigned)n4, S, T, Tp, inner / 4, hs / 4);
          if (Tp > T) {
            zeroPadRowsU2K<<<blocks((size_t)H * (size_t)(Tp - T) * (size_t)(N / 4)), 256, 0, STREAM>>>(
                reinterpret_cast<uint2*>(vhH), H, T, Tp, (unsigned)(N / 4));
          }
          fr(v);
          half* ohH = tmp<half>((size_t)H * (size_t)Tp * (size_t)N);
          bgemm16HalfOut(wPad, vhH, ohH, Tp, N, Tp, H, (long long)Tp * Tp, (long long)Tp * N, (long long)Tp * N, Tp, N, N);
          if (Tp != T) fr(wPad);
          fr(wH);
          fr(vhH);
          float* g = tmpf(R * (size_t)inner);
          lin(xH, wG, g, R, Cm, inner);
          fr(xH);
          half* vH = tmp<half>(R * (size_t)inner);
          pairHead4HalfInPadK<<<blocks(n4), 256, 0, STREAM>>>(vH, ohH, g, (unsigned)n4, S, T, Tp, (unsigned)(N / 4), inner / 4, hs / 4);
          fr(ohH); fr(g);
          lin(vH, wO, m, R, inner, Cm, nullptr, 1.f);
          fr(vH);
          return;
        }
      }
#elif LF_OFOLD_PWA_MODE == 2 && LF_OFOLD_LIN80 && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
      {
        const int Tp = (T + 31) & ~31;
        const int N = S * hs;
        const int Np = (N + 31) & ~31;
        const size_t n4 = R * (size_t)inner / 4;
        const bool vec = hs > 0 && hs * H == inner && !(hs & 3) && !(Np & 31) && n4 > 0 && n4 <= 0xffffffffu &&
                         (((uintptr_t)v | (uintptr_t)wH) & 15u) == 0;
        if (vec && T >= 64 && !dmx8::userNoFp8() && !dmx8::skip() && dmx8::st().ready() &&
            dmx8::st().ensurePlan(Np, Tp, Tp, H, CUDA_R_16F)) {
          const size_t sWs = (size_t)H * dmx8::sfSize(Tp, Tp);
          const size_t sVs = (size_t)H * dmx8::sfSize(Np, Tp);
          dmx8::TmpGuard<uint8_t> wQ((size_t)H * (size_t)Tp * (size_t)Tp, /*allowFail=*/false);
          dmx8::TmpGuard<uint8_t> wSc(sWs, /*allowFail=*/false);
          dmx8::TmpGuard<uint8_t> vQ((size_t)H * (size_t)Np * (size_t)Tp, /*allowFail=*/false);
          dmx8::TmpGuard<uint8_t> vSc(sVs, /*allowFail=*/false);
          dmx8::TmpGuard<half> ohH((size_t)H * (size_t)Tp * (size_t)Np, /*allowFail=*/false);
          if (!wQ || !wSc || !vQ || !vSc || !ohH) lfFailJob("ofold: pwa mx8 buffer alloc failed");
          quantPwaWToMx8K<<<dim3(((Tp + 127) & ~127) / 8, H), 256, 0, STREAM>>>(wH, wQ.get(), wSc.get(), H, T, Tp);
          CK(cudaMemsetAsync(vSc.get(), 0, sVs, STREAM));
          perm4VToMx8K<<<dim3(Tp / 32, (Np + 31) / 32, H), 256, 0, STREAM>>>(v, vQ.get(), vSc.get(), S, T, Tp, H, hs, Np);
          const cublasStatus_t stPwa = dmx8::runGemmStatus(Np, Tp, Tp, H, vQ.get(), vSc.get(), wQ.get(), wSc.get(), ohH.get(), CUDA_R_16F);
          if (stPwa == CUBLAS_STATUS_NOT_SUPPORTED) {
            // Unsupported config falls through cleanly to FP16 below.
          } else if (stPwa != CUBLAS_STATUS_SUCCESS) {
            lfFailJob("ofold: dmx8 pwa bgemm failed");
          } else {
            fr(v);
            wQ.reset(); wSc.reset(); vQ.reset(); vSc.reset();
            fr(wH);
            float* g = tmpf(R * (size_t)inner);
            lin(xH, wG, g, R, Cm, inner);
            fr(xH);
            half* vH = tmp<half>(R * (size_t)inner);
            pairHead4HalfInPadK<<<blocks(n4), 256, 0, STREAM>>>(vH, ohH.get(), g, (unsigned)n4, S, T, Tp, (unsigned)(Np / 4), inner / 4, hs / 4);
            ohH.reset(); fr(g);
            lin(vH, wO, m, R, inner, Cm, nullptr, 1.f);
            fr(vH);
            return;
          }
        }
      }
#endif
    half* vhH = tmp<half>(R * (size_t)inner);
#if LF_OFOLD_LIN80_PWA4
    // All operands are arena or cudaMalloc temporaries, aligned to 256 bytes.
    const size_t n4 = R * (size_t)inner / 4;
    const bool vec = hs > 0 && hs * H == inner && !(hs & 3) && n4 > 0 && n4 <= 0xffffffffu;
    if (vec) {
      lin80::pairHead4K<false><<<blocks(n4), 256, 0, STREAM>>>(vhH, v, nullptr, (unsigned)n4, S, T, inner / 4, hs / 4);
      fr(v);
    } else
#endif
    {
      lin80::perm4ToHalfK<<<blocks(R * (size_t)inner), 256, 0, STREAM>>>(
          vhH, v, T, S, hs, hs, inner, (long long)T * inner, 1, R * (size_t)inner);
    }
    float* oh = tmpf(R * (size_t)inner);
    bgemm16(wH, vhH, oh, T, S * hs, T, H, (long long)P, (long long)T * S * hs, (long long)T * S * hs,
            false, false, T, S * hs, S * hs);
    fr(wH); fr(vhH);
#if LF_OFOLD_LIN80_PWA4
    if (vec) std::swap(v, oh);  // v was released after packing, keep the batched buffer for the gate
    else
#endif
      perm4(v, oh, S, T, H, hs, hs, (long long)S * hs, (long long)T * S * hs, 1);
    fr(oh);
    float* g = tmpf(R * (size_t)inner);
    lin(xH, wG, g, R, Cm, inner);
    fr(xH);
    half* vH = tmp<half>(R * (size_t)inner);
#if LF_OFOLD_LIN80_PWA4
    if (vec) lin80::pairHead4K<true><<<blocks(n4), 256, 0, STREAM>>>(vH, v, g, (unsigned)n4, S, T, inner / 4, hs / 4);
    else
#endif
      lin80::gateSigToHalf(vH, g, v, R * (size_t)inner);
    fr(g); fr(v);
    lin(vH, wO, m, R, inner, Cm, nullptr, 1.f);
    fr(vH);
#endif
    return;
  }
#endif
  float* x = tmpf(R * Cm); float* v = tmpf(R * inner); XT* zn = tmp<XT>(P * Cz); float* lg = tmpf(P * H); float* w = tmpf(P * H);
  ln(m, x, R, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
  lin(x, p("value_projection/weight"), v, R, Cm, inner);
#if LF_OFOLD_PAIRFUSE80
  if (!pairfuse80::tryLnBf16ToHalf512(z, zn, P, Cz, p("pair_norm/weight"), p("pair_norm/bias")))
#endif
    ln(z, zn, P, Cz, p("pair_norm/weight"), p("pair_norm/bias"));
  lin(zn, p("pair_projection/weight"), lg, P, Cz, H);
  fr(zn);
  perm(w, lg, H, T, T, 1, (long long)T * H, H);            // [h][i][j]
  softmaxRows(w, (size_t)H * T, T, mask2, T, -1e6f);
  float* vh = tmpf(R * inner); float* oh = tmpf(R * inner);
  perm4(vh, v, H, T, S, hs, hs, inner, (long long)T * inner, 1);              // [h][j][s][d]
  bgemm(w, vh, oh, T, S * hs, T, H, P, (long long)T * S * hs, (long long)T * S * hs, false);
  perm4(v, oh, S, T, H, hs, hs, (long long)S * hs, (long long)T * S * hs, 1);  // avg [s][i][h][d]
  float* g = tmpf(R * inner);
  lin(x, p("gate_projection/weight"), g, R, Cm, inner);
  gate(v, g, v, R * inner, 0);
  lin(v, p("output_projection/weight"), m, R, inner, Cm, nullptr, 1.f);
  fr(x); fr(v); fr(lg); fr(w); fr(vh); fr(oh); fr(g);
}
// The query covers one [T,H] row. Add it to each hidden row at the
// original float rounding point before applying SiLU.
template <class V>
__global__ void msaQuerySiluK(V* __restrict__ hid, const V* __restrict__ q, size_t stride, unsigned rows) 
#if LF_OFOLD_OWN(0)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= stride) return;
  const V b = q[i];
  for (size_t s = blockIdx.y; s < rows; s += gridDim.y) {
    const size_t j = s * stride + i;
    V v = hid[j];
    if constexpr (std::is_same_v<V, float>) {
      v = silu(__fadd_rn(v, b));
    } else {
      v.x = silu(__fadd_rn(v.x, b.x)); v.y = silu(__fadd_rn(v.y, b.y));
      v.z = silu(__fadd_rn(v.z, b.z)); v.w = silu(__fadd_rn(v.w, b.w));
    }
    hid[j] = v;
  }
}
#else
;
#endif

// The embedding has consumed query. Both trunk paths can reuse it in place.
inline float* msaGateHidden(const Ctx& c, const L& g, float* query, const float* m, int S, int Cm, int H) {
  const int T = c.T;
  const size_t R = (size_t)S * T, row = (size_t)T * H;
  maskRows(query, query, c.polyMask, T, Cm);
  ln(query, query, T, Cm, g("query_norm/weight"), g("query_norm/bias"));
  float* q = tmpf(row);
  lin(query, g("query_projection/weight"), q, T, Cm, H);
  float* mz = tmpf(R * Cm);
  maskRows(mz, m, c.polyMask, R, Cm, T);
  ln(mz, mz, R, Cm, g("msa_norm/weight"), g("msa_norm/bias"));
  float* hid = tmpf(R * H);
  lin(mz, g("msa_projection/weight"), hid, R, Cm, H, g("msa_projection/bias"));
  fr(mz);
  if (S > 0 && row) {
    const unsigned gy = (unsigned)std::min(S, 65535);
#if LF_OFOLD_FUSE_ELEM
    if ((row & 3u) == 0 && isAligned16(q) && isAligned16(hid)) {
      msaQuerySiluK<<<dim3(blocks(row / 4), gy), 256, 0, STREAM>>>(
          reinterpret_cast<float4*>(hid), reinterpret_cast<const float4*>(q), row / 4, (unsigned)S);
    } else
#endif
    {
      msaQuerySiluK<<<dim3(blocks(row), gy), 256, 0, STREAM>>>(hid, q, row, (unsigned)S);
    }
  }
  fr(q);
  return hid;
}
__global__ void outerMaskK(float* mm, const float* root, const float* tokMask, int S, int T) 
#if LF_OFOLD_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)S * T) mm[t] = tokMask[t % T] * root[t / T];
}
#else
;
#endif
// the per-pass MSA: rows (S of the pool), drawn on the host
struct MsaPass { int S; int *tok, *del; int* groups; float* valid; };
#if LF_OFOLD_MSA_ROWCHUNK
inline void msaRowGate(const Ctx& c, const L& g, float* query, const float* m, const int* tok, const int* del,
                       int S, int T, int Cm, int Hg, float* score, float* root, bool freeQuery) {
  const size_t row = (size_t)T * (size_t)Hg;
  const size_t gRowBytes = (size_t)T * (size_t)(Cm + Hg) * sizeof(float);
  const size_t gBudget = (size_t)std::max(1, LF_OFOLD_MSA_ROWCHUNK_MIB) << 20;
  const int gCs = (int)std::max<size_t>(1, std::min<size_t>((size_t)std::max(0, S), gBudget / std::max<size_t>(1, gRowBytes)));
  if (gCs < S) {
    maskRows(query, query, c.polyMask, T, Cm);
    ln(query, query, T, Cm, g("query_norm/weight"), g("query_norm/bias"));
    float* q = tmpf(row);
    lin(query, g("query_projection/weight"), q, T, Cm, Hg);
    if (freeQuery) fr(query);
    const size_t rSubMax = (size_t)gCs * (size_t)T;
    float* mz = tmpf(rSubMax * (size_t)Cm);
    float* hid = tmpf(rSubMax * (size_t)Hg);
    for (int s0 = 0; s0 < S; s0 += gCs) {
      const int ns = std::min(gCs, S - s0);
      const size_t Rn = (size_t)ns * (size_t)T;
      maskRows(mz, m + (size_t)s0 * (size_t)T * (size_t)Cm, c.polyMask, Rn, Cm, T);
      ln(mz, mz, Rn, Cm, g("msa_norm/weight"), g("msa_norm/bias"));
      lin(mz, g("msa_projection/weight"), hid, Rn, Cm, Hg, g("msa_projection/bias"));
      if (ns > 0 && row) {
        const unsigned gy = (unsigned)std::min(ns, 65535);
#if LF_OFOLD_FUSE_ELEM
        if ((row & 3u) == 0 && isAligned16(q) && isAligned16(hid)) {
          msaQuerySiluK<<<dim3(blocks(row / 4), gy), 256, 0, STREAM>>>(
              reinterpret_cast<float4*>(hid), reinterpret_cast<const float4*>(q), row / 4, (unsigned)ns);
        } else
#endif
        {
          msaQuerySiluK<<<dim3(blocks(row), gy), 256, 0, STREAM>>>(hid, q, row, (unsigned)ns);
        }
      }
      rowGateK<<<ns, 256, 0, STREAM>>>(hid, tok + (size_t)s0 * T, del + (size_t)s0 * T,
                                       c.queryTok, c.polyMask, c.tokMask, ns, T, Hg,
                                       g("score_projection/weight"), g("score_projection/bias"), score + s0);
    }
    fr(mz); fr(hid); fr(q);
  } else {
    float* hid = msaGateHidden(c, g, query, m, S, Cm, Hg);
    if (freeQuery) fr(query);
    rowGateK<<<S, 256, 0, STREAM>>>(hid, tok, del, c.queryTok, c.polyMask, c.tokMask, S, T, Hg,
                                    g("score_projection/weight"), g("score_projection/bias"), score);
    fr(hid);
  }
  rowWeightsK<<<1, 256, 0, STREAM>>>(score, root, S, c.anyPolymer ? 1 : 0);
}
#endif
template <class PT>
inline void msaTrunk(const Ctx& c, const MsaPass& mp, PT* z, const float* emb, int Ce, int Cz, const float* mask2T) {
  const L p{"msa_trunk/"};
  const int Cm = p.dim("msa_projection/weight", 0), Wd = p.dim("msa_projection/weight", 1);
  const int S = mp.S, T = c.T;
  const size_t R = (size_t)S * T, P = (size_t)T * T;
  float* query = tmpf((size_t)T * Cm);
  lin(emb, p("token_projection/weight"), query, T, Ce, Cm);
  float* m = tmpf(R * Cm);
  msaEmbedK<<<blocks(R * Cm), 256, 0, STREAM>>>(m, p("msa_projection/weight"), mp.tok, mp.del, query, S, T, Cm, Wd);
  // the row gate (scoring columns: polymer tokens, token mask)
  const L g = p.sub("row_gate");
  const int Hg = rowGateWidth(g);
#if LF_OFOLD_MSA_ROWCHUNK
  float* score = tmpf(S); float* root = tmpf(S);
  msaRowGate(c, g, query, m, mp.tok, mp.del, S, T, Cm, Hg, score, root, true);
#else
  float* hid = msaGateHidden(c, g, query, m, S, Cm, Hg);
  fr(query);
  float* score = tmpf(S); float* root = tmpf(S);
  rowGateK<<<S, 256, 0, STREAM>>>(hid, mp.tok, mp.del, c.queryTok, c.polyMask, c.tokMask, S, T, Hg, g("score_projection/weight"),
                                  g("score_projection/bias"), score);
  rowWeightsK<<<1, 256, 0, STREAM>>>(score, root, S, c.anyPolymer ? 1 : 0);
  fr(hid);
#endif
  // the outer product mean's row-weighted mask and pair counts (the same for every block of the pass)
  float* mm = tmpf(R); float* count = tmpf(P);
  outerMaskK<<<blocks(R), 256, 0, STREAM>>>(mm, root, c.tokMask, S, T);
  gemmTN(mm, mm, count, T, T, S, T, T, T);
  const int nb = dimP("msa_trunk/blocks/outer_product_mean/msa_norm/weight", 0);
  for (int b = 0; b < nb; ++b) {
    const L lp{"msa_trunk/blocks/", b};
    opm(lp.sub("outer_product_mean"), m, mm, count, z, S, T, Cm, Cz);
    pairWeightedAverage(lp.sub("msa_update/msa_pair_weighted_averaging"), m, z, c.pairMask, S, T, Cm, Cz);
    moeTransition(lp.sub("msa_update/transition"), m, R, Cm, mp.groups, mp.valid);
#if LF_OFOLD_PAIRFUSE80
    if (!pairfuse80::tryPairUpdate(lp.sub("triangle_pair_update"), z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask
#if LF_OFOLD_FLASH90
                                   , c.allTokLive
#endif
                                   ))
#endif
      pairUpdate(lp.sub("triangle_pair_update"), z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask
#if LF_OFOLD_FLASH90
                 , c.allTokLive
#endif
                 );
  }
  const L fp = p.sub("final_pair_update");
  opm(fp.sub("outer_product_mean"), m, mm, count, z, S, T, Cm, Cz);
#if LF_OFOLD_PAIRFUSE80
  if (!pairfuse80::tryPairUpdate(fp.sub("triangle_pair_update"), z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask
#if LF_OFOLD_FLASH90
                                 , c.allTokLive
#endif
                                 ))
#endif
    pairUpdate(fp.sub("triangle_pair_update"), z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask
#if LF_OFOLD_FLASH90
               , c.allTokLive
#endif
               );
  fr(m); fr(score); fr(root); fr(mm); fr(count);
}

}  // namespace ofo
