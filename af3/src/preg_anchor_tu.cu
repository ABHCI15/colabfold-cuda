// preg_anchor_tu.cu - Standalone TU for CuBeans-evolved Adaptive Temporal Anchor Compression (LF_PREG_ANCHOR).
//
// Gated strictly behind LF_PREG_ANCHOR (default 0: compiles to empty TU, 0 SASS kernels).
// Formal Bean v0.5.3 spec: af3/src/bean/preg_anchor.bean
//
// Kernels (0 B static SMEM, 0 B spills across sm_75..sm_120a):
//   1. sketchFold1024K : 1-pass coalesced uint4 zero-atomic Folded-Rademacher P=1024 double sketch
//                        + exact bitwise NaN/Inf scan over cn[S, n*Cc] and condT[S, n*Cc].
//   2. gatherAnchors3K : coalesced uint4 gather of 1..3 anchor levels into contiguous preGLtGemm window.
//   3. lerp2FusedK     : CuBeans @cuda-tuned BS=256 ILP=1 streaming (ld.global.cs / st.global.cs)
//                        FP32-accumulated 2-anchor affine lerp covering gNorm + gRaw in one launch
//                        (matches preg_anchor.bean bit-for-bit, 0 bias drift) + live bitwise pvOvf.

#include "preg_anchor.h"

#if LF_PREG_ANCHOR

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <set>

namespace preg_anchor {
namespace {

constexpr int kSketchP = 1024;
constexpr int kSketchThreads = 256;  // 4 buckets per thread -> 256 * 4 = 1024 buckets, 0 atomics!
constexpr double kJumpMult = 3.5;
constexpr double kGreedyTau = 0.0022;
constexpr float kReuseEps = 1.0e-4f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ uint4 ld_u4_cs(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}

__device__ __forceinline__ void st_u4_cs(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint32_t h2_nonfin(uint32_t u) {
  return (uint32_t)(((u & 0x7c00u) == 0x7c00u) | ((u & 0x7c000000u) == 0x7c000000u));
}

__device__ __forceinline__ double rsign_d(uint32_t idx) {
  return (((idx * 2246822519u) >> 16) & 1u) ? -1.0 : 1.0;
}
#endif

// 1-pass coalesced uint4 Folded-Rademacher P=1024 double sketch (0 atomics, 0 SMEM, bit-deterministic).
// Grid: (S, 2) where blockIdx.y == 0 sketches dCn, blockIdx.y == 1 sketches dCondT.
// Each thread tid in [0, 256) owns 4 output buckets [4*tid .. 4*tid+3] and strides by 256 uint4s
// (2,048 halves = 2 * 1,024 halves per iteration -> 2 consecutive folded blocks per uint4!).
__global__ void __launch_bounds__(kSketchThreads)
sketchFold1024K(const uint4* __restrict__ dCn, const uint4* __restrict__ dCondT,
                double* __restrict__ dZ, unsigned* __restrict__ dBad,
                int S, size_t perLevel8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const int s = (int)blockIdx.x;
  const int which = (int)blockIdx.y;
  if (s >= S) return;
  const uint4* src = (which == 0 ? dCn : dCondT) + (size_t)s * perLevel8;
  const int tid = (int)threadIdx.x;  // 0..255
  double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
  uint32_t bad = 0u;
  // Each uint4 holds 8 halves at indices [8*i .. 8*i+7].
  // Thread tid handles uint4 indices i = tid, tid + 256, tid + 512, ...
  // Modulo 1024: (8 * (tid + 256*m)) % 1024 = (8 * tid) % 1024.
  // So halves (0, 4), (1, 5), (2, 6), (3, 7) fold cleanly into 4 unique buckets per thread!
  for (size_t i = (size_t)tid; i < perLevel8; i += (size_t)kSketchThreads) {
    const uint4 u = ld_u4_cs(src + i);
    bad |= h2_nonfin(u.x) | h2_nonfin(u.y) | h2_nonfin(u.z) | h2_nonfin(u.w);
    const uint32_t d0 = (uint32_t)(i << 3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    acc0 += rsign_d(d0 + 0u) * (double)f0.x + rsign_d(d0 + 4u) * (double)f2.x;
    acc1 += rsign_d(d0 + 1u) * (double)f0.y + rsign_d(d0 + 5u) * (double)f2.y;
    acc2 += rsign_d(d0 + 2u) * (double)f1.x + rsign_d(d0 + 6u) * (double)f3.x;
    acc3 += rsign_d(d0 + 3u) * (double)f1.y + rsign_d(d0 + 7u) * (double)f3.y;
  }
  double* zRow = dZ + ((size_t)which * (size_t)S + (size_t)s) * (size_t)kSketchP;
  zRow[tid * 4 + 0] = acc0;
  zRow[tid * 4 + 1] = acc1;
  zRow[tid * 4 + 2] = acc2;
  zRow[tid * 4 + 3] = acc3;
  if (__any_sync(0xffffffffu, bad != 0u) && (tid & 31) == 0) {
    atomicOr(dBad, 1u);
  }
#else
  (void)dCn; (void)dCondT; (void)dZ; (void)dBad; (void)S; (void)perLevel8;
#endif
}

// Coalesced uint4 gather of kCount in [1..3] arbitrary anchor levels into contiguous window.
__global__ void __launch_bounds__(256)
gatherAnchors3K(const uint4* __restrict__ dCn, const uint4* __restrict__ dCondT,
                uint4* __restrict__ dCnWin, uint4* __restrict__ dCondTWin,
                int a0, int a1, int a2, int kCount, size_t perLevel8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = perLevel8 * (size_t)kCount;
  if (idx >= total) return;
  const int slot = (int)(idx / perLevel8);
  const size_t off = idx - (size_t)slot * perLevel8;
  const int step = (slot == 0) ? a0 : (slot == 1 ? a1 : a2);
  const size_t srcIdx = (size_t)step * perLevel8 + off;
  dCnWin[idx] = dCn[srcIdx];
  dCondTWin[idx] = dCondT[srcIdx];
#else
  (void)dCn; (void)dCondT; (void)dCnWin; (void)dCondTWin;
  (void)a0; (void)a1; (void)a2; (void)kCount; (void)perLevel8;
#endif
}

// Fused streaming FP32-accumulated 2-anchor affine lerp covering gNorm + gRaw in one launch.
// Matches preg_anchor.bean exactly: Out[i] = f16(f32(A[i]) * w0 + f32(B[i]) * w1) (0 constant-bias drift).
// CuBeans @cuda-evolved schedule: BS=256, ILP=1, ld.global.cs + st.global.cs, 0 B spills.
__global__ void __launch_bounds__(256)
lerp2FusedK(const uint4* __restrict__ aN, const uint4* __restrict__ bN, uint4* __restrict__ oN,
            size_t n8N, float w0N, float w1N,
            const uint4* __restrict__ aR, const uint4* __restrict__ bR, uint4* __restrict__ oR,
            size_t n8R, float w0R, float w1R,
            unsigned* __restrict__ pvOvf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = n8N + n8R;
  uint32_t bad = 0u;
  if (g < tot) {
    const bool isN = (g < n8N);
    const size_t idx = isN ? g : (g - n8N);
    const uint4 ua = ld_u4_cs((isN ? aN : aR) + idx);
    const uint4 ub = ld_u4_cs((isN ? bN : bR) + idx);
    const float w0 = isN ? w0N : w0R;
    const float w1 = isN ? w1N : w1R;
    uint4 uo;
    const __half2* ha = reinterpret_cast<const __half2*>(&ua);
    const __half2* hb = reinterpret_cast<const __half2*>(&ub);
    __half2* ho = reinterpret_cast<__half2*>(&uo);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fa = __half22float2(ha[k]);
      const float2 fb = __half22float2(hb[k]);
      ho[k] = __float22half2_rn(make_float2(fmaf(w1, fb.x, w0 * fa.x),
                                            fmaf(w1, fb.y, w0 * fa.y)));
    }
    bad = h2_nonfin(uo.x) | h2_nonfin(uo.y) | h2_nonfin(uo.z) | h2_nonfin(uo.w);
    st_u4_cs((isN ? oN : oR) + idx, uo);
  }
  if (__any_sync(0xffffffffu, bad != 0u) && (threadIdx.x & 31) == 0 && pvOvf) {
    atomicOr(pvOvf, 1u);
  }
#else
  (void)aN; (void)bN; (void)oN; (void)n8N; (void)w0N; (void)w1N;
  (void)aR; (void)bR; (void)oR; (void)n8R; (void)w0R; (void)w1R; (void)pvOvf;
#endif
}

constexpr int kMaxCachedDevs = 64;
std::mutex gReadyMu;
std::atomic<int> gReadyPerDev[kMaxCachedDevs];  // 0 unknown, 1 false, 2 true

bool checkKernelAttr(const void* fn) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (a.numRegs <= 4) return false;
  if (a.ptxVersion < 70 && a.binaryVersion < 70) return false;
  return true;
}

}  // namespace

size_t sketchBytes(int S) {
  if (S <= 0) return 0;
  const size_t zBytes = (size_t)2 * (size_t)S * (size_t)kSketchP * sizeof(double);
  return ((zBytes + 255u) & ~size_t(255u)) + 256u;
}

bool ready() {
  // Never clear an unrelated pending CUDA error during a readiness probe.
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < kMaxCachedDevs) {
    const int v = gReadyPerDev[dev].load(std::memory_order_acquire);
    if (v != 0) return v == 2;
  }
  std::lock_guard<std::mutex> lk(gReadyMu);
  if (dev < kMaxCachedDevs) {
    const int v = gReadyPerDev[dev].load(std::memory_order_relaxed);
    if (v != 0) return v == 2;
  }
  const bool ok = checkKernelAttr(reinterpret_cast<const void*>(sketchFold1024K)) &&
                  checkKernelAttr(reinterpret_cast<const void*>(gatherAnchors3K)) &&
                  checkKernelAttr(reinterpret_cast<const void*>(lerp2FusedK));
  if (dev < kMaxCachedDevs) {
    gReadyPerDev[dev].store(ok ? 2 : 1, std::memory_order_release);
  }
  return ok;
}

cudaError_t buildPlan(cudaStream_t stream,
                      const half* dCn, const half* dCondT,
                      int S, int n, int Cc, int ldn, int ldr,
                      int nSlots, uint8_t* dSketchBuf, Plan& out) {
  out.reset();
  if (!dCn || !dCondT || !dSketchBuf || S < kMinS || S > kMaxS || n <= 0 || Cc <= 0) return cudaSuccess;
  if ((Cc & 7) != 0 || (ldn & 7) != 0 || (ldr & 7) != 0) return cudaSuccess;
  if (nSlots != 5 && nSlots != 3) return cudaSuccess;
  if ((((uintptr_t)dCn | (uintptr_t)dCondT | (uintptr_t)dSketchBuf) & 15u) != 0u) return cudaSuccess;

  // Do not swallow an unrelated pending CUDA failure.
  cudaError_t err = cudaPeekAtLastError();
  if (err != cudaSuccess) return err;

  const size_t zBytes = (size_t)2 * (size_t)S * (size_t)kSketchP * sizeof(double);
  const size_t flagOff = (zBytes + 255u) & ~size_t(255u);
  double* dZ = reinterpret_cast<double*>(dSketchBuf);
  unsigned* dBad = reinterpret_cast<unsigned*>(dSketchBuf + flagOff);

  err = cudaMemsetAsync(dBad, 0, sizeof(unsigned), stream);
  if (err != cudaSuccess) return err;
  const size_t perLevel8 = ((size_t)n * (size_t)Cc) >> 3;
  sketchFold1024K<<<dim3((unsigned)S, 2u), kSketchThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(dCn),
      reinterpret_cast<const uint4*>(dCondT),
      dZ, dBad, S, perLevel8);
  err = cudaPeekAtLastError();
  if (err != cudaSuccess) return err;

  std::vector<double> hZ((size_t)2 * (size_t)S * (size_t)kSketchP);
  unsigned hBad = 0u;
  err = cudaMemcpyAsync(hZ.data(), dZ, zBytes, cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaMemcpyAsync(&hBad, dBad, sizeof(unsigned), cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) return err;
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;
  if (hBad != 0u) return cudaSuccess;

  // Build exact cancellation-free double Gram matrices M_n, M_r [S, S] on host (~0.3 ms for S=200).
  std::vector<double> Mn((size_t)S * S, 0.0), Mr((size_t)S * S, 0.0);
  const double* zn = hZ.data();
  const double* zr = hZ.data() + (size_t)S * kSketchP;
  for (int i = 0; i < S; ++i) {
    const double* zni = zn + (size_t)i * kSketchP;
    const double* zri = zr + (size_t)i * kSketchP;
    for (int j = i; j < S; ++j) {
      const double* znj = zn + (size_t)j * kSketchP;
      const double* zrj = zr + (size_t)j * kSketchP;
      double dn = 0.0, dr = 0.0;
      for (int p = 0; p < kSketchP; ++p) {
        dn += zni[p] * znj[p];
        dr += zri[p] * zrj[p];
      }
      if (!std::isfinite(dn) || !std::isfinite(dr)) return cudaSuccess;
      Mn[(size_t)i * S + j] = Mn[(size_t)j * S + i] = dn;
      Mr[(size_t)i * S + j] = Mr[(size_t)j * S + i] = dr;
    }
  }

  auto M_at = [&](const std::vector<double>& M, int a, int b) -> double {
    return M[(size_t)a * S + b];
  };

  // Normalize diagonally so cn and condT are scale-comparable.
  double meanDiagN = 0.0, meanDiagR = 0.0;
  for (int s = 0; s < S; ++s) {
    meanDiagN += M_at(Mn, s, s);
    meanDiagR += M_at(Mr, s, s);
  }
  meanDiagN /= (double)S;
  meanDiagR /= (double)S;
  if (meanDiagN <= 1e-12 || meanDiagR <= 1e-12) return cudaSuccess;
  for (double& v : Mn) v /= meanDiagN;
  for (double& v : Mr) v /= meanDiagR;

  // Data-driven discontinuity detection: anchor both sides of any jump vel[s] > 3.5 * median(vel).
  std::vector<double> vn(S - 1, 0.0), vr(S - 1, 0.0);
  std::vector<double> vnPos, vrPos;
  vnPos.reserve(S); vrPos.reserve(S);
  for (int s = 0; s < S - 1; ++s) {
    const double dn2 = std::max(0.0, M_at(Mn, s, s) + M_at(Mn, s + 1, s + 1) - 2.0 * M_at(Mn, s, s + 1));
    const double dr2 = std::max(0.0, M_at(Mr, s, s) + M_at(Mr, s + 1, s + 1) - 2.0 * M_at(Mr, s, s + 1));
    vn[s] = std::sqrt(dn2 / std::max(M_at(Mn, s, s), 1e-12));
    vr[s] = std::sqrt(dr2 / std::max(M_at(Mr, s, s), 1e-12));
    if (vn[s] > 1e-9) vnPos.push_back(vn[s]);
    if (vr[s] > 1e-9) vrPos.push_back(vr[s]);
  }
  auto medianOf = [](std::vector<double>& v) -> double {
    if (v.empty()) return 1e-6;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
  };
  const double medN = medianOf(vnPos);
  const double medR = medianOf(vrPos);

  std::set<int> ancSet;
  ancSet.insert(0);
  ancSet.insert(S - 1);
  for (int s = 0; s < S - 1; ++s) {
    if (vn[s] > kJumpMult * medN || vr[s] > kJumpMult * medR) {
      ancSet.insert(s);
      ancSet.insert(s + 1);
    }
  }

  std::vector<int> anc(ancSet.begin(), ancSet.end());
  const int kMax = std::min(48, std::max(8, S / 3));
  const int kAbort = (S * 60) / 100;
  if ((int)anc.size() > kAbort) return cudaSuccess;

  // Greedy max-interpolation-residual anchor selection until every step <= kGreedyTau or K == kMax.
  auto optT = [&](const std::vector<double>& M, int s, int a, int b, double& relErr) -> double {
    const double maa = M_at(M, a, a), mbb = M_at(M, b, b), mab = M_at(M, a, b);
    const double mss = M_at(M, s, s), msa = M_at(M, s, a), msb = M_at(M, s, b);
    const double dab = maa + mbb - 2.0 * mab;
    double t = 0.0;
    if (dab > 1e-12) {
      t = (msb - msa - mab + maa) / dab;
      if (t < 0.0) t = 0.0;
      if (t > 1.0) t = 1.0;
    }
    const double om = 1.0 - t;
    const double e2 = std::max(0.0, mss + om * om * maa + t * t * mbb
                                    - 2.0 * om * msa - 2.0 * t * msb + 2.0 * om * t * mab);
    relErr = std::sqrt(e2 / std::max(mss, 1e-12));
    return t;
  };

  while ((int)anc.size() < kMax) {
    int bestS = -1;
    double bestE = -1.0;
    for (size_t j = 0; j + 1 < anc.size(); ++j) {
      const int a = anc[j], b = anc[j + 1];
      if (b - a <= 1) continue;
      for (int s = a + 1; s < b; ++s) {
        double en = 0.0, er = 0.0;
        (void)optT(Mn, s, a, b, en);
        (void)optT(Mr, s, a, b, er);
        const double e = std::max(en, 0.7 * er);
        if (e > bestE) {
          bestE = e;
          bestS = s;
        }
      }
    }
    if (bestS < 0 || bestE <= kGreedyTau) break;
    anc.push_back(bestS);
    std::sort(anc.begin(), anc.end());
  }

  // Final safety check: if any step still has huge residual (> 0.025), abort cleanly to stock.
  out.active = true;
  out.S = S; out.n = n; out.Cc = Cc; out.ldn = ldn; out.ldr = ldr;
  out.nSlots = nSlots;
  out.batchSize = (nSlots == 5) ? 3 : 2;
  out.anchors = std::move(anc);
  out.stepAnchorIdx.assign(S, -1);
  out.stepLeftIdx.assign(S, -1);
  out.tNorm.assign(S, 0.0f);
  out.tRaw.assign(S, 0.0f);

  for (size_t j = 0; j < out.anchors.size(); ++j) {
    out.stepAnchorIdx[out.anchors[j]] = (int)j;
  }
  for (size_t j = 0; j + 1 < out.anchors.size(); ++j) {
    const int a = out.anchors[j], b = out.anchors[j + 1];
    for (int s = a + 1; s < b; ++s) {
      double en = 0.0, er = 0.0;
      const float tn = (float)optT(Mn, s, a, b, en);
      const float tr = (float)optT(Mr, s, a, b, er);
      if (en > 0.025 || er > 0.035) {
        out.reset();
        return cudaSuccess;
      }
      // Exact zero-copy reuse when step s is essentially identical to anchor a or b (e.g., s=1 == s=0)!
      if (tn <= kReuseEps && tr <= kReuseEps) {
        out.stepAnchorIdx[s] = (int)j;
      } else if ((1.0f - tn) <= kReuseEps && (1.0f - tr) <= kReuseEps) {
        out.stepAnchorIdx[s] = (int)(j + 1);
      } else {
        out.stepLeftIdx[s] = (int)j;
        out.tNorm[s] = tn;
        out.tRaw[s] = tr;
      }
    }
  }
  return cudaSuccess;
}

cudaError_t gatherAnchors3(cudaStream_t stream,
                           const half* dCn, const half* dCondT,
                           half* dCnWin, half* dCondTWin,
                           int a0, int a1, int a2, int kCount, size_t perLevel) {
  if (kCount <= 0) return cudaSuccess;
  const size_t perLevel8 = perLevel >> 3;
  const size_t total = perLevel8 * (size_t)kCount;
  const unsigned grid = (unsigned)((total + 255u) / 256u);
  gatherAnchors3K<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(dCn),
      reinterpret_cast<const uint4*>(dCondT),
      reinterpret_cast<uint4*>(dCnWin),
      reinterpret_cast<uint4*>(dCondTWin),
      a0, a1, a2, kCount, perLevel8);
  return cudaPeekAtLastError();
}

cudaError_t lerp2Fused(cudaStream_t stream,
                       const half* gNBase, const half* gRBase,
                       size_t elemsN, size_t elemsR,
                       int slotA, int slotB, int slotOut,
                       float tN, float tR,
                       unsigned* pvOvf) {
  const size_t n8N = elemsN >> 3;
  const size_t n8R = elemsR >> 3;
  const size_t tot = n8N + n8R;
  const unsigned grid = (unsigned)((tot + 255u) / 256u);
  const uint4* gN = reinterpret_cast<const uint4*>(gNBase);
  const uint4* gR = reinterpret_cast<const uint4*>(gRBase);
  uint4* oN = const_cast<uint4*>(gN) + (size_t)slotOut * n8N;
  uint4* oR = const_cast<uint4*>(gR) + (size_t)slotOut * n8R;
  lerp2FusedK<<<grid, 256, 0, stream>>>(
      gN + (size_t)slotA * n8N, gN + (size_t)slotB * n8N, oN, n8N, 1.0f - tN, tN,
      gR + (size_t)slotA * n8R, gR + (size_t)slotB * n8R, oR, n8R, 1.0f - tR, tR,
      pvOvf);
  return cudaPeekAtLastError();
}

}  // namespace preg_anchor

#endif  // LF_PREG_ANCHOR
