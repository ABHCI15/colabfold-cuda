// mesh_c32.cuh - Add-only optional mesh stages for omm/src/mesh.cuh (all default-OFF):
//   Stage 1: spreadRoll<P>   (disjoint z-bands, RS = Hn | 1, uint32_t cbMask[64], both-sides wrap)
//   Stage 3: meshSandwich    (3-launch 2-stage p*q DFT for max(nm) <= 32, SMEM twiddles, zero mod)
// Note: Stage 2 (interpolateSlab<P>) was killed on sm_120a (+24%..+102% regression vs __ldg).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace omm {

// -------------------- Stage 1: Disjoint Rolling-Band spreadRoll<P> --------------------
// Each band b owns global z in [z0, z0 + hb), z0 = b * Hn, hb = min(Hn, n - z0), RS = Hn | 1.
// Zero halo carry copy, zero seam double-flush (every cell gets 1 global atomicAdd),
// both-sides periodic wrap covers drifted atoms (mz < 0 and mz >= n).
#if LF_OMM_SPREAD_CG1
template <int P, bool CG1 = false>
#else
template <int P>
#endif
__global__ void __launch_bounds__(256)
spreadRoll(int ncx, int ncy, int cg, int TW, int nbz, int Hn, int RS,
           const int* colPadStart, const int* colPadEnd,
           const float4* spos, const int* slotAtom, float* grid,
           int* overflow, const float* wt, int* spill) {
    extern __shared__ int rtile[];   // TW * TW * RS
    __shared__ float sw[SPCH][3 * P];
    __shared__ int sm[SPCH][3];
    __shared__ int lo[2], hi[2], cnt;
    __shared__ uint32_t cbMask[64];

    const int n = MC.n[2], ngy = (ncy + cg - 1) / cg;
    const int gx = blockIdx.x / ngy, gy = blockIdx.x % ngy;
#if LF_OMM_SPREAD_CG1
    int cs[CG1 ? 1 : 16], ce[CG1 ? 1 : 16], nc = 0, total = 0;
    if constexpr (CG1) {
        const int c = gx * ncy + gy;
        cs[0] = colPadStart[c]; ce[0] = colPadEnd[c];
        total = ce[0] - cs[0]; nc = 1;
    } else {
        const int cx1 = min(ncx, gx * cg + cg), cy1 = min(ncy, gy * cg + cg);
        for (int cx = gx * cg; cx < cx1; cx++)
            for (int cy = gy * cg; cy < cy1; cy++) {
                const int c = cx * ncy + cy;
                cs[nc] = colPadStart[c]; ce[nc] = colPadEnd[c];
                total += ce[nc] - cs[nc]; nc++;
            }
    }
    auto slotAt = [&](int f) {
        if constexpr (CG1) {
            return cs[0] + f;
        } else {
            for (int k = 0; k < nc; k++) {
                const int m = ce[k] - cs[k];
                if (f < m) return cs[k] + f;
                f -= m;
            }
            return -1;
        }
    };
#else
    const int cx1 = min(ncx, gx * cg + cg), cy1 = min(ncy, gy * cg + cg);
    int cs[16], ce[16], nc = 0, total = 0;
    for (int cx = gx * cg; cx < cx1; cx++)
        for (int cy = gy * cg; cy < cy1; cy++) {
            const int c = cx * ncy + cy;
            cs[nc] = colPadStart[c]; ce[nc] = colPadEnd[c];
            total += ce[nc] - cs[nc]; nc++;
        }
    auto slotAt = [&](int f) {
        for (int k = 0; k < nc; k++) {
            const int m = ce[k] - cs[k];
            if (f < m) return cs[k] + f;
            f -= m;
        }
        return -1;
    };
#endif
    const int nCh = (total + SPCH - 1) / SPCH;
    const bool useMask = (nCh <= 64 && Hn >= 1 && nbz <= 32);
    if (threadIdx.x == 0) { lo[0] = lo[1] = 0x7fffffff; hi[0] = hi[1] = -0x7fffffff - 1; }
    if (threadIdx.x < 64) cbMask[threadIdx.x] = 0u;
    __syncthreads();

    int l0 = 0x7fffffff, l1 = 0x7fffffff, h0 = -0x7fffffff - 1, h1 = -0x7fffffff - 1;
    for (int f = threadIdx.x; f < total; f += blockDim.x) {
        const int s = slotAt(f); if (slotAtom[s] < 0) continue;
        const float4 p = spos[s]; if ((wt ? wt[s] : p.w) == 0.f) continue;
        const float3 t = meshT(p);
        const int mx = (int)floorf(t.x - 0.5f * P) + 1;
        const int my = (int)floorf(t.y - 0.5f * P) + 1;
        l0 = min(l0, mx); h0 = max(h0, mx);
        l1 = min(l1, my); h1 = max(h1, my);
        if (useMask) {
            const int mz = wrapIndex((int)floorf(t.z - 0.5f * P) + 1, 2);
            uint32_t m = 0u;
            int zc = mz;
#pragma unroll
            for (int c = 0; c < P; c++) {
                m |= 1u << (zc / Hn);
                if (++zc == n) zc = 0;
            }
            atomicOr(&cbMask[f / SPCH], m);
        }
    }
    for (int o = 16; o; o >>= 1) {
        l0 = min(l0, __shfl_xor_sync(0xffffffffu, l0, o));
        h0 = max(h0, __shfl_xor_sync(0xffffffffu, h0, o));
        l1 = min(l1, __shfl_xor_sync(0xffffffffu, l1, o));
        h1 = max(h1, __shfl_xor_sync(0xffffffffu, h1, o));
    }
    if ((threadIdx.x & 31) == 0) {
        atomicMin(&lo[0], l0); atomicMax(&hi[0], h0);
        atomicMin(&lo[1], l1); atomicMax(&hi[1], h1);
    }
    __syncthreads();
    if (hi[0] < lo[0]) return;
    const int bx = lo[0], by = lo[1];
    const unsigned dx = (unsigned)hi[0] - (unsigned)bx;
    const unsigned dy = (unsigned)hi[1] - (unsigned)by;
    if (TW < P || dx > (unsigned)(TW - P) || dy > (unsigned)(TW - P)) {
        if (threadIdx.x == 0) {
            const unsigned dm = dx > dy ? dx : dy;
            const int ov = dm > (unsigned)(1000000 - P) ? 1300000 : 300000 + (int)(dm + (unsigned)P);
            atomicMax(overflow, ov);
            spill[1 + atomicAdd(spill, 1)] = blockIdx.x;
        }
        return;
    }
    const int Wx = (int)dx + P, Wy = (int)dy + P;
    const int bx0 = wrapIndex(bx, 0), by0 = wrapIndex(by, 1);
    const int per = blockDim.x / (P * P), lk = threadIdx.x / (P * P);
    const int lline = threadIdx.x - lk * (P * P), la = lline / P, lb = lline - la * P;

    for (int b = 0; b < nbz; b++) {
        const int z0 = b * Hn, hb = min(Hn, n - z0);
        if (hb <= 0) break;
        const int cells = Wx * Wy * RS;
        for (int i = threadIdx.x; i < cells; i += blockDim.x) rtile[i] = 0;
        __syncthreads();
        const uint32_t bBit = useMask ? (1u << b) : 0u;
        for (int ch = 0; ch < nCh; ch++) {
            if (useMask && (cbMask[ch] & bBit) == 0u) continue;
            const int base = ch * SPCH, fEnd = min(total, base + SPCH);
            if (threadIdx.x == 0) cnt = 0;
            __syncthreads();
            for (int f = base + threadIdx.x; f < fEnd; f += blockDim.x) {
                const int s = slotAt(f); if (slotAtom[s] < 0) continue;
                const float4 p = spos[s]; const float w = wt ? wt[s] : p.w; if (w == 0.f) continue;
                const float3 t = meshT(p);
                const int mz = wrapIndex((int)floorf(t.z - 0.5f * P) + 1, 2);
                const int mzHi = mz + P - 1;
                const bool hits = (mz < z0 + hb && mzHi >= z0) || (mzHi >= n && (mzHi - n) >= z0);
                if (!hits) continue;
                int mx, my, mzDummy; float wx[P], wy[P], wz[P], d[P];
                windowAxis<P>(t.x, 0, mx, wx, d);
                windowAxis<P>(t.y, 1, my, wy, d);
                windowAxis<P>(t.z, 2, mzDummy, wz, d);
                const int k = atomicAdd(&cnt, 1);
#pragma unroll
                for (int a = 0; a < P; a++) {
                    sw[k][a] = w * wx[a] * TILE_FIX;
                    sw[k][P + a] = wy[a];
                    sw[k][2 * P + a] = wz[a];
                }
                sm[k][0] = mx - bx; sm[k][1] = my - by; sm[k][2] = mz;
            }
            __syncthreads();
            if (lk < per) {
                for (int k = lk; k < cnt; k += per) {
                    const float v = sw[k][la] * sw[k][P + lb];
                    int* row = rtile + ((sm[k][0] + la) * Wy + sm[k][1] + lb) * RS;
                    const int z = sm[k][2];
                    if (z >= z0 && z + P - 1 < z0 + hb) {
                        int* dst = row + (z - z0);
#pragma unroll
                        for (int c = 0; c < P; c++) atomicAdd(dst + c, __float2int_rn(v * sw[k][2 * P + c]));
                    } else {
                        int zc = z;
#pragma unroll
                        for (int c = 0; c < P; c++) {
                            const int zo = zc - z0;
                            if ((unsigned)zo < (unsigned)hb)
                                atomicAdd(row + zo, __float2int_rn(v * sw[k][2 * P + c]));
                            if (++zc == n) zc = 0;
                        }
                    }
                }
            }
            __syncthreads();
        }
        for (int line = threadIdx.x >> 5; line < Wx * Wy; line += blockDim.x >> 5) {
            const int lx = line / Wy, ly = line - lx * Wy;
            float* out = grid + ((size_t)wrapIndex(bx0 + lx, 0) * MC.n[1] + wrapIndex(by0 + ly, 1)) * n + z0;
            const int* in = rtile + line * RS;
            for (int lz = threadIdx.x & 31; lz < hb; lz += 32) {
                const int vi = in[lz];
                if (vi != 0) atomicAdd(out + lz, vi * (1.f / TILE_FIX));
            }
        }
        __syncthreads();
    }
}

// -------------------- Stage 3: 3-Launch Sandwich 3D Transform (SMEM twiddles, zero mod) --------------------
struct SandwichConsts {
    int n[3], p[3], q[3];
    float2 tw[3][32];   // W_n[k] = exp(-2*pi*i*k/n)
};
__constant__ SandwichConsts SWC;

inline bool factorPQ(int n, int& p, int& q) {
    if (n < 2 || n > 32) return false;
    int bestP = 0, bestQ = 0, bestD = 999;
    for (int a = 1; a * a <= n; a++) {
        if (n % a != 0) continue;
        int b = n / a;
        if (b <= 10 && b - a < bestD) { bestP = a; bestQ = b; bestD = b - a; }
    }
    if (!bestP) return false;
    p = bestP; q = bestQ;
    return true;
}

inline bool fillSandwichConsts(const int nm[3], SandwichConsts& sc) {
    for (int ax = 0; ax < 3; ax++) {
        if (!factorPQ(nm[ax], sc.p[ax], sc.q[ax])) return false;
        sc.n[ax] = nm[ax];
        for (int k = 0; k < nm[ax]; k++) {
            double ang = -2.0 * M_PI * (double)k / (double)nm[ax];
            sc.tw[ax][k] = make_float2((float)cos(ang), (float)sin(ang));
        }
        for (int k = nm[ax]; k < 32; k++) sc.tw[ax][k] = make_float2(0.f, 0.f);
    }
    return true;
}

__device__ __forceinline__ float2 twStep(const float2* sTw, int& k, int step, int n) {
    float2 w = sTw[k];
    k += step;
    if (k >= n) k -= n;
    return w;
}

// 1 CTA per x-plane: z R2C -> y C2C -> write spec[x, ky, kz]
__global__ void __launch_bounds__(256)
meshFwdYZ(const float* __restrict__ grid, cufftComplex* __restrict__ spec) {
    extern __shared__ float2 smemS[];
    __shared__ float2 sTwZ[32], sTwY[32];
    const int nx = SWC.n[0], ny = SWC.n[1], nz = SWC.n[2], nh = nz / 2 + 1;
    const int pz = SWC.p[2], qz = SWC.q[2], py = SWC.p[1], qy = SWC.q[1];
    const int x = blockIdx.x;
    if (x >= nx) return;
    if (threadIdx.x < nz) sTwZ[threadIdx.x] = SWC.tw[2][threadIdx.x];
    if (threadIdx.x >= 32 && threadIdx.x < 32 + ny) sTwY[threadIdx.x - 32] = SWC.tw[1][threadIdx.x - 32];
    float2* sT = smemS;
    float2* sP = smemS + ny * nz;
    const float* gPlane = grid + (size_t)x * ny * nz;
    __syncthreads();

    const int zS1 = ny * nz;
    for (int idx = threadIdx.x; idx < zS1; idx += blockDim.x) {
        const int y = idx / nz, rq = idx - y * nz, r = rq / qz, j1 = rq - r * qz;
        const float* row = gPlane + y * nz;
        const int st = qz * r;
        int tk = 0;
        float re = 0.f, im = 0.f;
        for (int j0 = 0; j0 < pz; j0++) {
            const float xv = row[j0 * qz + j1];
            const float2 w = twStep(sTwZ, tk, st, nz);
            re = fmaf(xv, w.x, re); im = fmaf(xv, w.y, im);
        }
        sT[idx] = make_float2(re, im);
    }
    __syncthreads();
    const int zS2 = ny * nh;
    for (int idx = threadIdx.x; idx < zS2; idx += blockDim.x) {
        const int y = idx / nh, kz = idx - y * nh;
        const int s = kz / pz, r = kz - s * pz;
        const float2* tRow = sT + y * nz + r * qz;
        int tk = 0;
        float re = 0.f, im = 0.f;
        for (int j1 = 0; j1 < qz; j1++) {
            const float2 tv = tRow[j1];
            const float2 w = twStep(sTwZ, tk, kz, nz);
            re = fmaf(tv.x, w.x, fmaf(-tv.y, w.y, re));
            im = fmaf(tv.x, w.y, fmaf(tv.y, w.x, im));
        }
        sP[idx] = make_float2(re, im);
    }
    __syncthreads();
    const int yS1 = nh * ny;
    for (int idx = threadIdx.x; idx < yS1; idx += blockDim.x) {
        const int kz = idx / ny, rq = idx - kz * ny, r = rq / qy, j1 = rq - r * qy;
        const int st = qy * r;
        int tk = 0;
        float re = 0.f, im = 0.f;
        for (int j0 = 0; j0 < py; j0++) {
            const float2 xv = sP[(j0 * qy + j1) * nh + kz];
            const float2 w = twStep(sTwY, tk, st, ny);
            re = fmaf(xv.x, w.x, fmaf(-xv.y, w.y, re));
            im = fmaf(xv.x, w.y, fmaf(xv.y, w.x, im));
        }
        sT[idx] = make_float2(re, im);
    }
    __syncthreads();
    cufftComplex* oPlane = spec + (size_t)x * ny * nh;
    for (int idx = threadIdx.x; idx < yS1; idx += blockDim.x) {
        const int ky = idx / nh, kz = idx - ky * nh;
        const int s = ky / py, r = ky - s * py;
        const float2* tRow = sT + kz * ny + r * qy;
        int tk = 0;
        float re = 0.f, im = 0.f;
        for (int j1 = 0; j1 < qy; j1++) {
            const float2 tv = tRow[j1];
            const float2 w = twStep(sTwY, tk, ky, ny);
            re = fmaf(tv.x, w.x, fmaf(-tv.y, w.y, re));
            im = fmaf(tv.x, w.y, fmaf(tv.y, w.x, im));
        }
        oPlane[idx] = make_float2(re, im);
    }
}

// Mid X launch: TP=8 pencils per CTA (256 thr), SMEM twiddles, zero modulo
template <bool ENERGY>
__global__ void __launch_bounds__(256)
meshMidX(const float* __restrict__ G, cufftComplex* __restrict__ spec, double* __restrict__ energy) {
    constexpr int TP = 8;
    __shared__ float2 sA[32][TP + 1];
    __shared__ float2 sT[32][TP + 1];
    __shared__ float2 sTwX[32];
    const int nx = SWC.n[0], ny = SWC.n[1], nz = SWC.n[2], nh = nz / 2 + 1;
    const int px = SWC.p[0], qx = SWC.q[0];
    const int nPen = ny * nh;
    const int p0 = blockIdx.x * TP;
    const int planeStride = nPen;
    const int tid = threadIdx.x;
    if (tid < nx) sTwX[tid] = SWC.tw[0][tid];
    const int pl = tid & (TP - 1), tX = tid >> 3;
    const int pen = p0 + pl;
    const bool valid = (pen < nPen);
    const int kz = valid ? (pen % nh) : 0;
    const float mult = (kz == 0 || ((nz & 1) == 0 && kz == nz / 2)) ? 1.f : 2.f;
    if (valid) {
        for (int x = tX; x < nx; x += 32)
            sA[x][pl] = spec[(size_t)x * planeStride + pen];
    }
    __syncthreads();
    if (valid) {
        for (int rq = tX; rq < nx; rq += 32) {
            const int r = rq / qx, j1 = rq - r * qx;
            const int st = qx * r;
            int tk = 0;
            float re = 0.f, im = 0.f;
            for (int j0 = 0; j0 < px; j0++) {
                const float2 xv = sA[j0 * qx + j1][pl];
                const float2 w = twStep(sTwX, tk, st, nx);
                re = fmaf(xv.x, w.x, fmaf(-xv.y, w.y, re));
                im = fmaf(xv.x, w.y, fmaf(xv.y, w.x, im));
            }
            sT[rq][pl] = make_float2(re, im);
        }
    }
    __syncthreads();
    double eAcc = 0.0;
    if (valid) {
        for (int kx = tX; kx < nx; kx += 32) {
            const int s = kx / px, r = kx - s * px;
            int tk = 0;
            float re = 0.f, im = 0.f;
            for (int j1 = 0; j1 < qx; j1++) {
                const float2 tv = sT[r * qx + j1][pl];
                const float2 w = twStep(sTwX, tk, kx, nx);
                re = fmaf(tv.x, w.x, fmaf(-tv.y, w.y, re));
                im = fmaf(tv.x, w.y, fmaf(tv.y, w.x, im));
            }
            const float g = G[(size_t)kx * planeStride + pen];
            if (ENERGY) eAcc += 0.5 * (double)mult * (double)g * ((double)re * re + (double)im * im);
            sA[kx][pl] = make_float2(re * g, im * g);
        }
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) eAcc += __shfl_xor_sync(0xffffffffu, eAcc, o);
        __shared__ double se[8];
        if ((tid & 31) == 0) se[tid >> 5] = eAcc;
        __syncthreads();
        if (tid == 0) {
            double s0 = (se[0] + se[1]) + (se[2] + se[3]);
            double s1 = (se[4] + se[5]) + (se[6] + se[7]);
            atomicAdd(energy, s0 + s1);
        }
    }
    __syncthreads();
    if (valid) {
        for (int rq = tX; rq < nx; rq += 32) {
            const int r = rq / qx, j1 = rq - r * qx;
            const int st = qx * r;
            int tk = 0;
            float re = 0.f, im = 0.f;
            for (int j0 = 0; j0 < px; j0++) {
                const float2 xv = sA[j0 * qx + j1][pl];
                const float2 w = twStep(sTwX, tk, st, nx);
                re = fmaf(xv.x, w.x, fmaf(xv.y, w.y, re));
                im = fmaf(-xv.x, w.y, fmaf(xv.y, w.x, im));
            }
            sT[rq][pl] = make_float2(re, im);
        }
    }
    __syncthreads();
    if (valid) {
        for (int x = tX; x < nx; x += 32) {
            const int s = x / px, r = x - s * px;
            int tk = 0;
            float re = 0.f, im = 0.f;
            for (int j1 = 0; j1 < qx; j1++) {
                const float2 tv = sT[r * qx + j1][pl];
                const float2 w = twStep(sTwX, tk, x, nx);
                re = fmaf(tv.x, w.x, fmaf(tv.y, w.y, re));
                im = fmaf(-tv.x, w.y, fmaf(tv.y, w.x, im));
            }
            spec[(size_t)x * planeStride + pen] = make_float2(re, im);
        }
    }
}

// 1-warp-per-pencil fast path for nx <= 32, ENERGY == false (zero SMEM transpose, zero CTA barriers)
__global__ void __launch_bounds__(128)
meshMidXWarp(const float* __restrict__ G, cufftComplex* __restrict__ spec) {
    __shared__ float2 sTwX[32];
    const int nx = SWC.n[0], ny = SWC.n[1], nz = SWC.n[2], nh = nz / 2 + 1;
    const int px = SWC.p[0], qx = SWC.q[0];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < nx) sTwX[tid] = SWC.tw[0][tid];
    __syncthreads();
    const int nPen = ny * nh;
    const int pen = blockIdx.x * 4 + warp;
    if (pen >= nPen) return;
    const int planeStride = nPen;
    const bool act = (lane < nx);
    float2 v = act ? spec[(size_t)lane * planeStride + pen] : make_float2(0.f, 0.f);
    const int r1 = act ? (lane / qx) : 0, j1 = act ? (lane - r1 * qx) : 0;
    const int st1 = qx * r1;
    float re = 0.f, im = 0.f;
    {
        int tk = 0;
        for (int j0 = 0; j0 < px; j0++) {
            const int src = j0 * qx + j1;
            const float xre = __shfl_sync(0xffffffffu, v.x, src);
            const float xim = __shfl_sync(0xffffffffu, v.y, src);
            const float2 w = act ? twStep(sTwX, tk, st1, nx) : make_float2(0.f, 0.f);
            re = fmaf(xre, w.x, fmaf(-xim, w.y, re));
            im = fmaf(xre, w.y, fmaf(xim, w.x, im));
        }
    }
    const int s2 = act ? (lane / px) : 0, r2 = act ? (lane - s2 * px) : 0;
    float fre = 0.f, fim = 0.f;
    {
        int tk = 0;
        for (int jj = 0; jj < qx; jj++) {
            const int src = r2 * qx + jj;
            const float tre = __shfl_sync(0xffffffffu, re, src);
            const float tim = __shfl_sync(0xffffffffu, im, src);
            const float2 w = act ? twStep(sTwX, tk, lane, nx) : make_float2(0.f, 0.f);
            fre = fmaf(tre, w.x, fmaf(-tim, w.y, fre));
            fim = fmaf(tre, w.y, fmaf(tim, w.x, fim));
        }
    }
    if (act) {
        const float g = G[(size_t)lane * planeStride + pen];
        fre *= g; fim *= g;
    }
    re = 0.f; im = 0.f;
    {
        int tk = 0;
        for (int j0 = 0; j0 < px; j0++) {
            const int src = j0 * qx + j1;
            const float xre = __shfl_sync(0xffffffffu, fre, src);
            const float xim = __shfl_sync(0xffffffffu, fim, src);
            const float2 w = act ? twStep(sTwX, tk, st1, nx) : make_float2(0.f, 0.f);
            re = fmaf(xre, w.x, fmaf(xim, w.y, re));
            im = fmaf(-xre, w.y, fmaf(xim, w.x, im));
        }
    }
    float ore = 0.f, oim = 0.f;
    {
        int tk = 0;
        for (int jj = 0; jj < qx; jj++) {
            const int src = r2 * qx + jj;
            const float tre = __shfl_sync(0xffffffffu, re, src);
            const float tim = __shfl_sync(0xffffffffu, im, src);
            const float2 w = act ? twStep(sTwX, tk, lane, nx) : make_float2(0.f, 0.f);
            ore = fmaf(tre, w.x, fmaf(tim, w.y, ore));
            oim = fmaf(-tre, w.y, fmaf(tim, w.x, oim));
        }
    }
    if (act) spec[(size_t)lane * planeStride + pen] = make_float2(ore, oim);
}

// 1 CTA per x-plane: inv y C2C -> inv z C2R -> write grid[x, y, z]
__global__ void __launch_bounds__(256)
meshInvYZ(const cufftComplex* __restrict__ spec, float* __restrict__ grid) {
    extern __shared__ float2 smemS[];
    __shared__ float2 sTwZ[32], sTwY[32];
    const int nx = SWC.n[0], ny = SWC.n[1], nz = SWC.n[2], nh = nz / 2 + 1;
    const int pz = SWC.p[2], qz = SWC.q[2], py = SWC.p[1], qy = SWC.q[1];
    const int x = blockIdx.x;
    if (x >= nx) return;
    if (threadIdx.x < nz) sTwZ[threadIdx.x] = SWC.tw[2][threadIdx.x];
    if (threadIdx.x >= 32 && threadIdx.x < 32 + ny) sTwY[threadIdx.x - 32] = SWC.tw[1][threadIdx.x - 32];
    float2* sT = smemS;
    float2* sP = smemS + ny * nz;
    const cufftComplex* iPlane = spec + (size_t)x * ny * nh;
    __syncthreads();
    const int yS1 = nh * ny;
    for (int idx = threadIdx.x; idx < yS1; idx += blockDim.x) {
        const int kz = idx / ny, rq = idx - kz * ny, r = rq / qy, j1 = rq - r * qy;
        const int st = qy * r;
        int tk = 0;
        float re = 0.f, im = 0.f;
        for (int j0 = 0; j0 < py; j0++) {
            const float2 xv = iPlane[(j0 * qy + j1) * nh + kz];
            const float2 w = twStep(sTwY, tk, st, ny);
            re = fmaf(xv.x, w.x, fmaf(xv.y, w.y, re));
            im = fmaf(-xv.x, w.y, fmaf(xv.y, w.x, im));
        }
        sT[idx] = make_float2(re, im);
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < yS1; idx += blockDim.x) {
        const int y = idx / nh, kz = idx - y * nh;
        const int s = y / py, r = y - s * py;
        const float2* tRow = sT + kz * ny + r * qy;
        int tk = 0;
        float re = 0.f, im = 0.f;
        for (int j1 = 0; j1 < qy; j1++) {
            const float2 tv = tRow[j1];
            const float2 w = twStep(sTwY, tk, y, ny);
            re = fmaf(tv.x, w.x, fmaf(tv.y, w.y, re));
            im = fmaf(-tv.x, w.y, fmaf(tv.y, w.x, im));
        }
        sP[idx] = make_float2(re, im);
    }
    __syncthreads();
    const int zS1 = ny * nz;
    for (int idx = threadIdx.x; idx < zS1; idx += blockDim.x) {
        const int y = idx / nz, rq = idx - y * nz, r = rq / qz, j1 = rq - r * qz;
        const float2* pRow = sP + y * nh;
        const int st = qz * r;
        int tk = 0;
        float re = 0.f, im = 0.f;
        for (int j0 = 0; j0 < pz; j0++) {
            const int k = j0 * qz + j1;
            const float2 bv = (k < nh) ? pRow[k] : make_float2(pRow[nz - k].x, -pRow[nz - k].y);
            const float2 w = twStep(sTwZ, tk, st, nz);
            re = fmaf(bv.x, w.x, fmaf(bv.y, w.y, re));
            im = fmaf(-bv.x, w.y, fmaf(bv.y, w.x, im));
        }
        sT[idx] = make_float2(re, im);
    }
    __syncthreads();
    float* gPlane = grid + (size_t)x * ny * nz;
    for (int idx = threadIdx.x; idx < zS1; idx += blockDim.x) {
        const int y = idx / nz, z = idx - y * nz;
        const int s = z / pz, r = z - s * pz;
        const float2* tRow = sT + y * nz + r * qz;
        int tk = 0;
        float re = 0.f;
        for (int j1 = 0; j1 < qz; j1++) {
            const float2 tv = tRow[j1];
            const float2 w = twStep(sTwZ, tk, z, nz);
            re = fmaf(tv.x, w.x, fmaf(tv.y, w.y, re));
        }
        gPlane[idx] = re;
    }
}

}  // namespace omm
