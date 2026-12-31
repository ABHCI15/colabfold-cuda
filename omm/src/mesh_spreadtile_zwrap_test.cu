// CUDA regression test for omm::wrapIndex, omm::spreadTile, omm::spreadRoll, omm::spreadSpill,
// omm::spreadDirect, and omm::interpolateForces periodic wrapping (omm/src/mesh.cuh, omm/src/mesh_c32.cuh).
// nvcc -std=c++17 -O2 -DNDEBUG -arch=sm_86 omm/src/mesh_spreadtile_zwrap_test.cu -lcufft -o /tmp/mesh_spreadtile_zwrap_test
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "nonbonded.cuh"

#define REQUIRE(cond, msg)                                                      \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "%s:%d REQUIRE failed: %s (%s)\n", __FILE__,         \
                   __LINE__, #cond, (msg));                                     \
      std::abort();                                                             \
    }                                                                           \
  } while (0)

__global__ void testWrapIndexKernel(const int* in, int nvals, int k, int* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nvals) out[i] = omm::wrapIndex(in[i], k);
}

// Exact-modulo reference kernels for multi-box drift verification.
template <int P>
__global__ void spreadRefMod(int nslots, const float4* spos, const int* slotAtom, float* grid, const float* wt) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= nslots || slotAtom[s] < 0) return;
  const float4 p = spos[s];
  const float w = wt ? wt[s] : p.w;
  if (w == 0.f) return;
  const float3 t = omm::meshT(p);
  int mx, my, mz;
  float wx[P], wy[P], wz[P], d[P];
  omm::windowAxis<P>(t.x, 0, mx, wx, d);
  omm::windowAxis<P>(t.y, 1, my, wy, d);
  omm::windowAxis<P>(t.z, 2, mz, wz, d);
  auto wrap = [](int m, int n) { m %= n; return m < 0 ? m + n : m; };
  for (int a = 0; a < P; a++) {
    const int ix = wrap(mx + a, omm::MC.n[0]);
    for (int b = 0; b < P; b++) {
      float* row = grid + ((size_t)ix * omm::MC.n[1] + wrap(my + b, omm::MC.n[1])) * omm::MC.n[2];
      const float v = w * wx[a] * wy[b];
      for (int c = 0; c < P; c++) atomicAdd(row + wrap(mz + c, omm::MC.n[2]), v * wz[c]);
    }
  }
}

template <int P>
__global__ void interpolateForcesRefMod(int nslots, const float4* spos, const int* slotAtom, const float* cgrid,
                                        float4* force, const float* wt) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= nslots || slotAtom[s] < 0) return;
  float4 p = spos[s];
  if (wt) p.w = wt[s];
  if (p.w == 0.f) return;
  const float3 t = omm::meshT(p);
  int mx, my, mz;
  float wx[P], wy[P], wz[P], dx[P], dy[P], dz[P];
  omm::windowAxis<P>(t.x, 0, mx, wx, dx);
  omm::windowAxis<P>(t.y, 1, my, wy, dy);
  omm::windowAxis<P>(t.z, 2, mz, wz, dz);
  auto wrap = [](int m, int n) { m %= n; return m < 0 ? m + n : m; };
  const int ny = omm::MC.n[1], nz = omm::MC.n[2];
  float fx = 0.f, fy = 0.f, fz = 0.f;
  for (int a = 0; a < P; a++) {
    const int ix = wrap(mx + a, omm::MC.n[0]);
    for (int b = 0; b < P; b++) {
      const int iy = wrap(my + b, ny);
      const float* row = cgrid + ((size_t)ix * ny + iy) * nz;
      float sx = 0.f, sz = 0.f;
      for (int c = 0; c < P; c++) {
        const float v = row[wrap(mz + c, nz)];
        sx += wz[c] * v;
        sz += dz[c] * v;
      }
      fx += dx[a] * wy[b] * sx;
      fy += wx[a] * dy[b] * sx;
      fz += wx[a] * wy[b] * sz;
    }
  }
  const float q = p.w;
  const float gx = fx * omm::MC.tm[0];
  const float gy = fx * omm::MC.tm[1] + fy * omm::MC.tm[2];
  const float gz = fx * omm::MC.tm[3] + fy * omm::MC.tm[4] + fz * omm::MC.tm[5];
  force[s].x += -q * gx;
  force[s].y += -q * gy;
  force[s].z += -q * gz;
}

static void checkGridParity(const std::vector<float>& got, const std::vector<float>& ref,
                            double tolMax, double tolSum, const char* label, const char* phase,
                            int P, const int nm[3], double* outMaxDiff) {
  REQUIRE(got.size() == ref.size(), "grid size mismatch");
  double sumGot = 0.0, sumRef = 0.0, maxDiff = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    REQUIRE(std::isfinite(got[i]) && std::isfinite(ref[i]), "non-finite grid value");
    sumGot += got[i];
    sumRef += ref[i];
    const double d = std::fabs((double)got[i] - (double)ref[i]);
    if (d > maxDiff) maxDiff = d;
  }
  REQUIRE(std::isfinite(sumGot) && std::isfinite(sumRef) && std::isfinite(maxDiff), "non-finite reduction");
  if (maxDiff > tolMax || std::fabs(sumGot - sumRef) > tolSum) {
    std::fprintf(stderr, "FAIL %s [%s] (P=%d nm=%dx%dx%d): max_diff=%.6g sum_got=%.6g sum_ref=%.6g\n",
                 label, phase, P, nm[0], nm[1], nm[2], maxDiff, sumGot, sumRef);
    std::abort();
  }
  if (outMaxDiff) *outMaxDiff = maxDiff;
}

static void launchSpreadRef(int P, int maxSlots, const float4* spos, const int* slotAtom,
                            float* grid, const float* wt, cudaStream_t st) {
  if (P == 5) {
    spreadRefMod<5><<<(maxSlots + 127) / 128, 128, 0, st>>>(maxSlots, spos, slotAtom, grid, wt);
  } else {
    spreadRefMod<6><<<(maxSlots + 127) / 128, 128, 0, st>>>(maxSlots, spos, slotAtom, grid, wt);
  }
}

static void launchSpreadDirect(int P, int maxSlots, const float4* spos, const int* slotAtom,
                               float* grid, const float* wt, cudaStream_t st) {
  if (P == 5) {
    omm::spreadDirect<5><<<(maxSlots + 127) / 128, 128, 0, st>>>(maxSlots, spos, slotAtom, grid, wt);
  } else {
    omm::spreadDirect<6><<<(maxSlots + 127) / 128, 128, 0, st>>>(maxSlots, spos, slotAtom, grid, wt);
  }
}

static void runCase(int P, int nf, const char* label, bool triclinic = false, bool useWt = false,
                    double LxIn = 0.0, double LyIn = 0.0, double LzIn = 0.0, int meshBands = 0) {
  const double hDefault = 0.125;
  const double Lx = LxIn > 0.0 ? LxIn : nf * hDefault;
  const double Ly = LyIn > 0.0 ? LyIn : nf * hDefault;
  const double Lz = LzIn > 0.0 ? LzIn : nf * hDefault;
  omm::HostSystem hs;
  hs.n = 5;  // Atoms 0-3 charged/weighted; atom 4 is zero-weight to verify zero-weight skip on huge drift.
  hs.full = true;
  hs.box[0] = Lx;
  hs.box[1] = Ly;
  hs.box[2] = Lz;
  if (triclinic) {
    // Dyadic fractions of L keep lattice-vector shifts exact in fp32 so multi-box parity stays tight.
    hs.boxOff[0] = 0.25 * Lx;   // b_x
    hs.boxOff[1] = 0.125 * Lx;  // c_x
    hs.boxOff[2] = 0.25 * Ly;   // c_y
  }
  hs.cutoff = 0.9;
  hs.tol = 1e-5;
  hs.q = {1.0, -0.75, 0.5, -0.75, 0.0};
  hs.sig = {0.3, 0.3, 0.3, 0.3, 0.3};
  hs.eps = {0.0, 0.0, 0.0, 0.0, 0.0};
  hs.mass = {12.0, 12.0, 12.0, 12.0, 12.0};

  // Convert fractional coordinates (fx, fy, fz) in (0, 1) to Cartesian coordinates r = fx*a + fy*b + fz*c
  // so every atom stays inside the primary unit cell even for triclinic boxes and atoms 0 & 1 share a column.
  auto fromFrac = [&](double fx, double fy, double fz, double& x, double& y, double& z) {
    x = fx * Lx + fy * hs.boxOff[0] + fz * hs.boxOff[1];
    y = fy * Ly + fz * hs.boxOff[2];
    z = fz * Lz;
  };
  double x0, y0, z0, x1, y1, z1, x2, y2, z2, x3, y3, z3, x4, y4, z4;
  fromFrac(0.125,    0.125,    0.96875, x0, y0, z0);
  fromFrac(0.1328125, 0.1328125, 0.96875, x1, y1, z1);
  fromFrac(0.50,     0.50,     0.03125, x2, y2, z2);
  fromFrac(0.75,     0.75,     0.9375,  x3, y3, z3);
  fromFrac(0.125,    0.125,    0.50,    x4, y4, z4);
  hs.pos = {x0, y0, z0, x1, y1, z1, x2, y2, z2, x3, y3, z3, x4, y4, z4};

  omm::NonbondedParams prm;
  prm.P = P;
  prm.nf = nf;
#if LF_OMM_MESH_C32
  prm.meshBands = meshBands;
#else
  (void)meshBands;
#endif

  omm::Nonbonded nb;
  nb.setup(hs, prm);
  REQUIRE(!nb.tileless, "test box must exercise spreadTile/spreadRoll, not tileless spreadDirect");
#if LF_OMM_MESH_C32
  if (meshBands > 0) {
    REQUIRE(nb.rollBands >= 2, "meshBands > 0 must enable omm::spreadRoll");
  } else {
    REQUIRE(nb.rollBands == 0, "meshBands == 0 must exercise omm::spreadTile");
  }
#endif
  if (nf > 0) {
    REQUIRE(nb.nm[0] == nf && nb.nm[1] == nf && nb.nm[2] == nf, "unexpected cubic mesh dims");
  } else {
    REQUIRE(nb.nm[0] != nb.nm[1] && nb.nm[1] != nb.nm[2] && nb.nm[0] != nb.nm[2],
            "anisotropic case must produce three distinct mesh dimensions");
  }
  const double hx = Lx / nb.nm[0], hy = Ly / nb.nm[1], hz = Lz / nb.nm[2];

  // Phase 0: Direct wrapIndex edge-value check (including INT_MIN, INT_MAX, +/-n, +/-2n) on all 3 axes.
  for (int k = 0; k < 3; ++k) {
    const int nAxis = nb.nm[k];
    const std::vector<int> vals = {
        INT_MIN, INT_MIN + 1, -2 * nAxis - 1, -2 * nAxis, -2 * nAxis + 1,
        -nAxis - 1, -nAxis, -nAxis + 1, -1, 0, 1,
        nAxis - 1, nAxis, nAxis + 1, 2 * nAxis - 1, 2 * nAxis, 2 * nAxis + 1,
        INT_MAX - 1, INT_MAX};
    int* d_in = nullptr;
    int* d_out = nullptr;
    CK(cudaMalloc(&d_in, vals.size() * sizeof(int)));
    CK(cudaMalloc(&d_out, vals.size() * sizeof(int)));
    CK(cudaMemcpy(d_in, vals.data(), vals.size() * sizeof(int), cudaMemcpyHostToDevice));
    testWrapIndexKernel<<<1, 32>>>(d_in, (int)vals.size(), k, d_out);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    std::vector<int> got(vals.size());
    CK(cudaMemcpy(got.data(), d_out, vals.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_in));
    CK(cudaFree(d_out));
    for (size_t i = 0; i < vals.size(); ++i) {
      int64_t r = (int64_t)vals[i] % (int64_t)nAxis;
      if (r < 0) r += nAxis;
      REQUIRE(got[i] == (int)r, "wrapIndex edge-value mismatch");
    }
  }

  const int n = hs.n;
  std::vector<float4> hpos(n);
  for (int i = 0; i < n; ++i) {
    hpos[i] = make_float4((float)hs.pos[3 * i], (float)hs.pos[3 * i + 1], (float)hs.pos[3 * i + 2], (float)hs.q[i]);
  }
  float4* d_pos = nullptr;
  float* d_grid_tile = nullptr;
  float* d_grid_ref = nullptr;
  float* d_grid_direct = nullptr;
  float* d_wt = nullptr;
  CK(cudaMalloc(&d_pos, n * sizeof(float4)));
  CK(cudaMalloc(&d_grid_tile, nb.ngrid * sizeof(float)));
  CK(cudaMalloc(&d_grid_ref, nb.ngrid * sizeof(float)));
  CK(cudaMalloc(&d_grid_direct, nb.ngrid * sizeof(float)));
  CK(cudaMemcpy(d_pos, hpos.data(), n * sizeof(float4), cudaMemcpyHostToDevice));

  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));
  nb.rebuild(d_pos, st);
  CK(cudaStreamSynchronize(st));

  // Verify atoms 0, 1, and 4 landed in the exact same column (critical for multi-atom tile & spill tests).
  std::vector<int> h_sa(nb.maxSlots), h_cs(nb.ncols), h_ce(nb.ncols);
  CK(cudaMemcpy(h_sa.data(), nb.slotAtom, nb.maxSlots * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_cs.data(), nb.colPadStart, nb.ncols * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_ce.data(), nb.colPadEnd, nb.ncols * sizeof(int), cudaMemcpyDeviceToHost));
  int colOf[5] = {-1, -1, -1, -1, -1};
  for (int c = 0; c < nb.ncols; ++c) {
    for (int s = h_cs[c]; s < h_ce[c]; ++s) {
      if (h_sa[s] >= 0 && h_sa[s] < n) colOf[h_sa[s]] = c;
    }
  }
  REQUIRE(colOf[0] >= 0 && colOf[0] == colOf[1], "atoms 0 and 1 must share one column");
  REQUIRE(colOf[4] == colOf[0], "zero-weight atom 4 must share column with atom 0");
  REQUIRE(colOf[2] != colOf[0] && colOf[3] != colOf[0] && colOf[2] != colOf[3],
          "atoms 2 and 3 must occupy distinct columns");

  if (useWt) {
    std::vector<float> h_wt(nb.maxSlots, 0.0f);
    const float atomWt[5] = {0.85f, 0.40f, 1.15f, 0.60f, 0.0f};
    for (int s = 0; s < nb.maxSlots; ++s) {
      if (h_sa[s] >= 0 && h_sa[s] < n) h_wt[s] = atomWt[h_sa[s]];
    }
    CK(cudaMalloc(&d_wt, nb.maxSlots * sizeof(float)));
    CK(cudaMemcpy(d_wt, h_wt.data(), nb.maxSlots * sizeof(float), cudaMemcpyHostToDevice));
  }

  std::vector<float> h_tile(nb.ngrid), h_ref(nb.ngrid), h_direct(nb.ngrid);

  auto evalSpread = [&](const std::vector<float4>& pos, int& h_spov, bool checkDirect) {
    CK(cudaMemcpy(d_pos, pos.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    nb.gather(d_pos, st);
    CK(cudaMemsetAsync(nb.spov, 0, sizeof(int), st));
    CK(cudaMemsetAsync(d_grid_tile, 0, nb.ngrid * sizeof(float), st));
    CK(cudaMemsetAsync(d_grid_ref, 0, nb.ngrid * sizeof(float), st));
    launchSpreadRef(P, nb.maxSlots, nb.spos, nb.slotAtom, d_grid_ref, d_wt, st);
    if (checkDirect) {
      CK(cudaMemsetAsync(d_grid_direct, 0, nb.ngrid * sizeof(float), st));
      launchSpreadDirect(P, nb.maxSlots, nb.spos, nb.slotAtom, d_grid_direct, d_wt, st);
    }
    nb.spread(d_grid_tile, d_wt, st);
    CK(cudaStreamSynchronize(st));
    CK(cudaGetLastError());
    h_spov = -1;
    CK(cudaMemcpy(&h_spov, nb.spov, sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_tile.data(), d_grid_tile, nb.ngrid * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ref.data(), d_grid_ref, nb.ngrid * sizeof(float), cudaMemcpyDeviceToHost));
    if (checkDirect) {
      CK(cudaMemcpy(h_direct.data(), d_grid_direct, nb.ngrid * sizeof(float), cudaMemcpyDeviceToHost));
    }
  };

  // Phase 1: Single-box boundary z-wrap inside spreadTile/spreadRoll + full tile Wx == Wy == tileW
  // + zero-weight atom 4 drifted far away (must be skipped and NOT trigger a spill).
  const double dxy = triclinic ? 2.0 * hx : (double)(nb.tileW - P) * hx;
  const double dyy = triclinic ? 2.0 * hy : (double)(nb.tileW - P) * hy;
  std::vector<float4> hpos1 = hpos;
  hpos1[0].z = (float)(Lz + (0.5 * P - 0.5) * hz);  // t.z = nm[2] + 0.5*P - 0.5 => mz == nm[2]
  hpos1[1].x = (float)(x0 + dxy);
  hpos1[1].y = (float)(y0 + dyy);
  hpos1[1].z = (float)(Lz + (0.5 * P + 0.5) * hz);  // mz == nm[2] + 1
  hpos1[2].z = (float)(-2.0 * hz);                  // mz < 0
  hpos1[3].z = (float)(Lz + (0.5 * P + 1.5) * hz);  // mz == nm[2] + 2
  hpos1[4].x = (float)(x4 + 500.0 * Lx);            // zero-weight atom: must be ignored
  hpos1[4].y = (float)(y4 - 500.0 * Ly);

  int h_spov = -1;
  double maxDiff1 = 0.0;
  evalSpread(hpos1, h_spov, /*checkDirect=*/true);
  REQUIRE(h_spov == 0, "phase 1 drifted tile must execute in-tile without spilling");
  checkGridParity(h_tile, h_ref, 2e-6, 1e-4, label, "p1_tile", P, nb.nm, &maxDiff1);
  checkGridParity(h_direct, h_ref, 2e-6, 1e-4, label, "p1_direct", P, nb.nm, nullptr);

  // Phase 2: Multi-box periodic drift (>+1 box z, <-1 box z, >+2 boxes x, <-2 boxes y) without spilling.
  std::vector<float4> hpos2 = hpos1;
  hpos2[0].x += (float)hs.boxOff[1];
  hpos2[0].y += (float)hs.boxOff[2];
  hpos2[0].z += (float)(1.35 * Lz);
  hpos2[2].x -= (float)hs.boxOff[1];
  hpos2[2].y -= (float)hs.boxOff[2];
  hpos2[2].z -= (float)(1.40 * Lz);
  hpos2[3].x += (float)(2.25 * Lx - 2.0 * hs.boxOff[0]);
  hpos2[3].y -= (float)(2.15 * Ly);

  double maxDiff2 = 0.0;
  evalSpread(hpos2, h_spov, /*checkDirect=*/true);
  REQUIRE(h_spov == 0, "phase 2 multi-box drifted tile must execute in-tile without spilling");
  checkGridParity(h_tile, h_ref, 2e-6, 1e-4, label, "p2_multi_tile", P, nb.nm, &maxDiff2);
  checkGridParity(h_direct, h_ref, 2e-6, 1e-4, label, "p2_multi_direct", P, nb.nm, nullptr);

  // Phase 3a: Spill path (spreadTile/spreadRoll -> spreadSpill) with positive multi-box x/y/z drift.
  std::vector<float4> hpos3a = hpos2;
  hpos3a[1].x = (float)(x0 + 2.25 * Lx);
  hpos3a[1].y = (float)(y0 + 1.75 * Ly);
  hpos3a[1].z = (float)(z0 + 2.35 * Lz);

  double maxDiff3a = 0.0;
  evalSpread(hpos3a, h_spov, /*checkDirect=*/true);
  REQUIRE(h_spov >= 300000 && h_spov < 1300000, "phase 3a must spill to spreadSpill without saturating clamp");
  checkGridParity(h_tile, h_ref, 2e-6, 1e-4, label, "p3a_spill_pos", P, nb.nm, &maxDiff3a);
  checkGridParity(h_direct, h_ref, 2e-6, 1e-4, label, "p3a_direct_pos", P, nb.nm, nullptr);

  // Phase 3b: Spill path with negative multi-box drift (m < -n on x, y, z).
  std::vector<float4> hpos3b = hpos2;
  hpos3b[1].x = (float)(x0 - 1.50 * Lx);
  hpos3b[1].y = (float)(y0 - 2.25 * Ly);
  hpos3b[1].z = (float)(z0 - 2.15 * Lz);

  double maxDiff3b = 0.0;
  evalSpread(hpos3b, h_spov, /*checkDirect=*/true);
  REQUIRE(h_spov >= 300000 && h_spov < 1300000, "phase 3b negative drift must spill cleanly");
  checkGridParity(h_tile, h_ref, 2e-6, 1e-4, label, "p3b_spill_neg", P, nb.nm, &maxDiff3b);
  checkGridParity(h_direct, h_ref, 2e-6, 1e-4, label, "p3b_direct_neg", P, nb.nm, nullptr);

  // Phase 4a: Extreme span hitting the overflow clamp (dm > 1000000 - P => spov == 1300000).
  std::vector<float4> hpos4 = hpos;
  hpos4[1].x = (float)(x0 + 1500000.0 * hx);
  hpos4[0].z = (float)(z0 - 2.50 * Lz);

  double maxDiff4 = 0.0;
  evalSpread(hpos4, h_spov, /*checkDirect=*/true);
  REQUIRE(h_spov == 1300000, "phase 4a extreme extent must clamp spov to 1300000 and spill safely");
  checkGridParity(h_tile, h_ref, 2e-6, 1e-4, label, "p4a_extreme_spill", P, nb.nm, &maxDiff4);
  checkGridParity(h_direct, h_ref, 2e-6, 1e-4, label, "p4a_extreme_direct", P, nb.nm, nullptr);

  // Phase 4b: Signed 32-bit difference overflow (dx ~ 3e9 > INT_MAX) in shared column must NOT wrap negative.
  std::vector<float4> hpos4b = hpos;
  hpos4b[0].x = (float)(-1.5e9 * hx);
  hpos4b[1].x = (float)(+1.5e9 * hx);
  double maxDiff4b = 0.0;
  evalSpread(hpos4b, h_spov, /*checkDirect=*/true);
  REQUIRE(h_spov == 1300000, "phase 4b signed-overflow span (>INT_MAX) must clamp spov to 1300000 and spill");
  checkGridParity(h_tile, h_ref, 2e-6, 1e-4, label, "p4b_i32ovf_spill", P, nb.nm, &maxDiff4b);
  checkGridParity(h_direct, h_ref, 2e-6, 1e-4, label, "p4b_i32ovf_direct", P, nb.nm, nullptr);

  // Phase 4c: Single-atom mx == INT_MIN boundary (exact in orthogonal dyadic boxes) must wrap without UB.
  if (!triclinic && nf > 0) {
    std::vector<float4> hpos4c = hpos;
    hpos4c[0].x = (float)(-2147483648.0 * hx);
    hpos4c[1].x = (float)(-2147483648.0 * hx);
    evalSpread(hpos4c, h_spov, /*checkDirect=*/true);
    REQUIRE(h_spov == 0, "phase 4c co-located INT_MIN column must wrap in-tile without spilling");
    checkGridParity(h_tile, h_ref, 2e-6, 1e-4, label, "p4c_intmin_tile", P, nb.nm, nullptr);
    checkGridParity(h_direct, h_ref, 2e-6, 1e-4, label, "p4c_intmin_direct", P, nb.nm, nullptr);
  }

  // Phase 5: interpolateForces multi-box drift parity (uses wrapIndex on all three axes).
  std::vector<float> h_cgrid(nb.ngrid);
  for (size_t i = 0; i < nb.ngrid; ++i) {
    h_cgrid[i] = std::sin(0.013f * (float)(i % 997)) + 0.5f * std::cos(0.029f * (float)(i % 509));
  }
  float* d_cgrid = nullptr;
  float4* d_force_got = nullptr;
  float4* d_force_ref = nullptr;
  CK(cudaMalloc(&d_cgrid, nb.ngrid * sizeof(float)));
  CK(cudaMalloc(&d_force_got, nb.maxSlots * sizeof(float4)));
  CK(cudaMalloc(&d_force_ref, nb.maxSlots * sizeof(float4)));
  CK(cudaMemcpy(d_cgrid, h_cgrid.data(), nb.ngrid * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_pos, hpos3b.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
  nb.gather(d_pos, st);
  CK(cudaMemsetAsync(d_force_got, 0, nb.maxSlots * sizeof(float4), st));
  CK(cudaMemsetAsync(d_force_ref, 0, nb.maxSlots * sizeof(float4), st));
  if (P == 5) {
    omm::interpolateForces<5><<<(nb.maxSlots + 127) / 128, 128, 0, st>>>(nb.maxSlots, nb.spos, nb.slotAtom, d_cgrid, d_force_got, d_wt);
    interpolateForcesRefMod<5><<<(nb.maxSlots + 127) / 128, 128, 0, st>>>(nb.maxSlots, nb.spos, nb.slotAtom, d_cgrid, d_force_ref, d_wt);
  } else {
    omm::interpolateForces<6><<<(nb.maxSlots + 127) / 128, 128, 0, st>>>(nb.maxSlots, nb.spos, nb.slotAtom, d_cgrid, d_force_got, d_wt);
    interpolateForcesRefMod<6><<<(nb.maxSlots + 127) / 128, 128, 0, st>>>(nb.maxSlots, nb.spos, nb.slotAtom, d_cgrid, d_force_ref, d_wt);
  }
  CK(cudaStreamSynchronize(st));
  CK(cudaGetLastError());

  std::vector<float4> h_fgot(nb.maxSlots), h_fref(nb.maxSlots);
  CK(cudaMemcpy(h_fgot.data(), d_force_got, nb.maxSlots * sizeof(float4), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h_fref.data(), d_force_ref, nb.maxSlots * sizeof(float4), cudaMemcpyDeviceToHost));
  double maxF = 0.0, sumAbsF = 0.0;
  for (int s = 0; s < nb.maxSlots; ++s) {
    REQUIRE(std::isfinite(h_fgot[s].x) && std::isfinite(h_fgot[s].y) && std::isfinite(h_fgot[s].z), "non-finite force");
    REQUIRE(std::isfinite(h_fref[s].x) && std::isfinite(h_fref[s].y) && std::isfinite(h_fref[s].z), "non-finite ref force");
    sumAbsF += std::fabs(h_fref[s].x) + std::fabs(h_fref[s].y) + std::fabs(h_fref[s].z);
    maxF = std::max(maxF, (double)std::fabs(h_fgot[s].x - h_fref[s].x));
    maxF = std::max(maxF, (double)std::fabs(h_fgot[s].y - h_fref[s].y));
    maxF = std::max(maxF, (double)std::fabs(h_fgot[s].z - h_fref[s].z));
  }
  REQUIRE(sumAbsF > 1e-2, "synthetic cgrid must produce non-trivial forces");
  REQUIRE(maxF <= 1e-5, "interpolateForces multi-box drift mismatch");

  CK(cudaFree(d_cgrid));
  CK(cudaFree(d_force_got));
  CK(cudaFree(d_force_ref));
  CK(cudaStreamDestroy(st));
  if (d_wt) CK(cudaFree(d_wt));
  CK(cudaFree(d_pos));
  CK(cudaFree(d_grid_tile));
  CK(cudaFree(d_grid_ref));
  CK(cudaFree(d_grid_direct));
  std::printf("PASS %s (P=%d nm=%dx%dx%d rb=%d p1=%.2g p2=%.2g p3a=%.2g p3b=%.2g p4=%.2g p4b=%.2g f=%.2g)\n",
              label, P, nb.nm[0], nb.nm[1], nb.nm[2],
#if LF_OMM_MESH_C32
              nb.rollBands,
#else
              0,
#endif
              maxDiff1, maxDiff2, maxDiff3a, maxDiff3b, maxDiff4, maxDiff4b, maxF);
}

int main() {
  runCase(5, 32, "P5_even32");
  runCase(5, 25, "P5_odd25");
  runCase(6, 32, "P6_even32");
  runCase(6, 27, "P6_odd27");
  runCase(5, 0,  "P5_aniso", /*triclinic=*/false, /*useWt=*/false, 4.0, 3.3, 2.7);
  runCase(5, 25, "P5_tric_wt", /*triclinic=*/true, /*useWt=*/true);
  runCase(6, 27, "P6_tric_wt", /*triclinic=*/true, /*useWt=*/true);
#if LF_OMM_MESH_C32
  runCase(5, 32, "P5_even32_roll2", false, false, 0.0, 0.0, 0.0, /*meshBands=*/2);
  runCase(5, 25, "P5_odd25_roll4",  false, false, 0.0, 0.0, 0.0, /*meshBands=*/4);
  runCase(6, 32, "P6_even32_roll2", false, false, 0.0, 0.0, 0.0, /*meshBands=*/2);
  runCase(6, 27, "P6_odd27_roll4",  false, false, 0.0, 0.0, 0.0, /*meshBands=*/4);
  runCase(5, 0,  "P5_aniso_roll3",  false, false, 4.0, 3.3, 2.7, /*meshBands=*/3);
  runCase(5, 25, "P5_tric_wt_roll2", true,  true,  0.0, 0.0, 0.0, /*meshBands=*/2);
  runCase(6, 27, "P6_tric_wt_roll4", true,  true,  0.0, 0.0, 0.0, /*meshBands=*/4);
#endif
  std::printf("mesh_spreadtile_zwrap_test: ok\n");
  return 0;
}
