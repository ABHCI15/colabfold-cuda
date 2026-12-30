// omm's nonbonded force on an exported system, once: forces written for the reference checkers, and timed.
//
//   nvcc -O3 -std=c++17 -arch=sm_80 -o omm/nbtest omm/src/nbtest.cu -lcufft
//   omm/nbtest --system=<file.ommsys> [--c=9.99] [--degree=7] [--skin=0.1] [--col=0.45] [--P=5] [--c1=12] [--nf=N]
//              [--short] [--out=<forces.bin>] [--reps=200]
//
// --out writes int32 n, the forces as float64 n*3 in the system's atom order, and the energy as float64: the whole
// nonbonded force (pairs, exceptions, mesh, self, background), or with --short the pairs and exceptions alone
// (ref/check_shortrange.py).
#include "nonbonded.cuh"
#include "omm_safety.h"
#include <cstring>
#include <string>

using namespace omm;

__global__ void toPosq(int n, const double* pos, const double* q, float4* posq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    posq[i] = make_float4(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], q[i]);
}

static int run(int argc, char** argv) {
    std::string sys_path, out; NonbondedParams prm; bool shortOnly = false; int reps = 200; double scale = 1;
#if LF_OMM_MESH_C32
    std::string dumpMesh; bool meshStages = false;
#endif
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i], v;
        if (matchFlag(a, "--system=", v)) { if (v.empty()) { fprintf(stderr, "Error: nbtest: --system requires a path\n"); return 1; } sys_path = v; }
        else if (matchFlag(a, "--c=", v)) { if (!parseDouble("nbtest", "--c", v, 0.0, true, prm.c)) return 1; }
        else if (matchFlag(a, "--degree=", v)) { if (!parseInt("nbtest", "--degree", v, 0, INT_MAX, prm.degree)) return 1; }
        else if (matchFlag(a, "--skin=", v)) { if (!parseDouble("nbtest", "--skin", v, 0.0, false, prm.skin)) return 1; }
        else if (matchFlag(a, "--skin-h=", v)) { if (!parseDouble("nbtest", "--skin-h", v, 0.0, false, prm.skinH)) return 1; }
        else if (matchFlag(a, "--col=", v)) { if (!parseDouble("nbtest", "--col", v, 0.0, true, prm.colw)) return 1; }
        else if (matchFlag(a, "--P=", v)) { if (!parseInt("nbtest", "--P", v, 1, INT_MAX, prm.P)) return 1; }
        else if (matchFlag(a, "--c1=", v)) { if (!parseDouble("nbtest", "--c1", v, 0.0, true, prm.c1)) return 1; }
        else if (matchFlag(a, "--nf=", v)) { if (!parseInt("nbtest", "--nf", v, 0, INT_MAX, prm.nf)) return 1; }
        else if (matchFlag(a, "--rc-coul=", v)) { if (!parseDouble("nbtest", "--rc-coul", v, 0.0, false, prm.rcCoul)) return 1; }
        else if (a == "--short") shortOnly = true;
        else if (matchFlag(a, "--out=", v)) { if (v.empty()) { fprintf(stderr, "Error: nbtest: --out requires a path\n"); return 1; } out = v; }
        else if (matchFlag(a, "--reps=", v)) { if (!parseInt("nbtest", "--reps", v, 1, INT_MAX, reps)) return 1; }
        else if (matchFlag(a, "--scale=", v)) { if (!parseDouble("nbtest", "--scale", v, 0.0, true, scale)) return 1; }
#if LF_OMM_MESH_C32
        else if (matchFlag(a, "--mesh-bands=", v)) { if (v == "auto") prm.meshBands = -1; else if (!parseInt("nbtest", "--mesh-bands", v, -1, 32, prm.meshBands)) return 1; }
        else if (a == "--mesh-sandwich") prm.meshSandwich = true;
        else if (a == "--mesh-stages") meshStages = true;
        else if (matchFlag(a, "--dump-mesh=", v)) dumpMesh = v;
#endif
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (sys_path.empty()) { fprintf(stderr, "--system=<file.ommsys> is required\n"); return 1; }
    HostSystem hs = HostSystem::load(sys_path);
    const int n = hs.n;
    Nonbonded nb; nb.setup(hs, prm);
    if (scale != 1) {   // --scale: the box and the positions scaled after setup (the engine's setBox: a barostat's move)
        double b[3]; for (int k = 0; k < 3; k++) b[k] = hs.box[k] * scale;
        for (double& x : hs.pos) x *= scale;
        nb.setBox(b);
    }
    double *dpos, *dq; float4 *posq, *f;
    const size_t nAlloc = std::max<size_t>(1, (size_t)n);
    CK(cudaMalloc(&dpos, 3 * nAlloc * 8)); CK(cudaMalloc(&dq, nAlloc * 8)); CK(cudaMalloc(&posq, nAlloc * sizeof(float4))); CK(cudaMalloc(&f, nAlloc * sizeof(float4)));
    if (n > 0) {
        CK(cudaMemcpy(dpos, hs.pos.data(), 3 * (size_t)n * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, hs.q.data(), (size_t)n * 8, cudaMemcpyHostToDevice));
        toPosq<<<(n + 255) / 256, 256>>>(n, dpos, dq, posq);
    }
    cudaStream_t st = 0;
    nb.rebuild(posq, st); nb.gather(posq, st); CK(cudaDeviceSynchronize()); nb.checkFlags("rebuild");
    std::vector<int> hl(nb.maxGroups); CK(cudaMemcpy(hl.data(), nb.llen, nb.maxGroups * 4, cudaMemcpyDeviceToHost));
    long long tot = 0; int mx = 0; for (int v : hl) { tot += v; mx = std::max(mx, v); }
    printf("%d atoms, %d x %d columns of %.3f x %.3f nm, list %lld entries (max %d), mesh %d x %d x %d (P %d, c1 %g), self %.2f, background %.2f kJ/mol\n",
           n, nb.ncx, nb.ncy, nb.colwx, nb.colwy, tot, mx, nb.nm[0], nb.nm[1], nb.nm[2], prm.P, prm.c1, nb.eSelf, nb.eBg);

    CK(cudaMemset(f, 0, nAlloc * sizeof(float4)));
    if (shortOnly) {
        CK(cudaMemset(nb.fslot, 0, nb.maxSlots * sizeof(float4))); CK(cudaMemset(nb.energy, 0, 8));
        nb.pairs(true, 0);
        if (nb.nexc > 0) exceptionForces<<<(nb.nexc + 255) / 256, 256>>>(nb.nexc, nb.ei, nb.ej, nb.eprm, nb.inv, nb.spos, nb.img, nb.fslot, nb.energy);
    } else nb.forces(true, st);
    nb.addForces(f, st);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError()); nb.checkFlags("forces");
    double en; CK(cudaMemcpy(&en, nb.energy, 8, cudaMemcpyDeviceToHost));
    if (!shortOnly) en += nb.eSelf + nb.eBg;
    printf("%s energy %.3f kJ/mol\n", shortOnly ? "short-range" : "nonbonded", en);
    if (!out.empty()) {
        std::vector<float4> hf(n);
        if (n > 0) CK(cudaMemcpy(hf.data(), f, (size_t)n * sizeof(float4), cudaMemcpyDeviceToHost));
        std::vector<double> F(3 * (size_t)n);
        for (int i = 0; i < n; i++) { F[3 * i] = hf[i].x; F[3 * i + 1] = hf[i].y; F[3 * i + 2] = hf[i].z; }
        if (!writeNbtestOutput(out, n, F, en)) return 1;
    }
    // timing: the step's nonbonded work (forces only) as a captured graph, and the rebuild
    cudaStream_t s2; CK(cudaStreamCreate(&s2));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s2, cudaStreamCaptureModeGlobal));
    nb.gather(posq, s2); nb.forces(false, s2); nb.addForces(f, s2);
    CK(cudaStreamEndCapture(s2, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    for (int r = 0; r < 10; r++) CK(cudaGraphLaunch(ge, s2));
    CK(cudaEventRecord(t0, s2)); for (int r = 0; r < reps; r++) CK(cudaGraphLaunch(ge, s2)); CK(cudaEventRecord(t1, s2));
    CK(cudaEventSynchronize(t1)); float ms; CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventRecord(t0, s2)); for (int r = 0; r < 20; r++) nb.rebuild(posq, s2); CK(cudaEventRecord(t1, s2));
    CK(cudaEventSynchronize(t1)); float mr; CK(cudaEventElapsedTime(&mr, t0, t1));
    CK(cudaEventRecord(t0, s2));
    for (int r = 0; r < reps; r++) nb.pairs(false, s2);
    CK(cudaEventRecord(t1, s2)); CK(cudaEventSynchronize(t1)); float mp; CK(cudaEventElapsedTime(&mp, t0, t1));
    printf("nonbonded step (graph, forces only) %.1f us; pair kernel alone %.1f us; rebuild %.1f us\n", ms / reps * 1e3, mp / reps * 1e3, mr / 20 * 1e3);
#if LF_OMM_MESH_C32
    if (meshStages && nb.meshOn() && !prm.dbl) {
        printf("  C032 config: rollBands=%d (Hn=%d RS=%d rb=%zu B, tileBytes=%zu B, origTileless=%d) sandwich=%d (swSmem=%zu B)\n",
               nb.rollBands, nb.rollHn, nb.rollRS, nb.rollBytes, nb.tileBytes, (int)nb.origTileless, (int)nb.sandwichOn, nb.sandwichSmem);
        int occLeg = 0, occRoll = 0;
        if (!nb.origTileless) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occLeg, prm.P == 5 ? (const void*)LF_OMM_SPREAD_TILE(5) : (const void*)LF_OMM_SPREAD_TILE(6), 256, nb.tileBytes));
        if (nb.rollBands >= 2) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occRoll, prm.P == 5 ? (const void*)LF_OMM_SPREAD_ROLL(5) : (const void*)LF_OMM_SPREAD_ROLL(6), 256, nb.rollBytes));
        printf("  occ(CTAs/SM): legacy=%d roll=%d\n", occLeg, occRoll);
        auto tOp = [&](auto fn) -> float {
            for (int r = 0; r < 10; r++) fn();
            CK(cudaStreamSynchronize(s2));
            CK(cudaEventRecord(t0, s2));
            for (int r = 0; r < reps; r++) fn();
            CK(cudaEventRecord(t1, s2)); CK(cudaEventSynchronize(t1));
            float m = 0; CK(cudaEventElapsedTime(&m, t0, t1));
            return m / reps * 1e3f;
        };
        float tSpr = tOp([&]{ CK(cudaMemsetAsync(nb.grid, 0, (size_t)nb.ngrid * 4, s2)); nb.spread(nb.grid, nullptr, s2); });
        float tFft = tOp([&]{
            if (nb.sandwichOn) {
                int nPen = nb.nm[1] * (nb.nm[2] / 2 + 1);
                meshFwdYZ<<<nb.nm[0], 256, nb.sandwichSmem, s2>>>(nb.grid, nb.spec);
                meshMidXWarp<<<(nPen + 3) / 4, 128, 0, s2>>>(nb.G, nb.spec);
                meshInvYZ<<<nb.nm[0], 256, nb.sandwichSmem, s2>>>(nb.spec, nb.grid);
            } else {
                cufftSetStream(nb.fwd, s2); cufftSetStream(nb.inv_, s2);
                cufftExecR2C(nb.fwd, nb.grid, nb.spec);
                applyInfluence<false><<<(nb.nspec + 255u) / 256u, 256, 0, s2>>>(nb.nspec, nb.G, nb.spec, nb.energy);
                cufftExecC2R(nb.inv_, nb.spec, nb.grid);
            }
        });
        float tInt = tOp([&]{
            if (prm.P == 5) interpolateForces<5><<<(nb.maxSlots + 127) / 128, 128, 0, s2>>>(nb.maxSlots, nb.spos, nb.slotAtom, nb.grid, nb.fslot);
            else interpolateForces<6><<<(nb.maxSlots + 127) / 128, 128, 0, s2>>>(nb.maxSlots, nb.spos, nb.slotAtom, nb.grid, nb.fslot);
        });
        printf("  MESH STAGES: spread=%.2f us  fft+G+ifft=%.2f us  interp=%.2f us  total=%.2f us\n", tSpr, tFft, tInt, tSpr + tFft + tInt);
        if (!dumpMesh.empty()) {
            CK(cudaMemsetAsync(nb.grid, 0, (size_t)nb.ngrid * 4, s2));
            nb.spread(nb.grid, nullptr, s2);
            CK(cudaStreamSynchronize(s2));
            std::vector<float> hg(nb.ngrid);
            CK(cudaMemcpy(hg.data(), nb.grid, (size_t)nb.ngrid * 4, cudaMemcpyDeviceToHost));
            FILE* fp = fopen(dumpMesh.c_str(), "wb");
            if (fp) { fwrite(hg.data(), 4, nb.ngrid, fp); fclose(fp); }
        }
        // Isolated interp-only test (cgrid=deterministic grid, fresh zeroed fslot)
        CK(cudaMemsetAsync(nb.grid, 0, (size_t)nb.ngrid * 4, s2));
        nb.spread(nb.grid, nullptr, s2);
        cufftSetStream(nb.fwd, s2); cufftSetStream(nb.inv_, s2);
        cufftExecR2C(nb.fwd, nb.grid, nb.spec);
        applyInfluence<false><<<(nb.nspec + 255u) / 256u, 256, 0, s2>>>(nb.nspec, nb.G, nb.spec, nb.energy);
        cufftExecC2R(nb.inv_, nb.spec, nb.grid);
        CK(cudaMemsetAsync(nb.fslot, 0, (size_t)nb.maxSlots * sizeof(float4), s2));
        if (prm.P == 5) interpolateForces<5><<<(nb.maxSlots + 127) / 128, 128, 0, s2>>>(nb.maxSlots, nb.spos, nb.slotAtom, nb.grid, nb.fslot);
        else interpolateForces<6><<<(nb.maxSlots + 127) / 128, 128, 0, s2>>>(nb.maxSlots, nb.spos, nb.slotAtom, nb.grid, nb.fslot);
        CK(cudaStreamSynchronize(s2));
        if (!out.empty()) {
            std::vector<float4> hf(nb.maxSlots);
            CK(cudaMemcpy(hf.data(), nb.fslot, (size_t)nb.maxSlots * sizeof(float4), cudaMemcpyDeviceToHost));
            FILE* fp = fopen((out + ".interp").c_str(), "wb");
            if (fp) { fwrite(hf.data(), sizeof(float4), nb.maxSlots, fp); fclose(fp); }
        }
    }
#endif
    return 0;
}

int main(int argc, char** argv) {   // (the engine's errors are exceptions: stop with the message)
    try { return run(argc, argv); } catch (std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
}
