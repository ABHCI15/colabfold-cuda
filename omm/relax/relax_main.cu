// omm-relax: AlphaFold2's amber relax, natively on the GPU - a predicted PDB in, the relaxed PDB (hydrogens included,
// B-factors per residue) out, as alphafold.relax.AmberRelaxation with run_alphafold.py's settings.
//   omm-relax --pdb=<prediction.pdb> --out=<relaxed.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]
// (--max-iterations: L-BFGS iterations a pass, 0 none - AlphaFold's run_alphafold.py 0, ColabFold 2000; --tolerance:
// kJ/mol/nm, AlphaFold's 9.99976 = 2.39 kcal/mol/nm, ColabFold's fork 99.9976)
#include "pipeline.h"
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <chrono>
#include <cstring>
using namespace omm_relax;
static bool parseInt(const char* flag, const std::string& s, int minVal, int& out) {
    if (s.empty() || std::isspace((unsigned char)s[0])) {
        fprintf(stderr, "Error: omm-relax: %s takes an integer >= %d, not '%s'\n", flag, minVal, s.c_str());
        return false;
    }
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < minVal || v > INT_MAX) {
        fprintf(stderr, "Error: omm-relax: %s takes an integer >= %d, not '%s'\n", flag, minVal, s.c_str());
        return false;
    }
    out = (int)v;
    return true;
}

static bool parseUint(const char* flag, const std::string& s, unsigned& out) {
    if (s.empty() || std::isspace((unsigned char)s[0]) || s[0] == '-') {
        fprintf(stderr, "Error: omm-relax: %s takes an unsigned integer (0..%u), not '%s'\n", flag, UINT_MAX, s.c_str());
        return false;
    }
    errno = 0;
    char* end = nullptr;
    unsigned long v = std::strtoul(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v > UINT_MAX) {
        fprintf(stderr, "Error: omm-relax: %s takes an unsigned integer (0..%u), not '%s'\n", flag, UINT_MAX, s.c_str());
        return false;
    }
    out = (unsigned)v;
    return true;
}

static bool parsePosDouble(const char* flag, const std::string& s, double& out) {
    if (s.empty() || std::isspace((unsigned char)s[0])) {
        fprintf(stderr, "Error: omm-relax: %s takes a finite positive number, not '%s'\n", flag, s.c_str());
        return false;
    }
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(v) || !(v > 0.0)) {
        fprintf(stderr, "Error: omm-relax: %s takes a finite positive number, not '%s'\n", flag, s.c_str());
        return false;
    }
    out = v;
    return true;
}

static int run(int argc, char** argv) {
    std::string in, out; RelaxOptions opt;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto has = [&](const char* k, std::string& dst) {
            size_t m = strlen(k);
            if (a.compare(0, m, k) != 0) return false;
            dst = a.substr(m);
            return true;
        };
        std::string v;
        if (a == "--help" || a == "-h") { printf("usage: omm-relax --pdb=<in.pdb> --out=<out.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]\n"); return 0; }
        if (has("--pdb=", v)) in = v;
        else if (has("--out=", v)) out = v;
        else if (has("--max-outer=", v)) { if (!parseInt("--max-outer", v, 1, opt.maxOuter)) return 1; }
        else if (has("--seed=", v)) { if (!parseUint("--seed", v, opt.seed)) return 1; }
        else if (has("--max-iterations=", v)) { if (!parseInt("--max-iterations", v, 0, opt.maxIterations)) return 1; }
        else if (has("--tolerance=", v)) { if (!parsePosDouble("--tolerance", v, opt.tolerance)) return 1; }
        else { fprintf(stderr, "Error: omm-relax: unknown argument %s (--help)\n", argv[i]); return 1; }
    }
    if (in.empty() || out.empty()) { fprintf(stderr, "usage: omm-relax --pdb=<in.pdb> --out=<out.pdb> [--max-outer=3] [--max-iterations=0] [--tolerance=9.99976] [--seed=0]\n"); return 1; }
    std::ifstream f(in); if (!f) { fprintf(stderr, "omm-relax: cannot read %s\n", in.c_str()); return 1; }
    std::string text((std::istreambuf_iterator<char>(f)), {});
    auto t0 = std::chrono::steady_clock::now();
    RelaxResult r = relaxProtein(readPdb(text), opt);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (r.relaxed.chains.empty())
        throw std::runtime_error("relaxation requires at least one protein chain with at least 2 residues");
    const std::string result = writePdb(r.relaxed);
    // (checked, as --pdb is above: an unwritable --out printed the energies and exited 0 with no file)
    std::ofstream o(out); o << result; o.close();
    if (!o) throw std::runtime_error("cannot write " + out);
    printf("{\"initial_energy\": %.4f, \"final_energy\": %.4f, \"rmsd\": %.4f, \"passes\": %d, \"evaluations\": %d, \"residues_with_violations\": %d, \"excluded\": %d, \"seconds\": %.3f}\n",
           r.einit, r.efinal, r.rmsd, r.passes, r.evaluations, r.violatingResidues, r.excluded, dt);
    return 0;
}

int main(int argc, char** argv) {   // (the engine's errors are exceptions, as omm-md's and cf-plm's main: stop with the message)
    try { return run(argc, argv); } catch (const std::exception& e) { fprintf(stderr, "omm-relax: %s\n", e.what()); return 1; }
    catch (...) { fprintf(stderr, "omm-relax: unknown error\n"); return 1; }
}
