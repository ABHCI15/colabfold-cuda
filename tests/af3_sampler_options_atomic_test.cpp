// Standalone regression test for atomic option validation in af3/src/sampler_options.h:
// verifies rejected flags in diffusionFlag() never partially mutate DiffusionOptions.
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -Iaf3/src tests/af3_sampler_options_atomic_test.cpp -o /tmp/af3_sampler_options_atomic_test && /tmp/af3_sampler_options_atomic_test
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

struct MockModel {
  std::map<std::string, double> values;
  bool flag(const std::string& k) const {
    auto it = values.find(k);
    return it != values.end() && it->second != 0.0;
  }
  bool has(const std::string& k) const { return values.count(k) != 0; }
  double meta(const std::string& k) const { return values.at(k); }
};
static MockModel M;

#define LF_SAMPLER_OPTIONS_ONLY
#include "sampler.cuh"

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

bool sameOptions(const DiffusionOptions& a, const DiffusionOptions& b) {
  return a.geometric == b.geometric &&
         a.exponential == b.exponential &&
         a.churn == b.churn &&
         a.multistep == b.multistep &&
         a.multistepBelow == b.multistepBelow &&
         a.splitAt == b.splitAt &&
         a.splitAbove == b.splitAbove &&
#if LF_ALGO_PHI_TAPER
         a.msWeightMode == b.msWeightMode &&
         a.phiP == b.phiP &&
         a.termW0Sigma == b.termW0Sigma &&
         a.gammaMinOverride == b.gammaMinOverride &&
         a.gammaTaperHi == b.gammaTaperHi &&
#endif
         a.stepScale == b.stepScale &&
         a.scheduleGiven == b.scheduleGiven &&
         a.given == b.given &&
         a.motifFile == b.motifFile &&
         a.motifUntil == b.motifUntil;
}

DiffusionOptions makePopulated() {
  DiffusionOptions o;
  require(diffusionFlag("--schedule=karras", o) == 1, "seed --schedule=karras");
  require(diffusionFlag("--update=multistep", o) == 1, "seed --update=multistep");
  require(diffusionFlag("--step-scale=1.75", o) == 1, "seed --step-scale=1.75");
  require(diffusionFlag("--schedule-split=5.0:10", o) == 1, "seed --schedule-split=5.0:10");
  require(diffusionFlag("--motif=m.txt", o) == 1, "seed --motif");
  require(diffusionFlag("--motif-until=2.5", o) == 1, "seed --motif-until");
  require(diffusionFlag("--multistep-below=12.0", o) == 1, "seed --multistep-below");
  return o;
}

void testScheduleBogus() {
  // Fresh options: scheduleGiven and given must stay false.
  {
    DiffusionOptions o;
    const DiffusionOptions before = o;
    require(diffusionFlag("--schedule=bogus", o) == -1, "--schedule=bogus must return -1");
    require(sameOptions(o, before), "--schedule=bogus must not mutate fresh DiffusionOptions");
  }
  // Populated options: geometric/scheduleGiven/given must stay intact.
  {
    DiffusionOptions o = makePopulated();
    const DiffusionOptions before = o;
    require(diffusionFlag("--schedule=bogus", o) == -1, "--schedule=bogus must return -1 on populated");
    require(sameOptions(o, before), "--schedule=bogus must not mutate populated DiffusionOptions");
  }
  std::printf("PASS schedule-bogus\n");
}

void testUpdateBogus() {
  // Fresh options: given must stay false.
  {
    DiffusionOptions o;
    const DiffusionOptions before = o;
    require(diffusionFlag("--update=bogus", o) == -1, "--update=bogus must return -1");
    require(sameOptions(o, before), "--update=bogus must not mutate fresh DiffusionOptions");
  }
  // Populated options with multistep=true: multistep must NOT be cleared to false.
  {
    DiffusionOptions o = makePopulated();
    require(o.multistep, "populated options has multistep == true");
    const DiffusionOptions before = o;
    require(diffusionFlag("--update=bogus", o) == -1, "--update=bogus must return -1 on populated");
    require(sameOptions(o, before), "--update=bogus must not clear multistep or mutate DiffusionOptions");
  }
  std::printf("PASS update-bogus\n");
}

void testStepScaleInvalid() {
  for (const char* bad : {"--step-scale=0", "--step-scale=-1", "--step-scale=nan",
                          "--step-scale=inf", "--step-scale=bogus", "--step-scale="}) {
    // Fresh options
    {
      DiffusionOptions o;
      const DiffusionOptions before = o;
      require(diffusionFlag(bad, o) == -1, "invalid --step-scale must return -1 on fresh");
      require(sameOptions(o, before), "invalid --step-scale must not mutate fresh DiffusionOptions");
    }
    // Populated options with stepScale == 1.75
    {
      DiffusionOptions o = makePopulated();
      const DiffusionOptions before = o;
      require(diffusionFlag(bad, o) == -1, "invalid --step-scale must return -1 on populated");
      require(sameOptions(o, before), "invalid --step-scale must preserve prior stepScale");
    }
  }
  std::printf("PASS step-scale-invalid\n");
}

void testScheduleSplitInvalid() {
  for (const char* bad : {"--schedule-split=nocolon", "--schedule-split=0:5", "--schedule-split=-2:5",
                          "--schedule-split=nan:5", "--schedule-split=inf:5", "--schedule-split=abc:5",
                          "--schedule-split=3.0:0", "--schedule-split=3.0:-1", "--schedule-split=3.0:abc",
                          "--schedule-split=3.0:1e2", "--schedule-split=3.0:"}) {
    // Fresh options
    {
      DiffusionOptions o;
      const DiffusionOptions before = o;
      require(diffusionFlag(bad, o) == -1, "invalid --schedule-split must return -1 on fresh");
      require(sameOptions(o, before), "invalid --schedule-split must not mutate fresh DiffusionOptions");
    }
    // Populated options with splitAt=5.0, splitAbove=10, geometric=true
    {
      DiffusionOptions o = makePopulated();
      require(o.splitAt == 5.0 && o.splitAbove == 10 && o.geometric, "populated split state");
      const DiffusionOptions before = o;
      require(diffusionFlag(bad, o) == -1, "invalid --schedule-split must return -1 on populated");
      require(sameOptions(o, before), "invalid --schedule-split must preserve prior splitAt/splitAbove/geometric");
    }
  }
  std::printf("PASS schedule-split-invalid\n");
}

void testValidControls() {
  DiffusionOptions o;
  require(diffusionFlag("--schedule=karras", o) == 1 && !o.geometric && o.scheduleGiven && o.given,
          "valid --schedule=karras");
  require(diffusionFlag("--schedule=geometric", o) == 1 && o.geometric && o.scheduleGiven,
          "valid --schedule=geometric");
  require(diffusionFlag("--update=multistep", o) == 1 && o.exponential && o.multistep,
          "valid --update=multistep");
  require(diffusionFlag("--update=euler", o) == 1 && !o.exponential && !o.multistep,
          "valid --update=euler");
  require(diffusionFlag("--update=exponential", o) == 1 && o.exponential && !o.multistep,
          "valid --update=exponential");
  require(diffusionFlag("--step-scale=2.25", o) == 1 && o.stepScale == 2.25,
          "valid --step-scale=2.25");
  require(diffusionFlag("--schedule=karras", o) == 1 && !o.geometric, "set karras before split");
  require(diffusionFlag("--schedule-split=4.5:8", o) == 1 && o.splitAt == 4.5 && o.splitAbove == 8 && o.geometric,
          "valid --schedule-split=4.5:8");
  require(diffusionFlag("--not-a-sampler-flag", o) == 0, "unrelated flag returns 0");
  std::printf("PASS valid-controls\n");
}

void testOverrideEquivalence() {
  M.values.clear();
  // (1) Server --schedule-split --step-scale (+ multistep/phi_p15 when PHI_TAPER=1) + job --schedule=karras == fresh.
  {
    DiffusionOptions srv;
    require(diffusionFlag("--schedule-split=1.045:121", srv) == 1, "c1 srv split");
    require(diffusionFlag("--step-scale=1.5", srv) == 1, "c1 srv step-scale");
#if LF_ALGO_PHI_TAPER
    require(diffusionFlag("--update=multistep", srv) == 1, "c1 srv ms");
    require(diffusionFlag("--ms-weight=phi_p15", srv) == 1, "c1 srv phi_p15");
#endif
    require(diffusionFlag("--schedule=karras", srv) == 1, "c1 job karras");

    DiffusionOptions fresh;
    require(diffusionFlag("--schedule=karras", fresh) == 1, "c1 fresh karras");
    require(diffusionFlag("--step-scale=1.5", fresh) == 1, "c1 fresh step-scale");
#if LF_ALGO_PHI_TAPER
    require(diffusionFlag("--update=multistep", fresh) == 1, "c1 fresh ms");
    require(diffusionFlag("--ms-weight=phi_p15", fresh) == 1, "c1 fresh phi_p15");
#endif
    require(srv.splitAt == 0.0 && srv.splitAbove == 0 && !srv.geometric && srv.scheduleGiven, "c1 karras clears split");
    require(sameOptions(srv, fresh), "c1 srv split + job karras matches fresh");
    require(validateDiffusionOptions(srv, 200), "c1 validates");
  }
  // (2) Server --schedule-split --step-scale + job --schedule=geometric == fresh --schedule=geometric --step-scale.
  {
    DiffusionOptions srv;
    require(diffusionFlag("--schedule-split=1.045:121", srv) == 1, "c2 srv split");
    require(diffusionFlag("--step-scale=1.5", srv) == 1, "c2 srv step-scale");
    require(diffusionFlag("--schedule=geometric", srv) == 1, "c2 job geometric");

    DiffusionOptions fresh;
    require(diffusionFlag("--schedule=geometric", fresh) == 1, "c2 fresh geometric");
    require(diffusionFlag("--step-scale=1.5", fresh) == 1, "c2 fresh step-scale");

    require(srv.splitAt == 0.0 && srv.splitAbove == 0 && srv.geometric && srv.scheduleGiven, "c2 geometric clears split");
    require(sameOptions(srv, fresh), "c2 srv split + job geometric matches fresh");
    require(validateDiffusionOptions(srv, 200), "c2 validates");
  }
  // Karras state itself stays untouched on bogus --schedule=.
  {
    DiffusionOptions k;
    require(diffusionFlag("--schedule=karras", k) == 1, "seed karras");
    const DiffusionOptions kb = k;
    require(diffusionFlag("--schedule=bogus", k) == -1 && sameOptions(k, kb), "bogus schedule preserves karras");
  }
#if LF_ALGO_PHI_TAPER
  // (3) Server ms+phi_p15+term-w0+churn+split + job --update=euler|exponential == fresh without ms/phi/term-w0.
  for (const char* upd : {"--update=euler", "--update=exponential"}) {
    DiffusionOptions srv;
    require(diffusionFlag("--update=multistep", srv) == 1, "c3 srv ms");
    require(diffusionFlag("--ms-weight=phi_p15", srv) == 1, "c3 srv phi_p15");
    require(diffusionFlag("--term-w0-sigma=0.08", srv) == 1, "c3 srv term-w0");
    require(diffusionFlag("--gamma-min=0.5", srv) == 1, "c3 srv gamma-min");
    require(diffusionFlag("--gamma-taper-hi=2.0", srv) == 1, "c3 srv gamma-taper-hi");
    require(diffusionFlag("--schedule-split=1.045:121", srv) == 1, "c3 srv split");
    require(diffusionFlag(upd, srv) == 1, "c3 job override update");

    DiffusionOptions fresh;
    require(diffusionFlag("--gamma-min=0.5", fresh) == 1, "c3 fresh gamma-min");
    require(diffusionFlag("--gamma-taper-hi=2.0", fresh) == 1, "c3 fresh gamma-taper-hi");
    require(diffusionFlag("--schedule-split=1.045:121", fresh) == 1, "c3 fresh split");
    require(diffusionFlag(upd, fresh) == 1, "c3 fresh update");

    require(srv.msWeightMode == 0 && srv.phiP == 1.0 && srv.termW0Sigma == 0.0, "c3 phi/term-w0 cleared");
    require(srv.gammaMinOverride == 0.5 && srv.gammaTaperHi == 2.0 && srv.splitAt == 1.045 && srv.splitAbove == 121,
            "c3 independent churn + split kept");
    require(sameOptions(srv, fresh), "c3 srv ms+phi+split + job update matches fresh");
    require(validateDiffusionOptions(srv, 200), "c3 validates");
  }
#endif
  // (4) Fresh --schedule=geometric --schedule-split=1.045:121 (and fresh phi+term-w0+multistep) stay intact.
  {
    DiffusionOptions s;
    require(diffusionFlag("--schedule=geometric", s) == 1, "c4 geom");
    require(diffusionFlag("--schedule-split=1.045:121", s) == 1, "c4 split");
    require(s.geometric && s.scheduleGiven && s.splitAt == 1.045 && s.splitAbove == 121, "c4 fresh geom+split kept");
    require(validateDiffusionOptions(s, 200), "c4 geom+split validates");
  }
#if LF_ALGO_PHI_TAPER
  {
    DiffusionOptions combo;
    require(diffusionFlag("--ms-weight=phi_p15", combo) == 1, "c4 combo phi");
    require(diffusionFlag("--term-w0-sigma=0.08", combo) == 1, "c4 combo term-w0");
    require(diffusionFlag("--update=multistep", combo) == 1, "c4 combo ms");
    require(combo.multistep && combo.msWeightMode == 2 && combo.phiP == 1.5 && combo.termW0Sigma == 0.08,
            "c4 fresh phi+term-w0+multistep preserved");
    require(validateDiffusionOptions(combo, 200), "c4 fresh combo validates");
  }
#endif
  std::printf("PASS override-equivalence\n");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  auto run = [&](const char* name, void (*fn)()) {
    if (only.empty() || only == name) fn();
  };
  run("schedule-bogus", testScheduleBogus);
  run("update-bogus", testUpdateBogus);
  run("step-scale-invalid", testStepScaleInvalid);
  run("schedule-split-invalid", testScheduleSplitInvalid);
  run("valid-controls", testValidControls);
  run("override-equivalence", testOverrideEquivalence);
  std::printf("af3_sampler_options_atomic_test: ok\n");
  return 0;
}
