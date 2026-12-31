#pragma once
// Host-only parsing and validation shared with OFold and the stand-alone options check.
#include "../../cpp/featurise/run_flags.h"
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// The defaults are the exponential update on the geometric schedule with churn - every fold's, the page's too
// (webgpu/af3/fold.js DIFFUSION_DEFAULTS): 200 Euler steps' ligand geometry at 25, level elsewhere (docs/AF3.md).
// --update=euler --schedule=karras is AlphaFold 3's own sampler, for an oracle comparison.
struct DiffusionOptions {
  bool geometric = true, exponential = true, churn = true;
  bool multistep = false;      // exponential with DPM-Solver++ 2M's extrapolation from the previous prediction
  double multistepBelow = 1e30;  // ...only at steps whose noise level (A) is below this; plain exponential above
  double splitAt = 0; int splitAbove = 0;  // geometric in two segments: splitAbove steps down to splitAt (A), the rest below
  double stepScale = 0;        // --step-scale=S: the step's scale (0: the model's own - AF3's 1.5, chai-1's 2)
  bool scheduleGiven = false;  // --schedule= said (chai-1's default schedule is its own, not the geometric one)
  bool given = false;          // a flag set one
  int maxParallelSamples = 0;  // optional per-GPU diffusion cap, independent of sampler settings
  // 🔴 MOTIF INPAINTING ON THE ANSWER (--motif=<file>, 2026-10-30): each step's denoised estimate has the listed atoms
  // replaced by their target coordinates, the target rigidly fitted onto the estimate's own atoms first (so the motif
  // keeps its internal geometry and the fold chooses where it sits); the noisy walk then steps toward that. Lines of
  // the file are "<token> <atom name> <x> <y> <z>", resolved to dense slots by the caller (motifSlots/motifXyz).
  // --motif-until=<A>: only while the step's noise level is above A, so the last steps are the model's own
  std::string motifFile; double motifUntil = 0;
  std::vector<int> motifSlots; std::vector<float> motifXyz;
};
// a DiffusionOptions flag, read into `o`: 1 taken, 0 not one of these, -1 refused (its value named on stderr) - the
// caller fails the fold, or on a server the job, never the process
inline int diffusionFlag(const char* f, DiffusionOptions& o) {
  if (!strncmp(f, "--max-parallel-samples=", 23)) {
    const char* end = f + strlen(f);
    int count = 0;
    const auto parsed = std::from_chars(f + 23, end, count);
    if (parsed.ec != std::errc{} || parsed.ptr != end || count <= 0) {
      fprintf(stderr, "--max-parallel-samples requires a positive integer\n"); return -1;
    }
    o.maxParallelSamples = count;
    return 1;
  }
  bool bad = false;
  auto value = [&](const char* name, const char* a, const char* b, bool& set) {
    const size_t n = strlen(name);
    if (strncmp(f, name, n)) return false;
    if (!strcmp(f + n, a)) set = false; else if (!strcmp(f + n, b)) set = true;
    else { fprintf(stderr, "%s takes %s or %s, not %s\n", name, a, b, f + n); bad = true; }
    return true;
  };
  if (!strcmp(f, "--update=multistep")) { o.exponential = o.multistep = true; o.given = true; return 1; }
  if (value("--schedule=", "karras", "geometric", o.geometric)) {
    if (bad) return -1;
    o.scheduleGiven = o.given = true; return 1;
  }
  if (value("--update=", "euler", "exponential", o.exponential)) {
    if (bad) return -1;
    o.multistep = false; o.given = true; return 1;
  }
  if (!strcmp(f, "--no-churn")) { o.churn = false; o.given = true; return 1; }
  if (!strncmp(f, "--step-scale=", 13)) {
    double s = 0;
    if (!lf::doubleFlag("--step-scale", f + 13, s, 0)) return -1;
    if (s <= 0) { fprintf(stderr, "--step-scale takes a positive number, not %s\n", f + 13); return -1; }
    o.stepScale = s; o.given = true; return 1;
  }
  if (!strncmp(f, "--motif=", 8)) { o.motifFile = f + 8; return 1; }
  if (!strncmp(f, "--motif-until=", 14)) { if (!lf::doubleFlag("--motif-until", f + 14, o.motifUntil, 0)) return -1; return 1; }
  if (!strncmp(f, "--multistep-below=", 18)) { if (!lf::doubleFlag("--multistep-below", f + 18, o.multistepBelow, 0)) return -1; o.given = true; return 1; }
  if (!strncmp(f, "--schedule-split=", 17)) {
    const char* colon = strchr(f + 17, ':');
    if (!colon) { fprintf(stderr, "--schedule-split=<A>:<steps above>, not %s\n", f + 17); return -1; }
    // sscanf took whatever its conversions would swallow: "nan:5" and "inf:5" passed the splitAt <= 0
    // test (no comparison with a NaN is true, and inf is positive), "0x10:5" became 16, and "3:1e2"
    // became 1 step above rather than 100, since %d stops at the 'e' and still counts as converted
    const std::string at(f + 17, (size_t)(colon - (f + 17)));
    double splitAt = 0;
    int splitAbove = 0;
    if (!lf::doubleFlag("--schedule-split", at.c_str(), splitAt, 0)) return -1;
    if (splitAt <= 0) {
      fprintf(stderr, "--schedule-split takes a level above 0, not %s\n", at.c_str());
      return -1;
    }
    if (!lf::intFlag("--schedule-split", colon + 1, splitAbove, 1)) return -1;
    o.splitAt = splitAt; o.splitAbove = splitAbove; o.geometric = true; o.given = true; return 1;
  }
  return 0;
}
#ifndef LF_ALGO_SPLIT_TAIL
#define LF_ALGO_SPLIT_TAIL 0
#endif
#if LF_ALGO_SPLIT_TAIL != 0 && LF_ALGO_SPLIT_TAIL != 1
#error "LF_ALGO_SPLIT_TAIL must be 0 or 1"
#endif
// Check per-job sampler options against the loaded model's dialect; prints to stderr and returns false on error
// so a resident server (--serve) fails the job instead of terminating the process.
inline bool validateDiffusionOptions(const DiffusionOptions& opt, int steps) {
  if (M.flag("trunk.dialect.chaiSampler")) {
    if (opt.multistep || opt.splitAt > 0) {
      fprintf(stderr, "chai-1's sampler takes --schedule, --update, --no-churn and --step-scale, not --update=multistep or --schedule-split\n");
      return false;
    }
    return true;
  }
  const int tail = M.has("trunk.dialect.sampler.scheduleTail") ? (int)M.meta("trunk.dialect.sampler.scheduleTail") : 0;
  if (opt.splitAt > 0) {
#if LF_ALGO_SPLIT_TAIL
    if (tail < 0 || tail > 3) {
      fprintf(stderr, "this model's schedule ends its own way (scheduleTail %d): --schedule-split supports "
                      "scheduleTail 0..3\n", tail);
      return false;
    }
    const int lastIdx = tail == 1 ? steps - 1 : steps;
    if (opt.splitAbove < 1 || opt.splitAbove >= lastIdx) {
      fprintf(stderr, "--schedule-split: %d steps above, of %d (tail %d, last %d)\n",
              opt.splitAbove, steps, tail, lastIdx);
      return false;
    }
#else
    if (opt.splitAbove >= steps) {
      fprintf(stderr, "--schedule-split: %d steps above, of %d\n", opt.splitAbove, steps);
      return false;
    }
    if (tail != 0) {
      fprintf(stderr, "this model's schedule ends its own way (scheduleTail %d): --schedule-split counts AlphaFold 3's "
                      "endpoints\n", tail);
      return false;
    }
#endif
  }
  return true;
}
