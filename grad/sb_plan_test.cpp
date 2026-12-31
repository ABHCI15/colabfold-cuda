#include <cstdio>
#include "sb_plan.h"

// The sizing decisions --sample-batch=auto makes, at the two places they went wrong on a 24 GiB card:
// a width committed to far outside the widths that were measured, and a kept cost scaled from the wrong size.
int main() {
  using namespace grad;
  bool ok = true;
  auto check = [&](const char* name, long got, long want) {
    if (got == want) return;
    std::fprintf(stderr, "FAIL sb_plan_test (%s): got=%ld want=%ld\n", name, got, want);
    ok = false;
  };

  // The RTX 4090 at 512 tokens: the fit was taken over widths 4..10 and asked for 48, which needs about 12.26 GiB
  // against 10.509 of room. Twice the widest width that ran is the bound, and even() balances the rest into it.
  const size_t A = 12288;                     // 512 tokens, 24 atoms a token
  check("4090_512_uncapped_fit", sbFitIn((size_t)(10.509 * 1073741824), (size_t)(0.0998 * 1073741824), 48), 48);
  check("4090_512_cap_from_width_10", sbCapWidth(10.0 * A, A), 20);
  check("4090_512_planned_width", sbEven(48, 20), 16);
  // Having run 16, the bound doubles and the planner may reach 32; the fit, not the bound, then chooses 24.
  check("4090_512_cap_after_16", sbCapWidth(16.0 * A, A), 32);
  check("4090_512_second_width", sbEven(48, 24), 24);
  // 256 tokens, where nothing was ever wrong: the fit stays inside the bound, so the plan does not change.
  check("4090_256_cap_inactive", sbEven(48, 16), 16);

  // A width that fitted at one input size does not licence it at a larger one: the bound is the work, not the count.
  check("cap_same_size", sbCapWidth(24.0 * A, A), 48);
  check("cap_input_doubled", sbCapWidth(24.0 * A, 2 * A), 24);
  check("cap_input_quartered", sbCapWidth(24.0 * A, A / 4), 192);
  check("cap_nothing_measured", sbCapWidth(0.0, A), 0);

  // KITE's case. per=3 and keptPer=4 MiB are measured at size A; a replay-only step then advances the step size to
  // 2A, so a kept term scaled by the last step's size is still 4 when it should be 8. 48 samples, 30 ms a chunk,
  // 1 ms a sample to replay. At 288 MiB replay fits 48 and keeping fits 20, so replay wins and the width is 48 -
  // which is what leaves the bound inactive at the next step, because 48 samples did run, under replay.
  const double chunkMs = 30.0, replayMs = 1.0;
  const int nN288 = sbFitIn(288, 6, 48), nK288 = sbFitIn(288, 6 + 8, 48);
  check("kite_288_replay_fits", nN288, 48);
  check("kite_288_keep_fits", nK288, 20);
  check("kite_288_replay_wins", sbKeepWins(48, nK288, nN288, chunkMs, replayMs) ? 1 : 0, 0);

  // At 480 MiB the kept term decides the width. Stale, it says 48 samples fit; at its own size it says 34, which
  // even() balances to 24. 48 under keeping would need 48 * (6 + 8) = 672 MiB, and the step has 480.
  const double keptPerAtA = 4.0;
  check("kept_stale_scale", (long)sbScaled(keptPerAtA, 2 * A, 2 * A), 4);   // scaled from the step's size: unchanged
  check("kept_own_size_scale", (long)sbScaled(keptPerAtA, A, 2 * A), 8);    // scaled from the size it was measured at
  const int nN480 = sbFitIn(480, 6, 48);
  const int nKstale = sbFitIn(480, 6 + (size_t)sbScaled(keptPerAtA, 2 * A, 2 * A), 48);
  const int nKfixed = sbFitIn(480, 6 + (size_t)sbScaled(keptPerAtA, A, 2 * A), 48);
  check("kite_480_stale_keep_fits", nKstale, 48);
  check("kite_480_fixed_keep_fits", nKfixed, 34);
  check("kite_480_stale_width", sbEven(48, nKstale), 48);
  check("kite_480_fixed_width", sbEven(48, nKfixed), 24);
  check("kite_480_both_keep", (sbKeepWins(48, nKstale, nN480, chunkMs, replayMs) &&
                               sbKeepWins(48, nKfixed, nN480, chunkMs, replayMs)) ? 1 : 0, 1);

  // Edges: nothing to keep, and a fit that cannot hold even one sample.
  check("keep_none", sbKeepWins(48, 0, 48, chunkMs, replayMs) ? 1 : 0, 0);
  check("fit_floor_is_one", sbFitIn(1, 1 << 30, 48), 1);
  check("even_all_at_once", sbEven(48, 48), 48);

  if (ok) std::printf("sb_plan_test: all checks passed\n");
  return ok ? 0 : 1;
}
