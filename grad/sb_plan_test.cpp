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

  // A shared cost carried over from a larger input, against a step where every chunk was one width. After a fit at
  // 640 tokens the shared cost is 6.7657 GiB; inherited at 512 it is scaled by atoms to 5.41256, which is above the
  // 5.0181 peak a width-8 replay chunk reaches there. Charging the difference to the samples floors at a byte a
  // sample, and a sample that costs a byte lets the planner take every one of them at once.
  {
    const double GiB = 1073741824.0;   // the planner counts bytes, and the old floor was a byte a sample
    const double inherited = 5.41256 * GiB, mostArena = 5.0181 * GiB, mostWithPool = 6.2680 * GiB;
    const SbSplit bad = sbSplitOneWidth(mostArena, inherited, 8);
    check("one_width_drops_the_split", bad.shared == 0.0 ? 1 : 0, 1);
    check("one_width_charges_the_peak", (long)(bad.per / GiB * 10000), (long)(mostArena / 8 / GiB * 10000));
    check("one_width_never_a_byte", bad.per > 1.0 ? 1 : 0, 1);
    // where the split does hold, nothing changes
    const SbSplit good = sbSplitOneWidth(mostWithPool, inherited, 8);
    check("one_width_keeps_the_split", (long)(good.shared / GiB * 10000), (long)(inherited / GiB * 10000));
    check("one_width_per_from_split", (long)(good.per / GiB * 10000), (long)((mostWithPool - inherited) / 8 / GiB * 10000));
  }

  // The guard only runs where every chunk in the step was one width, so the inequality above is necessary and not
  // sufficient. Carrying the 4090's measured 640 endpoints to a 512-token step, with the bound set by one 4-wide
  // chunk at 640: a tight step plans six equal chunks and reaches it, while the room that card actually had plans
  // a first width that cannot divide what is left, so the step refits from two widths and never reaches it.
  {
    const double GiB = 1073741824.0;
    const int A640 = 15360, A512 = 12288, samples = 48;
    const double per = 0.0853 * GiB * A512 / A640, inherited = 8.3595 * GiB * A512 / A640;
    const int cap = sbCapWidth((double)4 * A640, A512);
    check("carried_cap_is_ten", cap, 10);
    auto widthAt = [&](double roomGiB) {
      const double room = roomGiB * GiB;
      const double free = room > inherited ? room - inherited : 0.0;
      return sbEven(samples, std::min(sbFitIn((size_t)free, (size_t)per, samples), cap));
    };
    check("tight_room_plans_eight", widthAt(7.25), 8);
    check("tight_room_plans_eight_again", widthAt(7.33), 8);
    check("eight_divides_fortyeight", samples % widthAt(7.25), 0);      // one width throughout: the guard runs
    check("measured_room_plans_ten", widthAt(10.509), 10);
    check("ten_does_not_divide_fortyeight", samples % widthAt(10.509) == 0 ? 1 : 0, 0);   // mixed: it does not
    // and where it does run, the carried cost is above the width-8 peak, so the split is dropped
    const SbSplit sp = sbSplitOneWidth(6.2680 * GiB, inherited, 8);
    check("carried_cost_drops_split", sp.shared == 0.0 ? 1 : 0, 1);
    check("carried_cost_charges_peak", (long)(sp.per / GiB * 10000), (long)(6.2680 / 8 * 10000));
  }

  // CODEX's forced-keep fix (a711f4bf) and the width bound meet at the same call site, and the caller-level cases
  // above hold keepDiff false, so they do not cover the two together. The width the planner takes is the smaller of
  // the two, and each has to be able to decide it.
  {
    const int nN = 5, nKnone = 0, nKwide = 20, bound = 10;
    auto plan = [&](bool keep, double keptPer, int nK) {
      return std::min(sbFitWidth(keep, keptPer, nK, nN), bound);
    };
    // A kept sample that does not fit: one sample, and no bound can widen it back to the replay estimate.
    check("forced_keep_no_fit_is_one", sbFitWidth(true, 0.5, nKnone, nN), 1);
    check("forced_keep_no_fit_survives_bound", plan(true, 0.5, nKnone), 1);
    // A kept fit wider than the bound: keeping decides the mode, the bound still decides the width.
    check("forced_keep_wide_fit", sbFitWidth(true, 0.5, nKwide, nN), nKwide);
    check("forced_keep_wide_fit_bounded", plan(true, 0.5, nKwide), bound);
    // Keeping asked for but nothing kept measured yet: the replay estimate stands, and the bound applies to it.
    check("keep_without_measurement_uses_replay", sbFitWidth(true, 0.0, nKnone, nN), nN);
    check("keep_without_measurement_bounded", plan(true, 0.0, nKnone), nN);
    // Recompute: unchanged whatever was measured.
    check("recompute_uses_replay", sbFitWidth(false, 0.5, nKwide, nN), nN);
  }

  // sbScaled carries the kept cost by the atom ratio. That it is the right ratio is measured, not assumed: on an
  // RTX 4090 with OpenBind-0 the diffusion saves are a fixed allocation per atom per sample -- five chunks over
  // crops 256..512 and widths 4..24 give 62088 B an atom with a spread of 1.5 B, 0.002%. So a cost measured at one
  // crop has to reproduce the cost measured at another through this function, in both directions. The numbers are
  // the measured kept bytes of a 4-wide chunk at each crop; the constant itself is model-specific and is not
  // asserted here, only the scaling that makes it one.
  {
    auto near = [](double a, double b) { return (a > b ? a - b : b - a) <= 2e-4 ? 1 : 0; };
    const double k256 = 1.4211 / 4, k384 = 2.1316 / 4, k512 = 2.8422 / 4;   // GiB a sample
    const size_t a256 = 256 * 24, a384 = 384 * 24, a512 = 512 * 24;
    check("kept_scales_up_256_to_384", near(sbScaled(k256, a256, a384), k384), 1);
    check("kept_scales_up_256_to_512", near(sbScaled(k256, a256, a512), k512), 1);
    check("kept_scales_down_512_to_384", near(sbScaled(k512, a512, a384), k384), 1);
    check("kept_scales_down_512_to_256", near(sbScaled(k512, a512, a256), k256), 1);
    // and the failure this guards: carrying the cost without scaling it misses by the atom ratio
    check("unscaled_512_misses_at_256", near(k512, k256), 0);
  }

  // Edges: nothing to keep, and a fit that cannot hold even one sample.
  check("keep_none", sbKeepWins(48, 0, 48, chunkMs, replayMs) ? 1 : 0, 0);
  check("fit_floor_is_one", sbFitIn(1, 1 << 30, 48), 1);
  check("even_all_at_once", sbEven(48, 48), 48);

  if (ok) std::printf("sb_plan_test: all checks passed\n");
  return ok ? 0 : 1;
}
