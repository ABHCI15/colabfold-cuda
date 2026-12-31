#pragma once
#include <algorithm>
#include <cstddef>

// The arithmetic behind --sample-batch=auto's chunk sizing, apart from the device it runs on, so that it can be
// tested without one. train_core.cuh holds the measuring and the device's free memory; these are the decisions.
namespace grad {

// The samples of `per` bytes each that `rm` holds: at least one, which is a sample that must run whether it fits
// or not, and at most `most`, which is what is left to do.
inline int sbFitIn(size_t rm, size_t per, int most) {
  return (int)std::max<size_t>(1, std::min<size_t>(rm / std::max<size_t>(per, 1), (size_t)most));
}

// The chunks equal: as few as `fit` samples a chunk allows, then as even as they divide. A chunk's fixed cost and
// its narrower GEMMs made a 4 + 44 split slower than 24 + 24 at 512 tokens on the GH200.
inline int sbEven(int rest, int fit) {
  const int f = fit > 0 ? fit : 1;
  const int c = (rest + f - 1) / f;
  return c > 0 ? (rest + c - 1) / c : rest;
}

// The saves kept where the chunks that costs are cheaper than the replay they spare, both measured on this device.
// Before both are measured, kept only where that costs no extra chunk.
inline bool sbKeepWins(int rest, int nK, int nN, double chunkMs, double replayMs) {
  if (nK <= 0 || nN <= 0) return false;
  const int cK = (rest + nK - 1) / nK, cN = (rest + nN - 1) / nN;
  if (replayMs < 0 || chunkMs < 0) return cK <= cN;
  return (cK - cN) * chunkMs <= rest * replayMs;
}

// A cost measured at one input size, at another. The step's per-sample and shared costs are refitted every step and
// so are always at the last step's size, but a term written only when a kept chunk runs is not: scaling it by the
// last step's size leaves it short by whatever the input grew in between, because the steps that grew it replayed.
inline double sbScaled(double v, size_t measuredAtoms, size_t atoms) {
  return measuredAtoms && atoms ? v * (double)atoms / (double)measuredAtoms : v;
}

// The two costs where every chunk was one width: the split holds only while the shared cost is below the step's
// whole peak. A shared cost carried over from a larger input can exceed it, and charging what is left to the
// samples then floors at a byte a sample, which reads as a sample costing nothing and plans every one of them at
// once. Where the split cannot hold, drop it and charge the peak to the samples until two widths refit the two.
// The width a step would take before any bound. A forced keep still retains saves when a measured kept sample
// exceeds the budget (nK == 0), so it falls back to a single sample rather than to the wider replay-only estimate;
// the fix is CODEX's in a711f4bf and the behaviour here is exactly that line, extracted so it can be tested
// alongside the bound it shares a call site with.
inline int sbFitWidth(bool keepDiff, double keptPer, int nK, int nN) {
  return keepDiff && keptPer > 0 ? std::max(1, nK) : nN;
}

struct SbSplit { double shared, per; };
inline SbSplit sbSplitOneWidth(double most, double shared, int S) {
  if (S <= 0) return {shared, 1.0};
  if (shared >= most) return {0.0, most / S};
  return {shared, std::max(1.0, (most - shared) / S)};
}

// The widest chunk to commit to without having measured one: twice the work a chunk has actually done, in the
// samples that work is worth at this step's size. A fit is good inside the widths it was measured over and not
// outside them, and a width that fitted at one input size does not licence the same width at a larger one.
// Returns 0 where nothing has run yet, which is no bound: the first chunk has nothing to be measured against.
inline int sbCapWidth(double widestWork, size_t atoms) {
  if (widestWork <= 0 || !atoms) return 0;
  const double w = 2.0 * widestWork / (double)atoms;
  return w >= 1.0 ? (int)w : 1;
}

}  // namespace grad
