#!/usr/bin/env python3
"""A gate's own cases run twice - once with the card to themselves, once with most of it held by another
process - and the two sets of scores compared case by case.

    python3 dev/tools/af3/gate_room_parity.py [--leave=<GiB>] [--gate=<path>] [--only=<cases>]
                                              [--tol-plddt=<x>] [--tol-ptm=<x>] [--tol-rmsd=<x>]
                                              [--cudart=<soname>] [--save=<json>]

The fold's memory levers (af3/src/common.cuh, `lever` and `roomFor`) choose a whole form or its chunks by asking
how much of the card is free AT THAT MOMENT, so the same input on the same card takes different paths depending on
what else is resident - a second process, or a resident server still holding an earlier job's high-water. Those are
memory-for-speed choices and are not meant to be memory-for-accuracy ones: the scores a case gets should not move
when the card is short. This compares them, which no per-process gate can do, because a gate that has the card to
itself only ever exercises the whole forms.

Measured this way on an RTX 6000 Ada (48 GB), CUDA 12.6, on the 19 scored cases of af3/gate.py with ~6 GB free
instead of 49.2: 18 identical to the digit in pLDDT, pTM and RMSD, and protenix2-5caj-msa moved +0.01 pLDDT,
+0.0002 pTM and +0.016 A RMSD - far inside the gate's own tolerance, which passed the case either way. This is one card. Other cards can exceed those tolerances.
This tool compares the three printed scores independently of the gate baseline. Exit 1 means a score moved
past tolerance or --require-all lost a case. Exit 2 means no reliable comparison could be made.

The memory is held by this process through libcudart (no torch, no build): --leave=<GiB> allocates all but that
much, so the squeezed run sees what a short card sees. The gate itself is run unchanged, as a subprocess, and
--only is passed through to it.
"""
import argparse
import ctypes
import json
import math
import re
import subprocess
import sys

CUDART_SONAMES = ("libcudart.so.12", "libcudart.so.13", "libcudart.so.11.0", "libcudart.so")

# "openbind0-6mrr   RMSD 1.689 A  pLDDT  83.59  pTM 0.7917    300.0 ms  ok (baseline {...})", with RMSD "-" when
# the case has no crystal, and any number of named extra scores (ligand, nucleic, log10 IC50, p) before the time.
CASE = re.compile(
    r"^(?P<name>\S+)\s+RMSD\s+(?P<rmsd>-|[\d.]+)\s*A?\s+"
    r"pLDDT\s+(?P<plddt>[\d.]+)\s+pTM\s+(?P<ptm>[\d.]+)\s+(?P<rest>.*)$"
)
FAILED = re.compile(r"^(?P<name>\S+)\s+FAILED:\s*(?P<reason>.*)")
VERDICT = re.compile(r"\b(ok|MOVED|NEW|recorded)\b")
CAPACITY = re.compile(r"\b(?:do(?:es)? not fit this card|out of memory|cudaErrorMemoryAllocation)\b", re.I)
DIGITS = {"plddt": 2, "ptm": 4, "rmsd": 3}  # af3/gate.py compares at its printed precision.


def parse_gate(text):
    """Every scored case a gate printed -> {name: {plddt, ptm, rmsd, verdict}}. Cases that did not run are kept
    with verdict "FAILED" and no scores, so the two runs can be compared on which cases scored at all."""
    out = {}
    for line in text.splitlines():
        m = CASE.match(line)
        failure = FAILED.match(line)
        match = m or failure
        if match and match.group("name") in out:
            raise ValueError(f"duplicate gate case: {line}")
        if m:
            v = VERDICT.search(m.group("rest"))
            if not v:
                raise ValueError(f"missing verdict: {line}")
            out[m.group("name")] = {
                "plddt": float(m.group("plddt")),
                "ptm": float(m.group("ptm")),
                "rmsd": None if m.group("rmsd") == "-" else float(m.group("rmsd")),
                "verdict": v.group(1),
            }
            scores = out[m.group("name")]
            if any(scores[k] is not None and not math.isfinite(scores[k]) for k in DIGITS):
                raise ValueError(f"invalid gate score: {line}")
        elif failure:
            out[failure.group("name")] = {"plddt": None, "ptm": None, "rmsd": None,
                                          "verdict": "FAILED", "reason": failure.group("reason")}
        elif re.match(r"^\S+\s+RMSD\s", line):
            raise ValueError(f"malformed gate result: {line}")
    return out


def compare(free, squeezed, tol):
    """(moved, unfit, noticed), each worst first. `moved` is past the tolerance: a short-of-room path answered
    differently, which is what this tool is for. `noticed` moved at all and is only printed, since those paths are
    not bit-exact. `unfit` is a case one run scored and the other did not - usually the squeeze pushing it past
    what the card can hold, which is a capacity limit rather than a wrong answer, so main() only reports it unless
    --require-all says every case must still fit."""
    moved, unfit, noticed = [], [], []
    for name, a in free.items():
        b = squeezed.get(name)
        if b is None:
            unfit.append((name, "absent from the squeezed run"))
            continue
        if (a["plddt"] is None) != (b["plddt"] is None):
            unfit.append((name, f"scored in one run only ({a['verdict']} vs {b['verdict']})"))
            continue
        if a["plddt"] is None:
            continue
        deltas, small = {}, {}
        for field in ("plddt", "ptm", "rmsd"):
            x, y = a[field], b[field]
            if x is None or y is None:
                if x is not y:
                    unfit.append((name, f"{field} in one run only"))
                continue
            d = round(abs(x - y), DIGITS[field])
            if d > tol[field]:
                deltas[field] = (x, y, d)
            elif d > 0:
                small[field] = (x, y, d)
        if deltas:
            moved.append((name, deltas))
        elif small:
            noticed.append((name, small))
    for name in squeezed:
        if name not in free:
            unfit.append((name, "absent from the free run"))
    for group in (moved, noticed):
        group.sort(key=lambda m: max(d[2] for d in m[1].values()), reverse=True)
    return moved, unfit, noticed


class Ballast:
    """Hold device memory in this process while the second gate runs."""

    def __init__(self, soname=None):
        names = (soname,) if soname else CUDART_SONAMES
        self.lib = None
        for n in names:
            try:
                self.lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        if self.lib is None:
            raise RuntimeError(f"no CUDA runtime found (tried {', '.join(names)}); pass --cudart=<soname>")
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.ptr = None

    def close(self):
        if self.ptr is not None:
            if self.lib.cudaFree(self.ptr) != 0:
                raise RuntimeError("could not release the held memory")
            self.ptr = None

    def mem_info(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        if self.lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) != 0:
            raise RuntimeError("cudaMemGetInfo failed (is a GPU visible to this process?)")
        return free.value, total.value

    def hold_all_but(self, leave_bytes):
        """Allocate everything above `leave_bytes`, halving the request until one succeeds. Returns the bytes held
        and the free memory the next process will see."""
        free, _ = self.mem_info()
        want = free - leave_bytes
        if want <= 0:
            return 0, free
        p = ctypes.c_void_p()
        while want > (1 << 20):
            rc = self.lib.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(want))
            if rc == 0:
                self.ptr = p
                return want, self.mem_info()[0]
            if rc != 2:  # Only cudaErrorMemoryAllocation is a reason to try less.
                raise RuntimeError(f"cudaMalloc failed with error {rc}")
            want //= 2
        raise RuntimeError("could not hold any device memory")


def run_gate(gate, only, env=None):
    cmd = [sys.executable, gate] + ([f"--only={only}"] if only else [])
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def read_gate(result, label):
    # af3/gate.py exits 1 both for MOVED rows and for cases declined by the
    # planner. Check its final count so a crash or a non-score check cannot hide.
    rows = parse_gate(result.stdout)
    failed = sum(row["verdict"] in ("MOVED", "FAILED") for row in rows.values())
    footer = re.search(r"^(\d+) case\(s\) failed\s*\Z", result.stdout, re.M)
    complete = (result.returncode == 0 and not failed and not footer) or (
        result.returncode == 1 and footer and failed > 0 and int(footer[1]) == failed)
    if not complete or not rows:
        tail = "\n".join((result.stdout + "\n" + (result.stderr or "")).strip().splitlines()[-5:])
        raise ValueError(f"{label} gate incomplete (exit {result.returncode}), nothing to compare\n{tail}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--leave", type=float, default=6.0, help="GiB requested free for the squeezed run (default 6)")
    ap.add_argument("--gate", default="af3/gate.py")
    ap.add_argument("--only", default="")
    ap.add_argument("--tol-plddt", type=float, default=0.05)
    ap.add_argument("--tol-ptm", type=float, default=0.001)
    ap.add_argument("--tol-rmsd", type=float, default=0.05)
    ap.add_argument("--cudart", default=None)
    ap.add_argument("--save", default=None, help="write both runs' parsed scores to this JSON")
    ap.add_argument("--require-all", action="store_true",
                    help="also fail when a case the free run scored no longer fits (default: report it)")
    a = ap.parse_args(argv)
    tol = {"plddt": a.tol_plddt, "ptm": a.tol_ptm, "rmsd": a.tol_rmsd}

    if not math.isfinite(a.leave) or a.leave <= 0:
        ap.error("--leave must be a positive, finite size in GiB")
    if any(not math.isfinite(t) or t < 0 for t in tol.values()):
        ap.error("tolerances must be finite and nonnegative")

    try:
        print(f"the card to itself: {a.gate}", flush=True)
        free_run = read_gate(run_gate(a.gate, a.only), "free")
        scored = sum(row["plddt"] is not None for row in free_run.values())
        print(f"  {scored} scored, {len(free_run) - scored} did not run", flush=True)
        if not scored:
            raise ValueError("no case scored with the card free, nothing to compare")

        ballast = Ballast(a.cudart)
        try:
            held, left = ballast.hold_all_but(int(a.leave * (1 << 30)))
            if not held:
                raise ValueError("no memory held, reduce --leave to compare two memory conditions")
            print(f"holding {held / 1e9:.2f} GB, {left / 1e9:.2f} GB left for the gate "
                  f"({left / (1 << 30):.2f} GiB, requested {a.leave:g} GiB)", flush=True)
            squeezed = run_gate(a.gate, a.only)
        finally:
            ballast.close()
        squeezed_run = read_gate(squeezed, "squeezed")
    except (OSError, RuntimeError, ValueError, OverflowError) as e:
        print(e, file=sys.stderr)
        return 2

    if a.save:
        with open(a.save, "w") as f:
            json.dump({"free": free_run, "squeezed": squeezed_run, "left_bytes": left,
                       "held_bytes": held, "requested_gib": a.leave, "tolerances": tol}, f, indent=1, sort_keys=True)

    moved, unmatched, noticed = compare(free_run, squeezed_run, tol)
    unfit, problems = [], []
    for name, why in unmatched:
        before, after = free_run.get(name), squeezed_run.get(name)
        reason = (after or {}).get("reason", "")
        if before and before["plddt"] is not None and CAPACITY.search(reason):
            unfit.append((name, reason))
        else:
            problems.append((name, reason or why))
    for name in sorted(free_run.keys() & squeezed_run.keys()):
        before, after = free_run[name], squeezed_run[name]
        if before["plddt"] is None and after["plddt"] is None:
            if before["reason"] != after["reason"]:
                problems.append((name, f"failure changed from {before['reason']} to {after['reason']}"))
            else:
                print(f"  unscored in both runs: {name}: {before['reason']}")
    paired = sum(free_run[name]["plddt"] is not None and squeezed_run[name]["plddt"] is not None
                 for name in free_run.keys() & squeezed_run.keys())

    def line(name, deltas):
        return f"{name}: " + "  ".join(f"{f} {x:g} -> {y:g} (absolute change {d:g})" for f, (x, y, d) in sorted(deltas.items()))

    for name, deltas in noticed:
        print("  moved within tolerance: " + line(name, deltas))
    for name, why in unfit:
        print(f"  did not fit: {name}: {why}", file=sys.stderr if a.require_all else sys.stdout)
    for name, deltas in moved:
        print(line(name, deltas), file=sys.stderr)
    for name, why in problems:
        print(f"  incomplete comparison: {name}: {why}", file=sys.stderr)
    if not paired or problems:
        print(f"{paired} comparable cases, parity not established", file=sys.stderr)
        return 2
    if moved or (unfit and a.require_all):
        print(f"{len(moved)} case(s) answered differently and {len(unfit)} no longer fit when the card was short",
              file=sys.stderr)
        return 1
    print(f"{paired} cases held their scores with {left / 1e9:.2f} GB free as with the card to "
          f"themselves ({len(noticed)} moved within tolerance, {len(unfit)} no longer fit)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
