"""Designability of cf-rfd4p's designs, FP8 pair transition on against off: each arm generates N designs a length (one
process, --designs=N, the same seeds), every design's own sequence is refolded by a resident cf-ef2 (ESMFold2-Fast on
ESM-C 6B, 200 scheduled steps), and the design is scored against its refold - CA RMSD after superposition (scRMSD),
designable at < 2 A - with the refold's pLDDT.

    python3 dev/tools/rfd4p/designability.py <out dir> <L:N,L:N,...> [seed] [--arm-flag=<flag>] [--weights=<dir>]
                                         [--ef2-trunk=<dir>] [--ef2-tower=<dir>]

The arms: --arm-flag= names the flag the "off" arm adds (default --no-fp8, every FP8 form off: the pair transition and
whatever else the card takes in FP8). Bundles, each a flag: --weights= (~/.cache/localfold/af3am-rfd4p),
--ef2-trunk= (~/.cache/localfold/af3am-esmfold2_fast), --ef2-tower= (~/.cache/localfold/af3am-esmc) - af3-any-model's
blobs, which `cpp/featurise/fetch-weights ef2-fast` fetches. Needs numpy, and cf-rfd4p and cf-ef2 built (bash build.sh rfd4p ef2).
Written on the DGX Spark (2026-11-13); see dev/rfd4p-fp8-handoff.md.
"""
import argparse, math, os, shutil, subprocess, sys, time
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CACHE = os.path.expanduser("~/.cache/localfold")
THREE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K",
             MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def cas(path):
    seq, xyz, bf = [], [], []
    seen = set()
    seen_model = False
    with open(path) as f:
        for lineno, l in enumerate(f, 1):
            raw = l.rstrip("\r\n")
            if raw.startswith("ENDMDL"):
                break
            if raw.startswith("MODEL") and (len(raw) == 5 or raw[5].isspace()):
                if seen_model:
                    break
                seen_model = True
                continue
            if not (raw.startswith("ATOM") and raw[12:16].strip() == "CA"):
                continue
            if len(raw) < 66:
                raise ValueError(f"truncated ATOM CA record on line {lineno} of {path}: got {len(raw)} columns, need 66")
            res_key = raw[21:27]
            if res_key in seen:
                continue
            seen.add(res_key)
            try:
                x, y, z = float(raw[30:38]), float(raw[38:46]), float(raw[46:54])
                b = float(raw[60:66])
            except ValueError as exc:
                raise ValueError(f"invalid CA numeric field on line {lineno} of {path}") from exc
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError(f"non-finite CA coordinates on line {lineno} of {path}")
            if not math.isfinite(b):
                raise ValueError(f"non-finite CA B-factor on line {lineno} of {path}")
            seq.append(THREE.get(raw[17:20], "X"))
            xyz.append([x, y, z])
            bf.append(b)
    return "".join(seq), np.array(xyz, dtype=float), np.array(bf, dtype=float)


def rmsd(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 2 or a.shape != b.shape or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"cannot compute RMSD on mismatched or empty arrays ({a.shape} vs {b.shape})")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite coordinates")
    a = a - a.mean(0); b = b - b.mean(0)
    with np.errstate(over="ignore", invalid="ignore"):
        cov = a.T @ b
    if not np.isfinite(cov).all():
        raise ValueError("non-finite RMSD")
    u, s, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    with np.errstate(over="ignore", invalid="ignore"):
        msd = float(((a * a).sum() + (b * b).sum() - 2 * s.sum()) / len(a))
    if not np.isfinite(msd):
        raise ValueError("non-finite RMSD")
    return float(np.sqrt(max(0.0, msd)))


def parse_spec(raw):
    spec = []
    seen = set()
    for item in raw.split(","):
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid spec entry {item!r}: expected L:N")
        try:
            L, N = int(parts[0]), int(parts[1])
        except ValueError:
            raise ValueError(f"invalid spec entry {item!r}: L and N must be integers") from None
        if L <= 0 or N <= 0:
            raise ValueError(f"invalid spec entry {item!r}: L and N must be > 0")
        if L in seen:
            raise ValueError(f"duplicate length {L} in spec {raw!r}")
        seen.add(L)
        spec.append((L, N))
    return spec


def _clean_stale_designs(out_dir, arm, L):
    prefix = f"{arm}-{L}"
    for entry in os.listdir(out_dir):
        if entry == f"{prefix}.pdb" or (entry.startswith(f"{prefix}_") and entry.endswith(".pdb")):
            os.remove(os.path.join(out_dir, entry))


def refold_designs(server_cmd, root, jobs, designs, cwd=REPO, startup_timeout=300):
    """Run all refold jobs on one resident cf-ef2 server, checking each .done exit code and always shutting down."""
    root = os.path.abspath(root)
    jobs = os.path.abspath(jobs)
    log_path = os.path.join(root, "server.log")
    with open(log_path, "w") as log:
        proc = subprocess.Popen(server_cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        started = False
        try:
            deadline = time.monotonic() + startup_timeout
            while True:
                with open(log_path) as lf:
                    if ": serving " in lf.read():
                        started = True
                        break
                if proc.poll() is not None:
                    with open(log_path) as lf:
                        raise RuntimeError(lf.read()[-800:])
                if time.monotonic() >= deadline:
                    with open(log_path) as lf:
                        raise RuntimeError(f"ef2 server did not start within {startup_timeout}s: {lf.read()[-800:]}")
                time.sleep(0.05)
            rows = []
            for i, (arm, L, f) in enumerate(designs):
                job = os.path.join(jobs, f"{i:04d}"); out = os.path.join(root, f"r{i}.pdb")
                with open(job + ".tmp", "w") as fh:
                    fh.write(f"{os.path.join(root, f'd{i}')}\n--out={out}\n--steps=200\n")
                os.rename(job + ".tmp", job + ".job")
                while not os.path.exists(job + ".done"):
                    if proc.poll() is not None:
                        with open(log_path) as lf:
                            raise RuntimeError("ef2 server died: " + lf.read()[-800:])
                    time.sleep(0.02)
                with open(job + ".done") as df:
                    raw = df.read().strip()
                try:
                    code = int(raw)
                except ValueError:
                    code = -1
                if code != 0 or not os.path.exists(out):
                    said = ""
                    if os.path.exists(job + ".log"):
                        with open(job + ".log") as jf:
                            said = jf.read().strip()[-400:]
                    raise RuntimeError(f"refold job {i:04d} failed (exit {code}, out exists={os.path.exists(out)}): {said}")
                try:
                    _, d, _ = cas(f)
                    _, r, b = cas(out)
                    sc = rmsd(d, r)
                    if b.size == 0 or not np.isfinite(b).all():
                        raise ValueError(f"missing or non-finite B-factors in {out}")
                    mean_b = float(b.mean())
                    if not math.isfinite(mean_b):
                        raise ValueError(f"non-finite mean B-factor in {out}")
                except ValueError as exc:
                    raise RuntimeError(f"refold job {i:04d} produced invalid PDB: {exc}") from exc
                rows.append((arm, L, sc, mean_b))
            return rows
        finally:
            if proc.poll() is None:
                if started:
                    quit_tmp = os.path.join(jobs, "~quit.tmp")
                    quit_job = os.path.join(jobs, "~quit.job")
                    try:
                        with open(quit_tmp, "w") as fh:
                            fh.write("quit\n")
                        os.rename(quit_tmp, quit_job)
                        proc.wait(60)
                    except (OSError, subprocess.TimeoutExpired):
                        proc.kill()
                        proc.wait()
                else:
                    proc.terminate()
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def main():
    parser = argparse.ArgumentParser(description="cf-rfd4p's designability, one switch on against off",
                                     allow_abbrev=False)
    parser.add_argument("out", help="the output directory")
    parser.add_argument("spec", help="L:N,L:N,... - N designs at each length L")
    parser.add_argument("seed", nargs="?", help="the designs' seed (cf-rfd4p --seed=)")
    parser.add_argument("--arm-flag", default="--no-fp8", help="the flag the off arm adds (default --no-fp8)")
    parser.add_argument("--weights", default=os.path.join(CACHE, "af3am-rfd4p"), help="af3-any-model's rfd4p weights")
    parser.add_argument("--ef2-trunk", default=os.path.join(CACHE, "af3am-esmfold2_fast"), help="the refolder's trunk blob")
    parser.add_argument("--ef2-tower", default=os.path.join(CACHE, "af3am-esmc"), help="the refolder's ESM-C blob")
    args = parser.parse_args()
    out_dir = os.path.abspath(os.path.expanduser(args.out))
    try:
        spec = parse_spec(args.spec)
    except ValueError as e:
        parser.error(str(e))
    seed = [f"--seed={args.seed}"] if args.seed is not None else []
    trunk = os.path.abspath(os.path.expanduser(args.ef2_trunk))
    tower = os.path.abspath(os.path.expanduser(args.ef2_tower))
    int8 = os.path.abspath(os.path.expanduser(args.weights))

    os.makedirs(out_dir, exist_ok=True)
    designs = []      # (arm, L, path)
    arm_flag = args.arm_flag.strip()     # (the flag the off arm adds)
    off_extra = [arm_flag] if arm_flag else []
    for arm, extra in (("off", off_extra), ("on", [])):
        for L, N in spec:
            job = os.path.join(out_dir, f"job-{L}.json")
            with open(job, "w") as fh:
                fh.write('{"contig":"a1:%d-%dP","nsteps":60,"recycleSchedule":"medium"}' % (L, L))
            _clean_stale_designs(out_dir, arm, L)
            base = os.path.join(out_dir, f"{arm}-{L}.pdb")
            t = time.time()
            p = subprocess.run([os.path.join(REPO, "cf-rfd4p"), f"--job={job}", "--weights=" + int8,
                                f"--out={base}", f"--designs={N}"] + seed + extra, cwd=REPO, capture_output=True, text=True)
            if p.returncode: sys.exit(p.stdout[-800:] + p.stderr[-800:])
            files = [base] + [base[:-4] + f"_{k}.pdb" for k in range(2, N + 1)]
            print(f"{arm} L={L}: {N} designs in {time.time() - t:.0f} s", flush=True)
            designs += [(arm, L, f) for f in files]

    # refold every design's sequence on one resident cf-ef2
    root = os.path.join(out_dir, "ef2"); shutil.rmtree(root, ignore_errors=True); jobs = os.path.join(root, "jobs"); os.makedirs(jobs)
    for i, (_, _, f) in enumerate(designs):
        seq = cas(f)[0]
        p = subprocess.run([os.path.join(REPO, "cpp", "featurise", "ef2-featurise"), f"{root}/d{i}", f"--weights={trunk}",
                            f"--sequence={seq}"], cwd=REPO, capture_output=True, text=True)
        if p.returncode: sys.exit(p.stderr[-500:])
    server_cmd = [os.path.join(REPO, "cf-ef2"), "-", f"--weights={trunk}", f"--esmc-weights={tower}",
                  "--warm=96,800", "--passes=21", f"--serve={jobs}"]
    try:
        rows = refold_designs(server_cmd, root, jobs, designs, cwd=REPO)
    except RuntimeError as e:
        sys.exit(str(e))

    # The pass rule is the handoff's, dev/rfd4p-fp8-handoff.md:114-115: "the designable count and median
    # scRMSD of 'on' are within noise of 'off'. At n=24, a gap of 2-3 designs is noise; a gap of 6 or more
    # is not."  Only the designable-count gap carries a number there, so only it is gated; the median gap is
    # printed but not gated, because "within noise" is left unquantified for the median.
    #   The 2 A in designable(<2A) is a per-design classification bound (handoff:50, this file's docstring),
    # NOT a run-level bar: the Spark's own passing runs were 21/24 and 14/16, and rfd4p.md:354 records 13/16,
    # so gating on "every design < 2 A", or on any designable rate above zero, would false-FAIL the reference
    # runs. The only absolute rule below is therefore the degenerate one - zero designable - which needs no
    # threshold at all. No designable-rate floor is documented anywhere in the repo; do not invent one.
    #   The bound is sourced at ONE sample count. dev/rfd4p-fp8-handoff.md:115 states it "at n=24" and
    # nowhere else, while `spec` is a positional argument (L:N,...) so n is whatever the operator types.
    # There is therefore no bounded set to extrapolate over, and an earlier revision of this file scaled the
    # bound linearly in n, which is both invented and strictest where the evidence is thinnest: the gap of two
    # counts fluctuates as sqrt(n), so a linear rule tightens in sigma as n falls. At n=16 - a size the repo
    # actually uses (dev/rfd4p-fp8-handoff.md:51 records 14/16, rfd4p.md:354 records 13/16) - it would fail an
    # identical pair of arms about one run in ten. A differently-shaped invention is no better, so this file
    # now judges only at the sourced n and reports every other case as unjudged.
    NOISE_GAP_AT_24 = 6          # sourced: dev/rfd4p-fp8-handoff.md:115, and at n=24 ONLY
    fails, notes, unjudged, cells = [], [], [], {}
    for L, _ in spec:
        for arm in ("off", "on"):
            r = [x for x in rows if x[0] == arm and x[1] == L]
            if not r:
                fails.append(f"L={L} {arm}: no refold rows, nothing was scored")
                continue
            sc = np.array([x[2] for x in r]); pl = np.array([x[3] for x in r])
            med, avg, plm = float(np.median(sc)), float(sc.mean()), float(pl.mean())
            good = int((sc < 2).sum())
            cells[(L, arm)] = (good, len(r), med)
            print(f"L={L} {arm_flag} {arm:3s}  n={len(r):2d}  scRMSD median {med:5.2f} mean {avg:5.2f}  designable(<2A) "
                  f"{good:2d}/{len(r)}  pLDDT mean {plm:5.1f}   each: " + " ".join(f"{v:.1f}" for v in sc))
            if not (math.isfinite(med) and math.isfinite(avg) and math.isfinite(plm)):
                fails.append(f"L={L} {arm}: non-finite summary (scRMSD median {med}, mean {avg}, pLDDT {plm})")
            if good == 0:
                fails.append(f"L={L} {arm}: 0/{len(r)} designs designable (no design reached scRMSD < 2 A)")
    for L, _ in spec:
        off, on = cells.get((L, "off")), cells.get((L, "on"))
        if off is None or on is None:
            continue                                   # an empty cell already failed above
        gap = abs(off[0] - on[0])
        if off[1] != on[1]:
            unjudged.append(f"L={L}: {off[1]} off designs against {on[1]} on, so the two designable counts are "
                            f"not comparable and nothing was judged at this length (off {off[0]}/{off[1]} "
                            f"median {off[2]:.2f}, on {on[0]}/{on[1]} median {on[2]:.2f})")
            continue
        n = off[1]
        if n != 24:
            unjudged.append(f"L={L} n={n}: the handoff states its noise bound at n=24 only "
                            f"(dev/rfd4p-fp8-handoff.md:115), so this length is not judged; designable gap "
                            f"{gap} (off {off[0]}, on {on[0]}), medians {off[2]:.2f} off against "
                            f"{on[2]:.2f} on. Re-run at n=24 to have it adjudicated here.")
            continue
        if gap >= NOISE_GAP_AT_24:
            fails.append(f"L={L} n={n}: designable gap {gap} (off {off[0]}, on {on[0]}) reaches the "
                         f"{NOISE_GAP_AT_24}-design noise bound; medians {off[2]:.2f} off against "
                         f"{on[2]:.2f} on")
        elif gap > NOISE_GAP_AT_24 // 2:
            notes.append(f"L={L} n={n}: designable gap {gap} is borderline (noise bound {NOISE_GAP_AT_24}); "
                         f"run a second seed and pool the two runs (dev/rfd4p-fp8-handoff.md:116)")
    for s in notes:
        print("NOTE " + s)
    for s in unjudged:
        print("NOT-JUDGED " + s)
    for s in fails:
        print("FAIL " + s)
    print("DESIGNABILITY-DONE")
    # Three terminal states, not two. "nothing was judged" must not read as "passed": at an unsourced n, and
    # with unequal arms, the comparison is impossible rather than satisfied, so neither 0 nor a FAIL is honest.
    if fails:
        print(f"{len(fails)} designability check(s) failed")
        sys.exit(1)
    if unjudged:
        print(f"{len(unjudged)} length(s) not judged; nothing here says the arms agree")
        sys.exit(2)
    print("designability within the handoff's bounds")
    sys.exit(0)


if __name__ == "__main__":
    main()
