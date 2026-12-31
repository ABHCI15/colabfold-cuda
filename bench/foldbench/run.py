"""Fold a FoldBench subset with one AF3-family model: every target's input (msa.py) through ./cf-af3 at the
model's own run settings (--defaults: AlphaFold 3 10 recycles and 5 samples, and each other model its own), every seed
the input names (FoldBench's five), or only --seeds.

    python3 bench/foldbench/run.py --data=<dir> --subset=<subset.txt> --model=protenix2 --run=<dir> [--seeds=42]
           [--binary=./cf-af3] [-- <more cf-af3 flags>]

Writes <run>/pred/<pdb_id>/<pdb_id>.cif and its samples and JSONs, <run>/pred/<pdb_id>/fold.log, and
<run>/status.csv (a row a target: exit status, seconds, tokens). A run skips successful folds and retries the rest.
The status is "running" until the fold finishes, "binary-changed" if the executable changed, "timeout" on timeout and "empty" for exit 0 without a non-empty .cif.
<run>/run.json records the command, the binary's git commit and the GPU.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys
import time


def _to_text(x):
    if x is None:
        return ""
    return x.decode(errors="replace") if isinstance(x, bytes) else x


def _gpu():
    import ctypes

    # CUDA assigns ordinal zero after applying visibility and device order.
    # Query that device directly. A MIG instance shares its parent's PCI
    # address even when CUDA_VISIBLE_DEVICES is unset.
    try:
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        device = ctypes.c_int()
        if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0):
            return None
        name = ctypes.create_string_buffer(256)
        total = ctypes.c_size_t()
        if driver.cuDeviceGetName(name, len(name), device):
            return None
        if driver.cuDeviceTotalMem_v2(ctypes.pointer(total), device):
            return None
    except (OSError, AttributeError):
        return None
    return f"{name.value.decode(errors='replace')}, {total.value // (1024 * 1024)} MiB"


def _sh(repo, *c):
    try:
        r = subprocess.run(c, capture_output=True, text=True, cwd=repo)
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def binary_version(path):
    try:
        st = os.stat(path)
    except OSError as exc:
        sys.exit(str(exc))
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def failure_detail(log):
    lines = log.strip().splitlines()
    if not lines:
        return ""
    last = lines[-1]
    # The exporter prints the cause before signalling the waiting reader. Even its
    # failure marker can be lost when the temporary filesystem runs out of space.
    if "export failed" in last or "was removed before it was read" in last:
        for line in lines[:-1]:
            if line.lstrip().startswith("Error: "):
                return line.strip() + "  " + last
    return last


def has_output(out):
    return os.path.isfile(out) and os.path.getsize(out) > 0


def clear_stale_outputs(out_dir, pdb_id):
    # Only the generated sample patterns are globs. A run such as run[1] must never match run1.
    out_dir = glob.escape(os.fspath(out_dir))
    pdb_id = glob.escape(pdb_id)
    patterns = (
        f"{pdb_id}.cif",
        f"{pdb_id}_ranking_scores.csv",
        f"{pdb_id}_sample*.cif",
        f"{pdb_id}_seed*_sample*.cif",
        f"{pdb_id}_confidences.json",
        f"{pdb_id}_summary_confidences.json",
        f"{pdb_id}_*_confidences.json",
        f"{pdb_id}_*_summary_confidences.json",
    )
    for pat in patterns:
        for path in glob.glob(os.path.join(out_dir, pat)):
            if os.path.isfile(path):
                os.remove(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--binary", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cf-af3"))
    ap.add_argument("--seeds", default="", help="these seeds alone (comma-separated), not the input's five")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds a target may take")
    args, extra = ap.parse_known_args(argv)
    extra = [a for a in extra if a != "--"]

    binary = os.path.abspath(args.binary)
    repo = os.path.dirname(binary)
    with open(args.subset) as f:
        targets = list(dict.fromkeys(f.read().split()))
    if not targets:
        sys.exit(f"{args.subset}: no targets in it")
    with open(os.path.join(args.data, "manifest.csv"), newline="") as f:
        tokens = {r["pdb_id"]: int(r["tokens"]) for r in csv.DictReader(f)}
    missing = set(targets) - tokens.keys()
    if missing:
        sys.exit(f"{args.subset}: targets absent from manifest.csv: {sorted(missing)[:4]}")
    git_status = _sh(repo, "git", "status", "--porcelain", "--untracked-files=no")
    run_meta = {
        "model": args.model,
        "binary": binary,
        "commit": _sh(repo, "git", "rev-parse", "HEAD"),
        "dirty": None if git_status is None else bool(git_status),
        "gpu": _gpu(),
        "seeds": args.seeds or "the input's",
        "extra": extra,
        "subset": os.path.abspath(args.subset),
    }
    old = {}
    run_json = os.path.join(args.run, "run.json")
    run_meta["targets"] = targets
    if os.path.exists(run_json):
        with open(run_json, encoding="utf-8") as f:
            old = json.load(f)
        run_meta["targets"] = list(dict.fromkeys(old.get("targets", []) + targets))      # (the smoke list first, then all)
    status_path = os.path.join(args.run, "status.csv")
    if os.path.exists(status_path):
        with open(status_path, newline="") as f:
            status = {r["pdb_id"]: r for r in csv.DictReader(f)}
    else:
        status = {}

    def folded_ok(t):
        out = os.path.join(args.run, "pred", t, f"{t}.cif")
        return has_output(out) and (t not in status or str(status[t]["exit"]) == "0")

    completed = {t for t in run_meta["targets"] if folded_ok(t)}

    # score.py also reads ranked samples from archives without a top CIF.
    # Protect their identity, but still retry a requested target missing its CIF.
    def ranked_archive(t):
        folder = os.path.join(args.run, "pred", t)
        top = os.path.join(folder, f"{t}.cif")
        # With a status row, score.py excludes failures and empty top files.
        if t in status and (status[t]["exit"] != "0" or (os.path.exists(top) and not has_output(top))):
            return False
        return has_output(os.path.join(folder, f"{t}_ranking_scores.csv"))

    has_folds = bool(completed) or any(ranked_archive(t) for t in run_meta["targets"])

    def require_same(keys):
        changed = [k for k in keys if old.get(k) != run_meta[k]]
        if has_folds and changed:
            sys.exit(f"{args.run} already contains folds with different {', '.join(changed)}. Use another --run folder.")

    # score.py uses run.json to identify single-sample outputs that have no ranking table.
    require_same(k for k in ("model", "seeds", "extra") if k in old)
    if old.get("targets") == run_meta["targets"] and completed.issuperset(targets):
        # A no-op needs no executable and keeps the original commit and GPU.
        print(f"{len(targets)} of {len(targets)} targets folded")
        sys.exit(0)

    if has_folds and not all(old.get(k) for k in ("binary_sha256", "env_sha256")):
        sys.exit(f"{args.run} has completed folds without build digests. Use another --run folder.")

    # Hash once per invocation. Check for a rebuild before and after each target.
    version = binary_version(binary)

    def check_binary(target=None):
        if binary_version(binary) != version:
            if target is not None:
                record(target, "binary-changed", "")
            sys.exit(f"{binary}: binary changed during the run")

    digest = hashlib.sha256()
    with open(binary, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    check_binary()
    run_meta["binary_sha256"] = digest.hexdigest()
    env = {k: v for k, v in os.environ.items() if k.startswith(("LF_", "AF3_"))}
    run_meta["env_sha256"] = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
    require_same(("binary_sha256", "env_sha256", "gpu"))

    os.makedirs(os.path.join(args.run, "pred"), exist_ok=True)

    # A previous score may cover a smaller list or an earlier attempt.
    # Mark it pending before exposing any new requests or changing a fold.
    ev = os.path.join(args.run, "eval")
    # The pool and kit reject an empty marker. Keep run.py standalone.
    if os.path.isdir(ev):
        lookup = os.path.join(ev, "lookup.txt")
        with open(lookup + ".part", "w"):
            pass
        os.replace(lookup + ".part", lookup)
    with open(run_json + ".part", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=1)
    os.replace(run_json + ".part", run_json)

    def record(pdb_id, code, seconds):
        status[pdb_id] = {"pdb_id": pdb_id, "exit": code, "seconds": seconds, "tokens": tokens[pdb_id]}
        target_set = set(targets)
        with open(status_path + ".part", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["pdb_id", "exit", "seconds", "tokens"])
            w.writeheader()
            w.writerows(status[t] for t in dict.fromkeys(targets) if t in status)
            w.writerows(r for t, r in status.items() if t not in target_set)
        os.replace(status_path + ".part", status_path)

    for n, pdb_id in enumerate(targets, 1):
        out_dir = os.path.join(args.run, "pred", pdb_id)
        out = os.path.join(out_dir, f"{pdb_id}.cif")
        if pdb_id in completed:
            continue
        check_binary()
        os.makedirs(out_dir, exist_ok=True)
        # A fold can write outputs before failing. None may stand in for the next attempt.
        record(pdb_id, "running", "")
        clear_stale_outputs(out_dir, pdb_id)
        cmd = [binary, f"--model={args.model}", f"--job={os.path.join(args.data, 'inputs', pdb_id + '.json')}",
               "--defaults", f"--out={out}"] + ([f"--seeds={args.seeds}"] if args.seeds else []) + extra
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            code, log = r.returncode, r.stdout + r.stderr
        except subprocess.TimeoutExpired as e:
            code, log = "timeout", _to_text(e.stdout) + _to_text(e.stderr)
        secs = time.time() - t0
        check_binary(pdb_id)
        with open(os.path.join(out_dir, "fold.log"), "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n" + log)
        if code == 0 and not has_output(out):
            code = "empty"
        detail = failure_detail(log) if code != 0 else ""
        print(f"[{n}/{len(targets)}] {pdb_id} ({tokens[pdb_id]} tokens): exit {code} in {secs:.0f} s"
              + (f"  {detail[:200]}" if detail else ""), flush=True)
        record(pdb_id, code, f"{secs:.1f}")
    done = sum(1 for t in targets if folded_ok(t))
    print(f"{done} of {len(targets)} targets folded")
    sys.exit(0 if done == len(targets) else 1)


if __name__ == "__main__":
    main()
