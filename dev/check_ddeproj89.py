"""OpenDDE projection regression check on a dedicated RTX 4090.

Use existing OpenDDE input directories, a parent executable and a patched
executable. No weight or input downloads. See ddeproj89.md for an example.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fold(exe, bundle, inputs, dest, flags, trace):
    dest.mkdir()
    outputs = [str(dest / f"f{i}.cif") for i in range(len(inputs))]
    cmd = [str(exe), ",".join(map(str, inputs)), "--family=opendde", f"--bundle={bundle}",
           "--seed=1", "--out=" + ",".join(outputs), *flags]
    if trace:
        cmd.append(f"--profile-trace={dest / 'trace.tsv'}")
    log = dest / "run.log"
    with log.open("w") as out:
        result = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(log.read_text()[-1800:])
    files = {p.name: digest(p) for p in dest.glob("f[0-9]*")}
    expected = [".cif", "_summary_confidences.json", "_confidences.json"]
    if "--defaults" in flags:
        expected += [f"_sample{j}{suffix}" for j in range(5) for suffix in expected]
        expected.append("_ranking_scores.csv")
    for i in range(len(inputs)):
        missing = [s for s in expected if f"f{i}{s}" not in files]
        if missing:
            raise RuntimeError(f"missing files for input {i} {missing}")
    return files


def check_dispatch(path, mode):
    with path.open() as f:
        next(f)
        rows = list(csv.DictReader(f, delimiter="\t"))
    proj = [r for r in rows if "ddeproj89::project" in r["kernel"]]
    seen = {int(m[1]) for r in proj if (m := re.search(r"Kind\)(\d+)", r["kernel"]))}
    expected = {"off": set(), "triangle": {0, 1}, "graph": {0, 1},
                "both": {0, 1, 2, 3}, "tail": {0, 1, 2, 3}}[mode]
    if seen != expected or (mode == "off" and proj):
        raise RuntimeError(f"expected {expected}, got {seen}, {len(proj)} projection launches")
    if mode == "graph" and not any(r["graph"] != "0" for r in proj):
        raise RuntimeError("no captured projection")
    return rows


def check_tail(rows, parent):
    # 1,030 tokens, 256-row cap. The fourth chunk borrows 16 rows for the
    # fifth, so both orientations must leave 22 x 1030 pairs to LN and GEMM.
    stop = next(i for i, r in enumerate(rows) if r["kernel"] == "contactBinsK")
    rows = rows[:stop]
    chunks = [256, 256, 256, 240]
    signatures = []
    for kind, name in [(2, "layerNormK"), (3, "lnPairRowsTransposedK")]:
        count = 0
        panels = []
        for i, r in enumerate(rows):
            key = r["kernel"]
            if f"ddeproj89::Kind){kind}>" in key:
                panels.append(int(r["grid_x"]))
            if name + "<__nv_bfloat16, __half, 384>" not in key or int(r["grid_x"]) != (22 * 1030 + 7) // 8:
                continue
            if not parent and panels != [(n * 1030 + 127) // 128 for n in chunks]:
                raise RuntimeError(f"unexpected projected chunks for {name} {panels}")
            panels = []
            gemm = next(k for k in rows[i + 1:] if k["stream"] == r["stream"])
            if "gemm" not in gemm["kernel"].lower():
                raise RuntimeError(f"missing fallback GEMM for {name}")
            signatures.append((name, gemm["kernel"], gemm["grid_x"], gemm["grid_y"], gemm["grid_z"]))
            count += 1
        if count != 104 or panels:
            raise RuntimeError(f"expected 52 layers x two passes for {name}, got {count}")
    return signatures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "candidate", "bundle"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--case", action="append", required=True, metavar="MODE=DIR",
                   help="Expected dispatch off, triangle, graph, both or tail (1030 tokens) and pre-featurised input")
    p.add_argument("--full", action="store_true", help="Also compare a full default batch and repeat its first job")
    p.add_argument("--memory", help="Set the same --memory cap on both executables")
    args = p.parse_args()
    common = ["--fp8"] + ([f"--memory={args.memory}"] if args.memory else [])
    short = [*common, "--recycles=1", "--steps=2", "--samples=1"]

    def compare(inputs, flags, mode=None):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "parent", Path(tmp) / "candidate"
            left = fold(args.parent.resolve(), args.bundle.resolve(), inputs, a, flags, bool(mode))
            right = fold(args.candidate.resolve(), args.bundle.resolve(), inputs, b, flags, bool(mode))
            diff = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
            if diff:
                raise RuntimeError(f"output files differ {diff}")
            if mode:
                ar = check_dispatch(a / "trace.tsv", "off")
                br = check_dispatch(b / "trace.tsv", mode)
                if mode == "tail" and check_tail(ar, True) != check_tail(br, False):
                    raise RuntimeError("tail GEMMs changed")
            print(f"{mode or 'full batch'} {inputs} matched {len(left)} files")

    inputs = []
    for case in args.case:
        mode, name = case.split("=", 1)
        inputs.append(Path(name).resolve())
        compare(inputs[-1:], short, mode)
    if args.full:
        compare(inputs + inputs[:1], [*common, "--defaults"])


if __name__ == "__main__":
    main()
