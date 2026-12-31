"""GPU regression test using the repository fixture and a local AF3 bundle."""
import argparse
import array
import filecmp
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

# Three chains of different lengths, so that a block's two axes cannot be confused.
CHAINS = {"A": "GWSTELEKHREELKEFLKKEGITNVEIRID", "B": "NGRLEVRVEGGTERLKRFLE", "C": "ELRQKLEKKGYT"}


def read_npy(path):
    """A float32 .npy as (shape, flat values), without numpy."""
    with open(path, "rb") as f:
        assert f.read(8) == b"\x93NUMPY\x01\x00", path
        header = f.read(int.from_bytes(f.read(2), "little")).decode()
        shape = tuple(int(d) for d in re.search(r"'shape': \(([^)]*)\)", header).group(1).split(",") if d.strip())
        values = array.array("f")
        values.frombytes(f.read())
    return shape, values


def block(whole, shape, rows, cols):
    """whole[rows][:, cols] of a (tokens, tokens, width) array, flat."""
    tokens, _, width = shape
    out = array.array("f")
    for i in rows:
        for j in cols:
            start = (i * tokens + j) * width
            out.extend(whole[start:start + width])
    return out


def check_interchain(root, work, base, family):
    """--save-interchain-embeddings and --save-interchain-distogram: every file is a block of the whole array."""
    subprocess.run([root / "cpp/featurise/af3-featurise", "complex", "--no-weights", family,
                    "--sequence=" + ":".join(CHAINS.values())], cwd=work, check=True)
    base = [base[0], "complex", *base[2:]]
    tokens, start = {}, 0
    for label, sequence in CHAINS.items():
        tokens[label] = range(start, start + len(sequence))
        start += len(sequence)

    # A fold that writes the whole arrays and the blocks together: the blocks must be slices of the whole.
    subprocess.run([*base, "--save-embeddings", "--save-distogram", "--save-interchain-embeddings",
                    "--save-interchain-distogram", "--out=both.pdb"], cwd=work, check=True)
    pair_shape, pair = read_npy(work / "both_pair_embeddings.npy")
    disto_shape, disto = read_npy(work / "both_distogram.npy")
    assert pair_shape[:2] == disto_shape[:2] == (start, start)

    for a in CHAINS:
        for b in CHAINS:
            if a == b:
                continue
            # The pair representation is not symmetric: both A-B and B-A are written.
            shape, values = read_npy(work / f"both_pair_embeddings_{a}-{b}.npy")
            assert shape == (len(tokens[a]), len(tokens[b]), pair_shape[2]), (a, b, shape)
            assert values == block(pair, pair_shape, tokens[a], tokens[b]), f"pair block {a}-{b}"

            # The distogram is symmetric: one file a pair of chains, the earlier chain first.
            path = work / f"both_distogram_{a}-{b}.npy"
            if list(CHAINS).index(a) > list(CHAINS).index(b):
                assert not path.exists(), path
                continue
            shape, values = read_npy(path)
            assert shape == (len(tokens[a]), len(tokens[b]), disto_shape[2]), (a, b, shape)
            assert values == block(disto, disto_shape, tokens[a], tokens[b]), f"distogram block {a}-{b}"
            # ...which holds only if the whole distogram is symmetric (to rounding: it is a softmax of summed logits).
            mirrored = array.array("f")
            for i in tokens[a]:
                for j in tokens[b]:
                    at = (j * start + i) * disto_shape[2]
                    mirrored.extend(disto[at:at + disto_shape[2]])
            asymmetry = max(abs(x - y) for x, y in zip(values, mirrored))
            assert asymmetry <= 1e-6, f"distogram {a}-{b} differs from {b}-{a} by {asymmetry}"
    assert len(list(work.glob("both_pair_embeddings_*.npy"))) == 6
    assert len(list(work.glob("both_distogram_*.npy"))) == 3

    # Stopping at the trunk with the blocks alone: the same blocks, the whole single, and no whole pair or distogram.
    subprocess.run([*base, "--embeddings-only", "--save-interchain-embeddings", "--save-interchain-distogram",
                    "--out=blocks.pdb"], cwd=work, check=True)
    written = sorted(p.name for p in work.glob("blocks*"))
    labels = list(CHAINS)
    expected = sorted(["blocks_single_embeddings.npy"]
                      + [f"blocks_pair_embeddings_{a}-{b}.npy" for a in labels for b in labels if a != b]
                      + [f"blocks_distogram_{a}-{b}.npy" for a in labels for b in labels if a < b])
    assert written == expected, written
    for name in expected:
        assert filecmp.cmp(work / name, work / name.replace("blocks", "both", 1), shallow=False), name

    # One chain has no inter-chain blocks: nothing but the single is written, and the run succeeds.
    mono = [base[0], "features", *base[2:]]
    subprocess.run([*mono, "--embeddings-only", "--save-interchain-embeddings", "--out=mono.pdb"], cwd=work, check=True)
    assert sorted(p.name for p in work.glob("mono*")) == ["mono_single_embeddings.npy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--family", default="af3")
    parser.add_argument("--f32", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "features").mkdir()
        family = f"--family={args.family}"
        fixture = root / "fixtures/bioemu2/6mrr.json"
        source = f"--job={fixture}"
        if args.family != "af3":
            source = "--sequence=" + json.loads(fixture.read_text())["sequences"][0]["protein"]["sequence"]
        subprocess.run([root / "cpp/featurise/af3-featurise", "features", "--no-weights", family, source],
                       cwd=work, check=True)
        base = [root / "cf-af3", "features", f"--weights={args.bundle.resolve()}",
                family, *(["--f32"] if args.f32 else []), "--no-fp8", "--recycles=1", "--steps=2", "--seed=1"]
        runs = [("full", ["--save-embeddings", "--save-distogram"]), ("only", ["--embeddings-only"]),
                ("early", ["--embeddings-only", "--save-distogram"])]
        for name, flags in runs:
            run = subprocess.run([*base, *flags, f"--out={name}.pdb"], cwd=work, stdout=subprocess.PIPE, check=True)
            if name == "only":
                used_bf16 = b"the pair in bf16" in run.stdout
        for kind in ("pair", "single"):
            suffix = f"_{kind}_embeddings.npy"
            if not filecmp.cmp(work / ("full" + suffix), work / ("only" + suffix), shallow=False):
                raise AssertionError(f"{kind} output changed")
        if sorted(p.name for p in work.glob("only*")) != [
            "only_pair_embeddings.npy", "only_single_embeddings.npy"
        ]:
            raise AssertionError("unexpected side effects")
        # The distogram head reads only the trunk's pair, so stopping at the trunk writes the file a fold writes.
        for kind in ("pair_embeddings", "single_embeddings", "distogram"):
            if not filecmp.cmp(work / f"full_{kind}.npy", work / f"early_{kind}.npy", shallow=False):
                raise AssertionError(f"{kind} changed with --embeddings-only --save-distogram")
        if len(list(work.glob("early*"))) != 3:
            raise AssertionError("unexpected side effects with --save-distogram")
        pair = subprocess.run([*base, "--embeddings-only", "--pair-precision=fp32", "--out=fp32"],
                              cwd=work, capture_output=True, check=True)
        assert b"the pair in fp32" in pair.stdout and b"the pair in bf16" not in pair.stdout
        for kind in ("pair", "single"):
            suffix = f"_{kind}_embeddings.npy"
            original, selected = work / ("only" + suffix), work / ("fp32" + suffix)
            assert original.stat().st_size == selected.stat().st_size
            if args.f32:
                assert filecmp.cmp(original, selected, shallow=False)
            elif used_bf16 and kind == "pair":
                assert not filecmp.cmp(original, selected, shallow=False), "pair stayed at BF16"
        presets = ("--defaults", "--af3-defaults") if args.family == "af3" else ()
        for preset in presets:
            cmd = [*base, "--embeddings-only", preset, f"--out={preset[2:]}.pdb"]
            result = subprocess.run(cmd, cwd=work, capture_output=True)
            if not result.returncode or b"--embeddings-only requires one sample" not in result.stderr:
                raise AssertionError(preset)
            subprocess.run([*cmd, "--samples=1"], cwd=work, check=True)
            for kind in ("pair", "single"):
                suffix = f"_{kind}_embeddings.npy"
                if not filecmp.cmp(work / ("only" + suffix), work / (preset[2:] + suffix), shallow=False):
                    raise AssertionError((preset, kind))
        for flags in [["--pair-precision=fp32"], ["--embeddings-only", "--samples=2"]]:
            result = subprocess.run([*base, *flags, "--out=invalid.pdb"], cwd=work, capture_output=True)
            if not result.returncode or b"--embeddings-only" not in result.stderr:
                raise AssertionError(flags)
        loaded = subprocess.run(
            [*base, "--load-pair-embedding=full_pair_embeddings.npy",
             "--load-single-embedding=full_single_embeddings.npy", "--out=loaded.pdb"],
            cwd=work, capture_output=True, check=True,
        )
        assert b"trunk: bypassed" in loaded.stdout
        if not filecmp.cmp(work / "full.pdb", work / "loaded.pdb", shallow=False):
            raise AssertionError("trunk-bypass PDB diverged from full fold")
        for flags, msg in [
            (["--load-pair-embedding=full_pair_embeddings.npy"], b"must be given together"),
            (["--load-single-embedding=full_single_embeddings.npy"], b"must be given together"),
            (["--load-pair-embedding=full_pair_embeddings.npy",
              "--load-single-embedding=full_single_embeddings.npy", "--embeddings-only"], b"cannot be combined"),
            (["--load-pair-embedding=full_single_embeddings.npy",
              "--load-single-embedding=full_single_embeddings.npy"], b"shape mismatch"),
        ]:
            result = subprocess.run([*base, *flags, "--out=invalid_load.pdb"], cwd=work, capture_output=True)
            if not result.returncode or msg not in result.stderr:
                raise AssertionError((flags, result.returncode, result.stderr))
        check_interchain(root, work, base, family)


if __name__ == "__main__":
    main()
