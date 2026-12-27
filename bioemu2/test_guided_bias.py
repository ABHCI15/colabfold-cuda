"""Compare guided folds against a reference binary, including reuse in a resident batch.

    python3 bioemu2/test_guided_bias.py /path/to/parent/cf-bioemu2

Use the same CUDA toolkit and GPU for both binaries. A build with
--define=LF_BE2_LONG_TBIAS=0 also works as the reference.
"""
import argparse
import filecmp
import json
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    fixture = root / "fixtures/bioemu2"
    chain = json.loads((fixture / "5caj.json").read_text())["sequences"][0]["protein"]["sequence"]
    common = ["--steps=5", "--passes=1", "--seed=1"]
    cases = [(1025, "edm_gd", 1), (1024, "edm_gd", 1), (1031, "edm_fk", 2)]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        lines = []
        for i, (n, sampler, samples) in enumerate(cases):
            sequence = (chain * (n // len(chain) + 1))[:n]
            flags = [f"--sequence={sequence}", f"--sampler={sampler}", f"--samples={samples}"]
            subprocess.run([args.reference.resolve(), *common, *flags, f"--out=ref{i}.pdb"], cwd=work, check=True)
            lines.append(shlex.join([f"got{i}.pdb", *flags]))
        lines.append(lines[0].replace("got0.pdb", "again.pdb"))
        (work / "jobs").write_text("\n".join(lines) + "\n")
        subprocess.run([root / "cf-bioemu2", *common, "--batch=jobs"], cwd=work, check=True)
        for i, (_, _, samples) in enumerate(cases):
            suffixes = [".pdb", "_confidences.json", "_summary_confidences.json"]
            suffixes.extend(f"_sample-{k}.pdb" for k in range(1, samples))
            for suffix in suffixes:
                ref = work / f"ref{i}{suffix}"
                assert ref.stat().st_size and filecmp.cmp(ref, work / f"got{i}{suffix}", shallow=False), (i, suffix)
                if i == 0:
                    assert filecmp.cmp(ref, work / f"again{suffix}", shallow=False), suffix
    print("BioEmu2 guided bias parity passed")


if __name__ == "__main__":
    main()
