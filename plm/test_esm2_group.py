"""Compare ESM2 FASTA records run alone and in equal-length groups on one GPU."""
import argparse
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    exe = Path(__file__).resolve().parents[1] / "cf-plm"
    rng = random.Random(42)
    # First alternate lengths to run each record alone, then group the same records by
    # length. Include a full group, partial groups, a singleton and the 1024-row boundary.
    lengths = [15, 62] * 9 + [223, 510, 511] * 2 + [223]
    sequences = ["".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=n)) for n in lengths]
    grouped = sorted(range(len(lengths)), key=lengths.__getitem__)
    order = list(range(len(lengths))) + grouped
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with (work / "records.fa").open("w") as f:
            for j, i in enumerate(order):
                print(f">r{j}", sequences[i], sep="\n", file=f)
        subprocess.run([exe, "--model=esm2-3b", f"--weights={args.weights.resolve()}", "--fasta=records.fa",
                        "--out=run", "--layer=0,12,-1"], cwd=work, check=True)
        assert (work / "run_ids.txt").read_text().splitlines() == [f"r{i}" for i in range(len(order))]
        offsets = np.load(work / "run_offsets.npy")
        np.testing.assert_array_equal(offsets, np.cumsum([0] + [lengths[i] for i in order]))
        for layer in (0, 12, 36):
            x = np.load(work / f"run_layer_{layer}_embeddings.npy", mmap_mode="r")
            assert x.shape == (offsets[-1], 2560) and x.dtype == np.float32
            for j, i in enumerate(grouped, len(lengths)):
                a, b = x[offsets[i]:offsets[i + 1]], x[offsets[j]:offsets[j + 1]]
                assert np.isfinite(a).all() and a.tobytes() == b.tobytes(), (layer, i, j)


if __name__ == "__main__":
    main()
