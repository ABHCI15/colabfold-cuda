"""Repeat a batch job near a memory boundary on a 12 GB RTX 4070 Ti.

The default tests ordinary vs short path selection. Use --tokens 512 --memory 4.6
to exercise the fit check on the second call. With --approx --tokens 944,
the second call also has the FP8 diffusion weights resident. Limits depend on the card.
"""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="local OpenBind-0 weights")
    parser.add_argument("--tokens", type=int, default=928, help="adjust for the available GPU memory")
    parser.add_argument("--memory", type=float, help="optional GPU budget in GB")
    parser.add_argument("--approx", action="store_true", help="exercise approximate inference near the same boundary")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        seq = ("ACDEFGHIKLMNPQRSTVWY" * ((args.tokens + 19) // 20))[:args.tokens]
        cold, warm = work / "cold", work / "warm"
        for directory in (cold, warm):
            directory.mkdir()
        (work / "jobs").write_text(f"cold/out.cif --sequence={seq}\nwarm/out.cif --sequence={seq}\n")
        flags = [] if args.memory is None else [f"--memory={args.memory}"]
        if args.approx:
            flags.append("--approx")
        subprocess.run([root / "cf-af3", "--model=openbind0", f"--weights={args.bundle.resolve()}", "--batch=jobs",
                        "--recycles=1", "--steps=8", "--samples=5", "--seed=42", "--confidence=summary", "--mem",
                        *flags], cwd=work, check=True)
        files = {p.name for p in cold.iterdir()}
        assert len(files) == 13 and files == {p.name for p in warm.iterdir()}
        for name in sorted(files):
            assert (cold / name).read_bytes() == (warm / name).read_bytes(), name


if __name__ == "__main__":
    main()
