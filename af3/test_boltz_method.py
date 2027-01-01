"""Native CLI refusals and optional GPU checks for Boltz-2 method conditioning.

python af3/test_boltz_method.py --binary=./cf-af3 --out=/tmp/method-cli --cpu-only
python af3/test_boltz_method.py --binary=./cf-af3 --out=/tmp/method-gpu --weights=/path/to/boltz2
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SEQ = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "cf-af3")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if not args.cpu_only and args.weights is None:
        parser.error("GPU checks require --weights")
    binary = args.binary.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    weights = args.weights.resolve() if args.weights else out / "unused-weights"

    def run(tag, flags, refused=False):
        result = subprocess.run([str(binary), *map(str, flags)], capture_output=True,
                                text=True, timeout=1800)
        text = result.stdout + result.stderr
        (out / (tag + ".log")).write_text(text)
        assert (result.returncode != 0) == refused, (tag, result.returncode, text)
        if refused:
            assert "--method" in text, (tag, text)
        return text

    assert "--method=" in run("help", ["--help"])
    common = ["--sequence=" + SEQ, "--weights=" + str(weights)]
    models = ["af3", "chai1", "protenix2", "ofold", "helixfold3"]
    for model in models:
        text = run("refuse-" + model, [*common, "--model=" + model, "--method=md"], True)
        assert "supported only by Boltz-2" in text, (model, text)
    for index, flags in enumerate([["--method=typo"], ["--method="], ["--method"],
                                   ["--method=md", "--method=solution nmr"]]):
        run("invalid-" + str(index), [*common, "--model=boltz2", *flags], True)
    report = {"cpu": {"models_refuse_by_name": models, "invalid_overrides": 4}, "gpu": {}}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("Native method refusals passed", flush=True)
    if args.cpu_only:
        return

    def coordinates(path):
        rows = [line for line in path.read_text().splitlines()
                if line.startswith(("ATOM", "HETATM"))]
        assert sum(row[12:16].strip() == "CA" for row in rows) == len(SEQ)
        xyz = [(float(row[30:38]), float(row[38:46]), float(row[46:54])) for row in rows]
        assert all(math.isfinite(c) for point in xyz for c in point)
        return xyz

    settings = ["--f32", "--samples=1", "--seed=42", "--steps=200", "--recycles=3",
                "--update=euler", "--schedule=karras"]
    outputs = {}
    for tag, flags in [("default", []), ("xray", ["--method=x-ray diffraction"]),
                       ("md", ["--method=md"])]:
        path = out / (tag + ".pdb")
        run(tag, [*common, "--model=boltz2", *settings, "--max-msa=1",
                  *flags, "--out=" + str(path)])
        outputs[tag] = coordinates(path)
    assert outputs["default"] == outputs["xray"], "explicit X-ray changed the default"
    assert outputs["default"] != outputs["md"], "MD did not change any output coordinate"

    serve = out / "server"
    with (out / "server.log").open("w") as log:
        server = subprocess.Popen([str(binary), "--model=boltz2", "--weights=" + str(weights),
                                   *settings, "--serve=" + str(serve)], stdout=log,
                                  stderr=subprocess.STDOUT)
        try:
            start = time.monotonic()
            while ": serving " not in (out / "server.log").read_text():
                assert server.poll() is None, "resident server exited"
                if time.monotonic() - start > 90:
                    raise TimeoutError("resident server startup")
                time.sleep(.2)
            for tag, flags in [("md", ["--method=md"]), ("default", [])]:
                path = out / ("served-" + tag + ".pdb")
                run("served-" + tag, ["--server=" + str(serve), "--sequence=" + SEQ,
                                      "--max-msa=1", *flags, "--out=" + str(path)])
                assert coordinates(path) == outputs[tag], tag
        finally:
            server.terminate()
            server.wait(timeout=30)
    report["gpu"] = {"xray_matches_default": True, "md_changes_coordinates": True,
                     "resident_md_to_default_matches_cold": True}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("Method conditioning and resident reset GPU checks passed", flush=True)


if __name__ == "__main__":
    main()
