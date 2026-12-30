"""Pure-CPU end-to-end tests for bench/foldbench/score.py (relative --ost, stale artifacts, DOCKQ lddt)."""
import csv
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCORE_PY = Path(__file__).resolve().with_name("score.py")


def _write_biotite_stub(stub_dir: Path):
    pkg = stub_dir / "biotite" / "structure" / "io"
    pkg.mkdir(parents=True, exist_ok=True)
    for p in (stub_dir / "biotite", stub_dir / "biotite" / "structure", pkg):
        (p / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "pdbx.py").write_text(
        """
class _Arr:
    def __init__(self, vals):
        self._vals = list(vals)
    def tolist(self):
        return list(self._vals)
    def __len__(self):
        return len(self._vals)
    def __eq__(self, other):
        return _Arr(x == other for x in self._vals)
    def any(self):
        return any(self._vals)

class CIFData:
    def __init__(self, vals):
        self.vals = list(vals)

class CIFColumn:
    def __init__(self, data):
        self.data = data
    def as_array(self):
        return _Arr(self.data.vals)
    def __len__(self):
        return len(self.data.vals)

class CIFCategory(dict):
    pass

class CIFFile:
    def __init__(self, text):
        self.text = text
        self.block = {
            "atom_site": {
                "group_PDB": CIFColumn(CIFData(["ATOM"])),
                "label_entity_id": CIFColumn(CIFData(["1"])),
                "label_comp_id": CIFColumn(CIFData(["ALA"])),
            }
        }
    @classmethod
    def read(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(f.read())
    def write(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("POST:" + self.text)
""",
        encoding="utf-8",
    )


def _make_ost_python(ost_dir: Path):
    """Create a tiny wrapper named 'python' (or 'python.exe' shim via sys.executable) for --ost."""
    ost_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        # On Windows, copy/symlink isn't needed if we run a .bat? subprocess.run([os.path.join(ost, "python"), ...])
        # resolves python.exe on Windows; use a hardlink/copy of sys.executable only when needed, or skip on win.
        return None
    py = ost_dir / "python"
    py.write_text(f"#!/bin/sh\nexec {sys.executable!r} \"$@\"\n", encoding="utf-8")
    py.chmod(py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return py


class ScorePyTest(unittest.TestCase):
    def _build_layout(self, root: Path, eval_body: str, tasks_data: dict, pred_text="V1"):
        stub = root / "stubs"
        _write_biotite_stub(stub)
        fb = root / "fb"
        (fb / "targets").mkdir(parents=True)
        for t in ("interface_protein_protein", "interface_antibody_antigen", "interface_protein_ligand",
                  "interface_protein_peptide", "interface_protein_dna", "interface_protein_rna",
                  "monomer_protein", "monomer_dna", "monomer_rna"):
            rows = tasks_data.get(t, [])
            fields = list(rows[0].keys()) if rows else ["pdb_id", "chain_id"]
            with (fb / "targets" / f"{t}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
        (fb / "evaluation").mkdir(exist_ok=True)      # (the function foldbench_eval.py replaces)
        (fb / "evaluation" / "eval_by_ost.py").write_text("def get_structure_value(*a):\n    return None\n", encoding="utf-8")
        (fb / "evaluate.py").write_text(eval_body, encoding="utf-8")
        (fb / "task_score_summary.py").write_text(
            "import argparse, pathlib\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--output_path', required=True)\n"
            "ap.add_argument('--targets', nargs='+', required=True)\n"
            "args, _ = ap.parse_known_args()\n"
            "pathlib.Path(args.output_path).write_text(','.join(args.targets) + '\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )
        truth = root / "truth"
        truth.mkdir()
        subset = root / "subset.txt"
        subset.write_text("T1\n", encoding="utf-8")
        run = root / "run"
        pdir = run / "pred" / "T1"
        pdir.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"subset": str(subset)}), encoding="utf-8")
        (pdir / "T1_sample0.cif").write_text(pred_text, encoding="utf-8")
        with (pdir / "T1_ranking_scores.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["seed", "sample", "ranking_score"])
            w.writeheader()
            w.writerow({"seed": "42", "sample": "0", "ranking_score": "0.9"})
        return stub, fb, truth, run

    def test_relative_ost_and_stale_post_and_raw_cleanup(self):
        if os.name == "nt":
            self.skipTest("POSIX sh wrapper required for --ost/python")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ost_dir = root / "ost" / "bin"
            _make_ost_python(ost_dir)
            eval_body = (
                "import argparse, csv, pathlib\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--evaluation_dir', required=True)\n"
                "ap.add_argument('--algorithm_name', required=True)\n"
                "ap.add_argument('--targets', nargs='+', required=True)\n"
                "args, _ = ap.parse_known_args()\n"
                "raw = pathlib.Path(args.evaluation_dir) / args.algorithm_name / 'raw'\n"
                "raw.mkdir(parents=True, exist_ok=True)\n"
                "if 'monomer_protein' in args.targets:\n"
                "    with (raw / 'monomer_protein_ost.csv').open('w', newline='') as f:\n"
                "        w = csv.DictWriter(f, fieldnames=['pdb_id', 'chain_id', 'seed', 'sample', 'lddt'])\n"
                "        w.writeheader(); w.writerow({'pdb_id': 'T1', 'chain_id': 'A', 'seed': 42, 'sample': 0, 'lddt': '0.85'})\n"
            )
            stub, fb, truth, run = self._build_layout(
                root, eval_body,
                {"monomer_protein": [{"pdb_id": "T1", "chain_id": "A"}]},
                pred_text="V1",
            )
            # Pre-seed a stale raw table for another task to ensure it is deleted before evaluate.py runs.
            stale_raw = run / "eval" / "run" / "raw" / "monomer_dna_ost.csv"
            stale_raw.parent.mkdir(parents=True, exist_ok=True)
            stale_raw.write_text("pdb_id,chain_id,lddt\nT1,A,0.99\n", encoding="utf-8")

            env = {**os.environ, "PYTHONPATH": str(stub)}
            # Pass relative --ost path from cwd=root.
            r1 = subprocess.run(
                [sys.executable, str(SCORE_PY), "--run", "run", "--foldbench", "fb", "--truth", "truth",
                 "--ost", "ost/bin"],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            self.assertFalse(stale_raw.exists(), "stale raw CSV was not cleaned")
            post_cif = run / "eval" / "post" / "T1_seed42_sample0.cif"
            self.assertEqual(post_cif.read_text(encoding="utf-8"), "POST:V1")

            # Only the stored union still includes T1. A stale prediction
            # outside the union has no summary and must never be read.
            (root / "subset.txt").write_text("T2\n")
            (run / "run.json").write_text(json.dumps({"subset": str(root / "subset.txt"), "targets": ["T1", "T2"], "seeds": "42"}))
            extra = run / "pred/T3"
            extra.mkdir()
            (extra / "T3.cif").write_text("stale")
            # Overwrite prediction with newer mtime and verify eval/post is regenerated and stale detail cache is cleared.
            detail_dir = run / "eval" / "run" / "detail"
            detail_dir.mkdir(parents=True, exist_ok=True)
            stale_ost = detail_dir / "T1_42_0_structure_ost.json"
            stale_dq = detail_dir / "T1_42_0_A_B__dockqv2.json"
            other_detail = detail_dir / "T2_42_0_structure_ost.json"
            for p in (stale_ost, stale_dq, other_detail):
                p.write_text("{}", encoding="utf-8")
            pred_cif = run / "pred" / "T1" / "T1_sample0.cif"
            time.sleep(0.05)
            pred_cif.write_text("V2", encoding="utf-8")
            os.utime(pred_cif, (time.time() + 5, time.time() + 5))
            r2 = subprocess.run(
                [sys.executable, str(SCORE_PY), "--run", "run", "--foldbench", "fb", "--truth", "truth",
                 "--ost", "ost/bin"],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertEqual(post_cif.read_text(encoding="utf-8"), "POST:V2")
            with (run / "eval/run/prediction_reference.csv").open() as f:
                self.assertEqual([r["pdb_id"] for r in csv.DictReader(f)], ["T1"])
            self.assertFalse(stale_ost.exists(), "stale OST detail cache was not cleared on refold")
            self.assertFalse(stale_dq.exists(), "stale DockQ v2 detail cache was not cleared on refold")
            self.assertTrue(other_detail.exists(), "unrelated target detail cache was unexpectedly deleted")

            def rescore():
                result = subprocess.run(r2.args, cwd=root, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            # A restored prediction can have an older timestamp and the same size.
            stale_ost.write_text("{}")
            pred_cif.write_text("V3")
            os.utime(pred_cif, (1, 1))
            rescore()
            self.assertEqual(post_cif.read_text(), "POST:V3")
            self.assertFalse(stale_ost.exists())
            self.assertTrue(other_detail.exists())

            # No content change, even if the source timestamp moves forward.
            stale_ost.write_text("{}")
            os.utime(pred_cif, (time.time() + 5,) * 2)
            rescore()
            self.assertTrue(stale_ost.exists())

            # Existing runs have no digest file. Keep matching details on upgrade.
            (run / "eval/post-sha256.json").unlink()
            rescore()
            self.assertTrue(stale_ost.exists())

            # A changed cached copy must not be trusted on an unchanged source.
            post_cif.write_text("POST:V2")
            rescore()
            self.assertEqual(post_cif.read_text(), "POST:V3")
            self.assertFalse(stale_ost.exists())

            pred_cif.unlink()
            failed = subprocess.run(r2.args, cwd=root, env=env, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual((run / "eval/lookup.txt").read_text().strip(), "scoring in progress")

    def test_coverage_does_not_borrow_an_interface_from_another_sample(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            if _make_ost_python(root / "bin") is None:
                self.skipTest("requires an executable wrapper")
            task = "interface_protein_protein"
            body = """
import csv, pathlib, sys
ev = pathlib.Path(sys.argv[sys.argv.index("--evaluation_dir") + 1])
raw = ev / "run" / "raw"
raw.mkdir(parents=True)
with (raw / "interface_protein_protein_ost.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["pdb_id", "interface_chain_id_1", "interface_chain_id_2", "seed", "sample", "dockq_score"])
    if ev.name == "eval-self":
        writer.writerow(["T1", "A", "C", 0, 0, 1])
    else:
        writer.writerow(["T1", "A", "B", 42, 0, 0.25])
        writer.writerow(["T1", "A", "C", 42, 0, ""])
        writer.writerow(["T1", "A", "C", 42, 1, 0.95])
"""
            targets = [{"pdb_id": "T1", "interface_chain_id_1": "A", "interface_chain_id_2": c} for c in "BC"]
            stub, fb, truth, run = self._build_layout(root, body, {task: targets})
            (truth / "T1.cif").write_text("crystal")
            pred = run / "pred" / "T1"
            (pred / "T1_sample1.cif").write_text("second")
            with (pred / "T1_ranking_scores.csv").open("a", newline="") as f:
                csv.writer(f).writerow([42, 1, 0.8])
            r = subprocess.run(
                [sys.executable, SCORE_PY, "--run", run, "--foldbench", fb, "--truth", truth, "--ost", root / "bin"],
                env={**os.environ, "PYTHONPATH": str(stub)}, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with (run / "coverage.csv").open() as f:
                row, = csv.DictReader(f)
            self.assertEqual((row["asked"], row["scored"], row["unscorable"]), ("2", "1", "0"))
            with (run / "eval-self" / "targets" / (task + ".csv")).open() as f:
                self.assertEqual(list(csv.DictReader(f)), targets[1:])
            self.assertIn("reference pair", (run / "eval" / "lookup.txt").read_text())

    def test_dockq_task_requires_finite_ost_lddt(self):
        if os.name == "nt":
            self.skipTest("POSIX sh wrapper required for --ost/python")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ost_dir = root / "ost" / "bin"
            _make_ost_python(ost_dir)
            eval_body = (
                "import argparse, csv, pathlib\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--evaluation_dir', required=True)\n"
                "ap.add_argument('--algorithm_name', required=True)\n"
                "args, _ = ap.parse_known_args()\n"
                "raw = pathlib.Path(args.evaluation_dir) / args.algorithm_name / 'raw'\n"
                "raw.mkdir(parents=True, exist_ok=True)\n"
                "with (raw / 'interface_protein_dna_dockqv2.csv').open('w', newline='') as f:\n"
                "    w = csv.DictWriter(f, fieldnames=['pdb_id', 'interface_chain_id_1', 'interface_chain_id_2', 'seed', 'sample', 'dockq_score'])\n"
                "    w.writeheader(); w.writerow({'pdb_id': 'T1', 'interface_chain_id_1': 'A', 'interface_chain_id_2': 'B', 'seed': 42, 'sample': 0, 'dockq_score': '0.5'})\n"
                "with (raw / 'interface_protein_dna_ost.csv').open('w', newline='') as f:\n"
                "    w = csv.DictWriter(f, fieldnames=['pdb_id', 'interface_chain_id_1', 'interface_chain_id_2', 'seed', 'sample', 'lddt'])\n"
                "    w.writeheader(); w.writerow({'pdb_id': 'T1', 'interface_chain_id_1': 'A', 'interface_chain_id_2': 'B', 'seed': 42, 'sample': 0, 'lddt': 'nan'})\n"
            )
            stub, fb, truth, run = self._build_layout(
                root, eval_body,
                {"interface_protein_dna": [{"pdb_id": "T1", "interface_chain_id_1": "A", "interface_chain_id_2": "B"}]},
            )
            env = {**os.environ, "PYTHONPATH": str(stub)}
            r = subprocess.run(
                [sys.executable, str(SCORE_PY), "--run", str(run), "--foldbench", str(fb),
                 "--truth", str(truth), "--ost", str(ost_dir)],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("no task has a scored target", r.stderr)
            self.assertEqual((run / "eval" / "lookup.txt").read_text().strip(), "scoring in progress")

    def _ost_dir_portable(self, root: Path) -> Path:
        if os.name == "nt":
            py_dir = Path(sys.executable).resolve().parent
            if (py_dir / "python.exe").is_file():
                return py_dir
            self.skipTest("Windows python.exe dir unavailable")
        ost_dir = root / "ost" / "bin"
        _make_ost_python(ost_dir)
        return ost_dir

    def _build_single_sample_layout(self, root: Path, seeds):
        eval_body = (
            "import argparse, csv, pathlib\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--evaluation_dir', required=True)\n"
            "ap.add_argument('--algorithm_name', required=True)\n"
            "args, _ = ap.parse_known_args()\n"
            "ev = pathlib.Path(args.evaluation_dir) / args.algorithm_name\n"
            "raw = ev / 'raw'\n"
            "raw.mkdir(parents=True, exist_ok=True)\n"
            "with (ev / 'prediction_reference.csv').open() as f:\n"
            "    refs = list(csv.DictReader(f))\n"
            "with (raw / 'monomer_protein_ost.csv').open('w', newline='') as f:\n"
            "    w = csv.DictWriter(f, fieldnames=['pdb_id', 'chain_id', 'seed', 'sample', 'lddt'])\n"
            "    w.writeheader()\n"
            "    for r in refs:\n"
            "        w.writerow({'pdb_id': r['pdb_id'], 'chain_id': 'A', 'seed': r['seed'], 'sample': r['sample'], 'lddt': '0.9'})\n"
        )
        stub, fb, truth, run = self._build_layout(
            root, eval_body, {"monomer_protein": [{"pdb_id": "T1", "chain_id": "A"}]},
        )
        pdir = run / "pred" / "T1"
        (pdir / "T1_ranking_scores.csv").unlink()
        (pdir / "T1_sample0.cif").unlink()
        (pdir / "T1.cif").write_text("V1", encoding="utf-8")
        (run / "run.json").write_text(json.dumps({"targets": ["T1"], "seeds": seeds}), encoding="utf-8")
        ost_dir = self._ost_dir_portable(root)
        env = {**os.environ, "PYTHONPATH": str(stub)}
        cmd = [sys.executable, str(SCORE_PY), "--run", str(run), "--foldbench", str(fb),
               "--truth", str(truth), "--ost", str(ost_dir)]
        return run, cmd, env

    def test_incomplete_ranking_table_cannot_change_the_top_sample(self):
        header = "seed,sample,ranking_score\n"
        first = header + "42,0,0.1\n"
        for text in ("", header, "seed,sample\n42,0\n", first + "42,1", first + "42,1,",
                     first + "42,1,   ", first + "42,,0.9", first + "   ,1,0.9"):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as td:
                run, cmd, env = self._build_single_sample_layout(Path(td), seeds="42")
                pred = run / "pred" / "T1"
                for i in (0, 1):
                    (pred / f"T1_sample{i}.cif").write_text("V1")
                (pred / "T1_ranking_scores.csv").write_text(text)
                result = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("T1_ranking_scores.csv", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual((run / "eval" / "lookup.txt").read_text().strip(), "scoring in progress")

    def test_single_sample_seed_normalization(self):
        cases = [
            ("42", "42"),
            (" 42 ", "42"),
            ("-1", "-1"),
            (42, "42"),
            ([42], "42"),
            ([" -7 "], "-7"),
            (None, "0"),
            ("", "0"),
            ("the input's", "0"),
        ]
        for declared, expected in cases:
            with self.subTest(seeds=declared), tempfile.TemporaryDirectory() as td:
                run, cmd, env = self._build_single_sample_layout(Path(td), seeds=declared)
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"seeds={declared!r}: {r.stdout}\n{r.stderr}")
                with (run / "eval" / "run" / "prediction_reference.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["seed"], expected)

    def test_single_sample_forwarded_seeds(self):
        cases = [
            ({"extra": ["--samples=1", "--seed=66"]}, "66"),
            ({"extra": ["--seeds=9007199254740993"]}, "9007199254740993"),
            ({"seeds": "66", "extra": ["--seed=66"]}, "66"),
            ({"extra": ["--samples=1"]}, "0"),
            ({"extra": "--seed=66"}, None),
            ({"extra": ["--seed="]}, None),
            ({"seeds": "42", "extra": ["--seed=66"]}, None),
            ({"extra": ["--seeds=42,66"]}, None),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as td:
                run, cmd, env = self._build_single_sample_layout(Path(td), seeds="the input's")
                meta = run / "run.json"
                meta.write_text(json.dumps({**json.loads(meta.read_text()), **flags}))
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if expected is None:
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn("seed", r.stderr)
                else:
                    self.assertEqual(r.returncode, 0, r.stderr)
                    with (run / "eval/run/prediction_reference.csv").open() as f:
                        self.assertEqual(next(csv.DictReader(f))["seed"], expected)

    def test_single_sample_rejects_multiple_or_invalid_seeds(self):
        for bad in ("42,66", [42, 66], [], "abc", "42.5", True, 10**309, [10**309]):
            with self.subTest(seeds=bad), tempfile.TemporaryDirectory() as td:
                _, cmd, env = self._build_single_sample_layout(Path(td), seeds=bad)
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0, f"seeds={bad!r} unexpectedly succeeded")
                self.assertNotIn("Traceback", r.stderr)

    def test_single_sample_raw_json_float_and_bool_seeds(self):
        valid = [
            ('{"targets": ["T1"], "seeds": 9007199254740993.0}', "9007199254740993"),
            ('{"targets": ["T1"], "seeds": [9007199254740993.0]}', "9007199254740993"),
            ('{"targets": ["T1"], "seeds": "9007199254740993.0"}', "9007199254740993"),
            ('{"targets": ["T1"], "seeds": ["9007199254740993.0"]}', "9007199254740993"),
        ]
        for raw_json, expected in valid:
            with self.subTest(raw_json=raw_json), tempfile.TemporaryDirectory() as td:
                run, cmd, env = self._build_single_sample_layout(Path(td), seeds="0")
                (run / "run.json").write_text(raw_json, encoding="utf-8")
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"raw_json={raw_json}: {r.stdout}\n{r.stderr}")
                with (run / "eval" / "run" / "prediction_reference.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["seed"], expected)

        invalid = [
            '{"targets": ["T1"], "seeds": 1.0000000000000001}',
            '{"targets": ["T1"], "seeds": [1.0000000000000001]}',
            '{"targets": ["T1"], "seeds": [true]}',
            '{"targets": ["T1"], "seeds": [false]}',
        ]
        for raw_json in invalid:
            with self.subTest(raw_json=raw_json), tempfile.TemporaryDirectory() as td:
                run, cmd, env = self._build_single_sample_layout(Path(td), seeds="0")
                (run / "run.json").write_text(raw_json, encoding="utf-8")
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0, f"raw_json={raw_json} unexpectedly succeeded")
                self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
