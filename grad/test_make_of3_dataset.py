"""Pure-CPU unit tests for grad/make_of3_dataset.py."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

GRAD_DIR = Path(__file__).resolve().parent


def load_mod():
    spec = importlib.util.spec_from_file_location("make_of3_dataset_under_test", GRAD_DIR / "make_of3_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    stubs = {"gemmi": types.ModuleType("gemmi")}
    if importlib.util.find_spec("numpy") is None:
        stubs["numpy"] = types.ModuleType("numpy")
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(mod)
    return mod


MOD = load_mod()


class MakeOf3DatasetTests(unittest.TestCase):
    def test_nan_and_nonpositive_resolution_filtered_out(self):
        res_map = {"1NAN": float("nan"), "1NEG": -1.5}
        fake_gemmi = types.SimpleNamespace(
            read_structure=lambda p: types.SimpleNamespace(resolution=res_map[Path(p).stem.upper()])
        )

        with tempfile.TemporaryDirectory() as tmp:
            called = []
            with mock.patch.object(MOD, "gemmi", fake_gemmi), \
                    mock.patch.object(MOD, "fetch", side_effect=lambda pdb, raw: os.path.join(raw, f"{pdb}.cif")), \
                    mock.patch.object(MOD, "release_date", return_value="2020-01-01"), \
                    mock.patch.object(subprocess, "run", side_effect=lambda *a, **k: called.append(a)), \
                    mock.patch.object(sys, "argv", ["make_of3_dataset.py", "--ids=1NAN,1NEG", f"--out={tmp}"]):
                MOD.main()
            self.assertEqual(called, [])

    def test_empty_stdout_and_mmseqs_skipped_when_no_long_proteins(self):
        fake_gemmi = types.SimpleNamespace(
            read_structure=lambda p: types.SimpleNamespace(resolution=2.0)
        )

        with tempfile.TemporaryDirectory() as tmp:
            mmseqs_called = []

            def fake_run(cmd, **kw):
                if cmd[0] == "/fake/mmseqs":
                    mmseqs_called.append(cmd)
                    raise AssertionError("mmseqs must not be invoked when there are no >=10-aa proteins")
                out_dir = Path(cmd[3])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "job.json").write_text(json.dumps({"sequences": [{"rna": {"sequence": "AUGC"}}]}))
                (out_dir / "example.txt").write_text("job.json preferred=1\n")
                # Empty stdout must not raise IndexError.
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(MOD, "gemmi", fake_gemmi), \
                    mock.patch.object(MOD, "fetch", side_effect=lambda pdb, raw: os.path.join(raw, f"{pdb}.cif")), \
                    mock.patch.object(MOD, "release_date", return_value="2020-01-01"), \
                    mock.patch.object(subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(sys, "argv", [
                        "make_of3_dataset.py", "--ids=1RNA", f"--out={tmp}", "--mmseqs=/fake/mmseqs"
                    ]):
                MOD.main()

            self.assertEqual(mmseqs_called, [])
            clusters = (Path(tmp) / "clusters.txt").read_text()
            self.assertIn("1rna 1 rna:AUGC", clusters)

    def test_release_date_ignores_placeholders_and_unquotes_iso_dates(self):
        cases = [
            ([".", "?", "2024-02-30", "2025-01-15"], "2025-01-15"),
            (["'2025-01-15'", '"2022-03-04"'], "2022-03-04"),
            (["'.'", "'?'", " '2020-05-10' ", "2025-01-15"], "2020-05-10"),
            ([".", "?", "2021-9-30", "2024-02-30", "'2025-01-15\""], None),
            ([], None),
        ]
        for values, expected in cases:
            block = types.SimpleNamespace(find_values=lambda _tag, vals=values: list(vals))
            doc = types.SimpleNamespace(sole_block=lambda b=block: b)
            fake_gemmi = types.SimpleNamespace(cif=types.SimpleNamespace(read=lambda _p, d=doc: d))
            with mock.patch.object(MOD, "gemmi", fake_gemmi):
                self.assertEqual(MOD.release_date("dummy.cif"), expected, f"values={values}")

    def test_released_before_blocks_placeholder_and_quoted_post_cutoff_dates(self):
        dates_by_pdb = {
            "1DOT": [".", "2025-01-15"],
            "1QUO": ["'2025-01-15'"],
            "1BAD": [".", "?", "2024-02-30"],
            "1OK1": ["?", "'2020-05-10'", "2025-01-15"],
        }

        def fake_cif_read(path):
            pdb = Path(path).stem.upper()
            block = types.SimpleNamespace(find_values=lambda _tag, v=dates_by_pdb[pdb]: list(v))
            return types.SimpleNamespace(sole_block=lambda: block)

        fake_gemmi = types.SimpleNamespace(
            read_structure=lambda _p: types.SimpleNamespace(resolution=2.0),
            cif=types.SimpleNamespace(read=fake_cif_read),
        )

        with tempfile.TemporaryDirectory() as tmp:
            built_pdbs = []

            def fake_run(cmd, **kw):
                built_pdbs.append(Path(cmd[2]).stem.upper())
                out_dir = Path(cmd[3])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "job.json").write_text(json.dumps({"sequences": [{"rna": {"sequence": "AUGC"}}]}))
                (out_dir / "example.txt").write_text("job.json preferred=1\n")
                return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

            with mock.patch.object(MOD, "gemmi", fake_gemmi), \
                    mock.patch.object(MOD, "fetch", side_effect=lambda pdb, raw: os.path.join(raw, f"{pdb}.cif")), \
                    mock.patch.object(subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(sys, "argv", [
                        "make_of3_dataset.py", "--ids=1DOT,1QUO,1BAD,1OK1",
                        f"--out={tmp}", "--released-before=2021-09-30",
                    ]):
                MOD.main()

            self.assertEqual(built_pdbs, ["1OK1"])

    def test_cli_rejects_invalid_max_resolution(self):
        for bad in ("nan", "inf", "-inf", "0", "-2.5"):
            with tempfile.TemporaryDirectory() as tmp:
                with mock.patch.object(
                    MOD, "fetch", side_effect=AssertionError(f"--max-resolution={bad} reached fetch")
                ), mock.patch.object(
                    sys, "argv", ["make_of3_dataset.py", "--ids=1ABC", f"--out={tmp}", f"--max-resolution={bad}"]
                ):
                    with self.assertRaises(SystemExit, msg=f"--max-resolution={bad} was not rejected"):
                        MOD.main()

    def test_cli_rejects_invalid_released_before(self):
        for bad in ("2021-9-30", "2021-02-30", "not-a-date", "'2021-09-30'", " 2021-09-30 "):
            with tempfile.TemporaryDirectory() as tmp:
                with mock.patch.object(
                    MOD, "fetch", side_effect=AssertionError(f"--released-before={bad!r} reached fetch")
                ), mock.patch.object(
                    sys, "argv", ["make_of3_dataset.py", "--ids=1ABC", f"--out={tmp}", f"--released-before={bad}"]
                ):
                    with self.assertRaises(SystemExit, msg=f"--released-before={bad!r} was not rejected"):
                        MOD.main()

    def test_case_variant_duplicates_deduplicated_and_preserve_cluster_weight(self):
        fake_gemmi = types.SimpleNamespace(
            read_structure=lambda p: types.SimpleNamespace(resolution=2.0)
        )
        with tempfile.TemporaryDirectory() as tmp:
            built_calls = []

            def fake_run(cmd, **kw):
                built_calls.append(cmd[3])
                out_dir = Path(cmd[3])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "job.json").write_text(json.dumps({"sequences": [{"rna": {"sequence": "AUGC"}}]}))
                (out_dir / "example.txt").write_text("job.json preferred=1 weight=3.0\n")
                return subprocess.CompletedProcess(cmd, 0, "ok\n", "")

            with mock.patch.object(MOD, "gemmi", fake_gemmi), \
                    mock.patch.object(MOD, "fetch", side_effect=lambda pdb, raw: os.path.join(raw, f"{pdb}.cif")), \
                    mock.patch.object(MOD, "release_date", return_value="2020-01-01"), \
                    mock.patch.object(subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(sys, "argv", [
                        "make_of3_dataset.py", "--ids=1BRS,1brs,1BrS", "--val=6MRR,6mrr", f"--out={tmp}"
                    ]):
                MOD.main()

            self.assertEqual(len(built_calls), 2, f"duplicate PDBs were built multiple times: {built_calls}")
            train_lines = [l for l in (Path(tmp) / "train.txt").read_text().splitlines() if l.strip()]
            self.assertEqual(len(train_lines), 1)
            self.assertIn("weight=3", train_lines[0])
            val_lines = [l for l in (Path(tmp) / "val.txt").read_text().splitlines() if l.strip()]
            self.assertEqual(len(val_lines), 1)

    def test_ids_val_overlap_aborts_before_fetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                MOD, "fetch", side_effect=AssertionError("overlap between --ids and --val reached fetch")
            ), mock.patch.object(
                sys, "argv", ["make_of3_dataset.py", "--ids=1BRS,2XYZ", "--val=1brs", f"--out={tmp}"]
            ):
                with self.assertRaises(SystemExit) as cm:
                    MOD.main()
            self.assertIn("1brs", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
