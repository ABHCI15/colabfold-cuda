import importlib.util
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def _load_mod():
    spec = importlib.util.spec_from_file_location("check_multigpu", HERE / "check-multigpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CheckMultigpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_mod()

    def test_fold_rejects_nonfinite_and_malformed_metrics(self):
        args = types.SimpleNamespace(model="")
        cases = [
            "fold 1: trunk nan ms diffusion 1.0 ms confidence 1.0 ms, total 2.0 ms\nmean pLDDT 90.0 pTM 0.85\n",
            "fold 1: trunk 1.0 ms diffusion inf ms confidence 1.0 ms, total 2.0 ms\nmean pLDDT 90.0 pTM 0.85\n",
            "fold 1: trunk 1.0 ms diffusion 1.0 ms confidence 1.0 ms, total 3.0 ms\nmean pLDDT nan pTM 0.85\n",
            "fold 1: trunk 1.0 ms diffusion 1.0 ms confidence 1.0 ms, total 3.0 ms\nmean pLDDT 90.0 pTM inf\n",
            "fold 1: trunk 1.2.3 ms diffusion 1.0 ms confidence 1.0 ms, total 3.0 ms\nmean pLDDT 90.0 pTM 0.85\n",
            "fold 1: trunk 1.0 ms diffusion 1.0 ms confidence 1.0 ms, total 3.0 ms\nmean pLDDT 90.1.2 pTM 0.85\n",
        ]
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "out.pdb"

            def fake_run(cmd, capture_output, text, cwd):
                out_file.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")
                return subprocess.CompletedProcess(cmd, 0, stdout=current_log, stderr="")

            with mock.patch.object(self.mod, "rank_uuids", return_value=set()):
                for current_log in cases:
                    with self.subTest(log=current_log):
                        with mock.patch.object(self.mod.subprocess, "run", side_effect=fake_run):
                            res = self.mod.fold(args, 1, [], out_file)
                        self.assertFalse(res["ok"])
                        self.assertIn("error", res)

                # Healthy finite log still passes.
                current_log = (
                    "fold 1: trunk 10.5 ms diffusion 20.5 ms confidence 5.0 ms, total 36.0 ms\n"
                    "mean pLDDT 91.2 pTM 0.88\n"
                )
                with mock.patch.object(self.mod.subprocess, "run", side_effect=fake_run):
                    res = self.mod.fold(args, 1, [], out_file)
                self.assertTrue(res["ok"])
                self.assertAlmostEqual(res["total_ms"], 36.0)
                self.assertAlmostEqual(res["plddt"], 91.2)
                self.assertAlmostEqual(res["ptm"], 0.88)

    def test_gpu_count_returns_zero_on_nvidia_smi_failure(self):
        fake = subprocess.CompletedProcess(["nvidia-smi", "-L"], 1, stdout="GPU 0: Fake GPU\n", stderr="driver error")
        with mock.patch.dict(self.mod.os.environ, {}, clear=False):
            self.mod.os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with mock.patch.object(self.mod.subprocess, "run", return_value=fake):
                self.assertEqual(self.mod.gpu_count(), 0)

    def test_chains_handles_short_lines_altloc_and_endmdl(self):
        pdb = (
            "MODEL        1\n"
            "ATOM      1  CA  ALA\n"  # short line (< 22 cols), must not raise IndexError
            "ATOM      2  CA AALA A   1       0.000   0.000   0.000  1.00 90.00           C\n"
            "ATOM      3  CA BVAL A   1       0.000   0.000   0.000  1.00 90.00           C\n"
            "ATOM      4  CA  GLY A   2       3.800   0.000   0.000  1.00 90.00           C\n"
            "ENDMDL\n"
            "MODEL        2\n"
            "ATOM      5  CA  LEU A   1       0.000   0.000   0.000  1.00 90.00           C\n"
            "ENDMDL\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.pdb"
            p.write_text(pdb, encoding="utf-8")
            self.assertEqual(self.mod.chains(p), {"A": "AG"})


if __name__ == "__main__":
    unittest.main()
