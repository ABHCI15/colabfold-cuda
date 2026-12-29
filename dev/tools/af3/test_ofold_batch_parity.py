"""Pure-CPU unit tests for dev/tools/af3/ofold_batch_parity.py."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "ofold_batch_parity.py"


def load_mod():
    fake_af3 = types.ModuleType("alphafold3")
    fake_common = types.ModuleType("alphafold3.common")
    fake_common.folding_input = types.SimpleNamespace()
    fake_const = types.ModuleType("alphafold3.constants")
    fake_const.decoded_ccd = types.SimpleNamespace()
    fake_model = types.ModuleType("alphafold3.model")
    fake_pipe = types.ModuleType("alphafold3.model.pipeline")
    fake_pipe.ofold_features = types.SimpleNamespace()
    stubs = {
        "alphafold3": fake_af3,
        "alphafold3.common": fake_common,
        "alphafold3.constants": fake_const,
        "alphafold3.model": fake_model,
        "alphafold3.model.pipeline": fake_pipe,
    }
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("ofold_batch_parity_under_test", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


class OfoldBatchParityTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_mod()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_nan_and_same_sign_inf_fail_float_comparison(self):
        for ours, ref in (
            (np.array([np.nan, 0.0], dtype=np.float32), np.array([0.0, 0.0], dtype=np.float32)),
            (np.array([0.0, 0.0], dtype=np.float32), np.array([np.nan, 0.0], dtype=np.float32)),
            (np.array([np.inf, 0.0], dtype=np.float32), np.array([np.inf, 0.0], dtype=np.float32)),
            (np.array([-np.inf, 0.0], dtype=np.float32), np.array([-np.inf, 0.0], dtype=np.float32)),
        ):
            with self.subTest(ours=ours.tolist(), ref=ref.tolist()):
                rows, bad = self.mod.compare(
                    {"ofold.reference_positions": ours},
                    lambda k, r=ref: r if k == "reference_positions" else None,
                    1e-5,
                )
                self.assertTrue(bad, rows)
                self.assertIn("differ", rows[0][1])

    def test_integer_field_with_nan_reference_reports_diff_without_crashing(self):
        rows, bad = self.mod.compare(
            {"ofold.token_mask": np.array([1, 0], dtype=np.int32)},
            lambda k: np.array([np.nan, 0.0], dtype=np.float64) if k == "token_mask" else None,
            1e-5,
        )
        self.assertTrue(bad, rows)
        self.assertIn("1 differ", rows[0][1])

    def test_invalid_tolerance_rejected(self):
        native = {"ofold.reference_positions": np.array([10.0, 0.0], dtype=np.float32)}
        ref = lambda k: np.array([0.0, 0.0], dtype=np.float32) if k == "reference_positions" else None
        for bad_tol in (float("nan"), float("inf"), -1e-5):
            with self.subTest(tol=bad_tol), self.assertRaises(ValueError):
                self.mod.compare(native, ref, bad_tol)

    def test_read_bin_handles_blank_lines_and_rejects_truncated_slices(self):
        (self.root / "model.idx").write_text("\nm ofold.tokens 2\n\ni ofold.token_mask 0 2\n\n", encoding="utf-8")
        np.array([1, 1], dtype=np.int32).view("<u4").tofile(self.root / "model.bin")
        got = self.mod.read_bin(str(self.root))
        self.assertEqual(got["ofold.tokens"], 2.0)
        self.assertEqual(got["ofold.token_mask"].tolist(), [1, 1])

        np.array([1], dtype=np.int32).view("<u4").tofile(self.root / "model.bin")
        with self.assertRaises(ValueError):
            self.mod.read_bin(str(self.root))

    def test_main_rejects_nonfinite_or_negative_tol(self):
        for flag in ("--tol=nan", "--tol=inf", "--tol=-1"):
            buf = io.StringIO()
            with self.subTest(flag=flag), contextlib.redirect_stdout(buf), \
                    mock.patch.object(sys, "argv", ["ofold_batch_parity.py", str(self.root), "job.json", flag]):
                with self.assertRaises(SystemExit) as exc:
                    self.mod.main()
            self.assertEqual(exc.exception.code, 1)
            self.assertIn("--tol", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
