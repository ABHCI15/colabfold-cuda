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

    def _run_main_with_genuine(self, genuine_arrays):
        (self.root / "model.idx").write_text(
            "m ofold.tokens 2\n"
            "i ofold.token_mask 0 2\n"
            "t ofold.reference_positions 2 6\n",
            encoding="utf-8",
        )
        words = np.concatenate([
            np.array([1, 1], dtype=np.int32).view("<u4"),
            np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32).view("<u4"),
        ])
        words.tofile(self.root / "model.bin")
        job_path = self.root / "job.json"
        job_path.write_text("{}", encoding="utf-8")
        npz_path = self.root / "genuine.npz"
        np.savez(npz_path, **genuine_arrays)

        jax_feat = {k: None for k in self.mod.FIELDS}
        jax_feat["token_mask"] = np.array([1, 1], dtype=np.int32)
        jax_feat["reference_positions"] = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        jax_feat["template"] = {k: None for k in self.mod.TEMPLATE}
        fake_af3 = types.ModuleType("alphafold3")
        fake_common = types.ModuleType("alphafold3.common")
        fake_common.folding_input = types.SimpleNamespace(
            Input=types.SimpleNamespace(from_json=lambda text: {"raw": text})
        )
        fake_const = types.ModuleType("alphafold3.constants")
        fake_const.decoded_ccd = types.SimpleNamespace(get_ccd=lambda: {})
        fake_model = types.ModuleType("alphafold3.model")
        fake_pipe = types.ModuleType("alphafold3.model.pipeline")
        fake_pipe.ofold_features = types.SimpleNamespace(
            featurise=lambda job, ccd, augment=False: (jax_feat, None)
        )
        stubs = {
            "alphafold3": fake_af3,
            "alphafold3.common": fake_common,
            "alphafold3.constants": fake_const,
            "alphafold3.model": fake_model,
            "alphafold3.model.pipeline": fake_pipe,
        }
        buf = io.StringIO()
        argv = ["ofold_batch_parity.py", str(self.root), str(job_path), f"--genuine={npz_path}"]
        with mock.patch.dict(sys.modules, stubs), contextlib.redirect_stdout(buf), \
                mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit) as exc:
                self.mod.main()
        return exc.exception.code, buf.getvalue()

    def test_main_genuine_mismatch_exits_nonzero(self):
        code, out = self._run_main_with_genuine({
            "token_mask": np.array([[0, 0]], dtype=np.int32),
            "reference_positions": np.array([[[999.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=np.float32),
        })
        self.assertEqual(code, 1, out)
        self.assertIn("differ", out)

    def test_main_genuine_empty_dump_exits_nonzero(self):
        code, out = self._run_main_with_genuine({"unrelated_key": np.array([[1]], dtype=np.int32)})
        self.assertEqual(code, 1, out)
        self.assertIn("no non-empty matching fields", out)

    def test_main_genuine_zero_element_only_dump_exits_nonzero(self):
        orig_read = self.mod.read_bin
        with mock.patch.object(
            self.mod,
            "read_bin",
            side_effect=lambda d: {**orig_read(d), "ofold.msa_tokens": np.empty(0, dtype=np.int32)},
        ):
            code, out = self._run_main_with_genuine({"msa_tokens": np.empty((1, 0, 2), dtype=np.int32)})
            self.assertEqual(code, 1, out)
            self.assertIn("no non-empty matching fields", out)
            # Empty optional field alongside a populated matching field still passes.
            code2, out2 = self._run_main_with_genuine({
                "msa_tokens": np.empty((1, 0, 2), dtype=np.int32),
                "token_mask": np.array([[1, 1]], dtype=np.int32),
            })
            self.assertEqual(code2, 0, out2)

    def test_main_rejects_bare_genuine_flag_and_unknown_options(self):
        for bad_argv in (
            ["ofold_batch_parity.py", str(self.root), "job.json", "--genuine", "dump.npz"],
            ["ofold_batch_parity.py", str(self.root), "job.json", "--unknown=1"],
            ["ofold_batch_parity.py", str(self.root)],
        ):
            buf = io.StringIO()
            with self.subTest(argv=bad_argv), contextlib.redirect_stdout(buf), \
                    mock.patch.object(sys, "argv", bad_argv):
                with self.assertRaises(SystemExit) as exc:
                    self.mod.main()
            self.assertEqual(exc.exception.code, 1, buf.getvalue())

    def test_main_genuine_exact_match_exits_zero(self):
        code, out = self._run_main_with_genuine({
            "token_mask": np.array([[1, 1]], dtype=np.int32),
            "reference_positions": np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=np.float32),
        })
        self.assertEqual(code, 0, out)
        self.assertIn("exact", out)

    def test_read_bin_rejects_non_4byte_aligned_model_bin(self):
        (self.root / "model.idx").write_text("i ofold.token_mask 0 1\n", encoding="utf-8")
        for nbytes in (1, 5, 7):
            with self.subTest(nbytes=nbytes):
                (self.root / "model.bin").write_bytes(b"\x00" * nbytes)
                with self.assertRaisesRegex(ValueError, "multiple of 4"):
                    self.mod.read_bin(str(self.root))

    def test_read_bin_rejects_substring_unknown_tags_bad_arity_and_nonfinite_meta(self):
        np.array([1, 2], dtype=np.int32).view("<u4").tofile(self.root / "model.bin")
        bad_lines = (
            ("substring_ti", "ti ofold.token_mask 0 2\n"),
            ("unknown_tag", "x ofold.token_mask 0 2\n"),
            ("truncated_m", "m ofold.tokens\n"),
            ("extra_m", "m ofold.tokens 2 3\n"),
            ("nan_m", "m ofold.tokens nan\n"),
            ("inf_m", "m ofold.tokens inf\n"),
            ("bad_float_m", "m ofold.tokens abc\n"),
            ("truncated_t", "t ofold.reference_positions 0\n"),
            ("extra_i", "i ofold.token_mask 0 2 99\n"),
            ("bad_int_i", "i ofold.token_mask 0 two\n"),
            ("neg_off", "i ofold.token_mask -1 1\n"),
            ("neg_len", "i ofold.token_mask 0 -1\n"),
        )
        for label, content in bad_lines:
            with self.subTest(case=label):
                (self.root / "model.idx").write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.mod.read_bin(str(self.root))

    def test_compare_handles_non_array_native_value_without_attribute_error(self):
        rows, bad = self.mod.compare(
            {"ofold.token_mask": 2.0},
            lambda k: np.array([1, 1], dtype=np.int32) if k == "token_mask" else None,
            1e-5,
        )
        self.assertTrue(bad, rows)
        self.assertEqual(rows, [("token_mask", "NOT_ARRAY")])

    def test_main_rejects_non_numeric_tol_cleanly(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), \
                mock.patch.object(sys, "argv", ["ofold_batch_parity.py", str(self.root), "job.json", "--tol=abc"]):
            with self.assertRaises(SystemExit) as exc:
                self.mod.main()
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("--tol", buf.getvalue())

    def test_main_genuine_guards_zero_dim_and_empty_batch_arrays(self):
        cases = (
            ("scalar_0d", {"token_mask": np.array(1, dtype=np.int32)}),
            ("empty_batch", {"token_mask": np.empty((0, 2), dtype=np.int32)}),
            (
                "mixed_valid_and_0d",
                {
                    "token_mask": np.array([[1, 1]], dtype=np.int32),
                    "reference_positions": np.array(0.0, dtype=np.float32),
                },
            ),
            (
                "mixed_valid_and_empty_batch",
                {
                    "token_mask": np.array([[1, 1]], dtype=np.int32),
                    "reference_positions": np.empty((0, 2, 3), dtype=np.float32),
                },
            ),
        )
        for label, arrays in cases:
            with self.subTest(case=label):
                code, out = self._run_main_with_genuine(arrays)
                self.assertEqual(code, 1, out)
                self.assertIn("BAD_SHAPE", out)

    def test_main_formats_non_integer_and_nonfinite_metadata_safely(self):
        orig_read = self.mod.read_bin
        with mock.patch.object(
            self.mod,
            "read_bin",
            side_effect=lambda d: {
                **orig_read(d),
                "ofold.scale": 1.5,
                "ofold.nan_meta": float("nan"),
                "ofold.inf_meta": float("inf"),
            },
        ):
            code, out = self._run_main_with_genuine({
                "token_mask": np.array([[1, 1]], dtype=np.int32),
                "reference_positions": np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=np.float32),
            })
        self.assertEqual(code, 0, out)
        self.assertIn("'ofold.scale': 1.5", out)
        self.assertIn("'ofold.tokens': 2", out)


if __name__ == "__main__":
    unittest.main()
