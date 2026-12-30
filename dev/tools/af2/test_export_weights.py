"""Pure-CPU tests for dev/tools/af2/export_weights.py finiteness and atomic staging."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np


def load_export_weights():
    path = Path(__file__).resolve().with_name("export_weights.py")
    spec = importlib.util.spec_from_file_location("af2_export_weights_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_reference_modules(params, *, int_override=None, float_table_override=None):
    runner = types.ModuleType("alphafold3.af2.runner")
    runner.load_params = lambda models, pdir, with_templates, multimer: [params]

    convert = types.ModuleType("alphafold3.af2.convert")
    convert.convert_monomer_params = lambda p: p

    rc = types.ModuleType("alphafold3.af2.common.residue_constants")
    rc.restype_rigid_group_default_frame = (
        float_table_override if float_table_override is not None
        else np.ones((2, 2), dtype=np.float64)
    )
    rc.restype_atom14_to_rigid_group = (
        int_override if int_override is not None
        else np.array([[0, 1], [2, 3]], dtype=np.int64)
    )
    rc.restype_atom14_rigid_group_positions = np.zeros((2, 3), dtype=np.float32)
    rc.restype_atom14_mask = np.ones((2, 2), dtype=np.float32)

    all_atom = types.ModuleType("alphafold3.af2.model.all_atom")
    all_atom.RESTYPE_ATOM37_TO_ATOM14 = np.array([[0, 1]], dtype=np.int32)
    all_atom.RESTYPE_ATOM37_MASK = np.array([[1.0, 0.0]], dtype=np.float32)
    all_atom.RESTYPE_ATOM14_TO_ATOM37 = np.array([[1, 0]], dtype=np.int32)

    common = types.ModuleType("alphafold3.af2.common")
    common.residue_constants = rc
    model = types.ModuleType("alphafold3.af2.model")
    model.all_atom = all_atom
    af2 = types.ModuleType("alphafold3.af2")
    af2.runner = runner
    af2.convert = convert
    af2.common = common
    af2.model = model
    af3 = types.ModuleType("alphafold3")
    af3.af2 = af2

    return {
        "alphafold3": af3,
        "alphafold3.af2": af2,
        "alphafold3.af2.runner": runner,
        "alphafold3.af2.convert": convert,
        "alphafold3.af2.common": common,
        "alphafold3.af2.common.residue_constants": rc,
        "alphafold3.af2.model": model,
        "alphafold3.af2.model.all_atom": all_atom,
    }


class Af2ExportWeightsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "weights"
        self.out.mkdir()
        self.bin_path = self.out / "model.bin"
        self.idx_path = self.out / "model.idx"
        self.orig_bin = b"ORIGINAL_AF2_BIN_PAYLOAD"
        self.orig_idx = b"t w/orig 0 6\n"
        self.bin_path.write_bytes(self.orig_bin)
        self.idx_path.write_bytes(self.orig_idx)

    def run_export(self, params, *, model="model_1_ptm", int_override=None, float_table_override=None):
        mod = load_export_weights()
        stubs = make_reference_modules(
            params, int_override=int_override, float_table_override=float_table_override
        )
        argv = [
            "export_weights.py",
            "--model", model,
            "--params", str(self.root),
            "--reference", str(self.root),
            "--out", str(self.out),
        ]
        with mock.patch.dict(sys.modules, stubs), \
                mock.patch.object(sys, "argv", argv), \
                mock.patch.object(sys, "path", sys.path.copy()), \
                contextlib.redirect_stdout(io.StringIO()):
            mod.main()

    def test_nonfinite_and_float64_overflow_refused_without_modifying_existing_files(self):
        cases = [
            ("nan", np.array([1.0, np.nan], dtype=np.float32)),
            ("pos_inf", np.array([1.0, np.inf], dtype=np.float32)),
            ("f64_overflow", np.array([1.0, 1e39], dtype=np.float64)),
        ]
        for label, bad_arr in cases:
            with self.subTest(case=label):
                params = {
                    "alphafold/alphafold_iteration/evoformer": {
                        "weights": bad_arr,
                    }
                }
                with self.assertRaisesRegex(ValueError, "w/evoformer/weights"):
                    self.run_export(params)
                self.assertEqual(self.bin_path.read_bytes(), self.orig_bin)
                self.assertEqual(self.idx_path.read_bytes(), self.orig_idx)
                self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["model.bin", "model.idx"])

    def test_int32_overflow_in_constant_table_refused(self):
        params = {"alphafold/alphafold_iteration/evoformer": {"w": np.array([1.0], dtype=np.float32)}}
        bad_int = np.array([0, 2**31], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "c/atom14_to_rigid_group"):
            self.run_export(params, int_override=bad_int)
        self.assertEqual(self.bin_path.read_bytes(), self.orig_bin)
        self.assertEqual(self.idx_path.read_bytes(), self.orig_idx)

    def test_failed_second_replace_rolls_back_model_bin_with_no_residue(self):
        params = {
            "alphafold/alphafold_iteration/evoformer": {
                "weights": np.array([[1.5, -2.5], [3.25, 0.0]], dtype=np.float64),
            }
        }
        real_replace = os.replace
        state = {"bin_committed": False, "idx_failed": False}

        def flaky_replace(src, dst):
            dst_path = Path(dst)
            if dst_path == self.idx_path and not state["idx_failed"]:
                state["idx_failed"] = True
                self.assertTrue(state["bin_committed"], "model.bin should be committed before model.idx")
                self.assertNotEqual(self.bin_path.read_bytes(), self.orig_bin)
                raise OSError("injected model.idx replace failure")
            res = real_replace(src, dst)
            if dst_path == self.bin_path and not state["idx_failed"]:
                state["bin_committed"] = True
            return res

        with mock.patch("os.replace", side_effect=flaky_replace):
            with self.assertRaisesRegex(OSError, "injected model.idx replace failure"):
                self.run_export(params)

        self.assertTrue(state["bin_committed"])
        self.assertTrue(state["idx_failed"])
        self.assertEqual(self.bin_path.read_bytes(), self.orig_bin)
        self.assertEqual(self.idx_path.read_bytes(), self.orig_idx)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["model.bin", "model.idx"])

    def test_valid_finite_weights_write_little_endian_bin_matching_idx(self):
        w = np.array([[1.5, -2.5], [3.25, 0.5]], dtype=">f8")
        params = {"alphafold/alphafold_iteration/evoformer": {"weights": w}}
        self.run_export(params)

        raw = self.bin_path.read_bytes()
        parsed = {}
        metas = {}
        for line in self.idx_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts[0] == "m":
                metas[parts[1]] = parts[2]
            else:
                kind, name, offset, length = parts[0], parts[1], int(parts[2]), int(parts[3])
                dtype = "<i4" if kind == "i" else "<f4"
                parsed[name] = np.frombuffer(raw, dtype=dtype, count=length, offset=offset * 4)

        np.testing.assert_array_equal(parsed["w/evoformer/weights"], w.astype("<f4").ravel())
        np.testing.assert_array_equal(
            parsed["c/atom14_to_rigid_group"],
            np.array([0, 1, 2, 3], dtype="<i4"),
        )
        self.assertEqual(metas["w/evoformer/weights#r"], "2")
        self.assertEqual(metas["w/evoformer/weights#0"], "2")
        self.assertEqual(metas["w/evoformer/weights#1"], "2")
        self.assertEqual(metas["meta/multimer"], "0")
        self.assertEqual(metas["meta/position_scale"], "10.0")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["model.bin", "model.idx"])

    def test_rank0_scalar_vs_rank1_vector_metadata_preserved(self):
        params = {
            "alphafold/alphafold_iteration/evoformer": {
                "scalar": np.array(3.5, dtype=">f8"),
                "vec1": np.array([3.5], dtype=">f8"),
            }
        }
        self.run_export(params)

        raw = self.bin_path.read_bytes()
        parsed = {}
        metas = {}
        for line in self.idx_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts[0] == "m":
                metas[parts[1]] = parts[2]
            else:
                kind, name, offset, length = parts[0], parts[1], int(parts[2]), int(parts[3])
                dtype = "<i4" if kind == "i" else "<f4"
                parsed[name] = np.frombuffer(raw, dtype=dtype, count=length, offset=offset * 4)

        self.assertEqual(metas["w/evoformer/scalar#r"], "0")
        self.assertNotIn("w/evoformer/scalar#0", metas)
        self.assertEqual(metas["w/evoformer/vec1#r"], "1")
        self.assertEqual(metas["w/evoformer/vec1#0"], "1")
        np.testing.assert_array_equal(parsed["w/evoformer/scalar"], np.array([3.5], dtype="<f4"))
        np.testing.assert_array_equal(parsed["w/evoformer/vec1"], np.array([3.5], dtype="<f4"))


if __name__ == "__main__":
    unittest.main()
