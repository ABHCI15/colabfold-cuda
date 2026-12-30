"""Pure-CPU safety tests for dev/tools/export_msap.py finiteness and atomic rollback."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


def load_export_msap():
    path = Path(__file__).resolve().with_name("export_msap.py")
    spec = importlib.util.spec_from_file_location("export_msap_safety_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def float(self):
        return self

    def numpy(self):
        return self._arr


def build_synthetic_checkpoint(overrides=None, include_layers=True):
    C, HEADS, HW = 256, 8, 32
    main_sd = {
        "relative_position_encoding.out_embedder.weight": np.ones((4, 4), dtype=np.float32),
        "token_bond_to_pairwise_feat.1.weight": np.ones((4, 1), dtype=np.float32),
        "msa_init_proj.weight": np.ones((4, 4), dtype=np.float32),
    }

    def add_pwa(prefix):
        main_sd[prefix + "msa_to_values_and_gates.1.weight"] = np.ones((2 * HEADS * HW, 2), dtype=np.float32)
        main_sd[prefix + "msa_to_values_and_gates.0.weight"] = np.ones((2,), dtype=np.float32)
        main_sd[prefix + "msa_to_values_and_gates.0.bias"] = np.zeros((2,), dtype=np.float32)
        main_sd[prefix + "pairwise_repr_to_attn.0.weight"] = np.ones((2,), dtype=np.float32)
        main_sd[prefix + "pairwise_repr_to_attn.0.bias"] = np.zeros((2,), dtype=np.float32)
        main_sd[prefix + "pairwise_repr_to_attn.1.weight"] = np.ones((2, 2), dtype=np.float32)
        main_sd[prefix + "to_out.1.weight"] = np.ones((2, 2), dtype=np.float32)

    def add_transition(prefix):
        main_sd[prefix + "norm.weight"] = np.ones((2,), dtype=np.float32)
        main_sd[prefix + "norm.bias"] = np.zeros((2,), dtype=np.float32)
        main_sd[prefix + "fn.ff.0.weight"] = np.arange(8, dtype=np.float32).reshape(4, 2)
        main_sd[prefix + "fn.ff.2.weight"] = np.ones((2, 2), dtype=np.float32)

    def add_triangle(prefix):
        main_sd[prefix + "norm_in.weight"] = np.ones((2,), dtype=np.float32)
        main_sd[prefix + "norm_in.bias"] = np.zeros((2,), dtype=np.float32)
        main_sd[prefix + "p_in.weight"] = np.ones((2 * C, 2), dtype=np.float32)
        main_sd[prefix + "g_in.weight"] = np.ones((2 * C, 2), dtype=np.float32)
        main_sd[prefix + "norm_out.weight"] = np.ones((2,), dtype=np.float32)
        main_sd[prefix + "norm_out.bias"] = np.zeros((2,), dtype=np.float32)
        main_sd[prefix + "p_out.weight"] = np.ones((2, 2), dtype=np.float32)
        main_sd[prefix + "g_out.weight"] = np.ones((2, 2), dtype=np.float32)

    if include_layers:
        p = "core_stack.layers.0."
        add_pwa(p + "0.")
        add_transition(p + "1.")
        q = p + "2.opm."
        main_sd[q + "norm.weight"] = np.ones((2,), dtype=np.float32)
        main_sd[q + "norm.bias"] = np.zeros((2,), dtype=np.float32)
        main_sd[q + "q_proj.weight"] = np.ones((2, 2), dtype=np.float32)
        main_sd[q + "k_proj.weight"] = np.ones((2, 2), dtype=np.float32)
        for nm in ("q", "k"):
            main_sd[q + f"{nm}_norm.weight"] = np.ones((2,), dtype=np.float32)
            main_sd[q + f"{nm}_norm.bias"] = np.zeros((2,), dtype=np.float32)
        for nm in ("q1", "k1", "q2", "k2"):
            main_sd[q + f"lambda_{nm}"] = np.ones((2,), dtype=np.float32)
        main_sd[q + "to_left_hidden.weight"] = np.ones((2, 2), dtype=np.float32)
        main_sd[q + "to_right_hidden.weight"] = np.ones((2, 2), dtype=np.float32)
        main_sd[q + "to_pairwise_repr.weight"] = np.ones((4, 2), dtype=np.float32)
        main_sd[q + "to_pairwise_repr.bias"] = np.zeros((4,), dtype=np.float32)
        add_triangle(p + "3.tri_mult_outgoing.")
        add_triangle(p + "3.tri_mult_incoming.")
        add_transition(p + "3.pairwise_transition.")

    add_pwa("core_stack.final_msa_pwa.")
    add_transition("core_stack.final_msa_transition.")

    main_sd["lm_head.init_ln.weight"] = np.ones((2,), dtype=np.float32)
    main_sd["lm_head.init_ln.bias"] = np.zeros((2,), dtype=np.float32)
    main_sd["lm_head.dense.weight"] = np.ones((4, 2), dtype=np.float32)
    main_sd["lm_head.dense.bias"] = np.zeros((4,), dtype=np.float32)
    main_sd["lm_head.pre_logit_norm.weight"] = np.ones((2,), dtype=np.float32)
    main_sd["lm_head.pre_logit_norm.bias"] = np.zeros((2,), dtype=np.float32)
    main_sd["lm_head.weight"] = np.ones((2, 2), dtype=np.float32)
    main_sd["lm_head.bias"] = np.zeros((2,), dtype=np.float32)

    contact_sd = {
        "contact_head.init_ln.weight": np.ones((2,), dtype=np.float32),
        "contact_head.init_ln.bias": np.zeros((2,), dtype=np.float32),
        "contact_head.weight": np.ones((1, 2), dtype=np.float32),
        "contact_head.bias": np.zeros((2,), dtype=np.float32),
    }
    confind_sd = {
        "confind_contact_head.init_ln.weight": np.ones((2,), dtype=np.float32),
        "confind_contact_head.init_ln.bias": np.zeros((2,), dtype=np.float32),
        "confind_contact_head.weight": np.ones((1, 2), dtype=np.float32),
        "confind_contact_head.bias": np.zeros((2,), dtype=np.float32),
    }

    if overrides:
        for k, v in overrides.items():
            if k in contact_sd:
                contact_sd[k] = v
            elif k in confind_sd:
                confind_sd[k] = v
            else:
                main_sd[k] = v

    return {
        "model_cuex.bin": {k: FakeTensor(v) for k, v in main_sd.items()},
        "contact.bin": {k: FakeTensor(v) for k, v in contact_sd.items()},
        "confind_contact.bin": {k: FakeTensor(v) for k, v in confind_sd.items()},
    }


class ExportMsapSafetyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ckpt = self.root / "ckpt"
        self.ckpt.mkdir()
        for name in ("model_cuex.bin", "contact.bin", "confind_contact.bin"):
            (self.ckpt / name).write_bytes(b"stub")
        self.out = self.root / "out"
        self.out.mkdir()
        self.bin_path = self.out / "model.bin"
        self.idx_path = self.out / "model.idx"
        self.orig_bin = b"ORIGINAL_MSAP_BIN"
        self.orig_idx = b"t f/msap/old 0 4\n"
        self.bin_path.write_bytes(self.orig_bin)
        self.idx_path.write_bytes(self.orig_idx)

    def run_export(self, checkpoint_map, *, lambda_val=None):
        mod = load_export_msap()

        def fake_load(path, map_location=None, weights_only=None):
            return checkpoint_map[Path(path).name]

        def fake_tensor(val, dtype=None):
            out_val = val if lambda_val is None else lambda_val
            return SimpleNamespace(float=lambda: float(out_val))

        torch_stub = SimpleNamespace(
            bfloat16="bfloat16",
            load=fake_load,
            tensor=fake_tensor,
        )
        with mock.patch.dict(sys.modules, {"torch": torch_stub}), \
                contextlib.redirect_stdout(io.StringIO()):
            mod.main([str(self.out), f"--weights={self.ckpt}"])

    def test_nonfinite_tensor_refused_leaving_existing_files_unchanged(self):
        for label, bad_val in [
            ("nan", np.array([np.nan, 1.0], dtype=np.float32)),
            ("inf", np.array([np.inf, 1.0], dtype=np.float32)),
            ("f64_overflow", np.array([1e39, 1.0], dtype=np.float64)),
        ]:
            with self.subTest(case=label):
                ckpt = build_synthetic_checkpoint({"lm_head.bias": bad_val})
                with self.assertRaisesRegex(ValueError, "f/msap/lm/logitsBias"):
                    self.run_export(ckpt)
                self.assertEqual(self.bin_path.read_bytes(), self.orig_bin)
                self.assertEqual(self.idx_path.read_bytes(), self.orig_idx)
                self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["model.bin", "model.idx"])

    def test_nonfinite_metadata_and_missing_core_layers_refused(self):
        ckpt = build_synthetic_checkpoint()
        with self.assertRaisesRegex(ValueError, "meta/opmLambdaInit/0"):
            self.run_export(ckpt, lambda_val=float("nan"))
        self.assertEqual(self.bin_path.read_bytes(), self.orig_bin)
        self.assertEqual(self.idx_path.read_bytes(), self.orig_idx)

        no_layers = build_synthetic_checkpoint(include_layers=False)
        with self.assertRaisesRegex(ValueError, r"core_stack\.layers"):
            self.run_export(no_layers)
        self.assertEqual(self.bin_path.read_bytes(), self.orig_bin)
        self.assertEqual(self.idx_path.read_bytes(), self.orig_idx)

    def test_failed_idx_replace_rolls_back_model_bin_with_zero_residue(self):
        ckpt = build_synthetic_checkpoint()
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
                self.run_export(ckpt)

        self.assertTrue(state["bin_committed"])
        self.assertTrue(state["idx_failed"])
        self.assertEqual(self.bin_path.read_bytes(), self.orig_bin)
        self.assertEqual(self.idx_path.read_bytes(), self.orig_idx)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["model.bin", "model.idx"])

    def test_valid_synthetic_checkpoint_exports_little_endian_weights(self):
        relpos = np.arange(16, dtype=">f4").reshape(4, 4)
        ckpt = build_synthetic_checkpoint({"relative_position_encoding.out_embedder.weight": relpos})
        self.run_export(ckpt)

        raw = self.bin_path.read_bytes()
        idx_lines = self.idx_path.read_text(encoding="utf-8").splitlines()
        tensors = {}
        metas = {}
        for line in idx_lines:
            parts = line.split()
            if parts[0] == "t":
                _, name, offset, count = parts
                tensors[name] = np.frombuffer(raw, dtype="<f4", count=int(count), offset=int(offset) * 4)
            elif parts[0] == "m":
                metas[parts[1]] = parts[2]

        np.testing.assert_array_equal(tensors["f/msap/relpos"], relpos.T.astype("<f4").ravel())
        self.assertEqual(metas["meta/depth"], "1")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["model.bin", "model.idx"])


if __name__ == "__main__":
    unittest.main()
