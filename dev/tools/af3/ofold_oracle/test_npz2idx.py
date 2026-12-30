"""Pure-CPU unit tests for dev/tools/af3/ofold_oracle/npz2idx.py."""
import importlib.util
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

SCRIPT = Path(__file__).resolve().parent / "npz2idx.py"

FIELDS = [
    "token_mask", "residue_index", "chain_index", "entity_index", "symmetry_index", "token_index",
    "atom_features", "atom_to_token", "atom_mask", "reference_positions", "reference_space_id",
    "atom_token_index", "token_representative_atom_index", "frame_atom_index", "frame_mask",
    "token_features", "reference_mask", "reference_charges", "token_bonds", "msa_tokens",
    "msa_deletion_counts", "atom_is_polymer",
]


def _load_module():
    spec = importlib.util.spec_from_file_location("ofold_npz2idx_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _base_arrays():
    T, A, S = 2, 3, 2
    return {
        "token_mask": np.ones((1, T), dtype=np.bool_),
        "residue_index": np.arange(T, dtype=np.int64)[None, :],
        "chain_index": np.zeros((1, T), dtype=np.int32),
        "entity_index": np.zeros((1, T), dtype=np.int32),
        "symmetry_index": np.zeros((1, T), dtype=np.int32),
        "token_index": np.arange(T, dtype=np.int32)[None, :],
        "atom_features": np.ones((1, A, 4), dtype=np.float32),
        "atom_to_token": np.array([[0, 0, 1]], dtype=np.int32),
        "atom_mask": np.ones((1, A), dtype=np.bool_),
        "reference_positions": np.zeros((1, A, 3), dtype=np.float32),
        "reference_space_id": np.zeros((1, A), dtype=np.int32),
        "atom_token_index": np.array([[0, 0, 1]], dtype=np.int32),
        "token_representative_atom_index": np.array([[0, 2]], dtype=np.int32),
        "frame_atom_index": np.zeros((1, T, 3), dtype=np.int32),
        "frame_mask": np.ones((1, T), dtype=np.bool_),
        "token_features": np.ones((1, T, 5), dtype=np.float32),
        "reference_mask": np.ones((1, A), dtype=np.bool_),
        "reference_charges": np.zeros((1, A), dtype=np.float32),
        "token_bonds": np.zeros((1, T, T), dtype=np.int32),
        "msa_tokens": np.zeros((1, S, T), dtype=np.int32),
        "msa_deletion_counts": np.zeros((1, S, T), dtype=np.float32),
        "atom_is_polymer": np.ones((1, A), dtype=np.bool_),
    }


def _write_npz(path, arrays):
    np.savez(path, **arrays)


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


class Npz2IdxTests(unittest.TestCase):
    def test_cli_arity_validation(self):
        for bad_args in ((), ("only_one.npz",), ("a.npz", "out", "extra")):
            with self.subTest(args=bad_args):
                res = _run_cli(*bad_args)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("usage: npz2idx.py", res.stderr)

    def test_rejects_nonfinite_floats_and_f64_overflow(self):
        for label, bad_val in (
            ("nan", np.array([1.0, np.nan], dtype=np.float32)),
            ("inf", np.array([np.inf, 0.0], dtype=np.float32)),
            ("f64_overflow", np.array([1e39, 1.0], dtype=np.float64)),
        ):
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    src = Path(tmp) / "in.npz"
                    out = Path(tmp) / "out"
                    out.mkdir()
                    orig_bin = b"KEEPBIN!"
                    orig_idx = "m sentinel 1\n"
                    (out / "model.bin").write_bytes(orig_bin)
                    (out / "model.idx").write_text(orig_idx, encoding="utf-8", newline="\n")

                    arrs = _base_arrays()
                    arrs["tap/bad"] = bad_val
                    _write_npz(src, arrs)

                    res = _run_cli(src, out)
                    self.assertNotEqual(res.returncode, 0)
                    self.assertEqual((out / "model.bin").read_bytes(), orig_bin)
                    self.assertEqual((out / "model.idx").read_text(encoding="utf-8"), orig_idx)
                    self.assertEqual(sorted(p.name for p in out.iterdir()), ["model.bin", "model.idx"])

    def test_rejects_int32_overflow_and_unsupported_dtype(self):
        for label, bad_val in (
            ("i64_pos_overflow", np.array([2**31], dtype=np.int64)),
            ("i64_neg_overflow", np.array([-(2**31) - 1], dtype=np.int64)),
            ("u64_overflow", np.array([2**31], dtype=np.uint64)),
            ("complex64", np.array([1.0 + 2.0j], dtype=np.complex64)),
        ):
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    src = Path(tmp) / "in.npz"
                    out = Path(tmp) / "out"
                    arrs = _base_arrays()
                    arrs["tap/bad"] = bad_val
                    _write_npz(src, arrs)

                    res = _run_cli(src, out)
                    self.assertNotEqual(res.returncode, 0)
                    self.assertFalse((out / "model.bin").exists())
                    self.assertFalse((out / "model.idx").exists())

    def test_missing_required_field_preserves_existing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.npz"
            out = Path(tmp) / "out"
            out.mkdir()
            orig_bin = struct.pack("<2f", 11.0, 22.0)
            orig_idx = "t existing 0 2\n"
            (out / "model.bin").write_bytes(orig_bin)
            (out / "model.idx").write_text(orig_idx, encoding="utf-8", newline="\n")

            arrs = _base_arrays()
            del arrs["token_bonds"]
            _write_npz(src, arrs)

            res = _run_cli(src, out)
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual((out / "model.bin").read_bytes(), orig_bin)
            self.assertEqual((out / "model.idx").read_text(encoding="utf-8"), orig_idx)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["model.bin", "model.idx"])

    def test_valid_export_with_0d_scalar_and_little_endian_payload(self):
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.npz"
            out = Path(tmp) / "out"
            arrs = _base_arrays()
            arrs["scalar"] = np.array(3.5, dtype=">f8")
            arrs["tap/mat"] = np.array([[1.25, -2.5, 4.0], [0.5, 0.0, 8.0]], dtype=">f4")
            arrs["tap/idx"] = np.array([-(2**31), 0, 2**31 - 1], dtype=">i8")
            arrs["atom_index"] = np.array([0, 1, 2], dtype=np.int32)
            _write_npz(src, arrs)

            T, A = mod.convert(src, out)
            self.assertEqual((T, A), (2, 3))
            lines = (out / "model.idx").read_text(encoding="utf-8").splitlines()
            raw = (out / "model.bin").read_bytes()

            entries = {}
            metas = {}
            for line in lines:
                parts = line.split()
                if parts[0] == "m":
                    metas[parts[1]] = parts[2]
                else:
                    entries[parts[1]] = (parts[0], int(parts[2]), int(parts[3]))

            self.assertNotIn("oracle/atom_index", entries)
            self.assertIn("oracle/scalar", entries)
            kind, off, length = entries["oracle/scalar"]
            self.assertEqual((kind, length), ("t", 1))
            self.assertEqual(raw[off * 4:(off + 1) * 4], struct.pack("<f", 3.5))
            # 0-D scalar must retain rank 0 (no bogus #0 dimension entry).
            self.assertNotIn("oracle/scalar#0", metas)

            self.assertEqual(metas.get("oracle/tap/mat#0"), "2")
            self.assertEqual(metas.get("oracle/tap/mat#1"), "3")
            kind_i, off_i, len_i = entries["oracle/tap/idx"]
            self.assertEqual((kind_i, len_i), ("i", 3))
            self.assertEqual(
                raw[off_i * 4:(off_i + len_i) * 4],
                struct.pack("<3i", -(2**31), 0, 2**31 - 1),
            )
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["model.bin", "model.idx"])

    def test_injected_idx_replace_failure_rolls_back_existing_and_fresh(self):
        mod = _load_module()
        for existing, exc_type, after_rename in (
            (True, OSError, False),
            (True, KeyboardInterrupt, True),
            (False, OSError, False),
            (False, KeyboardInterrupt, True),
        ):
            with self.subTest(existing=existing, exc=exc_type.__name__, after_rename=after_rename):
                with tempfile.TemporaryDirectory() as tmp:
                    src = Path(tmp) / "in.npz"
                    out = Path(tmp) / "out"
                    _write_npz(src, _base_arrays())

                    orig_bin = struct.pack("<2f", 7.0, 9.0)
                    orig_idx = "t prev 0 2\n"
                    if existing:
                        out.mkdir()
                        (out / "model.bin").write_bytes(orig_bin)
                        (out / "model.idx").write_text(orig_idx, encoding="utf-8", newline="\n")

                    idx_path = out / "model.idx"
                    real_replace = os.replace
                    tripped = False

                    def fail_idx_publish(src_p, dst_p):
                        nonlocal tripped
                        if not tripped and os.path.abspath(os.fspath(dst_p)) == os.path.abspath(os.fspath(idx_path)):
                            tripped = True
                            if after_rename:
                                real_replace(src_p, dst_p)
                            raise exc_type("simulated model.idx replace failure")
                        return real_replace(src_p, dst_p)

                    with mock.patch.object(os, "replace", side_effect=fail_idx_publish):
                        with self.assertRaises(exc_type):
                            mod.convert(src, out)

                    self.assertTrue(tripped)
                    if existing:
                        self.assertEqual((out / "model.bin").read_bytes(), orig_bin)
                        self.assertEqual((out / "model.idx").read_text(encoding="utf-8"), orig_idx)
                        self.assertEqual(sorted(p.name for p in out.iterdir()), ["model.bin", "model.idx"])
                    else:
                        self.assertEqual(list(out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
