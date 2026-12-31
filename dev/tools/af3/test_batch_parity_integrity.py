"""CPU-only checks for false matches using the synthetic native and JAX batch fixture."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import test_batch_parity as fixtures
else:
    import test_batch_parity as fixtures


class BatchIntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mod = fixtures.load_mod()
        self.native, self.meta, self.tensors, self.jax = fixtures.make_matching_case(self.root)

    def compare(self, *args):
        fixtures.write_native(self.native, self.meta, self.tensors)
        dump = self.root / "dump.json"
        dump.write_text(json.dumps({"inputs": self.jax}), encoding="utf-8")
        return fixtures.run_cli(self.mod, self.native, dump, *args)

    def expect_difference(self, field, *args):
        code, output = self.compare(*args)
        self.assertEqual(code, 1, output)
        self.assertIn(field, output)
        self.assertNotIn("every compared field identical", output)

    def test_nan_tolerance_cannot_hide_displaced_atom(self):
        self.jax["ref_pos"]["data"][0] = 10.0
        self.expect_difference("--ref-pos-tol", "--ref-pos-tol=nan")

    def test_overflow_tolerance_cannot_hide_displaced_atom(self):
        self.jax["ref_pos"]["data"][0] = 10.0
        self.expect_difference("--ref-pos-tol", "--ref-pos-tol=1e999")

    def test_finite_tolerance_includes_boundary_only(self):
        self.jax["ref_pos"]["data"][0] = 0.25
        code, output = self.compare("--ref-pos-tol=0.25")
        self.assertEqual(code, 0, output)
        self.expect_difference("DIFF ref_pos:", "--ref-pos-tol=0.249")

    def test_msa_pool_depth_cannot_disagree_with_packed_rows(self):
        self.meta["batch.sequences"] = 2
        self.expect_difference("batch.sequences")

    def test_msa_depth_excludes_jax_padding_and_is_not_the_draw_cap(self):
        self.meta.update({"batch.sequences": 1, "batch.numMsa": 512})
        for field in ("msa", "deletion_matrix", "msa_mask"):
            self.jax[field]["shape"][0] += 1
            self.jax[field]["data"].extend([0, 0])
        code, output = self.compare()
        self.assertEqual(code, 0, output)

    def test_live_query_mask_tail_without_indices_cannot_disappear(self):
        mask = self.jax["tokens_to_queries:gather_mask"]
        mask["shape"] = [2, 32]
        mask["data"].extend([1] + [0] * 31)
        self.expect_difference("DIFF tokens_to_queries: shape")

    def test_matched_dead_query_padding_is_allowed(self):
        for suffix in ("gather_idxs", "gather_mask"):
            field = self.jax["tokens_to_queries:" + suffix]
            field["shape"] = [2, 32]
            field["data"].extend([0] * 32)
        code, output = self.compare()
        self.assertEqual(code, 0, output)

    def set_padded_template(self, repeat):
        self.meta.update({"template.passes": 2, "template.0.repeat": 1, "template.1.repeat": repeat})
        self.jax["template_aatype"]["data"][2:] = [0] * 6

    def test_missing_repeated_template_cannot_be_replaced_with_zeros(self):
        self.set_padded_template(3)
        self.expect_difference("template.1.aatype")

    def test_positive_fraction_cannot_disable_a_missing_template(self):
        self.set_padded_template(0.5)
        self.expect_difference("template.1.repeat")

    def test_negative_fraction_cannot_disable_a_missing_template(self):
        self.set_padded_template(-0.5)
        self.expect_difference("template.1.repeat")

    def test_nonfinite_repeat_on_missing_template(self):
        for repeat in (float("nan"), float("inf"), -float("inf")):
            self.set_padded_template(repeat)
            self.expect_difference("template.1.repeat")

    def test_fractional_repeat_with_a_real_tensor_cannot_be_truncated(self):
        self.meta["template.0.repeat"] = 4.5
        self.expect_difference("template.0.repeat")

    def test_fractional_pass_count_cannot_be_truncated(self):
        self.meta["template.passes"] = 1.5
        self.expect_difference("template.passes")

    def test_fractional_slot_count_cannot_be_truncated(self):
        self.meta["template.templates"] = 4.5
        self.expect_difference("template.templates")

    def test_real_repeated_zero_template_is_valid(self):
        self.set_padded_template(3)
        self.tensors["template.1.aatype"] = ("i", np.zeros(2, dtype=np.int32))
        code, output = self.compare()
        self.assertEqual(code, 0, output)

    def test_zero_repeat_does_not_require_an_active_template(self):
        self.meta.update({"template.passes": 2, "template.1.repeat": 0})
        code, output = self.compare()
        self.assertEqual(code, 0, output)

    def test_padding_without_declared_passes_remains_valid(self):
        self.meta["template.0.repeat"] = 1
        del self.meta["template.passes"]
        self.jax["template_aatype"]["data"][2:] = [0] * 6
        code, output = self.compare()
        self.assertEqual(code, 0, output)

    def test_unknown_flag_rejected_and_space_separated_ref_pos_tol_works(self):
        self.expect_difference("unknown option", "--ref_pos_tol=999")
        self.jax["ref_pos"]["data"][0] = 0.25
        code, output = self.compare("--ref-pos-tol", "0.25")
        self.assertEqual(code, 0, output)
        self.expect_difference("--ref-pos-tol", "--ref-pos-tol")

    def test_template_slot_undercount_cannot_pass(self):
        self.meta.update({"template.templates": 1, "template.passes": 1, "template.0.repeat": 4})
        self.expect_difference("template.templates")

    def test_fractional_batch_dimensions_cannot_be_truncated(self):
        for key, bad in (("batch.tokens", 2.5), ("batch.dense", 24.9), ("batch.subsets", 1.7)):
            with self.subTest(key=key):
                saved = self.meta[key]
                self.meta[key] = bad
                try:
                    self.expect_difference(key)
                finally:
                    self.meta[key] = saved

    def test_read_bin_rejects_unaligned_size_and_malformed_idx_records(self):
        # Trailing unaligned bytes in model.bin must raise ValueError.
        d_unaligned = self.root / "bin_unaligned"
        d_unaligned.mkdir()
        (d_unaligned / "model.idx").write_text("t x 0 1\n", encoding="utf-8")
        (d_unaligned / "model.bin").write_bytes(b"\x00" * 5)
        with self.assertRaises(ValueError):
            self.mod.read_bin(str(d_unaligned))

        # Unknown record kinds and wrong field arity must raise ValueError.
        bad_lines = (
            ("unknown_kind", "x foo 0 1\n"),
            ("meta_too_short", "m foo\n"),
            ("meta_too_long", "m foo 1 2\n"),
            ("tensor_too_short", "t foo 0\n"),
            ("tensor_too_long", "t foo 0 1 extra\n"),
            ("int_too_long", "i foo 0 1 extra\n"),
        )
        for label, line in bad_lines:
            with self.subTest(case=label):
                d = self.root / f"bin_{label}"
                d.mkdir()
                (d / "model.idx").write_text(line, encoding="utf-8")
                (d / "model.bin").write_bytes(b"\x00" * 4)
                with self.assertRaises(ValueError):
                    self.mod.read_bin(str(d))

        # Valid little-endian <f4 and <i4 decoding.
        d_le = self.root / "bin_le"
        d_le.mkdir()
        (d_le / "model.idx").write_text("t f 0 1\ni n 1 1\n", encoding="utf-8")
        (d_le / "model.bin").write_bytes(
            np.array([1.5], dtype="<f4").tobytes() + np.array([-7], dtype="<i4").tobytes()
        )
        got = self.mod.read_bin(str(d_le))
        self.assertEqual(got["f"].dtype, np.dtype("<f4"))
        self.assertEqual(got["n"].dtype, np.dtype("<i4"))
        self.assertEqual(got["f"].tolist(), [1.5])
        self.assertEqual(got["n"].tolist(), [-7])

    def test_missing_or_misshapen_msa_packed_reports_diff_cleanly(self):
        del self.tensors["batch.msaPacked"]
        self.expect_difference("DIFF msaPacked:")

        self.tensors["batch.msaPacked"] = ("i", np.array([1, 2, 3], dtype=np.int32))
        self.expect_difference("DIFF msaPacked:")

    def test_zero_token_count_msa_reports_diff_cleanly(self):
        self.meta["batch.tokens"] = 0
        dense = int(self.meta["batch.dense"])
        for k in ("aatype", "asym_id", "entity_id", "sym_id", "residue_index", "token_index",
                  "seq_mask", "is_dna", "is_rna", "is_ligand", "deletion_mean"):
            self.jax[k] = {"shape": [0], "data": []}
        self.jax["profile"] = {"shape": [0, 31], "data": []}
        for k in ("ref_mask", "ref_element", "ref_charge", "ref_space_uid", "pred_dense_atom_mask"):
            self.jax[k] = {"shape": [0, dense], "data": []}
        self.jax["ref_atom_name_chars"] = {"shape": [0, dense, 4], "data": []}
        self.jax["ref_pos"] = {"shape": [0, dense, 3], "data": []}
        for k in list(self.tensors):
            if k.startswith("batch.") and k != "batch.msaPacked":
                kind, arr = self.tensors[k]
                self.tensors[k] = (kind, np.zeros(0, dtype=arr.dtype))
        self.tensors["batch.msaPacked"] = ("i", np.zeros(0, dtype=np.int32))
        self.expect_difference("DIFF msaPacked:")

    def test_batch_sequences_must_be_finite_exact_integer_scalar(self):
        # Tensor array stored under batch.sequences (1-element or multi-element).
        for arr in (np.array([1], dtype=np.int32), np.array([1, 2], dtype=np.int32)):
            with self.subTest(arr=arr.tolist()):
                self.tensors["batch.sequences"] = ("i", arr)
                try:
                    self.expect_difference("DIFF batch.sequences:")
                finally:
                    del self.tensors["batch.sequences"]

        # Non-integer, negative, and non-finite metadata values.
        for bad in (1.5, -1.0, float("nan"), float("inf"), -float("inf")):
            with self.subTest(bad=bad):
                self.meta["batch.sequences"] = bad
                try:
                    self.expect_difference("DIFF batch.sequences:")
                finally:
                    del self.meta["batch.sequences"]


if __name__ == "__main__":
    unittest.main()
