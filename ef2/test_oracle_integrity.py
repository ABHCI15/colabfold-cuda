"""CPU-only EF2 oracle read_native/write_native integrity regressions."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

if __package__:
    from . import oracle
else:
    HERE = str(Path(__file__).resolve().parent)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import oracle


class NativeDumpTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / "model.idx"
        self.data = self.root / "model.bin"
        np.array([7, 11, 19], dtype=np.int32).tofile(self.data)

    def check_invalid(self, entry, pattern="res_type"):
        self.index.write_text(entry + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, pattern):
            oracle.read_native(self.root)

    def test_truncated_whole_words(self):
        self.check_invalid("i res_type 1 3")

    def test_truncated_partial_bytes(self):
        self.data.write_bytes(self.data.read_bytes()[:-1])
        self.check_invalid("i res_type 0 3")

    def test_negative_offset_cannot_read_from_end(self):
        self.check_invalid("i res_type -2 1")

    def test_negative_length_cannot_drop_last_word(self):
        self.check_invalid("i res_type 0 -1")

    def test_duplicate_cannot_replace_tensor_or_meta(self):
        self.check_invalid("i res_type 0 2\ni res_type 2 1")
        self.check_invalid("m o/loops 1\nm o/loops 2", pattern="o/loops")

    def test_unknown_kind_cannot_reinterpret_bits(self):
        self.check_invalid("x res_type 0 3")
        self.check_invalid("f res_type 0 3")

    def test_malformed_lines_raise_value_error(self):
        for bad in (
            "t",
            "m meta/tokens",
            "m meta/tokens 2 extra",
            "t res_type 0",
            "t res_type 0 1 extra",
            "i res_type abc 1",
        ):
            with self.subTest(bad=bad):
                self.index.write_text(bad + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    oracle.read_native(self.root)

    def test_metadata_and_edge_slices(self):
        self.index.write_text(
            "\nm meta/tokens 2\nm o/step0/t_hat 1.5\ni res_type 1 2\nt empty 3 0\n",
            encoding="utf-8",
        )
        got = oracle.read_native(self.root)
        self.assertEqual(got["meta/tokens"], "2")
        self.assertEqual(got["o/step0/t_hat"], "1.5")
        np.testing.assert_array_equal(got["res_type"], [11, 19])
        self.assertEqual(got["empty"].dtype, np.float32)
        self.assertEqual(got["empty"].size, 0)

    def test_failed_export_preserves_the_published_pair(self):
        offset = oracle.write_native(self.root, {"o/coords": [1, 2]}, {"o/loops": 1})
        self.assertEqual(offset, 2)
        before = self.index.read_bytes(), self.data.read_bytes()
        # Same byte count as the old tensor so an overwritten model.bin would still look valid.
        with self.assertRaises((ValueError, TypeError)):
            oracle.write_native(self.root, {"o/lm_z": [8, 9], "o/coords": ["bad"]}, {"o/loops": 2})
        self.assertEqual((self.index.read_bytes(), self.data.read_bytes()), before)
        got = oracle.read_native(self.root)
        np.testing.assert_array_equal(got["o/coords"], [1, 2])
        self.assertEqual(got["o/loops"], "1")

    def check_interrupted_backup(self, source):
        oracle.write_native(self.root, {"old": [1, 2]}, {"o/steps": 4})
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        replace = Path.replace

        def interrupt(src, dest):
            if dest == self.index:
                self.assertTrue(self.data.is_file())
                self.assertEqual(self.data.read_bytes(), before["model.bin"])
            result = replace(src, dest)
            if src == source:
                raise KeyboardInterrupt
            return result

        with mock.patch.object(Path, "replace", interrupt), self.assertRaises(KeyboardInterrupt):
            oracle.write_native(self.root, {"new": [8, 9]}, {"o/steps": 8})
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)
        got = oracle.read_native(self.root)
        np.testing.assert_array_equal(got["old"], [1, 2])
        self.assertEqual(got["o/steps"], "4")

    def test_interrupt_after_index_backup(self):
        self.check_interrupted_backup(self.index)

    def test_interrupt_after_binary_backup(self):
        self.check_interrupted_backup(self.data)

    def test_failed_binary_publish_and_restore_keep_the_previous_pair(self):
        oracle.write_native(self.root, {"old": [1, 2]}, {"o/loops": 3})
        before = self.index.read_bytes(), self.data.read_bytes()
        replace = Path.replace
        attempts = []

        def block_binary(src, dest):
            if dest == self.data:
                attempts.append(src)
                raise OSError("binary destination unavailable")
            return replace(src, dest)

        with mock.patch.object(Path, "replace", block_binary), self.assertRaises(OSError) as error:
            oracle.write_native(self.root, {"new": [8, 9]}, {"o/loops": 4})
        self.assertEqual(len(attempts), 2)
        self.assertFalse(self.index.exists())
        self.assertFalse(self.data.exists())
        backup = attempts[-1].parent
        self.assertTrue(backup.is_dir())
        self.assertEqual(list(self.root.iterdir()), [backup])
        self.assertIn(f"oracle rollback failed. Remaining backups are in {backup}", str(error.exception))
        self.assertEqual(((backup / "model.idx").read_bytes(), (backup / "model.bin").read_bytes()), before)
        np.testing.assert_array_equal(oracle.read_native(backup)["old"], [1, 2])

    def test_blocked_index_restores_old_binary(self):
        self.index.mkdir()
        before = self.data.read_bytes()
        with self.assertRaises(OSError):
            oracle.write_native(self.root, {"new": [0.5]}, {})
        self.assertEqual(self.data.read_bytes(), before)

    def test_blocked_first_index_leaves_no_unindexed_binary(self):
        dest = self.root / "fresh"
        (dest / "model.idx").mkdir(parents=True)
        with self.assertRaises(OSError):
            oracle.write_native(dest, {"new": [0.5]}, {})
        self.assertFalse((dest / "model.bin").exists())

    def test_successful_replacement_keeps_format_and_sibling_files(self):
        marker = self.root / "other"
        marker.write_bytes(b"keep")
        oracle.write_native(self.root, {"old": [1]}, {"o/loops": 1})
        offset = oracle.write_native(
            self.root,
            {"first": np.arange(6).reshape(2, 3)[:, ::2], "last": [0.5]},
            {"o/loops": 2, "o/steps": 4},
        )
        self.assertEqual(offset, 5)
        self.assertEqual(self.index.read_text(), "t first 0 4\nt last 4 1\nm o/loops 2\nm o/steps 4\n")
        self.assertEqual(self.data.read_bytes(), np.array([0, 2, 3, 5, 0.5], np.float32).tobytes())
        self.assertEqual(marker.read_bytes(), b"keep")
        self.assertEqual(set(self.root.iterdir()), {self.data, self.index, marker})

    def test_nonfinite_metadata_rejected_by_read_native(self):
        self.index.write_text("m meta/model ef2_600m\ni res_type 0 3\n", encoding="utf-8")
        self.assertEqual(oracle.read_native(self.root)["meta/model"], "ef2_600m")
        for bad in ("nan", "NaN", "inf", "-inf", "+inf", "Infinity", "1e999", "-1e999"):
            with self.subTest(bad=bad):
                self.index.write_text(f"m o/step0/t_hat {bad}\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "o/step0/t_hat"):
                    oracle.read_native(self.root)

    def test_partial_trailing_bytes_rejected(self):
        raw = self.data.read_bytes()
        self.data.write_bytes(raw[:-1])
        self.index.write_text("i res_type 0 2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "multiple of 4"):
            oracle.read_native(self.root)
        self.data.write_bytes(raw + b"\x00")
        self.index.write_text("i res_type 0 3\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "multiple of 4"):
            oracle.read_native(self.root)

    def test_little_endian_round_trip_from_big_endian_input(self):
        big = np.array([1.25, -2.5, 0.0, 3.5], dtype=">f4")
        oracle.write_native(self.root, {"vals": big}, {"o/loops": 2})
        expected = big.astype("<f4")
        self.assertEqual(self.data.read_bytes(), expected.tobytes())
        got = oracle.read_native(self.root)
        self.assertEqual(got["vals"].dtype, np.dtype("<f4"))
        np.testing.assert_array_equal(got["vals"], expected)
        self.assertEqual(got["o/loops"], "2")

        ints = np.array([-7, 0, 42], dtype="<i4")
        self.data.write_bytes(ints.tobytes())
        self.index.write_text("i res_type 0 3\n", encoding="utf-8")
        got_int = oracle.read_native(self.root)
        self.assertEqual(got_int["res_type"].dtype, np.dtype("<i4"))
        np.testing.assert_array_equal(got_int["res_type"], ints)

    def test_write_native_rejects_nonfinite_without_overwriting_valid_dump(self):
        oracle.write_native(self.root, {"o/coords": [1.0, 2.0]}, {"o/loops": 1})
        before = self.index.read_bytes(), self.data.read_bytes()
        for label, bad in (
            ("nan", [1.0, float("nan")]),
            ("inf", [float("inf")]),
            ("ninf", [float("-inf")]),
            ("overflow", np.array([1e39], dtype=np.float64)),
        ):
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, "o/coords"):
                    oracle.write_native(self.root, {"o/coords": bad}, {"o/loops": 2})
                self.assertEqual((self.index.read_bytes(), self.data.read_bytes()), before)
                np.testing.assert_array_equal(oracle.read_native(self.root)["o/coords"], [1.0, 2.0])

    def test_write_native_rejects_invalid_metadata_and_names_without_overwriting(self):
        oracle.write_native(self.root, {"o/coords": [1.0, 2.0]}, {"o/loops": 1})
        before = self.index.read_bytes(), self.data.read_bytes()
        bad_calls = [
            ("meta_nan", {"o/coords": [3.0]}, {"o/step0/t_hat": float("nan")}),
            ("meta_inf", {"o/coords": [3.0]}, {"o/step0/t_hat": float("inf")}),
            ("meta_ninf", {"o/coords": [3.0]}, {"o/step0/t_hat": float("-inf")}),
            ("meta_str_nan", {"o/coords": [3.0]}, {"o/step0/t_hat": "nan"}),
            ("meta_str_inf", {"o/coords": [3.0]}, {"o/step0/t_hat": "1e999"}),
            ("meta_val_space", {"o/coords": [3.0]}, {"o/note": "a b"}),
            ("meta_val_newline", {"o/coords": [3.0]}, {"o/note": "a\nb"}),
            ("meta_val_empty", {"o/coords": [3.0]}, {"o/note": ""}),
            ("meta_val_blank", {"o/coords": [3.0]}, {"o/note": "   "}),
            ("meta_key_empty", {"o/coords": [3.0]}, {"": 1}),
            ("meta_key_space", {"o/coords": [3.0]}, {"bad key": 1}),
            ("meta_key_newline", {"o/coords": [3.0]}, {"bad\nkey": 1}),
            ("meta_dup_tensor", {"o/coords": [3.0]}, {"o/coords": 1}),
            ("tensor_name_empty", {"": [3.0]}, {}),
            ("tensor_name_space", {"bad name": [3.0]}, {}),
            ("tensor_name_newline", {"bad\nname": [3.0]}, {}),
        ]
        for label, tensors, metas in bad_calls:
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    oracle.write_native(self.root, tensors, metas)
                self.assertEqual((self.index.read_bytes(), self.data.read_bytes()), before)
                got = oracle.read_native(self.root)
                np.testing.assert_array_equal(got["o/coords"], [1.0, 2.0])
                self.assertEqual(got["o/loops"], "1")


if __name__ == "__main__":
    unittest.main()
