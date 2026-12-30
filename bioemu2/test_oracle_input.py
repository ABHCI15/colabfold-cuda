"""Pure-CPU unit tests for bioemu2/oracle_input.py."""
import base64
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest import mock

import oracle_input


class OracleInputTests(unittest.TestCase):
    def test_decode_rejects_unsupported_dtype_and_shape_mismatch(self):
        f64_b64 = base64.b64encode(struct.pack("<d", 1.5)).decode("ascii")
        # (each by its own message: one float64 read as float32 is two values, which the shape check refuses too)
        with self.assertRaisesRegex(ValueError, "unsupported oracle array dtype"):
            oracle_input.decode({"dtype": "f64", "shape": [1], "b64": f64_b64})

        f32_two = base64.b64encode(struct.pack("<2f", 1.0, 2.0)).decode("ascii")
        with self.assertRaisesRegex(ValueError, "does not match shape"):
            oracle_input.decode({"dtype": "f32", "shape": [3], "b64": f32_two})

        # Valid f32 and i32 still decode cleanly.
        self.assertEqual(list(oracle_input.decode({"dtype": "f32", "shape": [2], "b64": f32_two})), [1.0, 2.0])
        i32_two = base64.b64encode(struct.pack("<2i", 7, -3)).decode("ascii")
        self.assertEqual(list(oracle_input.decode({"dtype": "i32", "shape": [2], "b64": i32_two})), [7, -3])

    def test_failed_export_preserves_existing_model_bin_and_idx(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)
            bin_path = os.path.join(out_dir, "model.bin")
            idx_path = os.path.join(out_dir, "model.idx")
            orig_bin = struct.pack("<2f", 42.0, 99.0)
            orig_idx = "t o/prev 0 2\n"
            with open(bin_path, "wb") as f:
                f.write(orig_bin)
            with open(idx_path, "w") as f:
                f.write(orig_idx)

            dump_path = os.path.join(tmp, "dump.json")
            bad_dump = {
                "stages": {
                    "first": [1.0, 2.0],
                    "second": {"dtype": "f64", "shape": [1], "b64": base64.b64encode(struct.pack("<d", 1.5)).decode("ascii")},
                }
            }
            with open(dump_path, "w") as f:
                json.dump(bad_dump, f)

            with mock.patch.object(sys, "argv", ["oracle_input.py", dump_path, out_dir]):
                with self.assertRaisesRegex(ValueError, "unsupported oracle array dtype"):
                    oracle_input.main()

            self.assertEqual(open(bin_path, "rb").read(), orig_bin)
            self.assertEqual(open(idx_path).read(), orig_idx)
            self.assertEqual(sorted(os.listdir(out_dir)), ["model.bin", "model.idx"])

    def test_js_float_of_preserves_intentional_nan_string_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            dump_path = os.path.join(tmp, "dump.json")
            with open(dump_path, "w", encoding="utf-8") as f:
                json.dump({"stages": {"seq": "1a 2", "sigma": 0.5}}, f)

            with mock.patch.object(sys, "argv", ["oracle_input.py", dump_path, out_dir]):
                oracle_input.main()

            with open(os.path.join(out_dir, "model.idx"), encoding="utf-8") as f:
                idx_lines = f.read().splitlines()
            self.assertEqual(idx_lines, ["t o/seq 0 4", "m o/sigma 0.5"])
            with open(os.path.join(out_dir, "model.bin"), "rb") as f:
                vals = struct.unpack("<4f", f.read())
            self.assertEqual(vals[0], 1.0)
            self.assertNotEqual(vals[1], vals[1])  # intentional NaN from js_float_of('a')
            self.assertEqual(vals[2], 0.0)
            self.assertEqual(vals[3], 2.0)

    def _write_valid_dump(self, tmp):
        dump_path = os.path.join(tmp, "dump.json")
        with open(dump_path, "w", encoding="utf-8") as f:
            json.dump({"stages": {"new_stage": [1.5, 2.5, 3.5], "sigma": 2.0}}, f)
        return dump_path

    def test_second_replace_failure_restores_existing_pair_cleanly(self):
        for exc_type, after_rename in ((OSError, False), (KeyboardInterrupt, False), (KeyboardInterrupt, True)):
            with self.subTest(exc=exc_type.__name__, after_rename=after_rename):
                with tempfile.TemporaryDirectory() as tmp:
                    out_dir = os.path.join(tmp, "out")
                    os.makedirs(out_dir)
                    bin_path = os.path.join(out_dir, "model.bin")
                    idx_path = os.path.join(out_dir, "model.idx")
                    orig_bin = struct.pack("<2f", 42.0, 99.0)
                    orig_idx = "t o/prev 0 2\n"
                    with open(bin_path, "wb") as f:
                        f.write(orig_bin)
                    with open(idx_path, "w", encoding="utf-8", newline="\n") as f:
                        f.write(orig_idx)
                    dump_path = self._write_valid_dump(tmp)

                    real_replace = os.replace
                    tripped = False

                    def fail_idx_publish(src, dst):
                        nonlocal tripped
                        if not tripped and os.path.abspath(os.fspath(dst)) == os.path.abspath(idx_path):
                            tripped = True
                            if after_rename:
                                real_replace(src, dst)
                            raise exc_type("simulated model.idx replace failure")
                        return real_replace(src, dst)

                    with mock.patch.object(sys, "argv", ["oracle_input.py", dump_path, out_dir]):
                        with mock.patch.object(os, "replace", side_effect=fail_idx_publish):
                            with self.assertRaises(exc_type):
                                oracle_input.main()

                    self.assertTrue(tripped)
                    with open(bin_path, "rb") as f:
                        self.assertEqual(f.read(), orig_bin)
                    with open(idx_path, encoding="utf-8") as f:
                        self.assertEqual(f.read(), orig_idx)
                    self.assertEqual(sorted(os.listdir(out_dir)), ["model.bin", "model.idx"])

    def test_second_replace_failure_cleans_up_fresh_directory(self):
        for exc_type, after_rename in ((OSError, False), (KeyboardInterrupt, True)):
            with self.subTest(exc=exc_type.__name__, after_rename=after_rename):
                with tempfile.TemporaryDirectory() as tmp:
                    out_dir = os.path.join(tmp, "fresh")
                    idx_path = os.path.join(out_dir, "model.idx")
                    dump_path = self._write_valid_dump(tmp)

                    real_replace = os.replace
                    tripped = False

                    def fail_idx_publish(src, dst):
                        nonlocal tripped
                        if not tripped and os.path.abspath(os.fspath(dst)) == os.path.abspath(idx_path):
                            tripped = True
                            if after_rename:
                                real_replace(src, dst)
                            raise exc_type("simulated model.idx replace failure")
                        return real_replace(src, dst)

                    with mock.patch.object(sys, "argv", ["oracle_input.py", dump_path, out_dir]):
                        with mock.patch.object(os, "replace", side_effect=fail_idx_publish):
                            with self.assertRaises(exc_type):
                                oracle_input.main()

                    self.assertTrue(tripped)
                    self.assertEqual(os.listdir(out_dir), [])


if __name__ == "__main__":
    unittest.main()
