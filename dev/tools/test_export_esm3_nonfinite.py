"""Pure-CPU regression tests ensuring dev/tools/export_esm3.py rejects non-finite weights and emits <f4 scales."""
import importlib.util
import io
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "export_esm3.py"


class FakeTensor:
    def __init__(self, array, dtype_tag="float32"):
        self._arr = np.asarray(array)
        self.dtype = dtype_tag

    def float(self):
        return FakeTensor(self._arr.astype(np.float32), "float32")

    def view(self, target_dtype):
        if target_dtype == "uint16":
            return FakeTensor(self._arr.view(np.uint16), "uint16")
        raise ValueError(target_dtype)

    def numpy(self):
        return self._arr


def load_export_esm3():
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.uint16 = "uint16"
    fake_torch.float32 = "float32"

    modules = {"torch": fake_torch}
    try:
        from compression import zstd as _  # noqa: F401
    except ImportError:
        try:
            import zstandard as _  # noqa: F401
        except ImportError:
            fake_zstd = types.ModuleType("zstandard")
            fake_zstd.ZstdCompressor = lambda **kw: None
            fake_zstd.open = lambda p, mode="wb", **kw: open(p, mode)
            modules["zstandard"] = fake_zstd

    with mock.patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("export_esm3_under_test", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod, fake_torch


class ExportEsm3NonFiniteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_quantize_rejects_nan_and_inf(self):
        mod, _ = load_export_esm3()
        for label, bad_val in (("nan", np.nan), ("inf", np.inf), ("ninf", -np.inf)):
            with self.subTest(bad=label):
                arr = np.ones((128, 4), dtype=np.float32)
                arr[3, 1] = bad_val
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    mod.quantize(FakeTensor(arr))

    def test_quantize_finite_returns_little_endian_f4_scale(self):
        mod, _ = load_export_esm3()
        rng = np.random.default_rng(0)
        arr = rng.standard_normal((128, 8)).astype(np.float32)
        q, scale = mod.quantize(FakeTensor(arr))
        self.assertEqual(q.dtype, np.int8)
        self.assertEqual(q.shape, (128, 8))
        self.assertEqual(scale.dtype, np.dtype("<f4"))
        self.assertTrue(np.isfinite(scale).all())

    def test_write_bundle_rejects_nonfinite_float_bf16_and_int8_tensors(self):
        mod, fake_torch = load_export_esm3()

        # Non-finite float32 tensor in non-quantized path.
        for bad_val in (np.nan, np.inf, -np.inf):
            dest = self.tmp / f"out_f32_{bad_val}"
            arr = np.array([1.0, bad_val], dtype=np.float32)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                mod.write_bundle({"embed/weights": FakeTensor(arr)}, dest, int8=False)
            self.assertFalse(dest.exists())

        # Non-finite bfloat16 bits (0x7fc0 = qNaN, 0x7f80 = +Inf, 0xff80 = -Inf).
        for bits in (0x7FC0, 0x7F80, 0xFF80):
            dest = self.tmp / f"out_bf16_{bits:x}"
            raw = np.array([0x3F80, bits], dtype=np.uint16)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                mod.write_bundle({"embed/weights": FakeTensor(raw, fake_torch.bfloat16)}, dest, int8=False)
            self.assertFalse(dest.exists())

        # Non-finite quantized projection in int8 path.
        dest_q = self.tmp / "out_int8_nan"
        mat = np.ones((128, 4), dtype=np.float32)
        mat[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            mod.write_bundle({"blocks/0/qkv/weights": FakeTensor(mat)}, dest_q, int8=True)
        self.assertFalse(dest_q.exists())

    def test_write_bundle_emits_little_endian_f4_scale_even_from_big_endian_quantize(self):
        mod, _ = load_export_esm3()
        dest = self.tmp / "out_le"
        recorded = {}

        def spy_record(stream, key, value):
            recorded[key] = (value.dtype, bytes(memoryview(np.ascontiguousarray(value)).cast("B")))

        mat = np.ones((128, 4), dtype=np.float32)
        be_scale = np.full((1, 4), 0.5, dtype=">f4")
        q_dummy = np.ones((128, 4), dtype=np.int8)

        with mock.patch.object(mod, "record", side_effect=spy_record), \
                mock.patch.object(mod, "quantize", return_value=(q_dummy, be_scale)), \
                mock.patch.object(mod, "compressed", side_effect=lambda p: io.BytesIO()):
            mod.write_bundle({"blocks/0/qkv/weights": FakeTensor(mat)}, dest, int8=True)

        self.assertTrue(dest.exists())
        dtype, raw_bytes = recorded["blocks/0/qkv/weights__q_scale"]
        self.assertEqual(dtype, np.dtype("<f4"))
        self.assertEqual(raw_bytes, struct.pack("<4f", 0.5, 0.5, 0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
