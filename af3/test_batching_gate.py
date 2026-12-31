"""Check that the GPU gate detects replayed seeds in later batches, without a GPU."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("batching_gate", Path(__file__).with_name("test_batching.py"))
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class SampleReferenceTests(unittest.TestCase):
    def test_later_and_tail_samples_are_compared(self):
        with tempfile.TemporaryDirectory() as directory:
            actual, expected = (Path(directory) / name for name in ("actual.pdb", "expected.pdb"))

            def write(stem, index, coordinate):
                path = stem.with_name(stem.stem + f"_sample{index}.pdb")
                path.write_text(f"ATOM      1  CA  ALA A   1    {coordinate:8.3f}{0.:8.3f}{0.:8.3f}  1.00 90.00           C\n")

            for index in range(17):
                write(actual, index, float(index * 10))
                write(expected, index, float(index * 10))
            gate.compare_samples(actual, expected, 17)
            for bad_index in (5, 10, 15, 16):
                write(actual, bad_index, 0.)
                with self.assertRaisesRegex(AssertionError, f"sample {bad_index}:"):
                    gate.compare_samples(actual, expected, 17)
                write(actual, bad_index, float(bad_index * 10))


if __name__ == "__main__":
    unittest.main()
