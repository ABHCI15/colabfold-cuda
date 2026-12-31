import pathlib
import struct
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import nonbonded


class _DummySplit:
    def g(self, s):
        return np.zeros_like(s)

    def chi(self, s):
        return np.zeros_like(s)


class _DummyEsp:
    split = _DummySplit()


class TestNonbondedValidation(unittest.TestCase):
    def _write(self, td, name, data):
        p = pathlib.Path(td) / name
        p.write_bytes(data)
        return str(p)

    def test_load_rejects_bad_magic_negative_counts_and_size_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            # Valid empty system: 52 header + 8 trailing E = 60 bytes
            valid = struct.pack('<3i5d', 0x4f4d4d31, 0, 0, 3.0, 3.0, 3.0, 0.9, 5e-4) + struct.pack('<d', 1.25)
            d = nonbonded.load(self._write(td, 'ok.bin', valid))
            self.assertEqual(d['N'], 0)
            self.assertAlmostEqual(d['E'], 1.25)

            # Invalid magic must raise ValueError even under python -O
            bad_magic = struct.pack('<3i5d', 0x12345678, 0, 0, 3.0, 3.0, 3.0, 0.9, 5e-4) + struct.pack('<d', 1.25)
            with self.assertRaises(ValueError):
                nonbonded.load(self._write(td, 'bad_magic.bin', bad_magic))

            # Negative E must raise ValueError instead of np.frombuffer(-1) EOF consumption
            neg_e = struct.pack('<3i5d', 0x4f4d4d31, 1, -1, 3.0, 3.0, 3.0, 0.9, 5e-4) + b'\x00' * 80
            with self.assertRaises(ValueError):
                nonbonded.load(self._write(td, 'neg_e.bin', neg_e))

            # Truncated / trailing bytes must raise ValueError
            with self.assertRaises(ValueError):
                nonbonded.load(self._write(td, 'short.bin', valid[:-1]))
            with self.assertRaises(ValueError):
                nonbonded.load(self._write(td, 'extra.bin', valid + b'\x00'))

    def test_coincident_atoms_and_cutoff_raise_value_error(self):
        d = dict(
            N=2,
            box=np.array([3.0, 3.0, 3.0]),
            rc=0.9,
            q=np.array([1.0, -1.0]),
            sig=np.array([0.3, 0.3]),
            eps=np.array([0.1, 0.1]),
            ei=np.array([], dtype=np.int32),
            ej=np.array([], dtype=np.int32),
            eqq=np.array([], dtype=np.float64),
            esig=np.array([], dtype=np.float64),
            eeps=np.array([], dtype=np.float64),
        )
        coincident = np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
        with self.assertRaises(ValueError):
            nonbonded.short_range(d, _DummyEsp(), coincident)

        d_ex = dict(
            d,
            ei=np.array([0], dtype=np.int32),
            ej=np.array([1], dtype=np.int32),
            eqq=np.array([0.0]),
            esig=np.array([0.3]),
            eeps=np.array([0.0]),
        )
        with self.assertRaises(ValueError):
            nonbonded.exceptions(d_ex, _DummyEsp(), coincident)

        # Exception past cutoff must raise ValueError (not assert, which -O disables)
        far = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            nonbonded.exceptions(d_ex, _DummyEsp(), far)


if __name__ == '__main__':
    unittest.main()
