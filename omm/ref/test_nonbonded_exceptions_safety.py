"""Pure-CPU safety regression tests for omm/ref/nonbonded.py exception and parameter validation."""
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


def _make_system(N=3, ei=None, ej=None, eqq=None, esig=None, eeps=None, eps=None, q=None, sig=None):
    ei = np.array([] if ei is None else ei, dtype=np.int32)
    ej = np.array([] if ej is None else ej, dtype=np.int32)
    E = len(ei)
    return dict(
        N=N,
        box=np.array([3.0, 3.0, 3.0], dtype=np.float64),
        rc=0.9,
        pos=np.array([[0.1 * i, 0.2, 0.3] for i in range(N)], dtype=np.float64),
        q=np.zeros(N, dtype=np.float64) if q is None else np.asarray(q, dtype=np.float64),
        sig=np.full(N, 0.3, dtype=np.float64) if sig is None else np.asarray(sig, dtype=np.float64),
        eps=np.full(N, 0.2, dtype=np.float64) if eps is None else np.asarray(eps, dtype=np.float64),
        ei=ei,
        ej=ej,
        eqq=np.zeros(E, dtype=np.float64) if eqq is None else np.asarray(eqq, dtype=np.float64),
        esig=np.full(E, 0.3, dtype=np.float64) if esig is None else np.asarray(esig, dtype=np.float64),
        eeps=np.zeros(E, dtype=np.float64) if eeps is None else np.asarray(eeps, dtype=np.float64),
    )


def _pack_ommsys(d):
    N = int(d['N'])
    E = len(d['ei'])
    buf = bytearray()
    buf += struct.pack('<3i', 0x4f4d4d31, N, E)
    buf += struct.pack('<5d', d['box'][0], d['box'][1], d['box'][2], d['rc'], 5e-4)
    buf += np.asarray(d['pos'], dtype='<f8').tobytes()
    buf += np.asarray(d['q'], dtype='<f8').tobytes()
    buf += np.asarray(d['sig'], dtype='<f8').tobytes()
    buf += np.asarray(d['eps'], dtype='<f8').tobytes()
    buf += np.asarray(d['ei'], dtype='<i4').tobytes()
    buf += np.asarray(d['ej'], dtype='<i4').tobytes()
    buf += np.asarray(d['eqq'], dtype='<f8').tobytes()
    buf += np.asarray(d['esig'], dtype='<f8').tobytes()
    buf += np.asarray(d['eeps'], dtype='<f8').tobytes()
    buf += np.zeros((N, 3), dtype='<f8').tobytes()
    buf += struct.pack('<d', 0.0)
    return bytes(buf)


class TestNonbondedExceptionsSafety(unittest.TestCase):
    def test_negative_exception_index_rejected_instead_of_wraparound(self):
        d = _make_system(N=3, ei=[-1], ej=[0], eqq=[0.5], esig=[0.3], eeps=[0.1])
        with self.assertRaises(ValueError):
            nonbonded.short_range(d, _DummyEsp(), d['pos'])
        with self.assertRaises(ValueError):
            nonbonded.exceptions(d, _DummyEsp(), d['pos'])
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'neg_idx.ommsys'
            p.write_bytes(_pack_ommsys(d))
            with self.assertRaises(ValueError):
                nonbonded.load(str(p))

    def test_oob_and_self_exception_indices_rejected(self):
        for ei, ej in (([0], [3]), ([3], [0]), ([1], [1])):
            with self.subTest(ei=ei, ej=ej):
                d = _make_system(N=3, ei=ei, ej=ej)
                with self.assertRaises(ValueError):
                    nonbonded.short_range(d, _DummyEsp(), d['pos'])
                with self.assertRaises(ValueError):
                    nonbonded.exceptions(d, _DummyEsp(), d['pos'])
                with tempfile.TemporaryDirectory() as td:
                    p = pathlib.Path(td) / 'bad_idx.ommsys'
                    p.write_bytes(_pack_ommsys(d))
                    with self.assertRaises(ValueError):
                        nonbonded.load(str(p))

    def test_negative_eps_and_negative_eeps_rejected(self):
        d_neg_eps = _make_system(N=2, eps=[-0.2, 0.2])
        with self.assertRaises(ValueError):
            nonbonded.short_range(d_neg_eps, _DummyEsp(), d_neg_eps['pos'])
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'neg_eps.ommsys'
            p.write_bytes(_pack_ommsys(d_neg_eps))
            with self.assertRaises(ValueError):
                nonbonded.load(str(p))

        d_neg_eeps = _make_system(N=2, ei=[0], ej=[1], eeps=[-0.1])
        with self.assertRaises(ValueError):
            nonbonded.exceptions(d_neg_eeps, _DummyEsp(), d_neg_eeps['pos'])
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'neg_eeps.ommsys'
            p.write_bytes(_pack_ommsys(d_neg_eeps))
            with self.assertRaises(ValueError):
                nonbonded.load(str(p))

    def test_nonfinite_atom_and_exception_parameters_rejected(self):
        cases = [
            ('pos', lambda d: d['pos'].__setitem__((0, 0), np.nan)),
            ('q', lambda d: d['q'].__setitem__(0, np.inf)),
            ('sig', lambda d: d['sig'].__setitem__(0, np.nan)),
            ('eps', lambda d: d['eps'].__setitem__(0, np.inf)),
            ('eqq', lambda d: d['eqq'].__setitem__(0, np.nan)),
            ('esig', lambda d: d['esig'].__setitem__(0, -np.inf)),
            ('eeps', lambda d: d['eeps'].__setitem__(0, np.nan)),
        ]
        for label, mutate in cases:
            with self.subTest(field=label):
                d = _make_system(N=2, ei=[0], ej=[1], eqq=[0.1], esig=[0.3], eeps=[0.05])
                mutate(d)
                with self.assertRaises(ValueError):
                    nonbonded.short_range(d, _DummyEsp(), d['pos'])
                with self.assertRaises(ValueError):
                    nonbonded.exceptions(d, _DummyEsp(), d['pos'])
                with tempfile.TemporaryDirectory() as td:
                    p = pathlib.Path(td) / f'bad_{label}.ommsys'
                    p.write_bytes(_pack_ommsys(d))
                    with self.assertRaises(ValueError):
                        nonbonded.load(str(p))

    def test_valid_zero_eps_and_exceptions_still_work(self):
        d = _make_system(N=2, ei=[0], ej=[1], eqq=[0.0], esig=[0.3], eeps=[0.0], eps=[0.0, 0.2])
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / 'ok.ommsys'
            p.write_bytes(_pack_ommsys(d))
            loaded = nonbonded.load(str(p))
        Es, Fs, npairs = nonbonded.short_range(loaded, _DummyEsp(), loaded['pos'])
        Ex, Fx = nonbonded.exceptions(loaded, _DummyEsp(), loaded['pos'])
        self.assertEqual(npairs, 0)
        self.assertTrue(np.isfinite(Es) and np.isfinite(Ex))
        self.assertTrue(np.all(np.isfinite(Fs)) and np.all(np.isfinite(Fx)))


if __name__ == '__main__':
    unittest.main()
