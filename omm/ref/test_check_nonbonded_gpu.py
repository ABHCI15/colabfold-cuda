"""Pure-CPU regression tests for omm/ref/check_nonbonded_gpu.py."""
import importlib.util
import io
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np

SCRIPT_PATH = Path(__file__).resolve().parent / 'check_nonbonded_gpu.py'


def _load_mod():
    spec = importlib.util.spec_from_file_location('check_nonbonded_gpu_under_test', SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_nbtest_bin(path, n, F, E):
    buf = bytearray()
    buf += struct.pack('<i', n)
    buf += np.asarray(F, dtype='<f8').tobytes()
    buf += struct.pack('<d', E)
    Path(path).write_bytes(bytes(buf))


def _write_ommsys(path, box=(3.0, 3.0, 3.0), F_ref=None, E_ref=0.0):
    N = 2
    pos = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype='<f8')
    q = np.array([0.0, 0.0], dtype='<f8')
    sig = np.array([0.3, 0.3], dtype='<f8')
    eps = np.array([0.0, 0.0], dtype='<f8')
    F = np.zeros((N, 3), dtype='<f8') if F_ref is None else np.asarray(F_ref, dtype='<f8')
    buf = bytearray()
    buf += struct.pack('<3i5d', 0x4f4d4d31, N, 0, box[0], box[1], box[2], 0.9, 5e-4)
    buf += pos.tobytes() + q.tobytes() + sig.tobytes() + eps.tobytes()
    buf += F.tobytes() + struct.pack('<d', E_ref)
    Path(path).write_bytes(bytes(buf))


class TestCheckNonbondedGpuSafety(unittest.TestCase):
    def test_parse_mesh_validation(self):
        mod = _load_mod()
        self.assertEqual(mod.parse_mesh('system info\nmesh 32 x 32 x 32 (P=5)\n'), [32, 32, 32])
        for bad in (
            'no mesh line here',
            'mesh 32 x 32 (P=5)',
            'mesh 32 x 32 x 32 x 32 (P=5)',
            'mesh 0 x 32 x 32 (P=5)',
            'mesh -8 x 32 x 32 (P=5)',
            'mesh 32 x bad x 32 (P=5)',
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    mod.parse_mesh(bad)

    def test_read_nbtest_bin_validation(self):
        mod = _load_mod()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ok = tdp / 'ok.bin'
            F = np.array([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]], dtype='<f8')
            _write_nbtest_bin(ok, 2, F, -4.5)
            n, F_out, E_out = mod.read_nbtest_bin(str(ok), expected_n=2)
            self.assertEqual(n, 2)
            self.assertAlmostEqual(E_out, -4.5)
            np.testing.assert_array_equal(F_out, F)

            # Negative n must raise ValueError instead of frombuffer(..., count=3*n) reading to EOF.
            neg = tdp / 'neg.bin'
            neg.write_bytes(struct.pack('<i', -1) + b'\x00' * 32)
            with self.assertRaises(ValueError):
                mod.read_nbtest_bin(str(neg))

            # Mismatched expected_n must raise ValueError.
            with self.assertRaises(ValueError):
                mod.read_nbtest_bin(str(ok), expected_n=3)

            # Truncated / trailing bytes must raise ValueError.
            trunc = tdp / 'trunc.bin'
            trunc.write_bytes(ok.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                mod.read_nbtest_bin(str(trunc), expected_n=2)
            extra = tdp / 'extra.bin'
            extra.write_bytes(ok.read_bytes() + b'\x00')
            with self.assertRaises(ValueError):
                mod.read_nbtest_bin(str(extra), expected_n=2)

    def test_rel_rms_handles_zero_reference_without_nan(self):
        mod = _load_mod()
        z = np.zeros((2, 3), dtype=np.float64)
        self.assertEqual(mod.rel_rms(z, z), 0.0)
        nz = np.ones((2, 3), dtype=np.float64)
        self.assertTrue(np.isinf(mod.rel_rms(nz, z)))
        self.assertTrue(np.isnan(mod.rel_rms(np.array([[np.nan, 0.0, 0.0]]), np.zeros((1, 3)))))

    def test_main_rejects_bad_cli_flags_and_missing_path(self):
        mod = _load_mod()
        for bad_argv in (
            [],
            ['--tol-numpy=1e-5'],
            ['sys.ommsys', '--scale=0'],
            ['sys.ommsys', '--scale=-1'],
            ['sys.ommsys', '--scale=nan'],
            ['sys.ommsys', '--P=0'],
            ['sys.ommsys', '--c=inf'],
            ['sys.ommsys', '--c1=-2'],
            ['sys.ommsys', '--tol-numpy=-1'],
            ['sys.ommsys', '--tol-pme=nan'],
        ):
            with self.subTest(bad_argv=bad_argv):
                with self.assertRaises(SystemExit):
                    mod.main(bad_argv)

    def test_main_nonzero_nbtest_exit_fails_under_python_O_and_cleans_tempdir(self):
        with tempfile.TemporaryDirectory() as td:
            sys_path = Path(td) / 'sys.ommsys'
            _write_ommsys(sys_path)
            code = (
                'import importlib.util, os, sys\n'
                'from unittest import mock\n'
                f'spec = importlib.util.spec_from_file_location("m", {str(SCRIPT_PATH)!r})\n'
                'm = importlib.util.module_from_spec(spec)\n'
                'spec.loader.exec_module(m)\n'
                'out_paths = []\n'
                'def fake_run(cmd, **kw):\n'
                '    for a in cmd:\n'
                '        if a.startswith("--out="):\n'
                '            p = a.split("=", 1)[1]\n'
                '            out_paths.append(p)\n'
                '            open(p, "wb").write(b"partial")\n'
                '    return mock.Mock(returncode=2, stdout="", stderr="gpu error")\n'
                'with mock.patch.object(m.subprocess, "run", side_effect=fake_run):\n'
                '    try:\n'
                f'        m.main([{str(sys_path)!r}])\n'
                '    except RuntimeError:\n'
                '        if len(out_paths) == 1 and not os.path.exists(out_paths[0]):\n'
                '            sys.exit(0)\n'
                '        sys.exit(4)\n'
                'sys.exit(3)\n'
            )
            r = subprocess.run([sys.executable, '-O', '-c', code], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, msg=f'stdout={r.stdout!r} stderr={r.stderr!r}')

    def test_main_passes_on_zero_force_system_without_nan_false_fail(self):
        mod = _load_mod()
        with tempfile.TemporaryDirectory() as td:
            sys_path = Path(td) / 'zero.ommsys'
            _write_ommsys(sys_path, box=(3.0, 3.0, 3.0), F_ref=np.zeros((2, 3)), E_ref=0.0)

            def fake_run(cmd, **kw):
                out_arg = next(a for a in cmd if a.startswith('--out='))
                out_path = out_arg.split('=', 1)[1]
                _write_nbtest_bin(out_path, 2, np.zeros((2, 3)), 0.0)
                return mock.Mock(returncode=0, stdout='mesh 16 x 16 x 16 (P=4)\n', stderr='')

            buf = io.StringIO()
            with mock.patch.object(mod.subprocess, 'run', side_effect=fake_run), \
                 mock.patch.object(sys, 'stdout', buf):
                rc = mod.main([str(sys_path), '--c=6.0', '--P=4', '--c1=6.0'])
            self.assertEqual(rc, 0, msg=buf.getvalue())
            self.assertIn('0 failed', buf.getvalue())


if __name__ == '__main__':
    unittest.main()
