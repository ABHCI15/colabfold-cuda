"""Pure-CPU validation tests for omm/ref/esp.py."""
import pathlib
import sys
import unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import esp


class TestEspValidation(unittest.TestCase):
    def _small_esp(self):
        return esp.ESP(L=3.0, rc=0.9, c=6.0, P=4, c1=6.0, nf=16)

    def test_valid_esp_matches_ewald_exact(self):
        x = np.array([
            [0.2, 0.3, 0.4],
            [0.8, 0.3, 0.4],
            [1.5, 1.8, 2.1],
            [2.4, 0.9, 1.2],
        ])
        q = np.array([1.0, -1.0, 0.5, -0.5])
        e0, f0 = esp.ewald_exact(x, q, 3.0, alpha=2.5, mmax=10)
        solver = esp.ESP(L=3.0, rc=0.9, c=9.99, P=6, c1=12.0, os=1.0)
        e1, f1 = solver(x, q)
        self.assertTrue(np.isfinite(e1))
        self.assertTrue(np.all(np.isfinite(f1)))
        self.assertAlmostEqual(e1, e0, places=3)
        np.testing.assert_allclose(f1, f0, rtol=1e-2, atol=1e-2)

    def test_init_rejects_invalid_parameters(self):
        # nf=0 must not silently fall back to the default rule; bools must be rejected.
        for bad_nf in (0, -4, 1.5, False, True):
            with self.subTest(bad_nf=bad_nf):
                with self.assertRaises(ValueError):
                    esp.ESP(L=3.0, rc=0.9, c=6.0, P=4, c1=6.0, nf=bad_nf)

        for bad_P in (0, -2, 2.5, False, True):
            with self.subTest(bad_P=bad_P):
                with self.assertRaises(ValueError):
                    esp.ESP(L=3.0, rc=0.9, c=6.0, P=bad_P, c1=6.0, nf=8)

        for param in ("L", "rc", "c", "c1", "os"):
            for bad_val in (0.0, -1.0, float("nan"), float("inf"), float("-inf"), True):
                kw = dict(L=3.0, rc=0.9, c=6.0, P=4, c1=6.0, nf=8, os=1.0)
                kw[param] = bad_val
                with self.subTest(param=param, bad_val=bad_val):
                    with self.assertRaises(ValueError):
                        esp.ESP(**kw)

    def test_pairs_min_image_rejects_nonfinite_and_invalid_box_or_cutoff(self):
        x_ok = np.array([[0.1, 0.2, 0.3], [0.5, 0.2, 0.3]])
        for bad_x in (
            np.array([[np.nan, 0.2, 0.3], [0.5, 0.2, 0.3]]),
            np.array([[np.inf, 0.2, 0.3], [0.5, 0.2, 0.3]]),
            np.array([0.1, 0.2, 0.3]),
            np.zeros((2, 2)),
        ):
            with self.subTest(shape=bad_x.shape):
                with self.assertRaises(ValueError):
                    esp.pairs_min_image(bad_x, 3.0, 0.9)

        for bad_L in (0.0, -3.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                esp.pairs_min_image(x_ok, bad_L, 0.9)
        for bad_rc in (0.0, -0.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                esp.pairs_min_image(x_ok, 3.0, bad_rc)

    def test_short_range_and_ewald_reject_nan_and_coincident_atoms(self):
        solver = self._small_esp()
        q = np.array([1.0, -1.0])

        # NaN coordinates must raise instead of silently dropping pairs via (r < rc) == False.
        x_nan = np.array([[np.nan, 0.0, 0.0], [0.5, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            solver.short_range(x_nan, q)
        with self.assertRaises(ValueError):
            esp.ewald_exact(x_nan, q, 3.0, mmax=2)

        # Coincident atoms (direct and periodic image) must raise instead of dividing by zero.
        for x_coinc in (
            np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]),
            np.array([[0.5, 0.5, 0.5], [3.5, 0.5, 0.5]]),
        ):
            with self.assertRaises(ValueError):
                solver.short_range(x_coinc, q)
            with self.assertRaises(ValueError):
                esp.ewald_exact(x_coinc, q, 3.0, mmax=2)

    def test_ewald_exact_rejects_zero_rcut_and_invalid_params(self):
        x = np.array([[0.1, 0.2, 0.3], [0.7, 0.2, 0.3]])
        q = np.array([1.0, -1.0])

        # rcut=0.0 must raise instead of falling through `rcut or ...`.
        for bad_rcut in (0.0, -0.5, float("nan"), float("inf"), False):
            with self.subTest(bad_rcut=bad_rcut):
                with self.assertRaises(ValueError):
                    esp.ewald_exact(x, q, 3.0, rcut=bad_rcut, mmax=2)

        for bad_alpha in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                esp.ewald_exact(x, q, 3.0, alpha=bad_alpha, mmax=2)

        for bad_mmax in (-1, 1.5, True, False):
            with self.assertRaises(ValueError):
                esp.ewald_exact(x, q, 3.0, mmax=bad_mmax)

        # mmax=0 is a valid real-space-only boundary case.
        e, f = esp.ewald_exact(x, q, 3.0, mmax=0)
        self.assertTrue(np.isfinite(e))
        self.assertTrue(np.all(np.isfinite(f)))

    def test_stencil_and_long_range_reject_nonfinite_and_mismatched_inputs(self):
        solver = self._small_esp()
        q = np.array([1.0, -1.0])

        for bad_x in (
            np.array([[np.nan, 0.1, 0.2], [0.5, 0.1, 0.2]]),
            np.array([[np.inf, 0.1, 0.2], [0.5, 0.1, 0.2]]),
            np.array([[1e30, 0.1, 0.2], [0.5, 0.1, 0.2]]),
        ):
            with self.assertRaises(ValueError):
                solver.stencil(bad_x)
            with self.assertRaises(ValueError):
                solver.long_range(bad_x, q)

        x_ok = np.array([[0.1, 0.2, 0.3], [0.7, 0.2, 0.3]])
        with self.assertRaises(ValueError):
            solver.long_range(x_ok, np.array([1.0, np.nan]))
        with self.assertRaises(ValueError):
            solver.long_range(x_ok, np.array([1.0]))
        with self.assertRaises(ValueError):
            solver(x_ok, np.array([1.0, np.inf]))


if __name__ == "__main__":
    unittest.main()
