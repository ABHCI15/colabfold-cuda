"""Pure-CPU regression tests for scale-safe Kabsch RMSD and chiral reflection handling in af3/score.py."""
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import score


def _rotation_matrix():
    """Exact right-handed 3D rotation matrix (det = +1) not aligned with coordinate axes."""
    cx, sx = math.cos(0.9), math.sin(0.9)
    cy, sy = math.cos(-0.5), math.sin(-0.5)
    cz, sz = math.cos(0.7), math.sin(0.7)
    rx = ((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx))
    ry = ((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy))
    rz = ((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0))

    def mm(a, b):
        return tuple(
            tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
            for i in range(3)
        )

    return mm(mm(rz, ry), rx)


def _apply_rot(pts, rot):
    return [
        [
            pts_i[0] * rot[0][0] + pts_i[1] * rot[1][0] + pts_i[2] * rot[2][0],
            pts_i[0] * rot[0][1] + pts_i[1] * rot[1][1] + pts_i[2] * rot[2][1],
            pts_i[0] * rot[0][2] + pts_i[1] * rot[1][2] + pts_i[2] * rot[2][2],
        ]
        for pts_i in pts
    ]


def _chiral_tetrahedron(scale):
    """Four labeled vertices whose mirror image (z -> -z) has exact Kabsch RMSD = scale / sqrt(2)."""
    p = [
        [scale, 0.0, 0.0],
        [-scale, 0.0, 0.0],
        [0.0, scale, 0.0],
        [0.0, 0.0, scale],
    ]
    q = [
        [scale, 0.0, 0.0],
        [-scale, 0.0, 0.0],
        [0.0, scale, 0.0],
        [0.0, 0.0, -scale],
    ]
    return p, q


class ScoreKabschScaleTests(unittest.TestCase):
    def _run_with_backend(self, use_np, fn):
        saved_np = score.np
        try:
            score.np = saved_np if use_np else None
            return fn()
        finally:
            score.np = saved_np

    def test_centre_avoids_sum_overflow_at_1e308(self):
        pts = [[1e308, -1e308, 1e308], [1e308, -1e308, 1e308], [1e308, -1e308, 1e308]]
        centered = score._centre(pts)
        for row in centered:
            for v in row:
                self.assertTrue(math.isfinite(v), f"non-finite centered coord: {v}")
                self.assertEqual(v, 0.0)

    def test_large_constant_translation_2_pow_53_six_rows(self):
        shift = float(2**53)
        p = [[shift, float(i), 0.0] for i in range(6)]
        q = [[0.0, float(i), 0.0] for i in range(6)]
        q_rot = _apply_rot(q, _rotation_matrix())
        for use_np in (False, True):
            if use_np and score.np is None:
                continue
            with self.subTest(numpy=use_np):
                centered_p = (
                    score._centre_np(score.np.asarray(p, dtype=float)).tolist()
                    if use_np
                    else score._centre(p)
                )
                for row in centered_p:
                    self.assertEqual(row[0], 0.0)
                rmsd_exact = self._run_with_backend(use_np, lambda: score.kabsch_rmsd(p, q))
                self.assertEqual(rmsd_exact, 0.0)
                rmsd_rot = self._run_with_backend(use_np, lambda: score.kabsch_rmsd(p, q_rot))
                self.assertTrue(math.isfinite(rmsd_rot), rmsd_rot)
                self.assertLessEqual(rmsd_rot, 1e-12)

    def test_centre_mixed_opposite_sign_extreme_and_large_translation(self):
        # x has opposite-sign extremes (1e308 - (-1e308) overflows -> scaled fallback),
        # while y has a 2**53 constant translation (reference subtraction stays exact).
        shift = float(2**53)
        pts = [
            [1e308, shift, 0.0],
            [-1e308, shift, 0.0],
            [1e308, shift, 0.0],
            [-1e308, shift, 0.0],
            [1e308, shift, 0.0],
            [-1e308, shift, 0.0],
        ]
        for use_np in (False, True):
            if use_np and score.np is None:
                continue
            with self.subTest(numpy=use_np):
                centered = (
                    score._centre_np(score.np.asarray(pts, dtype=float)).tolist()
                    if use_np
                    else score._centre(pts)
                )
                for i, row in enumerate(centered):
                    self.assertTrue(all(math.isfinite(v) for v in row), row)
                    self.assertEqual(row[0], 1e308 if i % 2 == 0 else -1e308)
                    self.assertEqual(row[1], 0.0)
                    self.assertEqual(row[2], 0.0)

    def test_chiral_mirror_tetrahedron_underflow_1e_110(self):
        scale = 1e-110
        expected = scale / math.sqrt(2.0)
        p, q = _chiral_tetrahedron(scale)
        q_rot = _apply_rot(q, _rotation_matrix())
        for use_np in (False, True):
            if use_np and score.np is None:
                continue
            for label, q_in in (("axis", q), ("rotated", q_rot)):
                with self.subTest(numpy=use_np, pose=label):
                    got = self._run_with_backend(use_np, lambda: score.kabsch_rmsd(p, q_in))
                    self.assertTrue(math.isfinite(got), got)
                    self.assertAlmostEqual(got / expected, 1.0, places=6)

    def test_chiral_mirror_tetrahedron_overflow_1e60_rotated(self):
        scale = 1e60
        expected = scale / math.sqrt(2.0)
        p, q = _chiral_tetrahedron(scale)
        rot = _rotation_matrix()
        p_rot = _apply_rot(p, rot)
        q_rot = _apply_rot(q, rot)
        for use_np in (False, True):
            if use_np and score.np is None:
                continue
            with self.subTest(numpy=use_np):
                got = self._run_with_backend(use_np, lambda: score.kabsch_rmsd(p_rot, q_rot))
                self.assertTrue(math.isfinite(got), got)
                self.assertAlmostEqual(got / expected, 1.0, places=6)

    def test_extreme_finite_scales_1e160_and_1e308(self):
        rot = _rotation_matrix()
        for scale in (1e-160, 1e160, 1e308):
            expected = scale / math.sqrt(2.0)
            p, q = _chiral_tetrahedron(scale)
            p_rot = _apply_rot(p, rot)
            q_rot = _apply_rot(q, rot)
            for use_np in (False, True):
                if use_np and score.np is None:
                    continue
                with self.subTest(scale=scale, numpy=use_np):
                    got_mirror = self._run_with_backend(use_np, lambda: score.kabsch_rmsd(p, q_rot))
                    self.assertTrue(math.isfinite(got_mirror), got_mirror)
                    self.assertAlmostEqual(got_mirror / expected, 1.0, places=6)

                    got_same = self._run_with_backend(use_np, lambda: score.kabsch_rmsd(p, p_rot))
                    self.assertTrue(math.isfinite(got_same), got_same)
                    self.assertLessEqual(got_same / scale, 1e-6)

    def test_numpy_and_pure_python_agree_across_scales(self):
        if score.np is None:
            self.skipTest("numpy not installed")
        rot = _rotation_matrix()
        base_p = [
            [0.30, -0.10, 0.525],
            [-0.575, 0.375, -0.175],
            [0.125, 0.70, 0.325],
            [-0.275, -0.475, -0.60],
            [0.50, 0.075, -0.375],
        ]
        base_q = _apply_rot(
            [
                [0.35, -0.05, 0.475],
                [-0.50, 0.425, -0.125],
                [0.05, 0.625, 0.40],
                [-0.325, -0.525, -0.50],
                [0.55, 0.025, -0.45],
            ],
            rot,
        )
        for scale in (1e-160, 1e-110, 1.0, 1e60, 1e160, 1e308):
            p = [[v * scale for v in row] for row in base_p]
            q = [[v * scale for v in row] for row in base_q]
            with self.subTest(scale=scale):
                rmsd_np = self._run_with_backend(True, lambda: score.kabsch_rmsd(p, q))
                rmsd_py = self._run_with_backend(False, lambda: score.kabsch_rmsd(p, q))
                self.assertTrue(math.isfinite(rmsd_np) and math.isfinite(rmsd_py))
                self.assertGreater(rmsd_np, 0.0)
                self.assertAlmostEqual(rmsd_py / rmsd_np, 1.0, places=6)

    def test_finite_rmsd_with_unrepresentable_centred_point(self):
        # The first centred x is 2.25e308. Its RMS over four rows still fits.
        a = 1.5e308
        p = [[x, 0.0, 0.0] for x in (a, -a, -a, -a)]
        q = [[0.0, 0.0, 0.0] for _ in p]
        for use_np in (False, True):
            if use_np and score.np is None:
                continue
            with self.subTest(use_np=use_np):
                got = self._run_with_backend(use_np, lambda: score.kabsch_rmsd(p, q))
                self.assertAlmostEqual(got / a, math.sqrt(0.75), places=12)

    def test_zero_variance_and_nonfinite_guards(self):
        for pts in (
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[1e308, -1e308, 1e308], [1e308, -1e308, 1e308]],
        ):
            for use_np in (False, True):
                if use_np and score.np is None:
                    continue
                with self.subTest(pts=pts[0][0], numpy=use_np):
                    got = self._run_with_backend(use_np, lambda: score.kabsch_rmsd(pts, pts))
                    self.assertEqual(got, 0.0)

        bad_cases = (
            [[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[float("inf"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[float("-inf"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )
        ref = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        for bad in bad_cases:
            for use_np in (False, True):
                if use_np and score.np is None:
                    continue
                with self.subTest(bad=bad[0][0], numpy=use_np):
                    with self.assertRaisesRegex(ValueError, "non-finite coordinates"):
                        self._run_with_backend(use_np, lambda: score.kabsch_rmsd(bad, ref))


if __name__ == "__main__":
    unittest.main()
