"""Pure-CPU regression tests for explicit rotated-residual Kabsch RMSD in af3/score.py.

Guards the pure-Python (np=None) path against the O(sqrt(eps)) (~3e-8) cancellation floor
from subtracting singular values (sq - 2 * sum(sv)) on congruent rotated coordinates,
while preserving exact agreement with NumPy across rank-0/1/2/3, near-degenerate,
chiral-reflection, extreme-scale, and random point clouds.
"""
import math
from pathlib import Path
import random
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import score


def _rot_xyz(ax, ay, az):
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rx = ((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx))
    ry = ((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy))
    rz = ((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0))

    def mm(a, b):
        return tuple(
            tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
            for i in range(3)
        )

    return mm(mm(rz, ry), rx)


def _apply_rot(pts, rot, shift=(0.0, 0.0, 0.0)):
    sx, sy, sz = shift
    return [
        [
            r[0] * rot[0][0] + r[1] * rot[1][0] + r[2] * rot[2][0] + sx,
            r[0] * rot[0][1] + r[1] * rot[1][1] + r[2] * rot[2][1] + sy,
            r[0] * rot[0][2] + r[1] * rot[1][2] + r[2] * rot[2][2] + sz,
        ]
        for r in pts
    ]


def _chiral_tetrahedron(scale):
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


class ScorePurePythonResidualsTests(unittest.TestCase):
    def _run_with_backend(self, use_np, fn):
        saved_np = score.np
        try:
            score.np = saved_np if use_np else None
            return fn()
        finally:
            score.np = saved_np

    def test_congruent_rotation_sweep_eliminates_sqrt_eps_floor(self):
        shift = float(2**53)
        collinear_p = [[shift, float(i), 0.0] for i in range(6)]
        collinear_q = [[0.0, float(i), 0.0] for i in range(6)]
        planar_p = [[float(i), float((i * i) % 5) - 2.0, 0.0] for i in range(6)]
        solid_p = [
            [0.30, -0.10, 0.525],
            [-0.575, 0.375, -0.175],
            [0.125, 0.70, 0.325],
            [-0.275, -0.475, -0.60],
            [0.50, 0.075, -0.375],
        ]
        angles = [(0.9, -0.5, 0.7)] + [
            (k * 0.017, -0.5 * k * 0.017, 0.7 * k * 0.017) for k in range(1, 360)
        ]

        for label, p_in, q_base in (
            ("collinear_2pow53", collinear_p, collinear_q),
            ("planar", planar_p, planar_p),
            ("3d", solid_p, solid_p),
        ):
            worst = 0.0
            for ax, ay, az in angles:
                q_rot = _apply_rot(q_base, _rot_xyz(ax, ay, az))
                got = self._run_with_backend(False, lambda: score.kabsch_rmsd(p_in, q_rot))
                self.assertTrue(math.isfinite(got), f"{label} ({ax}, {ay}, {az}): {got}")
                if got > worst:
                    worst = got
            self.assertLessEqual(
                worst,
                1e-12,
                f"pure-Python {label} sweep exceeded 1e-12 floor: max={worst:.3e}",
            )

    def test_rank_deficient_near_degenerate_and_chiral_cases(self):
        rot = _rot_xyz(1.13, -0.77, 0.41)

        # Rank 0: all coincident points (origin and 2**53 shifted).
        for pts in (
            [[0.0, 0.0, 0.0]] * 4,
            [[float(2**53), -float(2**53), 3.0]] * 4,
        ):
            self.assertEqual(self._run_with_backend(False, lambda: score.kabsch_rmsd(pts, pts)), 0.0)

        # Rank 1: collinear identical, antiparallel, rotated, and unequal lengths.
        line = [[float(i) - 2.5, 0.0, 0.0] for i in range(6)]
        line_anti = [[-x, 0.0, 0.0] for x, _, _ in line]
        line_rot = _apply_rot(line, rot)
        for label, other in (("same", line), ("antiparallel", line_anti), ("rotated", line_rot)):
            with self.subTest(collinear=label):
                got = self._run_with_backend(False, lambda: score.kabsch_rmsd(line, other))
                self.assertLessEqual(got, 1e-12)
        got_len = self._run_with_backend(
            False, lambda: score.kabsch_rmsd([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
        )
        self.assertAlmostEqual(got_len, 0.5, places=12)

        # Near-collinear across 1e-15..1e-1 transverse perturbations (axis-aligned and rotated).
        for eps in (1e-15, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1):
            p = [[float(i) - 2.5, eps * ((-1.0) ** i), 0.0] for i in range(6)]
            p_rot = _apply_rot(p, rot)
            with self.subTest(near_collinear_eps=eps):
                got_same = self._run_with_backend(False, lambda: score.kabsch_rmsd(p, p))
                self.assertLessEqual(got_same, 1e-12)
                got_rot = self._run_with_backend(False, lambda: score.kabsch_rmsd(p, p_rot))
                self.assertLessEqual(got_rot, 1e-12 if eps <= 1e-12 or eps >= 1e-5 else 1e-7)
                if score.np is not None:
                    got_np = self._run_with_backend(True, lambda: score.kabsch_rmsd(p, p_rot))
                    self.assertLessEqual(abs(got_rot - got_np), 1e-12 if eps >= 1e-5 else 1e-7)

        # Rank 2: planar rotated and planar mirror reflection (achiral in 3D -> RMSD == 0).
        plane = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-1.0, 0.8, 0.0]]
        plane_mirror = _apply_rot([[x, -y, 0.0] for x, y, _ in plane], rot)
        self.assertLessEqual(
            self._run_with_backend(False, lambda: score.kabsch_rmsd(plane, plane_mirror)),
            1e-12,
        )

        # Near-planar reflected (small chiral out-of-plane z -> exact RMSD <= 2*eps).
        for eps in (1e-15, 1e-10, 1e-6, 1e-2):
            p = [[1.0, 0.0, eps], [-1.0, 0.0, -eps], [0.0, 1.0, -eps], [0.0, -1.0, eps]]
            q = _apply_rot([[x, y, -z] for x, y, z in p], rot)
            got_py = self._run_with_backend(False, lambda: score.kabsch_rmsd(p, q))
            self.assertLessEqual(got_py, 2.0 * eps + 1e-12)
            if score.np is not None:
                got_np = self._run_with_backend(True, lambda: score.kabsch_rmsd(p, q))
                self.assertLessEqual(abs(got_py - got_np), 1e-12)

        # Rank 3: chiral mirror with tied singular values (regular tetrahedron + inversion).
        reg_tet = [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
        reg_inv = [[-x, -y, -z] for x, y, z in reg_tet]
        for label, other in (("axis_mirror", [[-x, y, z] for x, y, z in reg_tet]), ("inversion", reg_inv), ("rot_inv", _apply_rot(reg_inv, rot))):
            with self.subTest(chiral_tied=label):
                got_py = self._run_with_backend(False, lambda: score.kabsch_rmsd(reg_tet, other))
                self.assertAlmostEqual(got_py, 2.0, places=12)

    def test_extreme_scales_congruent_and_chiral(self):
        rot = _rot_xyz(0.37, -1.19, 2.03)
        for scale in (1e-150, 1e-110, 1.0, 1e60, 1e160, 1e308):
            expected_mirror = scale / math.sqrt(2.0)
            p, q = _chiral_tetrahedron(scale)
            p_rot = _apply_rot(p, rot)
            q_rot = _apply_rot(q, rot)
            with self.subTest(scale=scale):
                got_same = self._run_with_backend(False, lambda: score.kabsch_rmsd(p, p_rot))
                self.assertTrue(math.isfinite(got_same))
                self.assertLessEqual(got_same / scale, 1e-12)

                got_mirror = self._run_with_backend(False, lambda: score.kabsch_rmsd(p, q_rot))
                self.assertTrue(math.isfinite(got_mirror))
                self.assertAlmostEqual(got_mirror / expected_mirror, 1.0, places=12)

    def test_random_point_clouds_pure_python_and_numpy_parity(self):
        rng = random.Random(1895)
        max_congruent = 0.0
        max_diff_np = 0.0

        for idx in range(500):
            n = rng.randint(2, 32)
            mode = idx % 5
            if mode == 0:
                # General 3D with noise.
                p = [[rng.uniform(-10.0, 10.0) for _ in range(3)] for _ in range(n)]
                q = [[v + rng.uniform(-1.5, 1.5) for v in row] for row in p]
            elif mode == 1:
                # General 3D congruent rotated + shifted.
                p = [[rng.uniform(-10.0, 10.0) for _ in range(3)] for _ in range(n)]
                q = [row[:] for row in p]
            elif mode == 2:
                # Reflected 3D + noise (triggers det(H) < 0).
                p = [[rng.uniform(-10.0, 10.0) for _ in range(3)] for _ in range(n)]
                q = [[-row[0], row[1], row[2]] for row in p]
            elif mode == 3:
                # Planar (rank 2).
                p = [[rng.uniform(-10.0, 10.0), rng.uniform(-10.0, 10.0), 0.0] for _ in range(n)]
                q = [[row[0] + rng.uniform(-0.5, 0.5), row[1] + rng.uniform(-0.5, 0.5), 0.0] for row in p]
            else:
                # Collinear (rank 1).
                p = [[rng.uniform(-10.0, 10.0), 0.0, 0.0] for _ in range(n)]
                q = [[row[0] + rng.uniform(-0.5, 0.5), 0.0, 0.0] for row in p]

            rot = _rot_xyz(
                rng.uniform(-math.pi, math.pi),
                rng.uniform(-math.pi, math.pi),
                rng.uniform(-math.pi, math.pi),
            )
            shift = (rng.uniform(-50.0, 50.0), rng.uniform(-50.0, 50.0), rng.uniform(-50.0, 50.0))
            q_rot = _apply_rot(q, rot, shift=shift)

            got_py = self._run_with_backend(False, lambda: score.kabsch_rmsd(p, q_rot))
            self.assertTrue(math.isfinite(got_py), f"case {idx} non-finite: {got_py}")
            if mode == 1 and got_py > max_congruent:
                max_congruent = got_py
            if score.np is not None:
                got_np = self._run_with_backend(True, lambda: score.kabsch_rmsd(p, q_rot))
                diff = abs(got_py - got_np)
                if diff > max_diff_np:
                    max_diff_np = diff

        self.assertLessEqual(max_congruent, 1e-12, f"max congruent pure-Python RMSD: {max_congruent:.3e}")
        if score.np is not None:
            self.assertLessEqual(max_diff_np, 1e-12, f"max |pure-Python - NumPy|: {max_diff_np:.3e}")


if __name__ == "__main__":
    unittest.main()
