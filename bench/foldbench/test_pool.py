import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

import pool


def _write_run(root, ref_rows, raw_rows, targets=None):
    ref_dir = os.path.join(root, "eval", "run")
    raw_dir = os.path.join(ref_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    if targets is not None:
        with open(os.path.join(root, "run.json"), "w", encoding="utf-8") as f:
            json.dump({"targets": list(targets)}, f)
    with open(os.path.join(ref_dir, "prediction_reference.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pdb_id", "seed", "sample", "ranking_score"])
        w.writerows(ref_rows)
    with open(os.path.join(raw_dir, pool.FILES[0]), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pdb_id", "interface_chain_id_1", "interface_chain_id_2", "seed", "sample", "dockq_score"])
        w.writerows(raw_rows)


class PoolTopTests(unittest.TestCase):
    def test_nan_ranking_score_does_not_beat_finite_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "mode-run")
            _write_run(
                run,
                ref_rows=[
                    ["8abc", "42", "0", "nan"],
                    ["8abc", "42", "1", "0.85"],
                    ["8abc", "42", "2", "0.40"],
                ],
                raw_rows=[
                    ["8abc", "A", "B", "42", "0", "0.01"],
                    ["8abc", "A", "B", "42", "1", "0.75"],
                    ["8abc", "A", "B", "42", "2", "0.30"],
                ],
            )
            got = pool.top(run)
            self.assertEqual(got, {("8abc", "A", "B"): 0.75})

    def test_raw_target_missing_from_reference_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "mode-run")
            _write_run(
                run,
                ref_rows=[["8abc", "42", "0", "0.90"]],
                raw_rows=[
                    ["8abc", "A", "B", "42", "0", "0.60"],
                    ["9missing", "A", "B", "42", "0", "0.80"],
                ],
            )
            got = pool.top(run + os.sep)
            self.assertEqual(got, {("8abc", "A", "B"): 0.60})

    def test_target_without_a_finite_ranking_is_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, listed = os.path.join(tmp, "mode-run"), set()
            _write_run(
                run,
                ref_rows=[["8abc", "0", "0", "nan"], ["8abc", "1", "0", ""], ["8xyz", "0", "0", "0.90"]],
                raw_rows=[["8abc", "A", "B", "0", "0", "0.30"], ["8xyz", "A", "B", "0", "0", "0.60"]],
            )
            self.assertEqual(pool.top(run, listed), {("8xyz", "A", "B"): 0.60})
            self.assertEqual(listed, {("8abc", "A", "B"), ("8xyz", "A", "B")})

    def test_runs_are_paired_by_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = {}
            for arm in "ab":
                for seed in (0, 1):
                    runs[arm, seed] = os.path.join(tmp, f"{arm}{seed}")
                    _write_run(runs[arm, seed], [["8abc", str(seed), "0", "0.9"]], [["8abc", "A", "B", str(seed), "0", "0.6"]])
            a = [runs["a", 0], runs["a", 1]]
            self.assertEqual(pool.paired_by_seed(a, [runs["b", 1], runs["b", 0]]), [runs["b", 0], runs["b", 1]])
            self.assertEqual(pool.paired_by_seed(a[:1], [runs["b", 1]]), [runs["b", 1]])

    def test_invalid_dockq_score_rejected(self):
        for bad in ("nan", "NaN", "inf", "-inf", "-0.01", "1.01", "corrupt"):
            with self.subTest(dockq=bad), tempfile.TemporaryDirectory() as tmp:
                run = os.path.join(tmp, "bad-run")
                _write_run(
                    run,
                    ref_rows=[["8abc", "42", "0", "0.90"]],
                    raw_rows=[["8abc", "A", "B", "42", "0", bad]],
                )
                with self.assertRaisesRegex(ValueError, "dockq_score"):
                    pool.top(run)

    def test_blank_dockq_score_remains_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, listed = os.path.join(tmp, "blank-run"), set()
            _write_run(
                run,
                ref_rows=[["8abc", "42", "0", "0.90"], ["8xyz", "42", "0", "0.90"]],
                raw_rows=[["8abc", "A", "B", "42", "0", "   "], ["8xyz", "A", "B", "42", "0", "0.70"]],
            )
            self.assertEqual(pool.top(run, listed), {("8xyz", "A", "B"): 0.70})
            self.assertEqual(listed, {("8abc", "A", "B"), ("8xyz", "A", "B")})


class PoolCoverageTests(unittest.TestCase):
    def _run_pool(self, tmp):
        return subprocess.run(
            [sys.executable, pool.__file__, "default:mode"],
            check=False, cwd=tmp, capture_output=True, text=True,
        )

    def _assert_rejected(self, res):
        self.assertNotEqual(res.returncode, 0, res.stdout)
        self.assertNotIn("Traceback", res.stderr)
        self.assertNotIn("PASS", res.stdout)

    def test_1_of_150_missing_targets_rejected(self):
        targets = [f"t{i:03d}" for i in range(150)]
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("default", "mode"):
                _write_run(
                    os.path.join(tmp, arm),
                    ref_rows=[["t000", "42", "0", "0.90"]],
                    raw_rows=[["t000", "A", "B", "42", "0", "0.80"]],
                    targets=targets,
                )
            res = self._run_pool(tmp)
            self._assert_rejected(res)
            self.assertIn("requested targets", res.stderr)

    def test_1_of_150_scored_with_149_in_neither_rejected(self):
        targets = [f"t{i:03d}" for i in range(150)]
        ref_rows = [[t, "42", "0", "0.90"] for t in targets]
        raw_rows = [["t000", "A", "B", "42", "0", "0.80"]] + [
            [t, "A", "B", "42", "0", ""] for t in targets[1:]
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("default", "mode"):
                _write_run(os.path.join(tmp, arm), ref_rows, raw_rows, targets=targets)
            res = self._run_pool(tmp)
            self._assert_rejected(res)
            self.assertIn("neither run", res.stderr)

    def test_1_of_150_raw_truncated_while_ranked_full_rejected(self):
        targets = [f"t{i:03d}" for i in range(150)]
        ref_rows = [[t, "42", "0", "0.90"] for t in targets]
        raw_rows = [["t000", "A", "B", "42", "0", "0.80"]]
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("default", "mode"):
                _write_run(os.path.join(tmp, arm), ref_rows, raw_rows, targets=targets)
            res = self._run_pool(tmp)
            self._assert_rejected(res)
            self.assertIn("scored interface", res.stderr)

    def test_broken_reference_raw_cannot_pass_regressed_mode(self):
        targets = [f"t{i:03d}" for i in range(100)]
        ref_rows = [[t, "42", "0", "0.90"] for t in targets]
        # Reference has 99 blank dockq_scores while mode regressed to 20% acceptable.
        default_raw = [["t000", "A", "B", "42", "0", "0.80"]] + [
            [t, "A", "B", "42", "0", ""] for t in targets[1:]
        ]
        mode_raw = [
            [t, "A", "B", "42", "0", "0.80" if i < 20 else "0.05"]
            for i, t in enumerate(targets)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            _write_run(os.path.join(tmp, "default"), ref_rows, default_raw, targets=targets)
            _write_run(os.path.join(tmp, "mode"), ref_rows, mode_raw, targets=targets)
            res = self._run_pool(tmp)
            self._assert_rejected(res)
            self.assertIn("reference run", res.stderr)

    def test_truncated_reference_raw_cannot_pass_regressed_mode(self):
        targets = [f"t{i:03d}" for i in range(100)]
        ref_rows = [[t, "42", "0", "0.90"] for t in targets]
        default_raw = [["t000", "A", "B", "42", "0", "0.80"]]
        mode_raw = [
            [t, "A", "B", "42", "0", "0.80" if i < 20 else "0.05"]
            for i, t in enumerate(targets)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            _write_run(os.path.join(tmp, "default"), ref_rows, default_raw, targets=targets)
            _write_run(os.path.join(tmp, "mode"), ref_rows, mode_raw, targets=targets)
            res = self._run_pool(tmp)
            self._assert_rejected(res)
            self.assertIn("reference run", res.stderr)

    def test_missing_candidate_scores_cannot_pass_via_reference_union(self):
        # 10 requested & ranked targets, 1 listed interface apiece:
        # A scores t00 at 0.6 and t01..t09 at 0.1; B scores t00 at 0.6 and leaves t01..t09 blank.
        targets = [f"t{i:02d}" for i in range(10)]
        ref_rows = [[t, "42", "0", "0.90"] for t in targets]
        default_raw = [["t00", "A", "B", "42", "0", "0.60"]] + [
            [t, "A", "B", "42", "0", "0.10"] for t in targets[1:]
        ]
        mode_raw = [["t00", "A", "B", "42", "0", "0.60"]] + [
            [t, "A", "B", "42", "0", ""] for t in targets[1:]
        ]
        with tempfile.TemporaryDirectory() as tmp:
            _write_run(os.path.join(tmp, "default"), ref_rows, default_raw, targets=targets)
            _write_run(os.path.join(tmp, "mode"), ref_rows, mode_raw, targets=targets)
            res = self._run_pool(tmp)
            self._assert_rejected(res)
            self.assertIn("candidate run", res.stderr)

    def test_truncated_candidate_raw_cannot_pass_via_reference_union(self):
        targets = [f"t{i:02d}" for i in range(10)]
        ref_rows = [[t, "42", "0", "0.90"] for t in targets]
        default_raw = [["t00", "A", "B", "42", "0", "0.60"]] + [
            [t, "A", "B", "42", "0", "0.10"] for t in targets[1:]
        ]
        mode_raw = [["t00", "A", "B", "42", "0", "0.60"]]
        with tempfile.TemporaryDirectory() as tmp:
            _write_run(os.path.join(tmp, "default"), ref_rows, default_raw, targets=targets)
            _write_run(os.path.join(tmp, "mode"), ref_rows, mode_raw, targets=targets)
            res = self._run_pool(tmp)
            self._assert_rejected(res)
            self.assertIn("candidate run", res.stderr)

    def test_realistic_mixed_subset_with_monomers_and_one_unscorable_passes(self):
        # 10 requested targets: 2 monomers + 2 ligand (no interface rows) + 6 interface targets (60%),
        # with 1 of 10 listed interfaces unscorable in both runs (90% scored).
        targets = [f"t{i:02d}" for i in range(10)]
        ref_rows = [[t, "42", "0", "0.90"] for t in targets]
        raw_rows = [
            ["t00", "A", "B", "42", "0", "0.80"],
            ["t00", "A", "C", "42", "0", "0.70"],
            ["t01", "A", "B", "42", "0", "0.60"],
            ["t01", "A", "C", "42", "0", "0.50"],
            ["t02", "A", "B", "42", "0", "0.90"],
            ["t02", "A", "C", "42", "0", "0.40"],
            ["t03", "A", "B", "42", "0", "0.30"],
            ["t04", "A", "B", "42", "0", "0.85"],
            ["t05", "A", "B", "42", "0", "0.75"],
            ["t05", "A", "C", "42", "0", ""],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("default", "mode"):
                _write_run(os.path.join(tmp, arm), ref_rows, raw_rows, targets=targets)
            res = self._run_pool(tmp)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("PASS", res.stdout)


if __name__ == "__main__":
    unittest.main()
