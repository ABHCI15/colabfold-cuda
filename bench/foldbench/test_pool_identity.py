"""CPU-only regressions for the identity of FoldBench's top-ranked sample."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import pool
else:
    import pool


def write_run(root, name, ranks, scores, targets=("8abc",)):
    run = root / name
    table = run / "eval" / "run"
    (table / "raw").mkdir(parents=True, exist_ok=True)
    (run / "run.json").write_text(json.dumps({"targets": list(targets)}))
    with (table / "prediction_reference.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pdb_id", "seed", "sample", "ranking_score"])
        for row in ranks:
            writer.writerow(["8abc", *row])
    with (table / "raw" / pool.FILES[0]).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pdb_id", "interface_chain_id_1", "interface_chain_id_2", "seed", "sample", "dockq_score"])
        for row in scores:
            writer.writerow(["8abc", "A", "B", *row])
    return run


class PoolIdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reference = [(42, 0, 0.9)]
        write_run(self.root, "default", self.reference, [(42, 0, 0.8)])

    def compare(self, ranks, scores):
        write_run(self.root, "mode", ranks, scores)
        return subprocess.run(
            [sys.executable, pool.__file__, "default:mode"], cwd=self.root, capture_output=True, text=True,
        )

    def assert_rejected(self, result, reason):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(reason, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("pooled", result.stdout)
        self.assertNotIn("PASS", result.stdout)

    def test_fractional_sample_cannot_overwrite_a_loss(self):
        result = self.compare(self.reference, [(42, 0, 0.1), (42, "0.5", 0.9)])
        self.assert_rejected(result, "sample")

    def test_fractional_reference_cannot_select_an_integer_sample(self):
        result = self.compare([(42, "0.25", 0.9)], [(42, 0, 0.9)])
        self.assert_rejected(result, "sample")

    def test_a_target_one_side_was_not_asked_for_is_refused(self):
        write_run(self.root, "default", self.reference, [(42, 0, 0.8)], ["8abc", "9xyz"])
        self.assert_rejected(self.compare(self.reference, [(42, 0, 0.8)]), "different targets")

    def test_a_subset_compares_what_both_sides_were_asked_for(self):
        write_run(self.root, "default", self.reference, [(42, 0, 0.8)], ["8abc", "9xyz"])
        write_run(self.root, "mode", self.reference, [(42, 0, 0.8)])
        (self.root / "list.txt").write_text("8abc\n")
        result = subprocess.run([sys.executable, pool.__file__, "default:mode", "--subset=list.txt"],
                                cwd=self.root, capture_output=True, text=True)
        self.assertIn("[+0.00, +0.00]", result.stdout, result.stderr)

    def test_a_seed_given_twice_is_refused(self):
        write_run(self.root, "mode", self.reference, [(42, 0, 0.8)])
        result = subprocess.run([sys.executable, pool.__file__, "default,default:mode,mode"],
                                cwd=self.root, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("PASS", result.stdout)

    def test_seed_pairing_rejects_fractional_seeds(self):
        other = write_run(self.root, "other", [("42.0000000000000001", 0, 1)], [])
        with self.assertRaisesRegex(ValueError, "seed"):
            pool.paired_by_seed([self.root / "default"], [other])

    def test_malformed_or_nonfinite_sample_is_still_invalid(self):
        for value in ("_0", "nan", ""):
            run = write_run(self.root, "bad", [(42, value, 1)], [])
            with self.assertRaises(ValueError):
                pool.top(run)

    def test_adjacent_integer_seeds_stay_distinct_in_pairing(self):
        seed = 2**53
        first = write_run(self.root, "first", [(seed, 0, 1)], [])
        second = write_run(self.root, "second", [(seed + 1, 0, 1)], [])
        self.assertEqual(pool.paired_by_seed([first, second], [second, first]), [first, second])

    def test_tied_ranks_prefer_lower_seed_before_lower_sample(self):
        seed = 2**53
        run = write_run(self.root, "ties", [(seed + 1, 0, 1), (seed, 1, 1)],
                        [(seed + 1, 0, 0.9), (seed, 1, 0.1)])
        self.assertEqual(pool.top(run), {("8abc", "A", "B"): 0.1})

    def test_conflicting_top_dockq_is_rejected_in_either_order(self):
        rows = [(42, 0, 0.1), (42, 0, 0.9)]
        for scores in (rows, rows[::-1]):
            self.assert_rejected(self.compare(self.reference, scores), "conflicting DockQ")

    def test_conflicting_rankings_cannot_promote_a_sample(self):
        ranks = self.reference + [(42, 1, 0.6), (42, 1, 1.0)]
        self.assert_rejected(self.compare(ranks, [(42, 0, 0.1), (42, 1, 0.9)]), "conflicting ranking_score")

    def test_equivalent_rows_and_integral_decimal_ids_still_pass(self):
        ranks = self.reference + [("42.0", "0.0", "9e-1")]
        result = self.compare(ranks, [("4.2e1", 0, 0.23), (42, "0.0", "0.230")])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1 interfaces", result.stdout)
        self.assertIn("PASS", result.stdout)

    def test_lower_ranked_sample_cannot_rescue_a_real_loss(self):
        result = self.compare(self.reference + [(42, 1, 0.6)], [(42, 0, 0.1), (42, 1, 0.9)])
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("[-100.00, -100.00]", result.stdout)
        self.assertIn("FAIL", result.stdout)

    def test_reused_run_across_pooled_pairs_is_refused(self):
        write_run(self.root, "mode", self.reference, [(42, 0, 0.8)])
        write_run(self.root, "other", self.reference, [(42, 0, 0.8)])
        ok = subprocess.run(
            [sys.executable, pool.__file__, "default:default", "mode:mode"],
            cwd=self.root, capture_output=True, text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        for repeat in ("default:mode", "mode/.:other", "other:mode/"):
            with self.subTest(repeat=repeat):
                result = subprocess.run(
                    [sys.executable, pool.__file__, "default:mode", repeat],
                    cwd=self.root, capture_output=True, text=True,
                )
                self.assert_rejected(result, "more than one pooled pair")

    def test_seed_ids_validates_declared_seeds_and_list(self):
        run = self.root / "seedcheck"
        folder = run / "eval" / "run"
        folder.mkdir(parents=True)
        (folder / "prediction_reference.csv").write_text("pdb_id,seed\na,41\nb,42\n", encoding="utf-8")
        meta = run / "run.json"
        for seeds in ("the input's", [41]):
            meta.write_text(json.dumps({"seeds": seeds}), encoding="utf-8")
            self.assertEqual(pool.seed_ids(str(run), {"a"}), {41})
        meta.write_text(json.dumps({"seeds": [41]}), encoding="utf-8")
        self.assertEqual(pool.seed_ids(str(run), {"missing"}), {41})
        meta.write_text(json.dumps({"seeds": "41"}), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "run.json"):
            pool.seed_ids(str(run), {"b"})
        meta.write_text(json.dumps({"seeds": [41, 42]}), encoding="utf-8")
        self.assertEqual(pool.seed_ids(str(run), {"a"}), {41, 42})

    def test_seed_ids_rejects_bool_and_preserves_json_float_precision(self):
        run = self.root / "seedjson"
        folder = run / "eval" / "run"
        folder.mkdir(parents=True)
        (folder / "prediction_reference.csv").write_text(
            "pdb_id,seed\nhi,9007199254740993\nlo,9007199254740992\n",
            encoding="utf-8",
        )
        meta = run / "run.json"
        for bad in (
            '{"seeds": [true]}',
            '{"seeds": [false]}',
            '{"seeds": 1.0000000000000001}',
            '{"seeds": [1.0000000000000001]}',
        ):
            with self.subTest(raw_json=bad):
                meta.write_text(bad, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "seed"):
                    pool.seed_ids(str(run), {"hi"})

        meta.write_text('{"seeds": [9007199254740993.0]}', encoding="utf-8")
        self.assertEqual(pool.seed_ids(str(run), {"hi"}), {9007199254740993})
        with self.assertRaisesRegex(SystemExit, "run.json"):
            pool.seed_ids(str(run), {"lo"})


if __name__ == "__main__":
    unittest.main()
