"""CPU-only integrity tests for bench/affinity/score.py metrics() and score() guards."""
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tempfile
import unittest
from unittest import mock


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


with mock.patch.dict(sys.modules, prepare=load("prepare")):
    score = load("score")


class MetricsGuardTests(unittest.TestCase):
    def test_length_mismatch_raises_value_error(self):
        scores = [1.0 - i / 100 for i in range(100)]
        labels = [int(i < 10) for i in range(100)]
        for s, y in ((scores + [0.0], labels), (scores, labels + [0])):
            with self.subTest(n_scores=len(s), n_labels=len(y)):
                with self.assertRaises(ValueError):
                    score.metrics(s, y)

    def test_too_few_compounds_for_ef1_raises_value_error(self):
        for n in (0, 1, 50, 99):
            with self.subTest(n=n):
                scores = [float(i) for i in range(n)]
                labels = [int(i == 0) for i in range(n)]
                with self.assertRaises(ValueError):
                    score.metrics(scores, labels)

    def test_all_inactive_or_all_active_raises_value_error(self):
        scores = [1.0 - i / 100 for i in range(100)]
        for labels in ([0] * 100, [1] * 100):
            with self.subTest(active=sum(labels)):
                with self.assertRaises(ValueError):
                    score.metrics(scores, labels)

    def test_invalid_or_boolean_labels_raise_value_error(self):
        scores = [1.0 - i / 100 for i in range(100)]
        for bad_label in (True, False, -1, 2, 0.5, 1.0, "1"):
            with self.subTest(bad_label=bad_label):
                labels = [int(i < 10) for i in range(100)]
                labels[0] = bad_label
                with self.assertRaises(ValueError):
                    score.metrics(scores, labels)

    def test_nonfinite_or_boolean_scores_raise_value_error(self):
        labels = [int(i < 10) for i in range(100)]
        for bad_score in (float("nan"), float("inf"), float("-inf"), True, False, None, "0.5"):
            with self.subTest(bad_score=bad_score):
                scores = [1.0 - i / 100 for i in range(100)]
                scores[5] = bad_score
                with self.assertRaises(ValueError):
                    score.metrics(scores, labels)

    def test_valid_100_compound_cohort(self):
        scores = [1.0 - i / 100 for i in range(100)]
        labels = [int(i < 10) for i in range(100)]
        auroc, ef1, hits = score.metrics(scores, labels)
        self.assertEqual(auroc, 1.0)
        self.assertEqual(ef1, 10.0)
        self.assertEqual(hits, 1.0)


class ScoreCohortGuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / "T"
        self.target.mkdir()
        self.rows = [{"cid": str(i), "active": str(int(i < 125))} for i in range(1000)]
        for arm in score.ARMS:
            for i in range(20):
                block = {
                    f"T_{j}": {"rc": 0, "prob": 1 - j / 1000, "value": j - 500}
                    for j in range(i * 50, (i + 1) * 50)
                }
                path = self.target / f"{i:02d}_{arm}.json"
                path.write_text(json.dumps({"arm": arm, "wall": 50, "scores": block}), encoding="utf-8")

    def test_wrong_cohort_length_rejected(self):
        shorter = self.rows[:950]
        longer = self.rows + [{"cid": str(1000 + i), "active": "0"} for i in range(50)]
        for label, rows in (("short", shorter), ("long", longer)):
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    score.score(self.root, "T", rows)

    def test_duplicate_cids_rejected(self):
        dup_rows = [dict(r) for r in self.rows]
        dup_rows[-1]["cid"] = dup_rows[-2]["cid"]
        # Even if block 19 JSON matched the deduplicated 49-key set, score() must reject duplicate CIDs.
        for arm in score.ARMS:
            path = self.target / f"19_{arm}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            del data["scores"]["T_999"]
            path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ValueError):
            score.score(self.root, "T", dup_rows)

    def test_non_int_zero_rc_rejected(self):
        path = self.target / "19_fast.json"
        for bad_rc in (False, 0.0, True, "0"):
            with self.subTest(bad_rc=bad_rc):
                data = json.loads(path.read_text(encoding="utf-8"))
                data["scores"]["T_999"]["rc"] = bad_rc
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    score.score(self.root, "T", self.rows)

    def test_constant_predictions_raise_value_error_with_context(self):
        for arm, field, const in (("fast", "prob", 0.5), ("float32", "value", -1.0)):
            with self.subTest(arm=arm, field=field):
                saved = {}
                for i in range(20):
                    path = self.target / f"{i:02d}_{arm}.json"
                    raw = path.read_text(encoding="utf-8")
                    saved[path] = raw
                    data = json.loads(raw)
                    for entry in data["scores"].values():
                        entry[field] = const
                    path.write_text(json.dumps(data), encoding="utf-8")
                try:
                    with self.assertRaises(ValueError) as cm:
                        score.score(self.root, "T", self.rows)
                    self.assertNotIsInstance(cm.exception, statistics.StatisticsError)
                    msg = str(cm.exception)
                    self.assertIn("T", msg)
                    self.assertIn(arm, msg)
                    self.assertIn(field, msg)
                finally:
                    for path, raw in saved.items():
                        path.write_text(raw, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
