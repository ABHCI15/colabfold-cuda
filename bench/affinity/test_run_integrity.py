"""CPU-only integrity tests for bench/affinity/run.py result() validation."""
import importlib.util
import json
from pathlib import Path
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
    run = load("run")


class RunResultIntegrityTests(unittest.TestCase):
    def run_raw(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pred = root / "prediction.json"
            pred.write_text(text, encoding="utf-8")
            got = run.result(pred, 0, "case.log")
            # Every result() output must remain serializable by atomic(..., allow_nan=False).
            run.atomic(root / "chunk.json", {"arm": "fast", "wall": 1.0, "scores": {"T_1": got}})
            return got

    def test_non_dict_json_root_rejected(self):
        for payload in ("[]", "[1, 2]", '"ok"', "42", "null", "true"):
            with self.subTest(payload=payload):
                got = self.run_raw(payload)
                self.assertIn("error", got)
                self.assertNotIn("prob", got)
                self.assertNotIn("value", got)
                self.assertEqual(got["log"], "case.log")

    def test_non_json_nan_and_infinity_constants_rejected(self):
        payloads = [
            '{"affinity_pred_value": NaN, "affinity_probability_binary": 0.5}',
            '{"affinity_pred_value": -1.5, "affinity_probability_binary": Infinity}',
            '{"affinity_pred_value": -1.5, "affinity_probability_binary": 0.5, "iptm": NaN}',
            '{"affinity_pred_value": -1.5, "affinity_probability_binary": 0.5, "tokens": Infinity}',
            '{"affinity_pred_value": -1.5, "affinity_probability_binary": 0.5, "sample": -Infinity}',
            '{"affinity_pred_value": -1.5, "affinity_probability_binary": 0.5, "sample": [0.2, NaN]}',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                got = self.run_raw(payload)
                self.assertIn("error", got)
                self.assertNotIn("prob", got)
                self.assertNotIn("value", got)
                for k in ("iptm", "tokens", "sample"):
                    self.assertNotIn(k, got)

    def test_optional_boolean_fields_rejected_before_setting_prob_or_value(self):
        for key in ("iptm", "tokens", "sample"):
            for bad in (True, False, [True], {"nested": False}):
                with self.subTest(key=key, bad=bad):
                    payload = json.dumps(
                        {
                            "affinity_pred_value": -2.5,
                            "affinity_probability_binary": 0.7,
                            key: bad,
                        }
                    )
                    got = self.run_raw(payload)
                    self.assertIn("error", got)
                    self.assertNotIn("prob", got)
                    self.assertNotIn("value", got)
                    self.assertNotIn(key, got)

    def test_nonfinite_and_unserializable_optional_values_rejected(self):
        base = {"affinity_pred_value": -2.5, "affinity_probability_binary": 0.7}
        cases = [
            ("iptm_nan", dict(base, iptm=float("nan"))),
            ("iptm_inf", dict(base, iptm=float("inf"))),
            ("sample_nested_ninf", dict(base, sample=[1.0, float("-inf")])),
            ("tokens_object", dict(base, tokens=object())),
            ("sample_non_str_key", dict(base, sample={1: 2})),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pred = root / "prediction.json"
            pred.write_text("{}", encoding="utf-8")
            for label, fake_data in cases:
                with self.subTest(label=label):
                    with mock.patch.object(run.json, "loads", return_value=fake_data):
                        got = run.result(pred, 0, "case.log")
                    self.assertIn("error", got)
                    self.assertNotIn("prob", got)
                    self.assertNotIn("value", got)
                    run.atomic(root / f"{label}.json", got)

    def test_valid_optional_fields_preserved_and_atomic_serializable(self):
        payload = json.dumps(
            {
                "affinity_pred_value": -2.5,
                "affinity_probability_binary": 0.7,
                "tokens": 256,
                "sample": 2,
                "iptm": 0.85,
            }
        )
        got = self.run_raw(payload)
        self.assertEqual(
            got,
            {"rc": 0, "value": -2.5, "prob": 0.7, "tokens": 256, "sample": 2, "iptm": 0.85},
        )


if __name__ == "__main__":
    unittest.main()
