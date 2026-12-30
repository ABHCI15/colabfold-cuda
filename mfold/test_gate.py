"""Pure-CPU unit tests for mfold/gate.py batch_arm validation."""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import gate


def make_npy(L, values=None):
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({L}, {L}), }}"
    pad = (16 - (10 + len(header) + 1) % 16) % 16
    hdr = (header + " " * pad + "\n").encode("ascii")
    if values is None:
        values = [0.25] * (L * L)
    payload = b"".join(struct.pack("<f", v) for v in values)
    return b"\x93NUMPY\x01\x00" + len(hdr).to_bytes(2, "little") + hdr + payload


def make_contacts(L=7, score=0.75):
    return json.dumps({"n_residues": L, "pairs": [[1, L]], "score": [score]})


class MfoldBatchArmTests(unittest.TestCase):
    def _run_batch(self, on_mixed, on_all_skipped=None):
        with tempfile.TemporaryDirectory() as tmp:
            def fake_run(cmd, **kwargs):
                out = Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--out=")))
                if out.name == "all-skipped":
                    if on_all_skipped is not None:
                        return on_all_skipped(cmd, out)
                    return subprocess.CompletedProcess(cmd, 1, "", "Error: --batch skipped all 2 records\n")
                return on_mixed(cmd, out)

            with mock.patch.object(gate.subprocess, "run", side_effect=fake_run):
                return gate.batch_arm("", tmp)

    def test_valid_mixed_and_all_skipped_passes(self):
        def ok_mixed(cmd, out):
            valid = out / "valid"
            valid.mkdir(parents=True, exist_ok=True)
            (valid / "contacts.json").write_text(make_contacts(7), encoding="utf-8")
            (valid / "score.npy").write_bytes(make_npy(7))
            return subprocess.CompletedProcess(cmd, 0, "mfold: 1 proteins\n", "")

        self.assertEqual(self._run_batch(ok_mixed), [])

    def test_empty_or_corrupt_contacts_json_fails(self):
        cases = [
            ("empty_file", ""),
            ("bad_json", "{not json"),
            ("wrong_length", json.dumps({"n_residues": 8, "pairs": [[1, 7]], "score": [0.5]})),
            ("empty_pairs", json.dumps({"n_residues": 7, "pairs": [], "score": []})),
            ("nan_score", '{"n_residues": 7, "pairs": [[1, 7]], "score": [NaN]}'),
        ]
        for label, body in cases:
            with self.subTest(case=label):
                def bad_mixed(cmd, out, text=body):
                    valid = out / "valid"
                    valid.mkdir(parents=True, exist_ok=True)
                    (valid / "contacts.json").write_text(text, encoding="utf-8")
                    (valid / "score.npy").write_bytes(make_npy(7))
                    return subprocess.CompletedProcess(cmd, 0, "", "")

                problems = self._run_batch(bad_mixed)
                self.assertTrue(any("contacts.json" in p for p in problems), problems)

    def test_empty_corrupt_or_nonfinite_score_npy_fails(self):
        nan_vals = [0.25] * 49
        nan_vals[12] = float("nan")
        inf_vals = [0.25] * 49
        inf_vals[0] = float("inf")
        cases = [
            ("empty_file", b""),
            ("bad_magic", b"not-a-npy-file"),
            ("wrong_shape", make_npy(6)),
            ("nan_value", make_npy(7, nan_vals)),
            ("inf_value", make_npy(7, inf_vals)),
        ]
        for label, payload in cases:
            with self.subTest(case=label):
                def bad_mixed(cmd, out, raw=payload):
                    valid = out / "valid"
                    valid.mkdir(parents=True, exist_ok=True)
                    (valid / "contacts.json").write_text(make_contacts(7), encoding="utf-8")
                    (valid / "score.npy").write_bytes(raw)
                    return subprocess.CompletedProcess(cmd, 0, "", "")

                problems = self._run_batch(bad_mixed)
                self.assertTrue(any("score.npy" in p for p in problems), problems)

    def test_skipped_records_producing_output_fail(self):
        for skipped in ("short", "six"):
            with self.subTest(arm="mixed", skipped=skipped):
                def leak_mixed(cmd, out, bad_name=skipped):
                    valid = out / "valid"
                    valid.mkdir(parents=True, exist_ok=True)
                    (valid / "contacts.json").write_text(make_contacts(7), encoding="utf-8")
                    (valid / "score.npy").write_bytes(make_npy(7))
                    (out / bad_name).mkdir(parents=True, exist_ok=True)
                    return subprocess.CompletedProcess(cmd, 0, "", "")

                problems = self._run_batch(leak_mixed)
                self.assertTrue(any(skipped in p for p in problems), problems)

            with self.subTest(arm="all-skipped", skipped=skipped):
                def leak_all_skipped(cmd, out, bad_name=skipped):
                    (out / bad_name).mkdir(parents=True, exist_ok=True)
                    return subprocess.CompletedProcess(cmd, 1, "", "Error: --batch skipped all 2 records\n")

                def ok_mixed(cmd, out):
                    valid = out / "valid"
                    valid.mkdir(parents=True, exist_ok=True)
                    (valid / "contacts.json").write_text(make_contacts(7), encoding="utf-8")
                    (valid / "score.npy").write_bytes(make_npy(7))
                    return subprocess.CompletedProcess(cmd, 0, "", "")

                problems = self._run_batch(ok_mixed, on_all_skipped=leak_all_skipped)
                self.assertTrue(any(skipped in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
