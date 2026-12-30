"""Pure-CPU unit tests for plm/annotate_sae.py hardening (zero pyarrow dependency)."""
import csv
import gc
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import annotate_sae as sae


class FakeScalar:
    def __init__(self, value):
        self._value = value

    def as_py(self):
        return self._value


class FakeColumn:
    def __init__(self, values):
        self._values = list(values)

    def to_pylist(self):
        return list(self._values)

    def __getitem__(self, idx):
        return FakeScalar(self._values[idx])


class FakeTable:
    def __init__(self, feature_ids, categories, summaries):
        self.columns = (
            FakeColumn(feature_ids),
            FakeColumn(categories),
            FakeColumn(summaries),
        )


def write_valid_export(root, prefix="p", meta_overrides=None):
    meta = dict(sae.CODEBOOK, normalized=True, fasta=False, residues=2)
    if meta_overrides:
        meta.update(meta_overrides)
    (root / f"{prefix}_sae.json").write_text(json.dumps(meta), encoding="utf-8")
    ids = np.tile(np.arange(sae.CODEBOOK["k"], dtype=np.int32), (2, 1))
    values = np.zeros_like(ids, dtype=np.float32)
    values[:, 0] = 1.5
    np.save(root / f"{prefix}_sae_ids.npy", ids)
    np.save(root / f"{prefix}_sae_values.npy", values)
    return str(root / prefix)


class AnnotateSaeHardeningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(gc.collect)
        self.tmp = Path(tmp.name)

    def test_null_summary_cell_handled_as_empty_string(self):
        table = FakeTable(
            feature_ids=[0, 1],
            categories=[None, "binding"],
            summaries=[None, "line one\nline two"],
        )
        fields = sae.AnnotationFields(table)
        ids = np.zeros((1, sae.CODEBOOK["k"]), dtype=np.int32)
        ids[0, 1] = 1
        scores = np.zeros_like(ids, dtype=np.float32)
        scores[0, 0] = 0.5
        scores[0, 1] = 2.0

        buf = io.BytesIO()
        sae.write_rows(buf, (ids, scores, ["seq1"], [0, 1]), fields, top_k=2)
        rows = list(csv.DictReader(io.StringIO(buf.getvalue().decode("utf-8"), newline=""), delimiter="\t"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["category"], "")
        self.assertEqual(rows[0]["summary"], "")
        self.assertEqual(rows[1]["category"], "binding")
        self.assertEqual(rows[1]["summary"], "line one line two")

    def test_tsv_field_quotes_carriage_return_like_csv_writer(self):
        samples = [
            "plain",
            'a"b',
            "a\tb",
            "a\nb",
            "a\rb",
            "a\r\nb",
            "cat\rwith\rcr",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                expected_buf = io.StringIO()
                csv.writer(expected_buf, delimiter="\t", lineterminator="\n").writerow([sample, "ok"])
                actual_line = sae.tsv_field(sample) + b"\tok\n"
                self.assertEqual(actual_line, expected_buf.getvalue().encode("utf-8"))
                parsed = list(csv.reader(io.StringIO(actual_line.decode("utf-8"), newline=""), delimiter="\t"))
                self.assertEqual(parsed, [[sample, "ok"]])

    def test_write_rows_with_cr_in_category_round_trips_csv_reader(self):
        table = FakeTable(feature_ids=[0], categories=["cat\rpart"], summaries=["ok"])
        fields = sae.AnnotationFields(table)
        ids = np.zeros((1, sae.CODEBOOK["k"]), dtype=np.int32)
        scores = np.zeros_like(ids, dtype=np.float32)
        scores[0, 0] = 1.0
        buf = io.BytesIO()
        sae.write_rows(buf, (ids, scores, ["rec\r1"], [0, 1]), fields, top_k=1)
        rows = list(csv.DictReader(io.StringIO(buf.getvalue().decode("utf-8"), newline=""), delimiter="\t"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["record_id"], "rec\r1")
        self.assertEqual(rows[0]["category"], "cat\rpart")

    def test_read_export_enforces_exact_codebook_types(self):
        bad_overrides = [
            {"residual_update": 0},
            {"layer": 60.0},
            {"codebook_dim": 16384.0},
            {"k": 64.0},
        ]
        for idx, override in enumerate(bad_overrides):
            with self.subTest(override=override):
                prefix = write_valid_export(self.tmp, prefix=f"bad{idx}", meta_overrides=override)
                with self.assertRaisesRegex(ValueError, "applies only"):
                    sae.read_export(prefix)

        good_prefix = write_valid_export(self.tmp, prefix="good")
        ids, values, names, offsets = sae.read_export(good_prefix)
        self.assertEqual(ids.shape, (2, sae.CODEBOOK["k"]))
        self.assertEqual(values.shape, (2, sae.CODEBOOK["k"]))
        self.assertEqual(names, ["sequence"])
        self.assertEqual(offsets, [0, 2])

    def test_missing_feature_id_raises_value_error_and_main_handles_cleanly(self):
        table = FakeTable(feature_ids=[1], categories=["c"], summaries=["s"])
        fields = sae.AnnotationFields(table)
        with self.assertRaisesRegex(ValueError, "0"):
            _ = fields[0]

        prefix = write_valid_export(self.tmp, prefix="miss")
        out = self.tmp / "out.tsv"
        ann = self.tmp / "fake.parquet"
        ann.write_bytes(b"")
        stderr = io.StringIO()
        with mock.patch.object(sae, "read_table", return_value=fields), \
                mock.patch.object(sys, "argv", ["annotate_sae.py", f"--prefix={prefix}", f"--annotations={ann}", f"--out={out}"]), \
                mock.patch.object(sys, "stderr", stderr):
            with self.assertRaises(SystemExit) as ctx:
                sae.main()
        self.assertEqual(ctx.exception.code, 2)
        del ctx
        self.assertIn("0", stderr.getvalue())
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
