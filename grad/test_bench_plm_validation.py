"""Pure-CPU validation tests for grad/bench_plm.py (no torch or GPU required)."""
import io
import pathlib
import struct
import subprocess
import sys
import types
import unittest
from unittest import mock
import numpy as np

GRAD_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(GRAD_DIR))
import bench_plm


class _FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.int64)

    def __iter__(self):
        return (_FakeTensor(x) for x in self.arr)

    def ne(self, value):
        return _FakeTensor(self.arr != value)

    def long(self):
        return self

    def sum(self):
        return int(self.arr.sum())

    def pin_memory(self):
        return self

    def cuda(self, non_blocking=False):
        return self


class _FakeScalar:
    def __init__(self, value):
        self._v = float(value)

    def item(self):
        return self._v

    def backward(self):
        pass


class _FakeParam:
    def __init__(self):
        self.requires_grad = True

    def numel(self):
        return 128


class _FakeNet:
    def __init__(self):
        self._p = _FakeParam()
        self.esm = types.SimpleNamespace(
            contact_head=types.SimpleNamespace(requires_grad_=lambda _: None),
            embeddings=types.SimpleNamespace(requires_grad_=lambda _: None),
            encoder=types.SimpleNamespace(layer=[]),
        )

    def cuda(self):
        return self

    def train(self):
        return self

    def parameters(self):
        return [self._p]

    def __call__(self, ids, attention_mask=None, labels=None):
        return types.SimpleNamespace(loss=_FakeScalar(1.5))


class _FakeAutocast:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _fake_torch_modules():
    torch_mod = types.ModuleType("torch")
    torch_mod.long = np.int64
    torch_mod.float32 = np.float32
    torch_mod.bfloat16 = "bf16"
    torch_mod.tensor = lambda data, dtype=None: _FakeTensor(data)
    torch_mod.cuda = types.SimpleNamespace(synchronize=lambda: None)
    torch_mod.autocast = lambda *_a, **_kw: _FakeAutocast()
    torch_mod.optim = types.SimpleNamespace(
        AdamW=lambda *_a, **_kw: types.SimpleNamespace(
            zero_grad=lambda set_to_none=True: None,
            step=lambda: None,
        )
    )
    torch_mod.nn = types.SimpleNamespace(
        utils=types.SimpleNamespace(clip_grad_norm_=lambda *_a, **_kw: _FakeScalar(0.25))
    )

    tf_mod = types.ModuleType("transformers")
    tf_mod.AutoModelForMaskedLM = types.SimpleNamespace(
        from_pretrained=lambda *_a, **_kw: _FakeNet()
    )
    return {"torch": torch_mod, "transformers": tf_mod}


def _pack_batch(b, length):
    ids = np.full((b, length), 4, dtype=np.int32)
    labels = np.full((b, length), -100, dtype=np.int32)
    return struct.pack("<2i", b, length) + ids.tobytes() + labels.tobytes()


class TestBenchPlmValidation(unittest.TestCase):
    def test_measure_valid_and_malformed_outputs(self):
        good = (
            "12345 trainable parameters\n"
            "step 1  residues 100  targets 15  loss 2.5  grad 0.5\n"
            "trained 100 residues in 0.500 s, 200 residues/s\n"
        )
        with mock.patch.object(bench_plm.subprocess, "check_output", return_value=good):
            params, steps, rate, wall = bench_plm.measure(["dummy"])
        self.assertEqual(params, 12345)
        self.assertEqual(rate, 200)
        self.assertEqual(len(steps), 1)
        self.assertGreaterEqual(wall, 0.0)

        bad_outputs = [
            # Missing trainable parameters
            "step 1  residues 100  targets 15  loss 2.5  grad 0.5\n200 residues/s\n",
            # Missing residues/s
            "12345 trainable parameters\nstep 1  residues 100  targets 15  loss 2.5  grad 0.5\n",
            # Missing step lines
            "12345 trainable parameters\ntrained 0 residues in 0.500 s, 200 residues/s\n",
            # Non-positive or non-finite throughput
            "12345 trainable parameters\nstep 1  residues 100  targets 15  loss 2.5  grad 0.5\n0 residues/s\n",
            "12345 trainable parameters\nstep 1  residues 100  targets 15  loss 2.5  grad 0.5\n-10 residues/s\n",
            "12345 trainable parameters\nstep 1  residues 100  targets 15  loss 2.5  grad 0.5\nnan residues/s\n",
            "12345 trainable parameters\nstep 1  residues 100  targets 15  loss 2.5  grad 0.5\ninf residues/s\n",
            # Non-finite or non-numeric loss/grad
            "12345 trainable parameters\nstep 1  residues 100  targets 15  loss nan  grad 0.5\n200 residues/s\n",
            "12345 trainable parameters\nstep 1  residues 100  targets 15  loss 2.5  grad inf\n200 residues/s\n",
        ]
        for out in bad_outputs:
            with self.subTest(out=out):
                with mock.patch.object(bench_plm.subprocess, "check_output", return_value=out):
                    with self.assertRaises(ValueError):
                        bench_plm.measure(["dummy"])

    def test_cli_rejects_invalid_lr(self):
        script = str(GRAD_DIR / "bench_plm.py")
        for bad_lr in ("nan", "inf", "-inf", "0", "-1e-5"):
            with self.subTest(bad_lr=bad_lr):
                proc = subprocess.run(
                    [
                        sys.executable,
                        script,
                        "--model=esm2-8m",
                        "--weights=/nonexistent/w",
                        "--fasta=/nonexistent/f.fa",
                        f"--lr={bad_lr}",
                    ],
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("--lr", proc.stderr)

    def test_reference_batch_decoding_and_elapsed_guard(self):
        # Valid batch payload succeeds on pure CPU with stubbed torch/transformers.
        valid_raw = _pack_batch(2, 4)
        args = types.SimpleNamespace(
            batches="fake_batches",
            fasta="fake.fa",
            batch=2,
            max_length=4,
            steps=1,
            weights="fake_weights",
            model="esm2-8m",
            lora_targets=None,
            train_layers=None,
            lr=1e-5,
        )
        with mock.patch.dict(sys.modules, _fake_torch_modules()):
            with mock.patch.object(bench_plm.subprocess, "check_output", return_value=valid_raw):
                with mock.patch.object(bench_plm.time, "perf_counter", side_effect=[1.0, 2.0]):
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        bench_plm.reference(args)
                    self.assertIn("residues/s", buf.getvalue())

            # Non-positive elapsed time must raise ValueError rather than ZeroDivisionError.
            with mock.patch.object(bench_plm.subprocess, "check_output", return_value=valid_raw):
                with mock.patch.object(bench_plm.time, "perf_counter", side_effect=[1.0, 1.0]):
                    with self.assertRaises(ValueError):
                        bench_plm.reference(args)

            # Malformed binary batch payloads must all raise ValueError.
            bad_payloads = [
                b"\x01\x02\x03",                      # not a multiple of 4 bytes
                b"",                                   # truncated header
                struct.pack("<1i", 1),                 # half header
                struct.pack("<2i", 0, 4),              # zero batch size
                struct.pack("<2i", -1, 4),             # negative batch size
                struct.pack("<2i", 2, 0),              # zero length
                struct.pack("<2i", 2, -3),             # negative length
                valid_raw[:-4],                        # truncated payload
                valid_raw + struct.pack("<1i", 0),     # trailing words
            ]
            for raw in bad_payloads:
                with self.subTest(raw_len=len(raw)):
                    with mock.patch.object(bench_plm.subprocess, "check_output", return_value=raw):
                        with self.assertRaises(ValueError):
                            bench_plm.reference(args)


if __name__ == "__main__":
    unittest.main()
