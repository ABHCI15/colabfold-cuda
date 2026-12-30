"""Pure-CPU / pure-NumPy unit tests for grad/make_boltz2_map.py (no torch/GPU)."""
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

GRAD_DIR = Path(__file__).resolve().parent
if str(GRAD_DIR) not in sys.path:
    sys.path.insert(0, str(GRAD_DIR))

import make_boltz2_map as mbm  # noqa: E402


def _setup_synthetic_main(tmp_path, uncopied_val=3.5):
    """Create a tiny synthetic --af3am converter and --bundle with zero torch usage."""
    af3am = tmp_path / "af3am"
    conv_dir = af3am / "converters"
    conv_dir.mkdir(parents=True)
    (conv_dir / "__init__.py").write_text("", encoding="utf-8", newline="\n")
    (conv_dir / "boltz2.py").write_text(
        "import numpy as np\n"
        "def map_boltz2_to_af3(full):\n"
        "    return {'s': {'w': np.asarray(full['src_a'], dtype=np.float32)}}\n",
        encoding="utf-8",
        newline="\n",
    )

    sd = {
        "src_a": np.array([1.25, -2.5], dtype=np.float32),
        "src_unused": np.array([uncopied_val], dtype=np.float32),
    }
    alias = {"src_a_alias": "src_a"}
    buffers = {"confidence_module.boundaries": np.array([0.0], dtype=np.float32)}

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "w.bin").write_bytes(np.asarray(sd["src_a"], dtype="<f4").tobytes())
    manifest = {
        "tensors": {
            "s/w": {"file": "w.bin", "byteOffset": 0, "shape": [2]},
        }
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
    return af3am, bundle, (sd, alias, buffers)


def _run_main_with_fake(tmp_path, out_dir, uncopied_val=3.5, toruns_override=None):
    af3am, bundle, state = _setup_synthetic_main(tmp_path, uncopied_val=uncopied_val)
    argv = [
        "make_boltz2_map.py",
        "--ckpt", str(tmp_path / "dummy.ckpt"),
        "--af3am", str(af3am),
        "--bundle", str(bundle),
        "--out", str(out_dir),
    ]
    saved_modules = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "converters" or k.startswith("converters.")}
    saved_path = sys.path.copy()
    try:
        with mock.patch.object(sys, "argv", argv), mock.patch.object(mbm, "load_state_dict", return_value=state):
            if toruns_override is not None:
                with mock.patch.object(mbm, "toRuns", side_effect=toruns_override):
                    mbm.main()
            else:
                mbm.main()
    finally:
        sys.path[:] = saved_path
        for k in list(sys.modules):
            if k == "converters" or k.startswith("converters."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


class MakeBoltz2MapTests(unittest.TestCase):
    def test_check_int32_range_rejects_bsteps_and_int64_min_without_abs_overflow(self):
        # Exact int32 bounds pass and emit little-endian <i4.
        ok = mbm.check_int32_range(np.array([-(2**31), 0, 2**31 - 1], dtype=np.int64), "bounds")
        self.assertEqual(ok.dtype, np.dtype("<i4"))
        self.assertEqual(ok.tobytes(), struct.pack("<3i", -(2**31), 0, 2**31 - 1))

        # bsteps = [2**31] must be rejected.
        with self.assertRaises(ValueError):
            mbm.check_int32_range([2**31], "boltz2map.bstep")

        # INT64_MIN (-2**63) overflows np.abs() back to INT64_MIN < 2**31-1; must be rejected.
        with self.assertRaises(ValueError):
            mbm.check_int32_range(np.array([[0, 0, 1, 1, 0, -(2**63), 0, -1, -1]], dtype=np.int64), "boltz2map.runs")

        # Unsigned overflow must also be rejected.
        with self.assertRaises(ValueError):
            mbm.check_int32_range(np.array([2**31], dtype=np.uint64), "boltz2map.bstep")

    def test_main_rejects_bsteps_overflow_and_int64_min_run(self):
        # End-to-end main() check (reproduces unpatched silent wrap / np.abs(INT64_MIN) bypass).
        cases = (
            ("bstep_2p31", lambda *a: [(0, 2, 1, 0, 0, 1, -1, -1, 1.0, 2**31)]),
            ("run_int64_min", lambda *a: [(0, 2, 0, 0, -(2**63), 0, -1, -1, 1.0, 0)]),
        )
        for label, fake_runs in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / "out"
                    with self.assertRaises(SystemExit):
                        _run_main_with_fake(Path(tmp), out, toruns_override=fake_runs)
                    self.assertFalse((out / "model.idx").exists())

    def test_rejects_nonfinite_kvals_and_uncopied_source_tensors(self):
        # Direct helper checks.
        for bad_k in ([np.nan], [np.inf], [1e39]):
            with self.subTest(kvals=bad_k):
                with self.assertRaises(ValueError):
                    mbm.as_finite_f32(np.array(bad_k, dtype=np.float64), "boltz2map.k")

        # End-to-end main() rejects non-finite uncopied sd[k] without clobbering existing map.
        for label, bad_val in (("nan", np.nan), ("inf", np.inf)):
            with self.subTest(uncopied=label):
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / "out"
                    out.mkdir()
                    orig = {
                        "model.bin": b"OLDBIN!!",
                        "model.idx": "m old 1\n",
                        "names.txt": "old\n",
                        "aliases.txt": "a b\n",
                    }
                    (out / "model.bin").write_bytes(orig["model.bin"])
                    for fn in ("model.idx", "names.txt", "aliases.txt"):
                        (out / fn).write_text(orig[fn], encoding="utf-8", newline="\n")

                    with self.assertRaises(SystemExit):
                        _run_main_with_fake(Path(tmp), out, uncopied_val=bad_val)

                    self.assertEqual((out / "model.bin").read_bytes(), orig["model.bin"])
                    for fn in ("model.idx", "names.txt", "aliases.txt"):
                        self.assertEqual((out / fn).read_text(encoding="utf-8"), orig[fn])
                    self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(orig.keys()))

        # write_boltz2_map rejects non-finite kvals too.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with self.assertRaises(ValueError):
                mbm.write_boltz2_map(
                    out,
                    names=["s/w"],
                    keys=["src_a"],
                    sizes=[2],
                    runs=[(0, 0, 2, 1, 0, 0, 1, -1, -1)],
                    kvals=[1e39],
                    bsteps=[0],
                    covered=np.array([True]),
                    sd={"src_a": np.array([1.0, 2.0], dtype=np.float32)},
                    alias={},
                )
            self.assertFalse((out / "model.idx").exists())

    def test_valid_roundtrip_little_endian_payload_and_clean_handles(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            _run_main_with_fake(Path(tmp), out, uncopied_val=3.5)

            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                ["aliases.txt", "model.bin", "model.idx", "names.txt"],
            )
            self.assertEqual((out / "names.txt").read_text(encoding="utf-8").splitlines(), ["s/w", "src_a", "src_unused"])
            self.assertEqual((out / "aliases.txt").read_text(encoding="utf-8"), "src_a_alias src_a\n")

            idx_lines = (out / "model.idx").read_text(encoding="utf-8").splitlines()
            entries = {}
            for line in idx_lines:
                parts = line.split()
                if parts[0] in ("i", "t"):
                    entries[parts[1]] = (parts[0], int(parts[2]), int(parts[3]))

            raw = (out / "model.bin").read_bytes()
            kind_r, off_r, len_r = entries["boltz2map.runs"]
            self.assertEqual((kind_r, len_r), ("i", 9))
            self.assertEqual(
                struct.unpack("<9i", raw[off_r * 4:(off_r + len_r) * 4]),
                (0, 0, 2, 1, 0, 0, 1, -1, -1),
            )
            kind_b, off_b, len_b = entries["boltz2map.bstep"]
            self.assertEqual((kind_b, len_b), ("i", 1))
            self.assertEqual(struct.unpack("<i", raw[off_b * 4:(off_b + 1) * 4]), (0,))

            kind_k, off_k, len_k = entries["boltz2map.k"]
            self.assertEqual((kind_k, len_k), ("t", 1))
            self.assertEqual(struct.unpack("<f", raw[off_k * 4:(off_k + 1) * 4]), (1.0,))

            kind_s, off_s, len_s = entries["boltz2source.1"]
            self.assertEqual((kind_s, len_s), ("t", 1))
            self.assertEqual(struct.unpack("<f", raw[off_s * 4:(off_s + 1) * 4]), (3.5,))

    def test_injected_names_replace_failure_rolls_back_all_four_files(self):
        for existing, exc_type, after_rename in (
            (True, OSError, False),
            (True, KeyboardInterrupt, True),
            (False, OSError, False),
            (False, KeyboardInterrupt, True),
        ):
            with self.subTest(existing=existing, exc=exc_type.__name__, after_rename=after_rename):
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / "out"
                    orig = {
                        "model.bin": struct.pack("<2f", 10.0, 20.0),
                        "model.idx": "t prev 0 2\n",
                        "names.txt": "prev_bundle\nprev_src\n",
                        "aliases.txt": "prev_alias prev_src\n",
                    }
                    if existing:
                        out.mkdir()
                        (out / "model.bin").write_bytes(orig["model.bin"])
                        for fn in ("model.idx", "names.txt", "aliases.txt"):
                            (out / fn).write_text(orig[fn], encoding="utf-8", newline="\n")

                    names_path = out / "names.txt"
                    real_replace = os.replace
                    tripped = False

                    def fail_names_publish(src_p, dst_p):
                        nonlocal tripped
                        if not tripped and os.path.abspath(os.fspath(dst_p)) == os.path.abspath(os.fspath(names_path)):
                            tripped = True
                            if after_rename:
                                real_replace(src_p, dst_p)
                            raise exc_type("simulated names.txt replace failure")
                        return real_replace(src_p, dst_p)

                    with mock.patch.object(os, "replace", side_effect=fail_names_publish):
                        with self.assertRaises(exc_type):
                            mbm.write_boltz2_map(
                                out,
                                names=["s/w"],
                                keys=["src_a", "src_unused"],
                                sizes=[2, 1],
                                runs=[(0, 0, 2, 1, 0, 0, 1, -1, -1)],
                                kvals=[1.0],
                                bsteps=[0],
                                covered=np.array([True, False]),
                                sd={
                                    "src_a": np.array([1.0, 2.0], dtype=np.float32),
                                    "src_unused": np.array([3.5], dtype=np.float32),
                                },
                                alias={"src_a_alias": "src_a"},
                            )

                    self.assertTrue(tripped)
                    if existing:
                        self.assertEqual((out / "model.bin").read_bytes(), orig["model.bin"])
                        for fn in ("model.idx", "names.txt", "aliases.txt"):
                            self.assertEqual((out / fn).read_text(encoding="utf-8"), orig[fn])
                        self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(orig.keys()))
                    else:
                        self.assertEqual(list(out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
