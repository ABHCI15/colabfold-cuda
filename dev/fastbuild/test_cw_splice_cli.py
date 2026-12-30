"""Pure-CPU CLI validation and atomic-write regression tests for dev/fastbuild/cw_splice.py."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "cw_splice.py"


def load_mod():
    spec = importlib.util.spec_from_file_location("cw_splice_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SAMPLE_FATBIN = (
    "static const unsigned long long fatbinData[2];\n"
    "asm(\n"
    '".section .nv_fatbin\\n"\n'
    '".quad 0x1234\\n"\n'
    ");\n"
    "extern const unsigned long long fatbinData[2];\n"
)


class CwSpliceCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True,
            text=True,
        )

    def test_unknown_subcommand_and_wrong_arity_fail_nonzero(self):
        real = self.tmp / "real.fatbin.c"
        skel = self.tmp / "skel.c"
        host = self.tmp / "host.s"
        out = self.tmp / "out.s"
        real.write_text(SAMPLE_FATBIN, encoding="utf-8")
        # Build valid skeleton + host so fallthrough into splice would succeed if subcommand weren't validated.
        p = self._run_cli("skeleton", str(real), str(skel))
        self.assertEqual(p.returncode, 0, p.stderr)
        host.write_text("\t.text\n\tCFW_FATBIN_PLACEHOLDER\n\tret\n", encoding="utf-8")

        bad_invocations = [
            [],
            ["bogus", str(host), str(real), str(skel), str(out)],
            ["skeleton", str(real)],
            ["skeleton", str(real), str(skel), "extra"],
            ["repath", "a", "b", str(real)],
            ["repath", "a", "b", str(real), str(out), "extra"],
            ["splice", str(host), str(real), str(skel)],
            ["splice", str(host), str(real), str(skel), str(out), "extra"],
        ]
        for args in bad_invocations:
            with self.subTest(args=args):
                if out.exists():
                    out.unlink()
                res = self._run_cli(*args)
                self.assertNotEqual(res.returncode, 0, f"expected failure for args={args}")
                self.assertFalse(out.exists(), f"bad invocation {args} must not create output")

        # Valid splice still succeeds cleanly.
        ok = self._run_cli("splice", str(host), str(real), str(skel), str(out))
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn(".quad 0x1234", out.read_text(encoding="utf-8"))

    def test_repath_rejects_empty_from_and_writes_atomically(self):
        src = self.tmp / "in.stub.c"
        dst = self.tmp / "out.stub.c"
        src.write_bytes(b'# 1 "/old/dir/stub.c"\n')
        dst.write_bytes(b"ORIGINAL_DST")

        # Empty FROM must fail instead of inserting TO between every byte.
        res = self._run_cli("repath", "", "/new/", str(src), str(dst))
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(dst.read_bytes(), b"ORIGINAL_DST")

        # Atomic repath: if os.replace fails, original dst is untouched and no temp file leaks.
        mod = load_mod()
        before_entries = set(os.listdir(self.tmp))
        with mock.patch.object(mod.os, "replace", side_effect=OSError("simulated replace failure")):
            with self.assertRaises(OSError):
                mod.main(["repath", "/old/", "/new/", str(src), str(dst)])
        self.assertEqual(dst.read_bytes(), b"ORIGINAL_DST")
        self.assertEqual(set(os.listdir(self.tmp)), before_entries)

        # Normal repath succeeds and replaces byte-for-byte.
        ok = self._run_cli("repath", "/old/", "/new/", str(src), str(dst))
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(dst.read_bytes(), b'# 1 "/new/dir/stub.c"\n')

    def test_write_cleans_up_tempfile_on_write_and_replace_errors(self):
        mod = load_mod()
        target = self.tmp / "target.txt"
        target.write_text("KEEP", encoding="utf-8")
        before = set(os.listdir(self.tmp))

        def failing_chunks():
            yield "partial"
            raise RuntimeError("boom during write")

        with self.assertRaisesRegex(RuntimeError, "boom during write"):
            mod.write(str(target), failing_chunks())
        self.assertEqual(target.read_text(encoding="utf-8"), "KEEP")
        self.assertEqual(set(os.listdir(self.tmp)), before)

        with mock.patch.object(mod.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                mod.write(str(target), ["new content"])
        self.assertEqual(target.read_text(encoding="utf-8"), "KEEP")
        self.assertEqual(set(os.listdir(self.tmp)), before)


if __name__ == "__main__":
    unittest.main()
