"""Pure-CPU unit tests for dev/fastcc/preproc_key.py soundness and guardrails.

Run from the repository root: python3 -m unittest dev/fastcc/test_preproc_key.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "dev" / "fastcc"))
import preproc_key


class PreprocKeyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.gxx = shutil.which("g++")
        if not self.gxx:
            self.skipTest("g++ not available")
        self.src = self.tmp / "unit.cu"
        self.hdr = self.tmp / "defs.cuh"
        self.hdr.write_text(
            "#ifdef __CUDA_ARCH__\n"
            "#if __CUDA_ARCH__ == 900\nint sm90() { return 90; }\n#else\nint sm80() { return 80; }\n#endif\n"
            "#endif\n"
            "int host_val() { return 42; }\n",
            encoding="utf-8",
        )
        self.src.write_text('#include "defs.cuh"\n', encoding="utf-8")

    def _make_dryrun(self, archs=(800,), nvcc_ver="12.8", extra_dry_flags="", drop_dev_pass=False, drop_cicc=False):
        gxx = self.gxx

        def fake_run(cmd, *args, **kwargs):
            if cmd[-1] == "--version":
                if os.path.basename(cmd[0]) == "nvcc":
                    return subprocess.CompletedProcess(cmd, 0, f"Cuda compilation tools, release {nvcc_ver}\n".encode(), b"")
                return subprocess.CompletedProcess(cmd, 0, b"g++ (Ubuntu 13.3.0) 13.3.0\n", b"")
            if "--dryrun" in cmd:
                s = cmd[cmd.index("--compile") + 1]
                defs = [a for a in cmd if a.startswith("-D")]
                def_s = " ".join(f'"{d}"' for d in defs)
                lines = [
                    "#$ TOP=/fake/cuda",
                    "#$ CICC_PATH=/fake/cuda/nvvm/bin",
                    f'#$ {gxx} -std=c++17 -E -x c++ {def_s} {extra_dry_flags} "{s}" -o "/tmp/tmpxft_00000001_00000000-5_u.cpp4.ii"',
                    f'#$ cudafe++ --orig_src_file_name "{s}" "/tmp/tmpxft_00000001_00000000-5_u.cpp4.ii"',
                ]
                if not drop_dev_pass:
                    for idx, a in enumerate(archs):
                        ii = f"/tmp/tmpxft_00000001_00000000-{7 + idx}_u.compute_{a // 10}.cpp1.ii"
                        ptx = f"/tmp/tmpxft_00000001_00000000-{7 + idx}_u.compute_{a // 10}.ptx"
                        lines.append(f'#$ {gxx} -std=c++17 -D__CUDA_ARCH__={a} -E -x c++ {def_s} {extra_dry_flags} "{s}" -o "{ii}"')
                        if not drop_cicc:
                            lines.append(f'#$ "$CICC_PATH/cicc" -arch compute_{a // 10} "{ii}" -o "{ptx}"')
                lines.append(f'#$ {gxx} -std=c++17 -c -x c++ "/tmp/tmpxft_00000001_00000000-6_u.cudafe1.cpp" -o "/dev/null"')
                return subprocess.CompletedProcess(cmd, 0, ("\n".join(lines) + "\n").encode(), b"")
            raise AssertionError(f"unexpected subprocess.run: {cmd}")

        return fake_run

    def test_debug_and_lineinfo_flags_skip_fallback(self):
        cases = [
            ["nvcc", "-g", "-c", str(self.src)],
            ["nvcc", "-G", "-c", str(self.src)],
            ["nvcc", "-lineinfo", "-c", str(self.src)],
            ["nvcc", "--generate-line-info", "-c", str(self.src)],
            ["nvcc", "--debug", "-c", str(self.src)],
            ["nvcc", "--device-debug", "-c", str(self.src)],
            ["nvcc", "-Xcompiler=-g2", "-c", str(self.src)],
            ["nvcc", "-Xcompiler", "-O1,-gdwarf-4", "-c", str(self.src)],
            ["nvcc", "-Xptxas=-lineinfo", "-c", str(self.src)],
            ["nvcc", "-keep", "-c", str(self.src)],
            ["nvcc", "--save-temps", "-c", str(self.src)],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                self.assertTrue(preproc_key.has_debug_or_lineinfo_argv(argv))
                self.assertIsNone(preproc_key.compute_preproc_key(argv, str(self.src)))

        # Hidden debug flag injected via env/-optf shows up only in --dryrun output.
        with mock.patch.object(subprocess, "run", side_effect=self._make_dryrun(extra_dry_flags="-g")):
            self.assertIsNone(preproc_key.compute_preproc_key(["nvcc", "-O1"], str(self.src)))

    def test_keeps_expanded_line_numbers_intact(self):
        # Inserting a blank line before __LINE__ MUST change the preprocessed key (no numeric blanking).
        self.hdr.write_text("int where() { return __LINE__; }\n", encoding="utf-8")
        with mock.patch.object(subprocess, "run", side_effect=self._make_dryrun()):
            k1 = preproc_key.compute_preproc_key(["nvcc", "-O1"], str(self.src))
            self.assertIsNotNone(k1)
            self.hdr.write_text("\nint where() { return __LINE__; }\n", encoding="utf-8")
            k2 = preproc_key.compute_preproc_key(["nvcc", "-O1"], str(self.src))
            self.assertIsNotNone(k2)
            self.assertNotEqual(k1, k2)

    def test_multi_arch_device_pass_and_toolkit_and_define_changes_miss(self):
        with mock.patch.object(subprocess, "run", side_effect=self._make_dryrun(archs=(800, 900))):
            k_base = preproc_key.compute_preproc_key(["nice", "-n", "10", "nvcc", "-O1"], str(self.src))
            self.assertIsNotNone(k_base)

            # Comment-only edit keeps key identical.
            orig = self.hdr.read_text(encoding="utf-8")
            self.hdr.write_text("// harmless comment\n" + orig, encoding="utf-8")
            k_comment = preproc_key.compute_preproc_key(["nice", "-n", "10", "nvcc", "-O1"], str(self.src))
            self.assertEqual(k_base, k_comment)

            # Edit ONLY sm_90 device branch: multi-arch key MUST change!
            self.hdr.write_text(orig.replace("return 90;", "return 91;"), encoding="utf-8")
            k_sm90 = preproc_key.compute_preproc_key(["nice", "-n", "10", "nvcc", "-O1"], str(self.src))
            self.assertNotEqual(k_base, k_sm90)

            # Restore and change --define: MUST change!
            self.hdr.write_text(orig, encoding="utf-8")
            k_def = preproc_key.compute_preproc_key(["nice", "-n", "10", "nvcc", "-O1", "-DFOO=1"], str(self.src))
            self.assertNotEqual(k_base, k_def)

        # Toolkit version change: MUST change!
        with mock.patch.object(subprocess, "run", side_effect=self._make_dryrun(archs=(800, 900), nvcc_ver="13.2")):
            k_kit = preproc_key.compute_preproc_key(["nice", "-n", "10", "nvcc", "-O1"], str(self.src))
            self.assertNotEqual(k_base, k_kit)

    def test_missing_device_pass_or_stderr_warning_rejects_fallback(self):
        with mock.patch.object(subprocess, "run", side_effect=self._make_dryrun(drop_dev_pass=True)):
            self.assertIsNone(preproc_key.compute_preproc_key(["nvcc", "-O1"], str(self.src)))
        with mock.patch.object(subprocess, "run", side_effect=self._make_dryrun(drop_cicc=True)):
            self.assertIsNone(preproc_key.compute_preproc_key(["nvcc", "-O1"], str(self.src)))

        # Preprocessor #warning on stderr must disable fallback so warnings are never swallowed.
        self.hdr.write_text('#warning "check me"\nint x = 1;\n', encoding="utf-8")
        with mock.patch.object(subprocess, "run", side_effect=self._make_dryrun()):
            self.assertIsNone(preproc_key.compute_preproc_key(["nvcc", "-O1"], str(self.src)))

    def test_threads_flag_stripped_from_dryrun_only(self):
        dry = preproc_key.build_dryrun_cmd(
            ["nvcc", "-O1", "--threads", "0", "--threads=4", "-t", "2", "-t=0", "-c", str(self.src), "-o", "x.o"],
            str(self.src),
        )
        self.assertIsNotNone(dry)
        for bad in ("--threads", "--threads=4", "-t", "-t=0", "0", "2"):
            self.assertNotIn(bad, dry)
        self.assertIn("--dryrun", dry)
        self.assertIn("--compile", dry)

    def test_include_order_and_shadowing_cannot_cause_stale_hit(self):
        d1 = self.tmp / "inc1"
        d2 = self.tmp / "inc2"
        d1.mkdir()
        d2.mkdir()
        (d1 / "pick.h").write_text("int picked() { return 1; }\n", encoding="utf-8")
        (d2 / "pick.h").write_text("int picked() { return 2; }\n", encoding="utf-8")
        u = self.tmp / "order.cu"
        u.write_text('#include "pick.h"\n', encoding="utf-8")

        def dry_with_includes(cmd, *args, **kwargs):
            if cmd[-1] == "--version":
                if os.path.basename(cmd[0]) == "nvcc":
                    return subprocess.CompletedProcess(cmd, 0, b"Cuda compilation tools, release 12.8\n", b"")
                return subprocess.CompletedProcess(cmd, 0, b"g++ (Ubuntu 13.3.0) 13.3.0\n", b"")
            if "--dryrun" in cmd:
                s = cmd[cmd.index("--compile") + 1]
                incs = " ".join(f'"{a}"' for a in cmd if a.startswith("-I"))
                lines = [
                    "#$ TOP=/fake/cuda",
                    "#$ CICC_PATH=/fake/cuda/nvvm/bin",
                    f'#$ {self.gxx} -std=c++17 -E -x c++ {incs} "{s}" -o "/tmp/tmpxft_00000001_00000000-5_o.cpp4.ii"',
                    f'#$ cudafe++ --orig_src_file_name "{s}" "/tmp/tmpxft_00000001_00000000-5_o.cpp4.ii"',
                    f'#$ {self.gxx} -std=c++17 -D__CUDA_ARCH__=800 -E -x c++ {incs} "{s}" -o "/tmp/tmpxft_00000001_00000000-7_o.cpp1.ii"',
                    f'#$ "$CICC_PATH/cicc" -arch compute_80 "/tmp/tmpxft_00000001_00000000-7_o.cpp1.ii" -o "/tmp/tmpxft_00000001_00000000-6_o.ptx"',
                    f'#$ {self.gxx} -std=c++17 -c -x c++ "/tmp/tmpxft_00000001_00000000-6_o.cudafe1.cpp" -o "/dev/null"',
                ]
                return subprocess.CompletedProcess(cmd, 0, ("\n".join(lines) + "\n").encode(), b"")
            raise AssertionError(f"unexpected subprocess.run: {cmd}")

        with mock.patch.object(subprocess, "run", side_effect=dry_with_includes):
            k12 = preproc_key.compute_preproc_key(["nvcc", "-O1", f"-I{d1}", f"-I{d2}"], str(u))
            k21 = preproc_key.compute_preproc_key(["nvcc", "-O1", f"-I{d2}", f"-I{d1}"], str(u))
            self.assertIsNotNone(k12)
            self.assertIsNotNone(k21)
            self.assertNotEqual(k12, k21)

            # Even when both directories hold identical content, swapping -I order changes the dryrun plan.
            (d2 / "pick.h").write_text("int picked() { return 1; }\n", encoding="utf-8")
            k12_same = preproc_key.compute_preproc_key(["nvcc", "-O1", f"-I{d1}", f"-I{d2}"], str(u))
            k21_same = preproc_key.compute_preproc_key(["nvcc", "-O1", f"-I{d2}", f"-I{d1}"], str(u))
            self.assertNotEqual(k12_same, k21_same)

            # Adding an earlier shadowing header on CPATH must change the key.
            c1 = self.tmp / "cpath1"
            c2 = self.tmp / "cpath2"
            c1.mkdir()
            c2.mkdir()
            (c2 / "ov.h").write_text("int ov = 2;\n", encoding="utf-8")
            u2 = self.tmp / "ov.cu"
            u2.write_text("#include <ov.h>\n", encoding="utf-8")
            env = dict(os.environ, CPATH=f"{c1}:{c2}")
            ko1 = preproc_key.compute_preproc_key(["nvcc", "-O1"], str(u2), env=env)
            (c1 / "ov.h").write_text("int ov = 1;\n", encoding="utf-8")
            ko2 = preproc_key.compute_preproc_key(["nvcc", "-O1"], str(u2), env=env)
            self.assertIsNotNone(ko1)
            self.assertIsNotNone(ko2)
            self.assertNotEqual(ko1, ko2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
