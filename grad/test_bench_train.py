"""Pure-CPU unit tests for grad/bench_train.sh CLI validation and CUDA_VISIBLE_DEVICES handling.

Run from the repository root: python3 -m unittest -v grad/test_bench_train.py
"""
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
BENCH_SH = REPO / "grad" / "bench_train.sh"
TEST_BENCH_SH = REPO / "grad" / "test_bench_train.sh"


def _find_bash():
    if os.name == "nt":
        candidates = [
            Path(r"C:\Program Files\Git\bin\bash.exe"),
            Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
        ]
        git = shutil.which("git")
        if git:
            git_root = Path(git).resolve().parents[1]
            candidates.extend([git_root / "bin" / "bash.exe", git_root / "usr" / "bin" / "bash.exe"])
        for cand in candidates:
            if cand.is_file():
                return str(cand)
        found = shutil.which("bash")
        if found and "system32" not in found.lower():
            return found
        return None
    return shutil.which("bash")


def _to_shell_path(bash, path):
    p = str(path)
    if os.name != "nt":
        return p
    r = subprocess.run([bash, "-c", 'cygpath -u "$1"', "_", p], capture_output=True, text=True, check=True)
    return r.stdout.strip()


def _write_exec(path, content):
    path.write_text(content, encoding="utf-8", newline="\n")
    if os.name != "nt":
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class BenchTrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bash = _find_bash()
        if not cls.bash:
            raise unittest.SkipTest("bash not found")

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        for rel in ("grad", "bin", "ccd", "cpp/featurise", "lib"):
            (self.root / rel).mkdir(parents=True)
        shutil.copy2(BENCH_SH, self.root / "grad" / "bench_train.sh")
        (self.root / "build.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8", newline="\n")
        (self.root / "lib" / "libnccl.so").write_text("", encoding="utf-8", newline="\n")
        (self.root / "ccd" / "components.cif").write_text("cached\n", encoding="utf-8", newline="\n")

        self.smi_log = self.root / "smi.log"
        self.nvcc_log = self.root / "nvcc.log"
        self.py_log = self.root / "py.log"

        _write_exec(
            self.root / "bin" / "mock-python",
            r"""#!/bin/bash
printf "%s\n" "$*" >> "$MOCK_PY_LOG"
if [ "$1" = - ]; then
  cat >/dev/null
  # Driver lookup of logical CUDA device zero, with a different ordering
  # than nvidia-smi. Numeric masks must also go through this lookup.
  case "${CUDA_VISIBLE_DEVICES-}" in
    ""|0) echo 0000:81:00.0 ;;
    2|2,3|GPU-1234*) echo 0000:65:00.0 ;;
    99) echo 0000:99:00.0 ;;
    *) exit 1 ;;
  esac
else
  echo "$PWD"
fi
""",
        )
        _write_exec(
            self.root / "bin" / "nvcc",
            '#!/bin/bash\nprintf "%s\\n" "$*" >> "$MOCK_NVCC_LOG"\nexit 0\n',
        )
        _write_exec(
            self.root / "bin" / "curl",
            '#!/bin/bash\necho "unexpected curl call: $*" >&2\nexit 1\n',
        )
        _write_exec(
            self.root / "cpp" / "featurise" / "fetch-weights",
            '#!/bin/bash\necho "openbind0: mock"\n',
        )
        # Only the selected PCI bus ID returns that GPU's capability and
        # memory. An unfiltered query includes a decoy device.
        _write_exec(
            self.root / "bin" / "nvidia-smi",
            """#!/bin/bash
printf "%s\\n" "$*" >> "$MOCK_SMI_LOG"
gpu=""
query=""
while [ $# -gt 0 ]; do
  case "$1" in
    -i) gpu="${2:-}"; shift 2 ;;
    --query-gpu=*) query="${1#--query-gpu=}"; shift ;;
    *) shift ;;
  esac
done
if [ "$gpu" = "0000:99:00.0" ]; then
  echo "No devices were found" >&2
  exit 1
fi
case "$query" in
  compute_cap)
    case "$gpu" in
      "") printf "7.5\\n8.0\\n" ;;
      0000:81:00.0) echo "9.0" ;;
      0000:65:00.0) echo "8.0" ;;
      *) echo "No devices were found" >&2; exit 1 ;;
    esac
    ;;
  name,memory.total,driver_version)
    case "$gpu" in
      "") printf "GPU-0, 16384 MiB, 550.00\\nGPU-2, 81920 MiB, 550.00\\n" ;;
      0000:81:00.0) echo "GPU-0-SELECTED, 81920 MiB, 550.00" ;;
      0000:65:00.0) echo "GPU-TARGET-$gpu, 81920 MiB, 550.00" ;;
      *) echo "No devices were found" >&2; exit 1 ;;
    esac
    ;;
  memory.used)
    if [ -f samples ]; then cat samples; exit 0; fi
    case "$gpu" in
      "") printf "99999\\n4096\\n" ;;
      0000:81:00.0) echo "2048" ;;
      0000:65:00.0) echo "4096" ;;
      *) echo "No devices were found" >&2; exit 1 ;;
    esac
    ;;
  *)
    echo "unexpected query: $query" >&2
    exit 1
    ;;
esac
""",
        )
        _write_exec(
            self.root / "bin" / "timeout",
            """#!/bin/bash
# Wait briefly so the background nvidia-smi memory sampler writes at least one sample.
if [ -n "${MOCK_MEM_FILE:-}" ]; then
  for _ in $(seq 1 40); do
    [ -s "$MOCK_MEM_FILE" ] && break
    sleep 0.05
  done
fi
echo "step    2  loss 0.1  1500 ms"
""",
        )

    def _prepare_work(self, work_rel="work", base=None):
        root = base if base is not None else self.root
        ex = root / work_rel / "1aon"
        ex.mkdir(parents=True, exist_ok=True)
        (ex / "example.txt").write_text("cached\n", encoding="utf-8", newline="\n")
        return root / work_rel

    def _run(self, args, cuda_visible_devices=None, work_rel="work", cwd=None, script="grad/bench_train.sh", mem_file=None):
        mem_path = mem_file if mem_file is not None else (self.root / work_rel / "mem.txt")
        for log in (self.smi_log, self.nvcc_log, self.py_log, mem_path):
            if log.exists():
                log.unlink()
        env = dict(os.environ)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        env["MOCK_SMI_LOG"] = _to_shell_path(self.bash, self.smi_log)
        env["MOCK_NVCC_LOG"] = _to_shell_path(self.bash, self.nvcc_log)
        env["MOCK_PY_LOG"] = _to_shell_path(self.bash, self.py_log)
        env["MOCK_MEM_FILE"] = _to_shell_path(self.bash, mem_path)
        bin_sh = _to_shell_path(self.bash, self.root / "bin")
        cmd = [
            self.bash,
            "-c",
            'export PATH="$1:$PATH"; script="$2"; shift 2; exec bash "$script" "$@"',
            "_",
            bin_sh,
            script,
            *args,
        ]
        return subprocess.run(
            cmd,
            cwd=str(cwd if cwd is not None else self.root),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_help_exits_zero_with_usage(self):
        for flag in ("--help", "-h"):
            with self.subTest(flag=flag):
                work_dir = self.root / "should-not-exist"
                r = self._run([flag, "--dir=should-not-exist"], cuda_visible_devices="")
                self.assertEqual(r.returncode, 0, f"{flag} failed: stdout={r.stdout!r} stderr={r.stderr!r}")
                self.assertIn("usage:", r.stdout.lower())
                self.assertFalse(work_dir.exists(), f"{flag} must not create work dir")
                self.assertFalse(self.smi_log.exists(), f"{flag} must not invoke nvidia-smi")
                self.assertFalse(self.nvcc_log.exists(), f"{flag} must not invoke nvcc")

    def test_invalid_cli_args_fail_before_gpu_or_build(self):
        bad_cases = [
            ("--foo=1", ["--foo=1", "--dir=nope", "--python=mock-python"]),
            ("-x", ["-x", "--dir=nope", "--python=mock-python"]),
            ("bare --", ["--", "256"]),
            ("bare --dir", ["--dir", "work", "--python=mock-python", "256"]),
            ("empty --dir=", ["--dir=", "--python=mock-python", "256"]),
            ("bare --python", ["--dir=nope", "--python", "mock-python", "256"]),
            ("empty --python=", ["--dir=nope", "--python=", "256"]),
            ("crop 0", ["--dir=nope", "--python=mock-python", "0"]),
            ("crop -1", ["--dir=nope", "--python=mock-python", "-1"]),
            ("crop leading zero", ["--dir=nope", "--python=mock-python", "0256"]),
            ("crop overflow 10 digits", ["--dir=nope", "--python=mock-python", "1000000000"]),
            ("crop overflow huge", ["--dir=nope", "--python=mock-python", "999999999999999999999"]),
            ("crop abc", ["--dir=nope", "--python=mock-python", "abc"]),
            ("crop empty", ["--dir=nope", "--python=mock-python", ""]),
            ("valid then bad crop", ["--dir=nope", "--python=mock-python", "256", "abc"]),
            ("valid then unknown flag", ["--dir=nope", "--python=mock-python", "256", "--bad=1"]),
        ]
        for label, argv in bad_cases:
            with self.subTest(case=label):
                work_dir = self.root / "nope"
                r = self._run(argv)
                self.assertNotEqual(r.returncode, 0, f"{label} should fail: stdout={r.stdout!r} stderr={r.stderr!r}")
                self.assertTrue(r.stderr.strip(), f"{label} should explain error on stderr")
                self.assertFalse(work_dir.exists(), f"{label} must fail before creating work dir")
                self.assertFalse(self.smi_log.exists(), f"{label} must fail before invoking nvidia-smi")
                self.assertFalse(self.nvcc_log.exists(), f"{label} must fail before invoking nvcc")
                self.assertFalse(self.py_log.exists(), f"{label} must fail before invoking python")

    def test_empty_and_invalid_cuda_visible_devices_rejected(self):
        bad_cvd = (
            "",
            "   ",
            " 2 ",
            "2 ",
            " 2 , 3 ",
            ",2",
            "-1",
            "NoDevFiles",
            "--inject",
            "GPU-abc",
            "MIG-GPU-1234/0/0",
            "MIG-12345678-9abc-def0-1234-56789abcdef0",
        )
        for val in bad_cvd:
            with self.subTest(CUDA_VISIBLE_DEVICES=val):
                work_dir = self.root / "nope-gpu"
                r = self._run(["--dir=nope-gpu", "--python=mock-python", "256"], cuda_visible_devices=val)
                self.assertNotEqual(r.returncode, 0, f"CVD={val!r} should fail: stdout={r.stdout!r} stderr={r.stderr!r}")
                self.assertIn("CUDA_VISIBLE_DEVICES", r.stderr)
                self.assertFalse(work_dir.exists(), f"CVD={val!r} must fail before creating work dir")
                self.assertFalse(self.smi_log.exists(), f"CVD={val!r} must fail before invoking nvidia-smi")
                self.assertFalse(self.nvcc_log.exists(), f"CVD={val!r} must fail before invoking nvcc")

    def test_cuda_visible_devices_selects_gpu_for_all_nvidia_smi_calls(self):
        uuid1 = "GPU-12345678-9abc-def0-1234-56789abcdef0"
        uuid2 = "GPU-abcdef01-2345-6789-abcd-ef0123456789"
        cases = [
            (None, "0000:81:00.0", "90", "2.0"),
            ("0", "0000:81:00.0", "90", "2.0"),
            ("2", "0000:65:00.0", "80", "4.0"),
            ("2,3", "0000:65:00.0", "80", "4.0"),
            ("GPU-1234", "0000:65:00.0", "80", "4.0"),
            (uuid1, "0000:65:00.0", "80", "4.0"),
            (f"{uuid1},{uuid2}", "0000:65:00.0", "80", "4.0"),
        ]
        for cvd, expected_gpu, expected_cc, expected_gib in cases:
            with self.subTest(CUDA_VISIBLE_DEVICES=cvd):
                self._prepare_work("work")
                r = self._run(["--dir=work", "--python=mock-python", "256"], cuda_visible_devices=cvd)
                self.assertEqual(r.returncode, 0, f"CVD={cvd!r} failed: stdout={r.stdout!r} stderr={r.stderr!r}")
                self.assertTrue(self.smi_log.exists(), "expected nvidia-smi calls")
                smi_calls = self.smi_log.read_text(encoding="utf-8").splitlines()
                self.assertGreaterEqual(len(smi_calls), 3, f"expected >=3 nvidia-smi calls, got {smi_calls!r}")
                cc_calls = [c for c in smi_calls if "--query-gpu=compute_cap" in c]
                info_calls = [c for c in smi_calls if "--query-gpu=name,memory.total,driver_version" in c]
                mem_calls = [c for c in smi_calls if "--query-gpu=memory.used" in c]
                self.assertEqual(len(cc_calls), 1, f"expected 1 compute_cap call, got {cc_calls!r}")
                self.assertEqual(len(info_calls), 1, f"expected 1 info call, got {info_calls!r}")
                self.assertGreaterEqual(len(mem_calls), 1, f"expected >=1 memory.used call, got {smi_calls!r}")
                for call in smi_calls:
                    self.assertIn(f"-i {expected_gpu} ", f"{call} ", f"missing -i {expected_gpu} in {call!r}")
                nvcc_args = self.nvcc_log.read_text(encoding="utf-8")
                self.assertIn(f"-arch=sm_{expected_cc}", nvcc_args)
                self.assertIn(f"| 256 | 1.50 | {expected_gib} | on the card |", r.stdout)

    def test_peak_requires_a_numeric_memory_sample(self):
        self._prepare_work()
        cases = [
            ("", "N/A"),
            ("[N/A]\n", "N/A"),
            ("0\n", "0.0"),
            ("2048\n8192\r\n4096\n99999 error\n", "8.0"),
        ]
        for samples, peak in cases:
            with self.subTest(samples=samples):
                (self.root / "samples").write_text(samples, encoding="utf-8", newline="\n")
                r = self._run(["--dir=work", "--python=mock-python", "256"])
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn(f"| 256 | 1.50 | {peak} | on the card |", r.stdout)

    def test_nvidia_smi_failure_aborts_before_build(self):
        self._prepare_work("work")
        r = self._run(["--dir=work", "--python=mock-python", "256"], cuda_visible_devices="99")
        self.assertNotEqual(r.returncode, 0, f"expected failure for GPU 99: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("99", r.stderr)
        self.assertFalse(self.nvcc_log.exists(), "must not invoke nvcc after nvidia-smi failure")

    def test_work_dir_with_spaces_works(self):
        self._prepare_work("work dir with spaces")
        r = self._run(
            ["--dir=work dir with spaces", "--python=mock-python", "256"],
            cuda_visible_devices="2",
            work_rel="work dir with spaces",
        )
        self.assertEqual(r.returncode, 0, f"spaces work dir failed: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("| 256 | 1.50 | 4.0 | on the card |", r.stdout)

    def test_dash_prefixed_work_dir_works(self):
        dash_work = self._prepare_work("-dash")
        r = self._run(
            ["--dir=-dash", "--python=mock-python", "256"],
            cuda_visible_devices="2",
            work_rel="-dash",
        )
        self.assertEqual(r.returncode, 0, f"-dash work dir failed: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("| 256 | 1.50 | 4.0 | on the card |", r.stdout)
        self.assertTrue((dash_work / "big1.txt").is_file())

    def test_relative_dir_and_python_from_subdirectory(self):
        subdir = self.root / "subdir"
        subdir.mkdir()
        rel_work = self._prepare_work("relwork", base=subdir)
        rel_py = subdir / "rel-python"
        shutil.copy2(self.root / "bin" / "mock-python", rel_py)
        r = self._run(
            ["--dir=relwork", "--python=./rel-python", "256"],
            cuda_visible_devices="2",
            cwd=subdir,
            script="../grad/bench_train.sh",
            mem_file=rel_work / "mem.txt",
        )
        self.assertEqual(r.returncode, 0, f"subdir invocation failed: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("| 256 | 1.50 | 4.0 | on the card |", r.stdout)
        self.assertTrue((rel_work / "big1.txt").is_file())
        self.assertFalse((self.root / "relwork").exists(), "relative --dir must resolve against caller cwd, not repo root")
        self.assertTrue(self.py_log.exists(), "relative --python=./rel-python must be invoked")

    def test_shell_harness_ignores_caller_cuda_visible_devices(self):
        harness_sh = _to_shell_path(self.bash, TEST_BENCH_SH)
        for val in ("", "MIG-GPU-1234/0/0"):
            with self.subTest(CUDA_VISIBLE_DEVICES=val):
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = val
                r = subprocess.run(
                    [self.bash, harness_sh],
                    cwd=str(REPO),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(
                    r.returncode,
                    0,
                    f"test_bench_train.sh failed under CUDA_VISIBLE_DEVICES={val!r}: stdout={r.stdout!r} stderr={r.stderr!r}",
                )
                self.assertIn("PASS test_bench_train", r.stdout)

    def test_missing_nccl_so_fails_cleanly_and_valid_so_creates_symlink(self):
        if Path("/usr/include/nccl.h").exists():
            self.skipTest("/usr/include/nccl.h exists on host; pip NCCL fallback skipped")
        self._prepare_work("work")
        (self.root / "lib" / "libnccl.so").unlink()

        r = self._run(["--dir=work", "--python=mock-python", "256"], cuda_visible_devices="2")
        self.assertNotEqual(r.returncode, 0, f"missing libnccl.so.* should fail: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("libnccl.so", r.stderr)
        self.assertFalse((self.root / "lib" / "libnccl.so").is_symlink(), "must not create broken libnccl.so symlink")

        so2 = self.root / "lib" / "libnccl.so.2"
        so2.write_text("mock-so\n", encoding="utf-8", newline="\n")
        r_ok = self._run(["--dir=work", "--python=mock-python", "256"], cuda_visible_devices="2")
        self.assertEqual(r_ok.returncode, 0, f"valid libnccl.so.2 failed: stdout={r_ok.stdout!r} stderr={r_ok.stderr!r}")
        self.assertTrue((self.root / "lib" / "libnccl.so").is_symlink())

    def test_fetch_weights_failures_abort_even_with_cached_outputs(self):
        self._prepare_work("work")
        _write_exec(
            self.root / "cpp" / "featurise" / "fetch-weights",
            '#!/bin/bash\nfor a in "$@"; do\n  if [ "$a" = openbind0 ]; then echo "openbind0: mock"; exit 1; fi\ndone\nexit 0\n',
        )
        r1 = self._run(["--dir=work", "--python=mock-python", "256"], cuda_visible_devices="2")
        self.assertNotEqual(r1.returncode, 0, f"failing fetch-weights openbind0 should abort: stdout={r1.stdout!r} stderr={r1.stderr!r}")

        # ccd/components.cif already exists (pre-existing valid output), yet fetch-weights ccd fails.
        _write_exec(
            self.root / "cpp" / "featurise" / "fetch-weights",
            '#!/bin/bash\nfor a in "$@"; do\n  if [ "$a" = openbind0 ]; then echo "openbind0: mock"; exit 0; fi\n  if [ "$a" = ccd ]; then exit 1; fi\ndone\nexit 0\n',
        )
        r2 = self._run(["--dir=work", "--python=mock-python", "256"], cuda_visible_devices="2")
        self.assertNotEqual(r2.returncode, 0, f"failing fetch-weights ccd should abort even with cached components.cif: stdout={r2.stdout!r} stderr={r2.stderr!r}")

    def test_missing_ccd_source_fails_without_leaving_partial_file(self):
        self._prepare_work("work")
        (self.root / "ccd" / "components.cif").unlink()
        r = self._run(["--dir=work", "--python=mock-python", "256"], cuda_visible_devices="2")
        self.assertNotEqual(r.returncode, 0, f"missing CCD source should fail: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertFalse((self.root / "ccd" / "components.cif").exists(), "failed copy must not leave ccd/components.cif")

    def test_failed_1aon_download_leaves_no_partial_cif(self):
        _write_exec(
            self.root / "bin" / "curl",
            '#!/bin/bash\nprintf "partial-garbage"\nexit 22\n',
        )
        _write_exec(
            self.root / "bin" / "gunzip",
            '#!/bin/bash\ncat\n',
        )
        r = self._run(["--dir=work", "--python=mock-python", "256"], cuda_visible_devices="2")
        self.assertNotEqual(r.returncode, 0, f"failed curl should abort: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertFalse((self.root / "work" / "1aon.cif").exists(), "failed download must not leave partial 1aon.cif")
        leftovers = list((self.root / "work").glob("1aon.cif.*"))
        self.assertEqual(leftovers, [], f"failed download must clean temp files: {leftovers}")

    def _install_1aon_producer_mocks(self, fail_step=None):
        _write_exec(
            self.root / "bin" / "curl",
            '#!/bin/bash\nprintf "data_1AON\\n"\n',
        )
        _write_exec(
            self.root / "bin" / "gunzip",
            '#!/bin/bash\ncat\n',
        )
        _write_exec(
            self.root / "bin" / "mock-python",
            f"""#!/bin/bash
printf "%s\\n" "$*" >> "$MOCK_PY_LOG"
if [ "$1" = - ]; then
  cat >/dev/null
  echo 0000:65:00.0
elif [ "$1" = -c ]; then
  echo "$PWD"
elif [ "$1" = grad/make_of3_example.py ]; then
  ex="$3"
  case " $* " in
    *" --a3m-dir="*)
      if [ "{fail_step or ''}" = make2 ]; then exit 1; fi
      mkdir -p "$ex"
      echo "in truth with_a3m" > "$ex/example.txt"
      echo "made2"
      ;;
    *)
      if [ "{fail_step or ''}" = make1 ]; then mkdir -p "$ex"; echo "partial" > "$ex/example.txt"; exit 1; fi
      mkdir -p "$ex"
      echo '{{}}' > "$ex/job.json"
      echo "in truth no_a3m" > "$ex/example.txt"
      echo "made1"
      ;;
  esac
elif [ "$1" = grad/synth_a3m.py ]; then
  if [ "{fail_step or ''}" = synth ]; then exit 1; fi
  mkdir -p "$3"
  echo ">seq" > "$3/A.a3m"
else
  echo "$PWD"
fi
""",
        )

    def test_failed_synth_a3m_with_preexisting_a3m_aborts_and_cleans_partial_ex(self):
        a3m_dir = self.root / "work" / "a3m"
        a3m_dir.mkdir(parents=True)
        (a3m_dir / "A.a3m").write_text(">preexisting\nAAAA\n", encoding="utf-8", newline="\n")
        self._install_1aon_producer_mocks(fail_step="synth")

        r = self._run(["--dir=work", "--python=mock-python", "256"], cuda_visible_devices="2")
        self.assertNotEqual(r.returncode, 0, f"failed synth_a3m.py with pre-existing a3m must abort: stdout={r.stdout!r} stderr={r.stderr!r}")
        py_calls = self.py_log.read_text(encoding="utf-8")
        self.assertNotIn("--a3m-dir=", py_calls, "must not run second make_of3_example.py after synth_a3m.py fails")
        self.assertFalse((self.root / "work" / "1aon" / "example.txt").exists(), "must remove no-MSA example.txt so next run cannot falsely reuse it")

    def test_failed_make_of3_example_steps_abort_and_clean_partial_ex(self):
        for step in ("make1", "make2"):
            with self.subTest(step=step):
                work_dir = self.root / f"work-{step}"
                self._install_1aon_producer_mocks(fail_step=step)
                r = self._run([f"--dir=work-{step}", "--python=mock-python", "256"], cuda_visible_devices="2", work_rel=f"work-{step}")
                self.assertNotEqual(r.returncode, 0, f"{step} failure must abort: stdout={r.stdout!r} stderr={r.stderr!r}")
                self.assertFalse((work_dir / "1aon" / "example.txt").exists(), f"{step} failure must clean partial example.txt")

    def test_normal_uncached_1aon_setup_succeeds(self):
        self._install_1aon_producer_mocks(fail_step=None)
        r = self._run(["--dir=work", "--python=mock-python", "256"], cuda_visible_devices="2")
        self.assertEqual(r.returncode, 0, f"normal uncached setup failed: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertTrue((self.root / "work" / "1aon.cif").is_file())
        self.assertEqual((self.root / "work" / "big1.txt").read_text(encoding="utf-8").strip(), "in truth with_a3m")
        self.assertIn("| 256 | 1.50 | 4.0 | on the card |", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
