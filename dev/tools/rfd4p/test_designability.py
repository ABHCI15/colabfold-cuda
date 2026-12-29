import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import designability


FAKE_SERVER = """import os, sys, time
jobs = sys.argv[1]
print("serving", flush=True)
while True:
    if os.path.exists(os.path.join(jobs, "~quit.job")):
        open(os.path.join(jobs, "quit_seen"), "w").write("yes")
        sys.exit(0)
    for name in sorted(os.listdir(jobs)):
        if name.endswith(".job") and not name.startswith("~"):
            stem = os.path.join(jobs, name[:-4])
            open(stem + ".log", "w").write("simulated fold failure\\n")
            open(stem + ".done", "w").write("1\\n")
            os.remove(os.path.join(jobs, name))
    time.sleep(0.01)
"""


class DesignabilityServerCleanupTests(unittest.TestCase):
    def test_failed_job_checks_exit_code_and_quits_resident_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "ef2")
            jobs = os.path.join(root, "jobs")
            os.makedirs(jobs)
            server_py = os.path.join(tmp, "fake_server.py")
            with open(server_py, "w") as f:
                f.write(FAKE_SERVER)
            design_pdb = os.path.join(tmp, "design.pdb")
            with open(design_pdb, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")

            with self.assertRaises(RuntimeError) as ctx:
                designability.refold_designs(
                    [sys.executable, server_py, jobs],
                    root,
                    jobs,
                    [("off", 1, design_pdb)],
                    cwd=tmp,
                )
            self.assertIn("failed (exit 1", str(ctx.exception))
            self.assertTrue(os.path.exists(os.path.join(jobs, "quit_seen")))

    def test_relative_paths_resolve_to_absolute_for_repo_cwd_subprocesses(self):
        with tempfile.TemporaryDirectory() as td:
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                seen = []

                def fake_run(cmd, cwd=None, **kw):
                    seen.append(cmd)
                    return subprocess.CompletedProcess(cmd, 1, "", "stop")

                argv = [
                    "designability.py", "rel-out", "64:1",
                    "--weights=rel-w", "--ef2-trunk=rel-trunk", "--ef2-tower=rel-tower",
                ]
                with mock.patch.object(designability.subprocess, "run", side_effect=fake_run), \
                        mock.patch.object(sys, "argv", argv):
                    with self.assertRaises(SystemExit):
                        designability.main()
                cmd = seen[0]
                for prefix in ("--job=", "--weights=", "--out="):
                    val = next(a.split("=", 1)[1] for a in cmd if a.startswith(prefix))
                    self.assertTrue(os.path.isabs(val), f"{prefix}{val}")
                job_val = next(a.split("=", 1)[1] for a in cmd if a.startswith("--job="))
                self.assertEqual(Path(job_val).parent, Path(td).resolve() / "rel-out")
            finally:
                os.chdir(old_cwd)

    def test_rmsd_rejects_empty_mismatched_and_nonfinite(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            designability.rmsd(np.zeros((0, 3)), np.zeros((0, 3)))
        with self.assertRaises(ValueError):
            designability.rmsd(pts, pts[:1])
        with self.assertRaises(ValueError):
            designability.rmsd(pts, np.array([[np.nan, 0.0, 0.0], [1.0, 0.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
