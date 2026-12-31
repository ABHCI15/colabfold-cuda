"""Pure-CPU unit tests for dev/tools/af3/gate_room_parity.py (no GPU, no gate, no CUDA runtime)."""
import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "gate_room_parity.py"


def load_mod():
    spec = importlib.util.spec_from_file_location("af3_gate_room_parity_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = load_mod()

# Real lines, as af3/gate.py prints them: a case with a crystal, one without ("-"), one carrying an extra named
# score before the time, one the gate flagged MOVED, and one that never ran.
GATE_TEXT = """(no gate baseline for this GPU (rtx-6000-ada-generation): held to the A100's - --write records its own)
af3-6mrr               FAILED: Error: AlphaFold 3's parameters need its terms accepted first
protenix2-6mrr         RMSD 0.666 A  pLDDT  87.66  pTM 0.8817    340.7 ms  ok (baseline {"rmsd": 0.649})
ofold-dna-duplex       RMSD   -      pLDDT  95.06  pTM 0.5230  nucleic 0.036   1128.6 ms  ok (baseline {})
ofold-6mrr-gol         RMSD 0.915 A  pLDDT  85.16  pTM 0.8760  ligand 0.021   1471.5 ms  ok (baseline {})
helixfold3-6mrr        RMSD 2.032 A  pLDDT  71.94  pTM 0.7379    496.7 ms  MOVED (baseline {"rmsd": 2.074})
"""


class ParseTest(unittest.TestCase):
    def test_parses_every_shape_of_case_line(self):
        got = MOD.parse_gate(GATE_TEXT)
        self.assertEqual(
            sorted(got), ["af3-6mrr", "helixfold3-6mrr", "ofold-6mrr-gol", "ofold-dna-duplex", "protenix2-6mrr"]
        )
        self.assertEqual(got["protenix2-6mrr"], {"plddt": 87.66, "ptm": 0.8817, "rmsd": 0.666, "verdict": "ok"})
        self.assertIsNone(got["ofold-dna-duplex"]["rmsd"], "a case with no crystal has no RMSD")
        self.assertEqual(got["ofold-dna-duplex"]["plddt"], 95.06)
        self.assertEqual(got["ofold-6mrr-gol"]["verdict"], "ok", "an extra named score must not hide the verdict")
        self.assertEqual(got["helixfold3-6mrr"]["verdict"], "MOVED")
        self.assertEqual(got["af3-6mrr"]["verdict"], "FAILED")
        self.assertIsNone(got["af3-6mrr"]["plddt"])

    def test_header_and_blank_lines_are_not_cases(self):
        self.assertEqual(MOD.parse_gate("\n  \nsome prose about a baseline\n"), {})


TOL = {"plddt": 0.05, "ptm": 0.001, "rmsd": 0.01}


class CompareTest(unittest.TestCase):
    def test_identical_runs_report_nothing(self):
        a = MOD.parse_gate(GATE_TEXT)
        self.assertEqual(MOD.compare(a, MOD.parse_gate(GATE_TEXT), TOL), ([], [], []))

    def test_movement_inside_the_tolerance_does_not_fail_but_is_noticed(self):
        a = MOD.parse_gate(GATE_TEXT)
        b = MOD.parse_gate(GATE_TEXT.replace("87.66  pTM 0.8817", "87.67  pTM 0.8819"))
        moved, unfit, noticed = MOD.compare(a, b, TOL)
        self.assertEqual((moved, unfit), ([], []))
        self.assertEqual([n[0] for n in noticed], ["protenix2-6mrr"])
        self.assertEqual(set(noticed[0][1]), {"plddt", "ptm"}, "both fields moved a digit")

    def test_movement_past_the_tolerance_is_reported_worst_first(self):
        a = MOD.parse_gate(GATE_TEXT)
        b = MOD.parse_gate(
            GATE_TEXT.replace("pLDDT  87.66", "pLDDT  87.80").replace("pLDDT  71.94", "pLDDT  79.00")
        )
        moved, unfit, _ = MOD.compare(a, b, TOL)
        self.assertEqual(unfit, [])
        self.assertEqual([m[0] for m in moved], ["helixfold3-6mrr", "protenix2-6mrr"])
        self.assertAlmostEqual(moved[1][1]["plddt"][2], 0.14, places=6)

    def test_rmsd_alone_can_trip_it(self):
        a = MOD.parse_gate(GATE_TEXT)
        b = MOD.parse_gate(GATE_TEXT.replace("RMSD 0.666", "RMSD 0.800"))
        moved, _, _ = MOD.compare(a, b, TOL)
        self.assertEqual([m[0] for m in moved], ["protenix2-6mrr"])
        self.assertEqual(set(moved[0][1]), {"rmsd"})

    def test_a_case_lost_to_the_squeeze_is_unfit_not_moved(self):
        a = MOD.parse_gate(GATE_TEXT)
        b = MOD.parse_gate(GATE_TEXT.replace("protenix2-6mrr         RMSD 0.666 A  pLDDT  87.66  pTM 0.8817", "x"))
        moved, unfit, _ = MOD.compare(a, b, TOL)
        self.assertEqual(moved, [], "a case that did not run did not answer differently")
        self.assertEqual([m[0] for m in unfit], ["protenix2-6mrr"])

    def test_a_case_that_stopped_scoring_is_reported(self):
        a = MOD.parse_gate(GATE_TEXT)
        b = dict(a)
        b["protenix2-6mrr"] = {"plddt": None, "ptm": None, "rmsd": None, "verdict": "FAILED"}
        _, unfit, _ = MOD.compare(a, b, TOL)
        self.assertEqual([m[0] for m in unfit], ["protenix2-6mrr"])

    def test_a_case_only_the_squeezed_run_scored_is_reported(self):
        a = MOD.parse_gate(GATE_TEXT)
        b = dict(a)
        b["extra-case"] = {"plddt": 1.0, "ptm": 1.0, "rmsd": None, "verdict": "ok"}
        _, unfit, _ = MOD.compare(a, b, TOL)
        self.assertEqual([m[0] for m in unfit], ["extra-case"])


class BallastTest(unittest.TestCase):
    def fake_lib(self, free, malloc_results):
        lib = mock.MagicMock()
        state = {"free": free, "calls": iter(malloc_results)}

        def mem_info(fp, tp):
            fp._obj.value = state["free"]
            tp._obj.value = 64 << 30
            return 0

        def malloc(pp, n):
            rc = next(state["calls"])
            if rc == 0:
                state["free"] -= n.value
            return rc

        lib.cudaMemGetInfo.side_effect = mem_info
        lib.cudaMalloc.side_effect = malloc
        return lib

    def ballast(self, lib):
        with mock.patch.object(MOD.ctypes, "CDLL", return_value=lib):
            return MOD.Ballast()

    def test_holds_everything_above_what_it_was_asked_to_leave(self):
        b = self.ballast(self.fake_lib(40 << 30, [0]))
        held, left = b.hold_all_but(6 << 30)
        self.assertEqual(held, 34 << 30)
        self.assertEqual(left, 6 << 30)

    def test_halves_the_request_until_one_succeeds(self):
        b = self.ballast(self.fake_lib(40 << 30, [2, 2, 0]))
        held, _ = b.hold_all_but(6 << 30)
        self.assertEqual(held, (34 << 30) // 4, "two refusals must halve twice, not give up")

    def test_asking_to_leave_more_than_is_free_holds_nothing(self):
        b = self.ballast(self.fake_lib(4 << 30, []))
        self.assertEqual(b.hold_all_but(6 << 30), (0, 4 << 30))

    def test_a_card_that_refuses_everything_raises(self):
        b = self.ballast(self.fake_lib(40 << 30, [2] * 64))
        with self.assertRaises(RuntimeError):
            b.hold_all_but(0)

    def test_non_allocation_error_is_not_retried(self):
        b = self.ballast(self.fake_lib(40 << 30, [1]))
        with self.assertRaisesRegex(RuntimeError, "error 1"):
            b.hold_all_but(6 << 30)

    def test_release_is_idempotent(self):
        lib = self.fake_lib(40 << 30, [0])
        b = self.ballast(lib)
        b.hold_all_but(6 << 30)
        lib.cudaFree.return_value = 0
        b.close()
        b.close()
        lib.cudaFree.assert_called_once()

    def test_no_cuda_runtime_names_the_flag(self):
        with mock.patch.object(MOD.ctypes, "CDLL", side_effect=OSError("nope")):
            with self.assertRaises(RuntimeError) as e:
                MOD.Ballast()
        self.assertIn("--cudart", str(e.exception))


def completed(text):
    if isinstance(text, subprocess.CompletedProcess):
        return text
    failed = text.count(" FAILED:") + text.count(" MOVED ")
    if failed:
        text += f"\n{failed} case(s) failed\n"
    return subprocess.CompletedProcess([], int(bool(failed)), text, "")


def refusal(reason="500 tokens do not fit this card"):
    return "\n".join("protenix2-6mrr FAILED: " + reason if line.startswith("protenix2-6mrr ")
                     else line for line in GATE_TEXT.splitlines())


class MainTest(unittest.TestCase):
    def run_main(self, free_text, squeezed_text, argv=(), held=34 << 30):
        runs = iter([completed(free_text), completed(squeezed_text)])
        ballast = mock.MagicMock()
        ballast.hold_all_but.return_value = (held, 6 << 30)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(MOD, "run_gate", lambda *a, **k: next(runs)), \
             mock.patch.object(MOD, "Ballast", return_value=ballast), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = MOD.main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_identical_runs_exit_zero(self):
        rc, out, _ = self.run_main(GATE_TEXT, GATE_TEXT)
        self.assertEqual(rc, 0)
        self.assertIn("4 cases held their scores", out)
        self.assertIn("0 no longer fit", out)

    def test_a_moved_case_exits_one_and_names_it(self):
        rc, _, err = self.run_main(GATE_TEXT, GATE_TEXT.replace("pLDDT  87.66", "pLDDT  88.90"))
        self.assertEqual(rc, 1)
        self.assertIn("protenix2-6mrr", err)
        self.assertIn("plddt", err)

    def test_a_gate_that_scored_nothing_exits_two_and_quotes_the_gate(self):
        rc, _, err = self.run_main("unknown --only selection 'folds'\n", GATE_TEXT)
        self.assertEqual(rc, 2)
        self.assertIn("nothing to compare", err)
        self.assertIn("unknown --only selection", err, "the gate's own words must reach the user")

    def test_movement_within_tolerance_exits_zero_and_still_prints_it(self):
        rc, out, _ = self.run_main(GATE_TEXT, GATE_TEXT.replace("pLDDT  87.66", "pLDDT  87.67"))
        self.assertEqual(rc, 0)
        self.assertIn("moved within tolerance", out)
        self.assertIn("protenix2-6mrr", out)

    def test_a_case_that_stopped_fitting_is_reported_but_passes(self):
        squeezed = refusal()
        rc, out, _ = self.run_main(GATE_TEXT, squeezed)
        self.assertEqual(rc, 0, "a case too big for the squeezed card is a capacity limit, not a wrong answer")
        self.assertIn("did not fit: protenix2-6mrr", out)

    def test_require_all_turns_a_case_that_stopped_fitting_into_a_failure(self):
        squeezed = refusal()
        rc, _, err = self.run_main(GATE_TEXT, squeezed, ["--require-all"])
        self.assertEqual(rc, 1)
        self.assertIn("protenix2-6mrr", err)

    def test_no_memory_pressure_is_inconclusive(self):
        self.assertEqual(self.run_main(GATE_TEXT, GATE_TEXT, held=0)[0], 2)

    def test_invalid_tolerance_is_refused(self):
        for arg in ("--leave=-1", "--leave=nan", "--tol-rmsd=inf", "--tol-ptm=-0.005"):
            with self.subTest(arg=arg), self.assertRaises(SystemExit):
                self.run_main(GATE_TEXT, GATE_TEXT, [arg])

    def test_unexpected_failures_and_missing_rows_are_not_capacity(self):
        for bad in (refusal("invalid pTM"), GATE_TEXT.replace("protenix2-6mrr", "new-name"),
                    GATE_TEXT.replace("pLDDT  87.66", "pLDDT nan"), GATE_TEXT + GATE_TEXT,
                    "\n".join(line for line in GATE_TEXT.splitlines() if not line.startswith("protenix2-6mrr"))):
            with self.subTest(output=bad):
                self.assertEqual(self.run_main(GATE_TEXT, bad)[0], 2)

    def test_no_common_scores_is_inconclusive(self):
        free = next(line for line in GATE_TEXT.splitlines() if line.startswith("protenix2-6mrr"))
        self.assertEqual(self.run_main(free, "protenix2-6mrr FAILED: out of memory")[0], 2)

    def test_partial_subprocess_and_unexplained_failures_are_inconclusive(self):
        for rc, text in [(-9, GATE_TEXT), (1, GATE_TEXT), (1, GATE_TEXT + "3 case(s) failed\n")]:
            with self.subTest(returncode=rc, output=text):
                crashed = subprocess.CompletedProcess([], rc, text, "interrupted")
                self.assertEqual(self.run_main(GATE_TEXT, crashed)[0], 2)
                self.assertEqual(self.run_main(crashed, GATE_TEXT)[0], 2)

    def test_exact_tolerance_uses_printed_precision(self):
        changed = GATE_TEXT.replace("87.66  pTM 0.8817", "87.71  pTM 0.8827").replace("0.666 A", "0.716 A")
        self.assertEqual(self.run_main(GATE_TEXT, changed)[0], 0)

    def test_tolerances_are_settable(self):
        squeezed = GATE_TEXT.replace("pLDDT  87.66", "pLDDT  88.90")
        self.assertEqual(self.run_main(GATE_TEXT, squeezed, ["--tol-plddt=2"])[0], 0)


if __name__ == "__main__":
    unittest.main()
