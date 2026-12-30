from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import score


def ca_line(chain, num, x, name="ALA", ins=" ", alt=" ", record="ATOM"):
    return (f"{record:<6}{1:5}  CA {alt}{name:>3} {chain}{num:4}{ins}   "
            f"{x:8.3f}{0:8.3f}{0:8.3f}  1.00 20.00           C\n")


class ScorePdbTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_first_model_and_insertions(self):
        path = self.tmp / "models.pdb"
        path.write_text("MODEL        1\n" + ca_line("Z", 11, 8) + ca_line("Z", 10, 0) +
                        ca_line("Z", 10, 4, ins="A", alt="A") + ca_line("Z", 10, 5, ins="A", alt="B") +
                        "ENDMDL\nMODEL        2\n" + ca_line("Z", 12, 12) + ca_line("X", 1, 0) + "ENDMDL\n")
        a = score.ca(path)
        self.assertEqual(set(a), {10, (10, "A"), 11})
        self.assertEqual(score.ca(path, "X"), {})
        self.assertEqual([xyz[0] for xyz in score.paired(a, a)[2]], [0, 4, 8])

    def test_complex_uses_observed_chains(self):
        pred = self.tmp / "pred.pdb"
        ref = self.tmp / "ref.pdb"
        pred.write_text(ca_line("L", 1, 9, "LIG", record="HETATM") +
                        ca_line("Z", 1, 0) + ca_line("3", 1, 4, "GLY"))
        ref.write_text(ca_line("A", 1, 4, "GLY") + ca_line("B", 1, 0))
        with patch.object(sys, "argv", ["score.py", str(pred), str(ref), "B,A"]), redirect_stdout(StringIO()) as out:
            with self.assertRaises(SystemExit) as done:
                score.main()
        self.assertEqual(done.exception.code, 0)
        self.assertIn("complex CA RMSD 0.000 A over 2", out.getvalue())
        self.assertIn("CA-CA median -", out.getvalue())

    def test_one_residue_has_no_spacing(self):
        path = self.tmp / "single.pdb"
        path.write_text(ca_line("A", 1, 1))
        with patch.object(sys, "argv", ["score.py", str(path), str(path)]), redirect_stdout(StringIO()) as out:
            score.main()
        self.assertIn("CA-CA median - min - max -", out.getvalue())

    def test_altloc_nonfinite_and_duplicate_resseq_rejected(self):
        def raw_ca(num, x, alt=" ", name="ALA"):
            xf = f"{x:>8}" if isinstance(x, str) else f"{x:8.3f}"
            return f"ATOM      1  CA {alt}{name:>3} A{num:4}    {xf}   0.000   0.000  1.00 20.00           C\n"

        # Non-finite or malformed altLoc B must never be silently skipped.
        for bad_x in ("nan", "inf", "********"):
            with self.subTest(alt_b=bad_x):
                p = self.tmp / f"alt_bad_{bad_x.replace('*', 's')}.pdb"
                p.write_text(raw_ca(1, 0.0, alt="A") + raw_ca(1, bad_x, alt="B"))
                with self.assertRaises(ValueError):
                    score.ca(p)

        # Duplicate non-altLoc residue numbers (e.g. broken all-resseq=1 PDB) must fail.
        for label, text in (
            ("blank_dup", raw_ca(1, 0.0, alt=" ") + raw_ca(1, 3.8, alt=" ")),
            ("same_alt", raw_ca(1, 0.0, alt="A") + raw_ca(1, 3.8, alt="A")),
            ("blank_then_alt", raw_ca(1, 0.0, alt=" ") + raw_ca(1, 3.8, alt="A")),
        ):
            with self.subTest(dup=label):
                p = self.tmp / f"{label}.pdb"
                p.write_text(text)
                with self.assertRaisesRegex(ValueError, "duplicate CA residue"):
                    score.ca(p)

    def test_truncated_and_undermatched_pred_rejected(self):
        ref = self.tmp / "ref6.pdb"
        resnames = ("ALA", "VAL", "LEU", "GLY", "SER", "THR")
        ref.write_text("".join(ca_line("A", i + 1, i * 3.8, name=r) for i, r in enumerate(resnames)))

        for n_pred in (1, 2):
            with self.subTest(n_pred=n_pred):
                pred = self.tmp / f"pred_{n_pred}.pdb"
                pred.write_text("".join(ca_line("A", i + 1, i * 3.8, name=resnames[i]) for i in range(n_pred)))
                with patch.object(sys, "argv", ["score.py", str(pred), str(ref)]):
                    with self.assertRaisesRegex(ValueError, "under-matched CA alignment"):
                        score.main()

        # Real crystal fixture: 1-residue or 5-residue truncated prediction must not pass as 0.000 A.
        crystal = Path(__file__).resolve().parent.parent / "fixtures" / "6mrr-crystal.pdb"
        if crystal.is_file():
            ref_ca = score.ca(crystal)
            first_key = sorted(ref_ca, key=lambda k: k[0] if isinstance(k, tuple) else k)[0]
            first_name, first_xyz = ref_ca[first_key]
            trunc1 = self.tmp / "trunc_6mrr.pdb"
            trunc1.write_text(
                f"ATOM      1  CA  {first_name:>3} A   1    "
                f"{first_xyz[0]:8.3f}{first_xyz[1]:8.3f}{first_xyz[2]:8.3f}  1.00 90.00           C\n"
            )
            with patch.object(sys, "argv", ["score.py", str(trunc1), str(crystal)]):
                with self.assertRaisesRegex(ValueError, "under-matched CA alignment"):
                    score.main()

            # A realistic 67/68 alignment (e.g. 6mrr-gol-sep3 with one HETATM SEP) still passes.
            keys = sorted(ref_ca, key=lambda k: k[0] if isinstance(k, tuple) else k)
            pred67 = {k: ref_ca[k] for k in keys if k != keys[2]}
            p, r, _ = score.paired(pred67, ref_ca)
            self.assertEqual(len(p), len(ref_ca) - 1)
            self.assertAlmostEqual(score.kabsch_rmsd(p, r), 0.0, places=6)


class ScoreKabschTests(unittest.TestCase):
    def test_pure_python_rejects_nan_and_inf_coordinates(self):
        saved_np = score.np
        try:
            score.np = None
            ref = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            nan_pred = [[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            inf_pred = [[float("inf"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            with self.assertRaisesRegex(ValueError, "non-finite coordinates"):
                score.kabsch_rmsd(nan_pred, ref)
            with self.assertRaisesRegex(ValueError, "non-finite coordinates"):
                score.kabsch_rmsd(inf_pred, ref)
            self.assertAlmostEqual(score.kabsch_rmsd(ref, ref), 0.0, places=9)
        finally:
            score.np = saved_np

    def test_numpy_path_rejects_nan_when_available(self):
        if score.np is None:
            self.skipTest("numpy not installed")
        ref = score.np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        nan_pred = score.np.array([[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        # (numpy's LinAlgError is a ValueError: without the message, the SVD failing on a NaN passes this too)
        with self.assertRaisesRegex(ValueError, "non-finite coordinates"):
            score.kabsch_rmsd(nan_pred, ref)


if __name__ == "__main__":
    unittest.main()
