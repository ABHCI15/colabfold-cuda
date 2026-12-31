import os
from pathlib import Path
import sys
import tempfile
import unittest

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import helico_contacts_from_pdb as hc


def _atom(serial, atom_name, resname, chain, resseq, x, y, z, rec="ATOM  "):
    return (
        f"{rec:<6}{serial:5d} {atom_name:<4} {resname:>3} {chain}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n"
    )


class HelicoContactsTests(unittest.TestCase):
    def _write_pdb(self, tmp, lines):
        pdb = os.path.join(tmp, "test.pdb")
        with open(pdb, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lines)
        return pdb

    def test_ignores_calcium_ion_and_handles_cb_before_ca(self):
        # 7 residues in chain A plus a calcium ion ("CA  " in cols 13-16) on chain A.
        # Residue 1 has CB before CA and is within 8 A of residue 7's CB (0,0,0 vs 5,0,0),
        # while residue 1's CA is far away (20,0,0) so dropping CB loses the (1, 7) contact.
        lines = [
            "ATOM      1  CB  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      2  CA  ALA A   1      20.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      3  CA  GLY A   2      30.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      4  CA  GLY A   3      40.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      5  CA  GLY A   4      50.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      6  CA  GLY A   5      60.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      7  CA  GLY A   6      70.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      8  CA  ALA A   7      25.000   0.000   0.000  1.00 20.00           C\n",
            "ATOM      9  CB  ALA A   7       5.000   0.000   0.000  1.00 20.00           C\n",
            "HETATM   10 CA    CA A 301       1.000   0.000   0.000  1.00 20.00          CA\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            pdb = self._write_pdb(tmp, lines)
            n, pairs = hc.contacts_from_pdb(pdb, "A")
            self.assertEqual(n, 7)
            self.assertEqual(pairs, [(1, 7)])

    def test_stops_at_endmdl_without_mixing_later_models(self):
        # Model 1 has 7 residues and residue 1 has no CB (so (1, 7) is unknown).
        # Model 2 supplies a close CB for residue 1 and adds residue 8; both must be ignored.
        lines = [
            "MODEL        1\n",
            _atom(1, " CA ", "ALA", "A", 1, 20.0, 0.0, 0.0),
            _atom(2, " CA ", "GLY", "A", 2, 30.0, 0.0, 0.0),
            _atom(3, " CA ", "GLY", "A", 3, 40.0, 0.0, 0.0),
            _atom(4, " CA ", "GLY", "A", 4, 50.0, 0.0, 0.0),
            _atom(5, " CA ", "GLY", "A", 5, 60.0, 0.0, 0.0),
            _atom(6, " CA ", "GLY", "A", 6, 70.0, 0.0, 0.0),
            _atom(7, " CA ", "ALA", "A", 7, 25.0, 0.0, 0.0),
            _atom(8, " CB ", "ALA", "A", 7, 5.0, 0.0, 0.0),
            "ENDMDL\n",
            "MODEL        2\n",
            _atom(9, " CB ", "ALA", "A", 1, 0.0, 0.0, 0.0),
            _atom(10, " CA ", "GLY", "A", 8, 5.0, 0.0, 0.0),
            "ENDMDL\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            pdb = self._write_pdb(tmp, lines)
            n, pairs = hc.contacts_from_pdb(pdb, "A")
            self.assertEqual(n, 7)
            self.assertEqual(pairs, [])

    def test_rejects_short_atom_lines_with_value_error(self):
        cases = [
            ("too_short_for_chain", ["ATOM      1  CA\n"]),
            ("too_short_for_resseq", ["ATOM      1  CA  ALA A  \n"]),
            (
                "truncated_z_coordinate",
                ["ATOM      1  CA  ALA A   1       1.000   2.000   30\n"],
            ),
            (
                "unparseable_coordinate",
                ["ATOM      1  CA  ALA A   1       1.000     BAD   0.000  1.00 20.00           C\n"],
            ),
        ]
        for label, lines in cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    pdb = self._write_pdb(tmp, lines)
                    with self.assertRaisesRegex(ValueError, ":1"):
                        hc.contacts_from_pdb(pdb, "A")

    def test_rejects_nonfinite_coordinates(self):
        for bad in ("     nan", "     inf", "    -inf"):
            with self.subTest(bad=bad.strip()):
                lines = [
                    "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n",
                    f"ATOM      2  CB  ALA A   1    {bad}   0.000   0.000  1.00 20.00           C\n",
                ]
                with tempfile.TemporaryDirectory() as tmp:
                    pdb = self._write_pdb(tmp, lines)
                    with self.assertRaisesRegex(ValueError, "non-finite"):
                        hc.contacts_from_pdb(pdb, "A")

    def test_accepts_minimal_54_column_single_model_pdb(self):
        lines = [
            "ATOM      1  CA  GLY A   1       0.000   0.000   0.000\n",
            "ATOM      2  CA  GLY A   2      20.000   0.000   0.000\n",
            "ATOM      3  CA  GLY A   3      30.000   0.000   0.000\n",
            "ATOM      4  CA  GLY A   4      40.000   0.000   0.000\n",
            "ATOM      5  CA  GLY A   5      50.000   0.000   0.000\n",
            "ATOM      6  CA  GLY A   6      60.000   0.000   0.000\n",
            "ATOM      7  CA  GLY A   7       4.000   0.000   0.000\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            pdb = self._write_pdb(tmp, lines)
            n, pairs = hc.contacts_from_pdb(pdb, "A")
            self.assertEqual(n, 7)
            self.assertEqual(pairs, [(1, 7)])


if __name__ == "__main__":
    unittest.main()
