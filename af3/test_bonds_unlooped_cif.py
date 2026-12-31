from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bonds


class BondsUnloopedCifTests(unittest.TestCase):
    def test_unlooped_next_line_plain_and_semicolon_values(self):
        cif = (
            "data_ION\n"
            "_chem_comp.id ION\n"
            "_chem_comp_atom.atom_id\n"
            "MG\n"
            "_chem_comp_atom.type_symbol\n"
            ";MG\n"
            ";\n"
            "_chem_comp_atom.pdbx_model_Cartn_x_ideal 0.000\n"
            "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n"
            "1.250\n"
            "_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
            ";2.500\n"
            ";\n"
        )
        cols, rows = bonds.loop_of(cif, "_chem_comp_atom")
        self.assertEqual(
            cols,
            [
                "atom_id",
                "type_symbol",
                "pdbx_model_Cartn_x_ideal",
                "pdbx_model_Cartn_y_ideal",
                "pdbx_model_Cartn_z_ideal",
            ],
        )
        self.assertEqual(rows, [["MG", "MG", "0.000", "1.250", "2.500"]])
        atoms, atom_bonds = bonds.component_atoms_and_bonds(cif)
        self.assertEqual(len(atoms), 1)
        self.assertEqual(atoms[0][0], "MG")
        self.assertEqual(atom_bonds, [])

    def test_unlooped_inline_then_next_line_token(self):
        cif = (
            "_chem_comp_atom.atom_id C1'\n"
            "_chem_comp_atom.type_symbol\n"
            "C\n"
            "_chem_comp_atom.charge 0\n"
        )
        cols, rows = bonds.loop_of(cif, "_chem_comp_atom")
        self.assertEqual(cols, ["atom_id", "type_symbol", "charge"])
        self.assertEqual(rows, [["C1'", "C", "0"]])

    def test_loop_after_unlooped_category_with_semicolon(self):
        cif = (
            "data_TEST\n"
            "_chem_comp.id TEST\n"
            "_chem_comp.name\n"
            ";Multi-line\n"
            "description\n"
            ";\n"
            "loop_\n"
            "_chem_comp_atom.atom_id\n"
            "_chem_comp_atom.type_symbol\n"
            "C1 C\n"
            "O1 O\n"
        )
        cols, rows = bonds.loop_of(cif, "_chem_comp_atom")
        self.assertEqual(cols, ["atom_id", "type_symbol"])
        self.assertEqual(rows, [["C1", "C"], ["O1", "O"]])


if __name__ == "__main__":
    unittest.main()
