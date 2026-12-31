import importlib.util
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def _load_mod():
    spec = importlib.util.spec_from_file_location("designability", HERE / "designability.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ca_line(serial, resname, chain, resseq, x, y, z, bfac, alt=" "):
    x_s = f"{x:>8}" if isinstance(x, str) else f"{x:8.3f}"
    y_s = f"{y:>8}" if isinstance(y, str) else f"{y:8.3f}"
    z_s = f"{z:>8}" if isinstance(z, str) else f"{z:8.3f}"
    b_s = f"{bfac:>6}" if isinstance(bfac, str) else f"{bfac:6.2f}"
    return f"ATOM  {serial:5d}  CA {alt}{resname:>3} {chain}{resseq:4d}    {x_s}{y_s}{z_s}  1.00{b_s}           C\n"


class DesignabilityCasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_mod()

    def test_cas_deduplicates_altloc_and_stops_at_endmdl(self):
        pdb = (
            "MODEL        1\n"
            + _ca_line(1, "ALA", "A", 1, 0.0, 0.0, 0.0, 92.5, alt="A")
            + _ca_line(2, "VAL", "A", 1, 0.1, 0.0, 0.0, 50.0, alt="B")
            + _ca_line(3, "GLY", "A", 2, 3.8, 0.0, 0.0, 88.5, alt=" ")
            + "ENDMDL\n"
            + "MODEL        2\n"
            + _ca_line(4, "LEU", "A", 1, 9.0, 0.0, 0.0, 10.0, alt=" ")
            + "ENDMDL\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "multi.pdb"
            p.write_text(pdb, encoding="utf-8")
            seq, xyz, bf = self.mod.cas(str(p))
            self.assertEqual(seq, "AG")
            self.assertEqual(xyz.shape, (2, 3))
            self.assertEqual(list(bf), [92.5, 88.5])

    def test_cas_rejects_nonfinite_bfactor_and_coords(self):
        for label, line in [
            ("nan bfactor", _ca_line(1, "ALA", "A", 1, 0.0, 0.0, 0.0, "nan")),
            ("inf bfactor", _ca_line(1, "ALA", "A", 1, 0.0, 0.0, 0.0, "inf")),
            ("nan x", _ca_line(1, "ALA", "A", 1, "nan", 0.0, 0.0, 90.0)),
            ("short line", "ATOM      1  CA  ALA A   1       0.000   0.000   0.000\n"),
        ]:
            with self.subTest(label=label):
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td) / "bad.pdb"
                    p.write_text(line, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        self.mod.cas(str(p))


if __name__ == "__main__":
    unittest.main()
