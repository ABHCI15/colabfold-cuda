"""Check fold tolerances at the precision of the reported metrics."""
import ast
from decimal import Decimal
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent
BASE = json.loads((HERE / "gate-baseline.json").read_text(encoding="utf-8"))


def fold_check():
    # Importing gate.py probes the device. Compile just the tolerances and the baseline branch.
    path = HERE / "gate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))

    def names(expr):
        return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}

    limits = [n for n in tree.body if isinstance(n, ast.Assign)
              and any(key.startswith("TOL_") for key in names(n.targets[0]))]
    branch, = [n for n in ast.walk(tree) if isinstance(n, ast.If) and names(n.test) == {"want", "write"}]
    return compile(ast.Module([*limits, branch], type_ignores=[]), str(path), "exec")


CHECK = fold_check()


def held(got, want):
    state = dict(got=got, want=want, write=False, failed=0, json=json, Decimal=Decimal)
    exec(CHECK, state)
    return state["failed"] == 0


class FoldGateTests(unittest.TestCase):
    def test_printed_boundaries(self):
        # Limits in units of the last printed digit, computed independently in decimal.
        metrics = (("plddt", 100, 50), ("ptm", 10000, 100), ("rmsd", 1000, 50),
                   ("ligand", 1000, 10), ("nucleic", 1000, 10))
        cases = dict(BASE)
        # A 0.50 pLDDT step across 64 can subtract to slightly more than 0.50.
        cases["relative"] = {"plddt": 63.51, "rmsd": 10.000}
        cases["fractional"] = {"plddt": 64.01, "rmsd": 10.099}  # 0.10099 allows 0.100 but not 0.101
        for rmsd in (5.800, 10.100, 19.400):
            cases[f"relative-equality-{rmsd}"] = {"plddt": 90.0, "rmsd": rmsd}
        for name, want in cases.items():
            for key, scale, limit in metrics:
                if want.get(key) is None:
                    continue
                center = Decimal(str(want[key])) * scale
                if key == "rmsd":
                    limit = max(limit, center / 100)
                for sign in (-1, 1):
                    for step in (int(limit) - 1, int(limit), int(limit) + 1):
                        value = (center + sign * step) / scale
                        got = dict(want)
                        got[key] = f"{value:.4f}" if key == "ptm" else float(value)
                        with self.subTest(case=name, metric=key, value=got[key]):
                            self.assertEqual(held(got, want), step <= limit)

    def test_missing_metrics(self):
        want = BASE["1qys"]
        self.assertFalse(held(dict(want, rmsd=None), want))
        self.assertTrue(held(want, {"plddt": want["plddt"]}))
        self.assertTrue(held(want, dict(want, ptm=None, rmsd=None)))
        for key in ("ligand", "nucleic", "covalent"):
            want = next(row for row in BASE.values() if key in row)
            got = dict(want)
            del got[key]
            self.assertFalse(held(got, want), key)

    def test_covalent_is_strict(self):
        want = BASE["kras-sotorasib"]
        for distance, expected in ((0.0, False), (0.49, False), (0.50, True),
                                   (1.74, True), (2.19, True), (2.20, False), (2.21, False),
                                   (float("nan"), False), (None, False)):
            with self.subTest(distance=distance):
                self.assertEqual(held(dict(want, covalent=distance), want), expected)

    def test_iptm_is_not_compared(self):
        row = BASE["1brs-complex"]
        self.assertTrue(held(dict(row, iptm="0.9000"), dict(row, iptm="0.1000")))


def load_gate():
    repo = HERE.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import gate_baseline
    spec = importlib.util.spec_from_file_location("ef2_gate_under_test", HERE / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", [str(HERE / "gate.py")]), \
         mock.patch.object(gate_baseline, "cuda_baseline", return_value=str(HERE / "gate-baseline.json")), \
         mock.patch.object(gate_baseline, "baseline", return_value=str(HERE / "gate-baseline.json")):
        spec.loader.exec_module(mod)
    return mod


def pdb_atom(serial, name, resname, chain, resseq, x, y=0.0, z=0.0, record="ATOM"):
    def fmt(v):
        return f"{v:>8}" if isinstance(v, str) else f"{v:8.3f}"
    atom_field = f" {name:<3}" if len(name) < 4 else f"{name:<4}"
    return (
        f"{record:<6}{serial:5d} {atom_field} {resname:>3} {chain}{resseq:4d}    "
        f"{fmt(x)}{fmt(y)}{fmt(z)}  1.00 90.00           C\n"
    )


class GateGuardTests(unittest.TestCase):
    def setUp(self):
        self.gate = load_gate()

    def test_run_fold_checks_score_returncode_and_empty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = Path(tmp) / "6mrr.pdb"
            valid_pdb = pdb_atom(1, "CA", "ALA", "A", 1, 1.0, 2.0, 3.0)

            def fake_run(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text(valid_pdb, encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 90.00 pTM 0.8500 sampler 10.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 2, "CA RMSD 0.50 A\n", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                got = self.gate.run_fold("6mrr", [], ["ref.pdb"])
            self.assertIn("error", got)

            def fake_run_empty(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text(valid_pdb, encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 90.00 pTM 0.8500 sampler 10.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 1, "", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run_empty):
                got = self.gate.run_fold("6mrr", [], ["ref.pdb"])
            self.assertIn("error", got)
            self.assertIn("exit 1", got["error"])

    def test_run_fold_checks_bonds_returncode(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = Path(tmp) / "rna-hairpin.pdb"

            def fake_run(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text(pdb_atom(1, "P", "G", "A", 1, 1.0, 2.0, 3.0), encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 80.00 pTM 0.7000 sampler 12.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 1, "", "ccd missing\n")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                got = self.gate.run_fold("rna-hairpin", [], None, "A,C,G,U")
            self.assertIn("error", got)
            self.assertIn("bonds:", got["error"])

    def test_run_fold_kras_missing_covalent_atom_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = Path(tmp) / "kras-sotorasib.pdb"

            def fake_run(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text(
                        pdb_atom(1, "SG", "CYS", "A", 12, 1.0, 2.0, 3.0)
                        + pdb_atom(2, "C1", "MOV", "B", 1, 4.0, 5.0, 6.0, record="HETATM"),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 88.00 pTM 0.8200 sampler 20.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 0, "ligand 0.010\n", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                got = self.gate.run_fold("kras-sotorasib", [], None, "MOV")
            self.assertIn("error", got)
            self.assertIn("C25", got["error"])

    def test_run_oracle_rejects_nan(self):
        out = (
            "  trunk pass 3 out               relRMS nan\n"
            "  denoiser, step 0               relRMS 1.000e-06\n"
            "  confidence pLDDT per atom      relRMS 1.000e-06\n"
        )
        with mock.patch.object(
            self.gate.subprocess, "run",
            return_value=subprocess.CompletedProcess(["cf-ef2"], 0, out, ""),
        ):
            got, err = self.gate.run_oracle("data-x", fast=False)
        self.assertIsNone(got)
        self.assertIsNotNone(err)

    def test_only_validation_rejects_unknown_and_bare_flag(self):
        for bad in (["gate.py", "--only"], ["gate.py", "--only=folds", "--only=6mrr"], ["gate.py", "--only=bogus"]):
            with mock.patch.object(sys, "argv", bad):
                with self.assertRaises(SystemExit):
                    self.gate.main()

    def test_main_handles_none_ms_and_skips_baseline_write_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "gate-baseline.json"
            original = {"6mrr": {"rmsd": 1.0, "plddt": 90.0, "ptm": "0.8000"}}
            baseline.write_text(json.dumps(original), encoding="utf-8")
            self.gate.BASELINE = str(baseline)

            # First: timing missing (ms=None) must print cleanly without TypeError
            ok_result = {"rmsd": 1.0, "plddt": 90.0, "ptm": "0.8000", "ms": None}
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr"]), \
                 mock.patch.object(self.gate, "run_fold", return_value=ok_result):
                self.gate.main()

            # Second: --write with a failure must NOT overwrite BASELINE
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr", "--write"]), \
                 mock.patch.object(self.gate, "run_fold", return_value={"error": "boom"}):
                with self.assertRaises(SystemExit) as cm:
                    self.gate.main()
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(json.loads(baseline.read_text(encoding="utf-8")), original)

    def test_run_fold_rejects_missing_dash_or_nondecimal_bonds_rms(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp

            def run_with_bonds(name, codes, bonds_out, pdb_text):
                pdb = Path(tmp) / f"{name}.pdb"

                def fake_run(cmd, **kwargs):
                    if cmd[0].endswith("cf-ef2"):
                        pdb.write_text(pdb_text, encoding="utf-8")
                        return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 85.00 pTM 0.8000 sampler 10.0 ms\n", "")
                    return subprocess.CompletedProcess(cmd, 0, bonds_out, "")

                with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                    return self.gate.run_fold(name, [], None, codes)

            gol_sep_pdb = (
                pdb_atom(1, "C1", "GOL", "B", 1, 0.0, 0.0, 0.0, record="HETATM")
                + pdb_atom(2, "CA", "SEP", "A", 3, 1.0, 0.0, 0.0, record="HETATM")
            )
            dna_pdb = "".join(pdb_atom(i + 1, "C1'", base, "A", i + 1, float(i))
                              for i, base in enumerate(("DA", "DC", "DG", "DT")))

            got_dash = run_with_bonds("lig-dash", "GOL,SEP", "nucleic -  ligand -\n", gol_sep_pdb)
            self.assertIn("error", got_dash)
            self.assertIn("ligand", got_dash["error"])

            got_sci = run_with_bonds("lig-sci", "GOL", "nucleic -  ligand 1.2e+03\n",
                                     pdb_atom(1, "C1", "GOL", "B", 1, 0.0, 0.0, 0.0, record="HETATM"))
            self.assertIn("error", got_sci)
            self.assertIn("1.2e+03", got_sci["error"])

            got_nuc_dash = run_with_bonds("dna-dash", "DA,DC,DG,DT", "nucleic -  ligand -\n", dna_pdb)
            self.assertIn("error", got_nuc_dash)
            self.assertIn("nucleic", got_nuc_dash["error"])

            got_dna_ok = run_with_bonds("dna-ok", "DA,DC,DG,DT", "nucleic 0.044 (40)  ligand -\n", dna_pdb)
            self.assertNotIn("error", got_dna_ok)
            self.assertEqual(got_dna_ok["nucleic"], 0.044)
            self.assertNotIn("ligand", got_dna_ok)

    def test_run_fold_rejects_nonfinite_malformed_or_empty_pdb(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            cases = [
                ("empty", "END\n"),
                ("cb-nan", pdb_atom(1, "CA", "ALA", "A", 1, 0.0) + pdb_atom(2, "CB", "ALA", "A", 1, "nan")),
                ("cb-inf", pdb_atom(1, "CA", "ALA", "A", 1, 0.0) + pdb_atom(2, "CB", "ALA", "A", 1, "inf")),
                ("cb-stars", pdb_atom(1, "CA", "ALA", "A", 1, 0.0) + pdb_atom(2, "CB", "ALA", "A", 1, "********")),
                ("cb-blank", pdb_atom(1, "CA", "ALA", "A", 1, 0.0) + pdb_atom(2, "CB", "ALA", "A", 1, "        ")),
                ("trunc", "ATOM      1  CA  ALA A   1       1.000   2.000\n"),
                ("shift-x-10000", pdb_atom(1, "CA", "ALA", "A", 1, 0.0) + pdb_atom(2, "CB", "ALA", "A", 1, 10000.001, 1234.567, 2345.678)),
                ("shift-x-neg1000", pdb_atom(1, "CA", "ALA", "A", 1, 0.0) + pdb_atom(2, "CB", "ALA", "A", 1, -1000.001, 1234.567, 2345.678)),
                ("shift-x-1e20", pdb_atom(1, "CA", "ALA", "A", 1, 0.0) + pdb_atom(2, "CB", "ALA", "A", 1, 1e20, 0.0, 0.0)),
                ("shift-z-10000", pdb_atom(1, "CA", "ALA", "A", 1, 0.0) + pdb_atom(2, "CB", "ALA", "A", 1, 0.0, 0.0, 10000.001)),
                ("bfactor-nan", "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00    nan           C\n"),
            ]
            for label, pdb_text in cases:
                with self.subTest(case=label):
                    pdb = Path(tmp) / f"{label}.pdb"

                    def fake_run(cmd, pdb_path=pdb, body=pdb_text, **kwargs):
                        if cmd[0].endswith("cf-ef2"):
                            pdb_path.write_text(body, encoding="utf-8")
                            return subprocess.CompletedProcess(
                                cmd, 0, "mean pLDDT 90.00 pTM 0.8500 sampler 10.0 ms\n", ""
                            )
                        return subprocess.CompletedProcess(cmd, 0, "CA RMSD 0.100 A over 10\n", "")

                    with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                        got = self.gate.run_fold(label, [], ["ref.pdb"])
                    self.assertIn("error", got)

            # kras-sotorasib (ref=None) must also reject non-finite coordinates on unrelated protein atoms.
            pdb = Path(tmp) / "kras-sotorasib.pdb"
            kras_bad = (
                pdb_atom(1, "CB", "ALA", "A", 1, "nan", 0.0, 0.0)
                + pdb_atom(2, "SG", "CYS", "A", 12, 0.0, 0.0, 0.0)
                + pdb_atom(3, "C25", "MOV", "B", 1, 1.74, 0.0, 0.0, record="HETATM")
            )

            def fake_kras(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text(kras_bad, encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 88.32 pTM 0.9401 sampler 20.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 0, "ligand 0.017 (10)\n", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_kras):
                got = self.gate.run_fold("kras-sotorasib", [], None, "MOV")
            self.assertIn("error", got)
            self.assertIn("non-finite", got["error"])

    def test_run_fold_kras_enforces_raw_covalent_bond_bounds(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = Path(tmp) / "kras-sotorasib.pdb"
            bonds_ok = (
                "mainchain 0.012 (50)  sidechain 0.015 (80)  peptide 0.010 (49)  "
                "nucleic -  ligand 0.017 (10)\n"
            )
            cases = (
                (0.0, True),
                (0.49, True),
                (0.499, True),
                (0.500, False),
                (1.74, False),
                (2.199, False),
                (2.200, True),
                (2.300, True),
            )
            for dist, should_fail in cases:
                with self.subTest(dist=dist):
                    kras_pdb = (
                        pdb_atom(1, "SG", "CYS", "A", 12, 0.0, 0.0, 0.0)
                        + pdb_atom(2, "C25", "MOV", "B", 1, dist, 0.0, 0.0, record="HETATM")
                    )

                    def fake_run(cmd, body=kras_pdb, **kwargs):
                        if cmd[0].endswith("cf-ef2"):
                            pdb.write_text(body, encoding="utf-8")
                            return subprocess.CompletedProcess(
                                cmd, 0, "mean pLDDT 88.32 pTM 0.9401 sampler 20.0 ms\n", ""
                            )
                        return subprocess.CompletedProcess(cmd, 0, bonds_ok, "")

                    with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                        got = self.gate.run_fold("kras-sotorasib", [], None, "MOV")
                    if should_fail:
                        self.assertIn("error", got)
                        self.assertIn("out of range", got["error"])
                    else:
                        self.assertNotIn("error", got)
                        self.assertAlmostEqual(got["covalent_raw"], dist, places=6)
                        self.assertEqual(got["covalent"], round(dist, 2))

            # Raw distance 2.199 rounds to 2.20 for display/storage but must still pass baseline check.
            baseline = Path(tmp) / "gate-baseline.json"
            original = {"kras-sotorasib": {"rmsd": None, "plddt": 88.32, "ptm": "0.9401", "ligand": 0.017, "covalent": 1.74}}
            baseline.write_text(json.dumps(original), encoding="utf-8")
            self.gate.BASELINE = str(baseline)
            near_upper_pdb = (
                pdb_atom(1, "SG", "CYS", "A", 12, 0.0, 0.0, 0.0)
                + pdb_atom(2, "C25", "MOV", "B", 1, 2.199, 0.0, 0.0, record="HETATM")
            )

            def fake_near_upper(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text(near_upper_pdb, encoding="utf-8")
                    return subprocess.CompletedProcess(
                        cmd, 0, "mean pLDDT 88.32 pTM 0.9401 sampler 20.0 ms\n", ""
                    )
                return subprocess.CompletedProcess(cmd, 0, bonds_ok, "")

            with mock.patch.object(sys, "argv", ["gate.py", "--only=kras-sotorasib"]), \
                 mock.patch.object(self.gate.subprocess, "run", side_effect=fake_near_upper), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.gate.main()

            # Out-of-range upper distance (2.300) under --write must fail and leave baseline untouched.
            too_long_pdb = (
                pdb_atom(1, "SG", "CYS", "A", 12, 0.0, 0.0, 0.0)
                + pdb_atom(2, "C25", "MOV", "B", 1, 2.300, 0.0, 0.0, record="HETATM")
            )

            def fake_too_long(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text(too_long_pdb, encoding="utf-8")
                    return subprocess.CompletedProcess(
                        cmd, 0, "mean pLDDT 88.32 pTM 0.9401 sampler 20.0 ms\n", ""
                    )
                return subprocess.CompletedProcess(cmd, 0, bonds_ok, "")

            with mock.patch.object(sys, "argv", ["gate.py", "--only=kras-sotorasib", "--write"]), \
                 mock.patch.object(self.gate.subprocess, "run", side_effect=fake_too_long), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    self.gate.main()
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(json.loads(baseline.read_text(encoding="utf-8")), original)

    def test_run_fold_verifies_requested_codes_and_all_bond_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp

            def run_case(name, codes, pdb_text, bonds_out):
                pdb = Path(tmp) / f"{name}.pdb"

                def fake_run(cmd, **kwargs):
                    if cmd[0].endswith("cf-ef2"):
                        pdb.write_text(pdb_text, encoding="utf-8")
                        return subprocess.CompletedProcess(
                            cmd, 0, "mean pLDDT 78.81 pTM 0.7650 sampler 10.0 ms\n", ""
                        )
                    return subprocess.CompletedProcess(cmd, 0, bonds_out, "")

                with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                    return self.gate.run_fold(name, [], None, codes)

            # Missing modified residue SEP must fail even when GOL bonds succeed.
            only_gol = (
                pdb_atom(1, "CA", "SER", "A", 3, 0.0)
                + pdb_atom(2, "C1", "GOL", "B", 1, 2.0, record="HETATM")
            )
            got_missing_sep = run_case(
                "6mrr-gol-sep3", "GOL,SEP", only_gol,
                "mainchain 0.010 (10)  sidechain 0.012 (10)  peptide 0.008 (9)  nucleic -  ligand 0.020 (5)\n",
            )
            self.assertIn("error", got_missing_sep)
            self.assertIn("SEP", got_missing_sep["error"])

            # RNA hairpin GGCGCUUCGGCGCC has G, C, U (no A) and must pass with codes="A,C,G,U".
            rna_gcu = (
                pdb_atom(1, "P", "G", "A", 1, 0.0)
                + pdb_atom(2, "P", "C", "A", 2, 1.0)
                + pdb_atom(3, "P", "U", "A", 3, 2.0)
            )
            got_rna = run_case(
                "rna-hairpin", "A,C,G,U", rna_gcu,
                "mainchain -  sidechain -  peptide -  nucleic 0.036 (30)  ligand -\n",
            )
            self.assertNotIn("error", got_rna)
            self.assertEqual(got_rna["nucleic"], 0.036)

            # Non-finite mainchain/sidechain/peptide RMS must fail even when ligand RMS is finite.
            gol_sep = (
                pdb_atom(1, "CA", "SEP", "A", 3, 0.0, record="HETATM")
                + pdb_atom(2, "C1", "GOL", "B", 1, 2.0, record="HETATM")
            )
            for cls, bad_tok in (("mainchain", "NaN"), ("sidechain", "Infinity"), ("peptide", "-Infinity")):
                with self.subTest(cls=cls, bad_tok=bad_tok):
                    line = (
                        f"mainchain {'0.010' if cls != 'mainchain' else bad_tok} (10)  "
                        f"sidechain {'0.012' if cls != 'sidechain' else bad_tok} (10)  "
                        f"peptide {'0.008' if cls != 'peptide' else bad_tok} (9)  "
                        f"nucleic -  ligand 0.020 (5)\n"
                    )
                    got_bad = run_case("6mrr-gol-sep3", "GOL,SEP", gol_sep, line)
                    self.assertIn("error", got_bad)
                    self.assertIn(cls, got_bad["error"])

    def test_write_only_non_fold_arm_does_not_clobber_baseline_and_cleans_part(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "gate-baseline.h100.json"
            self.gate.BASELINE = str(missing)
            self.gate.TMP = tmp
            for arm, fn_name in (("samples", "samples_arm"), ("served", "served_arm"), ("batch", "batch_arm")):
                with self.subTest(arm=arm), \
                     mock.patch.object(sys, "argv", ["gate.py", "--write", f"--only={arm}"]), \
                     mock.patch.object(self.gate, fn_name, return_value=0), \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.gate.main()
                self.assertFalse(missing.exists())

            existing = Path(tmp) / "gate-baseline.existing.json"
            original = '{"6mrr": {"plddt": 78.55, "ptm": "0.7555", "rmsd": 1.674}}\n'
            existing.write_text(original, encoding="utf-8")
            self.gate.BASELINE = str(existing)
            with mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=samples"]), \
                 mock.patch.object(self.gate, "samples_arm", return_value=0), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.gate.main()
            self.assertEqual(existing.read_text(encoding="utf-8"), original)

            # Serialization failure (NaN) must preserve existing baseline and clean up .part.
            nan_result = {"rmsd": 1.0, "plddt": float("nan"), "ptm": "0.7555", "ms": 10.0}
            with mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=6mrr"]), \
                 mock.patch.object(self.gate, "run_fold", return_value=nan_result), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    self.gate.main()
            self.assertEqual(existing.read_text(encoding="utf-8"), original)
            self.assertFalse(Path(str(existing) + ".part").exists())

    def test_samples_arm_missing_sample_pdb_returns_problem_instead_of_crashing(self):
        import contextlib
        import io
        import types

        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            atom_line = "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 90.00           C\n"

            def fake_run(cmd, **kwargs):
                out = [a.split("=", 1)[1] for a in cmd if a.startswith("--out=")][0]
                Path(out).write_text(atom_line, encoding="utf-8")
                for suffix in ("_confidences.json", "_summary_confidences.json"):
                    Path(out[:-4] + suffix).write_text("{}", encoding="utf-8")
                # Deliberately omit _sample0.pdb / _sample1.pdb for --samples=2,3.
                return subprocess.CompletedProcess(cmd, 0, "best: sample 0\n", "")

            fake_served = types.SimpleNamespace(
                batch_arm=lambda *a, **k: 0,
                same_bytes=lambda a, b: Path(a).read_bytes() == Path(b).read_bytes(),
                served=lambda *a, **k: [],
                split=lambda inputs, _m: ([], list(inputs)),
                weights=lambda _m: ("trunk", "tower"),
            )
            cases = [("6mrr", ["--sequence=AAAA"], None)]
            with mock.patch.dict(sys.modules, {"served": fake_served}), \
                 mock.patch.object(self.gate, "fold_cases", return_value=cases), \
                 mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run), \
                 contextlib.redirect_stdout(io.StringIO()):
                problems = self.gate.samples_arm()
            self.assertGreater(problems, 0)


if __name__ == "__main__":
    unittest.main()
