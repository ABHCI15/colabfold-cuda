"""Pure-CPU regression tests for AF3 nucleic-acid restype mapping in grad/protenix_perm_oracle.py."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

GRAD_DIR = Path(__file__).resolve().parent

STUB_FILES = {
    "torch/__init__.py": """
import numpy as np

float32 = np.float32
int64 = np.int64


class Tensor:
    def __init__(self, data, dtype=None):
        arr = data._arr if isinstance(data, Tensor) else np.asarray(data, dtype=dtype)
        self._arr = np.array(arr, dtype=dtype if dtype is not None else arr.dtype, copy=True)

    def __getitem__(self, item):
        return Tensor(self._arr[item])

    def double(self):
        return Tensor(self._arr.astype(np.float64))

    def numpy(self):
        return self._arr


def tensor(data, dtype=None):
    return Tensor(data, dtype=dtype)
""",
    "biotite/__init__.py": "",
    "biotite/structure/__init__.py": """
import numpy as np


class BondList:
    def __init__(self, atom_count, bonds):
        self.atom_count = atom_count
        self.bonds = bonds


class AtomArray:
    def __init__(self, length):
        self._len = length
        self.coord = np.zeros((length, 3), dtype=np.float32)
        self.chain_id = np.array([""] * length, dtype=object)
        self.res_id = np.zeros(length, dtype=np.int64)
        self.res_name = np.array([""] * length, dtype=object)
        self.atom_name = np.array([""] * length, dtype=object)
        self.hetero = np.zeros(length, dtype=bool)
        self._annots = {}

    def __len__(self):
        return self._len

    def set_annotation(self, name, values):
        self._annots[name] = values
        setattr(self, name, values)

    def get_annotation(self, name):
        return self._annots[name]
""",
    "configs/__init__.py": "",
    "configs/configs_base.py": """
perm_configs = {
    "chain_permutation": {"configs": {}},
    "atom_permutation": {"global_align_wo_symmetric_atom": False},
}
""",
    "protenix/__init__.py": "",
    "protenix/data/__init__.py": "",
    "protenix/data/core/__init__.py": "",
    "protenix/data/core/parser.py": """
import json
import os


class AddAtomArrayAnnot:
    @staticmethod
    def add_ref_info_and_res_perm(crop):
        out = os.environ.get("RECORD_RES_NAMES")
        if out:
            with open(out, "w", encoding="utf-8") as fh:
                json.dump(list(crop.res_name), fh)
        return crop
""",
    "protenix/data/core/featurizer.py": """
class Featurizer:
    def get_atom_permutation_list(self):
        return [[0] for _ in range(len(self.cropped_atom_array))]

    @staticmethod
    def get_gt_full_complex_features(atom_array, cropped_atom_array, get_cropped_asym_only=False):
        return {}, {}
""",
    "protenix/utils/__init__.py": "",
    "protenix/utils/permutation/__init__.py": "",
    "protenix/utils/permutation/chain_permutation/__init__.py": """
from . import heuristic


def run(pred, feats, label_full, permute_label=True, **cfg):
    return {}, {"has_sym_chain": False}, None, None
""",
    "protenix/utils/permutation/chain_permutation/heuristic.py": """
import random
""",
    "protenix/utils/permutation/atom_permutation.py": """
def run(pred_coord, true_coord, true_coord_mask, ref_space_uid, atom_perm_list,
        permute_label=True, global_align_wo_symmetric_atom=False):
    return {}, {"N_res_permuted": 0, "N_res_with_symmetry": 0}, None
""",
}


def write_stubs(root):
    for rel, content in STUB_FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.lstrip("\n"), encoding="utf-8")


def write_case(case_dir, rows):
    """Write a minimal single-case protenix_perm_oracle fixture.

    Each row is (asym, ent, ri, lig, dna, rna, aat, atom_name).
    """
    case_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    np.array([float(n), 1.0], dtype=np.float64).tofile(case_dir / "dims.bin")
    tok = np.zeros((n, 9), dtype=np.float64)
    names = []
    for i, (asym, ent, ri, lig, dna, rna, aat, atom_name) in enumerate(rows):
        tok[i] = [asym, ent, ri, lig, dna, rna, aat, i, 0]
        names.append(atom_name)
    tok.tofile(case_dir / "tok.bin")
    (case_dir / "names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    coords = np.arange(n * 3, dtype=np.float64).reshape(n, 3)
    coords.tofile(case_dir / "xt.bin")
    np.ones(n, dtype=np.float64).tofile(case_dir / "gm.bin")
    (case_dir / "perms.txt").write_text("", encoding="utf-8")

    sub = case_dir / "case0"
    sub.mkdir(parents=True, exist_ok=True)
    np.arange(n, dtype=np.float64).tofile(sub / "keep.bin")
    (sub / "ours.txt").write_text("spatial 0\nanchor 0\ncandidates 0\nlabel nuc_map\n", encoding="utf-8")
    coords.tofile(sub / "xp.bin")
    coords.tofile(sub / "ours_xt.bin")
    np.ones(n, dtype=np.float64).tofile(sub / "ours_gm.bin")


class ProtenixPermOracleNucMapTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.stubs = self.tmp / "stubs"
        write_stubs(self.stubs)

    def _run_oracle(self, case_dir, record_path):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["RECORD_RES_NAMES"] = str(record_path)
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(self.stubs) + (os.pathsep + existing if existing else "")
        return subprocess.run(
            [sys.executable, str(GRAD_DIR / "protenix_perm_oracle.py"), str(case_dir)],
            capture_output=True,
            text=True,
            env=env,
        )

    def test_rna_agcu_indices_match_af3_alphabet(self):
        # AF3 restype alphabet: 21=GAP, 22=A, 23=G, 24=C, 25=U.
        case_dir = self.tmp / "rna_agcu"
        record = self.tmp / "rna_agcu.json"
        write_case(
            case_dir,
            [
                (0, 0, 1, 0, 0, 1, 22, "C1'"),
                (0, 0, 2, 0, 0, 1, 23, "C1'"),
                (0, 0, 3, 0, 0, 1, 24, "C1'"),
                (0, 0, 4, 0, 0, 1, 25, "C1'"),
            ],
        )
        proc = self._run_oracle(case_dir, record)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(json.loads(record.read_text(encoding="utf-8")), ["A", "G", "C", "U"])

    def test_rna_agc_not_shifted_by_missing_gap_index(self):
        # Even without U (25), indices 22/23/24 must map to A/G/C, never G/C/U.
        case_dir = self.tmp / "rna_agc"
        record = self.tmp / "rna_agc.json"
        write_case(
            case_dir,
            [
                (0, 0, 1, 0, 0, 1, 22, "C1'"),
                (0, 0, 2, 0, 0, 1, 23, "C1'"),
                (0, 0, 3, 0, 0, 1, 24, "C1'"),
            ],
        )
        proc = self._run_oracle(case_dir, record)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(json.loads(record.read_text(encoding="utf-8")), ["A", "G", "C"])

    def test_unknown_nucleotides_and_dna_protein_ligand(self):
        # AF3 restype 30 -> "N" for RNA and "DN" for DNA; 26..29 -> DA/DG/DC/DT; 0/20 -> ALA/UNK; lig -> GOL.
        case_dir = self.tmp / "mixed_alphabet"
        record = self.tmp / "mixed_alphabet.json"
        write_case(
            case_dir,
            [
                (0, 0, 1, 0, 0, 1, 30, "C1'"),  # unknown RNA -> N
                (1, 1, 1, 0, 1, 0, 30, "C1'"),  # unknown DNA -> DN
                (1, 1, 2, 0, 1, 0, 26, "C1'"),  # DA
                (1, 1, 3, 0, 1, 0, 27, "C1'"),  # DG
                (1, 1, 4, 0, 1, 0, 28, "C1'"),  # DC
                (1, 1, 5, 0, 1, 0, 29, "C1'"),  # DT
                (2, 2, 1, 0, 0, 0, 0, "CA"),    # ALA
                (2, 2, 2, 0, 0, 0, 20, "CA"),   # UNK
                (3, 3, 1, 1, 0, 0, 20, "C1"),   # GOL
            ],
        )
        proc = self._run_oracle(case_dir, record)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(
            json.loads(record.read_text(encoding="utf-8")),
            ["N", "DN", "DA", "DG", "DC", "DT", "ALA", "UNK", "GOL"],
        )


if __name__ == "__main__":
    unittest.main()
