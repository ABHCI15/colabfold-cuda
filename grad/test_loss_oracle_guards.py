#!/usr/bin/env python3
"""Pure-CPU subprocess regression tests for grad/af2_loss_oracle.py and grad/boltz2_loss_oracle.py."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

GRAD_DIR = Path(__file__).resolve().parent

AF2_STUBS = {
    "jax/__init__.py": """
import numpy as np

class _Config:
    def update(self, _k, _v):
        pass

config = _Config()

def vmap(fn):
    def wrapped(*args):
        return np.zeros((1,), dtype=np.float64)
    return wrapped

def value_and_grad(fn, has_aux=False):
    def wrapped(pred):
        out = fn(pred)
        grads = {k: np.zeros_like(np.asarray(v, dtype=np.float64)) for k, v in pred.items()}
        return out, grads
    return wrapped
""",
    "jax/numpy.py": """
import numpy as np

float64 = np.float64

def asarray(x, dtype=None):
    return np.asarray(x, dtype=dtype)

def ones(shape):
    return np.ones(shape, dtype=np.float64)

def arctan2(y, x):
    return np.arctan2(y, x)

def sum(x, axis=None):
    return np.sum(x, axis=axis)

def where(c, x, y):
    return np.where(c, x, y)

def concatenate(xs, axis=-1):
    return np.concatenate(xs, axis=axis)

def mean(x):
    return np.mean(x)

def linspace(a, b, n):
    return np.linspace(a, b, n, dtype=np.float64)

def stack(xs, axis=0):
    return np.stack(xs, axis=axis)
""",
    "ml_collections/__init__.py": """
class ConfigDict(dict):
    def __getattr__(self, name):
        return self[name]
""",
    "haiku/__init__.py": """
class _Transformed:
    def __init__(self, fn):
        self._fn = fn
    def apply(self, _p, _rng):
        return self._fn()

def transform(fn):
    return _Transformed(fn)
""",
    "alphafold/__init__.py": "",
    "alphafold/common/__init__.py": "",
    "alphafold/common/residue_constants.py": """
restypes = ["A", "G"] + [f"X{i}" for i in range(18)]
restype_1to3 = {r: ({"A": "ALA", "G": "GLY"}.get(r, r)) for r in restypes}
restype_order = {r: i for i, r in enumerate(restypes)}
atom_order = {"N": 0, "CA": 1, "C": 2, "CB": 3}
restype_name_to_atom14_names = {
    rn: (["N", "CA", "C", "CB"] + [""] * 10) for rn in (list(restype_1to3.values()) + ["UNK"])
}
residue_atom_renaming_swaps = {}
""",
    "alphafold/model/__init__.py": "",
    "alphafold/model/quat_affine.py": "",
    "alphafold/model/r3.py": """
import types
import numpy as np

def rigids_from_tensor_flat12(x):
    arr = np.asarray(x, dtype=np.float64)
    return types.SimpleNamespace(trans=arr[..., 9:12], raw=arr)

def vecs_from_tensor(x):
    return np.asarray(x, dtype=np.float64)
""",
    "alphafold/model/all_atom.py": """
import numpy as np

RENAMING_MATRICES = np.broadcast_to(np.eye(14, dtype=np.float64), (21, 14, 14)).copy()

def atom37_to_frames(aatype, pos37, mask37):
    L = len(aatype)
    return {
        "rigidgroups_gt_frames": np.zeros((L, 8, 12), dtype=np.float64),
        "rigidgroups_alt_gt_frames": np.zeros((L, 8, 12), dtype=np.float64),
        "rigidgroups_gt_exists": np.zeros((L, 8), dtype=np.float64),
    }

def atom37_to_torsion_angles(aatype, pos37, mask37):
    L = aatype.shape[1]
    return {
        "torsion_angles_sin_cos": np.zeros((1, L, 7, 2), dtype=np.float64),
        "torsion_angles_mask": np.zeros((1, L, 7), dtype=np.float64),
    }

def atom37_to_atom14(x, batch):
    arr = np.asarray(x, dtype=np.float64)
    L = arr.shape[0]
    if arr.ndim == 3:
        return np.zeros((L, 14, 3), dtype=np.float64)
    return np.zeros((L, 14), dtype=np.float64)

def atom14_to_atom37(x, batch):
    L = np.asarray(x).shape[0]
    return np.zeros((L, 37, 3), dtype=np.float64)

def frame_aligned_point_error(*_args, **_kwargs):
    return 0.0
""",
    "alphafold/model/folding.py": """
import numpy as np

def compute_renamed_ground_truth(batch, pos14):
    L = np.asarray(pos14).shape[0]
    return {"alt_naming_is_better": np.zeros((L,), dtype=np.float64)}

def sidechain_loss(batch, value, cfg):
    return {"loss": 0.0}

def supervised_chi_loss(ret, batch, value, cfg):
    ret["chi_loss"] = 0.0
    ret["angle_norm_loss"] = 0.0

def find_structural_violations(batch, pos14, cfg):
    return {}

def structural_violation_loss(ret, batch, value, cfg):
    return None
""",
    "alphafold/model/modules.py": """
class _ZeroHead:
    def __init__(self, *_a, **_kw):
        pass
    def loss(self, *_a, **_kw):
        return {"loss": 0.0}

MaskedMsaHead = _ZeroHead
PredictedLDDTHead = _ZeroHead
ExperimentallyResolvedHead = _ZeroHead
PredictedAlignedErrorHead = _ZeroHead
DistogramHead = _ZeroHead
""",
}

BOLTZ2_STUBS = {
    "torch/__init__.py": """
import numpy as np

float32 = np.float32
float64 = np.float64
_default_dtype = np.float64

def set_default_dtype(dt):
    global _default_dtype
    _default_dtype = dt

class Tensor:
    def __init__(self, data, dtype=None):
        arr = data._arr if isinstance(data, Tensor) else np.asarray(data, dtype=dtype)
        self._arr = np.array(arr, dtype=dtype if dtype is not None else arr.dtype, copy=True)
        self.grad = None

    def __getitem__(self, item):
        return Tensor(self._arr[item])

    def __gt__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr > o)

    def __float__(self):
        return float(self._arr)

    def sum(self, axis=None):
        return Tensor(np.sum(self._arr, axis=axis))

    def unsqueeze(self, axis):
        return Tensor(np.expand_dims(self._arr, axis=axis))

    def double(self):
        return Tensor(self._arr.astype(np.float64))

    def float(self):
        return Tensor(self._arr.astype(np.float32))

    def long(self):
        return Tensor(self._arr.astype(np.int64))

    def bool(self):
        return Tensor(self._arr.astype(bool))

    def is_floating_point(self):
        return self._arr.dtype.kind == "f"

    def clone(self):
        return Tensor(self._arr.copy())

    def requires_grad_(self, _flag=True):
        return self

    def backward(self):
        pass

    def __array__(self, dtype=None):
        return np.asarray(self._arr, dtype=dtype)

def tensor(data, dtype=None):
    return Tensor(data, dtype=dtype)

def ones(*shape):
    return Tensor(np.ones(shape, dtype=_default_dtype))

def linspace(a, b, n):
    return Tensor(np.linspace(a, b, n, dtype=_default_dtype))

def cdist(a, b):
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa[:, None, :] - bb[None, :, :]
    return Tensor(np.sqrt(np.sum(diff * diff, axis=-1)))

class _Functional:
    @staticmethod
    def one_hot(idx, num_classes):
        arr = np.asarray(idx, dtype=np.int64)
        out = np.zeros(arr.shape + (num_classes,), dtype=np.int64)
        out[tuple(np.indices(arr.shape)) + (arr,)] = 1
        return Tensor(out)

class _Module:
    def __init__(self):
        pass
    def register_buffer(self, name, val, persistent=False):
        setattr(self, name, val)

class nn:
    Module = _Module
    functional = _Functional

class autograd:
    @staticmethod
    def grad(_term, inputs, retain_graph=False):
        arr = np.asarray(inputs, dtype=np.float64)
        return (Tensor(np.zeros_like(arr)),)
""",
    "boltz/__init__.py": "",
    "boltz/data/__init__.py": "",
    "boltz/data/const.py": """
chain_type_ids = {"PROTEIN": 0, "DNA": 1, "RNA": 2, "NONPOLYMER": 3}
res_to_disto_atom = {"ALA": "CA"}
res_to_center_atom = {"ALA": "CA"}
""",
    "boltz/data/feature/__init__.py": "",
    "boltz/data/feature/featurizerv2.py": """
def compute_frames_nonpolymer(_data, _xgt, _gm, _token_of, frame_data, frame_mask):
    return frame_data, frame_mask
""",
    "boltz/model/__init__.py": "",
    "boltz/model/modules/__init__.py": "",
    "boltz/model/modules/diffusionv2.py": """
import numpy as np
import torch

class AtomDiffusion(torch.nn.Module):
    def loss_weight(self, _sigma):
        return 1.0

    def compute_loss(self, _feats, pred, **_kw):
        xp = pred["denoised_atom_coords"]
        xp.grad = torch.tensor(np.zeros_like(np.asarray(xp, dtype=np.float64)))
        return {
            "loss": torch.tensor(0.0),
            "loss_breakdown": {"mse_loss": 0.0, "smooth_lddt_loss": 0.0},
        }
""",
    "boltz/model/loss/__init__.py": "",
    "boltz/model/loss/distogramv2.py": """
import numpy as np
import torch

def distogram_loss(pred, _feats):
    lg = pred["pdistogram"]
    lg.grad = torch.tensor(np.zeros_like(np.asarray(lg, dtype=np.float64)))
    return torch.tensor(0.0), {}
""",
    "boltz/model/loss/confidencev2.py": """
import torch

def confidence_loss(*_args, **_kwargs):
    return {
        "loss": torch.tensor(0.0),
        "loss_breakdown": {
            "plddt_loss": torch.tensor(0.0),
            "pde_loss": torch.tensor(0.0),
            "pae_loss": torch.tensor(0.0),
            "resolved_loss": torch.tensor(0.0),
        },
    }
""",
    "boltz/model/loss/bfactor.py": """
import numpy as np
import torch

def bfactor_loss_fn(pred, _feats):
    lb = pred["pbfactor"]
    lb.grad = torch.tensor(np.zeros_like(np.asarray(lb, dtype=np.float64)))
    return torch.tensor(0.0)
""",
}


def _install_stubs(root, files):
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8", newline="\n")


def _write_f64(path, data):
    np.asarray(data, dtype=np.float64).tofile(path)


class AF2LossOracleGuardsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.stubs = self.root / "stubs"
        _install_stubs(self.stubs, AF2_STUBS)

    def _make_case(self, values_data, overrides=None):
        case = self.root / "case"
        if case.exists():
            for child in case.iterdir():
                child.unlink()
        case.mkdir(parents=True, exist_ok=True)
        L, NL, S = 2, 1, 1
        files = {
            "meta": [L, NL, S, 1.5, 1.0],
            "aatype": [0, 0],
            "residue_index": [0, 1],
            "pos37": np.zeros((L, 37, 3)),
            "mask37": np.ones((L, 37)),
            "true_msa": np.zeros((S, L)),
            "bert_mask": np.ones((S, L)),
            "t_gt_frames": np.zeros((L, 8, 12)),
            "t_alt_frames": np.zeros((L, 8, 12)),
            "t_frame_exists": np.zeros((L, 8)),
            "t_pos14": np.zeros((L, 14, 3)),
            "t_alt_pos14": np.zeros((L, 14, 3)),
            "t_exists14": np.zeros((L, 14)),
            "t_alt_exists14": np.zeros((L, 14)),
            "t_chi": np.zeros((L, 4, 2)),
            "t_chi_mask": np.zeros((L, 4)),
            "t_pseudo_beta": np.zeros((L, 3)),
            "t_pseudo_beta_mask": np.ones((L,)),
            "traj": np.zeros((NL, L, 12)),
            "sc_frames": np.zeros((L, 8, 12)),
            "pos14": np.zeros((L, 14, 3)),
            "angles": np.zeros((NL, L, 7, 2)),
            "unnorm": np.zeros((NL, L, 7, 2)),
            "distogram": np.zeros((L, L, 64)),
            "masked_msa": np.zeros((S, L, 23)),
            "plddt": np.zeros((L, 50)),
            "resolved": np.zeros((L, 37)),
            "pae": np.zeros((L, L, 64)),
            "t_alt_better": np.zeros((L,)),
            "values": values_data,
            "g_traj": np.zeros((NL, L, 12)),
            "g_sc_frames": np.zeros((L, 8, 12)),
            "g_pos14": np.zeros((L, 14, 3)),
            "g_angles": np.zeros((NL, L, 7, 2)),
            "g_unnorm": np.zeros((NL, L, 7, 2)),
            "g_distogram": np.zeros((L, L, 64)),
            "g_masked_msa": np.zeros((S, L, 23)),
            "g_plddt": np.zeros((L, 50)),
            "g_resolved": np.zeros((L, 37)),
            "g_pae": np.zeros((L, L, 64)),
        }
        if overrides:
            files.update(overrides)
        for name, arr in files.items():
            _write_f64(case / f"{name}.bin", arr)
        return case

    def _run_oracle(self, case, script_path=None):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(self.stubs)
        target = str(script_path if script_path is not None else (GRAD_DIR / "af2_loss_oracle.py"))
        return subprocess.run(
            [sys.executable, target, str(case)],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_empty_values_record_fails(self):
        case = self._make_case(np.zeros((0,), dtype=np.float64))
        r = self._run_oracle(case)
        self.assertNotEqual(r.returncode, 0, f"empty values.bin must fail: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("SOME DIFFER", r.stdout)
        self.assertNotIn("ALL HELD", r.stdout)

    def test_one_short_values_record_fails(self):
        case = self._make_case(np.zeros((12,), dtype=np.float64))
        r = self._run_oracle(case)
        self.assertNotEqual(r.returncode, 0, f"one-short values.bin (12/13) must fail: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("SOME DIFFER", r.stdout)
        self.assertNotIn("ALL HELD", r.stdout)

    def test_extra_long_values_record_fails(self):
        case = self._make_case(np.zeros((14,), dtype=np.float64))
        r = self._run_oracle(case)
        self.assertNotEqual(r.returncode, 0, f"extra-long values.bin (14/13) must fail: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("SOME DIFFER", r.stdout)
        self.assertNotIn("ALL HELD", r.stdout)

    def test_valid_plus_one_trailing_byte_values_record_fails(self):
        case = self._make_case(np.zeros((13,), dtype=np.float64))
        with (case / "values.bin").open("ab") as fh:
            fh.write(b"\x00")
        r = self._run_oracle(case)
        self.assertNotEqual(r.returncode, 0, f"13 doubles + 1 trailing byte must fail: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("BAD size", r.stdout)
        self.assertIn("SOME DIFFER", r.stdout)
        self.assertNotIn("ALL HELD", r.stdout)

    def test_truncated_single_element_dump_does_not_broadcast_pass(self):
        case = self._make_case(np.zeros((13,), dtype=np.float64), overrides={"t_frame_exists": np.zeros((1,))})
        r = self._run_oracle(case)
        self.assertNotEqual(r.returncode, 0, f"truncated 1-element dump must not broadcast-PASS: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("BAD size", r.stdout)
        self.assertIn("SOME DIFFER", r.stdout)

    def test_normal_successful_path_passes(self):
        case = self._make_case(np.zeros((13,), dtype=np.float64))
        r = self._run_oracle(case)
        self.assertEqual(r.returncode, 0, f"normal AF2 case failed: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("ALL HELD", r.stdout)


class Boltz2LossOracleGuardsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.stubs = self.root / "stubs"
        _install_stubs(self.stubs, BOLTZ2_STUBS)

    def _make_case(self, gpl_off=0.0, grs_off=0.0):
        case = self.root / "case"
        if case.exists():
            for child in case.iterdir():
                child.unlink()
        case.mkdir(parents=True, exist_ok=True)
        n, dense = 2, 2
        # 2 tokens, 2 slots/token, only slot 0 exists -> live has 2 atoms, named "CA"
        vals = np.zeros((12,), dtype=np.float64)
        vals[9] = 1.0
        vals[10] = n
        vals[11] = dense
        exists = np.array([1, 0, 1, 0], dtype=np.float64)
        names = np.zeros((n * dense, 4), dtype=np.float64)
        for slot in (0, 2):
            names[slot, 0] = ord("C") - 32
            names[slot, 1] = ord("A") - 32
        tok = np.zeros((n, 6), dtype=np.float64)
        # is_dna=0, is_rna=0, is_lig=0, is_mod=0, asym=0, aatype=0 (ALA)
        sel = np.array(
            [
                [0, 0, 0, 0, 0, 0],
                [2, 2, 2, 2, 2, 0],
            ],
            dtype=np.float64,
        )
        gpl = np.zeros((n, dense, 50), dtype=np.float64)
        grs = np.zeros((n, dense, 2), dtype=np.float64)
        gpl[0, 1, 0] = gpl_off
        grs[0, 1, 0] = grs_off

        files = {
            "values": vals,
            "exists": exists,
            "x": np.zeros((n * dense, 3)),
            "xt": np.zeros((n * dense, 3)),
            "gm": np.ones((n * dense,)),
            "bf": np.zeros((n * dense,)),
            "tok": tok,
            "names": names,
            "sel": sel,
            "dx": np.zeros((n * dense, 3)),
            "lDg": np.zeros((n, n, 64)),
            "gDg": np.zeros((n, n, 64)),
            "lPl": np.zeros((n, dense, 50)),
            "gPl": gpl,
            "lPde": np.zeros((n, n, 64)),
            "gPde": np.zeros((n, n, 64)),
            "lPae": np.zeros((n, n, 64)),
            "gPae": np.zeros((n, n, 64)),
            "lRs": np.zeros((n, dense, 2)),
            "gRs": grs,
            "lBf": np.zeros((n, 64)),
            "gBf": np.zeros((n, 64)),
        }
        for name, arr in files.items():
            _write_f64(case / f"{name}.bin", arr)
        return case

    def _run_oracle(self, case, optimize=False, script_path=None):
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{self.stubs}{os.pathsep}{GRAD_DIR}"
        cmd = [sys.executable]
        if optimize:
            cmd.append("-O")
        cmd.extend([str(script_path if script_path is not None else (GRAD_DIR / "boltz2_loss_oracle.py")), str(case)])
        return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)

    def test_off_slot_nonzero_gradient_fails_under_python_O(self):
        for field, kwargs in (("gPl", {"gpl_off": 1e-9}), ("gRs", {"grs_off": 1.0})):
            for opt in (False, True):
                with self.subTest(field=field, optimize=opt):
                    case = self._make_case(**kwargs)
                    r = self._run_oracle(case, optimize=opt)
                    self.assertNotEqual(r.returncode, 0, f"{field} off-slot grad (opt={opt}) must fail: stdout={r.stdout!r} stderr={r.stderr!r}")
                    self.assertIn("FAIL", r.stdout)
                    self.assertNotIn("PASS", r.stdout)

    def test_off_slot_nan_gradient_fails_under_python_O(self):
        case = self._make_case(gpl_off=float("nan"))
        r = self._run_oracle(case, optimize=True)
        self.assertNotEqual(r.returncode, 0, f"NaN off-slot grad under -O must fail: stdout={r.stdout!r} stderr={r.stderr!r}")
        self.assertIn("FAIL", r.stdout)
        self.assertNotIn("PASS", r.stdout)

    def test_normal_successful_path_passes_under_python_O(self):
        for opt in (False, True):
            with self.subTest(optimize=opt):
                case = self._make_case()
                r = self._run_oracle(case, optimize=opt)
                self.assertEqual(r.returncode, 0, f"normal boltz2 case (opt={opt}) failed: stdout={r.stdout!r} stderr={r.stderr!r}")
                self.assertIn("PASS", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
