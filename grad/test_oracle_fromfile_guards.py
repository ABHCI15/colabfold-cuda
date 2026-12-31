#!/usr/bin/env python3
"""Pure-CPU regression tests ensuring all grad/ binary-record readers reject trailing/truncated bytes."""
import ast
import math
import os
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

GRAD_DIR = Path(__file__).resolve().parent
REPO_ROOT = GRAD_DIR.parent
if str(GRAD_DIR) not in sys.path:
    sys.path.insert(0, str(GRAD_DIR))

from test_loss_oracle_guards import AF2_STUBS, BOLTZ2_STUBS, _install_stubs
from test_perm_oracles_cli import (
    STUB_FILES as PERM_STUBS,
    add_boltz2_crop,
    add_protenix_case,
    write_boltz2_entry,
    write_protenix_entry,
)
from test_rf3_loss_reference_guards import _run_rf3_ref, _write_minimal_case, _write_sym_files

ALL_HARDENED_ORACLES = (
    "af2_loss_oracle.py",
    "af2sm_oracle.py",
    "boltz2_contact_oracle.py",
    "boltz2_crop_oracle.py",
    "boltz2_loss_oracle.py",
    "boltz2_sym_oracle.py",
    "of3_loss_oracle.py",
    "of3_loss_reference.py",
    "protenix_crop_oracle.py",
    "protenix_loss_reference.py",
    "protenix_perm_oracle.py",
    "rf3_loss_reference.py",
)


def _write_f64(path, data):
    np.asarray(data, dtype=np.float64).tofile(path)


def _append_trailing_byte(path, extra=b"\x00"):
    with open(path, "ab") as fh:
        fh.write(extra)
    return os.path.getsize(path)


def _run_script(script_name, args, stubs_dirs, cwd=REPO_ROOT):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    # Deliberately omit GRAD_DIR from PYTHONPATH so standalone invocation is verified.
    if isinstance(stubs_dirs, (str, Path)):
        stubs_dirs = [stubs_dirs]
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in stubs_dirs)
    target = str(Path(script_name) if cwd == GRAD_DIR else (GRAD_DIR / script_name))
    return subprocess.run(
        [sys.executable, target, *[str(a) for a in args]],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


AF2SM_STUBS = {
    "jax/__init__.py": """
import numpy as np

class _Config:
    def update(self, _k, _v):
        pass

config = _Config()

class random:
    @staticmethod
    def PRNGKey(seed):
        return seed

class tree_util:
    @staticmethod
    def tree_map(fn, x):
        return fn(x)

def vjp(fn, params, single, pair):
    outs = fn(params, single, pair)
    def _vjp_fn(_cts):
        gp = {m: {k: np.zeros_like(v) for k, v in d.items()} for m, d in params.items()}
        return gp, np.zeros_like(single), np.zeros_like(pair)
    return outs, _vjp_fn
""",
    "jax/numpy.py": """
import numpy as np

float64 = np.float64

def asarray(x, dtype=None):
    return np.asarray(x, dtype=dtype)

def ones(shape):
    return np.ones(shape, dtype=np.float64)

def stack(xs, axis=0):
    return np.stack(xs, axis=axis)

def concatenate(xs, axis=-1):
    return np.concatenate(xs, axis=axis)
""",
    "haiku/__init__.py": """
class Module:
    def __init__(self, name=None):
        self.name = name

class _Transformed:
    def __init__(self, fn):
        self._fn = fn
    def apply(self, _p, _rng, *args):
        return self._fn(*args)

def transform(fn):
    return _Transformed(fn)
""",
    "alphafold/__init__.py": "",
    "alphafold/common/__init__.py": "",
    "alphafold/common/residue_constants.py": """
restypes = ["A"] + [f"X{i}" for i in range(19)]
restype_1to3 = {r: ("ALA" if r == "A" else r) for r in restypes}
restype_name_to_atom14_names = {
    rn: (["N", "CA", "C", "CB"] + [""] * 10) for rn in (list(restype_1to3.values()) + ["UNK"])
}
""",
    "alphafold/model/__init__.py": "",
    "alphafold/model/config.py": """
import types

def model_config(_name):
    sm = types.SimpleNamespace(
        position_scale=10.0,
        num_scalar_qk=16,
        num_head=12,
        num_point_qk=4,
        num_point_v=8,
    )
    gcfg = types.SimpleNamespace(deterministic=True)
    return types.SimpleNamespace(
        model=types.SimpleNamespace(
            heads=types.SimpleNamespace(structure_module=sm),
            global_config=gcfg,
        )
    )
""",
    "alphafold/model/folding.py": """
import numpy as np

def generate_affines(reprs, _batch, _sm_cfg, _gcfg, **_kw):
    L = reprs["single"].shape[0]
    N = 1
    return {
        "affine": np.zeros((N, L, 7), dtype=np.float64),
        "act": np.zeros((L, 384), dtype=np.float64),
        "sc": {
            "frames": np.zeros((N, L, 8, 12), dtype=np.float64),
            "atom_pos": np.zeros((N, L, 14, 3), dtype=np.float64),
            "unnormalized_angles_sin_cos": np.zeros((N, L, 7, 2), dtype=np.float64),
            "angles_sin_cos": np.zeros((N, L, 7, 2), dtype=np.float64),
        },
    }
""",
    "alphafold/model/prng.py": """
class SafeKey:
    def __init__(self, key):
        self.key = key
""",
    "alphafold/model/quat_affine.py": """
import types
import numpy as np

class QuatAffine:
    @staticmethod
    def from_tensor(arr):
        N, L = arr.shape[:2]
        eye = [[np.zeros((N, L), dtype=np.float64) for _ in range(3)] for _ in range(3)]
        trans = [np.zeros((N, L), dtype=np.float64) for _ in range(3)]
        return types.SimpleNamespace(rotation=eye, translation=trans)
""",
    "alphafold/model/r3.py": """
def rigids_to_tensor_flat12(x):
    return x

def vecs_to_tensor(x):
    return x
""",
}

BOLTZ2_CONTACT_STUBS_CP = {
    "torch/__init__.py": """
import numpy as np

float32 = np.float32
float64 = np.float64
long = np.int64

class Tensor:
    def __init__(self, data, dtype=None):
        arr = data._arr if isinstance(data, Tensor) else np.asarray(data, dtype=dtype)
        self._arr = np.array(arr, dtype=dtype if dtype is not None else arr.dtype, copy=True)

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    def argmax(self, axis=-1):
        return Tensor(np.argmax(self._arr, axis=axis))

    def sum(self, axis=None):
        return Tensor(np.sum(self._arr, axis=axis))

    def __gt__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr > o)

    def __add__(self, other):
        o = other._arr if isinstance(other, Tensor) else other
        return Tensor(self._arr + o)

    def __getitem__(self, item):
        return Tensor(self._arr[item])

    def __setitem__(self, item, val):
        v = val._arr if isinstance(val, Tensor) else val
        self._arr[item] = v

    def float(self):
        return Tensor(self._arr.astype(np.float32))

    def double(self):
        return Tensor(self._arr.astype(np.float64))

    def to(self, dt):
        return Tensor(self._arr.astype(dt))

    def ravel(self):
        return Tensor(self._arr.ravel())

    def numpy(self):
        return self._arr

    def tolist(self):
        return self._arr.tolist()

    def __array__(self, dtype=None):
        return np.asarray(self._arr, dtype=dtype)

def zeros(*shape, dtype=np.float64):
    if len(shape) == 1 and isinstance(shape[0], tuple):
        shape = shape[0]
    return Tensor(np.zeros(shape, dtype=dtype))

def full(shape, val):
    return Tensor(np.full(shape, val, dtype=np.int64))

def where(cond, a, b):
    return Tensor(np.where(np.asarray(cond), np.asarray(a), np.asarray(b)))

def bincount(x, minlength=0):
    return Tensor(np.bincount(np.asarray(x, dtype=np.int64), minlength=minlength))

def load(_path, **_kw):
    keys = [
        "encoding_unspecified",
        "encoding_unselected",
        "encoder.weight",
        "encoder.bias",
        "fourier_embedding.proj.weight",
        "fourier_embedding.proj.bias",
    ]
    return {"state_dict": {f"contact_conditioning.{k}": zeros((1,), dtype=np.float32) for k in keys}}

class _NoGrad:
    def __enter__(self):
        return None
    def __exit__(self, *_a):
        return False

def no_grad():
    return _NoGrad()

class _Functional:
    @staticmethod
    def one_hot(idx, num_classes):
        arr = np.asarray(idx, dtype=np.int64)
        out = np.zeros(arr.shape + (num_classes,), dtype=np.int64)
        out[tuple(np.indices(arr.shape)) + (arr,)] = 1
        return Tensor(out)

class nn:
    functional = _Functional
""",
    "boltz/__init__.py": "",
    "boltz/data/__init__.py": "",
    "boltz/data/const.py": """
contact_conditioning_info = {"UNSPECIFIED": 0}
""",
    "boltz/data/types.py": """
import numpy as np

TokenV2 = np.dtype([
    ("token_idx", np.int64),
    ("asym_id", np.int64),
    ("res_idx", np.int64),
    ("mol_type", np.int64),
    ("resolved_mask", bool),
    ("atom_idx", np.int64),
    ("atom_num", np.int64),
])
Chain = np.dtype([("asym_id", np.int64), ("res_num", np.int64)])
Connection = np.dtype([("a", np.int64)])
TokenBondV2 = np.dtype([("a", np.int64)])
""",
    "boltz/data/feature/__init__.py": "",
    "boltz/data/feature/featurizerv2_train.py": """
import numpy as np
import torch

def process_token_features(inp, _rec, **_kw):
    n = len(inp.tokens)
    oh = np.zeros((n, n, 5), dtype=np.float64)
    oh[:, :, 0] = 1.0
    if n >= 2:
        oh[0, 1, 0] = 0.0
        oh[0, 1, 1] = 1.0
    return {
        "contact_conditioning": torch.Tensor(oh),
        "contact_threshold": torch.zeros((n, n), dtype=np.float64),
    }
""",
}

BOLTZ2_CONTACT_STUBS_PIP = {
    "boltz/__init__.py": "",
    "boltz/model/__init__.py": "",
    "boltz/model/modules/__init__.py": "",
    "boltz/model/modules/trunkv2.py": """
import numpy as np
import torch

class ContactConditioning:
    def __init__(self, **_kw):
        self._dt = np.float64
    def load_state_dict(self, _sd):
        pass
    def to(self, dt):
        self._dt = dt
        return self
    def __call__(self, inp):
        n = inp["contact_conditioning"].shape[1]
        return torch.zeros((1, n, n, 4), dtype=self._dt)
""",
}

BOLTZ2_CROP_STUBS = {
    "boltz/__init__.py": "",
    "boltz/data/__init__.py": "",
    "boltz/data/types.py": """
import numpy as np

Chain = np.dtype([("asym_id", np.int64), ("atom_num", np.int64)])
Interface = np.dtype([("chain_1", np.int64), ("chain_2", np.int64)])
TokenV2 = np.dtype([
    ("token_idx", np.int64),
    ("asym_id", np.int64),
    ("res_idx", np.int64),
    ("center_coords", np.float32, 3),
    ("resolved_mask", bool),
    ("atom_num", np.int64),
])
""",
    "boltz/data/crop/__init__.py": "",
    "boltz/data/crop/boltz.py": """
import types

class BoltzCropper:
    def __init__(self, **_kw):
        pass
    def crop(self, data, **_kw):
        return types.SimpleNamespace(tokens=data.tokens)
""",
    "cp/scripts/process/mmcif.py": """
def compute_interfaces(_atom_data, _chains):
    return [(0, 1)]
""",
}

OF3_ORACLE_STUBS = {
    "torch/__init__.py": """
import numpy as np

float32 = np.float32
float64 = np.float64
long = np.int64
_default_dtype = np.float64
_grad_tensors = []

def set_default_dtype(dt):
    global _default_dtype
    _default_dtype = dt

def _as_np(x):
    return x._arr if isinstance(x, Tensor) else np.asarray(x)

class Tensor:
    __array_ufunc__ = None

    def __init__(self, data, dtype=None, requires_grad=False):
        arr = _as_np(data)
        self._arr = np.array(arr, dtype=dtype if dtype is not None else arr.dtype, copy=True)
        self.requires_grad = requires_grad
        self.grad = None
        if requires_grad:
            _grad_tensors.append(self)

    @property
    def shape(self):
        return self._arr.shape

    def clone(self):
        return Tensor(self._arr.copy())

    def detach(self):
        return Tensor(self._arr.copy())

    def requires_grad_(self, flag=True):
        self.requires_grad = flag
        if flag:
            _grad_tensors.append(self)
        return self

    def backward(self):
        for t in _grad_tensors:
            if t.grad is None:
                t.grad = Tensor(np.zeros_like(t._arr, dtype=np.float64))

    def numpy(self):
        return self._arr

    def item(self):
        return float(self._arr.reshape(-1)[0])

    def bool(self):
        return Tensor(self._arr.astype(bool))

    def long(self):
        return Tensor(self._arr.astype(np.int64))

    def int(self):
        return Tensor(self._arr.astype(np.int64))

    def double(self):
        return Tensor(self._arr.astype(np.float64))

    def float(self):
        return Tensor(self._arr.astype(np.float32))

    @property
    def T(self):
        return Tensor(self._arr.T)

    def sum(self, axis=None, keepdim=False):
        return Tensor(np.sum(self._arr, axis=axis, keepdims=keepdim))

    def __len__(self):
        return len(self._arr)

    def __getitem__(self, idx):
        if isinstance(idx, Tensor):
            idx = idx._arr
        elif isinstance(idx, tuple):
            idx = tuple(p._arr if isinstance(p, Tensor) else p for p in idx)
        return Tensor(self._arr[idx])

    def __setitem__(self, idx, val):
        if isinstance(idx, Tensor):
            idx = idx._arr
        self._arr[idx] = _as_np(val)

    def __add__(self, o): return Tensor(self._arr + _as_np(o))
    def __radd__(self, o): return Tensor(_as_np(o) + self._arr)
    def __sub__(self, o): return Tensor(self._arr - _as_np(o))
    def __rsub__(self, o): return Tensor(_as_np(o) - self._arr)
    def __mul__(self, o): return Tensor(self._arr * _as_np(o))
    def __rmul__(self, o): return Tensor(_as_np(o) * self._arr)
    def __truediv__(self, o): return Tensor(self._arr / _as_np(o))
    def __rtruediv__(self, o): return Tensor(_as_np(o) / self._arr)
    def __pow__(self, o): return Tensor(self._arr ** _as_np(o))
    def __matmul__(self, o): return Tensor(self._arr @ _as_np(o))
    def __neg__(self): return Tensor(-self._arr)
    def __eq__(self, o): return Tensor(self._arr == _as_np(o))
    def __lt__(self, o): return Tensor(self._arr < _as_np(o))
    def __gt__(self, o): return Tensor(self._arr > _as_np(o))
    def __and__(self, o): return Tensor(self._arr & _as_np(o))
    def __index__(self): return int(self._arr.reshape(-1)[0])
    def __bool__(self): return bool(self._arr.reshape(-1)[0])
    def __array__(self, dtype=None): return np.asarray(self._arr, dtype=dtype)

def tensor(data, dtype=None, requires_grad=False):
    return Tensor(data, dtype=dtype, requires_grad=requires_grad)

def zeros(*shape, dtype=None):
    if len(shape) == 1 and isinstance(shape[0], tuple):
        shape = shape[0]
    return Tensor(np.zeros(shape, dtype=dtype or _default_dtype))

def ones(*shape, dtype=None):
    if len(shape) == 1 and isinstance(shape[0], tuple):
        shape = shape[0]
    return Tensor(np.ones(shape, dtype=dtype or _default_dtype))

def ones_like(x):
    return Tensor(np.ones_like(_as_np(x)))

def full_like(x, val):
    return Tensor(np.full_like(_as_np(x), val))

def eye(n):
    return Tensor(np.eye(n, dtype=_default_dtype))

def arange(n):
    return Tensor(np.arange(n, dtype=np.int64))

def where(c, a, b):
    return Tensor(np.where(_as_np(c), _as_np(a), _as_np(b)))

def sum(x, dim=None, dtype=None):
    arr = _as_np(x)
    if dtype is not None:
        arr = arr.astype(dtype)
    return Tensor(np.sum(arr, axis=dim))

def sqrt(x):
    return Tensor(np.sqrt(_as_np(x)))

def abs(x):
    return Tensor(np.abs(_as_np(x)))

def sigmoid(x):
    v = _as_np(x)
    return Tensor(1.0 / (1.0 + np.exp(-v)))

def sign(x):
    return Tensor(np.sign(_as_np(x)))

def stack(xs, dim=0):
    return Tensor(np.stack([_as_np(x) for x in xs], axis=dim))

def einsum(eq, a, b):
    return Tensor(np.einsum(eq, _as_np(a), _as_np(b)))

def argmin(x, dim=-1):
    return Tensor(np.argmin(_as_np(x), axis=dim))

def log_softmax(x, dim=-1):
    arr = _as_np(x).astype(np.float64)
    m = np.max(arr, axis=dim, keepdims=True)
    shifted = arr - m
    return Tensor(shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True)))

def topk(x, k, dim=-1, largest=True):
    arr = _as_np(x)
    order = np.argsort(-arr if largest else arr, axis=dim)
    idx = np.take(order, np.arange(k), axis=dim)
    vals = np.take_along_axis(arr, idx, axis=dim)
    return Tensor(vals), Tensor(idx)

class linalg:
    @staticmethod
    def svd(H):
        U, S, V = np.linalg.svd(_as_np(H))
        return Tensor(U), Tensor(S), Tensor(V)

    @staticmethod
    def det(M):
        return Tensor(np.linalg.det(_as_np(M)))

class _Functional:
    @staticmethod
    def one_hot(idx, num_classes):
        arr = _as_np(idx).astype(np.int64)
        out = np.zeros(arr.shape + (num_classes,), dtype=np.int64)
        out[tuple(np.indices(arr.shape)) + (arr,)] = 1
        return Tensor(out)

class nn:
    functional = _Functional
""",
}

OF3_REF_STUBS = {
    "torch/__init__.py": """
import numpy as np

float64 = np.float64
_grad_tensors = []

def set_default_dtype(_dt):
    pass

class Tensor:
    __array_ufunc__ = None

    def __init__(self, data, requires_grad=False):
        arr = data._arr if isinstance(data, Tensor) else np.asarray(data, dtype=np.float64)
        self._arr = np.array(arr, dtype=np.float64, copy=True)
        self.requires_grad = requires_grad
        self.grad = None
        if requires_grad:
            _grad_tensors.append(self)

    def clone(self):
        return Tensor(self._arr.copy())

    def requires_grad_(self, flag=True):
        self.requires_grad = flag
        if flag:
            _grad_tensors.append(self)
        return self

    def backward(self):
        for t in _grad_tensors:
            if t.grad is None:
                t.grad = Tensor(np.zeros_like(t._arr, dtype=np.float64))

    def item(self):
        return float(self._arr.reshape(-1)[0])

    def numpy(self):
        return self._arr

    def __getitem__(self, idx):
        return Tensor(self._arr[idx])

    def __add__(self, o):
        return Tensor(self._arr + (o._arr if isinstance(o, Tensor) else o))

    def __mul__(self, o):
        return Tensor(self._arr * (o._arr if isinstance(o, Tensor) else o))

    def __rmul__(self, o):
        return Tensor((o._arr if isinstance(o, Tensor) else o) * self._arr)

def tensor(data, requires_grad=False):
    return Tensor(data, requires_grad=requires_grad)

def ones(*shape):
    return Tensor(np.ones(shape, dtype=np.float64))
""",
    "openfold3/__init__.py": "",
    "openfold3/core/__init__.py": "",
    "openfold3/core/data/__init__.py": "",
    "openfold3/core/data/resources/__init__.py": "",
    "openfold3/core/data/resources/residues.py": """
STANDARD_RESIDUES_WITH_GAP_3 = ["ALA", "UNK"] + [f"R{i}" for i in range(30)]
""",
    "openfold3/core/data/resources/token_atom_constants.py": """
TOKEN_NAME_TO_ATOM_NAMES = {"ALA": ["CA"]}
""",
    "openfold3/core/loss/__init__.py": "",
    "openfold3/core/loss/diffusion.py": """
import numpy as np
import torch

def mse_loss(x, **_kw):
    x.grad = torch.tensor(np.zeros_like(x.numpy()[0]))
    return [torch.tensor([0.0])]

def bond_loss(x, **_kw):
    return [torch.tensor([0.0])]

def smooth_lddt_loss(x, **_kw):
    return [torch.tensor([0.0])]
""",
    "openfold3/core/loss/distogram.py": """
import numpy as np
import torch

def all_atom_distogram_loss(logits, **_kw):
    logits.grad = torch.tensor(np.zeros_like(logits.numpy()[0]))
    return torch.tensor([0.0]), {}
""",
    "openfold3/core/loss/confidence.py": """
import numpy as np
import torch

def _zero(logits, **_kw):
    logits.grad = torch.tensor(np.zeros_like(logits.numpy()[0]))
    return [torch.tensor([0.0])]

all_atom_plddt_loss = _zero
pde_loss = _zero
pae_loss = _zero
all_atom_experimentally_resolved_loss = _zero
""",
}

PROTENIX_CROP_STUBS = {
    "biotite/__init__.py": "",
    "biotite/structure/__init__.py": """
import numpy as np

class AtomArray:
    def __init__(self, n):
        self.coord = np.zeros((n, 3), dtype=np.float32)
        self._ann = {}
    def set_annotation(self, k, v):
        self._ann[k] = v
""",
    "torch/__init__.py": """
import random

class _Val:
    def __init__(self, v):
        self._v = v
    def item(self):
        return self._v

def manual_seed(seed):
    random.seed(seed)

def randint(lo, hi, _shape):
    return _Val(random.randrange(int(lo), int(hi)))

def randperm(m):
    return list(range(int(m)))
""",
    "protenix/__init__.py": "",
    "protenix/data/__init__.py": "",
    "protenix/data/tokenizer.py": """
class Token:
    def __init__(self, idx, atom_indices, centre_atom_index):
        self.idx = idx
        self.atom_indices = atom_indices
        self.centre_atom_index = centre_atom_index

class TokenArray:
    def __init__(self, tokens):
        self.tokens = tokens
""",
    "protenix/utils/__init__.py": "",
    "protenix/utils/cropping.py": """
import random
import torch

class CropData:
    def __init__(self, token_array, **_kw):
        self._n = len(token_array.tokens)
    def random_crop_method(self):
        return random.choices(["contiguous", "spatial"], k=1)[0]
    def get_crop_indices(self, crop_method):
        return list(range(self._n)), None
""",
}

PROTENIX_REF_STUBS = {
    "biotite/__init__.py": "",
    "biotite/structure/__init__.py": """
class AtomArray:
    def __init__(self, n):
        self._n = n
        self._ann = {}
    def set_annotation(self, k, v):
        self._ann[k] = v
        setattr(self, k, v)
""",
    "torch/__init__.py": """
import numpy as np

float64 = np.float64
_grad_tensors = []

def set_default_dtype(_dt):
    pass

class Tensor:
    def __init__(self, data, requires_grad=False):
        arr = data._arr if isinstance(data, Tensor) else np.asarray(data)
        self._arr = np.array(arr, copy=True)
        self.requires_grad = requires_grad
        self.grad = None
        if requires_grad:
            _grad_tensors.append(self)

    def clone(self):
        return Tensor(self._arr.copy())

    def requires_grad_(self, flag=True):
        self.requires_grad = flag
        if flag:
            _grad_tensors.append(self)
        return self

    def backward(self):
        for t in _grad_tensors:
            if t.grad is None:
                t.grad = Tensor(np.zeros_like(t._arr, dtype=np.float64))

    def sum(self):
        return Tensor(np.sum(self._arr))

    def bool(self):
        return Tensor(self._arr.astype(bool))

    def item(self):
        return float(self._arr.reshape(-1)[0])

    def numpy(self):
        return self._arr

    def __int__(self):
        return int(self._arr.reshape(-1)[0])

    def __getitem__(self, idx):
        return Tensor(self._arr[idx])

    def __setitem__(self, idx, val):
        self._arr[idx] = val._arr if isinstance(val, Tensor) else val

    def __add__(self, o):
        return Tensor(self._arr + (o._arr if isinstance(o, Tensor) else o))

    def __rsub__(self, o):
        return Tensor((o._arr if isinstance(o, Tensor) else o) - self._arr)

    def __mul__(self, o):
        return Tensor(self._arr * (o._arr if isinstance(o, Tensor) else o))

    def __rmul__(self, o):
        return Tensor((o._arr if isinstance(o, Tensor) else o) * self._arr)

def tensor(data, requires_grad=False):
    return Tensor(data, requires_grad=requires_grad)

def zeros(*shape):
    return Tensor(np.zeros(shape, dtype=np.float64))

def cdist(a, b):
    aa = a.numpy()
    bb = b.numpy()
    return Tensor(np.sqrt(np.sum((aa[:, None, :] - bb[None, :, :]) ** 2, axis=-1)))
""",
    "protenix/__init__.py": "",
    "protenix/data/__init__.py": "",
    "protenix/data/constants.py": """
STD_RESIDUES = {"ALA"}

def get_all_elems():
    return ["H", "He", "Li", "Be", "B", "C", "N", "O"]
""",
    "protenix/data/core/__init__.py": "",
    "protenix/data/core/parser.py": """
import numpy as np

class AddAtomArrayAnnot:
    @staticmethod
    def add_centre_atom_mask(arr):
        arr.set_annotation("centre_atom_mask", np.ones(arr._n, dtype=bool))
        return arr

    @staticmethod
    def add_distogram_rep_atom_mask(arr):
        arr.set_annotation("distogram_rep_atom_mask", np.ones(arr._n, dtype=bool))
        return arr

    @staticmethod
    def add_plddt_m_rep_atom_mask(arr):
        arr.set_annotation("plddt_m_rep_atom_mask", np.ones(arr._n, dtype=bool))
        return arr
""",
    "protenix/data/tokenizer.py": """
class _Tokens:
    def __init__(self, n):
        self._n = n
        self._ann = {"has_frame": [True] * n, "frame_atom_index": [[0, 0, 0]] * n}
    def __len__(self):
        return self._n
    def get_annotation(self, k):
        return self._ann[k]

class AtomArrayTokenizer:
    def __init__(self, arr):
        self._n = arr._n
    def get_token_array(self):
        return _Tokens(self._n)
""",
    "protenix/data/core/featurizer.py": """
class Featurizer:
    @staticmethod
    def get_token_frame(tokens, _arr, _ref_pos, _ref_mask):
        return tokens
""",
    "protenix/model/__init__.py": "",
    "protenix/model/loss.py": """
import torch

class _ZeroLoss:
    def __init__(self, **_kw):
        pass
    def __call__(self, **_kw):
        return torch.tensor([0.0])
    def dense_forward(self, **_kw):
        return torch.tensor([0.0])
    def sparse_forward(self, **_kw):
        return torch.tensor([0.0])

BondLoss = _ZeroLoss
DistogramLoss = _ZeroLoss
ExperimentallyResolvedLoss = _ZeroLoss
MSELoss = _ZeroLoss
PAELoss = _ZeroLoss
PDELoss = _ZeroLoss
PLDDTLoss = _ZeroLoss
SmoothLDDTLoss = _ZeroLoss

def compute_lddt_mask(**_kw):
    return torch.tensor([0.0])
""",
}


class ReadF64BinHelperTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_valid_files_including_empty(self):
        from _nan_guard import read_f64_bin

        empty = self.root / "empty.bin"
        _write_f64(empty, [])
        arr0 = read_f64_bin(empty, np)
        self.assertEqual(arr0.dtype, np.float64)
        self.assertEqual(len(arr0), 0)

        valid = self.root / "valid.bin"
        expected = np.array([1.25, -3.5, 0.0], dtype=np.float64)
        _write_f64(valid, expected)
        np.testing.assert_array_equal(read_f64_bin(valid, np), expected)
        # Also test default np_mod=None path.
        np.testing.assert_array_equal(read_f64_bin(str(valid)), expected)

    def test_trailing_and_truncated_bytes_1_through_7_raise_value_error(self):
        from _nan_guard import read_f64_bin

        for base_elems in (0, 3):
            for rem in range(1, 8):
                with self.subTest(base_elems=base_elems, rem=rem):
                    p = self.root / f"bad_{base_elems}_{rem}.bin"
                    _write_f64(p, np.arange(base_elems, dtype=np.float64))
                    nbytes = _append_trailing_byte(p, b"\xab" * rem)
                    with self.assertRaises(ValueError) as ctx:
                        read_f64_bin(p, np)
                    msg = str(ctx.exception)
                    self.assertIn(str(p), msg)
                    self.assertIn(f"{nbytes} B", msg)
                    self.assertIn("8 B", msg)

    def test_symlink_with_trailing_byte_fails(self):
        from _nan_guard import read_f64_bin

        target = self.root / "real.bin"
        _write_f64(target, [1.0, 2.0])
        nbytes = _append_trailing_byte(target, b"\x01")
        link = self.root / "link.bin"
        link.symlink_to(target)
        with self.assertRaises(ValueError) as ctx:
            read_f64_bin(link, np)
        msg = str(ctx.exception)
        self.assertIn(str(link), msg)
        self.assertIn(f"{nbytes} B", msg)
        self.assertIn("8 B", msg)

    def test_missing_file_raises_file_not_found(self):
        from _nan_guard import read_f64_bin

        missing = self.root / "does_not_exist.bin"
        with self.assertRaises(FileNotFoundError):
            read_f64_bin(missing, np)

    def test_short_read_mismatch_raises_value_error(self):
        from _nan_guard import read_f64_bin

        p = self.root / "short_read.bin"
        _write_f64(p, [1.0, 2.0, 3.0])
        fake_np = types.SimpleNamespace(
            float64=np.float64,
            fromfile=lambda _path, dtype=None: np.array([1.0], dtype=np.float64),
        )
        with self.assertRaises(ValueError) as ctx:
            read_f64_bin(p, fake_np)
        msg = str(ctx.exception)
        self.assertIn(str(p), msg)
        self.assertIn("24 B", msg)


class NoBareFromfileAuditTests(unittest.TestCase):
    def test_all_hardened_oracles_compile(self):
        for name in ALL_HARDENED_ORACLES:
            py_compile.compile(str(GRAD_DIR / name), doraise=True)

    def test_no_bare_fromfile_calls_in_grad_scripts(self):
        offenders = []
        for path in sorted(GRAD_DIR.glob("*.py")):
            if path.name == "_nan_guard.py" or path.name.startswith("test_"):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    if (isinstance(func, ast.Attribute) and func.attr == "fromfile") or (
                        isinstance(func, ast.Name) and func.id == "fromfile"
                    ):
                        offenders.append(f"{path.name}:{node.lineno}")
        self.assertEqual(offenders, [], f"Bare fromfile() calls bypass trailing-byte validation: {offenders}")


class AllOracleTrailingByteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _assert_trailing_byte_fails(self, proc, filename, bad_bytes, success_marker=None):
        self.assertNotEqual(
            proc.returncode,
            0,
            f"{filename} with trailing byte ({bad_bytes} B) silently succeeded!\n"
            f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}",
        )
        if success_marker is not None:
            self.assertNotIn(success_marker, proc.stdout)
        self.assertIn(filename, proc.stderr, f"stderr missing filename {filename!r}: {proc.stderr!r}")
        self.assertIn(f"{bad_bytes} B", proc.stderr, f"stderr missing byte size {bad_bytes} B: {proc.stderr!r}")
        self.assertIn("8 B", proc.stderr, f"stderr missing element size '8 B': {proc.stderr!r}")

    def test_af2_loss_oracle_non_values_records(self):
        stubs = self.root / "stubs_af2"
        _install_stubs(stubs, AF2_STUBS)
        L, NL, S = 2, 1, 1

        def build_case(dirname):
            case = self.root / dirname
            case.mkdir(parents=True, exist_ok=True)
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
                "values": np.zeros((13,)),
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
            for name, arr in files.items():
                _write_f64(case / f"{name}.bin", arr)
            return case

        ok_case = build_case("af2_ok")
        for cwd in (REPO_ROOT, GRAD_DIR):
            proc = _run_script("af2_loss_oracle.py", [ok_case], stubs, cwd=cwd)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("ALL HELD", proc.stdout)

        for target_file in ("t_gt_frames.bin", "g_traj.bin"):
            with self.subTest(target=target_file):
                bad_case = build_case(f"af2_bad_{target_file}")
                bad_bytes = _append_trailing_byte(bad_case / target_file)
                proc = _run_script("af2_loss_oracle.py", [bad_case], stubs)
                self._assert_trailing_byte_fails(proc, target_file, bad_bytes, success_marker="ALL HELD")

    def test_af2sm_oracle(self):
        stubs = self.root / "stubs_af2sm"
        _install_stubs(stubs, AF2SM_STUBS)
        npz_path = self.root / "params.npz"
        np.savez(
            npz_path,
            **{"alphafold/alphafold_iteration/structure_module/linear//weights": np.zeros((2, 2), dtype=np.float64)},
        )

        def build_case(dirname):
            case = self.root / dirname
            case.mkdir(parents=True, exist_ok=True)
            L, N = 1, 1
            files = {
                "meta": [L, N],
                "aatype": [0],
                "single": np.zeros((L, 384)),
                "pair": np.zeros((L, L, 128)),
                "c_traj": np.zeros((N, L, 12)),
                "c_act": np.zeros((L, 384)),
                "c_un": np.zeros((N, L, 14)),
                "c_angles": np.zeros((N, L, 14)),
                "c_pos14": np.zeros((L, 14, 3)),
                "c_frames": np.zeros((L, 8, 12)),
                "traj": np.zeros((N, L, 12)),
                "act": np.zeros((L, 384)),
                "un": np.zeros((N, L, 14)),
                "angles": np.zeros((N, L, 14)),
                "pos14": np.zeros((L, 14, 3)),
                "frames": np.zeros((L, 8, 12)),
                "g_single": np.zeros((L, 384)),
                "g_pair": np.zeros((L, L, 128)),
                "p0": np.zeros((2, 2)),
            }
            for name, arr in files.items():
                _write_f64(case / f"{name}.bin", arr)
            (case / "params.txt").write_text("structure_module/linear/weights\n", encoding="utf-8")
            return case

        ok_case = build_case("af2sm_ok")
        proc = _run_script("af2sm_oracle.py", [ok_case, npz_path], stubs)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("ALL HELD", proc.stdout)

        for target_file in ("g_single.bin", "p0.bin"):
            with self.subTest(target=target_file):
                bad_case = build_case(f"af2sm_bad_{target_file}")
                bad_bytes = _append_trailing_byte(bad_case / target_file)
                proc = _run_script("af2sm_oracle.py", [bad_case, npz_path], stubs)
                self._assert_trailing_byte_fails(proc, target_file, bad_bytes, success_marker="ALL HELD")

    def test_boltz2_contact_oracle(self):
        stubs_cp = self.root / "stubs_b2c_cp"
        stubs_pip = self.root / "stubs_b2c_pip"
        _install_stubs(stubs_cp, BOLTZ2_CONTACT_STUBS_CP)
        _install_stubs(stubs_pip, BOLTZ2_CONTACT_STUBS_PIP)
        ckpt = self.root / "dummy.ckpt"
        ckpt.write_bytes(b"stub")

        def build_case(dirname):
            case = self.root / dirname
            case.mkdir(parents=True, exist_ok=True)
            # 2 tokens, 1 atom each
            _write_f64(case / "tokens.bin", [[0, 0, 0, 1, 1], [0, 1, 0, 1, 1]])
            _write_f64(case / "atoms.bin", [[0, 0, 0, 1], [1, 0, 0, 1]])
            return case

        ok_case = build_case("b2c_ok")
        proc = _run_script("boltz2_contact_oracle.py", [ok_case, ckpt], [stubs_cp, stubs_pip])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("1000 samples", proc.stdout)

        bad_case = build_case("b2c_bad")
        bad_bytes = _append_trailing_byte(bad_case / "atoms.bin")
        proc = _run_script("boltz2_contact_oracle.py", [bad_case, ckpt], [stubs_cp, stubs_pip])
        self._assert_trailing_byte_fails(proc, "atoms.bin", bad_bytes, success_marker="1000 samples")

    def test_boltz2_crop_oracle(self):
        stubs = self.root / "stubs_b2crop"
        _install_stubs(stubs, BOLTZ2_CROP_STUBS)
        cp_dir = stubs / "cp"

        def build_case(dirname):
            case = self.root / dirname
            case.mkdir(parents=True, exist_ok=True)
            _write_f64(case / "tokens.bin", [[0, 0, 0, 0, 0, 1, 1], [1, 0, 1, 0, 0, 1, 1]])
            _write_f64(case / "atoms.bin", [[0, 0, 0, 0, 1], [1, 1, 0, 0, 1]])
            _write_f64(case / "ours_ifaces.bin", [[0, 1]])
            return case

        ok_case = build_case("b2crop_ok")
        proc = _run_script("boltz2_crop_oracle.py", [ok_case, cp_dir], stubs)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("400 crops", proc.stdout)

        bad_case = build_case("b2crop_bad")
        bad_bytes = _append_trailing_byte(bad_case / "ours_ifaces.bin")
        proc = _run_script("boltz2_crop_oracle.py", [bad_case, cp_dir], stubs)
        self._assert_trailing_byte_fails(proc, "ours_ifaces.bin", bad_bytes, success_marker="400 crops")

    def test_boltz2_loss_oracle(self):
        stubs = self.root / "stubs_b2loss"
        _install_stubs(stubs, BOLTZ2_STUBS)

        def build_case(dirname):
            case = self.root / dirname
            case.mkdir(parents=True, exist_ok=True)
            n, dense = 2, 2
            vals = np.zeros((12,), dtype=np.float64)
            vals[9], vals[10], vals[11] = 1.0, n, dense
            exists = np.array([1, 0, 1, 0], dtype=np.float64)
            names = np.zeros((n * dense, 4), dtype=np.float64)
            for slot in (0, 2):
                names[slot, 0] = ord("C") - 32
                names[slot, 1] = ord("A") - 32
            files = {
                "values": vals,
                "exists": exists,
                "x": np.zeros((n * dense, 3)),
                "xt": np.zeros((n * dense, 3)),
                "gm": np.ones((n * dense,)),
                "bf": np.zeros((n * dense,)),
                "tok": np.zeros((n, 6)),
                "names": names,
                "sel": np.array([[0, 0, 0, 0, 0, 0], [2, 2, 2, 2, 2, 0]], dtype=np.float64),
                "dx": np.zeros((n * dense, 3)),
                "lDg": np.zeros((n, n, 64)),
                "gDg": np.zeros((n, n, 64)),
                "lPl": np.zeros((n, dense, 50)),
                "gPl": np.zeros((n, dense, 50)),
                "lPde": np.zeros((n, n, 64)),
                "gPde": np.zeros((n, n, 64)),
                "lPae": np.zeros((n, n, 64)),
                "gPae": np.zeros((n, n, 64)),
                "lRs": np.zeros((n, dense, 2)),
                "gRs": np.zeros((n, dense, 2)),
                "lBf": np.zeros((n, 64)),
                "gBf": np.zeros((n, 64)),
            }
            for name, arr in files.items():
                _write_f64(case / f"{name}.bin", arr)
            return case

        ok_case = build_case("b2loss_ok")
        proc = _run_script("boltz2_loss_oracle.py", [ok_case], stubs)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)

        bad_case = build_case("b2loss_bad")
        bad_bytes = _append_trailing_byte(bad_case / "gm.bin")
        proc = _run_script("boltz2_loss_oracle.py", [bad_case], stubs)
        self._assert_trailing_byte_fails(proc, "gm.bin", bad_bytes, success_marker="PASS")

    def test_boltz2_sym_oracle(self):
        stubs = self.root / "stubs_perm"
        _install_stubs(stubs, PERM_STUBS)

        ok_case = self.root / "b2sym_ok"
        write_boltz2_entry(ok_case)
        add_boltz2_crop(ok_case, "crop0")
        proc = _run_script("boltz2_sym_oracle.py", [ok_case], stubs)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)

        bad_case = self.root / "b2sym_bad"
        write_boltz2_entry(bad_case)
        add_boltz2_crop(bad_case, "crop0")
        bad_bytes = _append_trailing_byte(bad_case / "crop0" / "ours_xt.bin")
        proc = _run_script("boltz2_sym_oracle.py", [bad_case], stubs)
        self._assert_trailing_byte_fails(proc, "ours_xt.bin", bad_bytes, success_marker="PASS")

    def test_of3_loss_oracle(self):
        stubs = self.root / "stubs_of3_oracle"
        _install_stubs(stubs, OF3_ORACLE_STUBS)

        def build_case(dirname):
            case = self.root / dirname
            case.mkdir(parents=True, exist_ok=True)
            n, dense = 3, 1
            eps = 1e-8
            sig = lambda z: 1.0 / (1.0 + math.exp(-z))
            e0 = 0.25 * (sig(0.5) + sig(1.0) + sig(2.0) + sig(4.0))
            ll = 1.0 - (6.0 * e0) / (6.0 + eps)
            vals = np.array(
                [
                    0.0,
                    0.0,
                    ll,
                    4.0 * ll,
                    9.0 * math.log(64.0) / (9.0 + eps),
                    3.0 * math.log(50.0) / (3.0 + eps),
                    9.0 * math.log(64.0) / (9.0 + eps),
                    9.0 * math.log(64.0) / (9.0 + eps),
                    3.0 * math.log(2.0) / (3.0 + eps),
                    1.0,
                    n,
                    dense,
                ],
                dtype=np.float64,
            )
            coords = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=np.float64)
            tok = np.zeros((n, 7), dtype=np.float64)
            tok[:, 2] = 1.0  # is_ligand=1 -> atomized, same asym=0
            files = {
                "values": vals,
                "exists": np.ones((n * dense,)),
                "x": coords,
                "xt": coords,
                "gm": np.ones((n * dense,)),
                "tok": tok,
                "names": np.zeros((n * dense, 4)),
                "bonds": np.zeros((n, n)),
                "dx": np.zeros((n * dense, 3)),
                "lDg": np.zeros((n, n, 64)),
                "gDg": np.zeros((n, n, 64)),
                "lPl": np.zeros((n * dense, 50)),
                "gPl": np.zeros((n * dense, 50)),
                "lPde": np.zeros((n, n, 64)),
                "gPde": np.zeros((n, n, 64)),
                "lPae": np.zeros((n, n, 64)),
                "gPae": np.zeros((n, n, 64)),
                "lRs": np.zeros((n * dense, 2)),
                "gRs": np.zeros((n * dense, 2)),
            }
            for name, arr in files.items():
                _write_f64(case / f"{name}.bin", arr)
            return case

        ok_case = build_case("of3_oracle_ok")
        proc = _run_script("of3_loss_oracle.py", [ok_case], stubs)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)

        bad_case = build_case("of3_oracle_bad")
        bad_bytes = _append_trailing_byte(bad_case / "bonds.bin")
        proc = _run_script("of3_loss_oracle.py", [bad_case], stubs)
        self._assert_trailing_byte_fails(proc, "bonds.bin", bad_bytes, success_marker="PASS")

    def test_of3_loss_reference(self):
        stubs = self.root / "stubs_of3_ref"
        _install_stubs(stubs, OF3_REF_STUBS)

        def build_case(dirname):
            case = self.root / dirname
            case.mkdir(parents=True, exist_ok=True)
            n, dense = 2, 1
            vals = np.zeros((12,), dtype=np.float64)
            vals[9], vals[10], vals[11] = 1.0, n, dense
            names = np.zeros((n, dense, 4), dtype=np.float64)
            names[:, 0, 0] = ord("C") - 32
            names[:, 0, 1] = ord("A") - 32
            files = {
                "values": vals,
                "exists": np.ones((n, dense)),
                "names": names,
                "tok": np.zeros((n, 7)),
                "x": np.zeros((n * dense, 3)),
                "xt": np.zeros((n * dense, 3)),
                "gm": np.ones((n * dense,)),
                "bonds": np.zeros((n, n)),
                "dx": np.zeros((n * dense, 3)),
                "lDg": np.zeros((n, n, 64)),
                "gDg": np.zeros((n, n, 64)),
                "lPl": np.zeros((n * dense, 50)),
                "gPl": np.zeros((n * dense, 50)),
                "lPde": np.zeros((n, n, 64)),
                "gPde": np.zeros((n, n, 64)),
                "lPae": np.zeros((n, n, 64)),
                "gPae": np.zeros((n, n, 64)),
                "lRs": np.zeros((n * dense, 2)),
                "gRs": np.zeros((n * dense, 2)),
            }
            for name, arr in files.items():
                _write_f64(case / f"{name}.bin", arr)
            return case

        ok_case = build_case("of3_ref_ok")
        proc = _run_script("of3_loss_reference.py", [ok_case], stubs)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)

        bad_case = build_case("of3_ref_bad")
        bad_bytes = _append_trailing_byte(bad_case / "gDg.bin")
        proc = _run_script("of3_loss_reference.py", [bad_case], stubs)
        self._assert_trailing_byte_fails(proc, "gDg.bin", bad_bytes, success_marker="PASS")

    def test_protenix_crop_oracle(self):
        stubs = self.root / "stubs_px_crop"
        _install_stubs(stubs, PROTENIX_CROP_STUBS)

        def build_case(dirname):
            case = self.root / dirname
            case.mkdir(parents=True, exist_ok=True)
            _write_f64(case / "tokens.bin", [[0, 0, 0, 0, 1, 0, 1], [1, 1, 0, 0, 1, 1, 1]])
            return case

        ok_case = build_case("px_crop_ok")
        proc = _run_script("protenix_crop_oracle.py", [ok_case], stubs)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("600 crops", proc.stdout)

        bad_case = build_case("px_crop_bad")
        bad_bytes = _append_trailing_byte(bad_case / "tokens.bin")
        proc = _run_script("protenix_crop_oracle.py", [bad_case], stubs)
        self._assert_trailing_byte_fails(proc, "tokens.bin", bad_bytes, success_marker="600 crops")

    def test_protenix_loss_reference(self):
        stubs = self.root / "stubs_px_ref"
        _install_stubs(stubs, PROTENIX_REF_STUBS)

        def build_case(dirname):
            case = self.root / dirname
            case.mkdir(parents=True, exist_ok=True)
            n, dense = 2, 1
            vals = np.zeros((12,), dtype=np.float64)
            vals[9], vals[10], vals[11] = 1.0, n, dense
            names = np.zeros((n, dense, 4), dtype=np.float64)
            names[:, 0, 0] = ord("C") - 32
            names[:, 0, 1] = ord("A") - 32
            files = {
                "values": vals,
                "values0": np.zeros((4,)),
                "exists": np.ones((n, dense)),
                "names": names,
                "tok": np.zeros((n, 7)),
                "x": np.zeros((n * dense, 3)),
                "xt": np.zeros((n * dense, 3)),
                "gm": np.ones((n * dense,)),
                "dx0": np.zeros((n * dense, 3)),
                "lDg": np.zeros((n, n, 64)),
                "gDg": np.zeros((n, n, 64)),
                "lPl": np.zeros((n * dense, 50)),
                "gPl": np.zeros((n * dense, 50)),
                "lPde": np.zeros((n, n, 64)),
                "gPde": np.zeros((n, n, 64)),
                "lRs": np.zeros((n * dense, 2)),
                "gRs": np.zeros((n * dense, 2)),
                "pxValues": np.array([0.0, 0.0, 0.0, float(n)], dtype=np.float64),
                "pxBonds": np.zeros((0, 2)),
                "gPxBond": np.zeros((n * dense, 3)),
                "element": np.full((n * dense,), 6.0),
                "uid": np.arange(n * dense, dtype=np.float64),
                "refPos": np.zeros((n * dense, 3)),
                "refMask": np.ones((n * dense,)),
                "lPae": np.zeros((n, n, 64)),
                "gPxPae": np.zeros((n, n, 64)),
            }
            for name, arr in files.items():
                _write_f64(case / f"{name}.bin", arr)
            return case

        ok_case = build_case("px_ref_ok")
        proc = _run_script("protenix_loss_reference.py", [ok_case], stubs)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)

        # Cover both rd(...) and the previously-direct element.bin / uid.bin reads.
        for target_file in ("gDg.bin", "element.bin", "uid.bin"):
            with self.subTest(target=target_file):
                bad_case = build_case(f"px_ref_bad_{target_file}")
                bad_bytes = _append_trailing_byte(bad_case / target_file)
                proc = _run_script("protenix_loss_reference.py", [bad_case], stubs)
                self._assert_trailing_byte_fails(proc, target_file, bad_bytes, success_marker="PASS")

    def test_protenix_perm_oracle(self):
        stubs = self.root / "stubs_perm2"
        _install_stubs(stubs, PERM_STUBS)

        ok_case = self.root / "pxperm_ok"
        write_protenix_entry(ok_case)
        add_protenix_case(ok_case, "case0")
        proc = _run_script("protenix_perm_oracle.py", [ok_case], stubs)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)

        bad_case = self.root / "pxperm_bad"
        write_protenix_entry(bad_case)
        add_protenix_case(bad_case, "case0")
        bad_bytes = _append_trailing_byte(bad_case / "case0" / "ours_xt.bin")
        proc = _run_script("protenix_perm_oracle.py", [bad_case], stubs)
        self._assert_trailing_byte_fails(proc, "ours_xt.bin", bad_bytes, success_marker="PASS")

    def test_rf3_loss_reference(self):
        ok_case = self.root / "rf3_ok"
        ok_case.mkdir(parents=True, exist_ok=True)
        _write_minimal_case(str(ok_case))
        _write_sym_files(str(ok_case), with_entity=True)
        code, out = _run_rf3_ref(str(ok_case))
        self.assertEqual(code, 0, out)
        self.assertIn("PASS", out)

        # Cover both rd(...) (gm.bin) and the previously-direct entity.bin read.
        for target_file in ("gm.bin", "entity.bin"):
            with self.subTest(target=target_file):
                bad_case = self.root / f"rf3_bad_{target_file}"
                bad_case.mkdir(parents=True, exist_ok=True)
                _write_minimal_case(str(bad_case))
                _write_sym_files(str(bad_case), with_entity=True)
                bad_bytes = _append_trailing_byte(bad_case / target_file)
                with self.assertRaises(ValueError) as ctx:
                    _run_rf3_ref(str(bad_case))
                msg = str(ctx.exception)
                self.assertIn(target_file, msg)
                self.assertIn(f"{bad_bytes} B", msg)
                self.assertIn("8 B", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
