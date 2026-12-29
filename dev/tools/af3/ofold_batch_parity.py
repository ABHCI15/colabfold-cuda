"""The native OFold featuriser (af3-featurise --family=ofold: model.idx/bin) against colabfold-jax's
pipeline/ofold_features.py featurise(..., augment=False), field by field - and, where a genuine OFold processor dump
is given, against that too.

usage (under colabfold-jax's environment, PYTHONPATH=<colabfold-jax>/src):
  python ofold_batch_parity.py <native out dir> <job.json> [--genuine=<processor dump .npz>]

The job is an AlphaFold 3 job (the alphafold3 dialect): the same file the native featuriser was given. Every
`ofold.<field>` and `ofold.template.<key>` is compared with the JAX dict's; integers must agree exactly, floats are
reported as max |d|. Exit status 1 if any integer field differs or any float differs by more than --tol (1e-5).
"""
import json
import math
import sys

import numpy as np

FIELDS = ['token_mask', 'residue_index', 'chain_index', 'entity_index', 'symmetry_index', 'token_index',
          'atom_features', 'atom_to_token', 'atom_mask', 'reference_positions', 'reference_space_id',
          'atom_token_index', 'token_representative_atom_index', 'frame_atom_index', 'frame_mask',
          'token_features', 'reference_mask', 'reference_charges', 'token_bonds', 'msa_tokens',
          'msa_deletion_counts', 'atom_is_polymer']
TEMPLATE = ['distogram', 'pseudo_beta_mask', 'residue_type_ids', 'unit_vector', 'backbone_frame_mask']


def read_bin(d):
  raw = np.fromfile(f'{d}/model.bin', dtype='<u4')
  out = {}
  with open(f'{d}/model.idx') as f:
    for line in f:
      p = line.split()
      if not p:
        continue
      if p[0] == 'm':
        out[p[1]] = float(p[2])
      elif p[0] in 'ti':
        off, n = int(p[2]), int(p[3])
        if off < 0 or n < 0 or off + n > len(raw):
          raise ValueError(f'{p[1]}: slice [{off}, {off + n}) exceeds model.bin length {len(raw)}')
        a = raw[off:off + n]
        out[p[1]] = a.view(np.float32) if p[0] == 't' else a.view(np.int32)
  return out


def compare(native, reference, tol):
  if not math.isfinite(tol) or tol < 0:
    raise ValueError(f'--tol must be finite and non-negative, got {tol}')
  rows, bad = [], False
  for k in FIELDS + ['template/' + t for t in TEMPLATE]:
    name = 'ofold.' + k.replace('/', '.')
    ref = reference(k)
    if ref is None:
      continue
    ref = np.asarray(ref)
    if name not in native:
      rows.append((k, 'MISSING')); bad = True; continue
    ours = native[name]
    if ours.size != ref.size:
      rows.append((k, f'SIZE {ours.size} vs {ref.shape}')); bad = True; continue
    ours = ours.reshape(ref.shape).astype(np.float64)
    ref_f64 = ref.astype(np.float64)
    nonfinite = (~np.isfinite(ours)) | (~np.isfinite(ref_f64))
    with np.errstate(invalid='ignore'):
      d = np.abs(ours - ref_f64)
    integer = native[name].dtype == np.int32
    diff = nonfinite | (d > (0.0 if integer else tol))
    m = float('nan') if nonfinite.any() else (float(d.max()) if d.size else 0.0)
    if diff.any():
      at = np.argwhere(diff)
      rows.append((k, f'{len(at)} differ (max {m:.3g}); first {at[:3].tolist()} ours {ours[tuple(at[0])]} ref '
                      f'{ref[tuple(at[0])]}'))
      bad = True
    elif m == 0:
      rows.append((k, 'exact'))
    else:
      rows.append((k, f'max|d| {m:.2e}'))
  return rows, bad


def main():
  args = sys.argv[1:]
  opt, pos = {}, []
  for a in args:
    if a.startswith('--'):
      if '=' not in a:
        print(f'usage: expected --flag=value, got {a}')
        sys.exit(1)
      k, v = a[2:].split('=', 1)
      if k not in ('tol', 'genuine'):
        print(f'unknown option --{k}')
        sys.exit(1)
      opt[k] = v
    else:
      pos.append(a)
  if len(pos) != 2:
    print('usage: ofold_batch_parity.py <native out dir> <job.json> [--genuine=<dump.npz>] [--tol=<float>]')
    sys.exit(1)
  tol = float(opt.get('tol', '1e-5'))
  if not math.isfinite(tol) or tol < 0:
    print(f'--tol must be finite and non-negative, got {tol}')
    sys.exit(1)
  from alphafold3.common import folding_input
  from alphafold3.constants import decoded_ccd
  from alphafold3.model.pipeline import ofold_features as OF
  native = read_bin(pos[0])
  with open(pos[1]) as jf:
    job = folding_input.Input.from_json(jf.read())
  f, _ = OF.featurise(job, decoded_ccd.get_ccd(), augment=False)
  meta = {k: v for k, v in native.items() if k.startswith('ofold') and not isinstance(v, np.ndarray)}
  print('native', {k: int(v) for k, v in meta.items()})
  rows, bad = compare(native, lambda k: f['template'][k[9:]] if k.startswith('template/') else f[k], tol)
  print('-- against colabfold-jax featurise(augment=False)')
  for k, v in rows:
    print(f'  {k:34s} {v}')
  if 'genuine' in opt:
    with np.load(opt['genuine']) as g:
      grows, gbad = compare(native, lambda k: g[k][0] if k in g else None, tol)
      g_elems = sum(int(np.asarray(g[k][0]).size) for k, _ in grows if k in g)
    print('-- against the genuine OFold processor')
    for k, v in grows:
      print(f'  {k:34s} {v}')
    if not grows or g_elems == 0:
      print('  ERROR: no non-empty matching fields found in --genuine dump')
      gbad = True
    bad = bad or gbad
  sys.exit(1 if bad else 0)


if __name__ == '__main__':
  main()
