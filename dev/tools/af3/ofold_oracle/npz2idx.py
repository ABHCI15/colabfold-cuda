"""Genuine/JAX OFold oracle npz -> a native input directory (model.idx/model.bin): features as ofold.<field>, every other
array (the taps, as oracle/...) as-is.
usage: npz2idx.py in.npz outdir"""
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

FIELDS = ['token_mask', 'residue_index', 'chain_index', 'entity_index', 'symmetry_index', 'token_index',
          'atom_features', 'atom_to_token', 'atom_mask', 'reference_positions', 'reference_space_id',
          'atom_token_index', 'token_representative_atom_index', 'frame_atom_index', 'frame_mask',
          'token_features', 'reference_mask', 'reference_charges', 'token_bonds', 'msa_tokens',
          'msa_deletion_counts', 'atom_is_polymer']

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def un(v):
    return v[0] if v.ndim and v.shape[0] == 1 else v


def convert(src, out):
    with np.load(src, allow_pickle=False) as z:
        d = dict(z)
    for k in FIELDS:
        if k not in d:
            raise KeyError(f'missing required OFold feature: {k}')
    tk = [k for k in d if k.startswith('template/')]
    if tk and 'template/residue_type_ids' not in d:
        raise KeyError('missing required OFold feature: template/residue_type_ids')

    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path) as tmp:
        stage = Path(tmp)
        idx, off = [], 0
        with (stage / 'model.bin').open('wb') as bin_f:
            def put(name, v):
                nonlocal off
                v = np.asarray(v)
                if v.dtype.kind in 'biu':
                    if v.dtype.kind != 'b' and v.size:
                        if v.dtype.kind == 'u':
                            bad = np.any(v > INT32_MAX)
                        else:
                            bad = np.any((v < INT32_MIN) | (v > INT32_MAX))
                        if bad:
                            raise ValueError(f'{name}: integer values exceed int32 range')
                    a = np.asarray(v, dtype='<i4', order='C')
                    kind = 'i'
                elif v.dtype.kind == 'f':
                    with np.errstate(over='ignore'):
                        a = np.asarray(v, dtype='<f4', order='C')
                    if not np.all(np.isfinite(a)):
                        raise ValueError(f'{name}: contains non-finite float32 values')
                    kind = 't'
                else:
                    raise ValueError(f'{name}: unsupported dtype {v.dtype}')
                flat = a.reshape(-1)
                bin_f.write(flat.tobytes())
                idx.append(f'{kind} {name} {off} {flat.size}')
                off += flat.size
                return a

            T = un(d['token_mask']).shape[0]
            A = un(d['atom_mask']).shape[0]
            idx.append('m ofold 1')
            idx.append(f'm ofold.tokens {T}')
            idx.append(f'm ofold.atoms {A}')
            idx.append(f"m ofold.msaRows {un(d['msa_tokens']).shape[0]}")
            idx.append(f"m ofold.atomFeatureWidth {un(d['atom_features']).shape[-1]}")
            idx.append(f"m ofold.tokenFeatureWidth {un(d['token_features']).shape[-1]}")
            idx.append('m ofold.seed 1')
            for k in FIELDS:
                put('ofold.' + k, un(d[k]))
            if tk:
                idx.append(f"m ofold.templateSlots {un(d['template/residue_type_ids']).shape[0]}")
                for k in tk:
                    put('ofold.template.' + k.split('/', 1)[1], un(d[k]))
            for k, v in d.items():
                if k in FIELDS or k.startswith('template/') or k == 'atom_index':
                    continue
                a = put('oracle/' + k, v)
                for i, s in enumerate(a.shape):
                    idx.append(f'm oracle/{k}#{i} {s}')
        (stage / 'model.idx').write_text('\n'.join(idx) + '\n', encoding='utf-8', newline='\n')

        undo = []

        def move(src_path, dest_path):
            # An interrupt can arrive after a successful rename but before replace returns.
            undo.append((src_path, dest_path))
            os.replace(src_path, dest_path)

        index, data = out_path / 'model.idx', out_path / 'model.bin'
        # Only new files belong in the automatically cleaned staging directory.
        previous = Path(tempfile.mkdtemp(prefix='.npz2idx-backup-', dir=out_path))
        try:
            for dest in (index, data):
                if dest.is_file():
                    move(dest, previous / dest.name)
            move(stage / 'model.bin', data)
            move(stage / 'model.idx', index)
        except BaseException:
            try:
                for src_path, dest_path in reversed(undo):
                    if not src_path.exists():
                        os.replace(dest_path, src_path)
            except OSError as error:
                raise OSError(f'npz2idx rollback failed. Remaining backups are in {previous}') from error
            previous.rmdir()
            raise
        shutil.rmtree(previous)
    return T, A


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 2:
        sys.exit('usage: npz2idx.py in.npz outdir')
    src, out = args
    T, A = convert(src, out)
    print(out, T, A)


if __name__ == '__main__':
    main()
