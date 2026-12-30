"""AlphaFold 2's weights for the native CUDA port, as af3-any-model's JAX AF2 loads them.

    <python with af3-any-model> dev/tools/af2/export_weights.py --model model_1_ptm \
        --params <params dir> --reference <af3-any-model checkout> --out af2/weights-model_1_ptm

ONE GRAPH: the reference runs every AF2 checkpoint on the MULTIMER network, converting a monomer's
params at load (alphafold3/af2/convert.py, verified bit-exact against the retired monomer graph), so
this writes the converted set and the CUDA side implements that one graph. The regime a monomer needs
on it - position scale 10, the outer product mean after the MSA stack - is written beside the weights.

Writes <out>/model.idx and <out>/model.bin in af3's format (raw float32/int32, one index line
an entry):  t <name> <offset> <length> | i ... | m <name> <value>.
  t w/<module>/<param>        a weight, haiku's own name less 'alphafold/alphafold_iteration/'
  m w/<module>/<param>#<k>    its k-th dimension (#r: the rank)
  t c/<table>                 a residue-constant table the structure module reads
  m meta/...                  the regime
"""
import argparse
import os
import pathlib
import shutil
import sys
import tempfile

import numpy as np


def _as_finite_f32(name, value):
    with np.errstate(over="ignore"):
        arr = np.asarray(value, dtype="<f4", order="C")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: contains non-finite float32 values")
    return arr


def _as_checked_i32(name, value):
    arr = np.asarray(value)
    if arr.size:
        info = np.iinfo(np.int32)
        min_v, max_v = int(arr.min()), int(arr.max())
        if min_v < info.min or max_v > info.max:
            raise ValueError(f"{name}: integer values [{min_v}, {max_v}] exceed int32 range")
    return np.asarray(arr, dtype="<i4", order="C")


def _write_weights(out_dir, entries):
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path) as tmp:
        stage = pathlib.Path(tmp)
        lines, offset = [], 0
        with (stage / "model.bin").open("wb") as handle:
            for kind, name, value in entries:
                if kind == "m":
                    lines.append(f"m {name} {value}")
                    continue
                flat = np.ascontiguousarray(value).ravel()
                lines.append(f"{kind} {name} {offset} {flat.size}")
                handle.write(flat.tobytes())
                offset += flat.size
        (stage / "model.idx").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

        undo = []

        def move(src, dest):
            # An interrupt can arrive after a successful rename but before replace returns.
            undo.append((src, dest))
            os.replace(src, dest)

        index, data = out_path / "model.idx", out_path / "model.bin"
        # Only new files belong in the automatically cleaned staging directory.
        previous = pathlib.Path(tempfile.mkdtemp(prefix=".export-backup-", dir=out_path))
        try:
            for dest in (index, data):
                if dest.is_file():
                    move(dest, previous / dest.name)
            move(stage / "model.bin", data)
            move(stage / "model.idx", index)
        except BaseException:
            try:
                for src, dest in reversed(undo):
                    if not src.exists():
                        os.replace(dest, src)
            except OSError as error:
                raise OSError(f"weights rollback failed. Remaining backups are in {previous}") from error
            previous.rmdir()
            raise
        shutil.rmtree(previous)
    return offset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model_1_ptm")
    parser.add_argument("--params", required=True, help="DeepMind's AF2 parameters (params_model_*.npz)")
    parser.add_argument("--reference", required=True, help="a checkout of the reference (af3-any-model)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    sys.path[:0] = [os.path.join(args.reference, "dev", "oracles")]
    from alphafold3.af2.runner import load_params
    from alphafold3.af2.convert import convert_monomer_params
    from alphafold3.af2.common import residue_constants as rc
    from alphafold3.af2.model import all_atom

    multimer = "multimer" in args.model
    # the monomer template embedder exists in model_1/2_ptm only (3-5 are template-free), and the
    # loader drops it unless asked: ask whenever the checkpoint has one
    with_templates = not multimer and any(k in args.model for k in ("model_1", "model_2"))
    params = load_params([args.model], args.params, with_templates, multimer)[0]
    if not multimer:
        params = convert_monomer_params(params)

    entries = []   # (kind, name, array or number)
    prefix = "alphafold/alphafold_iteration/"
    for module in sorted(params):
        for name, value in sorted(params[module].items()):
            key = "w/" + module.removeprefix(prefix) + "/" + name
            value = _as_finite_f32(key, value)
            entries.append(("t", key, value))
            entries.append(("m", key + "#r", value.ndim))
            for k, d in enumerate(value.shape):
                entries.append(("m", f"{key}#{k}", d))
    tables = {
        "rigid_group_default_frame": rc.restype_rigid_group_default_frame,     # (21, 8, 4, 4)
        "atom14_to_rigid_group": rc.restype_atom14_to_rigid_group,             # (21, 14) int
        "atom14_rigid_group_positions": rc.restype_atom14_rigid_group_positions,  # (21, 14, 3)
        "atom14_mask": rc.restype_atom14_mask,                                 # (21, 14)
        "atom37_to_atom14": all_atom.RESTYPE_ATOM37_TO_ATOM14,                 # (21, 37) int
        "atom37_mask": all_atom.RESTYPE_ATOM37_MASK,                           # (21, 37)
        "atom14_to_atom37": all_atom.RESTYPE_ATOM14_TO_ATOM37,                 # (21, 14) int
        # (the template torsions' chi tables are compiled into af2: src/chi_tables.cuh)
    }
    for name, value in tables.items():
        raw = np.asarray(value)
        key = "c/" + name
        if np.issubdtype(raw.dtype, np.integer):
            entries.append(("i", key, _as_checked_i32(key, raw)))
        else:
            entries.append(("t", key, _as_finite_f32(key, raw)))
    entries.append(("m", "meta/multimer", int(multimer)))
    entries.append(("m", "meta/position_scale", 20.0 if multimer else 10.0))
    entries.append(("m", "meta/opm_first", int(multimer)))

    offset = _write_weights(args.out, entries)
    print(f"{args.model}: {sum(1 for e in entries if e[0] != 'm')} tensors, {offset * 4 / 2**20:.0f} MiB -> {args.out}")


if __name__ == "__main__":
    main()
