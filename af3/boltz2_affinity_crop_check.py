"""Boltz-2's affinity crop against ours, on one structure: genuine Boltz-2's pre_affinity structure cropped by its own
AffinityCropper, and the same structure's token centres handed to cpp/featurise (--affinity-coords) - the residues
each keeps, compared.

  ~/venv_boltz/bin/python af3/boltz2_affinity_crop_check.py <boltz out_dir> <record id> <featuriser binary> <job.json> <binder chain> <work> [--atoms]

By default every slot of a token sits at Boltz's own centre for it, which checks the crop alone. --atoms puts each of
Boltz's atoms in its own slot (by name; a ligand token's one atom), so the featuriser picks each token's centre atom
itself, as it does on a fold - and each token's centre is compared with Boltz's center_coords.
"""
import json, math, shutil, subprocess, sys
from pathlib import Path

import numpy as np
from boltz.data.types import Manifest, StructureV2
from boltz.data.module.inferencev2 import load_input
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.crop.affinity import AffinityCropper

out, rid, featurise, job, binder, work = sys.argv[1:7]
res = Path(out) / f"boltz_results_{Path(job).stem}"
if not res.exists():
    res = next(Path(out).glob("boltz_results_*"))
manifest = Manifest.load(res / "processed" / "manifest.json")
record = next(r for r in manifest.records if r.id == rid)
inp = load_input(record=record, target_dir=res / "predictions", msa_dir=res / "processed" / "msa",
                 constraints_dir=res / "processed" / "constraints", template_dir=res / "processed" / "templates",
                 extra_mols_dir=res / "processed" / "mols", affinity=True)
tok = Boltz2Tokenizer().tokenize(inp)
cropped = AffinityCropper().crop(tok, max_tokens=256, max_atoms=2048)
theirs_all = [(int(t["asym_id"]), int(t["res_idx"]), int(t["mol_type"] == 3)) for t in cropped.tokens]
theirs = [(a, r) for a, r, is_lig in theirs_all if not is_lig]
lig_theirs = sum(is_lig for _, _, is_lig in theirs_all)

# every token's centre (Boltz's center_coords), one per token in Boltz's token order
centres = np.array([t["center_coords"] for t in tok.tokens], dtype=np.float32)

def entries(d):
    idx = {}
    with open(Path(d) / "model.idx") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            k, name, *rest = parts
            idx[name] = (k, rest)
    with open(Path(d) / "model.bin", "rb") as f:
        raw = f.read()
    def get(name):
        k, (off, n) = idx[name]
        dt = np.int32 if k == "i" else np.float32
        return np.frombuffer(raw, dtype=dt, count=int(n), offset=int(off) * 4)
    meta = lambda name: float(idx[name][1][0])
    return get, meta

w = Path(work); w.mkdir(parents=True, exist_ok=True)
shutil.rmtree(w / "full", ignore_errors=True)
subprocess.run([featurise, str(w / "full"), f"--job={job}", "--no-weights", "--family=boltz2"], check=True, capture_output=True)
get, meta = entries(w / "full")
T, D = int(meta("batch.tokens")), int(meta("batch.dense"))
assert T == len(tok.tokens), (T, len(tok.tokens))
def name_at(get, flat):
    return "".join(chr(int(v) + 32) for v in get("batch.refAtomNameChars")[flat * 4:flat * 4 + 4] if v)

missing = []
if "--atoms" in sys.argv[7:]:
    atoms = tok.structure.atoms
    mask = get("batch.refMask")
    coords = np.zeros((T, D, 3), np.float32)
    for t, bt in enumerate(tok.tokens):
        theirs_t = atoms[bt["atom_idx"]:bt["atom_idx"] + bt["atom_num"]]
        by_name = {str(a["name"]): a["coords"] for a in theirs_t}
        for a in range(D):
            if not mask[t * D + a] > 0:
                continue
            if bt["mol_type"] == 3:   # (a ligand token: one atom)
                assert len(theirs_t) == 1, (t, len(theirs_t))
                coords[t, a] = theirs_t[0]["coords"]
            elif name_at(get, t * D + a) in by_name:
                coords[t, a] = by_name[name_at(get, t * D + a)]
            else:
                missing.append((t, name_at(get, t * D + a)))
                coords[t, a] = np.nan
    print(f"atoms: {len(missing)} of our live slots have no atom of that name in Boltz's token {missing[:8]}")
else:
    coords = np.repeat(centres[:, None, :], D, axis=1).astype(np.float32)   # every slot of a token at its centre
coords.tofile(w / "coords.f32")
shutil.rmtree(w / "crop", ignore_errors=True)
p = subprocess.run([featurise, str(w / "crop"), f"--job={job}", "--no-weights", "--family=boltz2",
                    f"--affinity-coords={w / 'coords.f32'}", f"--affinity-binder={binder}"], capture_output=True, text=True)
print(p.stdout.strip().splitlines()[-2:], p.stderr.strip()[-300:])
if p.returncode != 0:
    detail = (p.stderr or p.stdout).strip()[-300:]
    raise SystemExit(f"featurise crop failed (exit {p.returncode})" + (f": {detail}" if detail else ""))
get, meta = entries(w / "crop")
meta_tokens = meta("batch.tokens")
expected_tokens = int(meta_tokens) if math.isfinite(meta_tokens) and meta_tokens == int(meta_tokens) and meta_tokens >= 0 else -1
asym, resi, lig = get("batch.asymId"), get("batch.residueIndex"), get("batch.isLigand")
def integral_finite(arr):
    return np.issubdtype(arr.dtype, np.integer) or bool(np.all(np.isfinite(arr)) and np.all(arr == np.trunc(arr)))


lengths_ok = expected_tokens >= 0 and len(asym) == len(resi) == len(lig) == expected_tokens
lig_ok = bool(np.all(np.isfinite(lig)) and np.all((lig == 0) | (lig == 1)))
ids_ok = integral_finite(asym) and integral_finite(resi)
if lengths_ok and lig_ok and ids_ok:
    ours_all = [(int(a) - 1, int(r) - 1, int(l)) for a, r, l in zip(asym, resi, lig)]
    ours = [(a, r) for a, r, is_lig in ours_all if not is_lig]
    lig_ours = sum(is_lig for _, _, is_lig in ours_all)
    print(f"Boltz keeps {len(theirs)} polymer tokens + {lig_theirs} ligand; ours {len(ours)} + {lig_ours}")
    same = ours_all == theirs_all
    if same:
        print("identical")
    elif sorted(ours_all) == sorted(theirs_all):
        idx = next(i for i, (a, b) in enumerate(zip(theirs_all, ours_all)) if a != b)
        print(f"DIFFER: token order differs at index {idx} (Boltz {theirs_all[idx]} vs ours {ours_all[idx]})")
    elif set(ours_all) == set(theirs_all):
        print(f"DIFFER: token multiplicities differ (Boltz {len(theirs_all)} vs ours {len(ours_all)})")
    else:
        print(f"DIFFER: only Boltz {sorted(set(theirs_all) - set(ours_all))[:20]}  only ours {sorted(set(ours_all) - set(theirs_all))[:20]}")
else:
    same = False
    reasons = []
    if not lengths_ok:
        reasons.append(f"array lengths asym={len(asym)} resi={len(resi)} lig={len(lig)} batch.tokens={meta_tokens}")
    if not lig_ok:
        reasons.append("non-binary or non-finite batch.isLigand")
    if not ids_ok:
        reasons.append("non-integral or non-finite batch.asymId/batch.residueIndex")
    print("DIFFER: " + "; ".join(reasons))

off = []
if "--atoms" in sys.argv[7:]:   # each token's centre: ours (CA, C1', a ligand's atom) against Boltz's center_coords
    get, meta = entries(w / "full")
    mask, lig = get("batch.refMask"), get("batch.isLigand")
    nuc = get("batch.isDna") + get("batch.isRna")
    for t, bt in enumerate(tok.tokens):
        want = "" if lig[t] else "C1'" if nuc[t] else "CA"
        a = next((a for a in range(D) if mask[t * D + a] > 0 and (not want or name_at(get, t * D + a) == want)), None)
        if a is None:
            off.append((t, bt["res_name"], f"missing {want or 'atom'}"))
            continue
        d = float(np.linalg.norm(coords[t, a] - bt["center_coords"]))
        if not math.isfinite(d) or d > 1e-4:
            off.append((t, bt["res_name"], round(d, 3) if math.isfinite(d) else d))
    print(f"centres: {T - len(off)} of {T} tokens at Boltz's center_coords" + (f"; off {off[:10]}" if off else ""))
if not same or off or missing:
    sys.exit(1)
