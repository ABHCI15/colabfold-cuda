"""A three-state contact file for cf-af3 --model=helico from a crystal chain (af3/gate.py's helico-5caj-contacts).

    python3 dev/tools/helico_contacts_from_pdb.py <pdb> <chain> > fixtures/<name>.contacts

Residues numbered as af3/gate.py's chain_sequence reads the chain (each CA'd residue once, in file order, from 1).
A pair at least 6 apart is listed `present` when its CB atoms (CA for glycine) are within 8 A; nothing else is
listed, so every other pair is UNKNOWN - a predictor's list (the deployment path), here a perfect one.
"""
import math, sys


def _parse_coords(raw, pdb, lineno, atom_name, key):
    if len(raw) < 54:
        raise ValueError(f"truncated {atom_name} record in {pdb}:{lineno} (residue {key.strip()!r})")
    coords = []
    for field in (raw[30:38], raw[38:46], raw[46:54]):
        try:
            val = float(field)
        except ValueError as exc:
            raise ValueError(f"invalid {atom_name} coordinate {field!r} in {pdb}:{lineno}") from exc
        if not math.isfinite(val):
            raise ValueError(f"non-finite {atom_name} coordinate {field!r} in {pdb}:{lineno}")
        coords.append(val)
    return tuple(coords)


def contacts_from_pdb(pdb, chain):
    order, names, atoms = [], {}, {}
    with open(pdb) as f:
        for lineno, line in enumerate(f, 1):
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM", "HETATM")):
                continue
            raw = line.rstrip("\r\n")
            if len(raw) < 27:
                raise ValueError(f"truncated ATOM/HETATM record in {pdb}:{lineno}")
            if raw[21] != chain:
                continue
            key, atom_name = raw[22:27], raw[12:16]
            if atom_name == " CA ":
                xyz = _parse_coords(raw, pdb, lineno, "CA", key)
                if key not in names:
                    names[key] = raw[17:20]
                    order.append(key)
                atoms.setdefault(key, {}).setdefault("CA", xyz)
            elif atom_name == " CB ":
                xyz = _parse_coords(raw, pdb, lineno, "CB", key)
                atoms.setdefault(key, {}).setdefault("CB", xyz)
    # A missing CB leaves the contact unknown. Keep its residue in the numbering.
    rep = [atoms[k].get("CA" if names[k] == "GLY" else "CB") for k in order]
    n = len(rep)
    pairs = [(i + 1, j + 1) for i in range(n) if rep[i] is not None
             for j in range(i + 6, n) if rep[j] is not None and math.dist(rep[i], rep[j]) < 8.0]
    return n, pairs


def main():
    pdb, chain = sys.argv[1], sys.argv[2]
    n, pairs = contacts_from_pdb(pdb, chain)
    print("# %s chain %s: %d residues; CB (CA for Gly) within 8 A and |i - j| >= 6, present - every other pair unknown" % (pdb.split("/")[-1], chain, n))
    for i, j in pairs:
        print("%d %d" % (i, j))


if __name__ == "__main__":
    main()
