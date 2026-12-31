"""CA RMSD of a predicted PDB against a reference, after Kabsch superposition, plus the chain
check every fold tool here asserts (consecutive CA about 3.8 A).

    python3 af3/score.py <predicted.pdb> [reference.pdb] [reference chain]
    python3 af3/score.py <predicted.pdb> <reference.pdb> A,D    # a complex

For a complex, pair predicted chains in order of first CA appearance with the listed reference
chains. Fit all of them together (two chains can each be right and placed wrongly), then fit
each chain alone. Only the first model in each file is used.
"""
import math
import sys

# 🔴 NUMPY WHERE THERE IS ONE, AND THE SAME ARITHMETIC BY HAND WHERE THERE IS NOT. Every Mac in this tree runs
# the system python3 from the Command Line Tools, which has no numpy and cannot be given one without installing
# into a managed interpreter - so this script raised `ModuleNotFoundError` there and took two whole gates with
# it: `metal/af2/gate.py` reported "unscored: No module named numpy" on all seven cases, and
# `metal/af3/gate.py` printed `RMSD   -` on nineteen and called every one of them MOVED, which reads as a moved
# fold rather than an absent scorer. The arrays here are a few hundred alpha carbons; the only real work is a
# 3 x 3 SVD to reconstruct the proper Kabsch rotation and sum explicit rotated residuals. Same precedent as
# `cpp/featurise/jsnum.h`'s `__APPLE__` branch for `to_chars`.
try:
    import numpy as np
except ModuleNotFoundError:
    np = None


def _centre(v):
    n = len(v)
    if n == 0:
        return []
    cols = []
    for k in range(3):
        ref = v[0][k]
        shifted = [r[k] - ref for r in v]
        if all(math.isfinite(x) for x in shifted):
            s = sum(shifted)
            mean_shift = s / n if math.isfinite(s) else sum(x / n for x in shifted)
            cols.append([x - mean_shift for x in shifted])
        else:
            c = sum(r[k] / n for r in v)
            cols.append([r[k] - c for r in v])
    return [[cols[0][i], cols[1][i], cols[2][i]] for i in range(n)]


def _centre_np(arr):
    n = len(arr)
    out = np.empty_like(arr, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(3):
            col = arr[:, k]
            shifted = col - col[0]
            if np.isfinite(shifted).all():
                s = float(shifted.sum())
                mean_shift = s / n if math.isfinite(s) else float((shifted / n).sum())
                out[:, k] = shifted - mean_shift
            else:
                out[:, k] = col - float((col / n).sum())
    return out


def _cross3(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _kabsch_rotation(h):
    """Optimal proper rotation R (det R = +1) maximizing tr(R^T H) via one-sided Jacobi SVD."""
    cols = [list(col) for col in zip(*h)]
    vcols = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for _ in range(32):
        changed = False
        for i, j in ((0, 1), (0, 2), (1, 2)):
            a, b = cols[i], cols[j]
            aa = sum(x * x for x in a)
            bb = sum(y * y for y in b)
            ab = sum(x * y for x, y in zip(a, b))
            if not math.isfinite(aa + bb):
                raise ValueError("non-finite matrix")
            if abs(ab) <= 1e-15 * math.sqrt(aa) * math.sqrt(bb):
                continue
            angle = 0.5 * math.atan2(2.0 * ab, aa - bb)
            c, s = math.cos(angle), math.sin(angle)
            cols[i] = [c * x + s * y for x, y in zip(a, b)]
            cols[j] = [c * y - s * x for x, y in zip(a, b)]
            va, vb = vcols[i], vcols[j]
            vcols[i] = [c * x + s * y for x, y in zip(va, vb)]
            vcols[j] = [c * y - s * x for x, y in zip(va, vb)]
            changed = True
        if not changed:
            break
    norms = [math.hypot(*col) for col in cols]
    order = sorted(range(3), key=lambda k: norms[k], reverse=True)
    w0, w1, _ = (cols[k] for k in order)
    v0, v1, v2 = (vcols[k] for k in order)
    s0, s1 = norms[order[0]], norms[order[1]]
    if s0 == 0.0:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    u0 = [x / s0 for x in w0]
    dot01 = sum(a * b for a, b in zip(u0, w1))
    w1p = [b - dot01 * a for a, b in zip(u0, w1)]
    n1 = math.hypot(*w1p)
    if s1 > 1e-300 and n1 > 0.5 * s1:
        u1 = [x / n1 for x in w1p]
        dot01 = sum(a * b for a, b in zip(u0, u1))
        u1 = [b - dot01 * a for a, b in zip(u0, u1)]
        n1 = math.hypot(*u1)
        u1 = [x / n1 for x in u1]
    else:
        axis = min(range(3), key=lambda k: abs(u0[k]))
        e = [0.0, 0.0, 0.0]
        e[axis] = 1.0
        u1 = _cross3(u0, e)
        n1 = math.hypot(*u1)
        u1 = [x / n1 for x in u1]
    u2 = _cross3(u0, u1)
    if _det3([v0, v1, v2]) < 0.0:
        u2 = [-x for x in u2]
    return [
        [u0[i] * v0[j] + u1[i] * v1[j] + u2[i] * v2[j] for j in range(3)]
        for i in range(3)
    ]


def _det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _median(xs):
    v = sorted(xs)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _steps(order):
    for xyz in order:
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError("non-finite coordinates")
    steps = [math.dist(order[i], order[i + 1]) for i in range(len(order) - 1)]
    if not all(math.isfinite(s) for s in steps):
        raise ValueError("non-finite CA-CA step")
    return steps


def _parse_ca_coords(line, path, chain, res_tag):
    raw = line.rstrip("\r\n")
    if len(raw) < 54:
        raise ValueError(f"truncated CA ATOM record in {path}: chain {chain!r} residue {res_tag}")
    fields = (raw[30:38], raw[38:46], raw[46:54])
    xyz = []
    for idx, field in enumerate(fields):
        try:
            val = float(field)
        except ValueError as exc:
            raise ValueError(
                f"invalid CA coordinate {field!r} in {path}: chain {chain!r} residue {res_tag}"
            ) from exc
        if not math.isfinite(val):
            raise ValueError(f"non-finite coordinates in {path}: chain {chain!r} residue {res_tag}")
        nxt = raw[38 + 8 * idx : 39 + 8 * idx]
        if nxt and (nxt.isdigit() or nxt == ".") and field and (field[-1].isdigit() or field[-1] == "."):
            dot = field.find(".")
            if dot < 0 or dot > 4:
                raise ValueError(
                    f"shifted CA coordinate columns in {path}: chain {chain!r} residue {res_tag}"
                )
        xyz.append(val)
    tail = raw[54:]
    if tail.strip():
        for label, tok in (("occupancy", raw[54:60].strip()), ("B-factor", raw[60:66].strip())):
            if tok:
                try:
                    v = float(tok)
                except ValueError as exc:
                    raise ValueError(
                        f"shifted/invalid CA {label} {tok!r} in {path}: chain {chain!r} residue {res_tag}"
                    ) from exc
                if not math.isfinite(v):
                    raise ValueError(
                        f"non-finite CA {label} {tok!r} in {path}: chain {chain!r} residue {res_tag}"
                    )
        if raw[66:72].strip():
            raise ValueError(
                f"shifted CA tail columns in {path}: chain {chain!r} residue {res_tag}"
            )
    return xyz


def _ca_chains(path):
    """CA records by chain in order of first appearance, from the first model only."""
    chains = {}
    seen_alts = {}
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM") or line[12:16].strip() != "CA":
                continue
            if len(line) < 27 or line[26] in "\r\n":
                raise ValueError(f"truncated CA ATOM record in {path}:{lineno}: missing chain or residue columns")
            chain = line[21]
            out = chains.setdefault(chain, {})
            alts = seen_alts.setdefault(chain, {})
            try:
                number = int(line[22:26])
            except ValueError as exc:
                raise ValueError(
                    f"invalid CA residue number {line[22:26]!r} in {path}:{lineno}: chain {chain!r}"
                ) from exc
            key = (number, line[26]) if line[26] != " " else number
            res_tag = f"{number}{line[26].strip()}"
            coords = _parse_ca_coords(line, f"{path}:{lineno}", chain, res_tag)
            alt = line[16]
            if key in out:
                if alt == " " or " " in alts[key] or alt in alts[key]:
                    raise ValueError(
                        f"duplicate CA residue in {path}:{lineno}: chain {chain!r} residue {res_tag}"
                    )
                alts[key].add(alt)
                continue          # an alternate location: the first one counts
            alts[key] = {alt}
            out[key] = (line[17:20], coords)
    return chains


def ca(path, chain=None):
    """{residue number (with insertion code if present): (name, xyz)} for one chain."""
    chains = _ca_chains(path)
    return next(iter(chains.values()), {}) if chain is None else chains.get(chain, {})


def paired(pred, ref):
    """CA pairs by aligning the two chains' residue-name sequences (a gap or a numbering jump in
    the reference shifts no residue), and the predicted chain's CAs in order."""
    import difflib
    if not pred or not ref:
        raise ValueError(f"cannot align empty chain ({len(pred)} predicted vs {len(ref)} reference CA)")
    # Stable sort keeps insertions at the same number in file order.
    def number(k):
        return k[0] if isinstance(k, tuple) else k
    pk, rk = sorted(pred, key=number), sorted(ref, key=number)
    match = difflib.SequenceMatcher(None, [pred[k][0] for k in pk], [ref[k][0] for k in rk], autojunk=False)
    pairs = [(pk[a + i], rk[b + i]) for a, b, size in match.get_matching_blocks() for i in range(size)]
    min_pairs = len(ref) if len(ref) < 3 else max(3, (len(ref) + 1) // 2)
    if len(pairs) < min_pairs:
        raise ValueError(
            f"under-matched CA alignment: paired {len(pairs)} of {len(ref)} reference residues (need at least {min_pairs})"
        )
    p = [pred[i][1] for i, _ in pairs]
    r = [ref[j][1] for _, j in pairs]
    return (np.array(p) if np is not None else p, np.array(r) if np is not None else r,
            [pred[k][1] for k in pk])


def _centred_pair(p, q):
    if np is not None:
        p = np.asarray(p, dtype=float)
        q = np.asarray(q, dtype=float)
        centre = _centre_np

        def finite(x):
            return np.isfinite(x).all()

        def quarter(x):
            return x * 0.25
    else:
        centre = _centre

        def finite(x):
            return all(math.isfinite(a) for row in x for a in row)

        def quarter(x):
            return [[a * 0.25 for a in row] for row in x]

    if not (finite(p) and finite(q)):
        raise ValueError("non-finite coordinates")
    a, b = centre(p), centre(q)
    if finite(a) and finite(b):
        return a, b, 1.0
    # One centred coordinate can exceed the float range while the RMSD fits.
    # Leave room for both subtractions. Restore units after the final norm.
    a, b = centre(quarter(p)), centre(quarter(q))
    if not (finite(a) and finite(b)):
        raise ValueError("non-finite RMSD")
    return a, b, 4.0


def kabsch_rmsd(p, q):
    if len(p) == 0 or len(p) != len(q):
        raise ValueError(f"cannot compute RMSD on mismatched or empty arrays ({len(p)} vs {len(q)})")
    p, q, units = _centred_pair(p, q)
    if np is not None:
        scale = float(max(np.abs(p).max(), np.abs(q).max()))
        if scale == 0.0:
            return 0.0
        p = p / scale
        q = q / scale
        h = p.T @ q
        h_scale = float(np.abs(h).max())
        if h_scale > 0.0:
            u, _, vt = np.linalg.svd(h / h_scale)
            d = -1.0 if np.linalg.det(u @ vt) < 0.0 else 1.0
            r = u @ np.diag([1.0, 1.0, d]) @ vt
        else:
            r = np.eye(3)
        rmsd = float(np.sqrt(((p @ r - q) ** 2).sum(1).mean())) * scale * units
        if not math.isfinite(rmsd):
            raise ValueError("non-finite RMSD")
        return rmsd
    # Explicit rotated residuals (p @ R - q)^2 match the NumPy branch and avoid O(sqrt(eps))
    # catastrophic cancellation on zero-RMSD congruent poses from sq - 2 * sum(sv).
    scale = max(max(abs(v) for r in p for v in r), max(abs(v) for r in q for v in r))
    if scale == 0.0:
        return 0.0
    p = [[v / scale for v in r] for r in p]
    q = [[v / scale for v in r] for r in q]
    n = len(p)
    h = [[sum(p[t][i] * q[t][j] for t in range(n)) for j in range(3)] for i in range(3)]
    h_scale = max(abs(v) for row in h for v in row)
    if h_scale > 0.0:
        hn = [[v / h_scale for v in row] for row in h]
        r = _kabsch_rotation(hn)
    else:
        r = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    sq = 0.0
    for pi, qi in zip(p, q):
        dx = pi[0] * r[0][0] + pi[1] * r[1][0] + pi[2] * r[2][0] - qi[0]
        dy = pi[0] * r[0][1] + pi[1] * r[1][1] + pi[2] * r[2][1] - qi[1]
        dz = pi[0] * r[0][2] + pi[1] * r[1][2] + pi[2] * r[2][2] - qi[2]
        sq += dx * dx + dy * dy + dz * dz
    val = sq / n
    if not math.isfinite(val):
        raise ValueError("non-finite RMSD")
    rmsd = math.sqrt(val) * scale * units
    if not math.isfinite(rmsd):
        raise ValueError("non-finite RMSD")
    return rmsd


def main():
    refChains = sys.argv[3].split(",") if len(sys.argv) > 3 else [None]
    if len(refChains) > 1:
        pred = _ca_chains(sys.argv[1])
        ref = _ca_chains(sys.argv[2])
        if len(pred) < len(refChains):
            raise ValueError(f"predicted PDB has {len(pred)} CA chains, fewer than {len(refChains)} requested")
        ps, rs, alone = [], [], []
        for chain, rc in zip(pred.values(), refChains):
            if rc not in ref:
                raise ValueError(f"no CA records for reference chain {rc!r} in the first model")
            pk, rk, order = paired(chain, ref[rc])
            steps = _steps(order)
            median = f"{_median(steps):.3f}" if steps else "-"
            alone.append(f"{rc} {kabsch_rmsd(pk, rk):.3f} A over {len(pk)} (CA-CA median {median})")
            ps.append(pk); rs.append(rk)
        cat = (lambda xs: np.concatenate(xs)) if np is not None else (lambda xs: [r for x in xs for r in x])
        print(f"complex CA RMSD {kabsch_rmsd(cat(ps), cat(rs)):.3f} A over "
              f"{sum(len(x) for x in ps)}; alone: " + ", ".join(alone))
        sys.exit(0)
    p, r, chainOrder = paired(ca(sys.argv[1]), ca(sys.argv[2] if len(sys.argv) > 2 else "fixtures/6mrr-crystal.pdb",
                                                  refChains[0]))
    steps = _steps(chainOrder)
    stats = f"{_median(steps):.3f} min {min(steps):.3f} max {max(steps):.3f}" if steps else "- min - max -"
    print(f"CA RMSD {kabsch_rmsd(p, r):.3f} A over {len(p)}   CA-CA median {stats}")


if __name__ == "__main__":
    main()
