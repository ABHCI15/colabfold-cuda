"""omm/nbtest --mesh (the whole nonbonded force on the GPU) against the numpy ESP reference and against OpenMM.

  run omm/ref/check_nonbonded_gpu.py <file.ommsys> [nbtest flags...] [--tol-numpy=X] [--tol-pme=X]

Gate (dev/omm.md:128-129): held to the numpy reference at 8.1e-6 (DHFR) and 9.8e-6 (ApoA1) at the same
parameters, and to OpenMM's PME at 3.3e-4 (DHFR) and 2.9e-4 (ApoA1).  --tol-numpy defaults to 1e-5, the
smallest round bound over both documented numpy figures; --tol-pme to 4e-4, which bounds both documented PME
figures and the cuPotential figures recorded beside them (3.9e-4 and 3.6e-4, dev/omm.md:129-130).
"""
import math, os, subprocess, sys, tempfile, numpy as np

REF_DIR = os.path.dirname(os.path.abspath(__file__))
if REF_DIR not in sys.path:
    sys.path.insert(0, REF_DIR)

from nonbonded import load, nonbonded
from esp import ESP


def parse_mesh(stdout):
    parts = stdout.split('mesh ', 1)
    if len(parts) < 2:
        raise ValueError('nbtest output missing mesh dimensions')
    spec = parts[1].splitlines()[0].split(' (', 1)[0].strip()
    dims = [tok.strip() for tok in spec.split(' x ')]
    if len(dims) != 3:
        raise ValueError(f'expected 3 mesh dimensions, got {spec!r}')
    try:
        nm = [int(v) for v in dims]
    except ValueError as exc:
        raise ValueError(f'non-integer mesh dimensions in {spec!r}') from exc
    if any(v <= 0 for v in nm):
        raise ValueError(f'mesh dimensions must be positive, got {nm}')
    return nm


def read_nbtest_bin(path, expected_n=None):
    with open(path, 'rb') as f:
        b = f.read()
    if len(b) < 12:
        raise ValueError(f'truncated nbtest binary output: {len(b)} bytes (expected at least 12)')
    n = int(np.frombuffer(b, '<i4', 1)[0])
    if n < 0:
        raise ValueError(f'negative atom count in nbtest binary output: {n}')
    if expected_n is not None and n != expected_n:
        raise ValueError(f'nbtest atom count {n} does not match system N={expected_n}')
    expected_size = 4 + 24 * n + 8
    if len(b) != expected_size:
        raise ValueError(f'nbtest binary output size {len(b)} does not match expected {expected_size} for n={n}')
    F = np.frombuffer(b, '<f8', 3 * n, 4).reshape(n, 3).copy()
    E = float(np.frombuffer(b, '<f8', 1, 4 + 24 * n)[0])
    return n, F, E


def rel_rms(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f'shape mismatch in rel_rms: {a.shape} vs {b.shape}')
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float('nan')
    diff = float(np.linalg.norm(a - b))
    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        return 0.0 if diff == 0.0 else float('inf')
    return diff / denom


def _parse_flag(flags, key, cast, default):
    prefix = f'--{key}='
    raw = next((a.split('=', 1)[1] for a in flags if a.startswith(prefix)), None)
    if raw is None:
        return default
    try:
        return cast(raw)
    except ValueError:
        sys.exit(f'--{key} must be a valid {cast.__name__}, got {raw!r}')


def main(argv=None):
    here = os.path.dirname(REF_DIR)
    cli = sys.argv[1:] if argv is None else list(argv)
    if not cli or cli[0].startswith('-'):
        sys.exit('usage: check_nonbonded_gpu.py <file.ommsys> [nbtest flags...] [--tol-numpy=X] [--tol-pme=X]')
    path, flags = cli[0], cli[1:]
    # our own flags are consumed here, not forwarded to nbtest
    tol_numpy = _parse_flag(flags, 'tol-numpy', float, 1e-5)
    if not math.isfinite(tol_numpy) or tol_numpy < 0:
        sys.exit('--tol-numpy must be finite and non-negative')
    tol_pme = _parse_flag(flags, 'tol-pme', float, 4e-4)
    if not math.isfinite(tol_pme) or tol_pme < 0:
        sys.exit('--tol-pme must be finite and non-negative')
    extra = [a for a in flags if not (a.startswith('--tol-numpy=') or a.startswith('--tol-pme='))]
    scale = _parse_flag(extra, 'scale', float, 1.0)
    if not math.isfinite(scale) or scale <= 0:
        sys.exit('--scale must be finite and positive')
    c_val = _parse_flag(extra, 'c', float, 9.99)
    if not math.isfinite(c_val) or c_val <= 0:
        sys.exit('--c must be finite and positive')
    p_val = _parse_flag(extra, 'P', int, 5)
    if p_val < 1:
        sys.exit('--P must be >= 1')
    c1_val = _parse_flag(extra, 'c1', float, 12.0)
    if not math.isfinite(c1_val) or c1_val <= 0:
        sys.exit('--c1 must be finite and positive')

    d = load(path)
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, 'nbtest.bin')
        r = subprocess.run([os.path.join(here, 'nbtest'), f'--system={path}', f'--out={out}', *extra],
                           capture_output=True, text=True)
        if r.stdout.strip():
            print(r.stdout.strip())
        if r.returncode != 0:
            detail = (r.stderr or '').strip()
            raise RuntimeError(f'nbtest exited with code {r.returncode}' + (f': {detail}' if detail else ''))
        nm = parse_mesh(r.stdout)
        _, F, E = read_nbtest_bin(out, expected_n=d['N'])

    if scale != 1.0:   # nbtest --scale: the box and the positions scaled after the engine's setup (setBox); OpenMM's reference is for the unscaled
        d['box'] = d['box'] * scale
        d['pos'] = d['pos'] * scale

    fails = []
    if not np.all(np.isfinite(F)) or not np.isfinite(E):
        fails.append('nbtest returned non-finite forces or energy')
    checked = []
    if len(set(d['box'])) == 1 and len(set(nm)) == 1:
        esp = ESP(d['box'][0], d['rc'], c_val, p_val, c1_val, nf=nm[0])
        Er, Fr, parts, _ = nonbonded(d, esp)
        rnum = rel_rms(F, Fr)
        print(f'GPU vs numpy (same ESP parameters): energy {E:.2f} vs {Er:.2f} (diff {E-Er:+.3f}), force rel RMS {rnum:.2e}')
        if not np.all(np.isfinite(Fr)) or not np.isfinite(Er):
            fails.append('the numpy reference is non-finite')
        elif not np.isfinite(rnum) or rnum > tol_numpy:
            fails.append(f'GPU vs numpy force rel RMS {rnum:.2e} exceeds {tol_numpy:.1e}')
        checked.append('numpy')
    else:
        print('(the numpy reference takes a cubic box: OpenMM only)')
    if scale == 1.0:
        rpme = rel_rms(F, d['F'])
        print(f'GPU vs OpenMM PME (the export):     energy {E:.2f} vs {d["E"]:.2f} (diff {E-d["E"]:+.3f}), force rel RMS {rpme:.2e}')
        if not np.isfinite(rpme) or rpme > tol_pme:
            fails.append(f'GPU vs OpenMM PME force rel RMS {rpme:.2e} exceeds {tol_pme:.1e}')
        checked.append('PME')
    if not checked:
        fails.append('no comparison was exercised (non-cubic box and --scale != 1): nothing was gated')
    for m in fails:
        print(f'FAIL {m}')
    print(f'{len(fails)} failed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
