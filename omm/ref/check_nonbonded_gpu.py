"""omm/nbtest --mesh (the whole nonbonded force on the GPU) against the numpy ESP reference and against OpenMM.

  run omm/ref/check_nonbonded_gpu.py <file.ommsys> [nbtest flags...] [--tol-numpy=X] [--tol-pme=X]

Gate (dev/omm.md:128-129): held to the numpy reference at 8.1e-6 (DHFR) and 9.8e-6 (ApoA1) at the same
parameters, and to OpenMM's PME at 3.3e-4 (DHFR) and 2.9e-4 (ApoA1).  --tol-numpy defaults to 1e-5, the
smallest round bound over both documented numpy figures; --tol-pme to 4e-4, which bounds both documented PME
figures and the cuPotential figures recorded beside them (3.9e-4 and 3.6e-4, dev/omm.md:129-130).
"""
import sys, subprocess, tempfile, os, numpy as np; sys.path.insert(0, __file__.rsplit('/', 1)[0])
from nonbonded import load, nonbonded
from esp import ESP
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path, argv = sys.argv[1], sys.argv[2:]
# our own flags are consumed here, not forwarded to nbtest
tol_numpy = next((float(a.split('=', 1)[1]) for a in argv if a.startswith('--tol-numpy=')), 1e-5)
if not np.isfinite(tol_numpy) or tol_numpy < 0:
    sys.exit("--tol-numpy must be finite and non-negative")
tol_pme = next((float(a.split('=', 1)[1]) for a in argv if a.startswith('--tol-pme=')), 4e-4)
if not np.isfinite(tol_pme) or tol_pme < 0:
    sys.exit("--tol-pme must be finite and non-negative")
extra = [a for a in argv if not (a.startswith('--tol-numpy=') or a.startswith('--tol-pme='))]
arg = lambda k, d: next((type(d)(a.split('=', 1)[1]) for a in extra if a.startswith(f'--{k}=')), d)
out = tempfile.mktemp(suffix='.bin')
r = subprocess.run([os.path.join(here, 'nbtest'), f'--system={path}', f'--out={out}', *extra], capture_output=True, text=True)
print(r.stdout.strip()); assert r.returncode == 0, r.stderr
nm = [int(v) for v in r.stdout.split('mesh ')[1].split(' (')[0].split(' x ')]
b = open(out, 'rb').read(); n = np.frombuffer(b, '<i4', 1)[0]
F = np.frombuffer(b, '<f8', 3*n, 4).reshape(n, 3); E = np.frombuffer(b, '<f8', 1, 4 + 24*n)[0]; os.unlink(out)
d = load(path)
scale = arg('scale', 1.0)
if scale != 1.0:   # nbtest --scale: the box and the positions scaled after the engine's setup (setBox); OpenMM's reference is for the unscaled
    d['box'] = d['box'] * scale; d['pos'] = d['pos'] * scale
rel = lambda a, b: np.linalg.norm(a - b)/np.linalg.norm(b)

fails = []
if not np.all(np.isfinite(F)) or not np.isfinite(E):
    fails.append('nbtest returned non-finite forces or energy')
checked = []
if len(set(d['box'])) == 1 and len(set(nm)) == 1:
    esp = ESP(d['box'][0], d['rc'], arg('c', 9.99), arg('P', 5), arg('c1', 12.0), nf=nm[0])
    Er, Fr, parts, _ = nonbonded(d, esp)
    rnum = rel(F, Fr)
    print(f'GPU vs numpy (same ESP parameters): energy {E:.2f} vs {Er:.2f} (diff {E-Er:+.3f}), force rel RMS {rnum:.2e}')
    if not np.all(np.isfinite(Fr)) or not np.isfinite(Er):
        fails.append('the numpy reference is non-finite')
    elif not np.isfinite(rnum) or rnum > tol_numpy:
        fails.append(f'GPU vs numpy force rel RMS {rnum:.2e} exceeds {tol_numpy:.1e}')
    checked.append('numpy')
else:
    print('(the numpy reference takes a cubic box: OpenMM only)')
if scale == 1.0:
    rpme = rel(F, d['F'])
    print(f'GPU vs OpenMM PME (the export):     energy {E:.2f} vs {d["E"]:.2f} (diff {E-d["E"]:+.3f}), force rel RMS {rpme:.2e}')
    if not np.isfinite(rpme) or rpme > tol_pme:
        fails.append(f'GPU vs OpenMM PME force rel RMS {rpme:.2e} exceeds {tol_pme:.1e}')
    checked.append('PME')
if not checked:
    fails.append('no comparison was exercised (non-cubic box and --scale != 1): nothing was gated')
for m in fails:
    print(f'FAIL {m}')
print(f'{len(fails)} failed')
sys.exit(1 if fails else 0)
