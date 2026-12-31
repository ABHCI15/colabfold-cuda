"""omm/nbtest's short-range forces (pairs + exceptions) against the numpy reference's.

  run omm/ref/check_shortrange.py <file.ommsys> [nbtest flags...] [--tol-force=X] [--tol-energy=X]

Gate (dev/omm.md:91-92): force rel RMS against the float64 reference is the fp32 floor, 8.1e-6 (DHFR) and
9.7e-6 (ApoA1); the energy is 4e-6 off at degree 7.  --tol-force defaults to 1e-5, the smallest round bound
over both documented force figures; --tol-energy to 4e-6, the documented energy figure.
"""
import sys, subprocess, tempfile, os, numpy as np; sys.path.insert(0, __file__.rsplit('/', 1)[0])
from nonbonded import load, short_range, exceptions
from esp import ESP
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path, argv = sys.argv[1], sys.argv[2:]
# our own flags are consumed here, not forwarded to nbtest
tol_f = next((float(a.split('=', 1)[1]) for a in argv if a.startswith('--tol-force=')), 1e-5)
if not np.isfinite(tol_f) or tol_f < 0:
    sys.exit("--tol-force must be finite and non-negative")
tol_e = next((float(a.split('=', 1)[1]) for a in argv if a.startswith('--tol-energy=')), 4e-6)
if not np.isfinite(tol_e) or tol_e < 0:
    sys.exit("--tol-energy must be finite and non-negative")
extra = [a for a in argv if not (a.startswith('--tol-force=') or a.startswith('--tol-energy='))]
c = next((float(a[4:]) for a in extra if a.startswith('--c=')), 9.99)
out = tempfile.mktemp(suffix='.bin')
r = subprocess.run([os.path.join(here, 'nbtest'), f'--system={path}', f'--out={out}', '--short', *extra], capture_output=True, text=True)
print(r.stdout.strip()); assert r.returncode == 0, r.stderr
b = open(out, 'rb').read(); n = np.frombuffer(b, '<i4', 1)[0]
F = np.frombuffer(b, '<f8', 3*n, 4).reshape(n, 3); E = np.frombuffer(b, '<f8', 1, 4 + 24*n)[0]; os.unlink(out)
d = load(path); esp = ESP(d['box'][0], d['rc'], c, 6, 12.0)
Es, Fs, npairs = short_range(d, esp, d['pos']); Ex, Fx = exceptions(d, esp, d['pos'])
Fr = Fs + Fx; Er = Es + Ex
rel = np.linalg.norm(F - Fr)/np.linalg.norm(Fr); worst = np.abs(F - Fr).max()
erel = abs(E - Er)/abs(Er)
print(f'numpy: {npairs} pairs, energy {Er:.3f}; GPU energy {E:.3f} (diff {E-Er:+.3f}, rel {erel:.1e}); '
      f'force rel RMS {rel:.2e}, worst atom component {worst:.3f} kJ/mol/nm (of max {np.abs(Fr).max():.0f})')

fails = []
if not np.all(np.isfinite(F)) or not np.isfinite(E):
    fails.append('nbtest returned non-finite forces or energy')
if not np.all(np.isfinite(Fr)) or not np.isfinite(Er):
    fails.append('the numpy reference is non-finite')
if not np.isfinite(rel) or rel > tol_f:
    fails.append(f'force rel RMS {rel:.2e} exceeds {tol_f:.1e}')
if not np.isfinite(erel) or erel > tol_e:
    fails.append(f'energy rel {erel:.1e} exceeds {tol_e:.1e}')
for m in fails:
    print(f'FAIL {m}')
print(f'{len(fails)} failed')
sys.exit(1 if fails else 0)
