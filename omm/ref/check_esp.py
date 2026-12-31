"""ESP against exact Ewald: self-consistency, then the parameter sweep recorded in dev/omm.md.

  run omm/ref/check_esp.py [--margin=X]

Gate: ewald_exact is self-consistent to 2.6e-9 in energy and 4.8e-10 in force (dev/omm.md:70).  The four rows
below are the four rows of the table at dev/omm.md:73-78, whose energy and force-rel-RMS figures are carried
here as EXPECTED.  --margin is the one number not taken from the repo: it is the multiple of each documented
figure a row may reach before it fails (default 1.5, so a row must stay within 1.5x what omm.md recorded).
"""
import numpy as np, sys, time; sys.path.insert(0, __file__.rsplit('/',1)[0])
from esp import ESP, ewald_exact
margin = next((float(a.split('=', 1)[1]) for a in sys.argv[1:] if a.startswith('--margin=')), 1.5)
if not np.isfinite(margin) or margin < 0:
    sys.exit("--margin must be finite and non-negative")
# dev/omm.md:70 - ewald_exact's own self-consistency
SELF_E, SELF_F = 2.6e-9, 4.8e-10
# dev/omm.md:73-78 - c, P, c1, oversampling, expected energy dE/|E|, expected force rel RMS
ROWS = [(9.99, 5, 9.99*1.1, 1.0, 5.4e-5, 9.4e-4),
        (9.99, 6, 12.0, 1.0, 2.1e-5, 3.4e-4),
        (11.68, 6, 13.0, 1.0, 4.2e-6, 1.6e-4),
        (14.08, 8, 16.0, 1.0, 5.6e-7, 1.1e-5)]
rng = np.random.default_rng(1)
L, N = 3.0, 300
x = []
while len(x) < N:
    p = rng.uniform(0, L, 3)
    if all(np.linalg.norm((p-o) - L*np.round((p-o)/L)) > 0.28 for o in x): x.append(p)
x = np.array(x); q = rng.choice([-1.0, 1.0], N); q -= q.mean()
E0, F0 = ewald_exact(x, q, L)
E1, F1 = ewald_exact(x, q, L, alpha=3.6, mmax=18)
dE_self = abs(E1 - E0); dF_self = np.linalg.norm(F1-F0)/np.linalg.norm(F0)
print(f'exact Ewald: E {E0:.8f}, self-consistency dE {E1-E0:.1e}, dF rel {dF_self:.1e}')
fails = []
if not (np.isfinite(E0) and np.all(np.isfinite(F0))):
    fails.append('exact Ewald returned non-finite energy or forces')
if not np.isfinite(dE_self) or dE_self > SELF_E * margin:
    fails.append(f'exact Ewald self-consistency energy {dE_self:.1e} exceeds {SELF_E:.1e} x {margin:g}')
if not np.isfinite(dF_self) or dF_self > SELF_F * margin:
    fails.append(f'exact Ewald self-consistency force {dF_self:.1e} exceeds {SELF_F:.1e} x {margin:g}')
for c, P, c1, os_, want_e, want_f in ROWS:
    esp = ESP(L, 0.9, c, P, c1, os=os_)
    t = time.time(); E, F = esp(x, q)
    de = abs(E-E0)/abs(E0); df = np.linalg.norm(F-F0)/np.linalg.norm(F0)
    print(f'c {c:5.2f} P {P} c1 {c1:5.2f} mesh {esp.nf}^3: dE/|E| {de:.1e}  force rel RMS {df:.1e}  ({time.time()-t:.1f}s)')
    if not (np.isfinite(E) and np.all(np.isfinite(F))):
        fails.append(f'c {c} P {P}: non-finite energy or forces')
        continue
    if not np.isfinite(de) or de > want_e * margin:
        fails.append(f'c {c} P {P}: dE/|E| {de:.1e} exceeds {want_e:.1e} x {margin:g} (dev/omm.md)')
    if not np.isfinite(df) or df > want_f * margin:
        fails.append(f'c {c} P {P}: force rel RMS {df:.1e} exceeds {want_f:.1e} x {margin:g} (dev/omm.md)')
for m in fails:
    print(f'FAIL {m}')
print(f'{len(fails)} failed')
sys.exit(1 if fails else 0)
