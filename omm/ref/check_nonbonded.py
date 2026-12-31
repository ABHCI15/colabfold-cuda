"""ESP nonbonded (numpy) against OpenMM's own PME forces at 1e-6, on an exported system.

  run omm/ref/check_nonbonded.py <file.ommsys> [--tol=X]

("at 1e-6" above is the ewaldErrorTolerance OpenMM's PME reference was exported with, not a comparison bound.)
Gate (dev/omm.md:132): from the numpy sweep on DHFR, P = 6 reaches 2.95e-4 against OpenMM's PME; P = 4 cannot
beat 4e-4.  Both rows below are P = 6, so --tol defaults to 4e-4, the repo's own next figure above the 2.95e-4
achieved at this window.  Only the c 9.99 / P 6 / c1 12 row has a directly sourced figure; the c 11.68 row is
bounded by the same tolerance without one.
"""
import sys, time, numpy as np; sys.path.insert(0, __file__.rsplit('/', 1)[0])
from nonbonded import load, nonbonded
from esp import ESP
argv = sys.argv[1:]
tol = next((float(a.split('=', 1)[1]) for a in argv if a.startswith('--tol=')), 4e-4)
if not np.isfinite(tol) or tol < 0:
    sys.exit("--tol must be finite and non-negative")
pos = [a for a in argv if not a.startswith('--')]
d = load(pos[0]); L = d['box'][0]
fails = []
if not np.allclose(d['box'], L):
    fails.append(f'the numpy reference takes a cubic box, got {d["box"]}')
else:
    for c, P, c1 in [(9.99, 6, 12.0), (11.68, 6, 13.0)]:
        esp = ESP(L, d['rc'], c, P, c1)
        t = time.time(); E, F, parts, n = nonbonded(d, esp)
        rel = np.linalg.norm(F - d['F'])/np.linalg.norm(d['F'])
        print(f'c {c} P {P} mesh {esp.nf}^3: E {E:.2f} vs OpenMM {d["E"]:.2f} (diff {E-d["E"]:+.2f}), force rel RMS {rel:.2e}, '
              f'{n} pairs, {time.time()-t:.0f}s  ' + ' '.join(f'{k} {v:.1f}' for k, v in parts.items()))
        if not np.all(np.isfinite(F)) or not np.isfinite(E):
            fails.append(f'c {c} P {P}: non-finite reference forces or energy')
        elif not np.isfinite(rel) or rel > tol:
            fails.append(f'c {c} P {P}: force rel RMS {rel:.2e} exceeds {tol:.1e}')
for m in fails:
    print(f'FAIL {m}')
print(f'{len(fails)} failed')
sys.exit(1 if fails else 0)
