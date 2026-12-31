"""The prolate split's own identities, held to the bounds dev/omm.md:81 records.

  python omm/ref/check_prolate.py [--identity-tol 1e-5] [--mass-tol 1e-9] [--tail-tol 2e-4]

Defaults are round bounds over this repo's recorded figures (identity rel 9.2e-7, mass 1-7.2e-15,
tail past 1.2c 1.0e-4). Exits 1 if any bound is exceeded or any measured value is not finite.
"""
import argparse
import numpy as np, sys; sys.path.insert(0, __file__.rsplit('/',1)[0])
from prolate import Prolate, shape_for

def _tol(s):
    v = float(s)
    if not np.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f'tolerance must be finite and positive, got {s!r}')
    return v

ap = argparse.ArgumentParser()
ap.add_argument('--identity-tol', type=_tol, default=1e-5, help='max rel error of the 3D split identity')
ap.add_argument('--mass-tol', type=_tol, default=1e-9, help='max |unit-mass error| of chi, g(1) and chihat(0)')
ap.add_argument('--tail-tol', type=_tol, default=2e-4, help='max |chihat| past 1.2c')
a = ap.parse_args()
fails = []

def check(name, got, bound):
    """Record a failure for a non-finite measurement or one past its bound; return got."""
    if not np.isfinite(got):
        fails.append(f'{name} is not finite ({got})')
    elif got > bound:
        fails.append(f'{name} {got:.3e} exceeds {bound:.3e}')
    return got

for eps in (1e-3, 5e-4, 1e-4, 1e-5):
    c_eps = shape_for(eps)
    print(f'eps {eps:g}: c = {c_eps:.3f}')
    if not np.isfinite(c_eps):
        fails.append(f'shape_for({eps:g}) is not finite ({c_eps})')
P = Prolate(10.29)
mass, g1, ghalf = (P.w*P.pt).sum(), P.g(1.0), P.g(0.5)
print('mass check', mass, ' g(1)=', g1, ' g(0.5)=', ghalf)
# chi carries unit mass by construction and g saturates at 1 past the cutoff
check('|mass - 1|', abs(mass - 1.0), a.mass_tol)
check('|g(1) - 1|', abs(g1 - 1.0), a.mass_tol)
if not np.isfinite(ghalf):
    fails.append(f'g(0.5) is not finite ({ghalf})')
# chihat concentration: fraction of |chihat|^2 beyond c
k = np.linspace(0, 60, 6001); h = P.chihat(k)
tail = abs(h[k > 1.2*P.c]).max()
print('chihat(0)', h[0], ' |chihat(c)|', abs(P.chihat(P.c)), ' max |chihat| past 1.2c', tail)
check('|chihat(0) - 1|', abs(h[0] - 1.0), a.mass_tol)   # the k=0 transform is chi's mass
check('max |chihat| past 1.2c', tail, a.tail_tol)
# 3D identity: the long-range potential g(r/rc)/r is the inverse 3D transform of 4pi/k^2 chihat(k rc)
rc = 1.0
r = np.array([0.1, 0.3, 0.6, 0.9, 1.2])
kk = np.linspace(1e-6, 80, 400001)
phi = (2/np.pi) * np.trapezoid(P.chihat(kk*rc)[None, :] * np.sin(np.outer(r, kk)) / (kk[None, :]*r[:, None]), kk, axis=1)
g = np.array([P.g(x) for x in r/rc])/r
print('g(r/rc)/r :', np.round(g, 6))
print('FT^-1     :', np.round(phi, 6))
if not np.all(np.isfinite(g)) or not np.all(np.isfinite(phi)):
    fails.append(f'the split identity has non-finite terms: g(r/rc)/r {g}, FT^-1 {phi}')
else:
    check('split identity rel', float(np.abs(g - phi).max()/np.abs(g).max()), a.identity_tol)
for f in fails:
    print('FAIL', f)
print(f'{len(fails)} failed')
sys.exit(1 if fails else 0)
