"""OpenMM's NonbondedForce (PME method, no switch, no dispersion correction) with ESP electrostatics, in numpy.

Conventions, as OpenMM's:
- every exception pair is excluded from the ordinary pair sum; an exception carries its own chargeProd, sigma and
  epsilon and is computed with full 1/r and no cutoff (a pure exclusion has all three zero);
- the mesh sees every pair, excluded ones too, so the long-range part g(r/rc)/r of each excluded pair is removed;
- a net charge gets the neutralising background, as OpenMM's PME does;
- Lorentz-Berthelot: sigma = (si + sj)/2, epsilon = sqrt(ei ej); LJ truncated at the cutoff, unshifted.
"""
import numpy as np, struct
from scipy.spatial import cKDTree
from esp import ESP

ONE_4PI_EPS0 = 138.93545764438198   # kJ mol^-1 nm e^-2, OpenMM's

def load(path):
    with open(path, 'rb') as f:
        b = f.read()
    if len(b) < 52:
        raise ValueError(f'truncated nonbonded header: {len(b)} bytes (expected at least 52)')
    o = 0
    magic, N, E = struct.unpack_from('<3i', b, o); o += 12
    if magic != 0x4f4d4d31:
        raise ValueError(f'invalid nonbonded magic: 0x{magic & 0xffffffff:08x}')
    if N < 0 or E < 0:
        raise ValueError(f'negative nonbonded counts: N={N}, E={E}')
    expected = 60 + 72 * N + 32 * E
    if len(b) != expected:
        raise ValueError(f'nonbonded file size mismatch: got {len(b)} bytes, expected {expected} for N={N}, E={E}')
    box0, box1, box2, rc, tol = struct.unpack_from('<5d', b, o); o += 40
    if not np.isfinite(rc) or rc <= 0:
        raise ValueError(f'invalid cutoff rc={rc}')
    def arr(n, dt, shape=None):
        nonlocal o
        x = np.frombuffer(b, dt, n, o); o += x.nbytes
        return x.reshape(shape) if shape else x
    d = dict(N=N, box=np.array([box0, box1, box2]), rc=rc)
    d['pos'] = arr(3*N, '<f8', (N, 3)); d['q'] = arr(N, '<f8'); d['sig'] = arr(N, '<f8'); d['eps'] = arr(N, '<f8')
    d['ei'] = arr(E, '<i4'); d['ej'] = arr(E, '<i4'); d['eqq'] = arr(E, '<f8'); d['esig'] = arr(E, '<f8'); d['eeps'] = arr(E, '<f8')
    d['F'] = arr(3*N, '<f8', (N, 3)); d['E'] = struct.unpack_from('<d', b, o)[0]
    _validate_atom_params(d, d['pos'])
    _validate_exceptions(d)
    return d

def lj(r, sig, eps):
    sr6 = (sig/r)**6
    return 4*eps*(sr6*sr6 - sr6), 24*eps*(2*sr6*sr6 - sr6)/r   # energy, -dE/dr

def _validate_atom_params(d, x=None):
    N = int(d['N'])
    if N < 0:
        raise ValueError(f'negative atom count N={N}')
    rc = d['rc']
    if not np.isfinite(rc) or rc <= 0:
        raise ValueError(f'invalid cutoff rc={rc}')
    if x is not None:
        pos = np.asarray(x, dtype=float)
        if pos.shape != (N, 3) or not np.all(np.isfinite(pos)):
            raise ValueError(f'invalid or non-finite positions (expected shape ({N}, 3))')
    for key in ('q', 'sig', 'eps'):
        arr = np.asarray(d[key], dtype=float)
        if arr.shape != (N,) or not np.all(np.isfinite(arr)):
            raise ValueError(f'invalid or non-finite atom parameter {key!r}')
    if np.any(np.asarray(d['eps'], dtype=float) < 0):
        raise ValueError('negative atom epsilon in nonbonded parameters')

def _validate_exceptions(d):
    N = int(d['N'])
    if N < 0:
        raise ValueError(f'negative atom count N={N}')
    ei = np.asarray(d['ei'])
    ej = np.asarray(d['ej'])
    if not (np.issubdtype(ei.dtype, np.integer) and np.issubdtype(ej.dtype, np.integer)):
        raise ValueError('exception indices ei and ej must have integer dtype')
    if ei.ndim != 1 or ej.ndim != 1 or ei.shape != ej.shape:
        raise ValueError(f'exception index shape mismatch: ei={ei.shape}, ej={ej.shape}')
    E = len(ei)
    for key in ('eqq', 'esig', 'eeps'):
        arr = np.asarray(d[key], dtype=float)
        if arr.shape != (E,) or not np.all(np.isfinite(arr)):
            raise ValueError(f'invalid or non-finite exception parameter {key!r}')
    if np.any(np.asarray(d['eeps'], dtype=float) < 0):
        raise ValueError('negative exception epsilon in nonbonded parameters')
    if E > 0:
        if np.any((ei < 0) | (ei >= N) | (ej < 0) | (ej >= N)):
            raise ValueError(f'exception atom index out of range [0, {N})')
        if np.any(ei == ej):
            raise ValueError('self-exception pair (ei == ej) is not allowed')

def _cubic_box(d):
    box = np.asarray(d['box'], float)
    if box.shape != (3,) or not np.all(np.isfinite(box)) or np.any(box <= 0):
        raise ValueError(f'invalid box dimensions: {box}')
    if not np.allclose(box, box[0], rtol=1e-12, atol=1e-12):
        raise ValueError(f'non-cubic box {box.tolist()} is not supported by cubic ESP reference')
    return float(box[0])

def _wrap(x, L):
    w = np.mod(x, L)
    return np.where(w >= L, 0.0, w)

def short_range(d, esp, x):
    """the ordinary pairs: ESP short range + LJ inside the cutoff, exceptions left out"""
    _validate_atom_params(d, x)
    _validate_exceptions(d)
    N, L, rc = d['N'], _cubic_box(d), d['rc']
    t = cKDTree(_wrap(x, L), boxsize=L)
    P = t.query_pairs(rc, output_type='ndarray'); i, j = P[:, 0], P[:, 1]
    lo = np.minimum(d['ei'], d['ej']).astype(np.int64); hi = np.maximum(d['ei'], d['ej']).astype(np.int64)
    keep = ~np.isin(np.minimum(i, j).astype(np.int64)*N + np.maximum(i, j), lo*N + hi)
    i, j = i[keep], j[keep]
    dv = x[i] - x[j]; dv -= L*np.round(dv/L); r = np.sqrt((dv**2).sum(1))
    if not np.all(np.isfinite(r)) or np.any(r <= 0):
        raise ValueError('coincident or non-finite atom pair in short_range')
    s = r/rc
    g = esp.split.g(s); chi = esp.split.chi(s); qq = ONE_4PI_EPS0*d['q'][i]*d['q'][j]
    Ec = (qq*(1 - g)/r).sum(); fc = qq*((1 - g)/r**2 + 2*chi/(rc*r))
    El, fl = lj(r, 0.5*(d['sig'][i] + d['sig'][j]), np.sqrt(d['eps'][i]*d['eps'][j]))
    fr = (fc + fl)/r
    F = np.zeros((N, 3)); np.add.at(F, i, fr[:, None]*dv); np.add.at(F, j, -fr[:, None]*dv)
    return Ec + El.sum(), F, len(i)

def exceptions(d, esp, x):
    """each exception: its own Coulomb and LJ at full range, minus the mesh's g(r/rc)/r for the pair"""
    _validate_atom_params(d, x)
    _validate_exceptions(d)
    N, L, rc = d['N'], _cubic_box(d), d['rc']
    i, j = d['ei'], d['ej']
    dv = x[i] - x[j]; dv -= L*np.round(dv/L); r = np.sqrt((dv**2).sum(1))
    if not np.all(np.isfinite(r)) or np.any(r <= 0):
        raise ValueError('coincident or non-finite atom pair in exceptions')
    s = r/rc
    if not np.all(s < 1):
        raise ValueError('an exception pair past the cutoff: g(s) = 1 there, the formula below still holds but check')
    qmesh = ONE_4PI_EPS0*d['q'][i]*d['q'][j]
    g = esp.split.g(s); chi = esp.split.chi(s)
    E = (ONE_4PI_EPS0*d['eqq']/r).sum() - (qmesh*g/r).sum()
    # -d/dr [g/r] = g/r^2 - 2 chi/(rc r)
    fr = ONE_4PI_EPS0*d['eqq']/r**2 - qmesh*(g/r**2 - 2*chi/(rc*r))
    El, fl = lj(r, d['esig'], d['eeps']); m = d['eeps'] != 0
    E += El[m].sum(); fr = fr + np.where(m, fl, 0)
    fr /= r
    F = np.zeros((N, 3)); np.add.at(F, i, fr[:, None]*dv); np.add.at(F, j, -fr[:, None]*dv)
    return E, F

def nonbonded(d, esp):
    x = d['pos']
    L = _cubic_box(d)
    Es, Fs, npairs = short_range(d, esp, x)
    Ex, Fx = exceptions(d, esp, x)
    El, Fl = esp.long_range(_wrap(x, L), d['q'])
    Eself = -esp.split.chi(0.0)/d['rc']*(d['q']**2).sum()
    # a net charge Q: the uniform neutralising background, (Q^2/2V) lim_{k->0} (K_lr(k) - 4 pi/k^2)
    # = -(Q^2/2V) 2 pi rc^2 <x^2>_chi   (Ewald's -pi Q^2/(2 V alpha^2) is this with chi a Gaussian)
    sp = esp.split; x2 = (sp.w*sp.pt*sp.t**2).sum()
    Ebg = -(d['q'].sum())**2/(2*np.prod(d['box']))*2*np.pi*d['rc']**2*x2
    parts = dict(short=Es, exceptions=Ex, mesh=ONE_4PI_EPS0*El, self=ONE_4PI_EPS0*Eself, background=ONE_4PI_EPS0*Ebg)
    return sum(parts.values()), Fs + Fx + ONE_4PI_EPS0*Fl, parts, npairs
