"""ESP electrostatics, numpy reference (Gaussian units: E = 1/2 sum q_i q_j / r, cubic box).

The oracle the CUDA kernels are held to. Exact Ewald (ewald_exact) is the oracle for this.
"""
import math
import numpy as np
from scipy.special import erfc
from prolate import Prolate, psi0


def _check_positive_finite(name, val):
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive finite number, got bool {val!r}")
    try:
        v = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number, got {val!r}") from exc
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {val!r}")
    return v


def _check_int(name, val, min_value):
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value}, got {val!r}")
    iv = int(val)
    if iv < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}, got {val!r}")
    return iv


def _check_x(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"x must have shape (N, 3), got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite coordinates")
    return x


def _check_xq(x, q):
    x = _check_x(x)
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or q.shape[0] != x.shape[0]:
        raise ValueError(f"q must have shape ({x.shape[0]},), got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("q must contain only finite charges")
    return x, q


def pairs_min_image(x, L, rc):
    x = _check_x(x)
    L = _check_positive_finite("L", L)
    rc = _check_positive_finite("rc", rc)
    d = x[:, None, :] - x[None, :, :]
    d -= L * np.round(d / L)
    r = np.sqrt((d**2).sum(-1))
    if not np.all(np.isfinite(r)):
        raise ValueError("non-finite pair distance")
    i, j = np.where(np.triu(r < rc, 1))
    return i, j, d[i, j], r[i, j]

def ewald_exact(x, q, L, alpha=3.0, rcut=None, mmax=15):
    """Energy and forces by classical Ewald to ~1e-10 (real space one image, needs rcut <= L/2)."""
    x, q = _check_xq(x, q)
    L = _check_positive_finite("L", L)
    alpha = _check_positive_finite("alpha", alpha)
    if rcut is None:
        rcut = 0.5 * L * 0.999
    else:
        rcut = _check_positive_finite("rcut", rcut)
    mmax = _check_int("mmax", mmax, 0)
    N = len(q); F = np.zeros((N, 3))
    i, j, d, r = pairs_min_image(x, L, rcut)
    if np.any(r <= 0):
        raise ValueError("coincident atoms in ewald_exact")
    e_r = (q[i]*q[j]*erfc(alpha*r)/r).sum()
    fr = q[i]*q[j]*(erfc(alpha*r)/r**2 + 2*alpha/np.sqrt(np.pi)*np.exp(-(alpha*r)**2)/r) / r
    np.add.at(F, i, fr[:, None]*d); np.add.at(F, j, -fr[:, None]*d)
    m = np.arange(-mmax, mmax+1); M = np.stack(np.meshgrid(m, m, m, indexing='ij'), -1).reshape(-1, 3)
    M = M[(M != 0).any(1)]; k = 2*np.pi*M/L; k2 = (k**2).sum(1)
    A = 4*np.pi/k2*np.exp(-k2/(4*alpha**2))/L**3
    ph = x @ k.T
    S = (q[:, None]*np.exp(-1j*ph)).sum(0)
    e_k = 0.5*(A*np.abs(S)**2).sum()
    # dE/dr_i = q_i sum_k A k Im(conj(S) e^{-i k.r_i})
    F -= q[:, None]*((A[None, :]*np.imag(np.conj(S)[None, :]*np.exp(-1j*ph))) @ k)
    e_s = -alpha/np.sqrt(np.pi)*(q**2).sum()
    return e_r + e_k + e_s, F

class ESP:
    """rc: cutoff; c: split shape; P: window points a dimension; c1: window shape; nf: mesh (None: the paper's rule)."""
    def __init__(self, L, rc, c, P, c1, nf=None, os=1.0):
        L = _check_positive_finite("L", L)
        rc = _check_positive_finite("rc", rc)
        c = _check_positive_finite("c", c)
        c1 = _check_positive_finite("c1", c1)
        os = _check_positive_finite("os", os)
        P = _check_int("P", P, 1)
        if nf is not None:
            nf = _check_int("nf", nf, 1)
        else:
            raw_nf = os * c * L / (np.pi * rc)
            if not math.isfinite(raw_nf) or raw_nf <= 0.0:
                raise ValueError(f"derived mesh size is invalid: {raw_nf!r}")
            nf = int(np.ceil(raw_nf))
            if nf < 1:
                raise ValueError(f"derived mesh size must be >= 1, got {nf}")
        self.L, self.rc, self.P = L, rc, P
        self.split = Prolate(c); self.win = Prolate(c1)
        self.nf = nf
        self.h = L / self.nf
        self.half = P * self.h / 2
        n = self.nf; m = np.fft.fftfreq(n, 1.0/n)
        K = np.stack(np.meshgrid(m, m, m, indexing='ij'), -1) * 2*np.pi/L
        k = np.sqrt((K**2).sum(-1))
        # window transform, 1D: int psi(2x/(Ph)) e^{-ikx} dx = (Ph/2) * mass * chihat_win(k Ph/2)
        w1 = (P*self.h/2) * self.win.mass * self.win.chihat(np.abs(m)*2*np.pi/L*P*self.h/2)
        W = w1[:, None, None]*w1[None, :, None]*w1[None, None, :]
        with np.errstate(divide='ignore', invalid='ignore'):
            G = 4*np.pi/k**2 * self.split.chihat(k*rc)
        G[0, 0, 0] = 0
        self.G = G * self.h**6 / W**2 / L**3
        if not np.all(np.isfinite(self.G)):
            raise ValueError("non-finite reciprocal Green's function in ESP")

    def window(self, t):
        """phi and dphi/dt for 1D offsets t (any shape)"""
        s = 2*t/(self.P*self.h)
        return psi0(self.win.c, s), self.win.dpsi(s) * 2/(self.P*self.h)

    def stencil(self, x):
        x = _check_x(x)
        n, h, P = self.nf, self.h, self.P
        scaled = x/h - P/2 + 0.5
        if not np.all(np.isfinite(scaled)) or np.any(np.abs(scaled) >= 2**62):
            raise ValueError("coordinates exceed stencil grid index range")
        base = np.floor(scaled).astype(np.int64) + 0   # first grid index whose point is within the window
        offs = np.arange(P+1)
        idx = base[:, :, None] + offs[None, None, :]           # N,3,P+1
        t = x[:, :, None] - idx*h
        f, df = self.window(t)
        return idx % n, f, df

    def long_range(self, x, q):
        x, q = _check_xq(x, q)
        n = self.nf
        idx, f, df = self.stencil(x)
        N = len(q); Q = P1 = idx.shape[2]
        b = np.zeros((n, n, n))
        w = f[:, 0, :, None, None]*f[:, 1, None, :, None]*f[:, 2, None, None, :]
        I = idx[:, 0, :, None, None]; J = idx[:, 1, None, :, None]; K = idx[:, 2, None, None, :]
        np.add.at(b, (np.broadcast_to(I, w.shape), np.broadcast_to(J, w.shape), np.broadcast_to(K, w.shape)), q[:, None, None, None]*w)
        B = np.fft.fftn(b)
        E = 0.5 * (self.G * np.abs(B)**2).sum() / self.h**6 * self.h**6  # |S|^2 = h^6|B|^2/W^2, folded into G
        cgrid = np.real(np.fft.ifftn(self.G * B)) * n**3
        CL = cgrid[np.broadcast_to(I, w.shape), np.broadcast_to(J, w.shape), np.broadcast_to(K, w.shape)]
        gx = df[:, 0, :, None, None]*f[:, 1, None, :, None]*f[:, 2, None, None, :]
        gy = f[:, 0, :, None, None]*df[:, 1, None, :, None]*f[:, 2, None, None, :]
        gz = f[:, 0, :, None, None]*f[:, 1, None, :, None]*df[:, 2, None, None, :]
        F = -q[:, None]*np.stack([(g*CL).sum((1, 2, 3)) for g in (gx, gy, gz)], 1)
        return E, F

    def short_range(self, x, q):
        x, q = _check_xq(x, q)
        i, j, d, r = pairs_min_image(x, self.L, self.rc)
        if np.any(r <= 0):
            raise ValueError("coincident atoms in short_range")
        s = r/self.rc
        g = self.split.g(s); chi = self.split.chi(s)
        E = (q[i]*q[j]*(1-g)/r).sum()
        # -d/dr [(1-g)/r] = (1-g)/r^2 + 2 chi(s)/(rc r)
        fr = q[i]*q[j]*((1-g)/r**2 + 2*chi/(self.rc*r)) / r
        F = np.zeros((len(q), 3)); np.add.at(F, i, fr[:, None]*d); np.add.at(F, j, -fr[:, None]*d)
        return E, F

    def __call__(self, x, q):
        x, q = _check_xq(x, q)
        El, Fl = self.long_range(x, q); Es, Fs = self.short_range(x, q)
        Eself = -self.split.chi(0.0)/self.rc*(q**2).sum()
        return El + Es + Eself, Fl + Fs
