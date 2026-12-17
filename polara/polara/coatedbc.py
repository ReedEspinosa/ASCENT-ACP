"""Coated black carbon as a forward-model error term (ERROR_MODEL.md Sect. 6.1d).

The retrieval assumes homogeneous particles. Black carbon (BC) inside a
weakly absorbing shell scatters differently from a homogeneous particle of the
same bulk composition, and a homogeneous fit turns that difference into a
bias of mr (about +0.01 per 1 % core volume for concentric cores in every
particle; scripts/fme_coated.py). The data cannot tell the two apart, so the
mixing state is not retrieved. Instead the difference enters the error budget:
its angular signature, scaled by the SP2 BC volume, is a low-rank term of the
measurement covariance with a mean (a data correction) and a variance.

Signature: s = y(coated population) - y(homogeneous reference) for ln F11, DoLP
and, where an integrating nephelometer sets the level, ln b_sca; the reference has the same size distribution, the same bulk
(volume-mixed) real index and the same absorption coefficient. The absorption
rows are zero: the PSAP measures absorption whatever the morphology, and the
retrieved mi is the effective value that reproduces it.

Two mixing states bracket the unknown:
  A  concentric cores of volume fraction f in every fine-mode particle;
  B  the same BC concentrated in a fraction w_conc of the fine volume
     (core fraction f / w_conc), the rest BC-free.
With amplitude a (0: no morphology effect, e.g. external BC; 1: concentric
cores) and concentration c (0: state A, 1: state B),
  dy = a [(1 - c) s_A + c s_B],
linearized about (a0, c0) with sigmas (sa, sc): mean a0 s_m, covariance
sa^2 s_m s_m^T + (a0 sc)^2 (s_B - s_A)(s_B - s_A)^T, s_m = (1 - c0) s_A + c0 s_B.

Speed: the signatures are assembled per cycle from precomputed exact-Mie
tables (BHCOAT for the coated particles, BHMIE for the homogeneous side) per
fine size bin, shell index and core fraction, so a cycle costs well under 1 ms.
The homogeneous reference is expanded to first order about the shell material:
K_h(n_bulk, k_eff) = K_h(n_s, 0) + dK/dn (n_bulk - n_s) + dK/dk k_eff.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import coated as _coated
from . import mie
from .instruments import ri_weights

M_BC = complex(1.95, 0.79)            # Bond & Bergstrom (2006), wavelength-independent
RHO_BC = 1.8                          # g cm^-3 (the SP2 archive's assumption)
NS_GRID = np.round(np.arange(1.40, 1.701, 0.05), 2)
FC_GRID = np.array([0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32])
CACHE = Path(__file__).resolve().parents[1] / "data" / "coated"
_DN, _DK = 0.005, 0.005


def particle(r, wl, theta, m_shell, fc=0.0, m_core=M_BC):
    """Per unit particle volume [1/um]: C_abs/V, the angular kernels X11, X12, and C_sca/V."""
    k = 2.0 * np.pi / wl
    vol = 4.0 / 3.0 * np.pi * r ** 3
    area = np.pi * r ** 2
    if fc > 0:
        qe, qs, s11, s12 = _coated.coated(k * r * fc ** (1.0 / 3.0), k * r, m_core, m_shell, theta)
    else:
        qe, qs, s11, s12 = mie.mie(k * r, m_shell, theta)
    return ((qe - qs) * area / vol, 4.0 * np.pi * s11 / (k ** 2 * vol), 4.0 * np.pi * s12 / (k ** 2 * vol),
            qs * area / vol)


def _grid(basis, n_per_bin):
    """ln r grid over the support of the 'fine' basis functions; nodes fall on grid points."""
    jf = np.flatnonzero(np.array(basis.groups) == "fine")
    lnn = np.log(basis.nodes)
    top = min(jf[-1] + 1, lnn.size - 1)
    lnr = np.concatenate([np.linspace(lnn[i], lnn[i + 1], n_per_bin, endpoint=False) for i in range(top)]
                         + [lnn[top:top + 1]])
    return jf, lnr, basis.evaluate(lnr)[jf]


def build_tables(fm, n_per_bin=16, m_core=M_BC):
    """Exact-Mie tables per phase channel and fine bin [Mm^-1 per um^3 cm^-3].

    d11, d12 (j, ns, fc, angle): coated minus shell-only homogeneous kernels;
    abs_c (j, ns, fc): coated absorption; dn11, dn12 (j, ns, angle) and
    dk11, dk12 (j, ns, angle), dkabs (j, ns): derivatives of the homogeneous
    kernels with respect to n and k at (n_s, 0).
    Scattering channels have ds, dns, dks (the same for C_sca, no angle axis)
    in place of the angular tables. Phase channels without angles are skipped.
    """
    jf, lnr, B = _grid(fm.basis, n_per_bin)
    r = np.exp(lnr)

    def integ(a):                                   # (nr[, angle]) -> (j[, angle])
        return np.trapezoid(B.reshape(B.shape + (1,) * (a.ndim - 1)) * a[None], lnr, axis=1)

    def pop(wl, theta, m, fc=0.0):
        rows = [particle(ri, wl, theta, m, fc, m_core) for ri in r]
        return (integ(np.array([q[0] for q in rows])), integ(np.array([q[1] for q in rows])),
                integ(np.array([q[2] for q in rows])))

    out = {}
    for c in fm.instrument.phase:
        wl, th = c.wavelength_um, c.angles_deg
        if not th.size:
            continue
        shp = (jf.size, NS_GRID.size)
        t = dict(d11=np.zeros(shp + (FC_GRID.size, th.size)), d12=np.zeros(shp + (FC_GRID.size, th.size)),
                 abs_c=np.zeros(shp + (FC_GRID.size,)), dn11=np.zeros(shp + (th.size,)),
                 dn12=np.zeros(shp + (th.size,)), dk11=np.zeros(shp + (th.size,)),
                 dk12=np.zeros(shp + (th.size,)), dkabs=np.zeros(shp))
        for i, ns in enumerate(NS_GRID):
            _, h11, h12 = pop(wl, th, complex(ns, 0.0))
            _, p11, p12 = pop(wl, th, complex(ns + _DN, 0.0))
            _, m11, m12 = pop(wl, th, complex(ns - _DN, 0.0))
            ka, k11, k12 = pop(wl, th, complex(ns, _DK))
            t["dn11"][:, i], t["dn12"][:, i] = (p11 - m11) / (2 * _DN), (p12 - m12) / (2 * _DN)
            t["dk11"][:, i], t["dk12"][:, i] = (k11 - h11) / _DK, (k12 - h12) / _DK
            t["dkabs"][:, i] = ka / _DK
            for q, fc in enumerate(FC_GRID):
                ca, c11, c12 = pop(wl, th, complex(ns, 0.0), fc)
                t["d11"][:, i, q], t["d12"][:, i, q], t["abs_c"][:, i, q] = c11 - h11, c12 - h12, ca
        out[c.name] = t

    def coef(wl, m, fc=0.0):
        rows = [particle(ri, wl, np.array([90.0]), m, fc, m_core) for ri in r]
        return integ(np.array([q[0] for q in rows])), integ(np.array([q[3] for q in rows]))

    for c in fm.instrument.scattering:
        wl, shp = c.wavelength_um, (jf.size, NS_GRID.size)
        t = dict(ds=np.zeros(shp + (FC_GRID.size,)), abs_c=np.zeros(shp + (FC_GRID.size,)),
                 dns=np.zeros(shp), dks=np.zeros(shp), dkabs=np.zeros(shp))
        for i, ns in enumerate(NS_GRID):
            h = coef(wl, complex(ns, 0.0))[1]
            t["dns"][:, i] = (coef(wl, complex(ns + _DN, 0.0))[1] - coef(wl, complex(ns - _DN, 0.0))[1]) / (2 * _DN)
            ka, ks = coef(wl, complex(ns, _DK))
            t["dkabs"][:, i], t["dks"][:, i] = ka / _DK, (ks - h) / _DK
            for q, fc in enumerate(FC_GRID):
                ca, cs = coef(wl, complex(ns, 0.0), fc)
                t["ds"][:, i, q], t["abs_c"][:, i, q] = cs - h, ca
        out[c.name] = t
    return jf, out


def _key(fm, n_per_bin, m_core):
    h = hashlib.sha1()
    for a in (fm.basis.nodes, NS_GRID, FC_GRID, [m_core.real, m_core.imag, n_per_bin, _DN, _DK]):
        h.update(np.asarray(a, float).tobytes())
    h.update("|".join(fm.basis.groups).encode())
    for c in fm.instrument.phase:
        h.update(np.asarray([c.wavelength_um], float).tobytes() + np.asarray(c.angles_deg, float).tobytes())
    for c in fm.instrument.scattering:
        h.update(b"sca" + np.asarray([c.wavelength_um], float).tobytes())
    return h.hexdigest()[:12]


def load_tables(fm, n_per_bin=16, m_core=M_BC, build=True):
    """Cached tables for this forward model (data/coated/coated_<key>.npz)."""
    f = CACHE / f"coated_{_key(fm, n_per_bin, m_core)}.npz"
    if f.exists():
        z = np.load(f)
        names = [c.name for c in fm.instrument.phase if len(c.angles_deg)] + [c.name for c in fm.instrument.scattering]
        return z["jf"], {n: {k.split(":", 1)[1]: z[k].astype(float) for k in z.files if k.startswith(n + ":")}
                         for n in names}
    if not build:
        raise FileNotFoundError(f)
    jf, tabs = build_tables(fm, n_per_bin, m_core)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, jf=jf, **{f"{n}:{k}": v.astype(np.float32) for n, t in tabs.items() for k, v in t.items()})
    return jf, tabs


def _lin(grid, v):
    """Clamped linear interpolation: index and weights of the bracketing nodes."""
    v = float(np.clip(v, grid[0], grid[-1]))
    i = int(np.clip(np.searchsorted(grid, v) - 1, 0, grid.size - 2))
    t = (v - grid[i]) / (grid[i + 1] - grid[i])
    return i, 1.0 - t, t


@dataclass
class CoatedBC:
    """Per-cycle coated-BC signatures and covariance terms for one forward model."""
    fm: object
    amplitude: tuple = (0.5, 0.5)       # (a0, sigma_a): 0 no morphology effect, 1 concentric cores
    concentration: tuple = (0.5, 0.5)   # (c0, sigma_c): 0 cores in every particle, 1 in w_conc of the volume
    w_conc: float = 0.2
    f_max: float = 0.2                  # cap on the BC volume fraction of the fine mode
    m_core: complex = M_BC
    n_per_bin: int = 16

    def __post_init__(self):
        self.jf, self.tables = load_tables(self.fm, self.n_per_bin, self.m_core)
        self._lnfc = np.log(FC_GRID)

    def _delta(self, t, V, ns, f, w, parts=(("d11", "dn11", "dk11"), ("d12", "dn12", "dk12"))):
        """dX11, dX12 (angle) of state (f, w) against the homogeneous reference; parts names the tables."""
        fc = f / w
        i, a0, a1 = _lin(NS_GRID, ns)
        q, b0, b1 = _lin(self._lnfc, np.log(max(fc, 1e-12)))
        scale = fc / float(np.clip(fc, FC_GRID[0], FC_GRID[-1]))   # linear in fc below the grid

        def at(name):                                # (j, ns, fc, ...) -> (j, ...), linear in ln fc of D/fc
            g = t[name]
            fcg = FC_GRID.reshape((1, 1, -1) + (1,) * (g.ndim - 3))
            gg = (a0 * g[:, i] + a1 * g[:, i + 1]) / fcg[:, 0]
            return (b0 * gg[:, q] + b1 * gg[:, q + 1]) * float(np.clip(fc, FC_GRID[0], FC_GRID[-1])) * scale

        def hom(name):                               # (j, ns, ...) -> (j, ...)
            return a0 * t[name][:, i] + a1 * t[name][:, i + 1]

        dn = f * (self.m_core.real - ns)
        k_eff = (V @ (w * at("abs_c"))) / (V @ hom("dkabs"))
        return tuple(V @ (w * at(d) - dn * hom(n) - k_eff * hom(k)) for d, n, k in parts) + (k_eff,)

    def signatures(self, x, bc_vol):
        """Full-length observation-space signatures of states A and B at state x.

        bc_vol: BC volume concentration [um^3 cm^-3] on the state's basis. Returns
        (s_A, s_B, f) with f the BC volume fraction of the fine mode that was used.
        """
        fm, lay = self.fm, self.fm.layout
        x = np.asarray(x, float)
        V = np.exp(x[lay.s_lnV])[self.jf]
        vf = float(V.sum())
        f = float(np.clip(bc_vol / vf, 0.0, self.f_max)) if np.isfinite(bc_vol) and vf > 0 else 0.0
        sA, sB = np.zeros(fm.ny), np.zeros(fm.ny)
        if f <= 0:
            return sA, sB, 0.0
        y0 = fm(x, jacobian=False)
        n_ph = sum(fm.n_obs_phase)
        off = 0
        for ci, c in enumerate(fm.instrument.phase):
            na = fm.n_obs_phase[ci]
            if not na:
                continue
            il, idd = slice(off, off + na), slice(n_ph + off, n_ph + off + na)
            x11, D = np.exp(y0[il]), y0[idd]
            ns = (x[lay.s_mr][ci] - f * self.m_core.real) / (1.0 - f)
            for s, w in ((sA, 1.0), (sB, self.w_conc)):
                d11, d12, _ = self._delta(self.tables[c.name], V, ns, f, w)
                s[il] = d11 / x11
                s[idd] = (-d12 - D * d11) / x11
            off += na
        node = {c.name: x[lay.s_mr][ci] for ci, c in enumerate(fm.instrument.phase)}
        for k, c in zip(range(fm.s_sca.start, fm.s_sca.stop), fm.instrument.scattering):
            mr = sum(w * node[n] for n, w in ri_weights(c))
            ns = (mr - f * self.m_core.real) / (1.0 - f)
            for s, w in ((sA, 1.0), (sB, self.w_conc)):
                s[k] = self._delta(self.tables[c.name], V, ns, f, w, parts=(("ds", "dns", "dks"),))[0] / np.exp(y0[k])
        return sA, sB, f

    def terms(self, x, bc_vol):
        """Mean data shift and covariance columns [(vector, sigma), ...] for a cycle."""
        sA, sB, f = self.signatures(x, bc_vol)
        a0, sa = self.amplitude
        c0, sc = self.concentration
        sm = (1.0 - c0) * sA + c0 * sB
        return a0 * sm, [(sm, sa), (sB - sA, a0 * sc)], f
