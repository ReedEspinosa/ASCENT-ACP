"""GRASP-format kernel tables (V5 netCDF) -> per-channel, basis-integrated optics.

Conventions of the V5 files (folder README and GEOSmie_TOA convertkernels.py):
- ext, sca [1/um] are C/V at lambda0 = 0.340 um; at wavelength lam and the same
  x multiply by lambda0/lam. abs = ext - sca.
- Each stored value is the triangular-in-ln(x) (hat) basis average of the
  volume kernel, not a point sample. scama is sca-weighted, so sca * scama is
  the hat average of the angular volume kernel (C_sca/V) F_ij.
- scama is normalized so that 0.5 * int(F11 sin) = 1. Element order 11, 22, 33,
  44, 12, 34. mi is stored negative.

Integration against a size basis B_j (dV/dln r, unit integral) uses the
Galerkin pairing validated in ASCENT-ACP GRASP_KERNEL_PLAN.md: de-smooth the
node averages by the tridiagonal mass matrix, so the piecewise-linear
reconstruction is the L2 projection of the true kernel, then integrate. Both
steps are linear, so they collapse to one weight vector per (lambda, j) over
the 41 x-nodes, applied to every (shape, mr, mi, element, angle) at once.

Refractive-index interpolation: C1 cubic Hermite (three-point slopes) in mr
and in u = ln(1 + mi/M0). u is linear in mi near 0 (absorption is linear in mi)
and logarithmic above M0, matching the grid (0, 5e-4, 8.2e-4, ..., 0.5).
"""
from dataclasses import dataclass

import netCDF4
import numpy as np

KERNEL_V5 = ("/Users/wrespino/Synced/STG_AerosolModelExchange/GRASP-LUT-Export/"
             "GRASP-Kernels_netCDF-Versions/kernel-grasp-v1.1.3-integrated_V5.nc")
LAMBDA0_UM = 0.340
M0 = 5e-4
_ELEM_INDEX = {11: 0, 22: 1, 33: 2, 44: 3, 12: 4, 34: 5}


def mi_to_u(mi):
    return np.log1p(np.asarray(mi, float) / M0)


def u_to_mi(u):
    return M0 * np.expm1(np.asarray(u, float))


def _mass_matrix(lnx):
    """Row-normalized Galerkin mass matrix of hat functions on lnx (half hats
    at the ends): (M g)_i is the hat average of the piecewise-linear g."""
    n = lnx.size
    h = np.diff(lnx)
    m = np.zeros((n, n))
    norm = np.r_[h[0] / 2, (h[:-1] + h[1:]) / 2, h[-1] / 2]
    for i in range(n):
        if i > 0:
            m[i, i - 1] = h[i - 1] / 6
            m[i, i] += h[i - 1] / 3
        if i < n - 1:
            m[i, i + 1] = h[i] / 6
            m[i, i] += h[i] / 3
    return m / norm[:, None]


def _hat_matrix(nodes, t):
    """Hat functions on nodes evaluated at t: array (len(nodes), len(t))."""
    eye = np.eye(nodes.size)
    return np.array([np.interp(t, nodes, e, left=0.0, right=0.0) for e in eye])


def _hermite_weights(nodes, t):
    """Weights W, dW/dt (full length) such that f(t) = W @ f_nodes for the C1
    cubic Hermite interpolant with three-point slopes. t is clamped to range."""
    n = nodes.size
    t = float(np.clip(t, nodes[0], nodes[-1]))
    i = int(np.clip(np.searchsorted(nodes, t) - 1, 0, n - 2))
    h = nodes[i + 1] - nodes[i]
    s = (t - nodes[i]) / h

    def slope(k):
        # three-point (parabolic) derivative at node k, one-sided at the ends
        w = np.zeros(n)
        if k == 0:
            h1, h2 = nodes[1] - nodes[0], nodes[2] - nodes[0]
            w[0] = -(h1 + h2) / (h1 * h2)
            w[1] = h2 / (h1 * (h2 - h1))
            w[2] = -h1 / (h2 * (h2 - h1))
        elif k == n - 1:
            d1, d2 = nodes[-1] - nodes[-2], nodes[-1] - nodes[-3]
            w[-1] = (d1 + d2) / (d1 * d2)
            w[-2] = -d2 / (d1 * (d2 - d1))
            w[-3] = d1 / (d2 * (d2 - d1))
        else:
            hl, hr = nodes[k] - nodes[k - 1], nodes[k + 1] - nodes[k]
            w[k - 1] = -hr / (hl * (hl + hr))
            w[k] = (hr - hl) / (hl * hr)
            w[k + 1] = hl / (hr * (hl + hr))
        return w

    e_i = np.zeros(n)
    e_i[i] = 1.0
    e_j = np.zeros(n)
    e_j[i + 1] = 1.0
    m_i, m_j = slope(i), slope(i + 1)
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1
    h10 = s ** 3 - 2 * s ** 2 + s
    h01 = -2 * s ** 3 + 3 * s ** 2
    h11 = s ** 3 - s ** 2
    d00 = 6 * s ** 2 - 6 * s
    d10 = 3 * s ** 2 - 4 * s + 1
    d01 = -6 * s ** 2 + 6 * s
    d11 = 3 * s ** 2 - 2 * s
    w = h00 * e_i + h10 * h * m_i + h01 * e_j + h11 * h * m_j
    dw = (d00 * e_i + d10 * h * m_i + d01 * e_j + d11 * h * m_j) / h
    return w, dw


def _stencil(w, dw):
    nz = np.flatnonzero((w != 0) | (dw != 0))
    lo, hi = int(nz.min()), int(nz.max()) + 1
    return slice(lo, hi), w[lo:hi], dw[lo:hi]


class KernelFile:
    """The parts of a V5 kernel file needed for F11, F12, sca, abs, ext."""

    def __init__(self, path=KERNEL_V5, shapes=(0, 1), angles_deg=None):
        self.path = path
        with netCDF4.Dataset(path) as ds:
            self.mr = np.asarray(ds["mr"][:], float)
            self.mi = np.abs(np.asarray(ds["mi"][:], float))
            self.x = np.asarray(ds["x"][:], float)
            ang = np.asarray(ds["angle"][:], float)
            self.ratio = np.asarray(ds["ratio"][:], float)[list(shapes)]
            elems = list(np.asarray(ds["scattering_element"][:]))
            if [int(e) for e in elems] != [11, 22, 33, 44, 12, 34]:
                raise ValueError(f"unexpected element order {elems}")
            if angles_deg is None:
                aidx = np.arange(ang.size)
            else:
                req = np.asarray(angles_deg, float)
                aidx = np.array([int(np.flatnonzero(np.isclose(ang, a))[0]) for a in req])
            self.angles = ang[aidx]
            shp = list(shapes)
            ext = np.asarray(ds["ext"][shp], float)
            sca = np.asarray(ds["sca"][shp], float)
            scama = ds["scama"]
            p11 = np.asarray(scama[shp, :, :, :, _ELEM_INDEX[11], :], float)[..., aidx]
            p12 = np.asarray(scama[shp, :, :, :, _ELEM_INDEX[12], :], float)[..., aidx]
        self.u = mi_to_u(self.mi)
        self.lnx = np.log(self.x)
        # hat averages at lambda0: (shape, mr, mi, x[, angle])
        self.k_ext = ext
        self.k_sca = sca
        self.k_abs = ext - sca
        self.k11 = sca[..., None] * p11
        self.k12 = sca[..., None] * p12
        self._minv_t = np.linalg.inv(_mass_matrix(self.lnx)).T

    def basis_weights(self, wavelength_um, basis, nfine=6000):
        """Weights V (n_basis, n_x): integral of kernel x B_j = V[j] @ Kbar."""
        lo, hi = basis.support_lnr()
        shift = np.log(2 * np.pi / wavelength_um)
        if lo + shift < self.lnx[1] or hi + shift > self.lnx[-2]:
            raise ValueError("basis support outside the interior kernel nodes at "
                             f"{wavelength_um} um: x in [{np.exp(lo + shift):.3g}, "
                             f"{np.exp(hi + shift):.3g}]")
        lnr = np.linspace(lo, hi, nfine)
        b = basis.evaluate(lnr)                      # (j, f)
        phi = _hat_matrix(self.lnx, lnr + shift)     # (x, f)
        c = np.trapezoid(b[:, None, :] * phi[None, :, :], lnr, axis=-1)  # (j, x)
        return c @ self._minv_t.T                    # (j, x): (M^-T c_j)^T

    def channel(self, wavelength_um, basis):
        v = self.basis_weights(wavelength_um, basis) * (LAMBDA0_UM / wavelength_um)
        tabs = np.einsum("jx,smnx->sjmn", v, self.k_abs, optimize=True)
        # absorption is interpolated as abs/mi (smooth and finite as mi -> 0);
        # the mi ~ 0 node (abs = ext - sca there is round-off) is extrapolated
        # linearly in mi from the next two nodes
        g = np.empty_like(tabs)
        g[..., 1:] = tabs[..., 1:] / self.mi[1:]
        g[..., 0] = g[..., 1] + (g[..., 1] - g[..., 2]) * (self.mi[1] - self.mi[0]) / (self.mi[2] - self.mi[1])
        return ChannelTable(
            wavelength_um=float(wavelength_um), mr=self.mr, u=self.u,
            angles=self.angles, ratio=self.ratio, basis_names=basis.names,
            groups=basis.groups,
            t11=np.einsum("jx,smnxa->sjmna", v, self.k11, optimize=True),
            t12=np.einsum("jx,smnxa->sjmna", v, self.k12, optimize=True),
            tsca=np.einsum("jx,smnx->sjmn", v, self.k_sca, optimize=True),
            tabs_over_mi=g)


@dataclass
class ChannelTable:
    """Basis-integrated optics at one wavelength, per unit volume of each
    basis function [Mm^-1 per um^3 cm^-3]. Arrays are (shape, j, mr, mi[, angle])."""

    wavelength_um: float
    mr: np.ndarray
    u: np.ndarray
    angles: np.ndarray
    ratio: np.ndarray
    basis_names: tuple
    groups: tuple
    t11: np.ndarray
    t12: np.ndarray
    tsca: np.ndarray
    tabs_over_mi: np.ndarray

    def evaluate(self, mr, mi):
        """Optics per basis function at (mr, mi), with derivatives.

        Returns dict of arrays (shape, j[, angle]): 'x11', 'x12', 'sca', 'abs',
        'ext', and for each 'd<name>_dmr', 'd<name>_dmi'.
        """
        mi = max(float(mi), 0.0)
        wm, dwm = _hermite_weights(self.mr, mr)
        wu, dwu = _hermite_weights(self.u, float(mi_to_u(mi)))
        du_dmi = 1.0 / (M0 + mi)
        sm, wm, dwm = _stencil(wm, dwm)
        su, wu, dwu = _stencil(wu, dwu)
        out = {}
        for name, t in (("x11", self.t11), ("x12", self.t12), ("sca", self.tsca),
                        ("g", self.tabs_over_mi)):
            sub = t[:, :, sm, su]
            if t.ndim == 5:
                val = np.einsum("m,n,sjmna->sja", wm, wu, sub)
                dmr = np.einsum("m,n,sjmna->sja", dwm, wu, sub)
                dmi = np.einsum("m,n,sjmna->sja", wm, dwu, sub) * du_dmi
            else:
                val = np.einsum("m,n,sjmn->sj", wm, wu, sub)
                dmr = np.einsum("m,n,sjmn->sj", dwm, wu, sub)
                dmi = np.einsum("m,n,sjmn->sj", wm, dwu, sub) * du_dmi
            out[name] = val
            out["d" + name + "_dmr"] = dmr
            out["d" + name + "_dmi"] = dmi
        g, dg_dmr, dg_dmi = out.pop("g"), out.pop("dg_dmr"), out.pop("dg_dmi")
        out["abs"] = mi * g
        out["dabs_dmr"] = mi * dg_dmr
        out["dabs_dmi"] = g + mi * dg_dmi
        out["ext"] = out["sca"] + out["abs"]
        out["dext_dmr"] = out["dsca_dmr"] + out["dabs_dmr"]
        out["dext_dmi"] = out["dsca_dmi"] + out["dabs_dmi"]
        return out
