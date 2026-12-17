"""Forward model: state -> (ln F11, DoLP per phase channel, b_abs) with Jacobian.

State (see StateLayout):
  lnV[j]        ln volume concentration of size-basis function j [um^3 cm^-3]
  zns[group]    logit of the non-spherical volume fraction of each size group
                (GRASP "sphericity" SPH = 1 - sigmoid(zns)); or, with
  fns[group]    shape="linear", the non-spherical volume fraction itself in [0, 1]
                (the forward model is linear in it; no saturation at SPH -> 1)
  mr[c], lnmi[c] refractive index at each phase channel's wavelength
  lngain[c]     optional per-channel multiplicative gain on F11 and F12
                (laser power / calibration level nuisance; DoLP unaffected)

Observables, concatenated in this order: for each phase channel ln X11 on its
angles, then for each phase channel DoLP = -X12/X11, then ln b_sca per scattering
channel (none for the PI-Neph), then b_abs per absorption channel [Mm^-1]. X11 = b_sca * F11 with 0.5 * int(F11 sin) = 1, i.e. the PI-Neph
archive's SCAT * P11.
"""
from dataclasses import dataclass

import numpy as np

from . import kernels as kn
from .instruments import ri_weights


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class StateLayout:
    basis_names: tuple
    groups: tuple            # size group per basis function
    group_names: tuple       # distinct groups with a shape parameter
    channels: tuple          # phase-channel names
    fit_gain: bool = False
    shape_linear: bool = False

    def __post_init__(self):
        names = [f"lnV:{b}" for b in self.basis_names]
        names += [f"{'fns' if self.shape_linear else 'zns'}:{g}" for g in self.group_names]
        names += [f"mr:{c}" for c in self.channels]
        names += [f"lnmi:{c}" for c in self.channels]
        if self.fit_gain:
            names += [f"lngain:{c}" for c in self.channels]
        self.names = tuple(names)
        self.index = {n: i for i, n in enumerate(names)}
        nb, ng, nc = len(self.basis_names), len(self.group_names), len(self.channels)
        self.s_lnV = slice(0, nb)
        self.s_zns = slice(nb, nb + ng)
        self.s_mr = slice(nb + ng, nb + ng + nc)
        self.s_lnmi = slice(nb + ng + nc, nb + ng + 2 * nc)
        self.s_gain = slice(nb + ng + 2 * nc, nb + ng + 3 * nc) if self.fit_gain else None

    @property
    def n(self):
        return len(self.names)

    def pack(self, lnV, zns, mr, lnmi, lngain=None):
        parts = [np.asarray(lnV, float), np.asarray(zns, float),
                 np.asarray(mr, float), np.asarray(lnmi, float)]
        if self.fit_gain:
            parts.append(np.zeros(len(self.channels)) if lngain is None else np.asarray(lngain, float))
        return np.concatenate(parts)


class ForwardModel:
    """Builds channel tables for an instrument and evaluates y(x), J(x)."""

    def __init__(self, instrument, basis, kernel_file=None, fit_gain=False, kernel_path=kn.KERNEL_V5,
                 shape="logit"):
        self.instrument = instrument
        self.basis = basis
        angles = np.unique(np.concatenate([c.angles_deg for c in instrument.phase]))
        kf = kernel_file or kn.KernelFile(kernel_path, shapes=(0, 1), angles_deg=angles)
        self._angle_pos = {c.name: np.searchsorted(kf.angles, c.angles_deg) for c in instrument.phase}
        self.tables = {c.name: kf.channel(c.wavelength_um, basis) for c in instrument.phase}
        self.abs_tables = {a.name: kf.channel(a.wavelength_um, basis) for a in instrument.absorption}
        self.sca_tables = {a.name: kf.channel(a.wavelength_um, basis) for a in instrument.scattering}
        group_names = tuple(dict.fromkeys(basis.groups))
        self.layout = StateLayout(basis.names, basis.groups, group_names,
                                  tuple(c.name for c in instrument.phase), fit_gain, shape == "linear")
        lnr = np.linspace(np.log(1e-3), np.log(100.0), 6000)
        shape = basis.evaluate(lnr)
        self._reff = shape.sum(1) / (shape * np.exp(-lnr)).sum(1)      # effective radius of each size function
        self._gidx = np.array([group_names.index(g) for g in basis.groups])
        self.n_obs_phase = [len(c.angles_deg) for c in instrument.phase]
        ns, na = len(instrument.scattering), len(instrument.absorption)
        self.ny = 2 * sum(self.n_obs_phase) + ns + na
        self.s_abs = slice(self.ny - na, self.ny)
        self.s_sca = slice(self.ny - na - ns, self.ny - na)
        self.obs_labels = self._labels()

    def _labels(self):
        lab = []
        for kind in ("lnF11", "DoLP"):
            for c in self.instrument.phase:
                lab += [(kind, c.name, float(a)) for a in c.angles_deg]
        lab += [("lnbsca", a.name, np.nan) for a in self.instrument.scattering]
        lab += [("babs", a.name, np.nan) for a in self.instrument.absorption]
        return lab

    def shape_fraction(self, x):
        """Non-spherical volume fraction per group and its derivative w.r.t. the state."""
        z = np.asarray(x, float)[self.layout.s_zns]
        if self.layout.shape_linear:
            return np.clip(z, 0.0, 1.0), np.ones_like(z)
        f = _sigmoid(z)
        return f, f * (1.0 - f)

    def _mix(self, arr, fns):
        """Mix sphere/spheroid per basis function: arr (shape, j, ...) -> (j, ...)."""
        f = fns[self._gidx].reshape((-1,) + (1,) * (arr.ndim - 2))
        return (1.0 - f) * arr[0] + f * arr[1], arr[1] - arr[0]

    def __call__(self, x, jacobian=True):
        lay = self.layout
        x = np.asarray(x, float)
        V = np.exp(x[lay.s_lnV])
        zns = x[lay.s_zns]
        fns, dfns = self.shape_fraction(x)
        mr = x[lay.s_mr]
        mi = np.exp(x[lay.s_lnmi])
        gain = x[lay.s_gain] if lay.fit_gain else np.zeros(len(lay.channels))
        nb, ng = len(V), len(zns)

        lnf, dolp, jl, jd = [], [], [], []
        ri = {}
        for ci, c in enumerate(self.instrument.phase):
            o = self.tables[c.name].evaluate(mr[ci], mi[ci])
            ri[c.name] = ci
            pos = self._angle_pos[c.name]
            k11, d11 = self._mix(o["x11"][..., pos], fns)          # (j, a)
            k12, d12 = self._mix(o["x12"][..., pos], fns)
            x11 = V @ k11
            x12 = V @ k12
            D = -x12 / x11
            lnf.append(np.log(x11) + gain[ci])
            dolp.append(D)
            if not jacobian:
                continue
            na = pos.size
            J11 = np.zeros((na, lay.n))      # dX11/dx
            J12 = np.zeros((na, lay.n))
            J11[:, lay.s_lnV] = (V[:, None] * k11).T
            J12[:, lay.s_lnV] = (V[:, None] * k12).T
            for gi in range(ng):
                sel = self._gidx == gi
                J11[:, lay.s_zns.start + gi] = dfns[gi] * (V[sel] @ d11[sel])
                J12[:, lay.s_zns.start + gi] = dfns[gi] * (V[sel] @ d12[sel])
            dk11_mr, _ = self._mix(o["dx11_dmr"][..., pos], fns)
            dk12_mr, _ = self._mix(o["dx12_dmr"][..., pos], fns)
            dk11_mi, _ = self._mix(o["dx11_dmi"][..., pos], fns)
            dk12_mi, _ = self._mix(o["dx12_dmi"][..., pos], fns)
            J11[:, lay.s_mr.start + ci] = V @ dk11_mr
            J12[:, lay.s_mr.start + ci] = V @ dk12_mr
            J11[:, lay.s_lnmi.start + ci] = mi[ci] * (V @ dk11_mi)
            J12[:, lay.s_lnmi.start + ci] = mi[ci] * (V @ dk12_mi)
            jlnf = J11 / x11[:, None]
            if lay.fit_gain:
                jlnf[:, lay.s_gain.start + ci] = 1.0
            jl.append(jlnf)
            jd.append((-J12 - D[:, None] * J11) / x11[:, None])

        def integrated(channels, tables, key):
            """Coefficients that are integrals over angle, with their rows of the Jacobian."""
            val, rows = [], []
            for a in channels:
                nodes = [(ri[c], w) for c, w in ri_weights(a)]
                mr_a = sum(w * mr[ci] for ci, w in nodes)
                mi_a = (mi[nodes[0][0]] if len(nodes) == 1 else
                        float(np.exp(sum(w * x[lay.s_lnmi.start + ci] for ci, w in nodes))))
                o = tables[a.name].evaluate(mr_a, mi_a)
                ka, dka = self._mix(o[key], fns)                     # (j,)
                val.append(V @ ka)
                if jacobian:
                    row = np.zeros(lay.n)
                    row[lay.s_lnV] = V * ka
                    for gi in range(ng):
                        sel = self._gidx == gi
                        row[lay.s_zns.start + gi] = dfns[gi] * (V[sel] @ dka[sel])
                    dr = V @ self._mix(o[f"d{key}_dmr"], fns)[0]
                    di = mi_a * (V @ self._mix(o[f"d{key}_dmi"], fns)[0])
                    for ci, w in nodes:
                        row[lay.s_mr.start + ci] = w * dr
                        row[lay.s_lnmi.start + ci] = w * di
                    rows.append(row)
            return np.asarray(val), rows

        babs, ja = integrated(self.instrument.absorption, self.abs_tables, "abs")
        bsca, js = integrated(self.instrument.scattering, self.sca_tables, "sca")
        y = np.concatenate(lnf + dolp + [np.log(bsca), babs])
        if not jacobian:
            return y
        js = [r / b for r, b in zip(js, bsca)]
        J = np.vstack(jl + jd + ([np.vstack(js)] if js else []) + ([np.vstack(ja)] if ja else []))
        return y, J

    def products(self, x):
        """Derived optics per phase channel: b_sca, b_abs, b_ext, SSA; plus
        volume, SPH and effective radius per group."""
        lay = self.layout
        V = np.exp(x[lay.s_lnV])
        fns, _ = self.shape_fraction(x)
        mr, mi = x[lay.s_mr], np.exp(x[lay.s_lnmi])
        out = {}
        for ci, c in enumerate(self.instrument.phase):
            o = self.tables[c.name].evaluate(mr[ci], mi[ci])
            sca = V @ self._mix(o["sca"], fns)[0]
            ab = V @ self._mix(o["abs"], fns)[0]
            out[c.name] = dict(b_sca=sca, b_abs=ab, b_ext=sca + ab, ssa=sca / (sca + ab),
                               mr=mr[ci], mi=mi[ci])
        out["volume"] = {g: float(V[self._gidx == gi].sum()) for gi, g in enumerate(lay.group_names)}
        out["sph"] = {g: float(1.0 - fns[gi]) for gi, g in enumerate(lay.group_names)}
        out["reff"] = {g: float(V[self._gidx == gi].sum() / (V / self._reff)[self._gidx == gi].sum())   # um
                       for gi, g in enumerate(lay.group_names)}
        return out
