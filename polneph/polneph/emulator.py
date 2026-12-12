"""Linearized emulator of the as-run PI-Neph2 (SEAC4RS 2016) data reduction.

generate(): true instrument -> per-pixel image signals
    I_{n,k}(x) = chi_k G_n xi [a^t_{n,k}(x) (X + q^t_{n,k} Y) + b_{n,k}(x)]
    X, Y = chamber-condition aerosol + Rayleigh F11, F12 at the true angle.
reduce(): what the archive processing did
    divide by chi_c (back beam), subtract b, solve the 2x2 for X, Y with the
    calibration (a^c, q^c, theta^c), STP-scale (1000 hPa), subtract Rayleigh
    (as-run constants), bin to 1 deg (least-squares line within +-0.5 deg)
    and stitch the beams with linear weights across the overlap.
The archive took P11 from a chi-on run and DoLP from a chi-off run (P12
rescaled by P11_on / P11_off, so DoLP = DoLP_off exactly): both are emulated.

The calibration slope absorbs part of any q or theta error, because it was
fitted against Rayleigh theory with the same q^c and theta^c:
    a^c = a^t Z(theta^t, q^t) / Z(theta^c, q^c) (1 + da),  Z = P11_R + q P12_R.

templates() perturbs one instrument parameter at a time (central finite
differences) about a given aerosol phase matrix and returns the change of the
archived (ln F11, DoLP) on the output grid per unit parameter. Persistent
parameters are emulated with chi re-solved from the overlap (chi_c adapts,
as the per-pair chi solve does); per-cycle ones with chi_c fixed (the solved
chi was smoothed in time and does not follow fast changes).
"""
from dataclasses import dataclass

import numpy as np

T0, P0 = 273.15, 1.0e5                 # PI-Neph STP (inephConstants)
SIGMA_AIR = {671: 5.434, 532: 14.02, 473: 22.61}   # Mm^-1 at T0, P0 (as run, rev ~1236)
RHO_AIR = {671: 0.032, 532: 0.033, 473: 0.034}


def rayleigh(theta_deg, wl_nm):
    """Air Rayleigh X11, X12 at STP [Mm^-1, 4 pi normalization]."""
    rho = RHO_AIR[wl_nm]
    d = (1 - rho) / (1 + rho / 2)
    c = np.cos(np.deg2rad(theta_deg))
    p11 = d * 0.75 * (1 + c ** 2) + (1 - d)
    p12 = -d * 0.75 * (1 - c ** 2)
    return SIGMA_AIR[wl_nm] * p11, SIGMA_AIR[wl_nm] * p12


def _legendre(s, order):
    return [np.ones_like(s), s, 1.5 * s ** 2 - 0.5][order]


@dataclass(frozen=True)
class Param:
    name: str
    sigma: float
    persistent: bool         # True: per calibration/mechanical period (chi re-solved)
    shared: bool = False     # True: same physical parameter in every channel (geometry)
    dolp_only: bool = False  # affects only the chi-off (DoLP) run


def default_params(wl_nm, chi_dolp_sigma=None):
    """Parameter catalogue with starting 1-sigma values (ERROR_MODEL.md Sect. 3)."""
    lvl = {671: 0.15, 532: 0.05, 473: 0.30}[wl_nm]        # per-cycle level jitter (stage 1 only)
    lvl_p = {671: 0.05, 532: 0.05, 473: 0.05}[wl_nm]      # persistent level after the CRD spectral factors
    g = {671: 0.04, 532: 0.03, 473: 0.05}[wl_nm]
    # chi-off DoLP term: the campaign test found no chi signature in the DoLP (ERROR_MODEL 6.1b)
    cd = 0.02 if chi_dolp_sigma is None else chi_dolp_sigma
    p = [Param("xi", lvl, False), Param("G", g, False), Param("chi_cycle", 0.02, False),
         Param("inh_n1", 0.01, False), Param("inh_n2", 0.01, False),
         Param("inh_e0", 0.005, False), Param("inh_e1", 0.005, False),
         Param("a_gain", lvl_p, True),   # persistent level after the reference pre-pass (Sect. 4)
         Param("chi_bias", {671: 0.10, 532: 0.05, 473: 0.10}[wl_nm], True),   # back-beam level left by the chi solve
         Param("a_shape_f1", 0.02, True), Param("a_shape_f2", 0.02, True),
         Param("a_shape_b1", 0.02, True), Param("a_shape_b2", 0.02, True),
         Param("C_f", 0.03, True), Param("C_b", 0.03, True),
         Param("eta_off_f", np.deg2rad(3.0), True, True), Param("eta_off_b", np.deg2rad(3.0), True, True),
         Param("eta_slope_f", np.deg2rad(1.0), True, True), Param("eta_slope_b", np.deg2rad(1.0), True, True),
         Param("theta_off_f", 0.7, True, True), Param("theta_off_b", 0.7, True, True),
         Param("theta_str_f", 0.5, True, True), Param("theta_str_b", 0.5, True, True),
         Param("chi_dolp", cd, True, False, True)]
    for k in ("f", "b"):
        for n in (1, 2):
            p.append(Param(f"qstar_n{n}_{k}", 0.05, True))
            p.append(Param(f"ustar_n{n}_{k}", 0.05, True))
    return p


class Emulator:
    def __init__(self, cal, angles_out):
        self.cal = cal
        self.wl = cal.wavelength_nm
        self.angles = np.asarray(angles_out, float)
        self.beams = {"f": cal.fwd, "b": cal.back}
        # beam coordinate for smooth modes: normalized pixel position in [-1, 1]
        x = cal.xpix
        self.sx = 2 * (x - x.min()) / (x.max() - x.min()) - 1
        # position along the chamber (pixel proxy): cot(theta_F) is ~ distance from the
        # lens foot point; both beams share x (theta_F + theta_B ~ 180 deg at the same x)
        s = 1.0 / np.tan(np.deg2rad(np.clip(cal.fwd.theta, 1.0, 179.0)))
        ok = cal.fwd.ok | cal.back.ok
        self.s_pos = 2 * (s - s[ok].min()) / (s[ok].max() - s[ok].min()) - 1
        self.W, self.cover = self._binning_matrix()

    # ---- processing operators -------------------------------------------------
    def _bin_rows(self, theta, ok):
        rows = np.zeros((self.angles.size, theta.size))
        have = np.zeros(self.angles.size, bool)
        for i, a in enumerate(self.angles):
            sel = ok & (np.abs(theta - a) <= 0.5)
            if sel.sum() < 3:
                continue
            t = theta[sel]
            tm = t.mean()
            den = ((t - tm) ** 2).sum()
            rows[i, sel] = 1.0 / sel.sum() + (t - tm) * (a - tm) / den
            have[i] = True
        return rows, have

    def _binning_matrix(self):
        rf, hf = self._bin_rows(self.cal.fwd.theta, self.cal.fwd.ok)
        rb, hb = self._bin_rows(self.cal.back.theta, self.cal.back.ok)
        lo, hi = self.cal.overlap
        wf = np.where(self.angles <= lo, 1.0, np.where(self.angles >= hi, 0.0,
                      (hi - self.angles) / max(hi - lo, 1e-9)))
        wf = np.where(hf & ~hb, 1.0, np.where(hb & ~hf, 0.0, wf))
        W = np.hstack([wf[:, None] * rf, (1 - wf)[:, None] * rb])
        return W, hf | hb

    # ---- instrument -------------------------------------------------------------
    def _q(self, beam, n, p):
        k = "f" if beam is self.cal.fwd else "b"
        eta_t = beam.eta + p.get(f"eta_off_{k}", 0.0) + p.get(f"eta_slope_{k}", 0.0) * self.sx
        qs = beam.qstar[n] + p.get(f"qstar_n{n + 1}_{k}", 0.0)
        us = beam.ustar[n] + p.get(f"ustar_n{n + 1}_{k}", 0.0)
        # perturb about the as-used q (poly2 eta) so that p = 0 reproduces it exactly
        dq = (qs * np.cos(2 * eta_t) + us * np.sin(2 * eta_t)
              - (beam.qstar[n] * np.cos(2 * beam.eta) + beam.ustar[n] * np.sin(2 * beam.eta)))
        return beam.q[n] + dq

    def generate(self, f11, f12, p, T, P, chi_true):
        """Per-beam (I1, I2) for aerosol F11(theta), F12(theta) callables [Mm^-1, STP]."""
        out = {}
        kap_t = (T0 / (T * (1 + p.get("dT", 0.0)))) * (P * (1 + p.get("dP", 0.0)) / P0)
        for k, beam in self.beams.items():
            th_c = beam.theta
            th_t = th_c + p.get(f"theta_off_{k}", 0.0) + p.get(f"theta_str_{k}", 0.0) * self.sx
            n_inh = 1 + p.get("inh_n1", 0.0) * self.s_pos + p.get("inh_n2", 0.0) * _legendre(self.s_pos, 2)
            e_inh = p.get("inh_e0", 0.0) + p.get("inh_e1", 0.0) * self.s_pos
            r11t, r12t = rayleigh(th_t, self.wl)
            r11c, r12c = rayleigh(th_c, self.wl)
            q_t = [self._q(beam, n, p) for n in (0, 1)]
            # calibration distortion r_n = Z(theta_t, q_t) / Z(theta_c, q_c) of the Rayleigh fit;
            # smooth_slope.m: slope_n = P_n * S(x) with the shape S from the strong image
            # and P_n from the pixels where both images are strong (top 30% of Z1*Z2)
            zc = [r11c + beam.q[n] * r12c for n in (0, 1)]
            rr = [(r11t + q_t[n] * r12t) / zc[n] for n in (0, 1)]
            strong = int(np.argmax([zc[n][beam.ok].mean() for n in (0, 1)]))
            prod = zc[0] * zc[1]
            top = beam.ok & (prod >= np.percentile(prod[beam.ok], 70))
            imgs = []
            for n in (0, 1):
                distortion = rr[strong] * np.mean(rr[n][top] / rr[strong][top])
                da = 0.0
                if k == "f":
                    da = p.get("a_shape_f1", 0.0) * self.sx + p.get("a_shape_f2", 0.0) * _legendre(self.sx, 2)
                else:
                    da = p.get("a_shape_b1", 0.0) * self.sx + p.get("a_shape_b2", 0.0) * _legendre(self.sx, 2)
                da = da + p.get("a_gain", 0.0)
                if n == 1:
                    da = da + p.get(f"C_{k}", 0.0)
                a_t = beam.slope[n] / distortion / (1 + da)
                aer = n_inh * (1 + (e_inh if n == 1 else 0.0))
                X = kap_t * (aer * f11(th_t) + r11t)
                Y = kap_t * (aer * f12(th_t) + r12t)
                g = (1 + p.get("G", 0.0)) if n == 1 else 1.0
                chi = chi_true * (1 + p.get("chi_cycle", 0.0)) if k == "b" else 1.0
                imgs.append(chi * g * (1 + p.get("xi", 0.0)) * (a_t * (X + q_t[n] * Y) + beam.offset[n]))
            out[k] = imgs
        return out

    def reduce(self, imgs, T, P, chi_mode, chi_fixed=1.0):
        """Archive-like X11, X12 on the output grid (Mm^-1, STP, Rayleigh subtracted)."""
        kap_c = (T0 / T) * (P / P0)
        xy = {}
        for k, beam in self.beams.items():
            u = [(imgs[k][n] - beam.offset[n]) / beam.slope[n] for n in (0, 1)]
            Y = (u[0] - u[1]) / (beam.q[0] - beam.q[1])
            X = u[0] - beam.q[0] * Y
            xy[k] = [X, Y]
        if chi_mode == "solve":
            chi = self._solve_chi(xy)
        else:
            chi = chi_fixed
        xy["b"] = [xy["b"][0] / chi, xy["b"][1] / chi]
        res = []
        for idx, rfun in ((0, 0), (1, 1)):
            parts = []
            for k, beam in self.beams.items():
                r = rayleigh(beam.theta, self.wl)[rfun]
                parts.append(xy[k][idx] / kap_c - r)
            res.append(self.W @ np.concatenate(parts))
        return res[0], res[1]

    def _solve_chi(self, xy):
        f, b = self.cal.fwd, self.cal.back
        lo, hi = self.cal.overlap
        if hi - lo >= 5.0:
            grid = np.linspace(lo, hi, max(int((hi - lo) / 0.1), 5))
            sf = np.argsort(f.theta[f.ok])
            sb = np.argsort(b.theta[b.ok])
            xf = np.interp(grid, f.theta[f.ok][sf], xy["f"][0][f.ok][sf])
            xb = np.interp(grid, b.theta[b.ok][sb], xy["b"][0][b.ok][sb])
            return float(np.median(xb / xf))
        # small overlap: linear extrapolation of each beam over 5 deg to the midpoint
        mid = 0.5 * (lo + hi)
        sel_f = f.ok & (f.theta >= f.theta[f.ok].max() - 5.0)
        sel_b = b.ok & (b.theta <= b.theta[b.ok].min() + 5.0)
        pf = np.polyfit(f.theta[sel_f], xy["f"][0][sel_f], 1)
        pb = np.polyfit(b.theta[sel_b], xy["b"][0][sel_b], 1)
        return float(np.polyval(pb, mid) / np.polyval(pf, mid))

    # ---- archive emulation and templates -----------------------------------------
    def archive(self, f11, f12, p, T, P, chi_true=1.0, chi_mode_p11="fixed"):
        imgs = self.generate(f11, f12, p, T, P, chi_true)
        x11_on, _ = self.reduce(imgs, T, P, chi_mode_p11, chi_fixed=chi_true)
        x11_off, x12_off = self.reduce(imgs, T, P, "fixed", chi_fixed=1.0)
        return np.log(x11_on), -x12_off / x11_off

    def templates(self, lnf11, dolp, T, P, params, chi_true=1.0, rel_step=1e-3):
        """dict name -> (d lnF11, d DoLP) on self.angles per unit parameter.
        lnf11, dolp: smoothed measured values on self.angles (NaN outside coverage)."""
        ok = self.cover & np.isfinite(lnf11) & np.isfinite(dolp)
        a = self.angles[ok]
        lf, dl = lnf11[ok], dolp[ok]

        def f11(t):
            return np.exp(np.interp(t, a, lf))

        def f12(t):
            return -np.interp(t, a, dl) * f11(t)

        out = {}
        for prm in params:
            if prm.sigma == 0.0:
                continue
            h = rel_step * (prm.sigma if prm.sigma > 0 else 1.0)
            mode = "solve" if prm.persistent else "fixed"
            if prm.name == "chi_bias":
                # error of the solved chi (time-smoothed, overlap-limited): back-beam level in P11
                imgs = self.generate(f11, f12, {}, T, P, chi_true)
                lp = np.log(self.reduce(imgs, T, P, "fixed", chi_fixed=chi_true * (1 + h))[0])
                lm = np.log(self.reduce(imgs, T, P, "fixed", chi_fixed=chi_true * (1 - h))[0])
                out[prm.name] = ((lp - lm) / (2 * h), np.zeros_like(lp))
                continue
            if prm.name == "chi_dolp":
                # chi-off DoLP when the true back-beam factor departs from 1
                lp = self.archive(f11, f12, {}, T, P, chi_true=1 + h)
                lm = self.archive(f11, f12, {}, T, P, chi_true=1 - h)
                out[prm.name] = (np.zeros_like(lp[0]), (lp[1] - lm[1]) / (2 * h))
                continue
            lp = self.archive(f11, f12, {prm.name: h}, T, P, chi_true, mode)
            lm = self.archive(f11, f12, {prm.name: -h}, T, P, chi_true, mode)
            out[prm.name] = ((lp[0] - lm[0]) / (2 * h), (lp[1] - lm[1]) / (2 * h))
        for k in ("dT", "dP"):
            lp = self.archive(f11, f12, {k: rel_step}, T, P, chi_true)
            lm = self.archive(f11, f12, {k: -rel_step}, T, P, chi_true)
            out[k] = ((lp[0] - lm[0]) / (2 * rel_step), (lp[1] - lm[1]) / (2 * rel_step))
        return out
