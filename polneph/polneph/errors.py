"""Measurement-error covariance.

Stage 1 (this module, placeholder): per channel and observable,
    S = s_white^2 I + s_ar1^2 R_AR1(ell) + s_common^2 11^T,
plus a PSAP block (relative + floor, correlated across wavelength). The
physical model of ERROR_MODEL.md (emulator templates per error source) will
replace build() behind the same interface: S for the masked observation
vector of one cycle, from measured quantities.
"""
from dataclasses import dataclass, field

import numpy as np


def ar1_corr(angles_deg, ell_deg):
    a = np.asarray(angles_deg, float)
    return np.exp(-np.abs(a[:, None] - a[None, :]) / ell_deg)


@dataclass
class ChannelErrors:
    lnf_white: float
    lnf_ar1: float
    lnf_common: float
    dolp_white: float
    dolp_ar1: float
    dolp_common: float
    ell_deg: float = 8.0


# Starting values: SEAC4RS per-sample scatter (A.14 C4) and the 2019 JGR
# budgets (532: 6% / 0.06; 473 and 671: 20% / 0.09).
STAGE1_SEAC4RS = {
    "b473": ChannelErrors(0.02, 0.06, 0.18, 0.02, 0.07, 0.03),
    "g532": ChannelErrors(0.015, 0.03, 0.05, 0.015, 0.045, 0.02),
    "r671": ChannelErrors(0.02, 0.06, 0.18, 0.02, 0.07, 0.03),
}


@dataclass
class Stage1Covariance:
    channels: dict = field(default_factory=lambda: dict(STAGE1_SEAC4RS))
    abs_rel: float = 0.20
    abs_floor: float = 0.5            # Mm^-1 at the averaging time
    abs_corr: float = 0.9             # correlation of the relative part across wavelength
    include_common: bool = True       # set False when lngain is a state element

    def build(self, fm, y_meas, mask=None):
        """Covariance of the full observation vector (then masked)."""
        blocks_l, blocks_d = [], []
        for c in fm.instrument.phase:
            e = self.channels[c.name]
            a = c.angles_deg
            r = ar1_corr(a, e.ell_deg)
            one = np.ones((a.size, a.size)) if self.include_common else 0.0
            blocks_l.append(e.lnf_white ** 2 * np.eye(a.size) + e.lnf_ar1 ** 2 * r
                            + e.lnf_common ** 2 * one)
            blocks_d.append(e.dolp_white ** 2 * np.eye(a.size) + e.dolp_ar1 ** 2 * r
                            + e.dolp_common ** 2 * one)
        na = len(fm.instrument.absorption)
        babs = np.asarray(y_meas[fm.ny - na:], float) if na else np.zeros(0)
        rel = self.abs_rel * np.abs(babs)
        corr = np.full((na, na), self.abs_corr)
        np.fill_diagonal(corr, 1.0)
        sa = np.outer(rel, rel) * corr + self.abs_floor ** 2 * np.eye(na)
        S = _block_diag(blocks_l + blocks_d + [sa])
        if mask is not None:
            S = S[np.ix_(mask, mask)]
        return S


@dataclass
class AnalyticTerms:
    """Error terms that are not routed through the emulator (per channel).

    stray_X: additive stray light in X units [Mm^-1, STP], persistent within a
      flight, AR1 in angle with stray_ell; multiplied by stray_fwd_boost below
      stray_fwd_deg (beam exit into the chamber) and stray_back_boost above
      stray_back_deg.
    shot_k: white noise per 1 deg bin, sigma_X = shot_k * sqrt(X_total / kappa),
      X_total = F11 + R11 (STP), kappa = chamber density / STP density.
    resid_*: residual per-cycle pattern (AR1), placeholder until the archive fit.
    stray_pol_X: polarized additive term in X12 units [Mm^-1] (unequal stray light /
      background in the two images: c = (beta_1 - beta_2)/(q_1 - q_2)); enters
      DoLP only, as -c/F11. AR1 in angle with stray_pol_ell; independent of stray_X.
    """
    stray_X: float = 0.5
    stray_ell: float = 5.0
    stray_fwd_deg: float = 8.0
    stray_fwd_boost: float = 4.0
    stray_back_deg: float = 165.0
    stray_back_boost: float = 2.0
    shot_k: float = 0.08
    resid_lnf: float = 0.01
    resid_dolp: float = 0.01
    resid_ell: float = 8.0
    stray_env: np.ndarray = None      # optional per-angle sigma [Mm^-1] overriding the envelope
    stray_pol_X: float = 0.0
    stray_pol_ell: float = 10.0


# Additive term in X units (Mm^-1). Raised 2026-12-10 from 1.5 / 0.5 / 0.5: the back-beam DoLP
# residuals of the campaign run are best explained by an unpolarized additive offset of about
# -2.5 (473) and -1.9 (532) Mm^-1 (scripts/dolp_loading_templates.py), consistent with the
# Part B clean-air reading (-5.7 / -1.7 / -0.2 at 473 / 532 / 671) and the negative back-angle
# ln F11 residuals at low loading.
# Polarized term (2026-12-11): per-flight fits of r_DoLP = p_d - D b/F - c/F give c of +2 to +8
# (671) and mostly |c| < 2 (532) Mm^-1 at 45-90 deg, stable between runs, but partly confounded
# with loading-correlated aerosol change, so it is carried as variance, not subtracted.
ANALYTIC_SEAC4RS = {"b473": AnalyticTerms(stray_X=3.0, shot_k=0.13, stray_pol_X=1.5),
                    "g532": AnalyticTerms(stray_X=2.0, shot_k=0.09, stray_pol_X=1.5),
                    "r671": AnalyticTerms(stray_X=0.7, shot_k=0.06, stray_pol_X=2.0)}


@dataclass
class PhysicalCovariance:
    """S for one cycle from the emulator templates (ERROR_MODEL.md Sect. 2-3).

    groups: calibration group per phase channel (e.g. 'M3').
    params: optional {channel: [Param]} overrides of emulator.default_params.
    Shared (geometry) parameters get one column across all channels.
    Returns S_random + S_systematic; both are kept in .last for reporting.
    """
    instrument_cal: dict                  # channel name -> calib.ChannelCal
    params: dict = field(default_factory=dict)
    analytic: dict = field(default_factory=lambda: dict(ANALYTIC_SEAC4RS))
    abs_rel: float = 0.20
    abs_floor: float = 0.5
    abs_corr: float = 0.9
    abs_sca_frac: float = 0.015           # PSAP scattering-artefact uncertainty x b_sca
    smooth_window: int = 9
    noise: dict = None                    # channel -> noise.ChannelNoise (empirical per-cycle part)
    patterns: dict = None                 # '<channel>_<lnF11|DoLP>' -> persistent residual pattern

    def __post_init__(self):
        from . import emulator as em
        self._em = em
        self._emus = {}
        self.last = {}

    def _emu(self, ch):
        if ch.name not in self._emus:
            self._emus[ch.name] = self._em.Emulator(self.instrument_cal[ch.name], ch.angles_deg)
        return self._emus[ch.name]

    def build(self, fm, y_meas, mask=None, T=308.0, P=75000.0, b_sca=None):
        em = self._em
        n_ph = sum(fm.n_obs_phase)
        cols_r, cols_s = [], []            # (vector, sigma)
        shared = {}
        S_r = np.zeros((fm.ny, fm.ny))
        S_s = np.zeros((fm.ny, fm.ny))
        off = 0
        for ci, ch in enumerate(fm.instrument.phase):
            na = len(ch.angles_deg)
            il = slice(off, off + na)
            idd = slice(n_ph + off, n_ph + off + na)
            lnf = _smooth(y_meas[il], self.smooth_window)
            dol = _smooth(y_meas[idd], self.smooth_window)
            emu = self._emu(ch)
            wl = emu.wl
            plist = self.params.get(ch.name, em.default_params(wl))
            tmpl = emu.templates(lnf, dol, T, P, plist)
            for prm in plist:
                if prm.name not in tmpl:
                    continue
                if self.noise is not None and not prm.persistent:
                    continue          # per-cycle part comes from the empirical model
                v = np.zeros(fm.ny)
                v[il], v[idd] = np.nan_to_num(tmpl[prm.name][0]), np.nan_to_num(tmpl[prm.name][1])
                if prm.shared:
                    shared.setdefault(prm.name, [np.zeros(fm.ny), prm.sigma])[0][:] += v
                else:
                    (cols_s if prm.persistent else cols_r).append((v, prm.sigma))
            if self.patterns is not None:
                for o, sl in (("lnF11", il), ("DoLP", idd)):
                    pat = self.patterns.get(f"{ch.name}_{o}")
                    if pat is not None:
                        v = np.zeros(fm.ny)
                        v[sl] = pat
                        cols_s.append((v, 1.0))
            eps = np.sqrt(0.0025 ** 2 + (1.5 / T) ** 2)        # chamber P, T
            v = np.zeros(fm.ny)
            v[il], v[idd] = np.nan_to_num(tmpl["dP"][0]), np.nan_to_num(tmpl["dP"][1])
            cols_s.append((v, eps))
            # analytic terms
            at = self.analytic[ch.name]
            a = ch.angles_deg
            F11 = np.exp(lnf)
            r11, _ = em.rayleigh(a, wl)
            kap = (em.T0 / T) * (P / em.P0)
            if self.noise is not None:
                beta = channel_beta(a, lnf)
                C = self.noise[ch.name].cov(beta)
                C = np.nan_to_num(C)
                idx2 = np.r_[np.arange(il.start, il.stop), np.arange(idd.start, idd.stop)]
                S_r[np.ix_(idx2, idx2)] += C
            else:
                sx = at.shot_k * np.sqrt(np.maximum(F11 + r11, 1e-6) / kap)
                S_r[il, il] += np.diag((sx / F11) ** 2)
                S_r[idd, idd] += np.diag((sx / F11) ** 2)
                rl = ar1_corr(a, at.resid_ell)
                S_r[il, il] += at.resid_lnf ** 2 * rl
                S_r[idd, idd] += at.resid_dolp ** 2 * rl
            env = np.full(a.size, at.stray_X)
            env[a < at.stray_fwd_deg] *= at.stray_fwd_boost
            env[a > at.stray_back_deg] *= at.stray_back_boost
            if at.stray_env is not None:
                from .additive import back_weight
                wb = back_weight(a)
                env = (1 - wb) * env + wb * np.asarray(at.stray_env, float)
            # unpolarized offset b: d lnF = b/F, d DoLP = -D b/F (opposite signs)
            g = np.nan_to_num(np.concatenate([env / F11, -dol * env / F11]))   # NaN rows are masked later
            idx = np.r_[np.arange(il.start, il.stop), np.arange(idd.start, idd.stop)]
            rs = ar1_corr(a, at.stray_ell)
            Rb = np.block([[rs, rs], [rs, rs]])
            S_s[np.ix_(idx, idx)] += np.outer(g, g) * Rb
            if at.stray_pol_X > 0:
                gp = np.nan_to_num(at.stray_pol_X / F11)
                S_s[idd, idd] += np.outer(gp, gp) * ar1_corr(a, at.stray_pol_ell)
            off += na
        for v, s in shared.values():
            cols_s.append((v, s))
        for v, s in cols_r:
            S_r += s ** 2 * np.outer(v, v)
        for v, s in cols_s:
            S_s += s ** 2 * np.outer(v, v)
        # PSAP
        na = len(fm.instrument.absorption)
        if na:
            babs = np.abs(np.asarray(y_meas[fm.ny - na:], float))
            corr = np.full((na, na), self.abs_corr)
            np.fill_diagonal(corr, 1.0)
            rel = self.abs_rel * babs
            ia = np.arange(fm.ny - na, fm.ny)
            S_s[np.ix_(ia, ia)] += np.outer(rel, rel) * corr
            if b_sca is not None:
                sc = self.abs_sca_frac * np.asarray(b_sca, float)
                S_s[np.ix_(ia, ia)] += np.outer(sc, sc)
            S_r[ia, ia] += self.abs_floor ** 2
        if mask is not None:
            S_r = S_r[np.ix_(mask, mask)]
            S_s = S_s[np.ix_(mask, mask)]
        self.last = {"random": S_r, "systematic": S_s}
        return S_r + S_s


def channel_beta(angles_deg, lnf11):
    """0.5 * int F11 sin over the valid angles, nearest-neighbour ends (archive-like)."""
    a = np.asarray(angles_deg, float)
    ok = np.isfinite(lnf11)
    if ok.sum() < 3:
        return np.nan
    t = np.deg2rad(np.r_[0.0, a[ok], 180.0])
    f = np.exp(np.r_[lnf11[ok][0], lnf11[ok], lnf11[ok][-1]])
    return float(0.5 * np.trapezoid(f * np.sin(t), t))


def _smooth(v, window):
    """Savitzky-Golay (order 2) over finite contiguous runs; NaN kept."""
    from scipy.signal import savgol_filter
    v = np.asarray(v, float).copy()
    out = v.copy()
    good = np.isfinite(v)
    if window < 3:
        return out
    idx = np.flatnonzero(good)
    if idx.size == 0:
        return out
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    for r in runs:
        if r.size >= window:
            out[r] = savgol_filter(v[r], window, 2)
    return out


def _block_diag(blocks):
    n = sum(b.shape[0] for b in blocks)
    out = np.zeros((n, n))
    i = 0
    for b in blocks:
        k = b.shape[0]
        out[i:i + k, i:i + k] = b
        i += k
    return out
