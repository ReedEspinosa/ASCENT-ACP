"""Cycle assembly, chamber-filtered proxies, relative loading correction, screens.

A SEAC4RS cycle is one G -> R -> B sequence of slots (two images + dark per
slot, 44-47 s per cycle). The PI-Neph chamber (10 L at 20 L/min) is modelled as
a well-mixed volume with exchange time TAU_CH; 1 Hz proxies are filtered with
that response before use. The relative loading correction (PLAN Sect. 6)
rescales each slot's F11 to the cycle-mean loading with the ratio of the same
filtered TSI channel, so TSI calibration and truncation cancel.
"""
from dataclasses import dataclass, field

import numpy as np

from . import ingest

TAU_CH = 30.0
BC_DENSITY = 1.8        # g cm^-3, the SP2 archive's assumption (1 ug m^-3 / (g cm^-3) = 1 um^3 cm^-3)

# Angle masks [deg, inclusive] applied to both ln F11 and DoLP, keyed by calibration
# group or flight day, then channel. Sources: campaign residuals (PLAN M3) and Reed's notes.
#  - M2/M3 red back beam: 0.4-0.5 low with a step at the stitch; the red Rayleigh
#    calibration there predates the Aug 22/24 openings (masked per Reed 2026-12-10).
#  - 20130911 blue back beam: "all back-beam blue bad on 9/11" (weekly notes).
ANGLE_MASKS = {
    "M2": {"r671": [(92.0, 180.0)]},
    "M3": {"r671": [(92.0, 180.0)]},
    "20130911": {"b473": [(90.0, 180.0)]},
}


@dataclass
class Screens:
    rh_max: float = 40.0
    bsca532_min: float = 20.0          # Mm^-1 (PI-Neph basis)
    tsi_cv_max: float = 0.10           # filtered TSI over the cycle span
    ae_range_max: float = 0.30         # filtered TSI 450/550 Angstrom range over the span
    dlnb_dt_max: float = 0.01          # 1/s, filtered TSI within any slot
    min_angles: int = 40               # per channel and observable


@dataclass
class Cycle:
    day: str
    t_start: float
    t_end: float
    slots: dict                        # wavelength -> row index in the channel arrays
    y: np.ndarray
    mask: np.ndarray
    T: float
    P: float
    RH: float
    metrics: dict = field(default_factory=dict)
    passed: bool = False
    reasons: tuple = ()

    @property
    def t_mid(self):
        return 0.5 * (self.t_start + self.t_end)


def chamber_filter(t, x, tau=TAU_CH):
    """Causal exponential filter on a 1 Hz series; NaNs hold the state."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    state = np.nan
    prev_t = None
    for i, (ti, xi) in enumerate(zip(t, x)):
        if prev_t is not None and np.isfinite(state):
            a = 1.0 - np.exp(-(ti - prev_t) / tau)
            if np.isfinite(xi):
                state = state + a * (xi - state)
        elif np.isfinite(xi):
            state = xi
        prev_t = ti
        out[i] = state
    return out


def _window_mean(t, x, a, b):
    sel = (t >= a) & (t < b) & np.isfinite(x)
    return float(np.mean(x[sel])) if sel.sum() >= max(1, int(0.5 * (b - a))) else np.nan


def find_lag(pin532, t, tsi_f, lags=range(-60, 61, 2)):
    best = (-np.inf, 0)
    for lag in lags:
        m = np.array([_window_mean(t, tsi_f, a + lag, b + lag) for a, b in zip(pin532.start, pin532.end)])
        ok = np.isfinite(m) & np.isfinite(pin532.scat) & (m > 5) & (pin532.scat > 5)
        if ok.sum() < 20:
            continue
        r = np.corrcoef(np.log(m[ok]), np.log(pin532.scat[ok]))[0, 1]
        if r > best[0]:
            best = (r, lag)
    return best[1], best[0]


def level_factors(day, path=None):
    """Spectral level factors {wavelength_nm: factor} for a flight (1 if absent)."""
    import json
    from pathlib import Path
    path = path or Path(__file__).resolve().parents[1] / "data" / "level" / "seac4rs_crd_spectral.json"
    if not Path(path).exists():
        return {473: 1.0, 532: 1.0, 671: 1.0}, "none"
    z = json.load(open(path))
    f = z["factors"].get(day)
    if f is None:
        med = z["campaign_median_ratio"]
        return {int(k): 1.0 / v for k, v in med.items()}, "campaign_median"
    return {int(k): v for k, v in f.items() if k != "source"}, f["source"]


def build_cycles(day, fm, screens=Screens(), base=ingest.SEAC4RS_DIR, apply_level=True,
                 apply_additive=True, apply_polarized=False):
    pin = ingest.read_pineph_seac4rs(day, base)
    opt = ingest.read_large_optical(day, base)
    t = opt["UTC_mid"]
    tsi550 = chamber_filter(t, opt["Sc550_total"] * ingest.PI_NEPH_PER_LARGE)
    tsi450 = chamber_filter(t, opt["Sc450_total"] * ingest.PI_NEPH_PER_LARGE)
    lag, r = find_lag(pin[532], t, tsi550)
    ae = -np.log(tsi450 / tsi550) / np.log(450.0 / 550.0)
    dlnb = np.gradient(np.log(np.where(tsi550 > 0, tsi550, np.nan)), t)
    abs_cols = {"psap470": "Abs470_total", "psap532": "Abs532_total", "psap660": "Abs660_total"}
    # SP2 refractory BC as a volume concentration on the PI-Neph basis [um^3 cm^-3], chamber-filtered.
    # Used only to scale the coated-BC forward-model error term (coatedbc.py), never as a constraint.
    sp2 = ingest.read_sp2(day, base)
    if sp2 is not None:
        t_bc = sp2[0]
        bc_f = chamber_filter(t_bc, np.maximum(sp2[1], 0.0) * 1e-3 / BC_DENSITY * ingest.PI_NEPH_PER_LARGE)
    chan_wl = {c.name: int(round(c.wavelength_um * 1000)) for c in fm.instrument.phase}
    lev, lev_src = level_factors(day) if apply_level else ({473: 1.0, 532: 1.0, 671: 1.0}, "none")
    grid = {c.name: c.angles_deg for c in fm.instrument.phase}
    from . import additive as _add
    addb = {c.name: (_add.correction(day, c.name, grid[c.name])[0] if apply_additive
                     else np.zeros(grid[c.name].size)) for c in fm.instrument.phase}
    addc = {c.name: (_add.pol_correction(day, c.name, grid[c.name])[0] if apply_polarized
                     else np.zeros(grid[c.name].size)) for c in fm.instrument.phase}

    cycles = []
    g, rr, b = pin[532], pin[671], pin[473]
    for i, s in enumerate(g.start):
        jr = np.flatnonzero((rr.start > s) & (rr.start <= s + 25))
        jb = np.flatnonzero((b.start > s + 10) & (b.start <= s + 40))
        if jr.size == 0 or jb.size == 0:
            continue
        slots = {532: i, 671: int(jr[0]), 473: int(jb[0])}
        t0, t1 = s, b.end[slots[473]]
        # relative loading correction from the filtered TSI (lagged)
        span = _window_mean(t, tsi550, t0 + lag, t1 + lag)
        ratio = {}
        rate = 0.0
        for wl, k in slots.items():
            ch = pin[wl]
            m = _window_mean(t, tsi550, ch.start[k] + lag, ch.end[k] + lag)
            ratio[wl] = span / m if np.isfinite(span) and np.isfinite(m) and m > 0 else np.nan
            sel = (t >= ch.start[k] + lag) & (t < ch.end[k] + lag)
            if sel.any():
                rate = max(rate, float(np.nanmax(np.abs(dlnb[sel]))))
        y = np.full(fm.ny, np.nan)
        n_ph = sum(fm.n_obs_phase)
        off = 0
        for ci, c in enumerate(fm.instrument.phase):
            wl = chan_wl[c.name]
            ch, k = pin[wl], slots[wl]
            pos = np.searchsorted(grid[c.name], ch.theta)
            inside = (pos < grid[c.name].size) & (grid[c.name][np.minimum(pos, grid[c.name].size - 1)] == ch.theta)
            x11 = ch.scat[k] * ch.p11[k] * (ratio[wl] if np.isfinite(ratio[wl]) else 1.0) * lev[wl]
            d = np.where(np.abs(ch.dolp[k]) <= 1.0, ch.dolp[k], np.nan)
            bb = np.zeros_like(x11)
            bb[inside] = addb[c.name][pos[inside]]
            cc = np.zeros_like(x11)
            cc[inside] = addc[c.name][pos[inside]]
            x11c = x11 - bb                                   # additive offset (X units)
            ok_c = x11c > 0.2 * np.abs(x11)
            x12c = -d * x11 - cc                              # polarized offset c in X12
            d = np.where(ok_c, -x12c / np.where(ok_c, x11c, 1.0), np.nan)
            x11 = np.where(ok_c, x11c, np.nan)
            lnf = np.where(x11 > 0, np.log(np.where(x11 > 0, x11, 1.0)), np.nan)
            y[off + pos[inside]] = lnf[inside]
            y[n_ph + off + pos[inside]] = d[inside]
            off += fm.n_obs_phase[ci]
        for ai, a in enumerate(fm.instrument.absorption):
            col = abs_cols[a.name]
            if col in opt:
                y[fm.ny - len(fm.instrument.absorption) + ai] = _window_mean(
                    t, opt[col], t0 + lag, t1 + lag) * ingest.PI_NEPH_PER_LARGE
        from . import calib as _calib
        grp = _calib.SEAC4RS_FLIGHT_GROUP.get(day)
        off_m = 0
        for ci, c in enumerate(fm.instrument.phase):
            na_c = fm.n_obs_phase[ci]
            for key in (grp, day):
                for lo, hi in ANGLE_MASKS.get(key, {}).get(c.name, []):
                    bad = (grid[c.name] >= lo) & (grid[c.name] <= hi)
                    y[off_m:off_m + na_c][bad] = np.nan
                    y[n_ph + off_m:n_ph + off_m + na_c][bad] = np.nan
            off_m += na_c
        mask = np.isfinite(y)
        T = float(np.nanmean([pin[wl].temp[k] for wl, k in slots.items()]))
        P = float(np.nanmean([pin[wl].pres[k] for wl, k in slots.items()]))
        RH = float(np.nanmean([pin[wl].rh[k] for wl, k in slots.items()]))
        sel = (t >= t0 + lag) & (t < t1 + lag) & np.isfinite(tsi550)
        cv = float(np.std(tsi550[sel]) / np.mean(tsi550[sel])) if sel.sum() > 5 else np.nan
        aer = float(np.nanmax(ae[sel]) - np.nanmin(ae[sel])) if sel.sum() > 5 else np.nan
        bc_vol = _window_mean(t_bc, bc_f, t0 + lag, t1 + lag) if sp2 is not None else np.nan
        metrics = dict(lag=lag, lag_r=r, tsi_cv=cv, ae_range=aer, dlnb_dt=rate, bc_vol=bc_vol,
                       bsca532=float(g.scat[i]), ratio=ratio, tsi_span=span,
                       bsca={wl: float(pin[wl].scat[k]) for wl, k in slots.items()},
                       level=lev, level_source=lev_src)
        reasons = []
        if not (RH < screens.rh_max):
            reasons.append("rh")
        if not (g.scat[i] >= screens.bsca532_min):
            reasons.append("loading")
        if not (cv <= screens.tsi_cv_max):
            reasons.append("tsi_cv")
        if not (aer <= screens.ae_range_max):
            reasons.append("ae_range")
        if not (rate <= screens.dlnb_dt_max):
            reasons.append("dlnb_dt")
        off = 0
        for ci, c in enumerate(fm.instrument.phase):
            nl = mask[off:off + fm.n_obs_phase[ci]].sum()
            nd = mask[n_ph + off:n_ph + off + fm.n_obs_phase[ci]].sum()
            if min(nl, nd) < screens.min_angles:
                reasons.append(f"angles_{c.name}")
            off += fm.n_obs_phase[ci]
        if not mask[fm.ny - len(fm.instrument.absorption):].all():
            reasons.append("psap")
        cyc = Cycle(day, float(t0), float(t1), slots, y, mask, T, P, RH, metrics,
                    passed=not reasons, reasons=tuple(reasons))
        cycles.append(cyc)
    return cycles
