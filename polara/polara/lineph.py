"""NOAA LiNeph on FIREX-AQ 2019: reader, record builder and error model.

The archive gives P11 in arbitrary units (shape only) and DoLP = -P12/P11 at 405 and 660 nm,
one row every 2 to 4 s. The scattering level comes from the LARGE TSI nephelometer and the absorption
from the LARGE PSAP, both at 273.15 K and 1013.25 hPa; the retrieved extensive values are on that basis.

Record: ROWS_PER_RECORD consecutive rows. The number is even because rows alternate: rows two apart agree
better than neighbours. An angle is used only where every row of the record has it. The archive drops
angles below the detection limit, so a mean over the surviving rows would be biased high. Four surviving
rows in a row are a selection too: an angle is used only at loadings where nearly all rows of the flight
have it (completeness).

ln F11 of a record is the mean shape times a nominal level; the instrument model gives every wavelength a
free gain (StateLayout.fit_gain), so only the shape of P11 constrains the retrieval.

The median residual of the OTHER flights (data/lineph/residual_pattern.npz, scripts/lineph_patterns.py) is
carried as an error term, never subtracted; POLARA_LINEPH_PATTERN=0 leaves it out.

python -m polara.lineph <YYYYMMDD> [--max N]      -> output/<POLARA_OUT>/lineph_<day>.npz
"""
import argparse
import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402

from . import coatedbc, errors, forward, ingest, instruments, retrieve, sampling  # noqa: E402

FIREXAQ_DIR = Path("/Users/wrespino/Synced/ACMAP_Meloe/SuborbitalDataSets/FIREX-AQ")
DATA = Path(__file__).resolve().parents[1] / "data" / "lineph"
CHANNELS = {"b405": 405, "r660": 660}
T_STP, P_STP = 273.15, 101325.0
ROWS_PER_RECORD = 4
MAX_SPAN = 20.0                  # s, first row start to last row end
ANCHOR = (15.0, 60.0)            # deg: rows are normalized by their mean over the columns all rows of a record have here
MIN_ANCHOR = 8                   # columns
FILL_BELOW = -50.0               # -9999 and the undeclared -999.9 are both fill
COMPLETE_MIN = 0.97              # share of the live rows of similar loading that must have an angle
# Flights whose side-angle P11 is far too large against the forward one at both wavelengths (background not
# removed): P11(60-80 deg) / P11(30 deg) of 0.7 to 1.1, where the other flights have 0.17 to 0.47.
# 08-06 is dropped for its fit: row noise 1.5 times the table, and half of the fine volume in the two smallest
# size bins (0.04 to 0.24 on the other flights, 0.07 in the LARGE sizers).
BAD_FLIGHTS = {"20190806": "noise, and a fit with half of the fine volume below 0.08 um radius",
               "20190722": "0.72 at 405 nm, 0.66 at 660 nm", "20190823": "0.80 and 0.77",
               "20190826": "about 1.1 and 0.8"}
PATTERN_FILE = DATA / "residual_pattern.npz"
PATTERN_MIN_FLIGHTS = 3
STRUCTURAL_FILE = DATA / "structural_error.json"
CLOCK_MIN_R, CLOCK_AGREE = 0.2, 3.0              # see clock_flag
USE_PATTERN = os.environ.get("POLARA_LINEPH_PATTERN", "1") == "1"
BC_FRACTION_DEFAULT = 0.008      # of the fine volume when a record has no SP2 data (median of the ten good flights)
MASK_LOAD = {405: 500.0, 660: 175.0}     # Mm^-1 at 550 nm: rows used to find bad columns


@dataclass
class Screens:
    bsca550_min: float = 50.0    # Mm^-1
    min_angles: int = 40         # per wavelength and observable
    tsi_cv_max: float = 0.30     # LARGE scattering within the record


@dataclass
class Rows:
    start: np.ndarray
    end: np.ndarray
    p11: dict                    # wavelength [nm] -> (row, column), NaN where not measured
    dolp: dict

    @property
    def mid(self):
        return 0.5 * (self.start + self.end)


def days(base=FIREXAQ_DIR):
    return sorted(f.name.split("_")[2] for f in base.glob("FIREXAQ-NOAA-LINEPH-P11-405_DC8_*.ict"))


def read_rows(day, base=FIREXAQ_DIR):
    p, d, t = {}, {}, None
    for wl in CHANNELS.values():
        for el, out in (("P11", p), ("P12", d)):
            _, x, _ = ingest.read_ict(ingest._one(base / f"FIREXAQ-NOAA-LINEPH-{el}-{wl}_DC8_{day}_*.ict"))
            if t is not None and not np.array_equal(t, x[:, :2]):
                raise ValueError(f"{day}: LiNeph files differ in their rows")
            t = x[:, :2]
            out[wl] = np.where(x[:, 2:] > FILL_BELOW, x[:, 2:], np.nan)
    return Rows(t[:, 0], t[:, 1], p, d)


def read_large(day, base=FIREXAQ_DIR):
    c, d, _ = ingest.read_ict(ingest._one(base / f"FIREXAQ-LARGE-OPTICAL_DC8_{day}_*.ict"))
    return {k: d[:, i] for i, k in enumerate(c)}


def clock_lag(day, path=DATA / "clock_lag.json"):
    """(lag [s], source): LARGE time = LiNeph time + lag. 'assumed' where the test was undetermined."""
    e = json.load(open(path)).get(day)
    return (float(e), "tested") if e is not None else (0.0, "assumed")


def clock_flag(day, path=DATA / "clock_test.json"):
    """(flag, difference between the lags of the two wavelengths [s]) of the clock test.

    0: the correlation with the LARGE scattering reaches CLOCK_MIN_R at both wavelengths and their lags agree within
    CLOCK_AGREE s; 1: one of the two fails, the lag is uncertain by some seconds; 2: no usable test, lag assumed 0."""
    t = json.load(open(path)).get(day)
    if clock_lag(day)[1] == "assumed" or t is None:
        return 2, np.nan
    d = abs(t["405"][0] - t["660"][0])
    return int(min(t["405"][1], t["660"][1]) < CLOCK_MIN_R or d > CLOCK_AGREE), float(d)


def interval_mean(t, x, a, b):
    """Mean of the samples of a 1 Hz series that touch [a, b); NaN if fewer than half are there."""
    i, j = np.searchsorted(t, a - 0.5), np.searchsorted(t, b + 0.5)
    v = x[i:j]
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size >= max(1, 0.5 * (b - a)) else np.nan


def normalized(p, anchor=(15.0, 45.0)):
    """Rows divided by their mean over the anchor angles; NaN rows where fewer than 80% are there (column check only)."""
    th = np.arange(p.shape[1], dtype=float)
    s = (th >= anchor[0]) & (th <= anchor[1])
    ok = np.isfinite(p[:, s]).mean(1) >= 0.8
    a = np.full(len(p), np.nan)
    a[ok] = np.nanmean(p[ok][:, s], axis=1)
    return p / a[:, None]


def bad_columns(p, d, min_rows=30):
    """Columns off their 15-column running median in the mean of the given (normalized) rows by more than
    max(0.05, 3 standard errors) in ln P11 or DoLP. None with too few rows."""
    if len(p) < min_rows:
        return None
    n = np.isfinite(p).sum(0)
    use = n >= 0.3 * len(p)
    th = np.arange(p.shape[1])
    bad = np.zeros(th.size, bool)
    with np.errstate(all="ignore"):
        m, md = np.full(th.size, np.nan), np.full(th.size, np.nan)
        m[use], md[use] = np.nanmean(p[:, use], 0), np.nanmean(d[:, use], 0)
        se = np.nanstd(p[:, use], 0) / m[use] / np.sqrt(n[use])
        sd = np.nanstd(d[:, use], 0) / np.sqrt(n[use])
    i = np.flatnonzero(use)
    ln = np.log(m[i])
    r, rd = ln - median_filter(ln, 15, mode="nearest"), md[i] - median_filter(md[i], 15, mode="nearest")
    off = (np.abs(r) > np.maximum(0.05, 3 * se)) | (np.abs(rd) > np.maximum(0.05, 3 * sd))
    bad[i] = off & (i >= 14) & (i <= 167)        # the running median is no reference at the edges
    return bad


def completeness(p, d, load, width=0.25, min_rows=40, smooth=5):
    """(ln-loading nodes, share (node, column)): how often an angle is there at a given loading.

    Only live rows count (at least half of the columns at 20-40 deg present), so gaps of the whole instrument
    do not matter. Shares are over rows within +-width in ln loading; nodes with fewer than min_rows live
    rows are dropped. The share of a column is the running median over `smooth` columns."""
    live = np.isfinite(p[:, 20:41]).mean(1) >= 0.5
    ok = live & np.isfinite(load) & (load > 0)
    ln, v = np.log(load[ok]), (np.isfinite(p) & np.isfinite(d))[ok].astype(float)
    if ln.size < min_rows:
        return np.zeros(0), np.zeros((0, p.shape[1]))
    nodes, share = [], []
    for c in np.arange(ln.min(), ln.max() + width, width):
        j = np.abs(ln - c) <= width
        if j.sum() >= min_rows:
            nodes.append(c)
            share.append(v[j].mean(0))
    share = np.array(share).reshape(-1, p.shape[1])
    # detection is smooth in angle: single weak columns are the business of bad_columns
    share = median_filter(share, (1, smooth), mode="nearest") if share.size else share
    return np.array(nodes), share


def complete_at(table, load):
    """Boolean per column: the angle is there often enough at this loading (nearest node; beyond the
    highest node that node holds, below the lowest nothing is accepted)."""
    nodes, share = table
    if nodes.size == 0 or np.log(load) < nodes[0] - 0.25:
        return np.zeros(share.shape[1], bool)
    return share[np.argmin(np.abs(nodes - np.log(load)))] >= COMPLETE_MIN


def nominal_shape(fm, prior_cfg):
    """F11 / b_sca of the prior-mean state per channel: the nominal level that ln F11 is given."""
    lay = fm.layout
    x = lay.pack(retrieve.lnV_prior_mean(fm.basis, prior_cfg, 1.0), np.zeros(len(lay.group_names)),
                 np.full(len(lay.channels), prior_cfg.mr_level[0]), np.full(len(lay.channels), prior_cfg.lnmi_mean))
    y, p, out, off = fm(x, jacobian=False), fm.products(x), {}, 0
    for c, n in zip(fm.instrument.phase, fm.n_obs_phase):
        out[c.name] = np.exp(y[off:off + n]) / p[c.name]["b_sca"]
        off += n
    return out


def average(p, d, masked, angles):
    """Mean shape and DoLP of the rows of a record: (P11 with mean 1 over the anchor columns used, DoLP
    weighted by P11, usable columns, anchor columns), or None without enough anchor columns."""
    ok = np.isfinite(p).all(0) & (p > 0).all(0) & np.isfinite(d).all(0) & (np.abs(d) <= 1.5).all(0) & ~masked
    anchor = ok & (angles >= ANCHOR[0]) & (angles <= ANCHOR[1])
    if anchor.sum() < MIN_ANCHOR:
        return None
    q = np.where(ok, p, 1.0) / p[:, anchor].mean(1, keepdims=True)
    return q.mean(0), (q * np.where(ok, d, 0.0)).sum(0) / q.sum(0), ok, anchor


def build_records(day, fm, prior_cfg, screens=Screens(), base=FIREXAQ_DIR):
    rows, large = read_rows(day, base), read_large(day, base)
    lag, lag_src = clock_lag(day)
    t = large["Time_mid"]
    tsi = {w: large[f"totSC{w}_stdPT"] for w in (450, 550, 700)}
    psap = {w: large[f"Abs{w}_stdPT"] for w in (470, 532, 660)}
    sp2 = read_bc(day, base)
    load = np.array([interval_mean(t, tsi[550], a + lag, b + lag) for a, b in zip(rows.start, rows.end)])
    P = {w: normalized(rows.p11[w]) for w in CHANNELS.values()}
    masks, mask_src = {}, {}
    for w in CHANNELS.values():
        sel = load > MASK_LOAD[w]
        m = bad_columns(P[w][sel], rows.dolp[w][sel])
        masks[w], mask_src[w] = (np.zeros(P[w].shape[1], bool), "none") if m is None else (m, "flight")
    comp = {w: completeness(rows.p11[w], rows.dolp[w], load) for w in CHANNELS.values()}
    shape = nominal_shape(fm, prior_cfg)
    n_ph = sum(fm.n_obs_phase)
    out, i, n = [], 0, rows.start.size
    while i + ROWS_PER_RECORD <= n:
        k = slice(i, i + ROWS_PER_RECORD)
        t0, t1 = rows.start[i], rows.end[i + ROWS_PER_RECORD - 1]
        if t1 - t0 > MAX_SPAN:
            i += 1
            continue
        i += ROWS_PER_RECORD
        sca = {w: interval_mean(t, v, t0 + lag, t1 + lag) for w, v in tsi.items()}
        if not sca[550] >= screens.bsca550_min:
            continue
        y, reasons, nang = np.full(fm.ny, np.nan), [], {}
        ae = -np.log(sca[450] / sca[700]) / np.log(450.0 / 700.0) if min(sca.values()) > 0 else np.nan
        off = 0
        for c, m in zip(fm.instrument.phase, fm.n_obs_phase):
            if m:
                w = CHANNELS[c.name]
                col = c.angles_deg.astype(int)
                avg = average(rows.p11[w][k][:, col], rows.dolp[w][k][:, col], masks[w][col] | ~complete_at(comp[w], sca[550])[col], c.angles_deg)
                nang[c.name] = 0
                if avg is not None:
                    pm, dm, ok, anchor = avg
                    level = sca[550] * (w / 550.0) ** (-ae) * shape[c.name][anchor].mean()
                    with np.errstate(all="ignore"):
                        y[off:off + m] = np.where(ok, np.log(pm * level), np.nan)
                    y[n_ph + off:n_ph + off + m] = np.where(ok, dm, np.nan)
                    nang[c.name] = int(ok.sum())
                if nang[c.name] < screens.min_angles:
                    reasons.append(f"angles_{c.name}")
            off += m
        with np.errstate(all="ignore"):
            y[fm.s_sca] = np.log([sca[w] for w in (450, 550, 700)])
        y[fm.s_abs] = [interval_mean(t, psap[w], t0 + lag, t1 + lag) for w in (470, 532, 660)]
        j = (t >= t0 + lag - 0.5) & (t < t1 + lag + 0.5) & np.isfinite(tsi[550])
        cv = float(np.std(tsi[550][j]) / np.mean(tsi[550][j])) if j.sum() > 2 else np.nan
        if day in BAD_FLIGHTS:
            reasons.append("bad_flight")
        if not cv <= screens.tsi_cv_max:
            reasons.append("tsi_cv")
        if not np.isfinite(y[fm.s_sca]).all():
            reasons.append("tsi")
        if not np.isfinite(y[fm.s_abs]).all():
            reasons.append("psap")
        bc = interval_mean(sp2[0], sp2[1], t0 + lag, t1 + lag) if sp2 is not None else np.nan
        metrics = dict(lag=lag, lag_source=lag_src, bsca532=sca[550] * (532.0 / 550.0) ** (-ae), bsca550=sca[550],
                       tsi_cv=cv, bc_vol=bc, n_rows=ROWS_PER_RECORD, n_angles=nang, mask_source=dict(mask_src),
                       level_source="large_tsi")
        out.append(sampling.Cycle(day, float(t0), float(t1), {}, y, np.isfinite(y), T_STP, P_STP, np.nan, metrics,
                                  passed=not reasons, reasons=tuple(reasons)))
    return out


def read_bc(day, base=FIREXAQ_DIR):
    """(t, refractory BC volume [um^3 cm^-3]) from the NOAA SP2, 1 s, or None. Scales an error term only."""
    try:
        c, d, h = ingest.read_ict(ingest._one(base / f"FIREXAQ-SP2-BC-1HZ_DC8_{day}_*.ict"))
    except FileNotFoundError:
        return None
    i = next((k for k, q in enumerate(c) if "mass" in q.lower() and "bc" in q.lower()), None)
    if i is None:
        return None
    ng = "ng" in " ".join(q for q in h if q.startswith(c[i])).lower()
    return d[:, 0], np.maximum(d[:, i], 0.0) * (1e-3 if ng else 1.0) / sampling.BC_DENSITY


# -- error model --------------------------------------------------------------------------------------------
@dataclass
class LiNephCovariance:
    """Covariance of one record (data/lineph/error_model.json).

    Random: noise of one row by angle and loading, measured in steady smoke from rows two apart, divided by
    the number of rows, with the measured correlation between neighbouring columns.
    Persistent: rms by angle of the residual common to the records of a plume series, against sphere fits
    (an upper estimate: it includes what spheres cannot fit), exponential in angle. The level of P11 has no
    error here because its gain is free.
    Level and absorption: LARGE nephelometer and PSAP; a part common to the wavelengths and a small one that is not.
    """
    n_rows: int = ROWS_PER_RECORD
    scale_persistent: float = 1.0
    sca_common: float = 0.15             # level: cut, dilution, calibration
    sca_rel: float = 0.03                # per wavelength
    sca_floor: float = 1.0               # Mm^-1
    abs_rel: float = 0.20
    abs_corr: float = 0.9
    abs_sca_frac: float = 0.015
    abs_floor: float = 1.0               # Mm^-1 over a record of about 10 s
    pattern: np.ndarray = None           # optional full-length residual pattern (data - fit), amplitude of sigma 1
    table: dict = field(default_factory=lambda: json.load(open(DATA / "error_model.json")))
    last: dict = field(default_factory=dict)

    def row_sigma(self, wl, obs, angles, load):
        r = self.table["random"][f"{wl}_{obs}"]
        x = np.log(np.clip(load, self.table["loads"][0], self.table["loads"][-1]))
        at = [np.interp(x, np.log(self.table["loads"]), col) for col in np.array(r, float).T]
        return np.interp(angles, self.table["angles"], at)

    def blocks(self, wl, obs, angles, load):
        a = np.asarray(angles, float)
        dist = np.abs(a[:, None] - a[None, :])
        s = self.row_sigma(wl, obs, a, load)
        corr = 0.3 * np.exp(-dist / 5.0) + 0.7 * np.exp(-0.5 * (dist / 0.7) ** 2)
        q = self.table["persistent"][f"{wl}_{obs}"]
        e = self.scale_persistent * np.interp(a, self.table["angles"], q["rms"])
        return np.outer(s, s) * corr / self.n_rows, np.outer(e, e) * np.exp(-dist / q["ell"])

    def build(self, fm, y_meas, mask=None, T=None, P=None, b_sca=None):
        n_ph, ny = sum(fm.n_obs_phase), fm.ny
        Sr, Ss = np.zeros((ny, ny)), np.zeros((ny, ny))
        sca = np.exp(y_meas[fm.s_sca])
        load, off = float(sca[1]), 0
        for c, m in zip(fm.instrument.phase, fm.n_obs_phase):
            if m:
                for obs, start in (("lnP11", off), ("DoLP", n_ph + off)):
                    k = slice(start, start + m)
                    Sr[k, k], Ss[k, k] = self.blocks(CHANNELS[c.name], obs, c.angles_deg, load)
            off += m
        n = sca.size
        Ss[fm.s_sca, fm.s_sca] = self.sca_common ** 2 + np.diag(self.sca_rel ** 2 + (self.sca_floor / sca) ** 2)
        babs = np.abs(y_meas[fm.s_abs])
        n = babs.size
        corr = np.full((n, n), self.abs_corr) + (1.0 - self.abs_corr) * np.eye(n)
        Ss[fm.s_abs, fm.s_abs] = self.abs_rel ** 2 * np.outer(babs, babs) * corr
        if b_sca is not None:
            art = self.abs_sca_frac * np.asarray(b_sca, float)
            Ss[fm.s_abs, fm.s_abs] += np.outer(art, art)
        Sr[fm.s_abs, fm.s_abs] += self.abs_floor ** 2 * np.eye(n)
        if self.pattern is not None:     # one column per channel and observable, like the PI-Neph patterns
            off = 0
            for m in fm.n_obs_phase:
                for k in (slice(off, off + m), slice(n_ph + off, n_ph + off + m)):
                    Ss[k, k] += np.outer(self.pattern[k], self.pattern[k])
                off += m
        if mask is not None:
            Sr, Ss = Sr[np.ix_(mask, mask)], Ss[np.ix_(mask, mask)]
        self.last = {"random": Sr, "systematic": Ss}
        return Sr + Ss


def residual_pattern(day, fm, path=PATTERN_FILE):
    """Residual (data - fit) common to the other flights, full length, or None without a file.

    Median over flights of the flight-median residual, leaving out the flight itself so that its own misfit
    does not set its errors. Angles seen on fewer than PATTERN_MIN_FLIGHTS flights are interpolated.
    Scattering and absorption rows are zero.
    """
    if not Path(path).exists():
        return None
    z = np.load(path)
    if list(z["n_obs_phase"]) != list(fm.n_obs_phase):
        raise ValueError(f"{path} was built for another angle grid")
    med = z["median"][z["days"] != day]
    seen = np.isfinite(med).sum(0) >= PATTERN_MIN_FLIGHTS
    out, off, n_ph = np.zeros(fm.ny), 0, sum(fm.n_obs_phase)
    for c, m in zip(fm.instrument.phase, fm.n_obs_phase):
        for start in (off, n_ph + off) if m else ():
            k = np.arange(start, start + m)
            ok = seen[k]
            if ok.any():
                out[k] = np.interp(c.angles_deg, c.angles_deg[ok], np.nanmedian(med[:, k[ok]], axis=0))
        off += m
    return out


def prior_config():
    """POLARA prior v2, with a free P11 gain and a looser spectral tie for the wider spacing and brown carbon.
    The level of mr is 1.51 +- 0.10 instead of 0.05: in synthetic smoke of index 1.56 to 1.60 the tighter prior
    pulled mr by -0.01 at 532 and 660 nm, and the wider one costs 0.001 to 0.002 in 1 sigma."""
    from . import run
    return dataclasses.replace(run.PRIOR_V2, mr_level=(1.51, 0.10), smooth_mr_sigma=0.04, smooth_lnmi_sigma=1.0, lngain_sigma=0.5)


# -- structural error ---------------------------------------------------------------------------------------
def structural_table(path=STRUCTURAL_FILE):
    """{product: {"kind": "abs" or "rel", "sigma": ..., "basis": ...}} or None without a file."""
    return json.load(open(path))["products"] if Path(path).exists() else None


def add_structural(arrays, names, table):
    """Structural and total 1 sigma beside the retrieval's own, which stays as it is.

    The covariance is built from residuals of fits and cannot hold an error that a fit takes up in size or index.
    scripts/lineph_structural.py estimates that part from outside (data splits, sizers). It is common to the
    records of a flight, so it does not shrink when records are averaged: average sigma as usual and add struct
    once. Products without an estimate get NaN in struct and total, never the retrieval sigma alone.
    """
    out = dict(arrays)

    def pair(value, sigma, row):
        s = np.full(np.shape(value), np.nan) if row is None else (
            row["sigma"] * (np.abs(value) if row["kind"] == "rel" else np.ones(np.shape(value))))
        return s, np.sqrt(np.asarray(sigma) ** 2 + s ** 2)

    pairs = [pair(arrays["x"][:, i], arrays["sigma"][:, i], table.get(str(n))) for i, n in enumerate(names)]
    out["struct_x"], out["total_x"] = (np.stack([p[k] for p in pairs], axis=1) for k in (0, 1))
    for key in [k[4:] for k in arrays if k.startswith("sig_")]:
        out["struct_" + key], out["total_" + key] = pair(arrays[key], arrays["sig_" + key], table.get(key))
    return out


def forward_model():
    from . import run
    return forward.ForwardModel(instruments.LINEPH_FIREXAQ, run.BASIS(), shape="linear", fit_gain=True)


def main():
    from . import run
    ap = argparse.ArgumentParser()
    ap.add_argument("day")
    ap.add_argument("--max", type=int, default=None)
    a = ap.parse_args()
    fm, cfg = forward_model(), prior_config()
    recs = build_records(a.day, fm, cfg)
    todo = [r for r in recs if r.passed]
    if a.max and a.max < len(todo):              # an even sample over the flight
        todo = [todo[i] for i in np.linspace(0, len(todo) - 1, a.max).round().astype(int)]
    run._STATE.update(fm=fm, cov=LiNephCovariance(pattern=residual_pattern(a.day, fm) if USE_PATTERN else None), prior=cfg, bc_default=BC_FRACTION_DEFAULT,
                      coated=coatedbc.CoatedBC(fm, amplitude=run.COATED_AMPLITUDE) if run.USE_COATED else None)
    good = [r for r in (run.retrieve_cycle(c) for c in todo) if "error" not in r]
    print(f"{a.day}: {len(recs)} records at or above the loading floor, {len(todo)} attempted, {len(good)} retrieved")
    if good:
        run.OUT.mkdir(parents=True, exist_ok=True)
        arrays, table = {k: np.array([r[k] for r in good]) for k in good[0]}, structural_table()
        if table is not None:
            arrays = add_structural(arrays, fm.layout.names, table)
        np.savez_compressed(run.OUT / f"lineph_{a.day}.npz", names=np.array(fm.layout.names), basis_nodes=fm.basis.nodes,
                            basis_area=fm.basis._area, **arrays)
        print("median chi2/n %.2f" % np.median([r["chi2n"] for r in good]))


if __name__ == "__main__":
    main()
